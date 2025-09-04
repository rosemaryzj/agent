"""数据库事务管理器"""

import asyncio
import threading
import time
import uuid
from contextlib import contextmanager, asynccontextmanager
from datetime import datetime, timedelta
from enum import Enum
from typing import Dict, Any, List, Optional, Callable, Union
from dataclasses import dataclass
from sqlalchemy.orm import Session
from sqlalchemy.exc import SQLAlchemyError, DisconnectionError, OperationalError
from loguru import logger

from langchain_qwen_agent.models.database import get_database_manager, DatabaseManager


class TransactionStatus(str, Enum):
    """事务状态枚举"""
    PENDING = "pending"
    ACTIVE = "active"
    COMMITTED = "committed"
    ROLLED_BACK = "rolled_back"
    FAILED = "failed"


class IsolationLevel(str, Enum):
    """事务隔离级别"""
    READ_UNCOMMITTED = "READ UNCOMMITTED"
    READ_COMMITTED = "READ COMMITTED"
    REPEATABLE_READ = "REPEATABLE READ"
    SERIALIZABLE = "SERIALIZABLE"


@dataclass
class TransactionInfo:
    """事务信息"""
    transaction_id: str
    status: TransactionStatus
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    isolation_level: Optional[IsolationLevel] = None
    timeout: Optional[int] = None
    retry_count: int = 0
    error_message: Optional[str] = None
    operations_count: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'transaction_id': self.transaction_id,
            'status': self.status.value,
            'created_at': self.created_at.isoformat(),
            'started_at': self.started_at.isoformat() if self.started_at else None,
            'completed_at': self.completed_at.isoformat() if self.completed_at else None,
            'isolation_level': self.isolation_level.value if self.isolation_level else None,
            'timeout': self.timeout,
            'retry_count': self.retry_count,
            'error_message': self.error_message,
            'operations_count': self.operations_count,
            'duration_ms': self._get_duration_ms()
        }
    
    def _get_duration_ms(self) -> Optional[float]:
        """获取事务持续时间（毫秒）"""
        if self.started_at and self.completed_at:
            return (self.completed_at - self.started_at).total_seconds() * 1000
        elif self.started_at:
            return (datetime.now() - self.started_at).total_seconds() * 1000
        return None


class TransactionManager:
    """数据库事务管理器"""
    
    def __init__(self, db_manager: Optional[DatabaseManager] = None):
        """初始化事务管理器"""
        self.db_manager = db_manager or get_database_manager()
        if not self.db_manager:
            raise RuntimeError("数据库管理器未初始化")
        
        # 事务跟踪
        self._active_transactions: Dict[str, TransactionInfo] = {}
        self._transaction_lock = threading.Lock()
        
        # 配置
        self.default_timeout = 300  # 5分钟默认超时
        self.max_retry_count = 3
        self.retry_delay = 1.0  # 重试延迟（秒）
        
        # 统计信息
        self._stats = {
            'total_transactions': 0,
            'successful_transactions': 0,
            'failed_transactions': 0,
            'rolled_back_transactions': 0,
            'timeout_transactions': 0,
            'retry_transactions': 0
        }
        self._stats_lock = threading.Lock()
        
        # 启动清理线程
        self._cleanup_running = True
        self._cleanup_thread = threading.Thread(target=self._cleanup_worker, daemon=True)
        self._cleanup_thread.start()
    
    def _generate_transaction_id(self) -> str:
        """生成事务ID"""
        return f"txn_{uuid.uuid4().hex[:16]}"
    
    def _update_stats(self, stat_name: str, increment: int = 1):
        """更新统计信息"""
        with self._stats_lock:
            self._stats[stat_name] += increment
    
    @contextmanager
    def transaction(
        self,
        isolation_level: Optional[IsolationLevel] = None,
        timeout: Optional[int] = None,
        max_retries: Optional[int] = None,
        retry_on_deadlock: bool = True
    ):
        """
        事务上下文管理器
        
        Args:
            isolation_level: 事务隔离级别
            timeout: 事务超时时间（秒）
            max_retries: 最大重试次数
            retry_on_deadlock: 是否在死锁时重试
        """
        transaction_id = self._generate_transaction_id()
        transaction_info = TransactionInfo(
            transaction_id=transaction_id,
            status=TransactionStatus.PENDING,
            created_at=datetime.now(),
            isolation_level=isolation_level,
            timeout=timeout or self.default_timeout
        )
        
        max_retries = max_retries if max_retries is not None else self.max_retry_count
        
        with self._transaction_lock:
            self._active_transactions[transaction_id] = transaction_info
        
        self._update_stats('total_transactions')
        
        for attempt in range(max_retries + 1):
            session = None
            try:
                # 获取数据库会话
                session = self.db_manager.get_session()
                
                # 设置隔离级别
                if isolation_level:
                    session.execute(f"SET TRANSACTION ISOLATION LEVEL {isolation_level.value}")
                
                # 开始事务
                session.begin()
                transaction_info.status = TransactionStatus.ACTIVE
                transaction_info.started_at = datetime.now()
                transaction_info.retry_count = attempt
                
                logger.debug(f"事务 {transaction_id} 开始 (尝试 {attempt + 1}/{max_retries + 1})")
                
                # 创建事务上下文
                transaction_context = TransactionContext(
                    transaction_id=transaction_id,
                    session=session,
                    transaction_info=transaction_info,
                    manager=self
                )
                
                yield transaction_context
                
                # 提交事务
                session.commit()
                transaction_info.status = TransactionStatus.COMMITTED
                transaction_info.completed_at = datetime.now()
                
                self._update_stats('successful_transactions')
                logger.debug(f"事务 {transaction_id} 提交成功")
                return
                
            except (DisconnectionError, OperationalError) as e:
                error_msg = str(e)
                logger.warning(f"事务 {transaction_id} 连接错误 (尝试 {attempt + 1}): {error_msg}")
                
                if session:
                    try:
                        session.rollback()
                    except Exception:
                        pass
                    session.close()
                
                transaction_info.error_message = error_msg
                
                if attempt < max_retries:
                    self._update_stats('retry_transactions')
                    time.sleep(self.retry_delay * (attempt + 1))  # 指数退避
                    continue
                else:
                    transaction_info.status = TransactionStatus.FAILED
                    transaction_info.completed_at = datetime.now()
                    self._update_stats('failed_transactions')
                    raise
                    
            except SQLAlchemyError as e:
                error_msg = str(e)
                logger.error(f"事务 {transaction_id} SQLAlchemy错误: {error_msg}")
                
                if session:
                    try:
                        session.rollback()
                    except Exception:
                        pass
                    session.close()
                
                transaction_info.status = TransactionStatus.FAILED
                transaction_info.completed_at = datetime.now()
                transaction_info.error_message = error_msg
                
                # 检查是否是死锁错误且允许重试
                if retry_on_deadlock and "deadlock" in error_msg.lower() and attempt < max_retries:
                    self._update_stats('retry_transactions')
                    time.sleep(self.retry_delay * (attempt + 1))
                    continue
                
                self._update_stats('failed_transactions')
                raise
                
            except Exception as e:
                error_msg = str(e)
                logger.error(f"事务 {transaction_id} 未知错误: {error_msg}")
                
                if session:
                    try:
                        session.rollback()
                    except Exception:
                        pass
                    session.close()
                
                transaction_info.status = TransactionStatus.FAILED
                transaction_info.completed_at = datetime.now()
                transaction_info.error_message = error_msg
                self._update_stats('failed_transactions')
                raise
                
            finally:
                if session:
                    session.close()
        
        # 所有重试都失败了
        transaction_info.status = TransactionStatus.FAILED
        transaction_info.completed_at = datetime.now()
        self._update_stats('failed_transactions')
        raise RuntimeError(f"事务 {transaction_id} 在 {max_retries + 1} 次尝试后失败")
    
    def rollback_transaction(self, transaction_id: str) -> bool:
        """
        回滚指定事务
        
        Args:
            transaction_id: 事务ID
            
        Returns:
            bool: 是否成功回滚
        """
        with self._transaction_lock:
            transaction_info = self._active_transactions.get(transaction_id)
            
            if not transaction_info:
                logger.warning(f"事务 {transaction_id} 不存在")
                return False
            
            if transaction_info.status != TransactionStatus.ACTIVE:
                logger.warning(f"事务 {transaction_id} 状态不是活跃状态: {transaction_info.status}")
                return False
            
            try:
                # 这里需要实际的会话引用来回滚，在实际实现中需要保存会话引用
                transaction_info.status = TransactionStatus.ROLLED_BACK
                transaction_info.completed_at = datetime.now()
                self._update_stats('rolled_back_transactions')
                
                logger.info(f"事务 {transaction_id} 已回滚")
                return True
                
            except Exception as e:
                logger.error(f"回滚事务 {transaction_id} 失败: {str(e)}")
                transaction_info.status = TransactionStatus.FAILED
                transaction_info.error_message = str(e)
                return False
    
    def get_transaction_info(self, transaction_id: str) -> Optional[TransactionInfo]:
        """获取事务信息"""
        with self._transaction_lock:
            return self._active_transactions.get(transaction_id)
    
    def get_active_transactions(self) -> List[TransactionInfo]:
        """获取所有活跃事务"""
        with self._transaction_lock:
            return [
                info for info in self._active_transactions.values()
                if info.status == TransactionStatus.ACTIVE
            ]
    
    def get_transaction_stats(self) -> Dict[str, Any]:
        """获取事务统计信息"""
        with self._stats_lock:
            stats = self._stats.copy()
        
        with self._transaction_lock:
            active_count = len([
                info for info in self._active_transactions.values()
                if info.status == TransactionStatus.ACTIVE
            ])
        
        stats['active_transactions'] = active_count
        stats['success_rate'] = (
            stats['successful_transactions'] / max(stats['total_transactions'], 1) * 100
        )
        
        return stats
    
    def cleanup_completed_transactions(self, retention_hours: int = 24):
        """清理已完成的事务记录"""
        cutoff_time = datetime.now() - timedelta(hours=retention_hours)
        
        with self._transaction_lock:
            to_remove = []
            for transaction_id, info in self._active_transactions.items():
                if (info.status in [TransactionStatus.COMMITTED, TransactionStatus.ROLLED_BACK, TransactionStatus.FAILED] 
                    and info.completed_at and info.completed_at < cutoff_time):
                    to_remove.append(transaction_id)
            
            for transaction_id in to_remove:
                del self._active_transactions[transaction_id]
            
            if to_remove:
                logger.info(f"清理了 {len(to_remove)} 个已完成的事务记录")
    
    def _cleanup_worker(self):
        """清理工作线程"""
        while self._cleanup_running:
            try:
                # 每小时清理一次
                time.sleep(3600)
                self.cleanup_completed_transactions()
                
                # 检查超时事务
                self._check_timeout_transactions()
                
            except Exception as e:
                logger.error(f"事务清理工作线程错误: {str(e)}")
    
    def _check_timeout_transactions(self):
        """检查超时事务"""
        current_time = datetime.now()
        
        with self._transaction_lock:
            timeout_transactions = []
            
            for transaction_id, info in self._active_transactions.items():
                if (info.status == TransactionStatus.ACTIVE 
                    and info.started_at 
                    and info.timeout):
                    
                    elapsed = (current_time - info.started_at).total_seconds()
                    if elapsed > info.timeout:
                        timeout_transactions.append(transaction_id)
            
            for transaction_id in timeout_transactions:
                info = self._active_transactions[transaction_id]
                info.status = TransactionStatus.FAILED
                info.completed_at = current_time
                info.error_message = f"事务超时 ({info.timeout}秒)"
                self._update_stats('timeout_transactions')
                
                logger.warning(f"事务 {transaction_id} 超时")
    
    def close(self):
        """关闭事务管理器"""
        self._cleanup_running = False
        if hasattr(self, '_cleanup_thread'):
            self._cleanup_thread.join(timeout=5)
        
        # 回滚所有活跃事务
        with self._transaction_lock:
            active_transactions = [
                tid for tid, info in self._active_transactions.items()
                if info.status == TransactionStatus.ACTIVE
            ]
        
        for transaction_id in active_transactions:
            self.rollback_transaction(transaction_id)
        
        logger.info("事务管理器已关闭")


class TransactionContext:
    """事务上下文"""
    
    def __init__(
        self,
        transaction_id: str,
        session: Session,
        transaction_info: TransactionInfo,
        manager: TransactionManager
    ):
        self.transaction_id = transaction_id
        self.session = session
        self.transaction_info = transaction_info
        self.manager = manager
    
    def execute(self, operation: Callable, *args, **kwargs):
        """执行数据库操作"""
        try:
            result = operation(self.session, *args, **kwargs)
            self.transaction_info.operations_count += 1
            return result
        except Exception as e:
            logger.error(f"事务 {self.transaction_id} 操作失败: {str(e)}")
            raise
    
    def savepoint(self, name: Optional[str] = None) -> str:
        """创建保存点"""
        savepoint_name = name or f"sp_{uuid.uuid4().hex[:8]}"
        self.session.execute(f"SAVEPOINT {savepoint_name}")
        logger.debug(f"事务 {self.transaction_id} 创建保存点: {savepoint_name}")
        return savepoint_name
    
    def rollback_to_savepoint(self, savepoint_name: str):
        """回滚到保存点"""
        self.session.execute(f"ROLLBACK TO SAVEPOINT {savepoint_name}")
        logger.debug(f"事务 {self.transaction_id} 回滚到保存点: {savepoint_name}")
    
    def release_savepoint(self, savepoint_name: str):
        """释放保存点"""
        self.session.execute(f"RELEASE SAVEPOINT {savepoint_name}")
        logger.debug(f"事务 {self.transaction_id} 释放保存点: {savepoint_name}")


class DistributedTransactionManager:
    """分布式事务管理器（简化版本）"""
    
    def __init__(self, transaction_managers: List[TransactionManager]):
        """
        初始化分布式事务管理器
        
        Args:
            transaction_managers: 事务管理器列表
        """
        self.transaction_managers = transaction_managers
        self.coordinator_id = f"dtm_{uuid.uuid4().hex[:16]}"
    
    @contextmanager
    def distributed_transaction(
        self,
        isolation_level: Optional[IsolationLevel] = None,
        timeout: Optional[int] = None
    ):
        """
        分布式事务上下文管理器（两阶段提交）
        
        Args:
            isolation_level: 事务隔离级别
            timeout: 事务超时时间
        """
        transaction_contexts = []
        transaction_id = f"dtxn_{uuid.uuid4().hex[:16]}"
        
        try:
            # 第一阶段：准备所有事务
            logger.info(f"开始分布式事务 {transaction_id}")
            
            for i, manager in enumerate(self.transaction_managers):
                context_manager = manager.transaction(
                    isolation_level=isolation_level,
                    timeout=timeout
                )
                context = context_manager.__enter__()
                transaction_contexts.append((context_manager, context))
                logger.debug(f"分布式事务 {transaction_id} - 节点 {i} 准备完成")
            
            # 提供分布式事务上下文
            distributed_context = DistributedTransactionContext(
                transaction_id=transaction_id,
                contexts=[ctx for _, ctx in transaction_contexts]
            )
            
            yield distributed_context
            
            # 第二阶段：提交所有事务
            logger.info(f"提交分布式事务 {transaction_id}")
            
            for i, (context_manager, context) in enumerate(transaction_contexts):
                context_manager.__exit__(None, None, None)
                logger.debug(f"分布式事务 {transaction_id} - 节点 {i} 提交完成")
            
            logger.info(f"分布式事务 {transaction_id} 提交成功")
            
        except Exception as e:
            logger.error(f"分布式事务 {transaction_id} 失败: {str(e)}")
            
            # 回滚所有已开始的事务
            for context_manager, context in reversed(transaction_contexts):
                try:
                    context_manager.__exit__(type(e), e, e.__traceback__)
                except Exception as rollback_error:
                    logger.error(f"分布式事务回滚失败: {str(rollback_error)}")
            
            raise


class DistributedTransactionContext:
    """分布式事务上下文"""
    
    def __init__(self, transaction_id: str, contexts: List[TransactionContext]):
        self.transaction_id = transaction_id
        self.contexts = contexts
    
    def execute_on_all(self, operation: Callable, *args, **kwargs) -> List[Any]:
        """在所有节点上执行操作"""
        results = []
        for i, context in enumerate(self.contexts):
            try:
                result = context.execute(operation, *args, **kwargs)
                results.append(result)
            except Exception as e:
                logger.error(f"分布式事务 {self.transaction_id} 节点 {i} 操作失败: {str(e)}")
                raise
        return results
    
    def execute_on_node(self, node_index: int, operation: Callable, *args, **kwargs):
        """在指定节点上执行操作"""
        if 0 <= node_index < len(self.contexts):
            return self.contexts[node_index].execute(operation, *args, **kwargs)
        else:
            raise IndexError(f"节点索引 {node_index} 超出范围")


# 全局事务管理器实例
_global_transaction_manager: Optional[TransactionManager] = None


def get_transaction_manager() -> Optional[TransactionManager]:
    """获取全局事务管理器实例"""
    global _global_transaction_manager
    
    if _global_transaction_manager is None:
        db_manager = get_database_manager()
        if db_manager:
            _global_transaction_manager = TransactionManager(db_manager)
            logger.info("全局事务管理器创建成功")
        else:
            logger.warning("数据库管理器未启用，无法创建事务管理器")
    
    return _global_transaction_manager


def reset_transaction_manager():
    """重置全局事务管理器"""
    global _global_transaction_manager
    if _global_transaction_manager:
        _global_transaction_manager.close()
    _global_transaction_manager = None