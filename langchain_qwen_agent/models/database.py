"""数据库ORM模型定义"""

from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
from decimal import Decimal
from sqlalchemy import (
    Column, Integer, String, Text, DateTime, Boolean, 
    JSON, ForeignKey, Index, Enum as SQLEnum,
    create_engine, MetaData, DECIMAL, event, text
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship, Session
from sqlalchemy.dialects.mysql import BIGINT
from sqlalchemy.pool import QueuePool
from sqlalchemy.exc import DisconnectionError, OperationalError
from enum import Enum
import json
import threading
import time
from contextlib import contextmanager
from loguru import logger

from langchain_qwen_agent.core.config_manager import get_config_manager

# 创建基类
Base = declarative_base()


class MessageRoleEnum(str, Enum):
    """消息角色枚举"""
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


class MessageTypeEnum(str, Enum):
    """消息类型枚举"""
    TEXT = "text"
    IMAGE = "image"
    FILE = "file"
    STRUCTURED = "structured"


class MemoryTypeEnum(str, Enum):
    """记忆类型枚举"""
    SHORT_TERM = "short_term"
    LONG_TERM = "long_term"
    EPISODIC = "episodic"
    SEMANTIC = "semantic"


class SessionModel(Base):
    """会话数据库模型"""
    __tablename__ = 'sessions'
    
    id = Column(BIGINT, primary_key=True, autoincrement=True)
    session_id = Column(String(64), unique=True, nullable=False, index=True)
    user_id = Column(String(64), nullable=True, index=True)
    created_at = Column(DateTime, default=datetime.now, nullable=False)
    last_active = Column(DateTime, default=datetime.now, onupdate=datetime.now, nullable=False)
    context = Column(JSON, nullable=True)
    meta_data = Column(JSON, nullable=True)
    is_active = Column(Boolean, default=True, nullable=False, index=True)
    
    # 关系
    messages = relationship("MessageModel", back_populates="session", cascade="all, delete-orphan")
    memories = relationship("MemoryModel", back_populates="session", cascade="all, delete-orphan")
    
    # 索引
    __table_args__ = (
        Index('idx_sessions_user_active', 'user_id', 'is_active', 'last_active'),
    )
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'session_id': self.session_id,
            'user_id': self.user_id,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'last_active': self.last_active.isoformat() if self.last_active else None,
            'context': self.context or {},
            'metadata': self.meta_data or {},
            'is_active': self.is_active
        }
    
    def update_last_active(self):
        """更新最后活跃时间"""
        self.last_active = datetime.now()


class MessageModel(Base):
    """消息数据库模型"""
    __tablename__ = 'messages'
    
    id = Column(BIGINT, primary_key=True, autoincrement=True)
    message_id = Column(String(64), nullable=True, index=True)
    session_id = Column(String(64), ForeignKey('sessions.session_id', ondelete='CASCADE'), nullable=False, index=True)
    role = Column(SQLEnum(MessageRoleEnum), nullable=False, index=True)
    content = Column(Text, nullable=False)
    message_type = Column(SQLEnum(MessageTypeEnum), default=MessageTypeEnum.TEXT, nullable=False)
    timestamp = Column(DateTime, default=datetime.now, nullable=False, index=True)
    meta_data = Column(JSON, nullable=True)
    
    # 关系
    session = relationship("SessionModel", back_populates="messages")
    
    # 索引
    __table_args__ = (
        Index('idx_messages_session_timestamp', 'session_id', 'timestamp'),
    )
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'message_id': self.message_id,
            'session_id': self.session_id,
            'role': self.role.value if self.role else None,
            'content': self.content,
            'message_type': self.message_type.value if self.message_type else None,
            'timestamp': self.timestamp.isoformat() if self.timestamp else None,
            'metadata': self.meta_data or {}
        }


class MemoryModel(Base):
    """记忆数据库模型"""
    __tablename__ = 'memories'
    
    id = Column(BIGINT, primary_key=True, autoincrement=True)
    memory_id = Column(String(64), unique=True, nullable=False, index=True)
    session_id = Column(String(64), ForeignKey('sessions.session_id', ondelete='CASCADE'), nullable=False, index=True)
    content = Column(Text, nullable=False)
    memory_type = Column(SQLEnum(MemoryTypeEnum), nullable=False, index=True)
    importance_score = Column(DECIMAL(3, 2), default=0.50, nullable=False, index=True)
    created_at = Column(DateTime, default=datetime.now, nullable=False, index=True)
    last_accessed = Column(DateTime, default=datetime.now, onupdate=datetime.now, nullable=False, index=True)
    access_count = Column(Integer, default=0, nullable=False)
    embedding = Column(JSON, nullable=True)
    meta_data = Column(JSON, nullable=True)
    is_active = Column(Boolean, default=True, nullable=False, index=True)
    
    # 关系
    session = relationship("SessionModel", back_populates="memories")
    
    # 索引
    __table_args__ = (
        Index('idx_memories_session_type_importance', 'session_id', 'memory_type', 'importance_score'),
    )
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'memory_id': self.memory_id,
            'session_id': self.session_id,
            'content': self.content,
            'memory_type': self.memory_type.value if self.memory_type else None,
            'importance_score': float(self.importance_score) if self.importance_score else 0.0,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'last_accessed': self.last_accessed.isoformat() if self.last_accessed else None,
            'access_count': self.access_count,
            'embedding': self.embedding,
            'metadata': self.meta_data or {},
            'is_active': self.is_active
        }
    
    def access(self):
        """记录访问"""
        self.last_accessed = datetime.now()
        self.access_count += 1


class FileProcessingStatusEnum(str, Enum):
    """文件处理状态枚举"""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class FileProcessingModel(Base):
    """文件处理数据库模型"""
    __tablename__ = 'file_processing'
    
    id = Column(BIGINT, primary_key=True, autoincrement=True)
    file_id = Column(String(64), unique=True, nullable=False, index=True)
    session_id = Column(String(64), ForeignKey('sessions.session_id', ondelete='CASCADE'), nullable=False, index=True)
    file_name = Column(String(255), nullable=False)
    file_path = Column(String(500), nullable=False)
    file_type = Column(String(50), nullable=False, index=True)
    file_size = Column(BIGINT, nullable=False)
    mime_type = Column(String(100), nullable=True)
    processing_status = Column(SQLEnum(FileProcessingStatusEnum), default=FileProcessingStatusEnum.PENDING, nullable=False, index=True)
    processor_name = Column(String(100), nullable=True)
    extracted_content = Column(Text, nullable=True)
    structured_content = Column(JSON, nullable=True)
    file_metadata = Column(JSON, nullable=True)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.now, nullable=False, index=True)
    processed_at = Column(DateTime, nullable=True)
    
    # 关系
    session = relationship("SessionModel")
    content_index = relationship("FileContentIndexModel", back_populates="file_processing", cascade="all, delete-orphan")
    
    # 索引
    __table_args__ = (
        Index('idx_file_processing_session_status', 'session_id', 'processing_status'),
        Index('idx_file_processing_type_status', 'file_type', 'processing_status'),
    )
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'file_id': self.file_id,
            'session_id': self.session_id,
            'file_name': self.file_name,
            'file_path': self.file_path,
            'file_type': self.file_type,
            'file_size': self.file_size,
            'mime_type': self.mime_type,
            'processing_status': self.processing_status.value if self.processing_status else None,
            'processor_name': self.processor_name,
            'extracted_content': self.extracted_content,
            'structured_content': self.structured_content,
            'metadata': self.file_metadata or {},
            'error_message': self.error_message,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'processed_at': self.processed_at.isoformat() if self.processed_at else None
        }
    
    def update_status(self, status: FileProcessingStatusEnum, error_message: str = None):
        """更新处理状态"""
        self.processing_status = status
        if status in [FileProcessingStatusEnum.COMPLETED, FileProcessingStatusEnum.FAILED]:
            self.processed_at = datetime.now()
        if error_message:
            self.error_message = error_message


class FileContentIndexModel(Base):
    """文件内容索引数据库模型"""
    __tablename__ = 'file_content_index'
    
    id = Column(BIGINT, primary_key=True, autoincrement=True)
    file_id = Column(String(64), ForeignKey('file_processing.file_id', ondelete='CASCADE'), nullable=False, index=True)
    content_type = Column(String(50), nullable=False, index=True)  # text, image, table, metadata
    content_chunk = Column(Text, nullable=False)
    chunk_index = Column(Integer, nullable=False)
    embedding = Column(JSON, nullable=True)
    keywords = Column(JSON, nullable=True)
    chunk_metadata = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.now, nullable=False)
    
    # 关系
    file_processing = relationship("FileProcessingModel", back_populates="content_index")
    
    # 索引
    __table_args__ = (
        Index('idx_file_content_file_type', 'file_id', 'content_type'),
        Index('idx_file_content_chunk', 'file_id', 'chunk_index'),
    )
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'id': self.id,
            'file_id': self.file_id,
            'content_type': self.content_type,
            'content_chunk': self.content_chunk,
            'chunk_index': self.chunk_index,
            'embedding': self.embedding,
            'keywords': self.keywords,
            'metadata': self.chunk_metadata or {},
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class ConnectionPoolStats:
    """连接池统计信息"""
    
    def __init__(self):
        self.total_connections = 0
        self.active_connections = 0
        self.idle_connections = 0
        self.failed_connections = 0
        self.connection_errors = 0
        self.last_health_check = None
        self.health_check_failures = 0
        self.total_queries = 0
        self.failed_queries = 0
        self.avg_query_time = 0.0
        self._lock = threading.Lock()
        self._query_times = []
    
    def record_connection_created(self):
        """记录连接创建"""
        with self._lock:
            self.total_connections += 1
            self.active_connections += 1
    
    def record_connection_closed(self):
        """记录连接关闭"""
        with self._lock:
            if self.active_connections > 0:
                self.active_connections -= 1
    
    def record_connection_error(self):
        """记录连接错误"""
        with self._lock:
            self.connection_errors += 1
            self.failed_connections += 1
    
    def record_health_check(self, success: bool):
        """记录健康检查"""
        with self._lock:
            self.last_health_check = datetime.now()
            if not success:
                self.health_check_failures += 1
    
    def record_query(self, execution_time: float, success: bool = True):
        """记录查询执行"""
        with self._lock:
            self.total_queries += 1
            if not success:
                self.failed_queries += 1
            
            # 记录查询时间（保留最近100次）
            self._query_times.append(execution_time)
            if len(self._query_times) > 100:
                self._query_times.pop(0)
            
            # 计算平均查询时间
            if self._query_times:
                self.avg_query_time = sum(self._query_times) / len(self._query_times)
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        with self._lock:
            return {
                'total_connections': self.total_connections,
                'active_connections': self.active_connections,
                'idle_connections': self.idle_connections,
                'failed_connections': self.failed_connections,
                'connection_errors': self.connection_errors,
                'last_health_check': self.last_health_check.isoformat() if self.last_health_check else None,
                'health_check_failures': self.health_check_failures,
                'total_queries': self.total_queries,
                'failed_queries': self.failed_queries,
                'avg_query_time_ms': round(self.avg_query_time * 1000, 2),
                'query_success_rate': round((self.total_queries - self.failed_queries) / max(self.total_queries, 1) * 100, 2)
            }


class DatabaseManager:
    """优化的数据库管理器，支持连接池管理和健康检查"""
    
    def __init__(self, database_url: Optional[str] = None, echo: bool = False):
        """初始化数据库管理器"""
        if database_url is None:
            config_manager = get_config_manager()
            self.database_url = config_manager.get_mysql_url()
            # 获取连接池配置
            mysql_config = config_manager.get('database_config.mysql', {})
            self.pool_config = {
                'pool_size': mysql_config.get('pool_size', 10),
                'max_overflow': mysql_config.get('max_overflow', 20),
                'pool_timeout': mysql_config.get('pool_timeout', 30),
                'pool_recycle': mysql_config.get('pool_recycle', 3600),
                'pool_pre_ping': True,
                'pool_reset_on_return': 'commit'
            }
        else:
            self.database_url = database_url
            self.pool_config = {
                'pool_size': 10,
                'max_overflow': 20,
                'pool_timeout': 30,
                'pool_recycle': 3600,
                'pool_pre_ping': True,
                'pool_reset_on_return': 'commit'
            }
        
        # 创建引擎和连接池
        self.engine = self._create_engine(echo)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        self._initialized = False
        
        # 连接池统计
        self.stats = ConnectionPoolStats()
        
        # 健康检查配置
        self._health_check_interval = 60  # 60秒
        self._health_check_thread = None
        self._health_check_running = False
        self._last_health_check = None
        
        # 注册事件监听器
        self._register_event_listeners()
        
        # 启动健康检查
        self.start_health_check()
    
    def _create_engine(self, echo: bool = False):
        """创建数据库引擎"""
        try:
            engine = create_engine(
                self.database_url,
                echo=echo,
                poolclass=QueuePool,
                **self.pool_config
            )
            logger.info(f"数据库引擎创建成功，连接池配置: {self.pool_config}")
            return engine
        except Exception as e:
            logger.error(f"创建数据库引擎失败: {str(e)}")
            raise
    
    def _register_event_listeners(self):
        """注册SQLAlchemy事件监听器"""
        
        @event.listens_for(self.engine, "connect")
        def receive_connect(dbapi_connection, connection_record):
            """连接创建事件"""
            self.stats.record_connection_created()
            logger.debug("数据库连接已创建")
        
        @event.listens_for(self.engine, "close")
        def receive_close(dbapi_connection, connection_record):
            """连接关闭事件"""
            self.stats.record_connection_closed()
            logger.debug("数据库连接已关闭")
        
        @event.listens_for(self.engine, "handle_error")
        def receive_error(exception_context):
            """连接错误事件"""
            self.stats.record_connection_error()
            logger.error(f"数据库连接错误: {exception_context.original_exception}")
    
    def start_health_check(self):
        """启动健康检查线程"""
        if not self._health_check_running:
            self._health_check_running = True
            self._health_check_thread = threading.Thread(
                target=self._health_check_worker,
                daemon=True
            )
            self._health_check_thread.start()
            logger.info("数据库健康检查线程已启动")
    
    def stop_health_check(self):
        """停止健康检查线程"""
        self._health_check_running = False
        if self._health_check_thread:
            self._health_check_thread.join(timeout=5)
            logger.info("数据库健康检查线程已停止")
    
    def _health_check_worker(self):
        """健康检查工作线程"""
        while self._health_check_running:
            try:
                success = self.health_check()
                self.stats.record_health_check(success)
                
                if not success:
                    logger.warning("数据库健康检查失败，尝试重新连接")
                    self._attempt_reconnection()
                
            except Exception as e:
                logger.error(f"健康检查异常: {str(e)}")
                self.stats.record_health_check(False)
            
            time.sleep(self._health_check_interval)
    
    def health_check(self) -> bool:
        """执行数据库健康检查"""
        try:
            start_time = time.time()
            with self.engine.connect() as conn:
                from sqlalchemy import text
                result = conn.execute(text("SELECT 1 as health_check"))
                result.fetchone()
            
            execution_time = time.time() - start_time
            self.stats.record_query(execution_time, True)
            self._last_health_check = datetime.now()
            
            logger.debug(f"数据库健康检查成功，耗时: {execution_time:.3f}s")
            return True
            
        except (DisconnectionError, OperationalError) as e:
            logger.error(f"数据库健康检查失败: {str(e)}")
            self.stats.record_query(0, False)
            return False
        except Exception as e:
            logger.error(f"数据库健康检查异常: {str(e)}")
            self.stats.record_query(0, False)
            return False
    
    def _attempt_reconnection(self):
        """尝试重新连接数据库"""
        try:
            # 关闭现有连接池
            self.engine.dispose()
            
            # 重新创建引擎
            self.engine = self._create_engine()
            self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
            
            # 重新注册事件监听器
            self._register_event_listeners()
            
            logger.info("数据库重新连接成功")
            
        except Exception as e:
            logger.error(f"数据库重新连接失败: {str(e)}")
    
    @contextmanager
    def get_session_with_retry(self, max_retries: int = 3):
        """获取数据库会话（带重试机制）"""
        session = None
        last_exception = None
        
        for attempt in range(max_retries):
            try:
                session = self.SessionLocal()
                yield session
                session.commit()
                return
                
            except (DisconnectionError, OperationalError) as e:
                last_exception = e
                logger.warning(f"数据库会话异常 (尝试 {attempt + 1}/{max_retries}): {str(e)}")
                
                if session:
                    session.rollback()
                    session.close()
                    session = None
                
                if attempt < max_retries - 1:
                    # 尝试重新连接
                    self._attempt_reconnection()
                    time.sleep(0.5 * (attempt + 1))  # 指数退避
                
            except Exception as e:
                last_exception = e
                logger.error(f"数据库会话错误: {str(e)}")
                if session:
                    session.rollback()
                    session.close()
                raise
                
        # 所有重试都失败了
        if last_exception:
            raise last_exception
    
    def initialize(self):
        """初始化数据库表"""
        if not self._initialized:
            try:
                Base.metadata.create_all(bind=self.engine)
                self._initialized = True
                logger.info("数据库表初始化成功")
            except Exception as e:
                logger.error(f"数据库表初始化失败: {str(e)}")
                raise
    
    def get_session(self) -> Session:
        """获取数据库会话（推荐使用 get_session_with_retry）"""
        return self.SessionLocal()
    
    def close(self):
        """关闭数据库连接"""
        try:
            # 停止健康检查
            self.stop_health_check()
            
            # 关闭连接池
            if hasattr(self, 'engine'):
                self.engine.dispose()
                logger.info("数据库连接已关闭")
        except Exception as e:
            logger.error(f"关闭数据库连接时出错: {str(e)}")
    
    def test_connection(self) -> bool:
        """测试数据库连接"""
        return self.health_check()
    
    def get_pool_status(self) -> Dict[str, Any]:
        """获取连接池状态"""
        try:
            pool = self.engine.pool
            status = {
                'pool_size': pool.size(),
                'checked_in': pool.checkedin(),
                'checked_out': pool.checkedout(),
                'overflow': pool.overflow(),
                'total_connections': pool.size() + pool.overflow(),
                'available_connections': pool.checkedin(),
                'busy_connections': pool.checkedout()
            }
            
            # 某些连接池类型可能没有 invalid 方法
            try:
                status['invalid'] = pool.invalid()
            except AttributeError:
                status['invalid'] = 0
                
            return status
        except Exception as e:
            logger.error(f"获取连接池状态失败: {str(e)}")
            return {'error': str(e)}
    
    def get_connection_stats(self) -> Dict[str, Any]:
        """获取连接统计信息"""
        pool_status = self.get_pool_status()
        stats = self.stats.get_stats()
        
        return {
            'pool_status': pool_status,
            'statistics': stats,
            'health_status': {
                'last_check': self._last_health_check.isoformat() if self._last_health_check else None,
                'is_healthy': self.health_check(),
                'check_interval': self._health_check_interval
            }
        }
    
    def execute_with_monitoring(self, query_func, *args, **kwargs):
        """执行数据库操作并监控性能"""
        start_time = time.time()
        success = False
        
        try:
            result = query_func(*args, **kwargs)
            success = True
            return result
            
        except Exception as e:
            logger.error(f"数据库操作失败: {str(e)}")
            raise
            
        finally:
            execution_time = time.time() - start_time
            self.stats.record_query(execution_time, success)
    
    async def execute_query(self, query: str, params: tuple = None):
        """执行SQL查询"""
        def _execute_operation():
            with self.get_session_with_retry() as db:
                if params:
                    # 确保参数是字典格式，SQLAlchemy 2.0+ 推荐使用字典
                    if isinstance(params, (tuple, list)):
                        # 将位置参数转换为命名参数
                        param_dict = {f"param_{i}": param for i, param in enumerate(params)}
                        # 更新查询中的占位符
                        query_with_named_params = query
                        for i in range(len(params)):
                            query_with_named_params = query_with_named_params.replace("?", f":param_{i}", 1)
                        result = db.execute(text(query_with_named_params), param_dict)
                    else:
                        result = db.execute(text(query), params)
                else:
                    result = db.execute(text(query))
                db.commit()
                return result
        
        return self.execute_with_monitoring(_execute_operation)
    
    async def fetch_all(self, query: str, params: tuple = None):
        """执行查询并获取所有结果"""
        def _fetch_operation():
            with self.get_session_with_retry() as db:
                if params:
                    # 确保参数是字典格式，SQLAlchemy 2.0+ 推荐使用字典
                    if isinstance(params, (tuple, list)):
                        # 将位置参数转换为命名参数
                        param_dict = {f"param_{i}": param for i, param in enumerate(params)}
                        # 更新查询中的占位符
                        query_with_named_params = query
                        for i in range(len(params)):
                            query_with_named_params = query_with_named_params.replace("?", f":param_{i}", 1)
                        result = db.execute(text(query_with_named_params), param_dict)
                    else:
                        result = db.execute(text(query), params)
                else:
                    result = db.execute(text(query))
                return result.fetchall()
        
        return self.execute_with_monitoring(_fetch_operation)
    
    def cleanup_expired_sessions(self, retention_days: int = 30) -> int:
        """清理过期会话"""
        def _cleanup_operation():
            with self.get_session_with_retry() as db:
                # 计算过期时间
                expire_time = datetime.now() - timedelta(days=retention_days)
                
                # 删除过期的非活跃会话
                result = db.query(SessionModel).filter(
                    SessionModel.is_active == False,
                    SessionModel.last_active < expire_time
                ).delete()
                
                return result
        
        return self.execute_with_monitoring(_cleanup_operation)
    
    def get_database_stats(self) -> Dict[str, Any]:
        """获取数据库统计信息"""
        def _stats_operation():
            with self.get_session_with_retry() as db:
                session_count = db.query(SessionModel).count()
                active_session_count = db.query(SessionModel).filter(SessionModel.is_active == True).count()
                message_count = db.query(MessageModel).count()
                memory_count = db.query(MemoryModel).count()
                
                return {
                    'total_sessions': session_count,
                    'active_sessions': active_session_count,
                    'total_messages': message_count,
                    'total_memories': memory_count
                }
        
        try:
            return self.execute_with_monitoring(_stats_operation)
        except Exception as e:
            logger.error(f"获取数据库统计信息失败: {str(e)}")
            return {'error': str(e)}


# 全局数据库管理器实例
_global_db_manager: Optional[DatabaseManager] = None


def get_database_manager() -> Optional[DatabaseManager]:
    """
    获取全局数据库管理器实例
    
    Returns:
        DatabaseManager: 数据库管理器实例，如果未启用数据库则返回None
    """
    global _global_db_manager
    
    if _global_db_manager is None:
        config_manager = get_config_manager()
        
        # 检查是否启用数据库
        if not config_manager.is_database_enabled():
            logger.info("数据库未启用，使用内存存储")
            return None
        
        try:
            # 获取数据库配置
            mysql_config = config_manager.get('database_config.mysql', {})
            echo = mysql_config.get('echo', False)
            
            # 创建数据库管理器
            _global_db_manager = DatabaseManager(echo=echo)
            logger.info("全局数据库管理器创建成功")
            
        except Exception as e:
            logger.error(f"创建数据库管理器失败: {str(e)}")
            return None
    
    return _global_db_manager


def reset_database_manager() -> None:
    """
    重置全局数据库管理器实例
    """
    global _global_db_manager
    if _global_db_manager:
        _global_db_manager.close()
    _global_db_manager = None


def initialize_database(database_url: str, echo: bool = False) -> DatabaseManager:
    """初始化全局数据库管理器"""
    global _global_db_manager
    _global_db_manager = DatabaseManager(database_url, echo)
    _global_db_manager.initialize()
    return _global_db_manager


def close_database():
    """关闭全局数据库连接"""
    global _global_db_manager
    if _global_db_manager:
        _global_db_manager.close()
        _global_db_manager = None