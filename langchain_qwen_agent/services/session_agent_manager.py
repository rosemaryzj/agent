"""会话级别的Agent管理器"""

import uuid
import asyncio
from datetime import datetime, timedelta
from typing import Dict, Optional, Any, List
from loguru import logger
from threading import Lock

# 延迟导入避免循环依赖
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langchain_qwen_agent.core.agent import LangGraphAgentCore as AgentCore
from langchain_qwen_agent.models.config import AgentConfig
from langchain_qwen_agent.services.database_conversation_manager import DatabaseConversationManager
from langchain_qwen_agent.services.memory_factory import create_memory_manager
from langchain_qwen_agent.services.session_state_manager import get_session_state_manager
from langchain_qwen_agent.services.transaction_manager import get_transaction_manager
from langchain_qwen_agent.services.database_backup_manager import get_backup_manager
from langchain_qwen_agent.models.database import get_database_manager


class SessionAgent:
    """会话级别的Agent实例"""
    
    def __init__(self, session_id: str, config: AgentConfig):
        self.session_id = session_id
        self.config = config
        self.agent: Optional[AgentCore] = None
        self.created_at = datetime.now()
        self.last_accessed = datetime.now()
        self.message_count = 0
        self.is_initialized = False
        self._lock = Lock()
        
        # 初始化记忆管理器
        self.memory_manager = create_memory_manager(config)
        
        # 使用数据库对话管理器
        db_manager = get_database_manager()
        self.conversation_manager = DatabaseConversationManager(
            database_manager=db_manager,
            session_timeout=3600,
            max_sessions=10000
        )
        logger.info(f"会话 {session_id} 使用数据库对话管理器")
        
        # 获取会话状态管理器
        self.state_manager = get_session_state_manager()
        
        # 获取事务管理器和备份管理器
        self.transaction_manager = get_transaction_manager()
        self.backup_manager = get_backup_manager()
        
        # 初始化LangGraph会话适配器
        from langchain_qwen_agent.services.langgraph_session_adapter import LangGraphSessionAdapter
        self.session_adapter = LangGraphSessionAdapter(config)
    
    async def initialize(self) -> bool:
        """初始化Agent实例"""
        try:
            with self._lock:
                if self.is_initialized:
                    return True
                
                logger.info(f"初始化会话Agent: {self.session_id}")
                
                # 对于数据库会话管理器，先确保会话存在，然后尝试恢复
                if isinstance(self.conversation_manager, DatabaseConversationManager):
                    # 先尝试创建会话（如果已存在会被忽略）
                    try:
                        self.conversation_manager.create_session(self.session_id)
                    except Exception:
                        # 会话可能已存在，忽略错误
                        pass
                    
                    # 现在尝试恢复会话状态
                    restored_session = self.conversation_manager.restore_session(self.session_id)
                    if restored_session:
                        logger.info(f"从数据库恢复会话: {self.session_id}, 消息数: {len(restored_session.messages)}")
                        # 更新会话统计
                        self.message_count = len(restored_session.messages)
                        self.created_at = restored_session.created_at
                        self.last_accessed = restored_session.last_active
                
                # 动态导入避免循环依赖
                from langchain_qwen_agent.core.agent import LangGraphAgentCore
                self.agent = LangGraphAgentCore(self.config)
                
                # 测试Agent状态
                status = await self.agent.get_status()
                if status["status"] == "healthy":
                    self.is_initialized = True
                    
                    # 跟踪会话活动
                    if self.state_manager:
                        self.state_manager.track_session_activity(self.session_id, {
                            'action': 'agent_initialized',
                            'timestamp': datetime.now().isoformat()
                        })
                    
                    logger.info(f"会话Agent初始化成功: {self.session_id}")
                    return True
                else:
                    logger.error(f"会话Agent状态异常: {self.session_id}")
                    return False
                    
        except Exception as e:
            logger.error(f"会话Agent初始化失败 {self.session_id}: {str(e)}")
            return False
    
    async def chat(self, message: str) -> Dict[str, Any]:
        """处理聊天消息"""
        if not self.is_initialized or not self.agent:
            raise RuntimeError(f"会话Agent未初始化: {self.session_id}")
        
        self.last_accessed = datetime.now()
        self.message_count += 1
        
        # 使用事务管理器确保数据一致性
        if self.transaction_manager and isinstance(self.conversation_manager, DatabaseConversationManager):
            try:
                with self.transaction_manager.transaction() as tx:
                    return await self._process_chat_with_transaction(message, tx)
            except Exception as e:
                logger.error(f"事务处理聊天消息失败 {self.session_id}: {str(e)}")
                # 回退到非事务模式
                return await self._process_chat_without_transaction(message)
        else:
            return await self._process_chat_without_transaction(message)
    
    async def _process_chat_with_transaction(self, message: str, tx) -> Dict[str, Any]:
        """在事务中处理聊天消息"""
        try:
            # 确保对话会话存在
            def ensure_session(session):
                if self.conversation_manager.get_session(self.session_id) is None:
                    self.conversation_manager.create_session(self.session_id)
            
            tx.execute(ensure_session)
            
            # 获取相关的历史记忆
            relevant_memories = await self.memory_manager.retrieve_memory(
                session_id=self.session_id,
                query=message
            )
            
            # 构建包含历史上下文的消息
            context_message = message
            if relevant_memories:
                context_info = "\n".join([mem.content for mem in relevant_memories])
                context_message = f"历史上下文:\n{context_info}\n\n当前问题: {message}"
            
            # 使用Agent处理消息
            result = await self.agent.chat(context_message, self.session_id)
            
            # 在事务中更新对话上下文
            def update_conversation(session):
                self.conversation_manager.update_context(
                    session_id=self.session_id,
                    message=message,
                    response=result.get('response', '')
                )
            
            tx.execute(update_conversation)
            
            # 更新LangGraph会话状态
            await self.session_adapter.update_session_state(
                self.session_id, message, result.get('response', '')
            )
            
            # 存储对话到记忆中
            await self.memory_manager.store_memory(
                session_id=self.session_id,
                content=f"用户: {message}\n助手: {result.get('response', '')}",
                memory_type="short_term"
            )
            
            return result
            
        except Exception as e:
            logger.error(f"事务中处理聊天消息失败 {self.session_id}: {str(e)}")
            raise
    
    async def _process_chat_without_transaction(self, message: str) -> Dict[str, Any]:
        """不使用事务处理聊天消息"""
        try:
            # 确保对话会话存在
            if self.conversation_manager.get_session(self.session_id) is None:
                self.conversation_manager.create_session(self.session_id)
            
            # 获取相关的历史记忆
            relevant_memories = await self.memory_manager.retrieve_memory(
                session_id=self.session_id,
                query=message
            )
            
            # 构建包含历史上下文的消息
            context_message = message
            if relevant_memories:
                context_info = "\n".join([mem.content for mem in relevant_memories])
                context_message = f"历史上下文:\n{context_info}\n\n当前问题: {message}"
            
            # 使用Agent处理消息
            result = await self.agent.chat(context_message, self.session_id)
            
            # 更新LangGraph会话状态
            await self.session_adapter.update_session_state(
                self.session_id, message, result.get('response', '')
            )
            
            # 存储对话到记忆中
            await self.memory_manager.store_memory(
                session_id=self.session_id,
                content=f"用户: {message}\n助手: {result.get('response', '')}",
                memory_type="short_term"
            )
            
            # 更新对话上下文
            self.conversation_manager.update_context(
                session_id=self.session_id,
                message=message,
                response=result.get('response', '')
            )
            
            return result
        except Exception as e:
            logger.error(f"会话Agent聊天失败 {self.session_id}: {str(e)}")
            raise
    
    async def stream_chat(self, message: str):
        """流式处理聊天消息"""
        if not self.is_initialized or not self.agent:
            raise RuntimeError(f"会话Agent未初始化: {self.session_id}")
        
        self.last_accessed = datetime.now()
        self.message_count += 1
        
        try:
            # 确保对话会话存在
            if self.conversation_manager.get_session(self.session_id) is None:
                self.conversation_manager.create_session(self.session_id)
            
            # 获取相关的历史记忆
            relevant_memories = await self.memory_manager.retrieve_memory(
                session_id=self.session_id,
                query=message
            )
            
            # 构建包含历史上下文的消息
            context_message = message
            if relevant_memories:
                context_info = "\n".join([mem.content for mem in relevant_memories])
                context_message = f"历史上下文:\n{context_info}\n\n当前问题: {message}"
            
            # 使用Agent的流式处理
            full_response = ""
            async for chunk in self.agent.stream_chat(context_message, self.session_id):
                full_response += chunk
                yield chunk
            
            # 流式完成后，更新会话状态和记忆
            await self.session_adapter.update_session_state(
                self.session_id, message, full_response
            )
            
            # 存储对话到记忆中
            await self.memory_manager.store_memory(
                session_id=self.session_id,
                content=f"用户: {message}\n助手: {full_response}",
                memory_type="short_term"
            )
            
            # 更新对话上下文
            self.conversation_manager.update_context(
                session_id=self.session_id,
                message=message,
                response=full_response
            )
            
        except Exception as e:
            logger.error(f"会话Agent流式聊天失败 {self.session_id}: {str(e)}")
            raise
    
    async def get_status(self) -> Dict[str, Any]:
        """获取Agent状态"""
        if not self.is_initialized or not self.agent:
            return {
                "status": "not_initialized",
                "session_id": self.session_id,
                "created_at": self.created_at.isoformat(),
                "last_activity": self.last_accessed.isoformat(),
                "message_count": self.message_count
            }
        
        try:
            agent_status = await self.agent.get_status()

            # 获取特定于会话的记忆信息
            if self.memory_manager and hasattr(self.memory_manager, 'get_memory_info'):
                session_memory_info = await self.memory_manager.get_memory_info(self.session_id)
                # 将会话特定的记忆信息合并到 'memory' 字段
                agent_status['memory'] = {**agent_status.get('memory', {}), **session_memory_info}

            agent_status.update({
                "session_id": self.session_id,
                "created_at": self.created_at.isoformat(),
                "last_activity": self.last_accessed.isoformat(),
                "message_count": self.message_count
            })
            return agent_status
        except Exception as e:
            logger.error(f"获取会话Agent状态失败 {self.session_id}: {str(e)}")
            return {
                "status": "error",
                "error": str(e),
                "session_id": self.session_id
            }
    
    async def clear_session(self) -> bool:
        """清理会话数据"""
        try:
            if self.agent:
                # 清理Agent的记忆和对话历史
                await self.agent.clear_session(self.session_id)
            
            # 清理对话管理器的数据
            if isinstance(self.conversation_manager, DatabaseConversationManager):
                # 数据库管理器：清空消息但保留会话记录
                self.conversation_manager.clear_session_messages(self.session_id)
            else:
                # 内存管理器：清理会话
                await self.conversation_manager.clear_session(self.session_id)
            
            # 清理记忆管理器的数据
            await self.memory_manager.clear_memories(self.session_id)
            
            # 更新会话状态
            if self.state_manager:
                self.state_manager.track_session_activity(self.session_id, {
                    'action': 'session_cleared',
                    'timestamp': datetime.now().isoformat()
                })
            
            self.message_count = 0
            self.last_accessed = datetime.now()
            logger.info(f"会话 {self.session_id} 数据已清理")
            return True
        except Exception as e:
            logger.error(f"清理会话 {self.session_id} 数据时出错: {e}")
            return False
    
    async def optimize_performance(self) -> Dict[str, Any]:
        """优化性能"""
        if not self.is_initialized or not self.agent:
            return {"success": False, "error": "Agent未初始化"}
        
        try:
            result = await self.agent.optimize_performance()
            return result
        except Exception as e:
            logger.error(f"优化性能失败 {self.session_id}: {str(e)}")
            return {"success": False, "error": str(e)}
    
    def is_expired(self, timeout_seconds: int) -> bool:
        """检查会话是否过期"""
        return (datetime.now() - self.last_accessed).total_seconds() > timeout_seconds
    
    async def cleanup(self):
        """清理资源"""
        try:
            # 清理LangGraph会话状态
            self.session_adapter.clear_session(self.session_id)
            
            if self.agent:
                # 清理Agent的资源
                await self.agent.cleanup() if hasattr(self.agent, 'cleanup') else None
            
            # 清理对话管理器和记忆管理器的资源
            if hasattr(self.conversation_manager, 'cleanup'):
                await self.conversation_manager.cleanup()
            if hasattr(self.memory_manager, 'cleanup'):
                await self.memory_manager.cleanup()
            
            logger.info(f"会话Agent资源清理完成: {self.session_id}")
        except Exception as e:
            logger.error(f"会话Agent资源清理失败 {self.session_id}: {str(e)}")


class SessionAgentManager:
    """会话Agent管理器"""
    
    def __init__(self, config: AgentConfig, session_timeout: int = 3600, max_sessions: int = 100):
        """
        初始化会话Agent管理器
        
        Args:
            config: 配置对象
            session_timeout: 会话超时时间(秒)，默认1小时
            max_sessions: 最大会话数量，默认100
        """
        self.config = config
        self.session_timeout = session_timeout
        self.max_sessions = max_sessions
        self.sessions: Dict[str, SessionAgent] = {}
        self._lock = Lock()
        
        # 检查是否启用数据库持久化
        self.db_manager = get_database_manager()
        self.use_database = self.db_manager is not None
        
        # 获取会话状态管理器
        self.state_manager = get_session_state_manager()
        
        # 获取事务管理器和备份管理器
        self.transaction_manager = get_transaction_manager()
        self.backup_manager = get_backup_manager()
        
        # 启动清理任务
        self._cleanup_task = None
        self._start_cleanup_task()
        
        # 启动自动备份（如果启用）
        if self.backup_manager and self.use_database:
            logger.info("数据库备份管理器已启用")
        
        logger.info(f"会话Agent管理器初始化完成，数据库持久化: {self.use_database}, 超时时间: {session_timeout}秒，最大会话数: {max_sessions}")
    
    def _start_cleanup_task(self):
        """启动定期清理任务"""
        async def cleanup_loop():
            while True:
                try:
                    await asyncio.sleep(300)  # 每5分钟清理一次
                    await self._cleanup_expired_sessions()
                except Exception as e:
                    logger.error(f"清理任务异常: {str(e)}")
        
        # 在后台启动清理任务
        try:
            loop = asyncio.get_event_loop()
            self._cleanup_task = loop.create_task(cleanup_loop())
        except RuntimeError:
            # 如果没有运行的事件循环，稍后再启动
            pass
    
    async def get_or_create_session(self, session_id: Optional[str] = None) -> SessionAgent:
        """获取或创建会话Agent"""
        if session_id is None:
            session_id = self._generate_session_id()
        
        with self._lock:
            # 检查是否已存在
            if session_id in self.sessions:
                session_agent = self.sessions[session_id]
                session_agent.last_accessed = datetime.now()
                
                # 更新会话活动状态
                if self.state_manager:
                    self.state_manager.track_session_activity(session_id, {
                        'action': 'session_accessed',
                        'timestamp': datetime.now().isoformat()
                    })
                
                return session_agent
            
            # 如果使用数据库，尝试从数据库恢复会话
            if self.use_database and self.transaction_manager:
                try:
                    # 使用事务管理器安全地检查和恢复会话
                    with self.transaction_manager.transaction() as tx:
                        def check_session(session):
                            from langchain_qwen_agent.models.database import SessionModel
                            session = session.query(SessionModel).filter(
                                SessionModel.session_id == session_id
                            ).first()
                            return session
                        
                        db_session = tx.execute(check_session)
                        
                        if db_session:
                            # 从数据库恢复会话
                            session_agent = SessionAgent(session_id, self.config)
                            self.sessions[session_id] = session_agent
                            
                            logger.info(f"从数据库恢复会话Agent: {session_id}")
                            return session_agent
                            
                except Exception as e:
                    logger.warning(f"从数据库恢复会话失败: {str(e)}")
            elif self.use_database:
                # 回退到直接数据库访问
                try:
                    with self.db_manager.get_session_with_retry() as db:
                        from langchain_qwen_agent.models.database import SessionModel
                        db_session = db.query(SessionModel).filter(
                            SessionModel.session_id == session_id
                        ).first()
                        
                        if db_session:
                            session_agent = SessionAgent(session_id, self.config)
                            self.sessions[session_id] = session_agent
                            
                            logger.info(f"从数据库恢复会话Agent: {session_id}")
                            return session_agent
                            
                except Exception as e:
                    logger.warning(f"从数据库恢复会话失败: {str(e)}")
            
            # 检查会话数量限制
            if len(self.sessions) >= self.max_sessions:
                await self._cleanup_expired_sessions()
                
                # 如果清理后仍然超过限制，移除最旧的会话
                if len(self.sessions) >= self.max_sessions:
                    oldest_session_id = min(self.sessions.keys(), 
                                           key=lambda k: self.sessions[k].last_accessed)
                    await self._remove_session(oldest_session_id)
            
            # 创建新会话
            session_agent = SessionAgent(session_id, self.config)
            self.sessions[session_id] = session_agent
            
            # 更新会话状态
            if self.state_manager:
                self.state_manager.track_session_activity(session_id, {
                    'action': 'session_created',
                    'timestamp': datetime.now().isoformat()
                })
            
            logger.info(f"创建新会话Agent: {session_id}")
            return session_agent
    
    async def get_session(self, session_id: str) -> Optional[SessionAgent]:
        """获取现有会话Agent"""
        with self._lock:
            session_agent = self.sessions.get(session_id)
            if session_agent:
                # 检查是否过期
                if session_agent.is_expired(self.session_timeout):
                    await self._remove_session(session_id)
                    return None
                
                session_agent.last_accessed = datetime.now()
                return session_agent
            
            return None
    
    async def remove_session(self, session_id: str) -> bool:
        """移除会话"""
        return await self._remove_session(session_id)
    
    async def _remove_session(self, session_id: str) -> bool:
        """内部移除会话方法"""
        session_agent = self.sessions.pop(session_id, None)
        if session_agent:
            await session_agent.cleanup()
            logger.info(f"移除会话Agent: {session_id}")
            return True
        return False
    
    async def _cleanup_expired_sessions(self) -> int:
        """清理过期会话"""
        expired_sessions = []
        
        with self._lock:
            for session_id, session_agent in self.sessions.items():
                if session_agent.is_expired(self.session_timeout):
                    expired_sessions.append(session_id)
        
        # 清理过期会话
        for session_id in expired_sessions:
            await self._remove_session(session_id)
        
        if expired_sessions:
            logger.info(f"清理过期会话: {len(expired_sessions)}个")
        
        return len(expired_sessions)
    
    def _generate_session_id(self) -> str:
        """生成唯一的会话ID"""
        return f"session_{uuid.uuid4().hex[:16]}"
    
    async def get_all_sessions(self) -> Dict[str, SessionAgent]:
        """获取所有会话"""
        with self._lock:
            return self.sessions.copy()
    
    async def get_all_sessions_status(self) -> List[Dict[str, Any]]:
        """获取所有会话状态"""
        sessions_status = []
        
        with self._lock:
            for session_id, session_agent in self.sessions.items():
                try:
                    status = await session_agent.get_status()
                    sessions_status.append(status)
                except Exception as e:
                    logger.error(f"获取会话状态失败 {session_id}: {str(e)}")
                    sessions_status.append({
                        "session_id": session_id,
                        "status": "error",
                        "error": str(e)
                    })
        
        return sessions_status

    async def get_system_status(self) -> Dict[str, Any]:
        """获取系统状态，包括管理器统计和会话状态"""
        manager_stats = await self.get_manager_stats()
        sessions_status = await self.get_all_sessions_status()
        
        return {
            "status": "healthy",
            "manager_stats": manager_stats,
            "sessions": sessions_status
        }
    
    async def get_manager_stats(self) -> Dict[str, Any]:
        """获取管理器统计信息"""
        with self._lock:
            total_sessions = len(self.sessions)
            initialized_sessions = sum(1 for s in self.sessions.values() if s.is_initialized)
            total_messages = sum(s.message_count for s in self.sessions.values())
            
            stats = {
                "total_sessions": total_sessions,
                "initialized_sessions": initialized_sessions,
                "total_messages": total_messages,
                "max_sessions": self.max_sessions,
                "session_timeout": self.session_timeout,
                "active_sessions": list(self.sessions.keys()),
                "database_enabled": self.use_database
            }
            
            # 添加数据库统计信息
            if self.use_database and self.db_manager:
                try:
                    db_stats = self.db_manager.get_database_stats()
                    connection_stats = self.db_manager.get_connection_stats()
                    
                    stats.update({
                        "database_stats": db_stats,
                        "connection_stats": connection_stats
                    })
                except Exception as e:
                    logger.warning(f"获取数据库统计信息失败: {str(e)}")
            
            # 添加事务管理器统计信息
            if self.transaction_manager:
                try:
                    tx_stats = self.transaction_manager.get_transaction_stats()
                    stats["transaction_stats"] = tx_stats
                except Exception as e:
                    logger.warning(f"获取事务统计信息失败: {str(e)}")
            
            # 添加备份管理器统计信息
            if self.backup_manager:
                try:
                    backup_stats = self.backup_manager.get_backup_stats()
                    stats["backup_stats"] = backup_stats
                except Exception as e:
                    logger.warning(f"获取备份统计信息失败: {str(e)}")
            
            return stats
    
    async def create_database_backup(self, backup_type: str = "full") -> Optional[str]:
        """创建数据库备份"""
        if not self.backup_manager:
            logger.warning("备份管理器未启用")
            return None
        
        try:
            from langchain_qwen_agent.services.database_backup_manager import BackupType
            backup_type_enum = BackupType(backup_type.lower())
            backup_id = self.backup_manager.create_backup(backup_type_enum)
            logger.info(f"创建数据库备份: {backup_id}")
            return backup_id
        except Exception as e:
            logger.error(f"创建数据库备份失败: {str(e)}")
            return None
    
    async def restore_database_backup(self, backup_id: str) -> bool:
        """恢复数据库备份"""
        if not self.backup_manager:
            logger.warning("备份管理器未启用")
            return False
        
        try:
            success = self.backup_manager.restore_backup(backup_id)
            if success:
                logger.info(f"数据库备份恢复成功: {backup_id}")
                # 清理所有内存中的会话，强制从数据库重新加载
                await self._clear_all_memory_sessions()
            else:
                logger.error(f"数据库备份恢复失败: {backup_id}")
            return success
        except Exception as e:
            logger.error(f"恢复数据库备份失败: {str(e)}")
            return False
    
    async def cleanup_database(self, retention_days: int = 30) -> Dict[str, Any]:
        """清理数据库中的过期数据"""
        if not self.use_database or not self.db_manager:
            return {"success": False, "error": "数据库未启用"}
        
        try:
            result = {"success": True, "cleaned_items": {}}
            
            # 清理过期会话
            if self.transaction_manager:
                with self.transaction_manager.transaction() as tx:
                    def cleanup_sessions(session):
                        cleaned_sessions = self.db_manager.cleanup_expired_sessions(retention_days)
                        return cleaned_sessions
                    
                    cleaned_sessions = tx.execute(cleanup_sessions)
                    result["cleaned_items"]["sessions"] = cleaned_sessions
            else:
                cleaned_sessions = self.db_manager.cleanup_expired_sessions(retention_days)
                result["cleaned_items"]["sessions"] = cleaned_sessions
            
            # 清理旧备份
            if self.backup_manager:
                self.backup_manager.cleanup_old_backups()
                result["cleaned_items"]["backups"] = "completed"
            
            logger.info(f"数据库清理完成: {result}")
            return result
            
        except Exception as e:
            logger.error(f"数据库清理失败: {str(e)}")
            return {"success": False, "error": str(e)}
    
    async def optimize_database_performance(self) -> Dict[str, Any]:
        """优化数据库性能"""
        if not self.use_database or not self.db_manager:
            return {"success": False, "error": "数据库未启用"}
        
        try:
            result = {"success": True, "optimizations": []}
            
            # 检查连接池状态
            pool_status = self.db_manager.get_pool_status()
            if pool_status.get("busy_connections", 0) > pool_status.get("total_connections", 1) * 0.8:
                result["optimizations"].append("连接池使用率较高，建议增加连接池大小")
            
            # 检查事务统计
            if self.transaction_manager:
                tx_stats = self.transaction_manager.get_transaction_stats()
                if tx_stats.get("success_rate", 100) < 95:
                    result["optimizations"].append("事务成功率较低，建议检查数据库连接稳定性")
            
            # 执行数据库健康检查
            health_check = self.db_manager.health_check()
            if not health_check:
                result["optimizations"].append("数据库健康检查失败，建议检查数据库状态")
            
            logger.info(f"数据库性能优化检查完成: {result}")
            return result
            
        except Exception as e:
            logger.error(f"数据库性能优化失败: {str(e)}")
            return {"success": False, "error": str(e)}
    
    async def _clear_all_memory_sessions(self):
        """清理所有内存中的会话"""
        with self._lock:
            session_ids = list(self.sessions.keys())
        
        for session_id in session_ids:
            await self._remove_session(session_id)
        
        logger.info("清理所有内存会话完成")
    
    async def get_database_health(self) -> Dict[str, Any]:
        """获取数据库健康状态"""
        if not self.use_database or not self.db_manager:
            return {"healthy": False, "error": "数据库未启用"}
        
        try:
            health_check = self.db_manager.health_check()
            connection_stats = self.db_manager.get_connection_stats()
            
            return {
                "healthy": health_check,
                "connection_stats": connection_stats,
                "timestamp": datetime.now().isoformat()
            }
        except Exception as e:
            logger.error(f"获取数据库健康状态失败: {str(e)}")
            return {"healthy": False, "error": str(e)}
    
    async def shutdown(self):
        """关闭管理器"""
        # 停止清理任务
        if self._cleanup_task:
            self._cleanup_task.cancel()
        
        # 清理所有会话
        with self._lock:
            session_ids = list(self.sessions.keys())
        
        for session_id in session_ids:
            await self._remove_session(session_id)
        
        # 关闭数据库相关资源
        if self.transaction_manager:
            self.transaction_manager.close()
        
        if self.backup_manager:
            self.backup_manager.close()
        
        logger.info("会话Agent管理器已关闭")