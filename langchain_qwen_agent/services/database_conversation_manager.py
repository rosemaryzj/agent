"""基于数据库的对话管理器实现"""

import uuid
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from loguru import logger
from sqlalchemy.orm import Session
from sqlalchemy.exc import SQLAlchemyError

from langchain_qwen_agent.core.interfaces import BaseConversationManager
from langchain_qwen_agent.models.message import Message, ConversationSession, MessageRole, MessageType
from langchain_qwen_agent.models.database import (
    DatabaseManager, SessionModel, MessageModel, MemoryModel,
    MessageRoleEnum, MessageTypeEnum, MemoryTypeEnum, get_database_manager
)
from langchain_qwen_agent.core.exceptions import ValidationException
from langchain_qwen_agent.services.session_state_manager import (
    SessionStateManager, SessionStatus, get_session_state_manager
)
from dataclasses import dataclass
from typing import Set

@dataclass
class ConversationContext:
    """对话上下文"""
    session_id: str
    current_topic: Optional[str] = None
    entities: Set[str] = None
    intent: Optional[str] = None
    
    def __post_init__(self):
        if self.entities is None:
            self.entities = set()
from langchain_qwen_agent.helpers.content_helper import detect_topic_from_content


class DatabaseConversationManager(BaseConversationManager):
    """基于数据库的对话管理器"""
    
    def __init__(self, database_manager: Optional[DatabaseManager] = None, 
                 session_timeout: int = 3600, max_sessions: int = 10000):
        """
        初始化数据库对话管理器
        
        Args:
            database_manager: 数据库管理器实例
            session_timeout: 会话超时时间(秒)
            max_sessions: 最大会话数量
        """
        self.db_manager = database_manager or get_database_manager()
        if not self.db_manager:
            raise ValueError("数据库管理器未初始化")
        
        self.session_timeout = session_timeout
        self.max_sessions = max_sessions
        
        # 初始化会话状态管理器
        self.state_manager = get_session_state_manager()
        
        # 确保数据库表已初始化
        self.db_manager.initialize()
        
        logger.info(f"数据库对话管理器初始化完成，超时时间: {session_timeout}秒，最大会话数: {max_sessions}")
    
    def create_session(self, session_id: str = None, user_id: Optional[str] = None) -> ConversationSession:
        """
        创建新的对话会话
        
        Args:
            session_id: 会话ID，如果为None则自动生成
            user_id: 用户ID
            
        Returns:
            ConversationSession: 新创建的会话对象
        """
        if session_id is None:
            session_id = self._generate_session_id()
        
        with self.db_manager.get_session() as db:
            try:
                # 检查会话是否已存在
                existing_session = db.query(SessionModel).filter(
                    SessionModel.session_id == session_id
                ).first()
                
                if existing_session:
                    logger.warning(f"会话已存在，返回现有会话: {session_id}")
                    return self._convert_to_conversation_session(existing_session, db)
                
                # 检查会话数量限制
                active_count = db.query(SessionModel).filter(
                    SessionModel.is_active == True
                ).count()
                
                if active_count >= self.max_sessions:
                    self._cleanup_expired_sessions(db)
                    
                    # 重新检查
                    active_count = db.query(SessionModel).filter(
                        SessionModel.is_active == True
                    ).count()
                    
                    if active_count >= self.max_sessions:
                        # 删除最旧的会话
                        oldest_session = db.query(SessionModel).filter(
                            SessionModel.is_active == True
                        ).order_by(SessionModel.last_active.asc()).first()
                        
                        if oldest_session:
                            db.delete(oldest_session)
                            logger.warning(f"删除最旧会话以释放空间: {oldest_session.session_id}")
                
                # 创建新会话
                db_session = SessionModel(
                    session_id=session_id,
                    user_id=user_id,
                    created_at=datetime.now(),
                    last_active=datetime.now(),
                    context={},
                    metadata={},
                    is_active=True
                )
                
                db.add(db_session)
                
                db.commit()
                
                logger.info(f"创建新会话: {session_id}")
                return self._convert_to_conversation_session(db_session, db)
                
            except SQLAlchemyError as e:
                db.rollback()
                logger.error(f"创建会话失败: {str(e)}")
                raise ValidationException(f"创建会话失败: {str(e)}")
    
    def get_session(self, session_id: str) -> Optional[ConversationSession]:
        """
        获取现有会话
        
        Args:
            session_id: 会话ID
            
        Returns:
            ConversationSession: 会话对象，如果不存在则返回None
        """
        with self.db_manager.get_session() as db:
            try:
                db_session = db.query(SessionModel).filter(
                    SessionModel.session_id == session_id,
                    SessionModel.is_active == True
                ).first()
                
                if not db_session:
                    return None
                
                # 检查是否过期
                if self._is_session_expired(db_session):
                    self._deactivate_session(db, session_id)
                    return None
                
                # 更新最后活跃时间
                db_session.update_last_active()
                db.commit()
                
                # 跟踪会话活动
                if self.state_manager:
                    self.state_manager.track_session_activity(session_id, {
                        'action': 'session_accessed',
                        'timestamp': datetime.now().isoformat()
                    })
                
                return self._convert_to_conversation_session(db_session, db)
                
            except SQLAlchemyError as e:
                logger.error(f"获取会话失败: {str(e)}")
                return None
    
    def add_message(self, session_id: str, message: Message) -> bool:
        """
        添加消息到会话
        
        Args:
            session_id: 会话ID
            message: 消息对象
            
        Returns:
            bool: 是否成功添加
        """
        with self.db_manager.get_session() as db:
            try:
                # 检查会话是否存在
                db_session = db.query(SessionModel).filter(
                    SessionModel.session_id == session_id,
                    SessionModel.is_active == True
                ).first()
                
                if not db_session:
                    logger.warning(f"会话不存在: {session_id}")
                    return False
                
                # 创建消息记录
                db_message = MessageModel(
                    message_id=message.message_id or f"msg_{uuid.uuid4().hex[:16]}",
                    session_id=session_id,
                    role=MessageRoleEnum(message.role.value),
                    content=message.content,
                    message_type=MessageTypeEnum(message.message_type.value),
                    timestamp=message.timestamp,
                    meta_data=message.metadata
                )
                
                db.add(db_message)
                
                # 更新会话最后活跃时间
                db_session.update_last_active()
                
                db.commit()
                
                # 跟踪会话活动
                if self.state_manager:
                    self.state_manager.track_session_activity(session_id, {
                        'action': 'message_added',
                        'role': message.role.value,
                        'timestamp': datetime.now().isoformat()
                    })
                
                logger.debug(f"添加消息到会话 {session_id}: {message.role.value}")
                return True
                
            except SQLAlchemyError as e:
                db.rollback()
                logger.error(f"添加消息失败: {str(e)}")
                return False
    
    async def get_conversation_history(self, session_id: str, limit: Optional[int] = None) -> List[Message]:
        """
        获取对话历史
        
        Args:
            session_id: 会话ID
            limit: 限制返回的消息数量
            
        Returns:
            List[Message]: 消息列表
        """
        with self.db_manager.get_session() as db:
            try:
                query = db.query(MessageModel).filter(
                    MessageModel.session_id == session_id
                ).order_by(MessageModel.timestamp.asc())
                
                if limit and limit > 0:
                    # 获取最近的消息
                    query = query.offset(max(0, query.count() - limit))
                
                db_messages = query.all()
                
                messages = []
                for db_msg in db_messages:
                    message = Message(
                        role=MessageRole(db_msg.role.value),
                        content=db_msg.content,
                        message_type=MessageType(db_msg.message_type.value),
                        timestamp=db_msg.timestamp,
                        session_id=db_msg.session_id,
                        message_id=db_msg.message_id,
                        metadata=db_msg.meta_data or {}
                    )
                    messages.append(message)
                
                return messages
                
            except SQLAlchemyError as e:
                logger.error(f"获取对话历史失败: {str(e)}")
                return []
    
    def update_context(self, session_id: str, message: str, response: str) -> None:
        """
        更新对话上下文
        
        Args:
            session_id: 会话ID
            message: 用户消息
            response: 助手回复
        """
        with self.db_manager.get_session() as db:
            try:
                db_session = db.query(SessionModel).filter(
                    SessionModel.session_id == session_id
                ).first()
                
                if db_session:
                    # 更新上下文信息
                    context = db_session.context or {}
                    context.update({
                        'last_message': message,
                        'last_response': response,
                        'last_update': datetime.now().isoformat()
                    })
                    
                    db_session.context = context
                    db_session.update_last_active()
                    
                    db.commit()
                    
                    logger.debug(f"更新对话上下文: {session_id}")
                
            except SQLAlchemyError as e:
                db.rollback()
                logger.error(f"更新对话上下文失败: {str(e)}")
    
    def remove_session(self, session_id: str) -> bool:
        """
        删除会话
        
        Args:
            session_id: 会话ID
            
        Returns:
            bool: 是否成功删除
        """
        with self.db_manager.get_session() as db:
            try:
                db_session = db.query(SessionModel).filter(
                    SessionModel.session_id == session_id
                ).first()
                
                if db_session:
                    db.delete(db_session)  # 级联删除相关的消息和记忆
                    db.commit()
                    
                    logger.info(f"删除会话: {session_id}")
                    return True
                
                return False
                
            except SQLAlchemyError as e:
                db.rollback()
                logger.error(f"删除会话失败: {str(e)}")
                return False
    
    def clear_session_messages(self, session_id: str) -> int:
        """
        清空会话消息
        
        Args:
            session_id: 会话ID
            
        Returns:
            int: 删除的消息数量
        """
        with self.db_manager.get_session() as db:
            try:
                count = db.query(MessageModel).filter(
                    MessageModel.session_id == session_id
                ).delete()
                
                db.commit()
                
                logger.info(f"清空会话 {session_id} 的消息，删除 {count} 条")
                return count
                
            except SQLAlchemyError as e:
                db.rollback()
                logger.error(f"清空会话消息失败: {str(e)}")
                return 0
    
    def get_all_sessions(self) -> List[str]:
        """
        获取所有活跃会话ID
        
        Returns:
            List[str]: 会话ID列表
        """
        with self.db_manager.get_session() as db:
            try:
                sessions = db.query(SessionModel.session_id).filter(
                    SessionModel.is_active == True
                ).all()
                
                return [session[0] for session in sessions]
                
            except SQLAlchemyError as e:
                logger.error(f"获取所有会话失败: {str(e)}")
                return []
    
    def get_active_sessions_count(self) -> int:
        """
        获取活跃会话数量
        
        Returns:
            int: 活跃会话数量
        """
        with self.db_manager.get_session() as db:
            try:
                return db.query(SessionModel).filter(
                    SessionModel.is_active == True
                ).count()
                
            except SQLAlchemyError as e:
                logger.error(f"获取活跃会话数量失败: {str(e)}")
                return 0
    
    def get_active_sessions(self, user_id: str, limit: Optional[int] = None) -> List[ConversationSession]:
        """
        获取用户的活跃会话
        
        Args:
            user_id: 用户ID
            limit: 限制返回数量
            
        Returns:
            List[ConversationSession]: 活跃会话列表
        """
        with self.db_manager.get_session() as db:
            try:
                query = db.query(SessionModel).filter(
                    SessionModel.user_id == user_id,
                    SessionModel.is_active == True
                ).order_by(SessionModel.last_active.desc())
                
                if limit:
                    query = query.limit(limit)
                
                db_sessions = query.all()
                
                sessions = []
                for db_session in db_sessions:
                    session = self._convert_to_conversation_session(db_session, db)
                    sessions.append(session)
                
                return sessions
                
            except SQLAlchemyError as e:
                logger.error(f"获取活跃会话失败: {str(e)}")
                return []
    
    
    def cleanup_expired_sessions(self, retention_days: int = 30) -> int:
        """
        清理过期会话
        
        Args:
            retention_days: 保留天数
            
        Returns:
            int: 清理的会话数量
        """
        return self.db_manager.cleanup_expired_sessions(retention_days)
    
    def _generate_session_id(self) -> str:
        """生成唯一的会话ID"""
        return f"session_{uuid.uuid4().hex[:16]}"
    
    def _is_session_expired(self, db_session: SessionModel) -> bool:
        """检查会话是否过期"""
        if self.session_timeout <= 0:
            return False
        
        age_seconds = (datetime.now() - db_session.last_active).total_seconds()
        return age_seconds > self.session_timeout
    
    def _deactivate_session(self, db: Session, session_id: str) -> None:
        """停用会话"""
        try:
            db.query(SessionModel).filter(
                SessionModel.session_id == session_id
            ).update({'is_active': False})
            
            db.commit()
            logger.info(f"停用过期会话: {session_id}")
            
        except SQLAlchemyError as e:
            db.rollback()
            logger.error(f"停用会话失败: {str(e)}")
    
    def _cleanup_expired_sessions(self, db: Session) -> None:
        """清理过期会话"""
        if self.session_timeout <= 0:
            return
        
        try:
            expire_time = datetime.now() - timedelta(seconds=self.session_timeout)
            
            count = db.query(SessionModel).filter(
                SessionModel.last_active < expire_time,
                SessionModel.is_active == True
            ).update({'is_active': False})
            
            if count > 0:
                db.commit()
                logger.info(f"停用 {count} 个过期会话")
            
        except SQLAlchemyError as e:
            db.rollback()
            logger.error(f"清理过期会话失败: {str(e)}")
    
    def restore_session(self, session_id: str) -> Optional[ConversationSession]:
        """
        恢复会话状态，包括所有历史消息和上下文
        
        Args:
            session_id: 会话ID
            
        Returns:
            ConversationSession: 恢复的会话对象，如果不存在则返回None
        """
        with self.db_manager.get_session() as db:
            try:
                # 查找会话，包括非活跃的会话
                db_session = db.query(SessionModel).filter(
                    SessionModel.session_id == session_id
                ).first()
                
                if not db_session:
                    logger.warning(f"会话不存在，无法恢复: {session_id}")
                    return None
                
                # 如果会话是非活跃的，重新激活
                if not db_session.is_active:
                    db_session.is_active = True
                    db_session.last_active = datetime.now()
                    db.commit()
                    logger.info(f"重新激活会话: {session_id}")
                
                # 转换为ConversationSession对象
                session = self._convert_to_conversation_session(db_session, db)
                
                logger.info(f"成功恢复会话: {session_id}, 消息数: {len(session.messages)}")
                return session
                
            except SQLAlchemyError as e:
                logger.error(f"恢复会话失败: {str(e)}")
                return None
    
    def sync_session_state(self, session_id: str, state_data: Dict[str, Any]) -> bool:
        """
        同步会话状态数据
        
        Args:
            session_id: 会话ID
            state_data: 状态数据
            
        Returns:
            bool: 是否同步成功
        """
        with self.db_manager.get_session() as db:
            try:
                db_session = db.query(SessionModel).filter(
                    SessionModel.session_id == session_id
                ).first()
                
                if not db_session:
                    logger.warning(f"会话不存在，无法同步状态: {session_id}")
                    return False
                
                # 更新上下文和元数据
                if 'context' in state_data:
                    current_context = db_session.context or {}
                    current_context.update(state_data['context'])
                    db_session.context = current_context
                
                if 'metadata' in state_data:
                    current_metadata = db_session.meta_data or {}
                    current_metadata.update(state_data['metadata'])
                    db_session.meta_data = current_metadata
                
                # 更新最后活跃时间
                db_session.last_active = datetime.now()
                
                db.commit()
                
                logger.debug(f"同步会话状态成功: {session_id}")
                return True
                
            except SQLAlchemyError as e:
                db.rollback()
                logger.error(f"同步会话状态失败: {str(e)}")
                return False
    
    def get_session_lifecycle_info(self, session_id: str) -> Optional[Dict[str, Any]]:
        """
        获取会话生命周期信息
        
        Args:
            session_id: 会话ID
            
        Returns:
            Dict[str, Any]: 生命周期信息
        """
        with self.db_manager.get_session() as db:
            try:
                db_session = db.query(SessionModel).filter(
                    SessionModel.session_id == session_id
                ).first()
                
                if not db_session:
                    return None
                
                # 计算会话持续时间
                duration = (db_session.last_active - db_session.created_at).total_seconds()
                
                # 获取消息统计
                message_count = db.query(MessageModel).filter(
                    MessageModel.session_id == session_id
                ).count()
                
                # 获取最新消息时间
                latest_message = db.query(MessageModel).filter(
                    MessageModel.session_id == session_id
                ).order_by(MessageModel.timestamp.desc()).first()
                
                # 计算会话状态
                if not db_session.is_active:
                    status = "inactive"
                elif self._is_session_expired(db_session):
                    status = "expired"
                else:
                    status = "active"
                
                return {
                    'session_id': session_id,
                    'status': status,
                    'created_at': db_session.created_at.isoformat(),
                    'last_active': db_session.last_active.isoformat(),
                    'duration_seconds': duration,
                    'message_count': message_count,
                    'latest_message_time': latest_message.timestamp.isoformat() if latest_message else None,
                    'user_id': db_session.user_id,
                    'is_active': db_session.is_active
                }
                
            except SQLAlchemyError as e:
                logger.error(f"获取会话生命周期信息失败: {str(e)}")
                return None
    
    def batch_update_sessions(self, session_updates: List[Dict[str, Any]]) -> int:
        """
        批量更新会话
        
        Args:
            session_updates: 会话更新列表，每个元素包含session_id和更新数据
            
        Returns:
            int: 成功更新的会话数量
        """
        updated_count = 0
        
        with self.db_manager.get_session() as db:
            try:
                for update_data in session_updates:
                    session_id = update_data.get('session_id')
                    if not session_id:
                        continue
                    
                    db_session = db.query(SessionModel).filter(
                        SessionModel.session_id == session_id
                    ).first()
                    
                    if db_session:
                        # 更新字段
                        if 'context' in update_data:
                            db_session.context = update_data['context']
                        if 'metadata' in update_data:
                            db_session.meta_data = update_data['metadata']
                        if 'is_active' in update_data:
                            db_session.is_active = update_data['is_active']
                        
                        db_session.last_active = datetime.now()
                        updated_count += 1
                
                db.commit()
                logger.info(f"批量更新 {updated_count} 个会话")
                return updated_count
                
            except SQLAlchemyError as e:
                db.rollback()
                logger.error(f"批量更新会话失败: {str(e)}")
                return 0
    
    def _convert_to_conversation_session(self, db_session: SessionModel, db: Session) -> ConversationSession:
        """将数据库会话转换为ConversationSession对象"""
        # 获取会话消息
        db_messages = db.query(MessageModel).filter(
            MessageModel.session_id == db_session.session_id
        ).order_by(MessageModel.timestamp.asc()).all()
        
        messages = []
        for db_msg in db_messages:
            message = Message(
                role=MessageRole(db_msg.role.value),
                content=db_msg.content,
                message_type=MessageType(db_msg.message_type.value),
                timestamp=db_msg.timestamp,
                session_id=db_msg.session_id,
                message_id=db_msg.message_id,
                metadata=db_msg.meta_data or {}
            )
            messages.append(message)
        
        # 创建ConversationSession对象
        session = ConversationSession(
            session_id=db_session.session_id,
            messages=messages,
            context=db_session.context or {},
            created_at=db_session.created_at,
            last_active=db_session.last_active,
            user_id=db_session.user_id,
            metadata=db_session.meta_data or {}
        )
        
        return session
    
    def get_stats(self) -> Dict[str, Any]:
        """
        获取对话管理器统计信息
        
        Returns:
            Dict[str, Any]: 统计信息
        """
        try:
            with self.db_manager.get_session() as db:
                # 获取总会话数
                total_sessions = db.query(SessionModel).count()
                
                # 获取活跃会话数
                active_sessions = db.query(SessionModel).filter(
                    SessionModel.is_active == True
                ).count()
                
                # 获取总消息数
                total_messages = db.query(MessageModel).count()
                
                # 获取最近24小时的消息数
                from datetime import datetime, timedelta
                recent_cutoff = datetime.now() - timedelta(hours=24)
                recent_messages = db.query(MessageModel).filter(
                    MessageModel.timestamp >= recent_cutoff
                ).count()
                
                return {
                    "total_sessions": total_sessions,
                    "active_sessions": active_sessions,
                    "total_messages": total_messages,
                    "recent_messages_24h": recent_messages,
                    "session_timeout": self.session_timeout,
                    "max_sessions": self.max_sessions,
                    "database_enabled": True
                }
                
        except Exception as e:
            logger.error(f"获取统计信息失败: {str(e)}")
            return {
                "total_sessions": 0,
                "active_sessions": 0,
                "total_messages": 0,
                "recent_messages_24h": 0,
                "session_timeout": self.session_timeout,
                "max_sessions": self.max_sessions,
                "database_enabled": False,
                "error": str(e)
            }
    
    async def get_conversation_context(self, session_id: str) -> Optional[ConversationContext]:
        """
        获取对话上下文
        
        Args:
            session_id: 会话ID
            
        Returns:
            Optional[ConversationContext]: 对话上下文，如果不存在则返回None
        """
        try:
            with self.db_manager.get_session() as db:
                # 获取会话信息
                db_session = db.query(SessionModel).filter(
                    SessionModel.session_id == session_id
                ).first()
                
                if not db_session:
                    return None
                
                # 获取最近的消息来分析上下文
                recent_messages = db.query(MessageModel).filter(
                    MessageModel.session_id == session_id
                ).order_by(MessageModel.timestamp.desc()).limit(10).all()
                
                # 创建基本的对话上下文
                context = ConversationContext(session_id=session_id)
                
                # 从会话元数据中恢复上下文信息
                if db_session.context:
                    context.current_topic = db_session.context.get('current_topic')
                    context.previous_topics = db_session.context.get('previous_topics', [])
                    context.user_intent = db_session.context.get('user_intent')
                    context.key_entities = db_session.context.get('key_entities', {})
                    context.follow_up_questions = db_session.context.get('follow_up_questions', [])
                
                # 如果没有上下文信息，尝试从最近的消息中推断
                if not context.current_topic and recent_messages:
                    # 简单的话题检测
                    latest_content = " ".join([msg.content for msg in recent_messages[:3]])
                    context.current_topic = detect_topic_from_content(latest_content)
                
                return context
                
        except Exception as e:
            logger.error(f"获取对话上下文失败 {session_id}: {str(e)}")
            return None
    
    def _detect_topic_from_content(self, content: str) -> Optional[str]:
        """从内容中检测话题"""
        content_lower = content.lower()
        
        # 话题关键词映射
        topic_keywords = {
            'programming': ['代码', '编程', '程序', 'code', 'programming', 'function', 'class'],
            'data_science': ['数据', '分析', '机器学习', 'data', 'analysis', 'ml', 'ai'],
            'web_development': ['网站', '前端', '后端', 'web', 'frontend', 'backend', 'html', 'css'],
            'database': ['数据库', 'sql', 'mysql', 'postgresql', 'mongodb'],
            'system': ['系统', '服务器', '部署', 'system', 'server', 'deployment'],
            'general': ['帮助', '问题', '如何', 'help', 'question', 'how']
        }
        
        for topic, keywords in topic_keywords.items():
            if any(keyword in content_lower for keyword in keywords):
                return topic
        
        return 'general'