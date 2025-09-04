"""内存对话管理器实现"""

from typing import Dict, Any, List, Optional
from datetime import datetime
from loguru import logger

from langchain_qwen_agent.core.interfaces import BaseConversationManager
from langchain_qwen_agent.models.message import Message, ConversationSession, MessageRole


class ConversationManager(BaseConversationManager):
    """内存对话管理器"""
    
    def __init__(self):
        """初始化内存对话管理器"""
        self.sessions: Dict[str, ConversationSession] = {}
        logger.info("内存对话管理器初始化完成")
    
    def create_session(self, session_id: str = None, user_id: Optional[str] = None) -> ConversationSession:
        """创建新的对话会话"""
        if session_id is None:
            import uuid
            session_id = str(uuid.uuid4())
        
        session = ConversationSession(
            session_id=session_id,
            messages=[],
            context={},
            created_at=datetime.now(),
            last_active=datetime.now(),
            user_id=user_id,
            metadata={}
        )
        
        self.sessions[session_id] = session
        logger.info(f"创建新会话: {session_id}")
        return session
    
    def get_session(self, session_id: str) -> Optional[ConversationSession]:
        """获取现有会话"""
        session = self.sessions.get(session_id)
        if session:
            session.last_active = datetime.now()
        return session
    
    def update_context(self, session_id: str, message: str, response: str) -> None:
        """更新对话上下文"""
        session = self.get_session(session_id)
        if not session:
            session = self.create_session(session_id)
        
        # 添加用户消息
        user_message = Message(
            role=MessageRole.USER,
            content=message,
            session_id=session_id,
            timestamp=datetime.now()
        )
        session.messages.append(user_message)
        
        # 添加助手回复
        assistant_message = Message(
            role=MessageRole.ASSISTANT,
            content=response,
            session_id=session_id,
            timestamp=datetime.now()
        )
        session.messages.append(assistant_message)
        
        session.last_active = datetime.now()
        logger.debug(f"更新会话上下文: {session_id}")
    
    def add_message(self, session_id: str, message: Message) -> bool:
        """添加消息到会话"""
        session = self.get_session(session_id)
        if not session:
            session = self.create_session(session_id)
        
        session.messages.append(message)
        session.last_active = datetime.now()
        return True
    
    def get_conversation_history(self, session_id: str, limit: int = 50) -> List[Message]:
        """获取对话历史"""
        session = self.get_session(session_id)
        if not session:
            return []
        
        return session.messages[-limit:] if limit > 0 else session.messages
    
    def clear_session(self, session_id: str) -> bool:
        """清除会话"""
        if session_id in self.sessions:
            del self.sessions[session_id]
            logger.info(f"清除会话: {session_id}")
            return True
        return False
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        total_sessions = len(self.sessions)
        total_messages = sum(len(session.messages) for session in self.sessions.values())
        
        return {
            "total_sessions": total_sessions,
            "active_sessions": total_sessions,
            "total_messages": total_messages,
            "recent_messages_24h": total_messages,  # 简化实现
            "database_enabled": False
        }