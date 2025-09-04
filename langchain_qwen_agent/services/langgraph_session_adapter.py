"""LangGraph会话适配器实现"""

from typing import Dict, Any, Optional
from datetime import datetime
from loguru import logger

from langchain_qwen_agent.models.config import AgentConfig


class LangGraphSessionAdapter:
    """LangGraph会话适配器"""
    
    def __init__(self, config: AgentConfig):
        """初始化LangGraph会话适配器"""
        self.config = config
        self.session_states: Dict[str, Dict[str, Any]] = {}
        logger.info("LangGraph会话适配器初始化完成")
    
    async def update_session_state(self, session_id: str, user_message: str, assistant_response: str) -> None:
        """更新会话状态"""
        if session_id not in self.session_states:
            self.session_states[session_id] = {
                "created_at": datetime.now(),
                "message_count": 0,
                "last_activity": datetime.now()
            }
        
        state = self.session_states[session_id]
        state["message_count"] += 2  # 用户消息 + 助手回复
        state["last_activity"] = datetime.now()
        state["last_user_message"] = user_message
        state["last_assistant_response"] = assistant_response
        
        logger.debug(f"更新LangGraph会话状态: {session_id}")
    
    async def get_session_context(self, session_id: str) -> Dict[str, Any]:
        """获取会话上下文"""
        if session_id not in self.session_states:
            return {}
        
        state = self.session_states[session_id]
        return {
            "session_id": session_id,
            "created_at": state.get("created_at"),
            "message_count": state.get("message_count", 0),
            "last_activity": state.get("last_activity"),
            "last_user_message": state.get("last_user_message"),
            "last_assistant_response": state.get("last_assistant_response")
        }
    
    def get_session_state(self, session_id: str) -> Optional[Dict[str, Any]]:
        """获取会话状态"""
        return self.session_states.get(session_id)
    
    def clear_session_state(self, session_id: str) -> bool:
        """清除会话状态"""
        if session_id in self.session_states:
            del self.session_states[session_id]
            logger.info(f"清除LangGraph会话状态: {session_id}")
            return True
        return False
    
    def get_all_sessions(self) -> Dict[str, Dict[str, Any]]:
        """获取所有会话状态"""
        return self.session_states.copy()
    
    def clear_session(self, session_id: str) -> bool:
        """清除指定会话"""
        return self.clear_session_state(session_id)
    
    def cleanup_expired_sessions(self, max_age_hours: int = 24) -> int:
        """清理过期会话"""
        from datetime import timedelta
        
        cutoff_time = datetime.now() - timedelta(hours=max_age_hours)
        expired_sessions = []
        
        for session_id, state in self.session_states.items():
            if state.get("last_activity", datetime.min) < cutoff_time:
                expired_sessions.append(session_id)
        
        for session_id in expired_sessions:
            del self.session_states[session_id]
        
        if expired_sessions:
            logger.info(f"清理了 {len(expired_sessions)} 个过期的LangGraph会话")
        
        return len(expired_sessions)