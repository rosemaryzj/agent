"""消息和对话相关数据模型"""

from datetime import datetime
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field, validator
from enum import Enum


class MessageRole(str, Enum):
    """消息角色枚举"""
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


class MessageType(str, Enum):
    """消息类型枚举"""
    TEXT = "text"
    IMAGE = "image"
    FILE = "file"
    STRUCTURED = "structured"


class Message(BaseModel):
    """消息模型"""
    
    role: MessageRole = Field(..., description="消息角色")
    content: str = Field(..., description="消息内容")
    message_type: MessageType = Field(default=MessageType.TEXT, description="消息类型")
    timestamp: datetime = Field(default_factory=datetime.now, description="时间戳")
    session_id: str = Field(..., description="会话ID")
    message_id: Optional[str] = Field(default=None, description="消息ID")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="元数据")
    
    @validator('content')
    def validate_content(cls, v):
        if not v or len(v.strip()) == 0:
            raise ValueError("消息内容不能为空")
        return v.strip()
    
    @validator('session_id')
    def validate_session_id(cls, v):
        if not v or len(v.strip()) == 0:
            raise ValueError("会话ID不能为空")
        return v.strip()
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "role": self.role.value,
            "content": self.content,
            "message_type": self.message_type.value,
            "timestamp": self.timestamp.isoformat(),
            "session_id": self.session_id,
            "message_id": self.message_id,
            "metadata": self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Message":
        """从字典创建消息"""
        if isinstance(data.get("timestamp"), str):
            data["timestamp"] = datetime.fromisoformat(data["timestamp"])
        return cls(**data)


class ConversationSession(BaseModel):
    """对话会话模型"""
    
    session_id: str = Field(..., description="会话ID")
    messages: List[Message] = Field(default_factory=list, description="消息列表")
    context: Dict[str, Any] = Field(default_factory=dict, description="会话上下文")
    created_at: datetime = Field(default_factory=datetime.now, description="创建时间")
    last_active: datetime = Field(default_factory=datetime.now, description="最后活跃时间")
    user_id: Optional[str] = Field(default=None, description="用户ID")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="会话元数据")
    
    @validator('session_id')
    def validate_session_id(cls, v):
        if not v or len(v.strip()) == 0:
            raise ValueError("会话ID不能为空")
        return v.strip()
    
    def add_message(self, message: Message) -> None:
        """添加消息到会话"""
        if message.session_id != self.session_id:
            raise ValueError("消息会话ID与当前会话不匹配")
        
        self.messages.append(message)
        self.last_active = datetime.now()
    
    def get_messages_by_role(self, role: MessageRole) -> List[Message]:
        """根据角色获取消息"""
        return [msg for msg in self.messages if msg.role == role]
    
    def clear_messages(self) -> None:
        """清空消息历史"""
        self.messages.clear()
        self.last_active = datetime.now()
    
    def update_context(self, key: str, value: Any) -> None:
        """更新会话上下文"""
        self.context[key] = value
        self.last_active = datetime.now()
    
    def get_context(self, key: str, default: Any = None) -> Any:
        """获取会话上下文"""
        return self.context.get(key, default)
    
    def is_expired(self, timeout_seconds: int) -> bool:
        """检查会话是否过期"""
        if timeout_seconds <= 0:
            return False
        
        elapsed = (datetime.now() - self.last_active).total_seconds()
        return elapsed > timeout_seconds
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "session_id": self.session_id,
            "messages": [msg.to_dict() for msg in self.messages],
            "context": self.context,
            "created_at": self.created_at.isoformat(),
            "last_active": self.last_active.isoformat(),
            "user_id": self.user_id,
            "metadata": self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConversationSession":
        """从字典创建会话"""
        # 转换时间戳
        if isinstance(data.get("created_at"), str):
            data["created_at"] = datetime.fromisoformat(data["created_at"])
        if isinstance(data.get("last_active"), str):
            data["last_active"] = datetime.fromisoformat(data["last_active"])
        
        # 转换消息列表
        if "messages" in data:
            data["messages"] = [Message.from_dict(msg) for msg in data["messages"]]
        
        return cls(**data)