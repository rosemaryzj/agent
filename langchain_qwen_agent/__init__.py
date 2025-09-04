"""
LangChain Qwen Agent - 基于LangChain和通义千问的AI智能体

一个功能完整的AI智能体，支持对话管理、工具调用、记忆存储等核心功能。
"""

__version__ = "0.1.0"
__author__ = "AI Assistant"

from .core.agent import AgentCore
from .models.config import AgentConfig, QwenConfig, MemoryConfig, ToolConfig
from .models.message import Message, ConversationSession

__all__ = [
    "AgentCore",
    "AgentConfig", 
    "QwenConfig",
    "MemoryConfig",
    "ToolConfig",
    "Message",
    "ConversationSession"
]