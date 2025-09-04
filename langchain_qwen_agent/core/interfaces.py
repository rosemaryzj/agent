"""核心接口定义"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List
from langchain_qwen_agent.models.message import Message
from langchain_qwen_agent.models.task import Task, TaskResult
from langchain_qwen_agent.models.memory import Memory


class BaseLLM(ABC):
    """大语言模型基础接口"""
    
    @abstractmethod
    async def generate(self, prompt: str, **kwargs) -> str:
        """生成文本回复"""
        pass
    
    @abstractmethod
    async def chat(self, messages: List[Message]) -> str:
        """多轮对话"""
        pass


class BaseConversationManager(ABC):
    """对话管理器接口"""
    
    @abstractmethod
    def create_session(self, session_id: str) -> Any:
        """创建新的对话会话"""
        pass
    
    @abstractmethod
    def get_session(self, session_id: str) -> Any:
        """获取现有会话"""
        pass
    
    @abstractmethod
    def update_context(self, session_id: str, message: str, response: str) -> None:
        """更新对话上下文"""
        pass


class BaseTool(ABC):
    """工具基础接口"""
    
    @property
    @abstractmethod
    def name(self) -> str:
        """工具名称"""
        pass
    
    @property
    @abstractmethod
    def description(self) -> str:
        """工具描述"""
        pass
    
    @abstractmethod
    async def execute(self, **kwargs) -> Any:
        """执行工具"""
        pass


class BaseToolRegistry(ABC):
    """工具注册器接口"""
    
    @abstractmethod
    def register_tool(self, name: str, tool: BaseTool) -> None:
        """注册工具"""
        pass
    
    @abstractmethod
    async def call_tool(self, name: str, **kwargs) -> Any:
        """调用指定工具"""
        pass
    
    @abstractmethod
    def get_available_tools(self) -> List[str]:
        """获取可用工具列表"""
        pass


class BaseMemoryManager(ABC):
    """记忆管理器接口"""
    
    @abstractmethod
    async def store_memory(self, session_id: str, content: str, memory_type: str) -> None:
        """存储记忆"""
        pass
    
    @abstractmethod
    async def retrieve_memory(self, session_id: str, query: str) -> List[Memory]:
        """检索相关记忆"""
        pass
    
    @abstractmethod
    async def clear_session_memory(self, session_id: str) -> None:
        """清理会话记忆"""
        pass

    async def apply_memory_strategies(self, session_id):
        pass

    @abstractmethod
    async def get_memory_health_report(self) -> Dict[str, Any]:
        """获取记忆健康报告"""
        pass

    @abstractmethod
    async def optimize_memory_performance(self) -> Dict[str, Any]:
        """优化记忆性能"""
        pass


class BaseAgent(ABC):
    """智能体基础接口"""
    
    @abstractmethod
    async def process_message(self, message: str, session_id: str) -> str:
        """处理用户消息并返回回复"""
        pass
    
    @abstractmethod
    async def execute_task(self, task: Task) -> TaskResult:
        """执行复杂任务"""
        pass