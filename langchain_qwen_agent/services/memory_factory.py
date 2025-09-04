"""记忆管理器工厂"""

from typing import Optional
from loguru import logger

from langchain_qwen_agent.core.interfaces import BaseMemoryManager
from langchain_qwen_agent.core.config_manager import get_config_manager
from langchain_qwen_agent.models.config import AgentConfig, MemoryConfig
from langchain_qwen_agent.services.database_memory_manager import DatabaseMemoryManager
from langchain_qwen_agent.models.database import get_database_manager


def create_memory_manager(config: Optional[AgentConfig] = None) -> BaseMemoryManager:
    """
    创建数据库记忆管理器
    
    Args:
        config: 智能体配置（保留兼容性，暂未使用）
        
    Returns:
        BaseMemoryManager: 数据库记忆管理器实例
    """
    config_manager = get_config_manager()
    
    try:
        # 创建数据库记忆管理器
        db_manager = get_database_manager()
        memory_config = config_manager.get_memory_config()
        max_memories = memory_config.get('max_memories_per_session', 1000)
        
        logger.info("使用数据库记忆管理器")
        return DatabaseMemoryManager(
            database_manager=db_manager,
            max_memories_per_session=max_memories
        )
    except Exception as e:
        logger.error(f"创建数据库记忆管理器失败: {str(e)}，使用默认配置")
        return DatabaseMemoryManager()


def get_memory_manager(config: Optional[AgentConfig] = None) -> BaseMemoryManager:
    """
    获取记忆管理器实例（别名函数）
    
    Args:
        config: 智能体配置
        
    Returns:
        BaseMemoryManager: 记忆管理器实例
    """
    return create_memory_manager(config)