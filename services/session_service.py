#!/usr/bin/env python3
"""
会话服务模块
提供会话管理器的依赖注入服务
"""

from typing import Optional
from langchain_qwen_agent.services.session_agent_manager import SessionAgentManager
from main import load_config, setup_logging


class SessionService:
    """会话服务类，管理 SessionAgentManager 实例"""
    
    def __init__(self):
        self._session_manager: Optional[SessionAgentManager] = None
        self._initialized = False
    
    async def initialize(self) -> bool:
        """初始化会话管理器"""
        if self._initialized:
            return True
            
        try:
            print("初始化会话管理器...")
            
            # 加载配置
            config = load_config()
            
            # 设置日志
            setup_logging(config.logging_config)
            
            # 创建会话管理器
            session_timeout = getattr(config, 'session_timeout', 3600)  # 默认1小时
            max_sessions = getattr(config, 'max_sessions', 100)  # 默认100个会话
            
            self._session_manager = SessionAgentManager(
                config=config,
                session_timeout=session_timeout,
                max_sessions=max_sessions
            )
            
            self._initialized = True
            print(f"会话管理器初始化完成，超时时间: {session_timeout}秒，最大会话数: {max_sessions}")
            
            return True
            
        except Exception as e:
            print(f"会话管理器初始化失败: {str(e)}")
            self._session_manager = None
            self._initialized = False
            return False
    
    async def shutdown(self):
        """关闭会话管理器"""
        if self._session_manager:
            await self._session_manager.shutdown()
            self._session_manager = None
            self._initialized = False
    
    @property
    def session_manager(self) -> Optional[SessionAgentManager]:
        """获取会话管理器实例"""
        return self._session_manager
    
    @property
    def is_initialized(self) -> bool:
        """检查是否已初始化"""
        return self._initialized and self._session_manager is not None


# 全局会话服务实例
_session_service = SessionService()


def get_session_service() -> SessionService:
    """获取会话服务实例（用于依赖注入）"""
    return _session_service


def get_session_manager() -> Optional[SessionAgentManager]:
    """获取会话管理器实例（用于依赖注入）"""
    return _session_service.session_manager