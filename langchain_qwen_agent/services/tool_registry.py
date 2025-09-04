"""工具注册器实现"""

import asyncio
import time
from typing import Dict, List, Any, Optional, Type, Callable
from loguru import logger

from langchain_qwen_agent.core.interfaces import BaseToolRegistry, BaseTool
from langchain_qwen_agent.tools.base_tool import BaseToolImpl, AsyncToolWrapper, ToolResult
from langchain_qwen_agent.core.exceptions import ToolException


class ToolRegistry(BaseToolRegistry):
    """工具注册器实现"""
    
    def __init__(self, timeout: float = 30.0):
        """
        初始化工具注册器
        
        Args:
            timeout: 工具执行超时时间(秒)
        """
        self.tools: Dict[str, BaseTool] = {}
        self.tool_metadata: Dict[str, Dict[str, Any]] = {}
        self.timeout = timeout
        
        logger.info(f"工具注册器初始化完成，超时时间: {timeout}秒")
    
    def register_tool(self, name: str, tool: BaseTool) -> None:
        """
        注册工具
        
        Args:
            name: 工具名称
            tool: 工具实例
            
        Raises:
            ToolException: 工具名称冲突或工具无效
        """
        if name in self.tools:
            raise ToolException(f"工具名称已存在: {name}")
        
        # 验证工具
        self._validate_tool(tool)
        
        # 包装同步工具为异步工具
        if not asyncio.iscoroutinefunction(tool.execute):
            tool = AsyncToolWrapper(tool)
        
        self.tools[name] = tool
        
        # 存储工具元数据
        self.tool_metadata[name] = {
            "name": name,
            "description": tool.description,
            "registered_at": time.time(),
            "call_count": 0,
            "success_count": 0,
            "error_count": 0,
            "total_execution_time": 0.0
        }
        
        logger.info(f"工具注册成功: {name}")
    
    def register_tool_class(self, tool_class: Type[BaseToolImpl]) -> None:
        """
        注册工具类
        
        Args:
            tool_class: 工具类
        """
        tool_instance = tool_class()
        self.register_tool(tool_instance.name, tool_instance)
    
    def register_function_as_tool(self, name: str, description: str, 
                                func: Callable, **tool_kwargs) -> None:
        """
        将函数注册为工具
        
        Args:
            name: 工具名称
            description: 工具描述
            func: 函数
            **tool_kwargs: 工具额外参数
        """
        class FunctionTool(BaseToolImpl):
            @property
            def name(self) -> str:
                return name
            
            @property
            def description(self) -> str:
                return description
            
            async def _execute_impl(self, **kwargs) -> Any:
                if asyncio.iscoroutinefunction(func):
                    return await func(**kwargs)
                else:
                    loop = asyncio.get_event_loop()
                    return await loop.run_in_executor(None, func, **kwargs)
        
        tool = FunctionTool()
        
        # 设置参数（如果提供）
        if 'parameters' in tool_kwargs:
            for param_def in tool_kwargs['parameters']:
                tool.add_parameter(**param_def)
        
        self.register_tool(name, tool)
    
    def unregister_tool(self, name: str) -> bool:
        """
        注销工具
        
        Args:
            name: 工具名称
            
        Returns:
            bool: 是否成功注销
        """
        if name in self.tools:
            del self.tools[name]
            del self.tool_metadata[name]
            logger.info(f"工具注销成功: {name}")
            return True
        
        logger.warning(f"尝试注销不存在的工具: {name}")
        return False
    
    async def call_tool(self, name: str, **kwargs) -> Any:
        """
        调用指定工具
        
        Args:
            name: 工具名称
            **kwargs: 工具参数
            
        Returns:
            Any: 工具执行结果
            
        Raises:
            ToolException: 工具不存在或执行失败
        """
        if name not in self.tools:
            raise ToolException(f"工具不存在: {name}")
        
        tool = self.tools[name]
        metadata = self.tool_metadata[name]
        
        # 更新调用统计
        metadata["call_count"] += 1
        
        start_time = asyncio.get_event_loop().time()
        
        try:
            # 执行工具（带超时）
            result = await asyncio.wait_for(
                tool.execute(**kwargs),
                timeout=self.timeout
            )
            
            execution_time = asyncio.get_event_loop().time() - start_time
            
            # 更新统计信息
            metadata["total_execution_time"] += execution_time
            
            if isinstance(result, ToolResult):
                if result.success:
                    metadata["success_count"] += 1
                    logger.debug(f"工具 {name} 执行成功，耗时: {execution_time:.3f}秒")
                    return result.result
                else:
                    metadata["error_count"] += 1
                    raise ToolException(f"工具执行失败: {result.error}")
            else:
                metadata["success_count"] += 1
                logger.debug(f"工具 {name} 执行成功，耗时: {execution_time:.3f}秒")
                return result
                
        except asyncio.TimeoutError:
            metadata["error_count"] += 1
            raise ToolException(f"工具 {name} 执行超时 ({self.timeout}秒)")
        except Exception as e:
            metadata["error_count"] += 1
            execution_time = asyncio.get_event_loop().time() - start_time
            metadata["total_execution_time"] += execution_time
            
            logger.error(f"工具 {name} 执行异常: {str(e)}")
            raise ToolException(f"工具执行异常: {str(e)}")
    
    def get_available_tools(self) -> List[str]:
        """
        获取可用工具列表
        
        Returns:
            List[str]: 工具名称列表
        """
        return list(self.tools.keys())
    
    def get_tool(self, name: str) -> Optional[BaseTool]:
        """
        获取指定工具实例
        
        Args:
            name: 工具名称
            
        Returns:
            Optional[BaseTool]: 工具实例，如果不存在则返回None
        """
        return self.tools.get(name)
    
    def get_tool_info(self, name: str) -> Optional[Dict[str, Any]]:
        """
        获取工具信息
        
        Args:
            name: 工具名称
            
        Returns:
            Optional[Dict[str, Any]]: 工具信息
        """
        if name not in self.tools:
            return None
        
        tool = self.tools[name]
        metadata = self.tool_metadata[name]
        
        info = {
            "name": name,
            "description": tool.description,
            "metadata": metadata.copy()
        }
        
        # 添加工具模式信息
        if hasattr(tool, 'get_schema'):
            info["schema"] = tool.get_schema()
        
        return info
    
    def get_all_tools_info(self) -> Dict[str, Dict[str, Any]]:
        """
        获取所有工具信息
        
        Returns:
            Dict[str, Dict[str, Any]]: 所有工具信息
        """
        return {name: self.get_tool_info(name) for name in self.tools.keys()}
    
    def get_tools_by_category(self, category: str) -> List[str]:
        """
        根据分类获取工具
        
        Args:
            category: 工具分类
            
        Returns:
            List[str]: 工具名称列表
        """
        matching_tools = []
        
        for name, tool in self.tools.items():
            if hasattr(tool, 'category') and tool.category == category:
                matching_tools.append(name)
        
        return matching_tools
    
    def search_tools(self, query: str) -> List[str]:
        """
        搜索工具
        
        Args:
            query: 搜索关键词
            
        Returns:
            List[str]: 匹配的工具名称列表
        """
        query_lower = query.lower()
        matching_tools = []
        
        for name, tool in self.tools.items():
            # 在工具名称和描述中搜索
            if (query_lower in name.lower() or 
                query_lower in tool.description.lower()):
                matching_tools.append(name)
        
        return matching_tools
    
    def get_registry_stats(self) -> Dict[str, Any]:
        """
        获取注册器统计信息
        
        Returns:
            Dict[str, Any]: 统计信息
        """
        total_calls = sum(meta["call_count"] for meta in self.tool_metadata.values())
        total_successes = sum(meta["success_count"] for meta in self.tool_metadata.values())
        total_errors = sum(meta["error_count"] for meta in self.tool_metadata.values())
        total_time = sum(meta["total_execution_time"] for meta in self.tool_metadata.values())
        
        return {
            "total_tools": len(self.tools),
            "total_calls": total_calls,
            "total_successes": total_successes,
            "total_errors": total_errors,
            "success_rate": total_successes / total_calls if total_calls > 0 else 0.0,
            "total_execution_time": total_time,
            "average_execution_time": total_time / total_calls if total_calls > 0 else 0.0,
            "timeout": self.timeout
        }
    
    def reset_tool_stats(self, name: Optional[str] = None) -> None:
        """
        重置工具统计信息
        
        Args:
            name: 工具名称，如果为None则重置所有工具
        """
        if name is None:
            # 重置所有工具
            for metadata in self.tool_metadata.values():
                metadata.update({
                    "call_count": 0,
                    "success_count": 0,
                    "error_count": 0,
                    "total_execution_time": 0.0
                })
            logger.info("所有工具统计信息已重置")
        else:
            # 重置指定工具
            if name in self.tool_metadata:
                self.tool_metadata[name].update({
                    "call_count": 0,
                    "success_count": 0,
                    "error_count": 0,
                    "total_execution_time": 0.0
                })
                logger.info(f"工具 {name} 统计信息已重置")
    
    def _validate_tool(self, tool: BaseTool) -> None:
        """
        验证工具
        
        Args:
            tool: 工具实例
            
        Raises:
            ToolException: 工具验证失败
        """
        if not hasattr(tool, 'name') or not tool.name:
            raise ToolException("工具必须有有效的名称")
        
        if not hasattr(tool, 'description') or not tool.description:
            raise ToolException("工具必须有有效的描述")
        
        if not hasattr(tool, 'execute') or not callable(tool.execute):
            raise ToolException("工具必须有可调用的execute方法")
    
    def set_timeout(self, timeout: float) -> None:
        """
        设置工具执行超时时间
        
        Args:
            timeout: 超时时间(秒)
        """
        self.timeout = timeout
        logger.info(f"工具执行超时时间已设置为: {timeout}秒")
    
    def is_tool_available(self, name: str) -> bool:
        """
        检查工具是否可用
        
        Args:
            name: 工具名称
            
        Returns:
            bool: 工具是否可用
        """
        return name in self.tools