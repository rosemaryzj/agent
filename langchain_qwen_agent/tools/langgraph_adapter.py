"""LangGraph工具适配器 - 将现有工具转换为LangGraph兼容格式"""

from typing import Dict, Any, List, Optional, Callable
from loguru import logger

try:
    from langchain_core.tools import tool, BaseTool as LangChainBaseTool
    from langchain_core.tools.base import ToolException as LangChainToolException
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    logger.warning("LangGraph不可用，工具适配器将不可用")

from langchain_qwen_agent.tools.base_tool import BaseToolImpl, ToolResult
from langchain_qwen_agent.core.exceptions import ToolException


class LangGraphToolAdapter:
    """LangGraph工具适配器"""
    
    def __init__(self):
        """初始化适配器"""
        self.adapted_tools: Dict[str, Callable] = {}
        logger.info("LangGraph工具适配器初始化完成")
    
    def adapt_tool(self, base_tool: BaseToolImpl) -> Optional[Callable]:
        """
        将BaseToolImpl转换为LangGraph工具
        
        Args:
            base_tool: 基础工具实例
            
        Returns:
            Optional[Callable]: LangGraph兼容的工具函数
        """
        if not LANGGRAPH_AVAILABLE:
            logger.warning("LangGraph不可用，无法适配工具")
            return None
        
        try:
            tool_name = base_tool.name
            tool_description = base_tool.description
            
            # 获取工具参数schema
            schema = base_tool.get_schema()
            parameters = schema.get("parameters", {}).get("properties", {})
            required_params = schema.get("parameters", {}).get("required", [])
            
            # 动态创建工具函数
            async def tool_function(**kwargs) -> str:
                """
                动态生成的LangGraph工具函数
                """
                try:
                    logger.debug(f"LangGraph工具 {tool_name} 收到参数: {kwargs}")
                    
                    # 执行原始工具
                    result = await base_tool.execute(**kwargs)
                    
                    if result.success:
                        return str(result.result)
                    else:
                        return f"工具执行失败: {result.error}"
                        
                except Exception as e:
                    logger.error(f"工具 {tool_name} 执行异常: {str(e)}")
                    return f"工具执行异常: {str(e)}"
            
            # 设置函数元数据
            tool_function.__name__ = tool_name
            tool_function.__doc__ = tool_description
            
            # 使用@tool装饰器创建LangGraph工具
            langgraph_tool = tool(tool_function)
            
            # 缓存适配后的工具
            self.adapted_tools[tool_name] = langgraph_tool
            
            logger.debug(f"成功适配工具: {tool_name}")
            return langgraph_tool
            
        except Exception as e:
            logger.error(f"适配工具 {base_tool.name} 失败: {str(e)}")
            return None
    
    def adapt_tools(self, base_tools: List[BaseToolImpl]) -> List[Callable]:
        """
        批量适配工具
        
        Args:
            base_tools: 基础工具列表
            
        Returns:
            List[Callable]: LangGraph兼容的工具函数列表
        """
        adapted_tools = []
        
        for base_tool in base_tools:
            adapted_tool = self.adapt_tool(base_tool)
            if adapted_tool:
                adapted_tools.append(adapted_tool)
        
        logger.info(f"成功适配 {len(adapted_tools)}/{len(base_tools)} 个工具")
        return adapted_tools
    
    def get_adapted_tool(self, tool_name: str) -> Optional[Callable]:
        """
        获取已适配的工具
        
        Args:
            tool_name: 工具名称
            
        Returns:
            Optional[Callable]: 适配后的工具函数
        """
        return self.adapted_tools.get(tool_name)
    
    def get_all_adapted_tools(self) -> List[Callable]:
        """
        获取所有已适配的工具
        
        Returns:
            List[Callable]: 所有适配后的工具函数
        """
        return list(self.adapted_tools.values())
    
    def clear_cache(self):
        """清理缓存"""
        self.adapted_tools.clear()
        logger.info("工具适配器缓存已清理")


class LangGraphToolRegistry:
    """LangGraph工具注册器"""
    
    def __init__(self):
        """初始化注册器"""
        self.adapter = LangGraphToolAdapter()
        self.tools: Dict[str, Callable] = {}
        logger.info("LangGraph工具注册器初始化完成")
    
    def register_base_tool(self, base_tool: BaseToolImpl) -> bool:
        """
        注册基础工具
        
        Args:
            base_tool: 基础工具实例
            
        Returns:
            bool: 注册是否成功
        """
        try:
            adapted_tool = self.adapter.adapt_tool(base_tool)
            if adapted_tool:
                self.tools[base_tool.name] = adapted_tool
                logger.info(f"成功注册工具: {base_tool.name}")
                return True
            else:
                logger.warning(f"工具适配失败: {base_tool.name}")
                return False
        except Exception as e:
            logger.error(f"注册工具失败: {base_tool.name}, 错误: {str(e)}")
            return False
    
    def register_base_tools(self, base_tools: List[BaseToolImpl]) -> int:
        """
        批量注册基础工具
        
        Args:
            base_tools: 基础工具列表
            
        Returns:
            int: 成功注册的工具数量
        """
        success_count = 0
        for base_tool in base_tools:
            if self.register_base_tool(base_tool):
                success_count += 1
        
        logger.info(f"批量注册完成: {success_count}/{len(base_tools)} 个工具")
        return success_count
    
    def get_tool(self, tool_name: str) -> Optional[Callable]:
        """
        获取工具
        
        Args:
            tool_name: 工具名称
            
        Returns:
            Optional[Callable]: 工具函数
        """
        return self.tools.get(tool_name)
    
    def get_all_tools(self) -> List[Callable]:
        """
        获取所有工具
        
        Returns:
            List[Callable]: 所有工具函数
        """
        return list(self.tools.values())
    
    def get_tool_names(self) -> List[str]:
        """
        获取所有工具名称
        
        Returns:
            List[str]: 工具名称列表
        """
        return list(self.tools.keys())
    
    def remove_tool(self, tool_name: str) -> bool:
        """
        移除工具
        
        Args:
            tool_name: 工具名称
            
        Returns:
            bool: 移除是否成功
        """
        if tool_name in self.tools:
            del self.tools[tool_name]
            logger.info(f"成功移除工具: {tool_name}")
            return True
        else:
            logger.warning(f"工具不存在: {tool_name}")
            return False
    
    def clear_all_tools(self):
        """清理所有工具"""
        self.tools.clear()
        self.adapter.clear_cache()
        logger.info("所有工具已清理")
    
    def get_registry_stats(self) -> Dict[str, Any]:
        """
        获取注册器统计信息
        
        Returns:
            Dict[str, Any]: 统计信息
        """
        return {
            "total_tools": len(self.tools),
            "tool_names": list(self.tools.keys()),
            "langgraph_available": LANGGRAPH_AVAILABLE
        }


# 全局工具注册器实例
langgraph_tool_registry = LangGraphToolRegistry()


def create_langgraph_tool_from_base(base_tool: BaseToolImpl) -> Optional[Callable]:
    """
    便捷函数：从基础工具创建LangGraph工具
    
    Args:
        base_tool: 基础工具实例
        
    Returns:
        Optional[Callable]: LangGraph兼容的工具函数
    """
    adapter = LangGraphToolAdapter()
    return adapter.adapt_tool(base_tool)


def register_base_tools_to_langgraph(base_tools: List[BaseToolImpl]) -> List[Callable]:
    """
    便捷函数：将基础工具批量注册到LangGraph
    
    Args:
        base_tools: 基础工具列表
        
    Returns:
        List[Callable]: LangGraph兼容的工具函数列表
    """
    global langgraph_tool_registry
    langgraph_tool_registry.register_base_tools(base_tools)
    return langgraph_tool_registry.get_all_tools()