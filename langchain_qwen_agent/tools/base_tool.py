"""基础工具类定义"""

import asyncio
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field
from loguru import logger

from langchain_qwen_agent.core.interfaces import BaseTool
from langchain_qwen_agent.core.exceptions import ToolException


class ToolParameter(BaseModel):
    """工具参数定义"""
    
    name: str = Field(..., description="参数名称")
    type: str = Field(..., description="参数类型")
    description: str = Field(..., description="参数描述")
    required: bool = Field(default=True, description="是否必需")
    default: Any = Field(default=None, description="默认值")
    enum: Optional[List[Any]] = Field(default=None, description="枚举值")
    
    def validate_value(self, value: Any) -> Any:
        """
        验证参数值
        
        Args:
            value: 参数值
            
        Returns:
            Any: 验证后的值
            
        Raises:
            ToolException: 参数验证失败
        """
        if value is None:
            if self.required:
                raise ToolException(f"必需参数 {self.name} 不能为空")
            return self.default
        
        # 类型验证
        if self.type == "string" and not isinstance(value, str):
            try:
                value = str(value)
            except Exception:
                raise ToolException(f"参数 {self.name} 必须是字符串类型")
        
        elif self.type == "integer" and not isinstance(value, int):
            try:
                value = int(value)
            except Exception:
                raise ToolException(f"参数 {self.name} 必须是整数类型")
        
        elif self.type == "number" and not isinstance(value, (int, float)):
            try:
                value = float(value)
            except Exception:
                raise ToolException(f"参数 {self.name} 必须是数字类型")
        
        elif self.type == "boolean" and not isinstance(value, bool):
            if isinstance(value, str):
                value = value.lower() in ("true", "1", "yes", "on")
            else:
                value = bool(value)
        
        # 枚举值验证
        if self.enum and value not in self.enum:
            raise ToolException(f"参数 {self.name} 的值必须是 {self.enum} 中的一个")
        
        return value


class ToolResult(BaseModel):
    """工具执行结果"""
    
    success: bool = Field(..., description="是否成功")
    result: Any = Field(default=None, description="执行结果")
    error: Optional[str] = Field(default=None, description="错误信息")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="元数据")
    
    @classmethod
    def success_result(cls, result: Any, **metadata) -> "ToolResult":
        """创建成功结果"""
        return cls(success=True, result=result, metadata=metadata)
    
    @classmethod
    def error_result(cls, error: str, **metadata) -> "ToolResult":
        """创建错误结果"""
        return cls(success=False, error=error, metadata=metadata)


class BaseToolImpl(BaseTool):
    """基础工具实现"""
    
    def __init__(self):
        self.parameters: List[ToolParameter] = []
        self._setup_parameters()
    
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
    
    @property
    def version(self) -> str:
        """工具版本"""
        return "1.0.0"
    
    @property
    def category(self) -> str:
        """工具分类"""
        return "general"
    
    def _setup_parameters(self) -> None:
        """设置工具参数，子类可重写"""
        pass
    
    def add_parameter(self, name: str, type: str, description: str, 
                     required: bool = True, default: Any = None, 
                     enum: Optional[List[Any]] = None) -> None:
        """
        添加工具参数
        
        Args:
            name: 参数名称
            type: 参数类型
            description: 参数描述
            required: 是否必需
            default: 默认值
            enum: 枚举值
        """
        parameter = ToolParameter(
            name=name,
            type=type,
            description=description,
            required=required,
            default=default,
            enum=enum
        )
        self.parameters.append(parameter)
    
    def validate_parameters(self, **kwargs) -> Dict[str, Any]:
        """
        验证工具参数
        
        Args:
            **kwargs: 输入参数
            
        Returns:
            Dict[str, Any]: 验证后的参数
            
        Raises:
            ToolException: 参数验证失败
        """
        validated_params = {}
        
        for param in self.parameters:
            value = kwargs.get(param.name)
            validated_value = param.validate_value(value)
            validated_params[param.name] = validated_value
        
        # 检查是否有未定义的参数
        extra_params = set(kwargs.keys()) - {p.name for p in self.parameters}
        if extra_params:
            logger.warning(f"工具 {self.name} 收到未定义的参数: {extra_params}")
        
        return validated_params
    
    async def execute(self, **kwargs) -> ToolResult:
        """
        执行工具
        
        Args:
            **kwargs: 工具参数
            
        Returns:
            ToolResult: 执行结果
        """
        try:
            # 验证参数
            validated_params = self.validate_parameters(**kwargs)
            
            # 执行工具逻辑
            result = await self._execute_impl(**validated_params)
            
            logger.debug(f"工具 {self.name} 执行成功")
            return ToolResult.success_result(result)
            
        except ToolException as e:
            logger.error(f"工具 {self.name} 执行失败: {str(e)}")
            return ToolResult.error_result(str(e))
        except Exception as e:
            logger.error(f"工具 {self.name} 执行异常: {str(e)}")
            return ToolResult.error_result(f"工具执行异常: {str(e)}")
    
    @abstractmethod
    async def _execute_impl(self, **kwargs) -> Any:
        """
        工具具体实现，子类必须重写
        
        Args:
            **kwargs: 验证后的参数
            
        Returns:
            Any: 执行结果
        """
        pass
    
    def get_schema(self) -> Dict[str, Any]:
        """
        获取工具模式定义
        
        Returns:
            Dict[str, Any]: 工具模式
        """
        properties = {}
        required = []
        
        for param in self.parameters:
            prop_def = {
                "type": param.type,
                "description": param.description
            }
            
            if param.enum:
                prop_def["enum"] = param.enum
            
            if param.default is not None:
                prop_def["default"] = param.default
            
            properties[param.name] = prop_def
            
            if param.required:
                required.append(param.name)
        
        return {
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "category": self.category,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required
            }
        }
    
    def __str__(self) -> str:
        return f"{self.name} ({self.description})"
    
    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}: {self.name}>"


class AsyncToolWrapper:
    """异步工具包装器，用于包装同步工具"""
    
    def __init__(self, sync_tool: BaseTool):
        self.sync_tool = sync_tool
    
    @property
    def name(self) -> str:
        return self.sync_tool.name
    
    @property
    def description(self) -> str:
        return self.sync_tool.description
    
    async def execute(self, **kwargs) -> Any:
        """异步执行同步工具"""
        loop = asyncio.get_event_loop()
        
        # 在线程池中执行同步工具
        if asyncio.iscoroutinefunction(self.sync_tool.execute):
            return await self.sync_tool.execute(**kwargs)
        else:
            return await loop.run_in_executor(None, self.sync_tool.execute, **kwargs)
    
    def get_schema(self) -> Dict[str, Any]:
        """获取工具模式"""
        if hasattr(self.sync_tool, 'get_schema'):
            return self.sync_tool.get_schema()
        else:
            return {
                "name": self.name,
                "description": self.description,
                "parameters": {"type": "object", "properties": {}, "required": []}
            }