"""文件处理器工厂实现"""

import os
import mimetypes
from pathlib import Path
from typing import Dict, Any, Optional, Type, List
from abc import ABC, abstractmethod
from loguru import logger

from langchain_qwen_agent.core.exceptions import ToolException


class BaseFileProcessor(ABC):
    """文件处理器基类"""
    
    def __init__(self, allowed_paths: Optional[List[str]] = None, max_file_size: int = 100 * 1024 * 1024):
        """
        初始化文件处理器
        
        Args:
            allowed_paths: 允许访问的路径列表
            max_file_size: 最大文件大小（字节，默认100MB）
        """
        self.allowed_paths = allowed_paths or ["./"]
        self.max_file_size = max_file_size
    
    @property
    @abstractmethod
    def supported_extensions(self) -> List[str]:
        """支持的文件扩展名列表"""
        pass
    
    @property
    @abstractmethod
    def supported_mime_types(self) -> List[str]:
        """支持的MIME类型列表"""
        pass
    
    @property
    @abstractmethod
    def processor_name(self) -> str:
        """处理器名称"""
        pass
    
    @abstractmethod
    async def extract_content(self, file_path: str, **kwargs) -> Dict[str, Any]:
        """
        提取文件内容
        
        Args:
            file_path: 文件路径
            **kwargs: 额外参数
            
        Returns:
            Dict[str, Any]: 提取的内容和元数据
        """
        pass
    
    def validate_file(self, file_path: str) -> Dict[str, Any]:
        """
        验证文件是否可以处理
        
        Args:
            file_path: 文件路径
            
        Returns:
            Dict[str, Any]: 验证结果
        """
        # 检查文件是否存在
        if not os.path.exists(file_path):
            return {
                "valid": False,
                "error": f"文件不存在: {file_path}",
                "suggestions": [
                    "检查文件路径是否正确",
                    "确认文件名拼写无误"
                ]
            }
        
        # 检查是否为文件
        if not os.path.isfile(file_path):
            return {
                "valid": False,
                "error": f"路径不是文件: {file_path}",
                "suggestions": ["请提供有效的文件路径"]
            }
        
        # 检查文件大小
        file_size = os.path.getsize(file_path)
        if file_size > self.max_file_size:
            return {
                "valid": False,
                "error": f"文件过大: {self._format_file_size(file_size)}，最大支持: {self._format_file_size(self.max_file_size)}",
                "suggestions": [
                    "使用较小的文件",
                    "压缩文件大小"
                ]
            }
        
        # 检查文件扩展名
        file_ext = Path(file_path).suffix.lower()
        if file_ext not in self.supported_extensions:
            return {
                "valid": False,
                "error": f"不支持的文件格式: {file_ext}",
                "suggestions": [
                    f"支持的格式: {', '.join(self.supported_extensions)}",
                    "请转换文件格式后重试"
                ]
            }
        
        # 检查MIME类型
        mime_type, _ = mimetypes.guess_type(file_path)
        if mime_type and mime_type not in self.supported_mime_types:
            logger.warning(f"MIME类型 {mime_type} 可能不被完全支持")
        
        # 检查文件权限
        if not os.access(file_path, os.R_OK):
            return {
                "valid": False,
                "error": f"无法读取文件: {file_path}",
                "suggestions": ["检查文件访问权限"]
            }
        
        # 检查路径权限
        if not self._is_path_allowed(file_path):
            return {
                "valid": False,
                "error": f"文件路径不在允许的访问范围内: {file_path}",
                "suggestions": [
                    f"允许的路径: {', '.join(self.allowed_paths)}",
                    "请使用相对路径或联系管理员"
                ]
            }
        
        return {"valid": True}
    
    def _is_path_allowed(self, file_path: str) -> bool:
        """检查路径是否被允许"""
        normalized_path = os.path.normpath(os.path.abspath(file_path))
        
        for allowed_path in self.allowed_paths:
            allowed_abs_path = os.path.normpath(os.path.abspath(allowed_path))
            if normalized_path.startswith(allowed_abs_path):
                return True
        return False
    
    def _format_file_size(self, size: int) -> str:
        """格式化文件大小"""
        for unit in ['B', 'KB', 'MB', 'GB']:
            if size < 1024.0:
                return f"{size:.1f} {unit}"
            size /= 1024.0
        return f"{size:.1f} TB"
    
    def get_file_info(self, file_path: str) -> Dict[str, Any]:
        """获取文件基本信息"""
        try:
            stat = os.stat(file_path)
            mime_type, _ = mimetypes.guess_type(file_path)
            
            return {
                "name": os.path.basename(file_path),
                "path": file_path,
                "size": stat.st_size,
                "size_formatted": self._format_file_size(stat.st_size),
                "extension": Path(file_path).suffix.lower(),
                "mime_type": mime_type,
                "created_time": stat.st_ctime,
                "modified_time": stat.st_mtime,
                "processor": self.processor_name
            }
        except Exception as e:
            logger.error(f"获取文件信息失败: {e}")
            return {
                "name": os.path.basename(file_path),
                "path": file_path,
                "error": str(e)
            }


class DefaultFileProcessor(BaseFileProcessor):
    """默认文件处理器，用于处理未知类型的文件"""
    
    @property
    def supported_extensions(self) -> List[str]:
        return [".txt", ".log", ".md", ".json", ".xml", ".csv"]
    
    @property
    def supported_mime_types(self) -> List[str]:
        return ["text/plain", "text/markdown", "application/json", "text/xml", "text/csv"]
    
    @property
    def processor_name(self) -> str:
        return "default_text_processor"
    
    async def extract_content(self, file_path: str, **kwargs) -> Dict[str, Any]:
        """提取文本文件内容"""
        encoding = kwargs.get("encoding", "utf-8")
        max_lines = kwargs.get("max_lines", 1000)
        
        try:
            with open(file_path, 'r', encoding=encoding) as f:
                lines = []
                for i, line in enumerate(f):
                    if i >= max_lines:
                        break
                    lines.append(line.rstrip('\n\r'))
                
                content = '\n'.join(lines)
                
                return {
                    "success": True,
                    "content": content,
                    "content_type": "text",
                    "lines_read": len(lines),
                    "encoding": encoding,
                    "file_info": self.get_file_info(file_path),
                    "metadata": {
                        "processor": self.processor_name,
                        "extraction_method": "text_read",
                        "truncated": i >= max_lines
                    }
                }
        except UnicodeDecodeError as e:
            return {
                "success": False,
                "error": f"文件编码错误: {str(e)}",
                "suggestions": [
                    f"尝试使用其他编码，如 'gbk', 'latin-1', 'utf-16'",
                    "检查文件是否为二进制文件"
                ]
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"文件读取失败: {str(e)}",
                "suggestions": [
                    "检查文件是否损坏",
                    "确认文件权限设置"
                ]
            }


class FileProcessorFactory:
    """文件处理器工厂类"""
    
    def __init__(self):
        """初始化文件处理器工厂"""
        self._processors: Dict[str, Type[BaseFileProcessor]] = {}
        self._mime_type_mapping: Dict[str, Type[BaseFileProcessor]] = {}
        self._default_processor = DefaultFileProcessor
        
        # 注册默认处理器
        self.register_processor(DefaultFileProcessor)
    
    def register_processor(self, processor_class: Type[BaseFileProcessor]) -> None:
        """
        注册文件处理器
        
        Args:
            processor_class: 处理器类
        """
        # 创建临时实例以获取支持的类型
        temp_instance = processor_class()
        
        # 注册扩展名映射
        for ext in temp_instance.supported_extensions:
            self._processors[ext.lower()] = processor_class
            logger.debug(f"注册文件处理器 {processor_class.__name__} 用于扩展名 {ext}")
        
        # 注册MIME类型映射
        for mime_type in temp_instance.supported_mime_types:
            self._mime_type_mapping[mime_type] = processor_class
            logger.debug(f"注册文件处理器 {processor_class.__name__} 用于MIME类型 {mime_type}")
    
    def get_processor(self, file_path: str, **kwargs) -> BaseFileProcessor:
        """
        根据文件路径获取合适的处理器
        
        Args:
            file_path: 文件路径
            **kwargs: 处理器初始化参数
            
        Returns:
            BaseFileProcessor: 文件处理器实例
        """
        # 获取文件扩展名
        file_ext = Path(file_path).suffix.lower()
        
        # 首先尝试根据扩展名匹配
        if file_ext in self._processors:
            processor_class = self._processors[file_ext]
            logger.debug(f"根据扩展名 {file_ext} 选择处理器 {processor_class.__name__}")
            return processor_class(**kwargs)
        
        # 尝试根据MIME类型匹配
        mime_type, _ = mimetypes.guess_type(file_path)
        if mime_type and mime_type in self._mime_type_mapping:
            processor_class = self._mime_type_mapping[mime_type]
            logger.debug(f"根据MIME类型 {mime_type} 选择处理器 {processor_class.__name__}")
            return processor_class(**kwargs)
        
        # 使用默认处理器
        logger.debug(f"使用默认处理器处理文件 {file_path}")
        return self._default_processor(**kwargs)
    
    def get_supported_extensions(self) -> List[str]:
        """获取所有支持的文件扩展名"""
        return list(self._processors.keys())
    
    def get_supported_mime_types(self) -> List[str]:
        """获取所有支持的MIME类型"""
        return list(self._mime_type_mapping.keys())
    
    def get_processor_info(self) -> Dict[str, Any]:
        """获取处理器信息"""
        processors_info = {}
        
        # 收集所有唯一的处理器类
        unique_processors = set(self._processors.values())
        unique_processors.update(self._mime_type_mapping.values())
        
        for processor_class in unique_processors:
            temp_instance = processor_class()
            processors_info[processor_class.__name__] = {
                "name": temp_instance.processor_name,
                "supported_extensions": temp_instance.supported_extensions,
                "supported_mime_types": temp_instance.supported_mime_types
            }
        
        return {
            "registered_processors": processors_info,
            "total_extensions": len(self._processors),
            "total_mime_types": len(self._mime_type_mapping)
        }
    
    def can_process(self, file_path: str) -> bool:
        """
        检查是否可以处理指定文件
        
        Args:
            file_path: 文件路径
            
        Returns:
            bool: 是否可以处理
        """
        file_ext = Path(file_path).suffix.lower()
        mime_type, _ = mimetypes.guess_type(file_path)
        
        return (file_ext in self._processors or 
                (mime_type and mime_type in self._mime_type_mapping))


# 全局文件处理器工厂实例
_global_file_processor_factory: Optional[FileProcessorFactory] = None


def get_file_processor_factory() -> FileProcessorFactory:
    """
    获取全局文件处理器工厂实例
    
    Returns:
        FileProcessorFactory: 文件处理器工厂实例
    """
    global _global_file_processor_factory
    
    if _global_file_processor_factory is None:
        _global_file_processor_factory = FileProcessorFactory()
    
    return _global_file_processor_factory


def reset_file_processor_factory() -> None:
    """重置全局文件处理器工厂实例"""
    global _global_file_processor_factory
    _global_file_processor_factory = None