"""统一文件处理服务"""

import os
from typing import Dict, Any, List, Optional
from pathlib import Path
from loguru import logger

from langchain_qwen_agent.services.file_processor_factory import (
    get_file_processor_factory, BaseFileProcessor
)
from langchain_qwen_agent.services.pdf_processor import PDFProcessor
from langchain_qwen_agent.services.image_processor import ImageProcessor
from langchain_qwen_agent.services.document_processor import DocumentProcessor
from langchain_qwen_agent.services.file_content_indexer import get_file_content_indexer


class FileProcessingService:
    """统一文件处理服务"""
    
    def __init__(self, allowed_paths: Optional[List[str]] = None):
        """
        初始化文件处理服务
        
        Args:
            allowed_paths: 允许访问的路径列表
        """
        self.allowed_paths = allowed_paths or ["./", "./uploads"]
        self.factory = get_file_processor_factory()
        self.content_indexer = get_file_content_indexer()
        
        # 注册所有处理器
        self._register_processors()
    
    def _register_processors(self):
        """注册所有文件处理器"""
        try:
            # 注册PDF处理器
            self.factory.register_processor(PDFProcessor)
            logger.info("已注册PDF处理器")
            
            # 注册图片处理器
            self.factory.register_processor(ImageProcessor)
            logger.info("已注册图片处理器")
            
            # 注册文档处理器
            self.factory.register_processor(DocumentProcessor)
            logger.info("已注册文档处理器")
            
            logger.info(f"文件处理服务初始化完成，支持的扩展名: {self.factory.get_supported_extensions()}")
            
        except Exception as e:
            logger.error(f"注册文件处理器时出错: {e}")
    
    async def process_file(self, file_path: str, session_id: str, 
                          **kwargs) -> Dict[str, Any]:
        """
        处理文件
        
        Args:
            file_path: 文件路径
            session_id: 会话ID
            **kwargs: 处理参数
            
        Returns:
            Dict[str, Any]: 处理结果
        """
        try:
            # 检查文件是否存在
            if not os.path.exists(file_path):
                return {
                    "success": False,
                    "error": f"文件不存在: {file_path}",
                    "suggestions": [
                        "检查文件路径是否正确",
                        "确认文件名拼写无误"
                    ]
                }
            
            # 验证文件路径（只对存在的文件进行路径验证）
            if not self._is_path_allowed(file_path):
                return {
                    "success": False,
                    "error": f"文件路径不在允许的访问范围内: {file_path}",
                    "suggestions": [
                        f"允许的路径: {', '.join(self.allowed_paths)}",
                        "请使用相对路径或联系管理员"
                    ]
                }
            
            # 检查是否支持该文件类型
            if not self.factory.can_process(file_path):
                file_ext = Path(file_path).suffix.lower()
                return {
                    "success": False,
                    "error": f"不支持的文件格式: {file_ext}",
                    "suggestions": [
                        f"支持的格式: {', '.join(self.factory.get_supported_extensions())}",
                        "请转换文件格式后重试"
                    ]
                }
            
            # 如果启用了内容索引，使用索引器处理
            if self.content_indexer:
                return await self.content_indexer.process_and_index_file(
                    file_path, session_id, **kwargs
                )
            
            # 否则直接使用处理器
            processor = self.factory.get_processor(file_path, allowed_paths=self.allowed_paths)
            result = await processor.extract_content(file_path, **kwargs)
            
            return result
            
        except Exception as e:
            logger.error(f"处理文件 {file_path} 时出错: {str(e)}")
            return {
                "success": False,
                "error": f"文件处理失败: {str(e)}",
                "suggestions": [
                    "检查文件是否损坏",
                    "确认文件格式是否正确",
                    "检查系统资源是否充足"
                ]
            }
    
    async def search_files(self, query: str, session_id: Optional[str] = None,
                          file_types: Optional[List[str]] = None,
                          limit: int = 10) -> Dict[str, Any]:
        """
        搜索文件内容
        
        Args:
            query: 搜索查询
            session_id: 会话ID（可选）
            file_types: 文件类型过滤（可选）
            limit: 返回结果数量限制
            
        Returns:
            Dict[str, Any]: 搜索结果
        """
        if not self.content_indexer:
            return {
                "success": False,
                "error": "内容索引功能不可用",
                "suggestions": ["检查数据库配置"]
            }
        
        return await self.content_indexer.search_file_content(
            query, session_id, file_types, None, limit
        )
    
    async def get_file_info(self, file_id: str) -> Optional[Dict[str, Any]]:
        """
        获取文件信息
        
        Args:
            file_id: 文件ID
            
        Returns:
            Optional[Dict[str, Any]]: 文件信息
        """
        if not self.content_indexer:
            return None
        
        return await self.content_indexer.get_file_info(file_id)
    
    async def delete_file(self, file_id: str) -> bool:
        """
        删除文件索引
        
        Args:
            file_id: 文件ID
            
        Returns:
            bool: 是否删除成功
        """
        if not self.content_indexer:
            return False
        
        return await self.content_indexer.delete_file_index(file_id)
    
    def get_supported_formats(self) -> Dict[str, Any]:
        """
        获取支持的文件格式信息
        
        Returns:
            Dict[str, Any]: 支持的格式信息
        """
        return {
            "extensions": self.factory.get_supported_extensions(),
            "mime_types": self.factory.get_supported_mime_types(),
            "processors": self.factory.get_processor_info()
        }
    
    def _is_path_allowed(self, file_path: str) -> bool:
        """检查路径是否被允许"""
        normalized_path = os.path.normpath(os.path.abspath(file_path))
        
        for allowed_path in self.allowed_paths:
            allowed_abs_path = os.path.normpath(os.path.abspath(allowed_path))
            if normalized_path.startswith(allowed_abs_path):
                return True
        return False
    
    async def process_multiple_files(self, file_paths: List[str], session_id: str,
                                   **kwargs) -> Dict[str, Any]:
        """
        批量处理多个文件
        
        Args:
            file_paths: 文件路径列表
            session_id: 会话ID
            **kwargs: 处理参数
            
        Returns:
            Dict[str, Any]: 批量处理结果
        """
        results = {
            "total_files": len(file_paths),
            "successful": 0,
            "failed": 0,
            "results": [],
            "errors": []
        }
        
        for file_path in file_paths:
            try:
                result = await self.process_file(file_path, session_id, **kwargs)
                results["results"].append({
                    "file_path": file_path,
                    "result": result
                })
                
                if result.get("success", False):
                    results["successful"] += 1
                else:
                    results["failed"] += 1
                    results["errors"].append({
                        "file_path": file_path,
                        "error": result.get("error", "未知错误")
                    })
                    
            except Exception as e:
                results["failed"] += 1
                results["errors"].append({
                    "file_path": file_path,
                    "error": str(e)
                })
                logger.error(f"处理文件 {file_path} 时出错: {e}")
        
        return results
    
    def get_processor_for_file(self, file_path: str) -> Optional[BaseFileProcessor]:
        """
        获取文件对应的处理器
        
        Args:
            file_path: 文件路径
            
        Returns:
            Optional[BaseFileProcessor]: 文件处理器
        """
        try:
            if self.factory.can_process(file_path):
                return self.factory.get_processor(file_path, allowed_paths=self.allowed_paths)
            return None
        except Exception as e:
            logger.error(f"获取文件处理器时出错: {e}")
            return None


# 全局文件处理服务实例
_global_file_processing_service: Optional[FileProcessingService] = None


def get_file_processing_service(allowed_paths: Optional[List[str]] = None) -> FileProcessingService:
    """
    获取全局文件处理服务实例
    
    Args:
        allowed_paths: 允许访问的路径列表
        
    Returns:
        FileProcessingService: 文件处理服务实例
    """
    global _global_file_processing_service
    
    if _global_file_processing_service is None:
        _global_file_processing_service = FileProcessingService(allowed_paths)
    
    return _global_file_processing_service


def reset_file_processing_service() -> None:
    """重置全局文件处理服务实例"""
    global _global_file_processing_service
    _global_file_processing_service = None