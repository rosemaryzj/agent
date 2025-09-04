"""文件内容索引系统实现"""

import os
import uuid
import hashlib
import re
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple, Union
from pathlib import Path
from loguru import logger

try:
    import jieba
    import jieba.analyse
    INDEXING_AVAILABLE = True
except ImportError as e:
    logger.warning(f"索引功能依赖未安装: {e}")
    jieba = None
    np = None
    INDEXING_AVAILABLE = False

from langchain_qwen_agent.models.database import (
    DatabaseManager, get_database_manager,
    FileProcessingModel, FileContentIndexModel, FileProcessingStatusEnum
)
from langchain_qwen_agent.services.file_processor_factory import get_file_processor_factory
from langchain_qwen_agent.services.vector_search_engine import VectorSearchEngine


class FileContentIndexer:
    """文件内容索引器"""
    
    def __init__(self, db_manager: Optional[DatabaseManager] = None):
        """
        初始化文件内容索引器
        
        Args:
            db_manager: 数据库管理器
        """
        self.db_manager = db_manager or get_database_manager()
        self.file_processor_factory = get_file_processor_factory()
        self.vector_engine = VectorSearchEngine()
        self._check_dependencies()
        
        # 初始化中文分词
        if INDEXING_AVAILABLE and jieba:
            jieba.initialize()
    
    def _check_dependencies(self):
        """检查必需的依赖项"""
        if not INDEXING_AVAILABLE:
            logger.warning("索引功能不可用，请安装依赖: pip install jieba numpy")
    
    async def process_and_index_file(self, file_path: str, session_id: str, 
                                   **kwargs) -> Dict[str, Any]:
        """
        处理并索引文件
        
        Args:
            file_path: 文件路径
            session_id: 会话ID
            **kwargs: 处理参数
            
        Returns:
            Dict[str, Any]: 处理结果
        """
        if not self.db_manager:
            return {
                "success": False,
                "error": "数据库未初始化",
                "suggestions": ["检查数据库配置"]
            }
        
        try:
            # 生成文件ID
            file_id = self._generate_file_id(file_path)
            
            # 检查文件是否已经处理过
            existing_file = await self._get_file_processing_record(file_id)
            if existing_file and existing_file.processing_status == FileProcessingStatusEnum.COMPLETED:
                logger.info(f"文件 {file_path} 已经处理过，跳过处理")
                return {
                    "success": True,
                    "file_id": file_id,
                    "message": "文件已经处理过",
                    "existing": True
                }
            
            # 创建或更新文件处理记录
            file_record = await self._create_or_update_file_record(
                file_id, file_path, session_id, FileProcessingStatusEnum.PROCESSING
            )
            
            # 处理文件内容
            processor = self.file_processor_factory.get_processor(file_path)
            extraction_result = await processor.extract_content(file_path, **kwargs)
            
            if not extraction_result.get("success", False):
                # 更新失败状态
                await self._update_file_status(
                    file_id, FileProcessingStatusEnum.FAILED, 
                    extraction_result.get("error", "未知错误")
                )
                return extraction_result
            
            # 更新文件记录
            await self._update_file_content(file_record, extraction_result)
            
            # 创建内容索引
            indexing_result = await self._create_content_index(file_id, extraction_result)
            
            # 更新完成状态
            await self._update_file_status(file_id, FileProcessingStatusEnum.COMPLETED)
            
            return {
                "success": True,
                "file_id": file_id,
                "extraction_result": extraction_result,
                "indexing_result": indexing_result,
                "message": "文件处理和索引完成"
            }
            
        except Exception as e:
            logger.error(f"处理文件 {file_path} 时出错: {str(e)}")
            
            # 更新失败状态
            if 'file_id' in locals():
                await self._update_file_status(file_id, FileProcessingStatusEnum.FAILED, str(e))
            
            return {
                "success": False,
                "error": f"文件处理失败: {str(e)}",
                "suggestions": [
                    "检查文件是否损坏",
                    "确认文件格式是否支持",
                    "检查系统资源是否充足"
                ]
            }
    
    async def search_file_content(self, query: str, session_id: Optional[str] = None,
                                file_types: Optional[List[str]] = None,
                                content_types: Optional[List[str]] = None,
                                limit: int = 10) -> Dict[str, Any]:
        """
        搜索文件内容
        
        Args:
            query: 搜索查询
            session_id: 会话ID（可选，用于限制搜索范围）
            file_types: 文件类型过滤（可选）
            content_types: 内容类型过滤（可选）
            limit: 返回结果数量限制
            
        Returns:
            Dict[str, Any]: 搜索结果
        """
        if not self.db_manager:
            return {
                "success": False,
                "error": "数据库未初始化",
                "results": []
            }
        
        try:
            # 执行全文搜索
            text_results = await self._search_text_content(
                query, session_id, file_types, content_types, limit
            )
            
            # 执行向量搜索（如果可用）
            vector_results = []
            if INDEXING_AVAILABLE:
                vector_results = await self._search_vector_content(
                    query, session_id, file_types, content_types, limit
                )
            
            # 合并和排序结果
            combined_results = self._combine_search_results(text_results, vector_results, limit)
            
            return {
                "success": True,
                "query": query,
                "total_results": len(combined_results),
                "results": combined_results,
                "search_methods": {
                    "text_search": len(text_results),
                    "vector_search": len(vector_results)
                }
            }
            
        except Exception as e:
            logger.error(f"搜索文件内容时出错: {str(e)}")
            return {
                "success": False,
                "error": f"搜索失败: {str(e)}",
                "results": []
            }
    
    async def get_file_info(self, file_id: str) -> Optional[Dict[str, Any]]:
        """
        获取文件信息
        
        Args:
            file_id: 文件ID
            
        Returns:
            Optional[Dict[str, Any]]: 文件信息
        """
        if not self.db_manager:
            return None
        
        try:
            with self.db_manager.get_session() as db:
                file_record = db.query(FileProcessingModel).filter(
                    FileProcessingModel.file_id == file_id
                ).first()
                
                if file_record:
                    return file_record.to_dict()
                return None
                
        except Exception as e:
            logger.error(f"获取文件信息时出错: {str(e)}")
            return None
    
    async def delete_file_index(self, file_id: str) -> bool:
        """
        删除文件索引
        
        Args:
            file_id: 文件ID
            
        Returns:
            bool: 是否删除成功
        """
        if not self.db_manager:
            return False
        
        try:
            with self.db_manager.get_session() as db:
                # 删除内容索引
                db.query(FileContentIndexModel).filter(
                    FileContentIndexModel.file_id == file_id
                ).delete()
                
                # 删除文件处理记录
                db.query(FileProcessingModel).filter(
                    FileProcessingModel.file_id == file_id
                ).delete()
                
                db.commit()
                logger.info(f"已删除文件 {file_id} 的索引")
                return True
                
        except Exception as e:
            logger.error(f"删除文件索引时出错: {str(e)}")
            return False
    
    def _generate_file_id(self, file_path: str) -> str:
        """生成文件ID"""
        # 使用文件路径和修改时间生成唯一ID
        try:
            stat = os.stat(file_path)
            content = f"{file_path}_{stat.st_mtime}_{stat.st_size}"
            return hashlib.md5(content.encode()).hexdigest()
        except Exception:
            # 如果获取文件信息失败，使用随机ID
            return str(uuid.uuid4()).replace('-', '')
    
    async def _get_file_processing_record(self, file_id: str) -> Optional[FileProcessingModel]:
        """获取文件处理记录"""
        if not self.db_manager:
            return None
        
        try:
            with self.db_manager.get_session() as db:
                return db.query(FileProcessingModel).filter(
                    FileProcessingModel.file_id == file_id
                ).first()
        except Exception as e:
            logger.error(f"获取文件处理记录时出错: {str(e)}")
            return None
    
    async def _create_or_update_file_record(self, file_id: str, file_path: str, 
                                          session_id: str, status: FileProcessingStatusEnum) -> FileProcessingModel:
        """创建或更新文件处理记录"""
        with self.db_manager.get_session() as db:
            # 查找现有记录
            file_record = db.query(FileProcessingModel).filter(
                FileProcessingModel.file_id == file_id
            ).first()
            
            if file_record:
                # 更新现有记录
                file_record.processing_status = status
                file_record.session_id = session_id
                if status == FileProcessingStatusEnum.PROCESSING:
                    file_record.error_message = None
            else:
                # 创建新记录
                file_info = Path(file_path)
                file_size = os.path.getsize(file_path) if os.path.exists(file_path) else 0
                
                file_record = FileProcessingModel(
                    file_id=file_id,
                    session_id=session_id,
                    file_name=file_info.name,
                    file_path=file_path,
                    file_type=file_info.suffix.lower(),
                    file_size=file_size,
                    processing_status=status
                )
                db.add(file_record)
            
            db.commit()
            db.refresh(file_record)
            return file_record
    
    async def _update_file_content(self, file_record: FileProcessingModel, 
                                 extraction_result: Dict[str, Any]) -> None:
        """更新文件内容"""
        with self.db_manager.get_session() as db:
            file_record.extracted_content = extraction_result.get("content", "")
            file_record.structured_content = extraction_result.get("structured_content", {})
            file_record.file_metadata = extraction_result.get("metadata", {})
            file_record.processor_name = extraction_result.get("metadata", {}).get("processor", "")
            
            db.commit()
    
    async def _update_file_status(self, file_id: str, status: FileProcessingStatusEnum, 
                                error_message: str = None) -> None:
        """更新文件处理状态"""
        with self.db_manager.get_session() as db:
            file_record = db.query(FileProcessingModel).filter(
                FileProcessingModel.file_id == file_id
            ).first()
            
            if file_record:
                file_record.update_status(status, error_message)
                db.commit()
    
    async def _create_content_index(self, file_id: str, extraction_result: Dict[str, Any]) -> Dict[str, Any]:
        """创建内容索引"""
        if not INDEXING_AVAILABLE:
            return {"indexed_chunks": 0, "error": "索引功能不可用"}
        
        try:
            indexed_chunks = 0
            
            # 索引主要文本内容
            content = extraction_result.get("content", "")
            if content:
                text_chunks = self._split_text_into_chunks(content)
                for i, chunk in enumerate(text_chunks):
                    await self._index_content_chunk(
                        file_id, "text", chunk, i, {"source": "main_content"}
                    )
                    indexed_chunks += 1
            
            # 索引结构化内容
            structured_content = extraction_result.get("structured_content", {})
            
            # 索引表格内容
            if "tables" in structured_content:
                for table_idx, table in enumerate(structured_content["tables"]):
                    table_text = self._table_to_searchable_text(table)
                    if table_text:
                        await self._index_content_chunk(
                            file_id, "table", table_text, table_idx, 
                            {"table_index": table_idx, "source": "table"}
                        )
                        indexed_chunks += 1
            
            # 索引图片OCR文本
            if "images" in structured_content:
                for img_idx, image in enumerate(structured_content["images"]):
                    if isinstance(image, dict) and "text" in image:
                        ocr_text = image["text"]
                        if ocr_text and ocr_text.strip():
                            await self._index_content_chunk(
                                file_id, "image", ocr_text, img_idx,
                                {"image_index": img_idx, "source": "ocr"}
                            )
                            indexed_chunks += 1
            
            # 索引元数据
            metadata = extraction_result.get("metadata", {})
            if metadata:
                metadata_text = self._metadata_to_searchable_text(metadata)
                if metadata_text:
                    await self._index_content_chunk(
                        file_id, "metadata", metadata_text, 0,
                        {"source": "metadata"}
                    )
                    indexed_chunks += 1
            
            return {
                "indexed_chunks": indexed_chunks,
                "success": True
            }
            
        except Exception as e:
            logger.error(f"创建内容索引时出错: {str(e)}")
            return {
                "indexed_chunks": 0,
                "error": str(e)
            }
    
    async def _index_content_chunk(self, file_id: str, content_type: str, 
                                 content_chunk: str, chunk_index: int, 
                                 metadata: Dict[str, Any]) -> None:
        """索引内容块"""
        try:
            # 提取关键词
            keywords = self._extract_keywords(content_chunk)
            
            # 生成向量嵌入（如果可用）
            embedding = None
            if hasattr(self.vector_engine, 'generate_embedding'):
                try:
                    embedding = await self.vector_engine.generate_embedding(content_chunk)
                except Exception as e:
                    logger.warning(f"生成向量嵌入失败: {e}")
            
            # 创建索引记录
            with self.db_manager.get_session() as db:
                index_record = FileContentIndexModel(
                    file_id=file_id,
                    content_type=content_type,
                    content_chunk=content_chunk,
                    chunk_index=chunk_index,
                    embedding=embedding,
                    keywords=keywords,
                    chunk_metadata=metadata
                )
                db.add(index_record)
                db.commit()
                
        except Exception as e:
            logger.error(f"索引内容块时出错: {str(e)}")
    
    def _split_text_into_chunks(self, text: str, chunk_size: int = 1000, 
                              overlap: int = 100) -> List[str]:
        """将文本分割成块"""
        if len(text) <= chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + chunk_size
            
            # 尝试在句号、换行符等处分割
            if end < len(text):
                # 寻找最近的句号或换行符
                for delimiter in ['。', '\n', '！', '？', '.', '!', '?']:
                    last_delimiter = text.rfind(delimiter, start, end)
                    if last_delimiter > start:
                        end = last_delimiter + 1
                        break
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            start = end - overlap if end < len(text) else end
        
        return chunks
    
    def _extract_keywords(self, text: str, max_keywords: int = 10) -> List[str]:
        """提取关键词"""
        if not INDEXING_AVAILABLE or not jieba:
            return []
        
        try:
            # 使用jieba提取关键词
            keywords = jieba.analyse.extract_tags(text, topK=max_keywords, withWeight=False)
            return keywords
        except Exception as e:
            logger.warning(f"提取关键词时出错: {e}")
            return []
    
    def _table_to_searchable_text(self, table: Dict[str, Any]) -> str:
        """将表格转换为可搜索的文本"""
        try:
            if not table.get("data"):
                return ""
            
            text_parts = []
            
            # 添加表格标题（如果有）
            if table.get("headers"):
                text_parts.append("表格标题: " + " ".join(table["headers"]))
            
            # 添加表格数据
            for row in table["data"]:
                if isinstance(row, list):
                    row_text = " ".join(str(cell) for cell in row)
                elif isinstance(row, dict):
                    row_text = " ".join(str(value) for value in row.values())
                else:
                    row_text = str(row)
                
                if row_text.strip():
                    text_parts.append(row_text)
            
            return "\n".join(text_parts)
            
        except Exception as e:
            logger.warning(f"转换表格为搜索文本时出错: {e}")
            return ""
    
    def _metadata_to_searchable_text(self, metadata: Dict[str, Any]) -> str:
        """将元数据转换为可搜索的文本"""
        try:
            text_parts = []
            
            # 提取有用的元数据字段
            useful_fields = ["title", "author", "subject", "keywords", "description", "creator"]
            
            for field in useful_fields:
                if field in metadata and metadata[field]:
                    value = str(metadata[field])
                    if value.strip():
                        text_parts.append(f"{field}: {value}")
            
            return "\n".join(text_parts)
            
        except Exception as e:
            logger.warning(f"转换元数据为搜索文本时出错: {e}")
            return ""
    
    async def _search_text_content(self, query: str, session_id: Optional[str],
                                 file_types: Optional[List[str]], 
                                 content_types: Optional[List[str]],
                                 limit: int) -> List[Dict[str, Any]]:
        """搜索文本内容"""
        try:
            with self.db_manager.get_session() as db:
                # 构建查询
                query_obj = db.query(FileContentIndexModel, FileProcessingModel).join(
                    FileProcessingModel, FileContentIndexModel.file_id == FileProcessingModel.file_id
                )
                
                # 添加过滤条件
                if session_id:
                    query_obj = query_obj.filter(FileProcessingModel.session_id == session_id)
                
                if file_types:
                    query_obj = query_obj.filter(FileProcessingModel.file_type.in_(file_types))
                
                if content_types:
                    query_obj = query_obj.filter(FileContentIndexModel.content_type.in_(content_types))
                
                # 只搜索已完成处理的文件
                query_obj = query_obj.filter(
                    FileProcessingModel.processing_status == FileProcessingStatusEnum.COMPLETED
                )
                
                # 文本搜索（简单的LIKE查询）
                search_terms = query.split()
                for term in search_terms:
                    query_obj = query_obj.filter(
                        FileContentIndexModel.content_chunk.contains(term)
                    )
                
                results = query_obj.limit(limit).all()
                
                # 格式化结果
                formatted_results = []
                for content_index, file_processing in results:
                    formatted_results.append({
                        "file_id": file_processing.file_id,
                        "file_name": file_processing.file_name,
                        "file_type": file_processing.file_type,
                        "content_type": content_index.content_type,
                        "content_chunk": content_index.content_chunk,
                        "chunk_index": content_index.chunk_index,
                        "keywords": content_index.keywords or [],
                        "metadata": content_index.chunk_metadata or {},
                        "relevance_score": 1.0,  # 简单实现，固定分数
                        "search_method": "text"
                    })
                
                return formatted_results
                
        except Exception as e:
            logger.error(f"文本搜索时出错: {str(e)}")
            return []
    
    async def _search_vector_content(self, query: str, session_id: Optional[str],
                                   file_types: Optional[List[str]], 
                                   content_types: Optional[List[str]],
                                   limit: int) -> List[Dict[str, Any]]:
        """搜索向量内容"""
        # 这里是向量搜索的占位实现
        # 实际实现需要向量数据库支持
        return []
    
    def _combine_search_results(self, text_results: List[Dict[str, Any]], 
                              vector_results: List[Dict[str, Any]], 
                              limit: int) -> List[Dict[str, Any]]:
        """合并搜索结果"""
        # 简单的合并策略：去重并按相关性排序
        seen_chunks = set()
        combined = []
        
        # 添加文本搜索结果
        for result in text_results:
            chunk_key = f"{result['file_id']}_{result['chunk_index']}"
            if chunk_key not in seen_chunks:
                seen_chunks.add(chunk_key)
                combined.append(result)
        
        # 添加向量搜索结果
        for result in vector_results:
            chunk_key = f"{result['file_id']}_{result['chunk_index']}"
            if chunk_key not in seen_chunks:
                seen_chunks.add(chunk_key)
                combined.append(result)
        
        # 按相关性分数排序
        combined.sort(key=lambda x: x.get("relevance_score", 0), reverse=True)
        
        return combined[:limit]


# 全局文件内容索引器实例
_global_file_content_indexer: Optional[FileContentIndexer] = None


def get_file_content_indexer() -> Optional[FileContentIndexer]:
    """
    获取全局文件内容索引器实例
    
    Returns:
        Optional[FileContentIndexer]: 文件内容索引器实例
    """
    global _global_file_content_indexer
    
    if _global_file_content_indexer is None:
        db_manager = get_database_manager()
        if db_manager:
            _global_file_content_indexer = FileContentIndexer(db_manager)
        else:
            logger.warning("数据库未初始化，无法创建文件内容索引器")
            return None
    
    return _global_file_content_indexer


def reset_file_content_indexer() -> None:
    """重置全局文件内容索引器实例"""
    global _global_file_content_indexer
    _global_file_content_indexer = None