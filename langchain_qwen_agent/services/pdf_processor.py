"""PDF文件处理器实现"""

import os
import io
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
from loguru import logger

try:
    import PyPDF2
    import pymupdf  # PyMuPDF
    from PIL import Image
    PDF_AVAILABLE = True
except ImportError as e:
    logger.warning(f"PDF处理依赖未安装: {e}")
    PyPDF2 = None
    pymupdf = None
    Image = None
    PDF_AVAILABLE = False

from langchain_qwen_agent.services.file_processor_factory import BaseFileProcessor


class PDFProcessor(BaseFileProcessor):
    """PDF文件处理器"""
    
    def __init__(self, allowed_paths: Optional[List[str]] = None, max_file_size: int = 100 * 1024 * 1024):
        """
        初始化PDF处理器
        
        Args:
            allowed_paths: 允许访问的路径列表
            max_file_size: 最大文件大小（字节，默认100MB）
        """
        super().__init__(allowed_paths, max_file_size)
        self._check_dependencies()
    
    def _check_dependencies(self):
        """检查必需的依赖项"""
        if not PDF_AVAILABLE:
            logger.warning("PDF处理功能不可用，请安装依赖: pip install PyPDF2 pymupdf Pillow")
    
    @property
    def supported_extensions(self) -> List[str]:
        return [".pdf"]
    
    @property
    def supported_mime_types(self) -> List[str]:
        return ["application/pdf"]
    
    @property
    def processor_name(self) -> str:
        return "pdf_processor"
    
    async def extract_content(self, file_path: str, **kwargs) -> Dict[str, Any]:
        """
        提取PDF内容
        
        Args:
            file_path: PDF文件路径
            **kwargs: 额外参数
                - extract_images: 是否提取图片 (bool, default: True)
                - extract_tables: 是否提取表格 (bool, default: True)
                - extract_metadata: 是否提取元数据 (bool, default: True)
                - page_range: 页面范围，如 "1-5" 或 "all" (str, default: "all")
                - method: 提取方法 "pymupdf" 或 "pypdf2" (str, default: "pymupdf")
                
        Returns:
            Dict[str, Any]: 提取的内容和元数据
        """
        if not PDF_AVAILABLE:
            return {
                "success": False,
                "error": "PDF处理功能不可用",
                "suggestions": [
                    "安装PyPDF2: pip install PyPDF2",
                    "安装PyMuPDF: pip install pymupdf",
                    "安装Pillow: pip install Pillow"
                ]
            }
        
        # 验证文件
        validation_result = self.validate_file(file_path)
        if not validation_result["valid"]:
            return {
                "success": False,
                "error": validation_result["error"],
                "suggestions": validation_result.get("suggestions", [])
            }
        
        # 解析参数
        extract_images = kwargs.get("extract_images", True)
        extract_tables = kwargs.get("extract_tables", True)
        extract_metadata = kwargs.get("extract_metadata", True)
        page_range = kwargs.get("page_range", "all")
        method = kwargs.get("method", "pymupdf")
        
        try:
            if method == "pymupdf" and pymupdf:
                return await self._extract_with_pymupdf(
                    file_path, extract_images, extract_tables, extract_metadata, page_range
                )
            else:
                return await self._extract_with_pypdf2(
                    file_path, extract_metadata, page_range
                )
        except Exception as e:
            logger.error(f"PDF内容提取失败: {str(e)}")
            return {
                "success": False,
                "error": f"PDF处理失败: {str(e)}",
                "suggestions": [
                    "检查PDF文件是否损坏",
                    "尝试使用不同的提取方法",
                    "确保PDF文件未加密"
                ]
            }
    
    async def _extract_with_pymupdf(self, file_path: str, extract_images: bool, 
                                  extract_tables: bool, extract_metadata: bool, 
                                  page_range: str) -> Dict[str, Any]:
        """使用PyMuPDF提取PDF内容"""
        try:
            doc = pymupdf.open(file_path)
            
            # 检查PDF是否加密
            if doc.needs_pass:
                doc.close()
                return {
                    "success": False,
                    "error": "PDF文件已加密",
                    "suggestions": [
                        "PDF文件受密码保护",
                        "请提供未加密的PDF文件"
                    ]
                }
            
            # 解析页面范围
            start_page, end_page = self._parse_page_range(len(doc), page_range)
            
            # 提取内容
            extracted_content = {
                "text_content": [],
                "images": [],
                "tables": [],
                "metadata": {},
                "page_info": []
            }
            
            # 提取文档元数据
            if extract_metadata:
                extracted_content["metadata"] = self._extract_pdf_metadata(doc)
            
            # 逐页处理
            for page_num in range(start_page, min(end_page, len(doc))):
                page = doc[page_num]
                page_info = {
                    "page_number": page_num + 1,
                    "text_length": 0,
                    "image_count": 0,
                    "table_count": 0
                }
                
                # 提取文本
                text = page.get_text()
                if text.strip():
                    extracted_content["text_content"].append({
                        "page": page_num + 1,
                        "text": text.strip()
                    })
                    page_info["text_length"] = len(text)
                
                # 提取图片
                if extract_images:
                    images = await self._extract_images_from_page(page, page_num + 1)
                    extracted_content["images"].extend(images)
                    page_info["image_count"] = len(images)
                
                # 提取表格（简单实现）
                if extract_tables:
                    tables = await self._extract_tables_from_page(page, page_num + 1)
                    extracted_content["tables"].extend(tables)
                    page_info["table_count"] = len(tables)
                
                extracted_content["page_info"].append(page_info)
            
            doc.close()
            
            # 生成摘要
            total_text = "\n".join([item["text"] for item in extracted_content["text_content"]])
            
            return {
                "success": True,
                "content": total_text,
                "content_type": "pdf",
                "structured_content": extracted_content,
                "file_info": self.get_file_info(file_path),
                "metadata": {
                    "processor": self.processor_name,
                    "extraction_method": "pymupdf",
                    "pages_processed": len(extracted_content["page_info"]),
                    "total_images": len(extracted_content["images"]),
                    "total_tables": len(extracted_content["tables"]),
                    "page_range": f"{start_page + 1}-{min(end_page, len(doc))}"
                }
            }
            
        except Exception as e:
            logger.error(f"PyMuPDF提取失败: {str(e)}")
            raise
    
    async def _extract_with_pypdf2(self, file_path: str, extract_metadata: bool, 
                                 page_range: str) -> Dict[str, Any]:
        """使用PyPDF2提取PDF内容"""
        try:
            with open(file_path, 'rb') as pdf_file:
                pdf_reader = PyPDF2.PdfReader(pdf_file)
                
                # 检查PDF是否加密
                if pdf_reader.is_encrypted:
                    return {
                        "success": False,
                        "error": "PDF文件已加密",
                        "suggestions": [
                            "PDF文件受密码保护",
                            "请提供未加密的PDF文件"
                        ]
                    }
                
                # 解析页面范围
                start_page, end_page = self._parse_page_range(len(pdf_reader.pages), page_range)
                
                # 提取内容
                text_content = []
                page_info = []
                
                # 提取文档元数据
                metadata = {}
                if extract_metadata and pdf_reader.metadata:
                    metadata = {
                        "title": pdf_reader.metadata.get("/Title", ""),
                        "author": pdf_reader.metadata.get("/Author", ""),
                        "subject": pdf_reader.metadata.get("/Subject", ""),
                        "creator": pdf_reader.metadata.get("/Creator", ""),
                        "producer": pdf_reader.metadata.get("/Producer", ""),
                        "creation_date": str(pdf_reader.metadata.get("/CreationDate", "")),
                        "modification_date": str(pdf_reader.metadata.get("/ModDate", ""))
                    }
                
                # 逐页提取文本
                for page_num in range(start_page, min(end_page, len(pdf_reader.pages))):
                    try:
                        page = pdf_reader.pages[page_num]
                        text = page.extract_text()
                        
                        if text.strip():
                            text_content.append({
                                "page": page_num + 1,
                                "text": text.strip()
                            })
                        
                        page_info.append({
                            "page_number": page_num + 1,
                            "text_length": len(text) if text else 0
                        })
                        
                    except Exception as e:
                        logger.warning(f"处理第 {page_num + 1} 页时出错: {str(e)}")
                        page_info.append({
                            "page_number": page_num + 1,
                            "text_length": 0,
                            "error": str(e)
                        })
                        continue
                
                # 生成摘要
                total_text = "\n".join([item["text"] for item in text_content])
                
                return {
                    "success": True,
                    "content": total_text,
                    "content_type": "pdf",
                    "structured_content": {
                        "text_content": text_content,
                        "metadata": metadata,
                        "page_info": page_info
                    },
                    "file_info": self.get_file_info(file_path),
                    "metadata": {
                        "processor": self.processor_name,
                        "extraction_method": "pypdf2",
                        "pages_processed": len(page_info),
                        "page_range": f"{start_page + 1}-{min(end_page, len(pdf_reader.pages))}"
                    }
                }
                
        except Exception as e:
            logger.error(f"PyPDF2提取失败: {str(e)}")
            raise
    
    async def _extract_images_from_page(self, page, page_num: int) -> List[Dict[str, Any]]:
        """从页面提取图片"""
        images = []
        try:
            image_list = page.get_images()
            
            for img_index, img in enumerate(image_list):
                try:
                    # 获取图片数据
                    xref = img[0]
                    pix = pymupdf.Pixmap(page.parent, xref)
                    
                    if pix.n - pix.alpha < 4:  # 确保是RGB或灰度图
                        # 转换为PNG格式
                        img_data = pix.tobytes("png")
                        
                        # 获取图片信息
                        img_info = {
                            "page": page_num,
                            "index": img_index + 1,
                            "width": pix.width,
                            "height": pix.height,
                            "colorspace": pix.colorspace.name if pix.colorspace else "unknown",
                            "size": len(img_data),
                            "format": "png",
                            "data": img_data  # 二进制数据
                        }
                        
                        images.append(img_info)
                    
                    pix = None  # 释放内存
                    
                except Exception as e:
                    logger.warning(f"提取第 {page_num} 页图片 {img_index + 1} 时出错: {e}")
                    continue
                    
        except Exception as e:
            logger.warning(f"获取第 {page_num} 页图片列表时出错: {e}")
        
        return images
    
    async def _extract_tables_from_page(self, page, page_num: int) -> List[Dict[str, Any]]:
        """从页面提取表格（简单实现）"""
        tables = []
        try:
            # 获取页面中的表格（这是一个简化的实现）
            # 实际的表格提取需要更复杂的算法
            text = page.get_text()
            
            # 简单的表格检测：查找包含制表符或多个空格的行
            lines = text.split('\n')
            table_lines = []
            
            for line in lines:
                # 检测可能的表格行（包含多个空格分隔的内容）
                if '\t' in line or len(line.split()) > 3:
                    # 进一步检查是否像表格行
                    parts = line.split() if '\t' not in line else line.split('\t')
                    if len(parts) >= 2:
                        table_lines.append(parts)
            
            # 如果找到足够的表格行，创建表格对象
            if len(table_lines) >= 2:
                tables.append({
                    "page": page_num,
                    "index": 1,
                    "rows": len(table_lines),
                    "columns": max(len(row) for row in table_lines) if table_lines else 0,
                    "data": table_lines,
                    "extraction_method": "simple_text_parsing"
                })
                
        except Exception as e:
            logger.warning(f"提取第 {page_num} 页表格时出错: {e}")
        
        return tables
    
    def _extract_pdf_metadata(self, doc) -> Dict[str, Any]:
        """提取PDF元数据"""
        try:
            metadata = doc.metadata
            return {
                "title": metadata.get("title", ""),
                "author": metadata.get("author", ""),
                "subject": metadata.get("subject", ""),
                "keywords": metadata.get("keywords", ""),
                "creator": metadata.get("creator", ""),
                "producer": metadata.get("producer", ""),
                "creation_date": metadata.get("creationDate", ""),
                "modification_date": metadata.get("modDate", ""),
                "page_count": len(doc),
                "encrypted": doc.needs_pass
            }
        except Exception as e:
            logger.warning(f"提取PDF元数据时出错: {e}")
            return {"error": str(e)}
    
    def _parse_page_range(self, total_pages: int, page_range: str) -> tuple:
        """解析页面范围"""
        if page_range == "all":
            return 0, total_pages
        
        try:
            if "-" in page_range:
                start, end = page_range.split("-")
                start_page = max(0, int(start) - 1)  # 转换为0基索引
                end_page = min(total_pages, int(end))
                return start_page, end_page
            else:
                page = int(page_range)
                start_page = max(0, page - 1)
                end_page = min(total_pages, page)
                return start_page, end_page
        except ValueError:
            logger.warning(f"无效的页面范围: {page_range}，使用全部页面")
            return 0, total_pages
    
    def get_pdf_info(self, file_path: str) -> Dict[str, Any]:
        """获取PDF文件详细信息"""
        if not PDF_AVAILABLE:
            return {"error": "PDF处理功能不可用"}
        
        try:
            # 使用PyMuPDF获取详细信息
            if pymupdf:
                doc = pymupdf.open(file_path)
                info = {
                    "page_count": len(doc),
                    "encrypted": doc.needs_pass,
                    "metadata": self._extract_pdf_metadata(doc)
                }
                doc.close()
                return info
            
            # 使用PyPDF2作为备选
            elif PyPDF2:
                with open(file_path, 'rb') as pdf_file:
                    pdf_reader = PyPDF2.PdfReader(pdf_file)
                    return {
                        "page_count": len(pdf_reader.pages),
                        "encrypted": pdf_reader.is_encrypted,
                        "metadata": {
                            "title": pdf_reader.metadata.get("/Title", "") if pdf_reader.metadata else "",
                            "author": pdf_reader.metadata.get("/Author", "") if pdf_reader.metadata else ""
                        }
                    }
            
        except Exception as e:
            logger.error(f"获取PDF信息失败: {e}")
            return {"error": str(e)}
        
        return {"error": "无可用的PDF处理库"}