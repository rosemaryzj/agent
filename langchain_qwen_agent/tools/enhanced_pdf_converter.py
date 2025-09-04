import os
from pathlib import Path
from typing import Dict, Any, Optional, List
import logging

try:
    import pymupdf  # PyMuPDF
    from pdf2docx import Converter
    from docx import Document
    from docx.shared import Inches
    import io
    from PIL import Image
except ImportError as e:
    logging.warning(f"Enhanced PDF converter dependencies not available: {e}")
    pymupdf = None
    Converter = None
    Document = None
    Inches = None
    io = None
    Image = None

from .base_tool import BaseToolImpl
from loguru import logger


class EnhancedPDFToWordTool(BaseToolImpl):
    """增强版PDF转Word工具，支持图片、格式和字体保持"""
    
    def __init__(self, allowed_paths: Optional[List[str]] = None, max_file_size: int = 100 * 1024 * 1024):
        """
        初始化增强版PDF转Word工具
        
        Args:
            allowed_paths: 允许访问的路径列表
            max_file_size: 最大文件大小（字节，默认100MB）
        """
        self.allowed_paths = allowed_paths or ["./"]
        self.max_file_size = max_file_size
        super().__init__()
        
        # 检查依赖项
        self._check_dependencies()
    
    def _check_dependencies(self):
        """检查必需的依赖项"""
        missing_deps = []
        if pymupdf is None:
            missing_deps.append("pymupdf")
        if Converter is None:
            missing_deps.append("pdf2docx")
        if Document is None:
            missing_deps.append("python-docx")
        if Image is None:
            missing_deps.append("Pillow")
            
        if missing_deps:
            logger.warning(f"Missing dependencies for enhanced PDF conversion: {missing_deps}")
            self._dependencies_available = False
        else:
            self._dependencies_available = True
            logger.info("All enhanced PDF conversion dependencies are available")
    
    @property
    def name(self) -> str:
        return "enhanced_pdf_to_word"
    
    @property
    def description(self) -> str:
        return "增强版PDF转Word工具，保持图片、排版和字体格式"
    
    @property
    def category(self) -> str:
        return "document"
    
    def _setup_parameters(self):
        self.add_parameter("pdf_path", "string", "PDF文件路径")
        self.add_parameter("output_path", "string", "输出Word文件路径", required=False)
        self.add_parameter("conversion_method", "string", "转换方法：pdf2docx（保持格式）或pymupdf（提取内容）", required=False, default="pdf2docx")
        self.add_parameter("preserve_images", "boolean", "是否保持图片", required=False, default=True)
        self.add_parameter("preserve_formatting", "boolean", "是否保持格式", required=False, default=True)
        self.add_parameter("page_range", "string", "页面范围，如'1-5'或'all'", required=False, default="all")
    
    async def _execute_impl(self, **kwargs) -> Dict[str, Any]:
        """执行增强版PDF转Word转换"""
        if not self._dependencies_available:
            return {
                "success": False,
                "error": "缺少必需的依赖项",
                "suggestions": [
                    "安装PyMuPDF: pip install pymupdf",
                    "安装pdf2docx: pip install pdf2docx",
                    "安装python-docx: pip install python-docx",
                    "安装Pillow: pip install Pillow"
                ]
            }
        
        pdf_path = kwargs.get("pdf_path")
        output_path = kwargs.get("output_path")
        conversion_method = kwargs.get("conversion_method", "pdf2docx")
        preserve_images = kwargs.get("preserve_images", True)
        preserve_formatting = kwargs.get("preserve_formatting", True)
        page_range = kwargs.get("page_range", "all")
        
        try:
            # 验证输入文件
            validation_result = await self._validate_input_file(pdf_path)
            if not validation_result["valid"]:
                return {
                    "success": False,
                    "error": validation_result["error"],
                    "suggestions": validation_result["suggestions"]
                }
            
            # 生成输出路径
            if not output_path:
                pdf_file = Path(pdf_path)
                output_path = str(pdf_file.parent / f"{pdf_file.stem}_enhanced.docx")
            
            # 根据转换方法执行转换
            if conversion_method == "pdf2docx":
                result = await self._convert_with_pdf2docx(pdf_path, output_path, page_range)
            else:
                result = await self._convert_with_pymupdf(pdf_path, output_path, preserve_images, preserve_formatting, page_range)
            
            if result["success"]:
                # 获取输出文件信息
                output_size = self._get_file_size(output_path)
                
                return {
                    "success": True,
                    "message": f"PDF成功转换为Word文档（使用{conversion_method}方法）",
                    "input_file": pdf_path,
                    "output_file": output_path,
                    "conversion_method": conversion_method,
                    "pages_converted": result.get("pages_converted", 0),
                    "images_extracted": result.get("images_extracted", 0),
                    "file_size": output_size,
                    "preserve_images": preserve_images,
                    "preserve_formatting": preserve_formatting
                }
            else:
                return result
                
        except Exception as e:
            logger.error(f"增强版PDF转Word转换失败: {str(e)}")
            return {
                "success": False,
                "error": f"转换过程中发生错误: {str(e)}",
                "suggestions": [
                    "检查PDF文件是否损坏",
                    "确保有足够的磁盘空间",
                    "检查文件权限设置",
                    "尝试使用不同的转换方法"
                ]
            }
    
    async def _convert_with_pdf2docx(self, pdf_path: str, output_path: str, page_range: str) -> Dict[str, Any]:
        """使用pdf2docx进行转换（保持格式和图片）"""
        try:
            logger.info(f"使用pdf2docx转换: {pdf_path} -> {output_path}")
            
            # 解析页面范围
            start_page, end_page = self._parse_page_range(pdf_path, page_range)
            
            # 创建转换器
            cv = Converter(pdf_path)
            
            # 执行转换
            cv.convert(output_path, start=start_page, end=end_page)
            cv.close()
            
            # 获取转换信息
            doc = pymupdf.open(pdf_path)
            total_pages = len(doc)
            pages_converted = end_page - start_page if end_page else total_pages - start_page
            doc.close()
            
            logger.info(f"pdf2docx转换完成，转换了 {pages_converted} 页")
            
            return {
                "success": True,
                "pages_converted": pages_converted,
                "images_extracted": "自动处理",  # pdf2docx自动处理图片
                "method": "pdf2docx"
            }
            
        except Exception as e:
            logger.error(f"pdf2docx转换失败: {str(e)}")
            return {
                "success": False,
                "error": f"pdf2docx转换失败: {str(e)}",
                "suggestions": [
                    "PDF文件可能包含不支持的元素",
                    "尝试使用pymupdf方法",
                    "检查PDF文件是否损坏"
                ]
            }
    
    async def _convert_with_pymupdf(self, pdf_path: str, output_path: str, 
                                  preserve_images: bool, preserve_formatting: bool, 
                                  page_range: str) -> Dict[str, Any]:
        """使用PyMuPDF进行转换（手动处理图片和文本）"""
        try:
            logger.info(f"使用PyMuPDF转换: {pdf_path} -> {output_path}")
            
            # 打开PDF文档
            doc = pymupdf.open(pdf_path)
            
            # 解析页面范围
            start_page, end_page = self._parse_page_range(pdf_path, page_range)
            if end_page is None:
                end_page = len(doc)
            
            # 创建Word文档
            word_doc = Document()
            word_doc.add_heading(f'从 {Path(pdf_path).name} 转换', 0)
            
            pages_converted = 0
            images_extracted = 0
            
            # 逐页处理
            for page_num in range(start_page, min(end_page, len(doc))):
                page = doc[page_num]
                
                # 添加页面标题
                if preserve_formatting:
                    word_doc.add_heading(f'第 {page_num + 1} 页', level=1)
                
                # 提取文本
                text = page.get_text()
                if text.strip():
                    if preserve_formatting:
                        # 保持段落结构
                        paragraphs = text.split('\n\n')
                        for para in paragraphs:
                            if para.strip():
                                word_doc.add_paragraph(para.strip())
                    else:
                        word_doc.add_paragraph(text)
                
                # 提取图片
                if preserve_images:
                    image_list = page.get_images()
                    for img_index, img in enumerate(image_list):
                        try:
                            # 获取图片数据
                            xref = img[0]
                            pix = pymupdf.Pixmap(doc, xref)
                            
                            if pix.n - pix.alpha < 4:  # 确保是RGB或灰度图
                                # 转换为PNG格式
                                img_data = pix.tobytes("png")
                                
                                # 添加到Word文档
                                img_stream = io.BytesIO(img_data)
                                word_doc.add_paragraph(f"图片 {page_num + 1}-{img_index + 1}:")
                                
                                # 添加图片（限制大小）
                                try:
                                    word_doc.add_picture(img_stream, width=Inches(4))
                                    images_extracted += 1
                                except Exception as img_e:
                                    logger.warning(f"添加图片失败: {img_e}")
                                    word_doc.add_paragraph(f"[图片添加失败: {img_e}]")
                            
                            pix = None  # 释放内存
                            
                        except Exception as e:
                            logger.warning(f"处理第 {page_num + 1} 页图片 {img_index + 1} 时出错: {e}")
                            continue
                
                pages_converted += 1
                
                # 添加分页符（除了最后一页）
                if page_num < min(end_page, len(doc)) - 1 and preserve_formatting:
                    word_doc.add_page_break()
            
            # 保存Word文档
            word_doc.save(output_path)
            doc.close()
            
            logger.info(f"PyMuPDF转换完成，转换了 {pages_converted} 页，提取了 {images_extracted} 张图片")
            
            return {
                "success": True,
                "pages_converted": pages_converted,
                "images_extracted": images_extracted,
                "method": "pymupdf"
            }
            
        except Exception as e:
            logger.error(f"PyMuPDF转换失败: {str(e)}")
            return {
                "success": False,
                "error": f"PyMuPDF转换失败: {str(e)}",
                "suggestions": [
                    "尝试使用pdf2docx方法",
                    "检查PDF文件是否损坏",
                    "确保有足够的内存"
                ]
            }
    
    def _parse_page_range(self, pdf_path: str, page_range: str) -> tuple:
        """解析页面范围"""
        if page_range == "all":
            return 0, None
        
        try:
            if "-" in page_range:
                start, end = page_range.split("-")
                return int(start) - 1, int(end)  # 转换为0基索引
            else:
                page = int(page_range)
                return page - 1, page  # 单页
        except ValueError:
            logger.warning(f"无效的页面范围: {page_range}，使用全部页面")
            return 0, None
    
    async def _validate_input_file(self, pdf_path: str) -> Dict[str, Any]:
        """验证输入文件"""
        if not pdf_path:
            return {
                "valid": False,
                "error": "PDF文件路径不能为空",
                "suggestions": ["请提供有效的PDF文件路径"]
            }
        
        # 解析路径
        resolved_path = self._resolve_path(pdf_path)
        if not resolved_path:
            return {
                "valid": False,
                "error": f"无法解析路径: {pdf_path}",
                "suggestions": ["检查路径格式是否正确"]
            }
        
        # 检查文件是否存在
        if not os.path.exists(resolved_path):
            return {
                "valid": False,
                "error": f"文件不存在: {resolved_path}",
                "suggestions": [
                    "检查文件路径是否正确",
                    "确认文件名拼写无误",
                    "验证文件是否已被移动或删除"
                ]
            }
        
        # 检查是否为PDF文件
        if not resolved_path.lower().endswith('.pdf'):
            return {
                "valid": False,
                "error": f"文件不是PDF格式: {resolved_path}",
                "suggestions": ["请提供.pdf格式的文件"]
            }
        
        # 检查文件大小
        file_size = os.path.getsize(resolved_path)
        if file_size > self.max_file_size:
            return {
                "valid": False,
                "error": f"文件过大: {self._format_file_size(file_size)}，最大支持: {self._format_file_size(self.max_file_size)}",
                "suggestions": [
                    "使用较小的PDF文件",
                    "分割PDF文件后分别转换",
                    "压缩PDF文件大小"
                ]
            }
        
        # 检查文件权限
        if not os.access(resolved_path, os.R_OK):
            return {
                "valid": False,
                "error": f"无法读取文件: {resolved_path}",
                "suggestions": ["检查文件访问权限"]
            }
        
        return {"valid": True, "path": resolved_path}
    
    def _resolve_path(self, path: str) -> Optional[str]:
        """解析和验证文件路径"""
        try:
            # 转换为绝对路径
            abs_path = os.path.abspath(path)
            
            # 检查路径是否在允许的目录中
            for allowed_path in self.allowed_paths:
                allowed_abs = os.path.abspath(allowed_path)
                if abs_path.startswith(allowed_abs):
                    return abs_path
            
            logger.warning(f"路径不在允许的目录中: {abs_path}")
            return None
            
        except Exception as e:
            logger.error(f"路径解析失败: {e}")
            return None
    
    def _get_file_size(self, file_path: str) -> str:
        """获取文件大小的可读格式"""
        try:
            size = os.path.getsize(file_path)
            return self._format_file_size(size)
        except Exception:
            return "未知"
    
    def _format_file_size(self, size: int) -> str:
        """格式化文件大小"""
        for unit in ['B', 'KB', 'MB', 'GB']:
            if size < 1024.0:
                return f"{size:.1f} {unit}"
            size /= 1024.0
        return f"{size:.1f} TB"