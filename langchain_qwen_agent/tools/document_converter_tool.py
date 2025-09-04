"""文档转换工具实现"""

import os
import tempfile
from pathlib import Path
from typing import Dict, Any, List, Optional
from loguru import logger

try:
    import PyPDF2
    from docx import Document
    from docx.shared import Inches
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False
    logger.warning("PDF转换依赖未安装，请运行: pip install PyPDF2 python-docx")

from langchain_qwen_agent.tools.base_tool import BaseToolImpl
from langchain_qwen_agent.core.exceptions import ToolException


class PDFToWordTool(BaseToolImpl):
    """PDF转Word工具"""
    
    def __init__(self, allowed_paths: Optional[List[str]] = None, max_file_size: int = 50 * 1024 * 1024):
        """
        初始化PDF转Word工具
        
        Args:
            allowed_paths: 允许访问的路径列表
            max_file_size: 最大文件大小（字节，默认50MB）
        """
        self.allowed_paths = allowed_paths or ["./"]
        self.max_file_size = max_file_size
        super().__init__()
    
    @property
    def name(self) -> str:
        return "pdf_to_word"
    
    @property
    def description(self) -> str:
        return "将PDF文件转换为Word文档，提取文本内容并保持基本格式"
    
    @property
    def category(self) -> str:
        return "document"
    
    def _setup_parameters(self):
        self.add_parameter("pdf_path", "string", "PDF文件路径")
        self.add_parameter("output_path", "string", "输出Word文件路径", required=False)
        self.add_parameter("preserve_formatting", "boolean", "是否保持格式", required=False, default=True)
        self.add_parameter("extract_images", "boolean", "是否提取图片", required=False, default=False)
    
    async def _execute_impl(self, **kwargs) -> Dict[str, Any]:
        if not PDF_AVAILABLE:
            return {
                "success": False,
                "error": "PDF转换功能不可用",
                "message": "请安装必要的依赖: pip install PyPDF2 python-docx",
                "suggestions": [
                    "运行命令: pip install PyPDF2 python-docx",
                    "确保Python环境有写入权限",
                    "检查网络连接以下载依赖包"
                ]
            }
        
        pdf_path = kwargs["pdf_path"]
        output_path = kwargs.get("output_path")
        preserve_formatting = kwargs.get("preserve_formatting", True)
        extract_images = kwargs.get("extract_images", False)
        
        try:
            # 验证输入文件
            pdf_path = self._resolve_file_path(pdf_path)
            validation_result = self._validate_file_path(pdf_path)
            if not validation_result["valid"]:
                return {
                    "success": False,
                    "error": validation_result["error"],
                    "suggestions": validation_result["suggestions"]
                }
            
            # 生成输出路径
            if not output_path:
                pdf_name = Path(pdf_path).stem
                output_path = str(Path(pdf_path).parent / f"{pdf_name}_converted.docx")
            else:
                output_path = self._resolve_file_path(output_path)
            
            # 执行转换
            conversion_result = await self._convert_pdf_to_word(
                pdf_path, output_path, preserve_formatting, extract_images
            )
            
            if conversion_result["success"]:
                return {
                    "success": True,
                    "message": f"PDF成功转换为Word文档",
                    "input_file": pdf_path,
                    "output_file": output_path,
                    "pages_converted": conversion_result["pages_converted"],
                    "text_length": conversion_result["text_length"],
                    "file_size": self._get_file_size(output_path)
                }
            else:
                return {
                    "success": False,
                    "error": conversion_result["error"],
                    "suggestions": conversion_result["suggestions"]
                }
        
        except Exception as e:
            logger.error(f"PDF转Word转换失败: {str(e)}")
            return {
                "success": False,
                "error": f"转换过程中发生错误: {str(e)}",
                "suggestions": [
                    "检查PDF文件是否损坏",
                    "确保有足够的磁盘空间",
                    "检查文件权限设置",
                    "尝试使用其他PDF文件测试"
                ]
            }
    
    def _resolve_file_path(self, file_path: str) -> str:
        """解析文件路径"""
        if os.path.isabs(file_path):
            return file_path
        
        # 尝试相对于当前工作目录
        cwd_path = os.path.join(os.getcwd(), file_path)
        if os.path.exists(cwd_path):
            return os.path.abspath(cwd_path)
        
        # 尝试允许的路径
        for allowed_path in self.allowed_paths:
            full_path = os.path.join(allowed_path, file_path)
            if os.path.exists(full_path):
                return os.path.abspath(full_path)
        
        # 返回相对于当前目录的绝对路径
        return os.path.abspath(file_path)
    
    def _validate_file_path(self, file_path: str) -> Dict[str, Any]:
        """验证文件路径"""
        # 检查文件是否存在
        if not os.path.exists(file_path):
            return {
                "valid": False,
                "error": "文件不存在",
                "suggestions": [
                    f"文件 {file_path} 不存在",
                    "请检查文件路径是否正确",
                    "确认文件名和扩展名是否正确"
                ]
            }
        
        # 检查是否为文件
        if not os.path.isfile(file_path):
            return {
                "valid": False,
                "error": "路径不是文件",
                "suggestions": [
                    f"{file_path} 不是一个文件",
                    "请提供有效的文件路径"
                ]
            }
        
        # 检查文件扩展名
        if not file_path.lower().endswith('.pdf'):
            return {
                "valid": False,
                "error": "文件格式不支持",
                "suggestions": [
                    "只支持PDF文件格式",
                    "请确保文件扩展名为.pdf"
                ]
            }
        
        # 检查文件大小
        file_size = os.path.getsize(file_path)
        if file_size > self.max_file_size:
            return {
                "valid": False,
                "error": "文件过大",
                "suggestions": [
                    f"文件大小 {file_size} 字节，超过限制 {self.max_file_size} 字节",
                    "请使用较小的PDF文件",
                    "考虑分割大型PDF文件"
                ]
            }
        
        # 检查读取权限
        if not os.access(file_path, os.R_OK):
            return {
                "valid": False,
                "error": "文件读取权限不足",
                "suggestions": [
                    f"无法读取文件 {file_path}",
                    "请检查文件权限设置"
                ]
            }
        
        return {"valid": True}
    
    async def _convert_pdf_to_word(self, pdf_path: str, output_path: str, 
                                 preserve_formatting: bool, extract_images: bool) -> Dict[str, Any]:
        """执行PDF到Word的转换"""
        try:
            # 读取PDF文件
            with open(pdf_path, 'rb') as pdf_file:
                pdf_reader = PyPDF2.PdfReader(pdf_file)
                
                # 检查PDF是否加密
                if pdf_reader.is_encrypted:
                    return {
                        "success": False,
                        "error": "PDF文件已加密",
                        "suggestions": [
                            "PDF文件受密码保护",
                            "请提供未加密的PDF文件",
                            "或先解密PDF文件"
                        ]
                    }
                
                # 创建Word文档
                doc = Document()
                
                # 添加标题
                doc.add_heading(f'从 {Path(pdf_path).name} 转换', 0)
                
                pages_converted = 0
                total_text_length = 0
                
                # 逐页提取文本
                for page_num, page in enumerate(pdf_reader.pages):
                    try:
                        text = page.extract_text()
                        
                        if text.strip():  # 只处理非空页面
                            # 添加页面标题
                            if preserve_formatting:
                                doc.add_heading(f'第 {page_num + 1} 页', level=1)
                            
                            # 处理文本格式
                            if preserve_formatting:
                                # 保持段落结构
                                paragraphs = text.split('\n\n')
                                for para in paragraphs:
                                    if para.strip():
                                        doc.add_paragraph(para.strip())
                            else:
                                # 简单添加文本
                                doc.add_paragraph(text)
                            
                            pages_converted += 1
                            total_text_length += len(text)
                        
                        # 添加分页符（除了最后一页）
                        if page_num < len(pdf_reader.pages) - 1 and preserve_formatting:
                            doc.add_page_break()
                    
                    except Exception as e:
                        logger.warning(f"处理第 {page_num + 1} 页时出错: {str(e)}")
                        continue
                
                # 保存Word文档
                doc.save(output_path)
                
                return {
                    "success": True,
                    "pages_converted": pages_converted,
                    "text_length": total_text_length
                }
        
        except Exception as e:
            logger.error(f"PDF转换过程中出错: {str(e)}")
            return {
                "success": False,
                "error": f"转换失败: {str(e)}",
                "suggestions": [
                    "检查PDF文件是否损坏",
                    "确保PDF文件格式正确",
                    "尝试使用其他PDF文件"
                ]
            }
    
    def _get_file_size(self, file_path: str) -> str:
        """获取文件大小的友好显示"""
        try:
            size = os.path.getsize(file_path)
            for unit in ['B', 'KB', 'MB', 'GB']:
                if size < 1024.0:
                    return f"{size:.1f} {unit}"
                size /= 1024.0
            return f"{size:.1f} TB"
        except:
            return "未知"


class WordToPDFTool(BaseToolImpl):
    """Word转PDF工具"""
    
    def __init__(self, allowed_paths: Optional[List[str]] = None):
        """
        初始化Word转PDF工具
        
        Args:
            allowed_paths: 允许访问的路径列表
        """
        self.allowed_paths = allowed_paths or ["./"]
        super().__init__()
    
    @property
    def name(self) -> str:
        return "word_to_pdf"
    
    @property
    def description(self) -> str:
        return "将Word文档转换为PDF文件（需要Microsoft Word或LibreOffice）"
    
    @property
    def category(self) -> str:
        return "document"
    
    def _setup_parameters(self):
        self.add_parameter("word_path", "string", "Word文件路径")
        self.add_parameter("output_path", "string", "输出PDF文件路径", required=False)
    
    async def _execute_impl(self, **kwargs) -> Dict[str, Any]:
        return {
            "success": False,
            "error": "Word转PDF功能暂未实现",
            "message": "此功能需要Microsoft Word或LibreOffice支持",
            "suggestions": [
                "安装Microsoft Word或LibreOffice",
                "使用在线转换工具",
                "考虑使用其他PDF生成库"
            ]
        }


class DocumentInfoTool(BaseToolImpl):
    """文档信息工具"""
    
    def __init__(self, allowed_paths: Optional[List[str]] = None):
        self.allowed_paths = allowed_paths or ["./"]
        super().__init__()
    
    @property
    def name(self) -> str:
        return "document_info"
    
    @property
    def description(self) -> str:
        return "获取文档的基本信息，如页数、大小、创建时间等"
    
    @property
    def category(self) -> str:
        return "document"
    
    def _setup_parameters(self):
        self.add_parameter("file_path", "string", "文档文件路径")
    
    async def _execute_impl(self, **kwargs) -> Dict[str, Any]:
        file_path = kwargs["file_path"]
        
        try:
            if not os.path.exists(file_path):
                return {
                    "success": False,
                    "error": "文件不存在",
                    "suggestions": ["请检查文件路径是否正确"]
                }
            
            file_info = {
                "file_name": os.path.basename(file_path),
                "file_size": self._get_file_size(file_path),
                "file_type": Path(file_path).suffix.lower(),
                "created_time": os.path.getctime(file_path),
                "modified_time": os.path.getmtime(file_path)
            }
            
            # 如果是PDF，获取页数
            if file_path.lower().endswith('.pdf') and PDF_AVAILABLE:
                try:
                    with open(file_path, 'rb') as pdf_file:
                        pdf_reader = PyPDF2.PdfReader(pdf_file)
                        file_info["pages"] = len(pdf_reader.pages)
                        file_info["encrypted"] = pdf_reader.is_encrypted
                except:
                    file_info["pages"] = "无法获取"
            
            return {
                "success": True,
                "file_info": file_info
            }
        
        except Exception as e:
            return {
                "success": False,
                "error": f"获取文档信息失败: {str(e)}",
                "suggestions": ["检查文件权限", "确保文件未被占用"]
            }
    
    def _get_file_size(self, file_path: str) -> str:
        """获取文件大小的友好显示"""
        try:
            size = os.path.getsize(file_path)
            for unit in ['B', 'KB', 'MB', 'GB']:
                if size < 1024.0:
                    return f"{size:.1f} {unit}"
                size /= 1024.0
            return f"{size:.1f} TB"
        except:
            return "未知"