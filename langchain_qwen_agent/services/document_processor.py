"""文档文件处理器实现"""

import os
import json
from pathlib import Path
from typing import Dict, Any, List, Optional
from loguru import logger

try:
    from docx import Document as DocxDocument
    from docx.table import Table as DocxTable
    import openpyxl
    import pandas as pd
    DOCUMENT_AVAILABLE = True
except ImportError as e:
    logger.warning(f"文档处理依赖未安装: {e}")
    DocxDocument = None
    DocxTable = None
    openpyxl = None
    pd = None
    DOCUMENT_AVAILABLE = False

from langchain_qwen_agent.services.file_processor_factory import BaseFileProcessor


class DocumentProcessor(BaseFileProcessor):
    """文档文件处理器"""
    
    def __init__(self, allowed_paths: Optional[List[str]] = None, max_file_size: int = 100 * 1024 * 1024):
        """
        初始化文档处理器
        
        Args:
            allowed_paths: 允许访问的路径列表
            max_file_size: 最大文件大小（字节，默认100MB）
        """
        super().__init__(allowed_paths, max_file_size)
        self._check_dependencies()
    
    def _check_dependencies(self):
        """检查必需的依赖项"""
        if not DOCUMENT_AVAILABLE:
            logger.warning("文档处理功能不可用，请安装依赖: pip install python-docx openpyxl pandas")
    
    @property
    def supported_extensions(self) -> List[str]:
        return [".docx", ".xlsx", ".xls", ".doc"]
    
    @property
    def supported_mime_types(self) -> List[str]:
        return [
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "application/vnd.ms-excel",
            "application/msword"
        ]
    
    @property
    def processor_name(self) -> str:
        return "document_processor"
    
    async def extract_content(self, file_path: str, **kwargs) -> Dict[str, Any]:
        """
        提取文档内容
        
        Args:
            file_path: 文档文件路径
            **kwargs: 额外参数
                - extract_tables: 是否提取表格 (bool, default: True)
                - extract_images: 是否提取图片信息 (bool, default: True)
                - extract_metadata: 是否提取元数据 (bool, default: True)
                - preserve_formatting: 是否保持格式 (bool, default: True)
                - max_rows: Excel最大读取行数 (int, default: 10000)
                
        Returns:
            Dict[str, Any]: 提取的内容和元数据
        """
        if not DOCUMENT_AVAILABLE:
            return {
                "success": False,
                "error": "文档处理功能不可用",
                "suggestions": [
                    "安装python-docx: pip install python-docx",
                    "安装openpyxl: pip install openpyxl",
                    "安装pandas: pip install pandas"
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
        extract_tables = kwargs.get("extract_tables", True)
        extract_images = kwargs.get("extract_images", True)
        extract_metadata = kwargs.get("extract_metadata", True)
        preserve_formatting = kwargs.get("preserve_formatting", True)
        max_rows = kwargs.get("max_rows", 10000)
        
        try:
            file_ext = Path(file_path).suffix.lower()
            
            if file_ext == ".docx":
                return await self._extract_docx_content(
                    file_path, extract_tables, extract_images, extract_metadata, preserve_formatting
                )
            elif file_ext in [".xlsx", ".xls"]:
                return await self._extract_excel_content(
                    file_path, extract_metadata, max_rows
                )
            elif file_ext == ".doc":
                return {
                    "success": False,
                    "error": "不支持旧版Word文档格式(.doc)",
                    "suggestions": [
                        "请将文档转换为.docx格式",
                        "使用Microsoft Word或LibreOffice转换文档"
                    ]
                }
            else:
                return {
                    "success": False,
                    "error": f"不支持的文档格式: {file_ext}",
                    "suggestions": [
                        f"支持的格式: {', '.join(self.supported_extensions)}"
                    ]
                }
                
        except Exception as e:
            logger.error(f"文档内容提取失败: {str(e)}")
            return {
                "success": False,
                "error": f"文档处理失败: {str(e)}",
                "suggestions": [
                    "检查文档文件是否损坏",
                    "确认文档格式是否正确",
                    "检查文档是否被密码保护"
                ]
            }
    
    async def _extract_docx_content(self, file_path: str, extract_tables: bool, 
                                  extract_images: bool, extract_metadata: bool, 
                                  preserve_formatting: bool) -> Dict[str, Any]:
        """提取DOCX文档内容"""
        try:
            doc = DocxDocument(file_path)
            
            # 提取内容
            extracted_content = {
                "text_content": [],
                "tables": [],
                "images": [],
                "metadata": {},
                "structure": []
            }
            
            # 提取文档元数据
            if extract_metadata:
                extracted_content["metadata"] = self._extract_docx_metadata(doc)
            
            # 提取段落文本
            for i, paragraph in enumerate(doc.paragraphs):
                if paragraph.text.strip():
                    para_info = {
                        "index": i,
                        "text": paragraph.text,
                        "style": paragraph.style.name if paragraph.style else "Normal"
                    }
                    
                    if preserve_formatting:
                        para_info["formatting"] = self._extract_paragraph_formatting(paragraph)
                    
                    extracted_content["text_content"].append(para_info)
                    extracted_content["structure"].append({
                        "type": "paragraph",
                        "index": i,
                        "style": para_info["style"]
                    })
            
            # 提取表格
            if extract_tables:
                for i, table in enumerate(doc.tables):
                    table_data = self._extract_docx_table(table, i)
                    extracted_content["tables"].append(table_data)
                    extracted_content["structure"].append({
                        "type": "table",
                        "index": i,
                        "rows": table_data["rows"],
                        "columns": table_data["columns"]
                    })
            
            # 提取图片信息
            if extract_images:
                extracted_content["images"] = self._extract_docx_images(doc)
            
            # 生成纯文本内容
            text_content = "\n".join([para["text"] for para in extracted_content["text_content"]])
            
            # 添加表格内容到文本
            if extract_tables:
                for table in extracted_content["tables"]:
                    table_text = self._table_to_text(table)
                    text_content += f"\n\n[表格 {table['index'] + 1}]\n{table_text}"
            
            return {
                "success": True,
                "content": text_content,
                "content_type": "docx",
                "structured_content": extracted_content,
                "file_info": self.get_file_info(file_path),
                "metadata": {
                    "processor": self.processor_name,
                    "extraction_method": "python_docx",
                    "paragraphs_count": len(extracted_content["text_content"]),
                    "tables_count": len(extracted_content["tables"]),
                    "images_count": len(extracted_content["images"]),
                    "total_characters": len(text_content)
                }
            }
            
        except Exception as e:
            logger.error(f"DOCX提取失败: {str(e)}")
            raise
    
    async def _extract_excel_content(self, file_path: str, extract_metadata: bool, 
                                   max_rows: int) -> Dict[str, Any]:
        """提取Excel文档内容"""
        try:
            # 使用pandas读取Excel文件
            excel_data = pd.read_excel(file_path, sheet_name=None, nrows=max_rows)
            
            extracted_content = {
                "sheets": [],
                "metadata": {},
                "summary": {}
            }
            
            # 提取元数据
            if extract_metadata:
                extracted_content["metadata"] = self._extract_excel_metadata(file_path)
            
            # 处理每个工作表
            total_rows = 0
            total_columns = 0
            
            for sheet_name, df in excel_data.items():
                # 处理NaN值
                df = df.fillna("")
                
                # 转换为字典格式
                sheet_data = {
                    "name": sheet_name,
                    "rows": len(df),
                    "columns": len(df.columns),
                    "column_names": df.columns.tolist(),
                    "data": df.to_dict('records'),
                    "data_types": df.dtypes.astype(str).to_dict()
                }
                
                # 添加数据摘要
                sheet_data["summary"] = self._analyze_excel_sheet(df)
                
                extracted_content["sheets"].append(sheet_data)
                total_rows += len(df)
                total_columns = max(total_columns, len(df.columns))
            
            # 生成文本内容
            text_content = self._excel_to_text(extracted_content["sheets"])
            
            # 生成总体摘要
            extracted_content["summary"] = {
                "total_sheets": len(extracted_content["sheets"]),
                "total_rows": total_rows,
                "max_columns": total_columns,
                "sheet_names": [sheet["name"] for sheet in extracted_content["sheets"]]
            }
            
            return {
                "success": True,
                "content": text_content,
                "content_type": "excel",
                "structured_content": extracted_content,
                "file_info": self.get_file_info(file_path),
                "metadata": {
                    "processor": self.processor_name,
                    "extraction_method": "pandas",
                    "sheets_count": len(extracted_content["sheets"]),
                    "total_rows": total_rows,
                    "max_columns": total_columns,
                    "truncated": total_rows >= max_rows
                }
            }
            
        except Exception as e:
            logger.error(f"Excel提取失败: {str(e)}")
            raise
    
    def _extract_docx_metadata(self, doc) -> Dict[str, Any]:
        """提取DOCX元数据"""
        try:
            core_props = doc.core_properties
            
            metadata = {
                "title": core_props.title or "",
                "author": core_props.author or "",
                "subject": core_props.subject or "",
                "keywords": core_props.keywords or "",
                "comments": core_props.comments or "",
                "category": core_props.category or "",
                "created": str(core_props.created) if core_props.created else "",
                "modified": str(core_props.modified) if core_props.modified else "",
                "last_modified_by": core_props.last_modified_by or "",
                "revision": core_props.revision or 0
            }
            
            # 添加统计信息
            metadata["statistics"] = {
                "paragraphs": len(doc.paragraphs),
                "tables": len(doc.tables),
                "sections": len(doc.sections)
            }
            
            return metadata
            
        except Exception as e:
            logger.warning(f"提取DOCX元数据时出错: {e}")
            return {"error": str(e)}
    
    def _extract_excel_metadata(self, file_path: str) -> Dict[str, Any]:
        """提取Excel元数据"""
        try:
            workbook = openpyxl.load_workbook(file_path, read_only=True)
            
            metadata = {
                "sheet_names": workbook.sheetnames,
                "sheet_count": len(workbook.sheetnames),
                "active_sheet": workbook.active.title if workbook.active else ""
            }
            
            # 尝试获取文档属性
            try:
                props = workbook.properties
                if props:
                    metadata.update({
                        "title": props.title or "",
                        "creator": props.creator or "",
                        "description": props.description or "",
                        "subject": props.subject or "",
                        "created": str(props.created) if props.created else "",
                        "modified": str(props.modified) if props.modified else ""
                    })
            except Exception:
                pass
            
            workbook.close()
            return metadata
            
        except Exception as e:
            logger.warning(f"提取Excel元数据时出错: {e}")
            return {"error": str(e)}
    
    def _extract_paragraph_formatting(self, paragraph) -> Dict[str, Any]:
        """提取段落格式信息"""
        try:
            formatting = {}
            
            # 段落级别格式
            if paragraph.paragraph_format:
                pf = paragraph.paragraph_format
                formatting["alignment"] = str(pf.alignment) if pf.alignment else None
                formatting["left_indent"] = str(pf.left_indent) if pf.left_indent else None
                formatting["right_indent"] = str(pf.right_indent) if pf.right_indent else None
                formatting["first_line_indent"] = str(pf.first_line_indent) if pf.first_line_indent else None
            
            # 字符级别格式（取第一个run的格式作为代表）
            if paragraph.runs:
                run = paragraph.runs[0]
                if run.font:
                    font_info = {}
                    font_info["name"] = run.font.name
                    font_info["size"] = str(run.font.size) if run.font.size else None
                    font_info["bold"] = run.font.bold
                    font_info["italic"] = run.font.italic
                    font_info["underline"] = str(run.font.underline) if run.font.underline else None
                    formatting["font"] = font_info
            
            return formatting
            
        except Exception as e:
            logger.warning(f"提取段落格式时出错: {e}")
            return {}
    
    def _extract_docx_table(self, table, table_index: int) -> Dict[str, Any]:
        """提取DOCX表格数据"""
        try:
            table_data = {
                "index": table_index,
                "rows": len(table.rows),
                "columns": len(table.columns) if table.rows else 0,
                "data": [],
                "headers": []
            }
            
            # 提取表格数据
            for row_index, row in enumerate(table.rows):
                row_data = []
                for cell in row.cells:
                    cell_text = cell.text.strip()
                    row_data.append(cell_text)
                
                table_data["data"].append(row_data)
                
                # 假设第一行是标题行
                if row_index == 0:
                    table_data["headers"] = row_data
            
            return table_data
            
        except Exception as e:
            logger.warning(f"提取表格 {table_index} 时出错: {e}")
            return {
                "index": table_index,
                "rows": 0,
                "columns": 0,
                "data": [],
                "error": str(e)
            }
    
    def _extract_docx_images(self, doc) -> List[Dict[str, Any]]:
        """提取DOCX图片信息"""
        images = []
        try:
            # 遍历文档中的所有关系，查找图片
            for rel in doc.part.rels.values():
                if "image" in rel.target_ref:
                    image_info = {
                        "filename": rel.target_ref.split('/')[-1],
                        "content_type": rel.target_part.content_type,
                        "size": len(rel.target_part.blob) if hasattr(rel.target_part, 'blob') else 0
                    }
                    images.append(image_info)
                    
        except Exception as e:
            logger.warning(f"提取DOCX图片信息时出错: {e}")
        
        return images
    
    def _analyze_excel_sheet(self, df: Any) -> Dict[str, Any]:
        """分析Excel工作表"""
        try:
            summary = {
                "numeric_columns": [],
                "text_columns": [],
                "date_columns": [],
                "empty_cells": 0,
                "total_cells": len(df) * len(df.columns)
            }
            
            # 分析每列的数据类型
            for col in df.columns:
                dtype = str(df[col].dtype)
                if 'int' in dtype or 'float' in dtype:
                    summary["numeric_columns"].append(col)
                elif 'datetime' in dtype:
                    summary["date_columns"].append(col)
                else:
                    summary["text_columns"].append(col)
            
            # 计算空单元格数量
            summary["empty_cells"] = df.isnull().sum().sum()
            summary["fill_rate"] = round((summary["total_cells"] - summary["empty_cells"]) / summary["total_cells"] * 100, 2)
            
            return summary
            
        except Exception as e:
            logger.warning(f"分析Excel工作表时出错: {e}")
            return {"error": str(e)}
    
    def _table_to_text(self, table_data: Dict[str, Any]) -> str:
        """将表格数据转换为文本"""
        try:
            if not table_data.get("data"):
                return "[空表格]"
            
            lines = []
            for row in table_data["data"]:
                line = " | ".join(str(cell) for cell in row)
                lines.append(line)
            
            return "\n".join(lines)
            
        except Exception as e:
            logger.warning(f"转换表格为文本时出错: {e}")
            return "[表格转换失败]"
    
    def _excel_to_text(self, sheets: List[Dict[str, Any]]) -> str:
        """将Excel数据转换为文本"""
        try:
            text_parts = []
            
            for sheet in sheets:
                text_parts.append(f"[工作表: {sheet['name']}]")
                text_parts.append(f"行数: {sheet['rows']}, 列数: {sheet['columns']}")
                
                if sheet.get("column_names"):
                    text_parts.append(f"列名: {', '.join(sheet['column_names'])}")
                
                # 添加前几行数据作为示例
                if sheet.get("data"):
                    text_parts.append("数据示例:")
                    for i, row in enumerate(sheet["data"][:5]):  # 只显示前5行
                        row_text = " | ".join(str(v) for v in row.values())
                        text_parts.append(f"  {i+1}: {row_text}")
                    
                    if len(sheet["data"]) > 5:
                        text_parts.append(f"  ... (共 {len(sheet['data'])} 行)")
                
                text_parts.append("")  # 空行分隔
            
            return "\n".join(text_parts)
            
        except Exception as e:
            logger.warning(f"转换Excel为文本时出错: {e}")
            return "[Excel转换失败]"
    
    def get_document_summary(self, file_path: str) -> Dict[str, Any]:
        """获取文档摘要信息"""
        try:
            file_ext = Path(file_path).suffix.lower()
            
            if file_ext == ".docx" and DOCUMENT_AVAILABLE:
                doc = DocxDocument(file_path)
                return {
                    "type": "Word文档",
                    "paragraphs": len(doc.paragraphs),
                    "tables": len(doc.tables),
                    "sections": len(doc.sections),
                    "title": doc.core_properties.title or "无标题",
                    "author": doc.core_properties.author or "未知作者"
                }
            
            elif file_ext in [".xlsx", ".xls"] and DOCUMENT_AVAILABLE:
                workbook = openpyxl.load_workbook(file_path, read_only=True)
                sheet_info = []
                for sheet_name in workbook.sheetnames:
                    sheet = workbook[sheet_name]
                    sheet_info.append({
                        "name": sheet_name,
                        "max_row": sheet.max_row,
                        "max_column": sheet.max_column
                    })
                workbook.close()
                
                return {
                    "type": "Excel工作簿",
                    "sheets": len(workbook.sheetnames),
                    "sheet_info": sheet_info
                }
            
            else:
                return {"error": "不支持的文档类型或缺少依赖"}
                
        except Exception as e:
            logger.error(f"获取文档摘要失败: {e}")
            return {"error": str(e)}