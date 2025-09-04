"""文件处理工具实现"""

import os
import json
import csv
import mimetypes
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
from loguru import logger

from langchain_qwen_agent.tools.base_tool import BaseToolImpl
from langchain_qwen_agent.core.exceptions import ToolException


class FileReaderTool(BaseToolImpl):
    """文件读取工具"""
    
    def __init__(self, allowed_paths: Optional[List[str]] = None, max_file_size: int = 10 * 1024 * 1024):
        """
        初始化文件读取工具
        
        Args:
            allowed_paths: 允许访问的路径列表
            max_file_size: 最大文件大小（字节）
        """
        self.allowed_paths = allowed_paths or ["./"]
        self.max_file_size = max_file_size
        super().__init__()
    
    @property
    def name(self) -> str:
        return "file_reader"
    
    @property
    def description(self) -> str:
        return "读取文件内容，支持文本文件、JSON、CSV等格式"
    
    @property
    def category(self) -> str:
        return "file"
    
    def _setup_parameters(self):
        self.add_parameter("file_path", "string", "文件路径")
        self.add_parameter("encoding", "string", "文件编码", required=False, default="utf-8")
        self.add_parameter("max_lines", "integer", "最大读取行数", required=False, default=1000)
    
    async def _execute_impl(self, **kwargs) -> Dict[str, Any]:
        file_path = kwargs["file_path"]
        encoding = kwargs["encoding"]
        max_lines = kwargs["max_lines"]
        
        try:
            # 智能路径处理
            resolved_path = self._resolve_file_path(file_path)
            
            # 安全检查和权限处理
            validation_result = self._validate_file_path_with_suggestions(resolved_path)
            if not validation_result["allowed"]:
                return {
                    "success": False,
                    "error": "文件访问受限",
                    "suggestions": validation_result["suggestions"],
                    "resolved_path": resolved_path,
                    "original_path": file_path
                }
            
            # 获取文件信息
            try:
                file_info = self._get_file_info(resolved_path)
            except FileNotFoundError:
                return {
                    "success": False,
                    "error": "文件不存在",
                    "suggestions": [
                        f"文件 {resolved_path} 不存在",
                        "请检查文件路径是否正确",
                        "确认文件名和扩展名是否正确",
                        "检查文件是否已被移动或删除"
                    ],
                    "resolved_path": resolved_path
                }
            except PermissionError:
                return {
                    "success": False,
                    "error": "文件访问权限不足",
                    "suggestions": [
                        f"无法访问文件 {resolved_path}",
                        "请确保有读取该文件的权限",
                        "检查文件是否被其他程序锁定"
                    ],
                    "resolved_path": resolved_path
                }
            
            # 检查文件大小
            if file_info["size"] > self.max_file_size:
                return {
                    "success": False,
                    "error": "文件过大",
                    "suggestions": [
                        f"文件大小 {file_info['size']} 字节，超过限制 {self.max_file_size} 字节",
                        "尝试读取文件的一部分内容",
                        "或者增加最大文件大小限制"
                    ],
                    "file_info": file_info
                }
            
            # 读取文件内容
            try:
                content = self._read_file_content(resolved_path, encoding, max_lines)
                
                return {
                    "success": True,
                    "file_path": resolved_path,
                    "original_path": file_path,
                    "file_info": file_info,
                    "content": content,
                    "encoding": encoding,
                    "lines_read": len(content.split('\n')) if isinstance(content, str) else None
                }
            except UnicodeDecodeError:
                return {
                    "success": False,
                    "error": "文件编码错误",
                    "suggestions": [
                        f"无法使用 {encoding} 编码读取文件",
                        "尝试使用其他编码，如 'gbk', 'latin-1', 'utf-16'",
                        "或者检查文件是否为二进制文件"
                    ],
                    "resolved_path": resolved_path
                }
        
        except Exception as e:
            return {
                "success": False,
                "error": f"文件读取失败: {str(e)}",
                "suggestions": [
                    "检查文件路径是否正确",
                    "确保文件存在且可访问",
                    "验证文件编码设置是否正确"
                ],
                "file_path": file_path
            }
    
    def _resolve_file_path(self, file_path: str) -> str:
        """
        智能解析文件路径
        
        Args:
            file_path: 原始文件路径
            
        Returns:
            str: 解析后的文件路径
        """
        # 如果是相对路径，转换为当前工作目录下的绝对路径
        if not os.path.isabs(file_path):
            # 优先使用当前工作目录
            cwd_path = os.path.join(os.getcwd(), file_path)
            if self._is_path_allowed(cwd_path):
                return os.path.normpath(cwd_path)
            
            # 尝试使用允许的路径
            for allowed_path in self.allowed_paths:
                candidate_path = os.path.join(allowed_path, file_path)
                if self._is_path_allowed(candidate_path):
                    return os.path.normpath(candidate_path)
        
        return os.path.normpath(os.path.abspath(file_path))
    
    def _is_path_allowed(self, file_path: str) -> bool:
        """
        检查路径是否被允许
        
        Args:
            file_path: 文件路径
            
        Returns:
            bool: 是否允许
        """
        normalized_path = os.path.normpath(os.path.abspath(file_path))
        
        for allowed_path in self.allowed_paths:
            allowed_abs_path = os.path.normpath(os.path.abspath(allowed_path))
            if normalized_path.startswith(allowed_abs_path):
                return True
        return False
    
    def _validate_file_path_with_suggestions(self, file_path: str) -> Dict[str, Any]:
        """
        验证文件路径并提供建议
        
        Args:
            file_path: 文件路径
            
        Returns:
            Dict[str, Any]: 验证结果和建议
        """
        suggestions = []
        
        # 检查是否在允许的路径内
        if not self._is_path_allowed(file_path):
            suggestions.extend([
                f"当前路径 {file_path} 不在允许的访问范围内",
                f"允许的路径包括: {', '.join(self.allowed_paths)}",
                "建议使用相对路径，如 'filename.txt' 或 './folder/filename.txt'",
                "或者请求管理员授权访问该路径"
            ])
            return {"allowed": False, "suggestions": suggestions}
        
        # 检查文件是否存在
        if not os.path.exists(file_path):
            suggestions.extend([
                f"文件 {file_path} 不存在",
                "请检查文件路径是否正确",
                "确认文件名和扩展名是否正确"
            ])
            return {"allowed": False, "suggestions": suggestions}
        
        # 检查是否为文件
        if not os.path.isfile(file_path):
            suggestions.extend([
                f"路径 {file_path} 不是文件",
                "请确保指定的是文件路径而不是目录路径",
                "使用文件管理工具查看目录内容"
            ])
            return {"allowed": False, "suggestions": suggestions}
        
        return {"allowed": True, "suggestions": []}
    
    def _validate_file_path(self, file_path: str) -> None:
        """
        验证文件路径安全性（保留原有方法以兼容性）
        
        Args:
            file_path: 文件路径
            
        Raises:
            ToolException: 路径不安全
        """
        validation_result = self._validate_file_path_with_suggestions(file_path)
        if not validation_result["allowed"]:
            raise ToolException("\n".join(validation_result["suggestions"]))
    
    def _get_file_info(self, file_path: str) -> Dict[str, Any]:
        """
        获取文件信息
        
        Args:
            file_path: 文件路径
            
        Returns:
            Dict[str, Any]: 文件信息
        """
        stat = os.stat(file_path)
        mime_type, _ = mimetypes.guess_type(file_path)
        
        return {
            "name": os.path.basename(file_path),
            "size": stat.st_size,
            "modified_time": stat.st_mtime,
            "mime_type": mime_type,
            "extension": Path(file_path).suffix
        }
    
    def _read_file_content(self, file_path: str, encoding: str, max_lines: int) -> Union[str, Dict, List]:
        """
        读取文件内容
        
        Args:
            file_path: 文件路径
            encoding: 编码
            max_lines: 最大行数
            
        Returns:
            Union[str, Dict, List]: 文件内容
        """
        file_ext = Path(file_path).suffix.lower()
        
        if file_ext == '.json':
            return self._read_json_file(file_path, encoding)
        elif file_ext == '.csv':
            return self._read_csv_file(file_path, encoding, max_lines)
        else:
            return self._read_text_file(file_path, encoding, max_lines)
    
    def _read_text_file(self, file_path: str, encoding: str, max_lines: int) -> str:
        """读取文本文件"""
        with open(file_path, 'r', encoding=encoding) as f:
            lines = []
            for i, line in enumerate(f):
                if i >= max_lines:
                    break
                lines.append(line.rstrip('\n\r'))
            return '\n'.join(lines)
    
    def _read_json_file(self, file_path: str, encoding: str) -> Dict:
        """读取JSON文件"""
        with open(file_path, 'r', encoding=encoding) as f:
            return json.load(f)
    
    def _read_csv_file(self, file_path: str, encoding: str, max_lines: int) -> List[Dict]:
        """读取CSV文件"""
        with open(file_path, 'r', encoding=encoding) as f:
            reader = csv.DictReader(f)
            rows = []
            for i, row in enumerate(reader):
                if i >= max_lines:
                    break
                rows.append(dict(row))
            return rows


class FileWriterTool(BaseToolImpl):
    """文件写入工具"""
    
    def __init__(self, allowed_paths: Optional[List[str]] = None):
        """
        初始化文件写入工具
        
        Args:
            allowed_paths: 允许写入的路径列表
        """
        self.allowed_paths = allowed_paths or ["./"]
        super().__init__()
    
    @property
    def name(self) -> str:
        return "file_writer"
    
    @property
    def description(self) -> str:
        return "写入文件内容，支持文本文件、JSON、CSV等格式"
    
    @property
    def category(self) -> str:
        return "file"
    
    def _setup_parameters(self):
        self.add_parameter("file_path", "string", "文件路径")
        self.add_parameter("content", "string", "文件内容")
        self.add_parameter("encoding", "string", "文件编码", required=False, default="utf-8")
        self.add_parameter("mode", "string", "写入模式", required=False, default="w", 
                         enum=["w", "a", "x"])
    
    async def _execute_impl(self, **kwargs) -> Dict[str, Any]:
        file_path = kwargs["file_path"]
        content = kwargs["content"]
        encoding = kwargs["encoding"]
        mode = kwargs["mode"]
        
        try:
            # 智能路径处理
            resolved_path = self._resolve_file_path(file_path)
            
            # 安全检查和权限处理
            validation_result = self._validate_write_path_with_suggestions(resolved_path, mode)
            if not validation_result["allowed"]:
                return {
                    "success": False,
                    "error": "路径访问受限",
                    "suggestions": validation_result["suggestions"],
                    "resolved_path": resolved_path,
                    "original_path": file_path
                }
            
            # 创建目录（如果不存在）
            dir_path = os.path.dirname(resolved_path)
            if dir_path and not os.path.exists(dir_path):
                try:
                    os.makedirs(dir_path, exist_ok=True)
                except PermissionError:
                    return {
                        "success": False,
                        "error": "目录创建权限不足",
                        "suggestions": [
                            f"请确保对目录 {dir_path} 有写入权限",
                            "尝试使用当前工作目录下的相对路径",
                            "或者手动创建目录后再试"
                        ],
                        "resolved_path": resolved_path
                    }
            
            # 写入文件
            try:
                bytes_written = self._write_file_content(resolved_path, content, encoding, mode)
                
                # 获取文件信息
                file_info = self._get_file_info(resolved_path)
                
                return {
                    "success": True,
                    "file_path": resolved_path,
                    "original_path": file_path,
                    "bytes_written": bytes_written,
                    "file_info": file_info,
                    "mode": mode,
                    "encoding": encoding
                }
            except PermissionError:
                return {
                    "success": False,
                    "error": "文件写入权限不足",
                    "suggestions": [
                        f"请确保对文件 {resolved_path} 有写入权限",
                        "尝试使用不同的文件路径",
                        "检查文件是否被其他程序占用"
                    ],
                    "resolved_path": resolved_path
                }
        
        except Exception as e:
            return {
                "success": False,
                "error": f"文件操作失败: {str(e)}",
                "suggestions": [
                    "检查文件路径是否正确",
                    "确保有足够的磁盘空间",
                    "验证文件编码设置是否正确"
                ],
                "file_path": file_path
            }
    
    def _resolve_file_path(self, file_path: str) -> str:
        """
        智能解析文件路径
        
        Args:
            file_path: 原始文件路径
            
        Returns:
            str: 解析后的文件路径
        """
        # 如果是相对路径，转换为当前工作目录下的绝对路径
        if not os.path.isabs(file_path):
            # 优先使用当前工作目录
            cwd_path = os.path.join(os.getcwd(), file_path)
            if self._is_path_allowed(cwd_path):
                return os.path.normpath(cwd_path)
            
            # 尝试使用允许的路径
            for allowed_path in self.allowed_paths:
                candidate_path = os.path.join(allowed_path, file_path)
                if self._is_path_allowed(candidate_path):
                    return os.path.normpath(candidate_path)
        
        return os.path.normpath(os.path.abspath(file_path))
    
    def _is_path_allowed(self, file_path: str) -> bool:
        """
        检查路径是否被允许
        
        Args:
            file_path: 文件路径
            
        Returns:
            bool: 是否允许
        """
        normalized_path = os.path.normpath(os.path.abspath(file_path))
        
        for allowed_path in self.allowed_paths:
            allowed_abs_path = os.path.normpath(os.path.abspath(allowed_path))
            if normalized_path.startswith(allowed_abs_path):
                return True
        return False
    
    def _validate_write_path_with_suggestions(self, file_path: str, mode: str) -> Dict[str, Any]:
        """
        验证写入路径并提供建议
        
        Args:
            file_path: 文件路径
            mode: 写入模式
            
        Returns:
            Dict[str, Any]: 验证结果和建议
        """
        suggestions = []
        
        # 检查是否在允许的路径内
        if not self._is_path_allowed(file_path):
            suggestions.extend([
                f"当前路径 {file_path} 不在允许的访问范围内",
                f"允许的路径包括: {', '.join(self.allowed_paths)}",
                "建议使用相对路径，如 'filename.txt' 或 './folder/filename.txt'",
                "或者请求管理员授权访问该路径"
            ])
            return {"allowed": False, "suggestions": suggestions}
        
        # 检查文件是否已存在（对于 'x' 模式）
        if mode == 'x' and os.path.exists(file_path):
            suggestions.extend([
                f"文件 {file_path} 已存在，无法使用 'x' 模式",
                "建议使用 'w' 模式覆盖文件，或使用 'a' 模式追加内容",
                "或者选择不同的文件名"
            ])
            return {"allowed": False, "suggestions": suggestions}
        
        return {"allowed": True, "suggestions": []}
    
    def _validate_write_path(self, file_path: str, mode: str) -> None:
        """
        验证写入路径安全性（保留原有方法以兼容性）
        
        Args:
            file_path: 文件路径
            mode: 写入模式
            
        Raises:
            ToolException: 路径不安全
        """
        validation_result = self._validate_write_path_with_suggestions(file_path, mode)
        if not validation_result["allowed"]:
            raise ToolException("\n".join(validation_result["suggestions"]))
    
    def _write_file_content(self, file_path: str, content: str, encoding: str, mode: str) -> int:
        """
        写入文件内容
        
        Args:
            file_path: 文件路径
            content: 内容
            encoding: 编码
            mode: 写入模式
            
        Returns:
            int: 写入的字节数
        """
        with open(file_path, mode, encoding=encoding) as f:
            f.write(content)
            return len(content.encode(encoding))
    
    def _get_file_info(self, file_path: str) -> Dict[str, Any]:
        """获取文件信息"""
        stat = os.stat(file_path)
        return {
            "name": os.path.basename(file_path),
            "size": stat.st_size,
            "modified_time": stat.st_mtime
        }


class FileManagerTool(BaseToolImpl):
    """文件管理工具"""
    
    def __init__(self, allowed_paths: Optional[List[str]] = None):
        """
        初始化文件管理工具
        
        Args:
            allowed_paths: 允许操作的路径列表
        """
        self.allowed_paths = allowed_paths or ["./"]
        super().__init__()
    
    @property
    def name(self) -> str:
        return "file_manager"
    
    @property
    def description(self) -> str:
        return "文件和目录管理操作，如列出目录、创建目录、删除文件等"
    
    @property
    def category(self) -> str:
        return "file"
    
    def _setup_parameters(self):
        self.add_parameter("operation", "string", "操作类型", 
                         enum=["list", "mkdir", "delete", "move", "copy", "exists"])
        self.add_parameter("path", "string", "文件或目录路径")
        self.add_parameter("target_path", "string", "目标路径（用于move和copy操作）", required=False)
        self.add_parameter("recursive", "boolean", "是否递归操作", required=False, default=False)
    
    async def _execute_impl(self, **kwargs) -> Dict[str, Any]:
        operation = kwargs["operation"]
        path = kwargs["path"]
        target_path = kwargs.get("target_path")
        recursive = kwargs["recursive"]
        
        try:
            # 验证路径
            self._validate_path(path)
            if target_path:
                self._validate_path(target_path)
            
            # 执行操作
            if operation == "list":
                result = self._list_directory(path, recursive)
            elif operation == "mkdir":
                result = self._create_directory(path)
            elif operation == "delete":
                result = self._delete_path(path, recursive)
            elif operation == "move":
                result = self._move_path(path, target_path)
            elif operation == "copy":
                result = self._copy_path(path, target_path, recursive)
            elif operation == "exists":
                result = self._check_exists(path)
            else:
                raise ToolException(f"不支持的操作: {operation}")
            
            return {
                "operation": operation,
                "path": path,
                "target_path": target_path,
                "result": result
            }
        
        except Exception as e:
            raise ToolException(f"文件操作失败: {str(e)}")
    
    def _validate_path(self, path: str) -> None:
        """验证路径安全性"""
        normalized_path = os.path.normpath(os.path.abspath(path))
        
        allowed = False
        for allowed_path in self.allowed_paths:
            allowed_abs_path = os.path.normpath(os.path.abspath(allowed_path))
            if normalized_path.startswith(allowed_abs_path):
                allowed = True
                break
        
        if not allowed:
            raise ToolException(f"不允许操作路径: {path}")
    
    def _list_directory(self, path: str, recursive: bool) -> List[Dict[str, Any]]:
        """列出目录内容"""
        if not os.path.exists(path):
            raise ToolException(f"路径不存在: {path}")
        
        if not os.path.isdir(path):
            raise ToolException(f"路径不是目录: {path}")
        
        items = []
        
        if recursive:
            for root, dirs, files in os.walk(path):
                for name in dirs + files:
                    item_path = os.path.join(root, name)
                    items.append(self._get_path_info(item_path))
        else:
            for item in os.listdir(path):
                item_path = os.path.join(path, item)
                items.append(self._get_path_info(item_path))
        
        return items
    
    def _create_directory(self, path: str) -> Dict[str, Any]:
        """创建目录"""
        os.makedirs(path, exist_ok=True)
        return {"created": True, "path": path}
    
    def _delete_path(self, path: str, recursive: bool) -> Dict[str, Any]:
        """删除文件或目录"""
        if not os.path.exists(path):
            raise ToolException(f"路径不存在: {path}")
        
        if os.path.isfile(path):
            os.remove(path)
            return {"deleted": True, "type": "file", "path": path}
        elif os.path.isdir(path):
            if recursive:
                import shutil
                shutil.rmtree(path)
            else:
                os.rmdir(path)
            return {"deleted": True, "type": "directory", "path": path}
        else:
            raise ToolException(f"未知的路径类型: {path}")
    
    def _move_path(self, source: str, target: str) -> Dict[str, Any]:
        """移动文件或目录"""
        if not os.path.exists(source):
            raise ToolException(f"源路径不存在: {source}")
        
        import shutil
        shutil.move(source, target)
        return {"moved": True, "source": source, "target": target}
    
    def _copy_path(self, source: str, target: str, recursive: bool) -> Dict[str, Any]:
        """复制文件或目录"""
        if not os.path.exists(source):
            raise ToolException(f"源路径不存在: {source}")
        
        import shutil
        
        if os.path.isfile(source):
            shutil.copy2(source, target)
            return {"copied": True, "type": "file", "source": source, "target": target}
        elif os.path.isdir(source):
            if recursive:
                shutil.copytree(source, target)
            else:
                raise ToolException("复制目录需要设置 recursive=True")
            return {"copied": True, "type": "directory", "source": source, "target": target}
        else:
            raise ToolException(f"未知的路径类型: {source}")
    
    def _check_exists(self, path: str) -> Dict[str, Any]:
        """检查路径是否存在"""
        exists = os.path.exists(path)
        result = {"exists": exists, "path": path}
        
        if exists:
            result.update(self._get_path_info(path))
        
        return result
    
    def _get_path_info(self, path: str) -> Dict[str, Any]:
        """获取路径信息"""
        stat = os.stat(path)
        
        return {
            "name": os.path.basename(path),
            "path": path,
            "type": "directory" if os.path.isdir(path) else "file",
            "size": stat.st_size,
            "modified_time": stat.st_mtime,
            "permissions": oct(stat.st_mode)[-3:]
        }