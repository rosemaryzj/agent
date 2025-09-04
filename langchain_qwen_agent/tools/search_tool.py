"""搜索工具实现"""

import aiohttp
import asyncio
from typing import Dict, Any, List, Optional
from urllib.parse import quote_plus
from loguru import logger

from langchain_qwen_agent.tools.base_tool import BaseToolImpl
from langchain_qwen_agent.core.exceptions import ToolException


class WebSearchTool(BaseToolImpl):
    """网络搜索工具"""
    
    def __init__(self, api_key: Optional[str] = None, search_engine: str = "duckduckgo"):
        """
        初始化搜索工具
        
        Args:
            api_key: 搜索引擎API密钥（如果需要）
            search_engine: 搜索引擎类型
        """
        self.api_key = api_key
        self.search_engine = search_engine
        super().__init__()
    
    @property
    def name(self) -> str:
        return "web_search"
    
    @property
    def description(self) -> str:
        return "在互联网上搜索信息"
    
    @property
    def category(self) -> str:
        return "search"
    
    def _setup_parameters(self):
        self.add_parameter("query", "string", "搜索查询词")
        self.add_parameter("max_results", "integer", "最大结果数", required=False, default=5)
        self.add_parameter("language", "string", "搜索语言", required=False, default="zh-CN")
    
    async def _execute_impl(self, **kwargs) -> List[Dict[str, Any]]:
        query = kwargs["query"]
        max_results = kwargs["max_results"]
        language = kwargs["language"]
        
        if self.search_engine == "duckduckgo":
            return await self._search_duckduckgo(query, max_results, language)
        else:
            raise ToolException(f"不支持的搜索引擎: {self.search_engine}")
    
    async def _search_duckduckgo(self, query: str, max_results: int, language: str) -> List[Dict[str, Any]]:
        """
        使用DuckDuckGo搜索
        
        Args:
            query: 搜索查询
            max_results: 最大结果数
            language: 语言
            
        Returns:
            List[Dict[str, Any]]: 搜索结果
        """
        try:
            # 使用DuckDuckGo HTML搜索页面进行搜索
            import re
            from urllib.parse import quote_plus
            
            # 构建搜索URL
            encoded_query = quote_plus(query)
            url = f"https://html.duckduckgo.com/html/?q={encoded_query}"
            
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            
            async with aiohttp.ClientSession() as session:
                async with session.get(url, headers=headers, timeout=15) as response:
                    if response.status == 200:
                        html_content = await response.text()
                        return self._parse_duckduckgo_html(html_content, max_results, query)
                    else:
                        logger.warning(f"DuckDuckGo搜索返回状态码: {response.status}，使用备用搜索结果")
                        return self._generate_fallback_results(query, max_results)
        
        except asyncio.TimeoutError:
            logger.warning("DuckDuckGo搜索超时，使用备用搜索结果")
            return self._generate_fallback_results(query, max_results)
        except Exception as e:
            logger.warning(f"DuckDuckGo搜索失败: {str(e)}，使用备用搜索结果")
            return self._generate_fallback_results(query, max_results)
    
    def _parse_duckduckgo_html(self, html_content: str, max_results: int, query: str) -> List[Dict[str, Any]]:
        """
        解析DuckDuckGo HTML搜索结果
        
        Args:
            html_content: HTML响应内容
            max_results: 最大结果数
            query: 搜索查询
            
        Returns:
            List[Dict[str, Any]]: 解析后的结果
        """
        import re
        
        results = []
        
        try:
            # 使用正则表达式提取搜索结果
            # 匹配结果链接和标题
            link_pattern = r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>([^<]+)</a>'
            snippet_pattern = r'<a[^>]*class="[^"]*result__snippet[^"]*"[^>]*>([^<]+)</a>'
            
            links = re.findall(link_pattern, html_content)
            snippets = re.findall(snippet_pattern, html_content)
            
            # 组合结果
            for i, (url, title) in enumerate(links[:max_results]):
                snippet = snippets[i] if i < len(snippets) else f"关于 '{query}' 的搜索结果"
                
                results.append({
                    "title": title.strip(),
                    "content": snippet.strip(),
                    "url": url,
                    "source": "DuckDuckGo",
                    "type": "web_result"
                })
            
            # 如果没有找到结果，返回备用结果
            if not results:
                return self._generate_fallback_results(query, max_results)
                
        except Exception as e:
            logger.warning(f"解析DuckDuckGo HTML失败: {str(e)}")
            return self._generate_fallback_results(query, max_results)
        
        return results[:max_results]
    
    def _generate_fallback_results(self, query: str, max_results: int) -> List[Dict[str, Any]]:
        """
        生成备用搜索结果
        
        Args:
            query: 搜索查询
            max_results: 最大结果数
            
        Returns:
            List[Dict[str, Any]]: 备用搜索结果
        """
        results = []
        
        # 生成一些通用的搜索建议
        suggestions = [
            {
                "title": f"关于 '{query}' 的搜索建议",
                "content": f"抱歉，当前无法进行网络搜索。建议您：1) 使用浏览器直接搜索 '{query}'；2) 尝试更具体的关键词；3) 查看相关文档或资料。",
                "url": f"https://www.google.com/search?q={quote_plus(query)}",
                "source": "搜索建议",
                "type": "suggestion"
            },
            {
                "title": "搜索提示",
                "content": "您可以尝试使用不同的搜索引擎，如Google、百度、必应等，或者查阅相关的专业网站和文档。",
                "url": f"https://www.baidu.com/s?wd={quote_plus(query)}",
                "source": "搜索建议",
                "type": "suggestion"
            }
        ]
        
        # 根据查询内容提供更具体的建议
        if "天气" in query:
            suggestions.append({
                "title": "天气查询建议",
                "content": "建议使用天气应用、天气网站（如weather.com、中国天气网）或询问语音助手获取准确的天气信息。",
                "url": "https://weather.com",
                "source": "天气建议",
                "type": "weather_suggestion"
            })
        
        if "新闻" in query or "资讯" in query:
            suggestions.append({
                "title": "新闻资讯建议",
                "content": "建议访问新闻网站（如新华网、人民网、BBC、CNN等）获取最新资讯。",
                "url": "https://news.google.com",
                "source": "新闻建议",
                "type": "news_suggestion"
            })
        
        return suggestions[:max_results]


class LocalSearchTool(BaseToolImpl):
    """本地文件搜索工具"""
    
    def __init__(self, search_paths: List[str] = None):
        """
        初始化本地搜索工具
        
        Args:
            search_paths: 搜索路径列表
        """
        self.search_paths = search_paths or ["./"]
        super().__init__()
    
    @property
    def name(self) -> str:
        return "local_search"
    
    @property
    def description(self) -> str:
        return "在本地文件中搜索内容"
    
    @property
    def category(self) -> str:
        return "search"
    
    def _setup_parameters(self):
        self.add_parameter("query", "string", "搜索关键词")
        self.add_parameter("file_types", "string", "文件类型过滤", required=False, default="txt,md,py,js,json")
        self.add_parameter("max_results", "integer", "最大结果数", required=False, default=10)
        self.add_parameter("case_sensitive", "boolean", "是否区分大小写", required=False, default=False)
    
    async def _execute_impl(self, **kwargs) -> List[Dict[str, Any]]:
        query = kwargs["query"]
        file_types = kwargs["file_types"].split(",") if kwargs["file_types"] else []
        max_results = kwargs["max_results"]
        case_sensitive = kwargs["case_sensitive"]
        
        return await self._search_local_files(query, file_types, max_results, case_sensitive)
    
    async def _search_local_files(self, query: str, file_types: List[str], 
                                max_results: int, case_sensitive: bool) -> List[Dict[str, Any]]:
        """
        搜索本地文件
        
        Args:
            query: 搜索关键词
            file_types: 文件类型列表
            max_results: 最大结果数
            case_sensitive: 是否区分大小写
            
        Returns:
            List[Dict[str, Any]]: 搜索结果
        """
        import os
        import re
        
        results = []
        search_query = query if case_sensitive else query.lower()
        
        try:
            for search_path in self.search_paths:
                if not os.path.exists(search_path):
                    continue
                
                for root, dirs, files in os.walk(search_path):
                    for file in files:
                        # 检查文件类型
                        if file_types:
                            file_ext = file.split(".")[-1].lower()
                            if file_ext not in file_types:
                                continue
                        
                        file_path = os.path.join(root, file)
                        
                        try:
                            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                                content = f.read()
                                search_content = content if case_sensitive else content.lower()
                                
                                if search_query in search_content:
                                    # 找到匹配的行
                                    lines = content.split('\n')
                                    matching_lines = []
                                    
                                    for i, line in enumerate(lines):
                                        check_line = line if case_sensitive else line.lower()
                                        if search_query in check_line:
                                            matching_lines.append({
                                                "line_number": i + 1,
                                                "content": line.strip()
                                            })
                                    
                                    if matching_lines:
                                        results.append({
                                            "file_path": file_path,
                                            "file_name": file,
                                            "matches": matching_lines[:5],  # 最多显示5个匹配行
                                            "total_matches": len(matching_lines)
                                        })
                        
                        except Exception as e:
                            logger.debug(f"无法读取文件 {file_path}: {str(e)}")
                            continue
                        
                        if len(results) >= max_results:
                            break
                    
                    if len(results) >= max_results:
                        break
                
                if len(results) >= max_results:
                    break
            
            return results[:max_results]
        
        except Exception as e:
            raise ToolException(f"本地搜索失败: {str(e)}")


class DatabaseSearchTool(BaseToolImpl):
    """数据库搜索工具"""
    
    def __init__(self, connection_string: Optional[str] = None):
        """
        初始化数据库搜索工具
        
        Args:
            connection_string: 数据库连接字符串
        """
        self.connection_string = connection_string
        super().__init__()
    
    @property
    def name(self) -> str:
        return "database_search"
    
    @property
    def description(self) -> str:
        return "在数据库中搜索数据"
    
    @property
    def category(self) -> str:
        return "search"
    
    def _setup_parameters(self):
        self.add_parameter("table", "string", "表名")
        self.add_parameter("columns", "string", "搜索的列名，用逗号分隔")
        self.add_parameter("query", "string", "搜索关键词")
        self.add_parameter("limit", "integer", "结果限制", required=False, default=10)
    
    async def _execute_impl(self, **kwargs) -> List[Dict[str, Any]]:
        if not self.connection_string:
            raise ToolException("未配置数据库连接")
        
        table = kwargs["table"]
        columns = [col.strip() for col in kwargs["columns"].split(",")]
        query = kwargs["query"]
        limit = kwargs["limit"]
        
        return await self._search_database(table, columns, query, limit)
    
    async def _search_database(self, table: str, columns: List[str], 
                             query: str, limit: int) -> List[Dict[str, Any]]:
        """
        搜索数据库
        
        Args:
            table: 表名
            columns: 列名列表
            query: 搜索关键词
            limit: 结果限制
            
        Returns:
            List[Dict[str, Any]]: 搜索结果
        """
        try:
            # 这里使用SQLite作为示例，实际使用时可以支持其他数据库
            import sqlite3
            
            # 构建搜索条件
            where_conditions = []
            params = []
            
            for column in columns:
                where_conditions.append(f"{column} LIKE ?")
                params.append(f"%{query}%")
            
            where_clause = " OR ".join(where_conditions)
            sql = f"SELECT * FROM {table} WHERE {where_clause} LIMIT ?"
            params.append(limit)
            
            # 执行查询
            conn = sqlite3.connect(self.connection_string)
            conn.row_factory = sqlite3.Row  # 使结果可以按列名访问
            
            cursor = conn.cursor()
            cursor.execute(sql, params)
            rows = cursor.fetchall()
            
            results = []
            for row in rows:
                results.append(dict(row))
            
            conn.close()
            
            return results
        
        except Exception as e:
            raise ToolException(f"数据库搜索失败: {str(e)}")