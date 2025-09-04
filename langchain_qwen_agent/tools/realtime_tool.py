"""实时功能工具"""

import aiohttp
import json
import re
from typing import Dict, Any, List, Optional, Union
from datetime import datetime, timezone
from urllib.parse import urlencode, urlparse
import xml.etree.ElementTree as ET

try:
    import feedparser
    FEEDPARSER_AVAILABLE = True
except ImportError:
    FEEDPARSER_AVAILABLE = False

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

from .base_tool import BaseToolImpl, ToolResult, ToolParameter
from ..services.qwen_llm import QwenLLM


class RealtimeTool(BaseToolImpl):
    """实时功能工具，支持联网搜索、实时数据获取、API调用、新闻获取等功能"""
    
    def __init__(self, llm: Optional[QwenLLM] = None):
        self.llm = llm
        self.session = None
        self._parameters = []
        self._setup_parameters()
        
        # 常用API端点
        self.api_endpoints = {
            "weather": "https://api.openweathermap.org/data/2.5/weather",
            "news": "https://newsapi.org/v2/top-headlines",
            "currency": "https://api.exchangerate-api.com/v4/latest",
            "stock": "https://api.polygon.io/v1/last/stocks",
            "crypto": "https://api.coingecko.com/api/v3/simple/price",
            "time": "http://worldtimeapi.org/api/timezone"
        }
        
        # RSS新闻源
        self.news_feeds = {
            "tech": [
                "https://feeds.feedburner.com/TechCrunch",
                "https://www.wired.com/feed/rss",
                "https://feeds.arstechnica.com/arstechnica/index"
            ],
            "general": [
                "https://rss.cnn.com/rss/edition.rss",
                "https://feeds.bbci.co.uk/news/rss.xml",
                "https://www.reuters.com/rssFeed/topNews"
            ],
            "finance": [
                "https://feeds.finance.yahoo.com/rss/2.0/headline",
                "https://www.bloomberg.com/feed/podcast/etf-report.xml"
            ]
        }
        
    async def __aenter__(self):
        self.session = aiohttp.ClientSession()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()
    
    @property
    def name(self) -> str:
        return "realtime_tool"
    
    @property
    def description(self) -> str:
        return "实时功能工具，支持联网搜索、实时数据获取、API调用、新闻获取、天气查询等功能"
    
    @property
    def parameters(self) -> List[ToolParameter]:
        """获取工具参数列表"""
        return self._parameters
    
    def _setup_parameters(self) -> None:
        """设置工具参数"""
        self.add_parameter(
            name="action",
            type="string",
            description="操作类型：web_search(网页搜索), get_news(获取新闻), get_weather(天气查询), get_time(时间查询), api_call(API调用), get_stock(股票查询), get_crypto(加密货币查询), get_currency(汇率查询)",
            required=True
        )
        self.add_parameter(
            name="query",
            type="string",
            description="搜索查询或参数",
            required=False
        )
        self.add_parameter(
            name="location",
            type="string",
            description="位置信息（用于天气查询）",
            required=False
        )
        self.add_parameter(
            name="api_url",
            type="string",
            description="API端点URL",
            required=False
        )
        self.add_parameter(
            name="api_key",
            type="string",
            description="API密钥",
            required=False
        )
        self.add_parameter(
            name="headers",
            type="string",
            description="HTTP头部（JSON格式）",
            required=False
        )
        self.add_parameter(
            name="method",
            type="string",
            description="HTTP方法：GET, POST, PUT, DELETE",
            required=False
        )
        self.add_parameter(
            name="data",
            type="string",
            description="请求数据（JSON格式）",
            required=False
        )
        self.add_parameter(
            name="category",
            type="string",
            description="新闻类别：tech, general, finance, sports, health",
            required=False
        )
        self.add_parameter(
            name="country",
            type="string",
            description="国家代码（如：us, cn, uk）",
            required=False
        )
        self.add_parameter(
            name="symbol",
            type="string",
            description="股票或加密货币符号",
            required=False
        )
        self.add_parameter(
            name="base_currency",
            type="string",
            description="基础货币（如：USD, EUR, CNY）",
            required=False
        )
        self.add_parameter(
            name="target_currency",
            type="string",
            description="目标货币",
            required=False
        )
        self.add_parameter(
            name="timezone",
            type="string",
            description="时区（如：Asia/Shanghai, America/New_York）",
            required=False
        )
    
    async def _execute_impl(self, **kwargs) -> Any:
        """实现基类的抽象方法"""
        action = kwargs.get('action')
        
        if not action:
            raise ValueError("操作类型不能为空")
        
        if not self.session:
            self.session = aiohttp.ClientSession()
        
        # 从kwargs中移除action，避免重复传递
        filtered_kwargs = {k: v for k, v in kwargs.items() if k != 'action'}
        return await self._process_realtime_action(action, **filtered_kwargs)
    
    async def _process_realtime_action(self, action: str, **kwargs) -> Dict[str, Any]:
        """处理实时操作"""
        if action == "web_search":
            return await self._web_search(**kwargs)
        elif action == "get_news":
            return await self._get_news(**kwargs)
        elif action == "get_weather":
            return await self._get_weather(**kwargs)
        elif action == "get_time":
            return await self._get_time(**kwargs)
        elif action == "api_call":
            return await self._api_call(**kwargs)
        elif action == "get_stock":
            return await self._get_stock(**kwargs)
        elif action == "get_crypto":
            return await self._get_crypto(**kwargs)
        elif action == "get_currency":
            return await self._get_currency(**kwargs)
        else:
            raise ValueError(f"不支持的操作: {action}")
    
    async def _web_search(self, **kwargs) -> Dict[str, Any]:
        """网页搜索"""
        query = kwargs.get('query', '')
        
        if not query:
            raise ValueError("搜索查询不能为空")
        
        # 使用DuckDuckGo搜索（无需API密钥）
        search_url = "https://duckduckgo.com/"
        params = {
            'q': query,
            'format': 'json',
            'no_redirect': '1',
            'no_html': '1',
            'skip_disambig': '1'
        }
        
        try:
            async with self.session.get(search_url, params=params) as response:
                if response.status == 200:
                    data = await response.json()
                    
                    results = []
                    
                    # 处理即时答案
                    if data.get('Answer'):
                        results.append({
                            "type": "instant_answer",
                            "title": "即时答案",
                            "content": data['Answer'],
                            "source": data.get('AnswerType', 'DuckDuckGo')
                        })
                    
                    # 处理摘要
                    if data.get('Abstract'):
                        results.append({
                            "type": "abstract",
                            "title": data.get('Heading', '摘要'),
                            "content": data['Abstract'],
                            "source": data.get('AbstractSource', ''),
                            "url": data.get('AbstractURL', '')
                        })
                    
                    # 处理相关主题
                    for topic in data.get('RelatedTopics', [])[:5]:
                        if isinstance(topic, dict) and topic.get('Text'):
                            results.append({
                                "type": "related_topic",
                                "title": topic.get('Text', '')[:100] + '...',
                                "content": topic.get('Text', ''),
                                "url": topic.get('FirstURL', '')
                            })
                    
                    return {
                        "action": "web_search",
                        "query": query,
                        "results": results,
                        "timestamp": datetime.now(timezone.utc).isoformat()
                    }
                else:
                    raise Exception(f"搜索请求失败: {response.status}")
                    
        except Exception as e:
            # 备用搜索方法：使用简单的网页抓取
            return await self._fallback_search(query)
    
    async def _fallback_search(self, query: str) -> Dict[str, Any]:
        """备用搜索方法"""
        # 简单的网页标题抓取
        search_engines = [
            f"https://www.google.com/search?q={urlencode({'q': query})}",
            f"https://www.bing.com/search?q={urlencode({'q': query})}"
        ]
        
        results = []
        
        for url in search_engines:
            try:
                async with self.session.get(url, headers={'User-Agent': 'Mozilla/5.0'}) as response:
                    if response.status == 200:
                        html = await response.text()
                        
                        # 简单的标题提取
                        title_match = re.search(r'<title>(.*?)</title>', html, re.IGNORECASE)
                        if title_match:
                            results.append({
                                "type": "search_result",
                                "title": title_match.group(1),
                                "url": url,
                                "source": urlparse(url).netloc
                            })
                        break
            except:
                continue
        
        return {
            "action": "web_search",
            "query": query,
            "results": results,
            "method": "fallback",
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    
    async def _get_news(self, **kwargs) -> Dict[str, Any]:
        """获取新闻"""
        category = kwargs.get('category', 'general')
        country = kwargs.get('country', 'us')
        query = kwargs.get('query', '')
        
        results = []
        
        # 使用RSS源获取新闻
        if FEEDPARSER_AVAILABLE:
            feeds = self.news_feeds.get(category, self.news_feeds['general'])
            
            for feed_url in feeds[:2]:  # 限制为前2个源
                try:
                    async with self.session.get(feed_url) as response:
                        if response.status == 200:
                            feed_content = await response.text()
                            feed = feedparser.parse(feed_content)
                            
                            for entry in feed.entries[:5]:  # 每个源取5条新闻
                                news_item = {
                                    "title": entry.get('title', ''),
                                    "summary": entry.get('summary', ''),
                                    "url": entry.get('link', ''),
                                    "published": entry.get('published', ''),
                                    "source": feed.feed.get('title', urlparse(feed_url).netloc)
                                }
                                
                                # 如果有查询，进行简单过滤
                                if not query or query.lower() in news_item['title'].lower() or query.lower() in news_item['summary'].lower():
                                    results.append(news_item)
                                
                except Exception as e:
                    continue
        
        # 如果没有RSS解析器，使用简单的网页抓取
        if not results:
            news_sites = [
                "https://www.reuters.com",
                "https://www.bbc.com/news"
            ]
            
            for site in news_sites:
                try:
                    async with self.session.get(site, headers={'User-Agent': 'Mozilla/5.0'}) as response:
                        if response.status == 200:
                            html = await response.text()
                            
                            # 简单的标题提取
                            titles = re.findall(r'<h[1-6][^>]*>(.*?)</h[1-6]>', html, re.IGNORECASE)
                            
                            for title in titles[:5]:
                                # 清理HTML标签
                                clean_title = re.sub(r'<[^>]+>', '', title).strip()
                                if len(clean_title) > 10:  # 过滤太短的标题
                                    results.append({
                                        "title": clean_title,
                                        "url": site,
                                        "source": urlparse(site).netloc,
                                        "method": "web_scraping"
                                    })
                            break
                except:
                    continue
        
        return {
            "action": "get_news",
            "category": category,
            "country": country,
            "query": query,
            "news_count": len(results),
            "news": results[:10],  # 限制返回10条新闻
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    
    async def _get_weather(self, **kwargs) -> Dict[str, Any]:
        """获取天气信息"""
        location = kwargs.get('location', 'Beijing')
        api_key = kwargs.get('api_key')
        
        # 如果有API密钥，使用OpenWeatherMap
        if api_key:
            url = self.api_endpoints['weather']
            params = {
                'q': location,
                'appid': api_key,
                'units': 'metric'
            }
            
            try:
                async with self.session.get(url, params=params) as response:
                    if response.status == 200:
                        data = await response.json()
                        
                        return {
                            "action": "get_weather",
                            "location": location,
                            "weather": {
                                "temperature": data['main']['temp'],
                                "feels_like": data['main']['feels_like'],
                                "humidity": data['main']['humidity'],
                                "pressure": data['main']['pressure'],
                                "description": data['weather'][0]['description'],
                                "wind_speed": data['wind']['speed'],
                                "visibility": data.get('visibility', 'N/A')
                            },
                            "timestamp": datetime.now(timezone.utc).isoformat()
                        }
                    else:
                        raise Exception(f"天气API请求失败: {response.status}")
            except Exception as e:
                return {
                    "action": "get_weather",
                    "location": location,
                    "error": str(e),
                    "suggestion": "请提供有效的OpenWeatherMap API密钥"
                }
        
        # 备用方法：返回模拟数据
        return {
            "action": "get_weather",
            "location": location,
            "weather": {
                "note": "需要API密钥获取实时天气数据",
                "suggestion": "请访问 https://openweathermap.org/api 获取免费API密钥"
            },
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    
    async def _get_time(self, **kwargs) -> Dict[str, Any]:
        """获取时间信息"""
        timezone_name = kwargs.get('timezone', 'UTC')
        
        try:
            # 使用世界时间API
            url = f"http://worldtimeapi.org/api/timezone/{timezone_name}"
            
            async with self.session.get(url) as response:
                if response.status == 200:
                    data = await response.json()
                    
                    return {
                        "action": "get_time",
                        "timezone": timezone_name,
                        "datetime": data['datetime'],
                        "utc_datetime": data['utc_datetime'],
                        "day_of_week": data['day_of_week'],
                        "day_of_year": data['day_of_year'],
                        "week_number": data['week_number'],
                        "timestamp": datetime.now(timezone.utc).isoformat()
                    }
                else:
                    raise Exception(f"时间API请求失败: {response.status}")
                    
        except Exception as e:
            # 备用方法：返回本地时间
            return {
                "action": "get_time",
                "timezone": timezone_name,
                "local_time": datetime.now().isoformat(),
                "utc_time": datetime.now(timezone.utc).isoformat(),
                "error": str(e),
                "note": "返回本地时间"
            }
    
    async def _api_call(self, **kwargs) -> Dict[str, Any]:
        """通用API调用"""
        api_url = kwargs.get('api_url')
        method = kwargs.get('method', 'GET').upper()
        headers = kwargs.get('headers', '{}')
        data = kwargs.get('data', '{}')
        
        if not api_url:
            raise ValueError("API URL不能为空")
        
        try:
            # 解析头部和数据
            if isinstance(headers, str):
                headers = json.loads(headers)
            if isinstance(data, str):
                data = json.loads(data)
            
            # 执行API调用
            async with self.session.request(
                method=method,
                url=api_url,
                headers=headers,
                json=data if method in ['POST', 'PUT', 'PATCH'] else None,
                params=data if method == 'GET' else None
            ) as response:
                
                response_data = {
                    "action": "api_call",
                    "url": api_url,
                    "method": method,
                    "status_code": response.status,
                    "headers": dict(response.headers),
                    "timestamp": datetime.now(timezone.utc).isoformat()
                }
                
                # 尝试解析JSON响应
                try:
                    response_data["response"] = await response.json()
                except:
                    response_data["response"] = await response.text()
                
                return response_data
                
        except Exception as e:
            return {
                "action": "api_call",
                "url": api_url,
                "method": method,
                "error": str(e),
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
    
    async def _get_stock(self, **kwargs) -> Dict[str, Any]:
        """获取股票信息"""
        symbol = kwargs.get('symbol', 'AAPL')
        
        # 使用免费的股票API
        try:
            # Alpha Vantage免费API（需要密钥）
            api_key = kwargs.get('api_key')
            if api_key:
                url = "https://www.alphavantage.co/query"
                params = {
                    'function': 'GLOBAL_QUOTE',
                    'symbol': symbol,
                    'apikey': api_key
                }
                
                async with self.session.get(url, params=params) as response:
                    if response.status == 200:
                        data = await response.json()
                        quote = data.get('Global Quote', {})
                        
                        return {
                            "action": "get_stock",
                            "symbol": symbol,
                            "price": quote.get('05. price'),
                            "change": quote.get('09. change'),
                            "change_percent": quote.get('10. change percent'),
                            "volume": quote.get('06. volume'),
                            "timestamp": datetime.now(timezone.utc).isoformat()
                        }
            
            # 备用方法：返回提示信息
            return {
                "action": "get_stock",
                "symbol": symbol,
                "note": "需要API密钥获取实时股票数据",
                "suggestion": "请访问 https://www.alphavantage.co/support/#api-key 获取免费API密钥",
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
            
        except Exception as e:
            return {
                "action": "get_stock",
                "symbol": symbol,
                "error": str(e),
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
    
    async def _get_crypto(self, **kwargs) -> Dict[str, Any]:
        """获取加密货币信息"""
        symbol = kwargs.get('symbol', 'bitcoin')
        
        try:
            # 使用CoinGecko免费API
            url = self.api_endpoints['crypto']
            params = {
                'ids': symbol,
                'vs_currencies': 'usd,eur,cny'
            }
            
            async with self.session.get(url, params=params) as response:
                if response.status == 200:
                    data = await response.json()
                    
                    if symbol in data:
                        return {
                            "action": "get_crypto",
                            "symbol": symbol,
                            "prices": data[symbol],
                            "timestamp": datetime.now(timezone.utc).isoformat()
                        }
                    else:
                        return {
                            "action": "get_crypto",
                            "symbol": symbol,
                            "error": "未找到该加密货币",
                            "available_symbols": "bitcoin, ethereum, litecoin, etc."
                        }
                else:
                    raise Exception(f"加密货币API请求失败: {response.status}")
                    
        except Exception as e:
            return {
                "action": "get_crypto",
                "symbol": symbol,
                "error": str(e),
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
    
    async def _get_currency(self, **kwargs) -> Dict[str, Any]:
        """获取汇率信息"""
        base_currency = kwargs.get('base_currency', 'USD')
        target_currency = kwargs.get('target_currency', 'EUR')
        
        try:
            # 使用免费汇率API
            url = f"{self.api_endpoints['currency']}/{base_currency}"
            
            async with self.session.get(url) as response:
                if response.status == 200:
                    data = await response.json()
                    
                    rates = data.get('rates', {})
                    
                    result = {
                        "action": "get_currency",
                        "base_currency": base_currency,
                        "date": data.get('date'),
                        "timestamp": datetime.now(timezone.utc).isoformat()
                    }
                    
                    if target_currency:
                        if target_currency in rates:
                            result["exchange_rate"] = {
                                "target_currency": target_currency,
                                "rate": rates[target_currency]
                            }
                        else:
                            result["error"] = f"未找到货币: {target_currency}"
                    else:
                        result["all_rates"] = rates
                    
                    return result
                else:
                    raise Exception(f"汇率API请求失败: {response.status}")
                    
        except Exception as e:
            return {
                "action": "get_currency",
                "base_currency": base_currency,
                "target_currency": target_currency,
                "error": str(e),
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
    
    async def close(self):
        """关闭会话"""
        if self.session:
            await self.session.close()