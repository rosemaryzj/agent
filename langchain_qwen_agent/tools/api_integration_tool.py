"""API集成工具"""

import json
import asyncio
import aiohttp
import hashlib
from typing import Dict, Any, List, Optional, Union, Tuple
from datetime import datetime, timezone
from urllib.parse import urljoin, urlparse
from dataclasses import dataclass
from enum import Enum

from .base_tool import BaseToolImpl, ToolResult, ToolParameter


class HTTPMethod(Enum):
    """HTTP方法"""
    GET = "GET"
    POST = "POST"
    PUT = "PUT"
    DELETE = "DELETE"
    PATCH = "PATCH"
    HEAD = "HEAD"
    OPTIONS = "OPTIONS"


class AuthType(Enum):
    """认证类型"""
    NONE = "none"
    API_KEY = "api_key"
    BEARER_TOKEN = "bearer_token"
    BASIC_AUTH = "basic_auth"
    OAUTH2 = "oauth2"
    CUSTOM = "custom"


@dataclass
class APIEndpoint:
    """API端点配置"""
    name: str
    url: str
    method: HTTPMethod
    auth_type: AuthType
    headers: Dict[str, str]
    params: Dict[str, Any]
    timeout: int
    retry_count: int
    description: str


@dataclass
class APIResponse:
    """API响应"""
    status_code: int
    headers: Dict[str, str]
    data: Any
    response_time: float
    success: bool
    error_message: Optional[str] = None


class APIIntegrationTool(BaseToolImpl):
    """API集成工具，提供与外部服务和API的集成功能"""
    
    def __init__(self):
        super().__init__()
        self.session = None
        self.endpoints = {}
        self.auth_configs = {}
        self.rate_limits = {}
        self.request_cache = {}
        self._setup_parameters()
        
        # 预定义的常用API端点
        self._setup_common_endpoints()
    
    @property
    def name(self) -> str:
        return "api_integration_tool"
    
    @property
    def description(self) -> str:
        return "API集成工具，提供REST API调用、认证管理、响应处理、错误处理等功能"
    
    def _setup_parameters(self) -> None:
        """设置工具参数"""
        self.add_parameter(
            name="action",
            type="string",
            description="操作类型：call_api(调用API), register_endpoint(注册端点), list_endpoints(列出端点), test_endpoint(测试端点), batch_call(批量调用), webhook_handler(Webhook处理), api_discovery(API发现), generate_client(生成客户端)",
            required=True
        )
        self.add_parameter(
            name="endpoint_name",
            type="string",
            description="API端点名称",
            required=False
        )
        self.add_parameter(
            name="url",
            type="string",
            description="API URL",
            required=False
        )
        self.add_parameter(
            name="method",
            type="string",
            description="HTTP方法：GET, POST, PUT, DELETE, PATCH",
            required=False
        )
        self.add_parameter(
            name="headers",
            type="string",
            description="请求头（JSON格式）",
            required=False
        )
        self.add_parameter(
            name="params",
            type="string",
            description="请求参数（JSON格式）",
            required=False
        )
        self.add_parameter(
            name="data",
            type="string",
            description="请求体数据（JSON格式）",
            required=False
        )
        self.add_parameter(
            name="auth_type",
            type="string",
            description="认证类型：none, api_key, bearer_token, basic_auth, oauth2",
            required=False
        )
        self.add_parameter(
            name="auth_config",
            type="string",
            description="认证配置（JSON格式）",
            required=False
        )
        self.add_parameter(
            name="timeout",
            type="integer",
            description="超时时间（秒）",
            required=False
        )
        self.add_parameter(
            name="retry_count",
            type="integer",
            description="重试次数",
            required=False
        )
        self.add_parameter(
            name="cache_duration",
            type="integer",
            description="缓存持续时间（秒）",
            required=False
        )
        self.add_parameter(
            name="endpoints",
            type="string",
            description="批量调用的端点列表（JSON格式）",
            required=False
        )
        self.add_parameter(
            name="webhook_data",
            type="string",
            description="Webhook数据（JSON格式）",
            required=False
        )
        self.add_parameter(
            name="api_spec",
            type="string",
            description="API规范（OpenAPI/Swagger JSON）",
            required=False
        )
    
    async def _execute_impl(self, **kwargs) -> Any:
        """实现基类的抽象方法"""
        action = kwargs.get('action')
        
        if not action:
            raise ValueError("操作类型不能为空")
        
        # 确保session已初始化
        if not self.session:
            await self._init_session()
        
        try:
            # 从kwargs中移除action，避免重复传递
            filtered_kwargs = {k: v for k, v in kwargs.items() if k != 'action'}
            return await self._process_api_action(action, **filtered_kwargs)
        finally:
            # 清理session（如果需要）
            pass
    
    async def _init_session(self):
        """初始化HTTP会话"""
        connector = aiohttp.TCPConnector(
            limit=100,
            limit_per_host=30,
            ttl_dns_cache=300,
            use_dns_cache=True
        )
        
        timeout = aiohttp.ClientTimeout(total=30)
        
        self.session = aiohttp.ClientSession(
            connector=connector,
            timeout=timeout,
            headers={
                'User-Agent': 'LangChain-Qwen-Agent/1.0',
                'Accept': 'application/json',
                'Content-Type': 'application/json'
            }
        )
    
    async def _process_api_action(self, action: str, **kwargs) -> Dict[str, Any]:
        """处理API操作"""
        if action == "call_api":
            return await self._call_api(**kwargs)
        elif action == "register_endpoint":
            return await self._register_endpoint(**kwargs)
        elif action == "list_endpoints":
            return await self._list_endpoints(**kwargs)
        elif action == "test_endpoint":
            return await self._test_endpoint(**kwargs)
        elif action == "batch_call":
            return await self._batch_call(**kwargs)
        elif action == "webhook_handler":
            return await self._webhook_handler(**kwargs)
        elif action == "api_discovery":
            return await self._api_discovery(**kwargs)
        elif action == "generate_client":
            return await self._generate_client(**kwargs)
        else:
            raise ValueError(f"不支持的操作: {action}")
    
    async def _call_api(self, **kwargs) -> Dict[str, Any]:
        """调用API"""
        endpoint_name = kwargs.get('endpoint_name')
        url = kwargs.get('url')
        method = kwargs.get('method', 'GET').upper()
        
        # 如果指定了端点名称，使用预配置的端点
        if endpoint_name and endpoint_name in self.endpoints:
            endpoint = self.endpoints[endpoint_name]
            url = endpoint.url
            method = endpoint.method.value
            base_headers = endpoint.headers.copy()
            base_params = endpoint.params.copy()
            timeout = endpoint.timeout
            retry_count = endpoint.retry_count
        else:
            base_headers = {}
            base_params = {}
            timeout = kwargs.get('timeout', 30)
            retry_count = kwargs.get('retry_count', 3)
        
        if not url:
            raise ValueError("必须提供URL或端点名称")
        
        # 解析参数
        headers = base_headers.copy()
        if kwargs.get('headers'):
            try:
                custom_headers = json.loads(kwargs['headers'])
                headers.update(custom_headers)
            except json.JSONDecodeError:
                raise ValueError("headers参数必须是有效的JSON格式")
        
        params = base_params.copy()
        if kwargs.get('params'):
            try:
                custom_params = json.loads(kwargs['params'])
                params.update(custom_params)
            except json.JSONDecodeError:
                raise ValueError("params参数必须是有效的JSON格式")
        
        data = None
        if kwargs.get('data'):
            try:
                data = json.loads(kwargs['data'])
            except json.JSONDecodeError:
                raise ValueError("data参数必须是有效的JSON格式")
        
        # 处理认证
        auth_type = kwargs.get('auth_type', 'none')
        auth_config = kwargs.get('auth_config', '{}')
        
        try:
            auth_data = json.loads(auth_config)
        except json.JSONDecodeError:
            auth_data = {}
        
        headers = await self._apply_authentication(headers, auth_type, auth_data)
        
        # 检查缓存
        cache_key = self._generate_cache_key(url, method, params, data)
        cache_duration = kwargs.get('cache_duration', 0)
        
        if cache_duration > 0 and cache_key in self.request_cache:
            cached_response = self.request_cache[cache_key]
            if (datetime.now(timezone.utc) - cached_response['timestamp']).seconds < cache_duration:
                return {
                    "action": "call_api",
                    "url": url,
                    "method": method,
                    "response": cached_response['response'],
                    "cached": True,
                    "timestamp": datetime.now(timezone.utc).isoformat()
                }
        
        # 执行API调用
        response = await self._make_request(
            url=url,
            method=method,
            headers=headers,
            params=params,
            data=data,
            timeout=timeout,
            retry_count=retry_count
        )
        
        # 缓存响应
        if cache_duration > 0 and response.success:
            self.request_cache[cache_key] = {
                'response': response.__dict__,
                'timestamp': datetime.now(timezone.utc)
            }
        
        return {
            "action": "call_api",
            "url": url,
            "method": method,
            "response": response.__dict__,
            "cached": False,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    
    async def _register_endpoint(self, **kwargs) -> Dict[str, Any]:
        """注册API端点"""
        endpoint_name = kwargs.get('endpoint_name')
        url = kwargs.get('url')
        method = kwargs.get('method', 'GET')
        
        if not endpoint_name or not url:
            raise ValueError("必须提供端点名称和URL")
        
        # 解析配置
        headers = {}
        if kwargs.get('headers'):
            try:
                headers = json.loads(kwargs['headers'])
            except json.JSONDecodeError:
                raise ValueError("headers参数必须是有效的JSON格式")
        
        params = {}
        if kwargs.get('params'):
            try:
                params = json.loads(kwargs['params'])
            except json.JSONDecodeError:
                raise ValueError("params参数必须是有效的JSON格式")
        
        auth_type = AuthType(kwargs.get('auth_type', 'none'))
        timeout = kwargs.get('timeout', 30)
        retry_count = kwargs.get('retry_count', 3)
        description = kwargs.get('description', '')
        
        # 创建端点配置
        endpoint = APIEndpoint(
            name=endpoint_name,
            url=url,
            method=HTTPMethod(method.upper()),
            auth_type=auth_type,
            headers=headers,
            params=params,
            timeout=timeout,
            retry_count=retry_count,
            description=description
        )
        
        self.endpoints[endpoint_name] = endpoint
        
        # 保存认证配置
        if kwargs.get('auth_config'):
            try:
                auth_config = json.loads(kwargs['auth_config'])
                self.auth_configs[endpoint_name] = auth_config
            except json.JSONDecodeError:
                pass
        
        return {
            "action": "register_endpoint",
            "endpoint_name": endpoint_name,
            "endpoint": endpoint.__dict__,
            "registered_at": datetime.now(timezone.utc).isoformat()
        }
    
    async def _list_endpoints(self, **kwargs) -> Dict[str, Any]:
        """列出所有端点"""
        endpoints_info = {}
        
        for name, endpoint in self.endpoints.items():
            endpoints_info[name] = {
                "url": endpoint.url,
                "method": endpoint.method.value,
                "auth_type": endpoint.auth_type.value,
                "description": endpoint.description,
                "timeout": endpoint.timeout,
                "retry_count": endpoint.retry_count
            }
        
        return {
            "action": "list_endpoints",
            "endpoints": endpoints_info,
            "total_count": len(endpoints_info),
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    
    async def _test_endpoint(self, **kwargs) -> Dict[str, Any]:
        """测试API端点"""
        endpoint_name = kwargs.get('endpoint_name')
        
        if not endpoint_name or endpoint_name not in self.endpoints:
            raise ValueError(f"端点 '{endpoint_name}' 不存在")
        
        endpoint = self.endpoints[endpoint_name]
        
        # 执行测试调用
        start_time = datetime.now(timezone.utc)
        
        try:
            response = await self._make_request(
                url=endpoint.url,
                method=endpoint.method.value,
                headers=endpoint.headers,
                params=endpoint.params,
                timeout=endpoint.timeout,
                retry_count=1  # 测试时只重试一次
            )
            
            test_result = {
                "success": response.success,
                "status_code": response.status_code,
                "response_time": response.response_time,
                "error_message": response.error_message
            }
            
        except Exception as e:
            test_result = {
                "success": False,
                "status_code": 0,
                "response_time": (datetime.now(timezone.utc) - start_time).total_seconds(),
                "error_message": str(e)
            }
        
        return {
            "action": "test_endpoint",
            "endpoint_name": endpoint_name,
            "test_result": test_result,
            "tested_at": datetime.now(timezone.utc).isoformat()
        }
    
    async def _batch_call(self, **kwargs) -> Dict[str, Any]:
        """批量调用API"""
        endpoints_param = kwargs.get('endpoints')
        
        if not endpoints_param:
            raise ValueError("必须提供endpoints参数")
        
        try:
            endpoints_config = json.loads(endpoints_param)
        except json.JSONDecodeError:
            raise ValueError("endpoints参数必须是有效的JSON格式")
        
        if not isinstance(endpoints_config, list):
            raise ValueError("endpoints必须是数组格式")
        
        # 并发执行API调用
        tasks = []
        for config in endpoints_config:
            task = self._call_single_endpoint(config)
            tasks.append(task)
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # 处理结果
        batch_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                batch_results.append({
                    "index": i,
                    "success": False,
                    "error": str(result)
                })
            else:
                batch_results.append({
                    "index": i,
                    "success": True,
                    "result": result
                })
        
        return {
            "action": "batch_call",
            "total_requests": len(endpoints_config),
            "successful_requests": sum(1 for r in batch_results if r["success"]),
            "failed_requests": sum(1 for r in batch_results if not r["success"]),
            "results": batch_results,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    
    async def _webhook_handler(self, **kwargs) -> Dict[str, Any]:
        """处理Webhook"""
        webhook_data = kwargs.get('webhook_data')
        
        if not webhook_data:
            raise ValueError("必须提供webhook_data参数")
        
        try:
            data = json.loads(webhook_data)
        except json.JSONDecodeError:
            raise ValueError("webhook_data必须是有效的JSON格式")
        
        # 验证Webhook签名（如果提供）
        signature_valid = True
        if 'signature' in data and 'secret' in data:
            signature_valid = self._verify_webhook_signature(
                data.get('payload', ''),
                data['signature'],
                data['secret']
            )
        
        # 处理Webhook事件
        event_type = data.get('event_type', 'unknown')
        payload = data.get('payload', {})
        
        processed_result = {
            "event_type": event_type,
            "payload_size": len(str(payload)),
            "signature_valid": signature_valid,
            "processed_at": datetime.now(timezone.utc).isoformat()
        }
        
        # 根据事件类型进行特定处理
        if event_type == "user_action":
            processed_result["action_details"] = self._process_user_action(payload)
        elif event_type == "system_event":
            processed_result["system_details"] = self._process_system_event(payload)
        elif event_type == "data_update":
            processed_result["update_details"] = self._process_data_update(payload)
        
        return {
            "action": "webhook_handler",
            "webhook_result": processed_result,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    
    async def _api_discovery(self, **kwargs) -> Dict[str, Any]:
        """API发现"""
        url = kwargs.get('url')
        
        if not url:
            raise ValueError("必须提供API基础URL")
        
        discovery_results = {
            "base_url": url,
            "discovered_endpoints": [],
            "api_info": {},
            "supported_methods": [],
            "authentication_methods": []
        }
        
        # 尝试发现常见的API文档端点
        doc_endpoints = [
            "/swagger.json",
            "/openapi.json",
            "/api-docs",
            "/docs",
            "/swagger-ui",
            "/redoc",
            "/.well-known/openapi"
        ]
        
        for doc_path in doc_endpoints:
            try:
                doc_url = urljoin(url, doc_path)
                response = await self._make_request(
                    url=doc_url,
                    method="GET",
                    timeout=10,
                    retry_count=1
                )
                
                if response.success:
                    discovery_results["discovered_endpoints"].append({
                        "path": doc_path,
                        "url": doc_url,
                        "type": "documentation",
                        "status_code": response.status_code
                    })
                    
                    # 尝试解析OpenAPI规范
                    if doc_path.endswith('.json') and isinstance(response.data, dict):
                        discovery_results["api_info"] = self._parse_openapi_spec(response.data)
                        
            except Exception:
                continue
        
        # 尝试OPTIONS请求获取支持的方法
        try:
            options_response = await self._make_request(
                url=url,
                method="OPTIONS",
                timeout=10,
                retry_count=1
            )
            
            if options_response.success:
                allow_header = options_response.headers.get('Allow', '')
                if allow_header:
                    discovery_results["supported_methods"] = [
                        method.strip() for method in allow_header.split(',')
                    ]
        except Exception:
            pass
        
        return {
            "action": "api_discovery",
            "discovery_results": discovery_results,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    
    async def _generate_client(self, **kwargs) -> Dict[str, Any]:
        """生成API客户端代码"""
        api_spec = kwargs.get('api_spec')
        
        if not api_spec:
            raise ValueError("必须提供API规范")
        
        try:
            spec = json.loads(api_spec)
        except json.JSONDecodeError:
            raise ValueError("api_spec必须是有效的JSON格式")
        
        # 生成Python客户端代码
        client_code = self._generate_python_client(spec)
        
        return {
            "action": "generate_client",
            "client_code": client_code,
            "language": "python",
            "generated_at": datetime.now(timezone.utc).isoformat()
        }
    
    # 辅助方法
    async def _make_request(self, url: str, method: str, headers: Dict[str, str] = None,
                          params: Dict[str, Any] = None, data: Any = None,
                          timeout: int = 30, retry_count: int = 3) -> APIResponse:
        """执行HTTP请求"""
        headers = headers or {}
        params = params or {}
        
        start_time = datetime.now(timezone.utc)
        
        for attempt in range(retry_count + 1):
            try:
                async with self.session.request(
                    method=method,
                    url=url,
                    headers=headers,
                    params=params,
                    json=data if data else None,
                    timeout=aiohttp.ClientTimeout(total=timeout)
                ) as response:
                    
                    response_time = (datetime.now(timezone.utc) - start_time).total_seconds()
                    
                    # 读取响应数据
                    try:
                        response_data = await response.json()
                    except:
                        response_data = await response.text()
                    
                    return APIResponse(
                        status_code=response.status,
                        headers=dict(response.headers),
                        data=response_data,
                        response_time=response_time,
                        success=200 <= response.status < 300
                    )
                    
            except asyncio.TimeoutError:
                if attempt == retry_count:
                    return APIResponse(
                        status_code=0,
                        headers={},
                        data=None,
                        response_time=(datetime.now(timezone.utc) - start_time).total_seconds(),
                        success=False,
                        error_message="请求超时"
                    )
                await asyncio.sleep(2 ** attempt)  # 指数退避
                
            except Exception as e:
                if attempt == retry_count:
                    return APIResponse(
                        status_code=0,
                        headers={},
                        data=None,
                        response_time=(datetime.now(timezone.utc) - start_time).total_seconds(),
                        success=False,
                        error_message=str(e)
                    )
                await asyncio.sleep(2 ** attempt)
    
    async def _apply_authentication(self, headers: Dict[str, str], auth_type: str, auth_config: Dict[str, Any]) -> Dict[str, str]:
        """应用认证"""
        headers = headers.copy()
        
        if auth_type == "api_key":
            api_key = auth_config.get('api_key')
            key_location = auth_config.get('location', 'header')  # header, query
            key_name = auth_config.get('key_name', 'X-API-Key')
            
            if api_key:
                if key_location == 'header':
                    headers[key_name] = api_key
                # query参数在请求时处理
        
        elif auth_type == "bearer_token":
            token = auth_config.get('token')
            if token:
                headers['Authorization'] = f'Bearer {token}'
        
        elif auth_type == "basic_auth":
            username = auth_config.get('username')
            password = auth_config.get('password')
            if username and password:
                import base64
                credentials = base64.b64encode(f'{username}:{password}'.encode()).decode()
                headers['Authorization'] = f'Basic {credentials}'
        
        elif auth_type == "custom":
            custom_headers = auth_config.get('headers', {})
            headers.update(custom_headers)
        
        return headers
    
    def _generate_cache_key(self, url: str, method: str, params: Dict[str, Any], data: Any) -> str:
        """生成缓存键"""
        key_data = {
            'url': url,
            'method': method,
            'params': params,
            'data': data
        }
        key_string = json.dumps(key_data, sort_keys=True)
        return hashlib.md5(key_string.encode()).hexdigest()
    
    async def _call_single_endpoint(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """调用单个端点"""
        # 从配置中提取参数并调用API
        return await self._call_api(**config)
    
    def _verify_webhook_signature(self, payload: str, signature: str, secret: str) -> bool:
        """验证Webhook签名"""
        import hmac
        
        expected_signature = hmac.new(
            secret.encode(),
            payload.encode(),
            hashlib.sha256
        ).hexdigest()
        
        return hmac.compare_digest(signature, expected_signature)
    
    def _process_user_action(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """处理用户行为事件"""
        return {
            "action_type": payload.get('action_type', 'unknown'),
            "user_id": payload.get('user_id'),
            "timestamp": payload.get('timestamp'),
            "processed": True
        }
    
    def _process_system_event(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """处理系统事件"""
        return {
            "event_name": payload.get('event_name', 'unknown'),
            "severity": payload.get('severity', 'info'),
            "source": payload.get('source'),
            "processed": True
        }
    
    def _process_data_update(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """处理数据更新事件"""
        return {
            "entity_type": payload.get('entity_type'),
            "entity_id": payload.get('entity_id'),
            "operation": payload.get('operation', 'update'),
            "changes": payload.get('changes', {}),
            "processed": True
        }
    
    def _parse_openapi_spec(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        """解析OpenAPI规范"""
        info = {
            "title": spec.get('info', {}).get('title', 'Unknown API'),
            "version": spec.get('info', {}).get('version', '1.0.0'),
            "description": spec.get('info', {}).get('description', ''),
            "base_url": spec.get('servers', [{}])[0].get('url', ''),
            "paths": list(spec.get('paths', {}).keys()),
            "components": list(spec.get('components', {}).get('schemas', {}).keys())
        }
        
        return info
    
    def _generate_python_client(self, spec: Dict[str, Any]) -> str:
        """生成Python客户端代码"""
        api_title = spec.get('info', {}).get('title', 'API').replace(' ', '')
        
        client_code = f'''"""自动生成的API客户端"""

import aiohttp
import asyncio
from typing import Dict, Any, Optional

class {api_title}Client:
    """API客户端"""
    
    def __init__(self, base_url: str, api_key: Optional[str] = None):
        self.base_url = base_url.rstrip('/')
        self.api_key = api_key
        self.session = None
    
    async def __aenter__(self):
        self.session = aiohttp.ClientSession()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()
    
    async def _make_request(self, method: str, path: str, **kwargs) -> Dict[str, Any]:
        """执行HTTP请求"""
        url = f"{{self.base_url}}{{path}}"
        headers = kwargs.get('headers', {{}})
        
        if self.api_key:
            headers['Authorization'] = f'Bearer {{self.api_key}}'
        
        async with self.session.request(method, url, headers=headers, **kwargs) as response:
            return await response.json()
'''
        
        # 为每个路径生成方法
        paths = spec.get('paths', {})
        for path, methods in paths.items():
            for method, details in methods.items():
                if method.upper() in ['GET', 'POST', 'PUT', 'DELETE', 'PATCH']:
                    method_name = self._generate_method_name(path, method)
                    client_code += f'''
    async def {method_name}(self, **kwargs) -> Dict[str, Any]:
        """调用 {method.upper()} {path}"""
        return await self._make_request('{method.upper()}', '{path}', **kwargs)
'''
        
        return client_code
    
    def _generate_method_name(self, path: str, method: str) -> str:
        """生成方法名"""
        # 简化路径为方法名
        path_parts = [part for part in path.split('/') if part and not part.startswith('{')]
        method_name = f"{method.lower()}_{'_'.join(path_parts)}"
        return method_name.replace('-', '_')
    
    def _setup_common_endpoints(self):
        """设置常用API端点"""
        # GitHub API
        self.endpoints['github_user'] = APIEndpoint(
            name='github_user',
            url='https://api.github.com/user',
            method=HTTPMethod.GET,
            auth_type=AuthType.BEARER_TOKEN,
            headers={'Accept': 'application/vnd.github.v3+json'},
            params={},
            timeout=30,
            retry_count=3,
            description='获取GitHub用户信息'
        )
        
        # JSONPlaceholder API（测试用）
        self.endpoints['jsonplaceholder_posts'] = APIEndpoint(
            name='jsonplaceholder_posts',
            url='https://jsonplaceholder.typicode.com/posts',
            method=HTTPMethod.GET,
            auth_type=AuthType.NONE,
            headers={},
            params={},
            timeout=30,
            retry_count=3,
            description='获取测试文章列表'
        )
        
        # OpenWeatherMap API
        self.endpoints['weather_current'] = APIEndpoint(
            name='weather_current',
            url='https://api.openweathermap.org/data/2.5/weather',
            method=HTTPMethod.GET,
            auth_type=AuthType.API_KEY,
            headers={},
            params={},
            timeout=30,
            retry_count=3,
            description='获取当前天气信息'
        )
    
    async def close(self):
        """关闭会话"""
        if self.session:
            await self.session.close()
            self.session = None