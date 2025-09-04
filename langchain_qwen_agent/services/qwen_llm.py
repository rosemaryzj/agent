"""通义千问大语言模型接口实现"""

import asyncio
import time
from typing import List, Dict, Any, Optional, AsyncGenerator
from loguru import logger
import dashscope
from dashscope import Generation
from dashscope.api_entities.dashscope_response import Role

from langchain_qwen_agent.core.interfaces import BaseLLM
from langchain_qwen_agent.models.config import QwenConfig
from langchain_qwen_agent.models.message import Message, MessageRole
from langchain_qwen_agent.core.exceptions import ModelException, AuthenticationException, TimeoutException
from langchain_qwen_agent.services.retry_handler import RetryHandler, RetryConfig, CircuitBreaker, retry_on_failure


class QwenLLM(BaseLLM):
    """通义千问大语言模型实现"""
    
    def __init__(self, config: QwenConfig):
        """
        初始化通义千问模型
        
        Args:
            config: 通义千问配置
        """
        self.config = config
        self._setup_client()
        self._request_count = 0
        self._last_request_time = 0
        
        # 初始化重试处理器
        self._retry_handler = RetryHandler(RetryConfig(
            max_retries=3,
            base_delay=1.0,
            max_delay=30.0,
            retry_exceptions=[ModelException, TimeoutException, ConnectionError]
        ))
        
        # 初始化熔断器
        self._circuit_breaker = CircuitBreaker(
            failure_threshold=5,
            recovery_timeout=60.0,
            expected_exception=ModelException
        )
        
        logger.info(f"通义千问模型初始化完成: {config.model_name}")
    
    def _setup_client(self) -> None:
        """设置DashScope客户端"""
        try:
            dashscope.api_key = self.config.api_key
            logger.debug("DashScope客户端配置完成")
        except Exception as e:
            raise AuthenticationException(f"DashScope客户端配置失败: {str(e)}")
    
    async def generate(self, prompt: str, **kwargs) -> str:
        """
        生成文本回复
        
        Args:
            prompt: 输入提示
            **kwargs: 额外参数
            
        Returns:
            str: 生成的文本
            
        Raises:
            ModelException: 模型调用失败
        """
        try:
            # 构建消息
            messages = [{"role": "user", "content": prompt}]
            
            # 合并参数
            generation_params = self._build_generation_params(**kwargs)
            
            # 通过熔断器和重试机制调用模型
            response = await self._circuit_breaker.call(
                self._retry_handler.execute_with_retry,
                self._call_generation_api_internal,
                messages,
                generation_params
            )
            
            # 提取回复内容
            return self._extract_response_content(response)
            
        except Exception as e:
            error_msg = f"文本生成失败: {str(e)}"
            logger.error(error_msg)
            raise ModelException(error_msg)
    
    async def chat(self, messages: List[Message]) -> str:
        """
        多轮对话
        
        Args:
            messages: 消息列表
            
        Returns:
            str: 生成的回复
            
        Raises:
            ModelException: 模型调用失败
        """
        try:
            # 转换消息格式
            api_messages = self._convert_messages_to_api_format(messages)
            
            # 构建参数
            generation_params = self._build_generation_params()
            
            # 通过熔断器和重试机制调用模型
            response = await self._circuit_breaker.call(
                self._retry_handler.execute_with_retry,
                self._call_generation_api_internal,
                api_messages,
                generation_params
            )
            
            # 提取回复内容
            return self._extract_response_content(response)
            
        except Exception as e:
            error_msg = f"对话生成失败: {str(e)}"
            logger.error(error_msg)
            raise ModelException(error_msg)
    
    async def stream_chat(self, messages: List[Message]) -> AsyncGenerator[str, None]:
        """
        流式对话生成
        
        Args:
            messages: 消息列表
            
        Yields:
            str: 生成的文本片段
        """
        try:
            # 转换消息格式
            api_messages = self._convert_messages_to_api_format(messages)
            
            # 构建参数
            generation_params = self._build_generation_params(stream=True)
            
            # 流式调用
            async for chunk in self._call_stream_generation_api(api_messages, generation_params):
                yield chunk
                
        except Exception as e:
            error_msg = f"流式对话生成失败: {str(e)}"
            logger.error(error_msg)
            raise ModelException(error_msg)
    
    def _convert_messages_to_api_format(self, messages: List[Message]) -> List[Dict[str, str]]:
        """
        转换消息格式为API格式
        
        Args:
            messages: 内部消息格式
            
        Returns:
            List[Dict[str, str]]: API消息格式
        """
        api_messages = []
        
        for message in messages:
            # 映射角色
            if message.role == MessageRole.USER:
                role = "user"
            elif message.role == MessageRole.ASSISTANT:
                role = "assistant"
            elif message.role == MessageRole.SYSTEM:
                role = "system"
            else:
                continue  # 跳过不支持的角色
            
            api_messages.append({
                "role": role,
                "content": message.content
            })
        
        return api_messages
    
    def _build_generation_params(self, stream: bool = False, **kwargs) -> Dict[str, Any]:
        """
        构建生成参数
        
        Args:
            stream: 是否流式生成
            **kwargs: 额外参数
            
        Returns:
            Dict[str, Any]: 生成参数
        """
        params = {
            "model": self.config.model_name,
            "max_tokens": kwargs.get("max_tokens", self.config.max_tokens),
            "temperature": kwargs.get("temperature", self.config.temperature),
            "top_p": kwargs.get("top_p", self.config.top_p),
            "stream": stream
        }
        
        # 添加其他支持的参数
        if "stop" in kwargs:
            params["stop"] = kwargs["stop"]
        if "seed" in kwargs:
            params["seed"] = kwargs["seed"]
        
        return params
    
    async def _call_generation_api_internal(self, messages: List[Dict[str, str]], 
                                           params: Dict[str, Any]) -> Any:
        """
        内部API调用方法（用于重试机制）
        
        Args:
            messages: 消息列表
            params: 生成参数
            
        Returns:
            API响应
        """
        # 限流控制
        await self._rate_limit()
        
        try:
            # 异步调用DashScope API
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: Generation.call(
                    messages=messages,
                    **params
                )
            )
            
            # 检查响应状态
            self._check_response_status(response)
            
            self._request_count += 1
            logger.debug(f"API调用成功，请求计数: {self._request_count}")
            
            return response
            
        except Exception as e:
            if "rate limit" in str(e).lower():
                raise ModelException("API调用频率限制，请稍后重试")
            elif "authentication" in str(e).lower():
                raise AuthenticationException("API认证失败，请检查密钥")
            else:
                raise ModelException(f"API调用失败: {str(e)}")
    
    async def _call_generation_api(self, messages: List[Dict[str, str]], 
                                 params: Dict[str, Any]) -> Any:
        """
        调用生成API（保持向后兼容）
        
        Args:
            messages: 消息列表
            params: 生成参数
            
        Returns:
            API响应
        """
        return await self._call_generation_api_internal(messages, params)
    
    async def _call_stream_generation_api(self, messages: List[Dict[str, str]], 
                                        params: Dict[str, Any]) -> AsyncGenerator[str, None]:
        """
        流式调用生成API
        
        Args:
            messages: 消息列表
            params: 生成参数
            
        Yields:
            str: 文本片段
        """
        # 限流控制
        await self._rate_limit()
        
        try:
            loop = asyncio.get_event_loop()
            previous_content = ""  # 用于跟踪之前的累积内容
            
            # 创建流式生成器
            def _stream_generator():
                responses = Generation.call(
                    messages=messages,
                    **params
                )
                for response in responses:
                    yield response
            
            # 异步处理流式响应
            generator = await loop.run_in_executor(None, _stream_generator)
            
            for response in generator:
                self._check_response_status(response)
                content = self._extract_response_content(response)
                
                # 过滤掉空内容
                if content and content.strip():
                    # 检查是否为累积内容（通义千问API返回的是累积内容）
                    if content.startswith(previous_content) and len(content) > len(previous_content):
                        # 计算增量内容
                        delta = content[len(previous_content):]
                        if delta:  # 只要有增量内容就返回
                            for char in delta:
                                yield char
                            previous_content = content
                    elif content != previous_content:
                        # 如果不是累积内容或者是全新内容，直接返回
                        for char in content:
                            yield char
                        previous_content = content
                    
        except Exception as e:
            raise ModelException(f"流式API调用失败: {str(e)}")
    
    def _check_response_status(self, response: Any) -> None:
        """
        检查响应状态
        
        Args:
            response: API响应
            
        Raises:
            ModelException: 响应状态异常
        """
        if response.status_code != 200:
            error_msg = f"API调用失败，状态码: {response.status_code}"
            if hasattr(response, 'message'):
                error_msg += f"，错误信息: {response.message}"
            raise ModelException(error_msg)
    
    def _extract_response_content(self, response: Any) -> str:
        """
        提取响应内容
        
        Args:
            response: API响应
            
        Returns:
            str: 响应内容
        """
        try:
            if hasattr(response, 'output') and hasattr(response.output, 'text'):
                return response.output.text
            elif hasattr(response, 'output') and hasattr(response.output, 'choices'):
                choices = response.output.choices
                if choices and len(choices) > 0:
                    choice = choices[0]
                    if hasattr(choice, 'message') and hasattr(choice.message, 'content'):
                        return choice.message.content
            
            # 如果无法提取内容，返回空字符串
            logger.warning("无法从响应中提取内容")
            return ""
            
        except Exception as e:
            logger.error(f"响应内容提取失败: {str(e)}")
            return ""
    
    async def _rate_limit(self) -> None:
        """限流控制"""
        current_time = time.time()
        time_since_last_request = current_time - self._last_request_time
        
        # 简单的限流：每秒最多1个请求
        min_interval = 1.0
        if time_since_last_request < min_interval:
            sleep_time = min_interval - time_since_last_request
            await asyncio.sleep(sleep_time)
        
        self._last_request_time = time.time()
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        获取模型信息
        
        Returns:
            Dict[str, Any]: 模型信息
        """
        return {
            "model_name": self.config.model_name,
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "request_count": self._request_count
        }
    
    def reset_request_count(self) -> None:
        """重置请求计数"""
        self._request_count = 0
        logger.debug("请求计数已重置")
    
    async def test_connection(self) -> bool:
        """
        测试连接
        
        Returns:
            bool: 连接是否正常
        """
        try:
            test_response = await self.generate("你好", max_tokens=10)
            return len(test_response) > 0
        except Exception as e:
            logger.error(f"连接测试失败: {str(e)}")
            return False  
  
    async def chat_with_timeout(self, messages: List[Message], timeout: float = 30.0) -> str:
        """
        带超时的对话
        
        Args:
            messages: 消息列表
            timeout: 超时时间(秒)
            
        Returns:
            str: 生成的回复
            
        Raises:
            TimeoutException: 超时异常
            ModelException: 模型调用失败
        """
        try:
            return await asyncio.wait_for(self.chat(messages), timeout=timeout)
        except asyncio.TimeoutError:
            raise TimeoutException(f"对话生成超时 ({timeout}秒)")
    
    async def generate_with_timeout(self, prompt: str, timeout: float = 30.0, **kwargs) -> str:
        """
        带超时的文本生成
        
        Args:
            prompt: 输入提示
            timeout: 超时时间(秒)
            **kwargs: 额外参数
            
        Returns:
            str: 生成的文本
            
        Raises:
            TimeoutException: 超时异常
            ModelException: 模型调用失败
        """
        try:
            return await asyncio.wait_for(self.generate(prompt, **kwargs), timeout=timeout)
        except asyncio.TimeoutError:
            raise TimeoutException(f"文本生成超时 ({timeout}秒)")
    
    def get_circuit_breaker_state(self) -> Dict[str, Any]:
        """
        获取熔断器状态
        
        Returns:
            Dict[str, Any]: 熔断器状态信息
        """
        return self._circuit_breaker.get_state()
    
    def reset_circuit_breaker(self) -> None:
        """重置熔断器"""
        self._circuit_breaker.failure_count = 0
        self._circuit_breaker.state = "CLOSED"
        self._circuit_breaker.last_failure_time = None
        logger.info("熔断器已重置")
    
    async def health_check(self) -> Dict[str, Any]:
        """
        健康检查
        
        Returns:
            Dict[str, Any]: 健康状态信息
        """
        health_info = {
            "status": "unknown",
            "model_info": self.get_model_info(),
            "circuit_breaker": self.get_circuit_breaker_state(),
            "connection_test": False,
            "response_time": None
        }
        
        try:
            start_time = time.time()
            connection_ok = await self.test_connection()
            response_time = time.time() - start_time
            
            health_info["connection_test"] = connection_ok
            health_info["response_time"] = response_time
            health_info["status"] = "healthy" if connection_ok else "unhealthy"
            
        except Exception as e:
            health_info["status"] = "unhealthy"
            health_info["error"] = str(e)
            logger.error(f"健康检查失败: {str(e)}")
        
        return health_info