"""重试处理器"""

import asyncio
import random
from typing import Callable, Any, Optional, Type, Union, List
from functools import wraps
from loguru import logger

from langchain_qwen_agent.core.exceptions import ModelException, TimeoutException


class RetryConfig:
    """重试配置"""
    
    def __init__(
        self,
        max_retries: int = 3,
        base_delay: float = 1.0,
        max_delay: float = 60.0,
        exponential_base: float = 2.0,
        jitter: bool = True,
        retry_exceptions: Optional[List[Type[Exception]]] = None
    ):
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.exponential_base = exponential_base
        self.jitter = jitter
        self.retry_exceptions = retry_exceptions or [Exception]


class RetryHandler:
    """重试处理器"""
    
    def __init__(self, config: RetryConfig):
        self.config = config
    
    async def execute_with_retry(
        self,
        func: Callable,
        *args,
        **kwargs
    ) -> Any:
        """
        执行函数并在失败时重试
        
        Args:
            func: 要执行的函数
            *args: 函数参数
            **kwargs: 函数关键字参数
            
        Returns:
            函数执行结果
            
        Raises:
            Exception: 重试次数耗尽后的最后一个异常
        """
        last_exception = None
        
        for attempt in range(self.config.max_retries + 1):
            try:
                if asyncio.iscoroutinefunction(func):
                    return await func(*args, **kwargs)
                else:
                    return func(*args, **kwargs)
                    
            except Exception as e:
                last_exception = e
                
                # 检查是否应该重试此异常
                if not self._should_retry(e):
                    logger.error(f"不可重试的异常: {str(e)}")
                    raise e
                
                # 如果是最后一次尝试，直接抛出异常
                if attempt == self.config.max_retries:
                    logger.error(f"重试次数耗尽，最后异常: {str(e)}")
                    raise e
                
                # 计算延迟时间
                delay = self._calculate_delay(attempt)
                
                logger.warning(
                    f"第{attempt + 1}次尝试失败: {str(e)}，"
                    f"{delay:.2f}秒后重试 (剩余{self.config.max_retries - attempt}次)"
                )
                
                await asyncio.sleep(delay)
        
        # 理论上不会到达这里
        raise last_exception
    
    def _should_retry(self, exception: Exception) -> bool:
        """
        判断是否应该重试
        
        Args:
            exception: 异常对象
            
        Returns:
            bool: 是否应该重试
        """
        # 检查异常类型
        for retry_exception in self.config.retry_exceptions:
            if isinstance(exception, retry_exception):
                # 特殊处理某些不应该重试的情况
                error_msg = str(exception).lower()
                
                # 认证错误不重试
                if "authentication" in error_msg or "unauthorized" in error_msg:
                    return False
                
                # 参数错误不重试
                if "invalid" in error_msg and "parameter" in error_msg:
                    return False
                
                # 配额耗尽不重试
                if "quota" in error_msg and "exceeded" in error_msg:
                    return False
                
                return True
        
        return False
    
    def _calculate_delay(self, attempt: int) -> float:
        """
        计算延迟时间
        
        Args:
            attempt: 当前尝试次数 (从0开始)
            
        Returns:
            float: 延迟时间(秒)
        """
        # 指数退避
        delay = self.config.base_delay * (self.config.exponential_base ** attempt)
        
        # 限制最大延迟
        delay = min(delay, self.config.max_delay)
        
        # 添加随机抖动
        if self.config.jitter:
            jitter_range = delay * 0.1  # 10%的抖动
            jitter = random.uniform(-jitter_range, jitter_range)
            delay += jitter
        
        return max(0, delay)


def retry_on_failure(
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    exponential_base: float = 2.0,
    jitter: bool = True,
    retry_exceptions: Optional[List[Type[Exception]]] = None
):
    """
    重试装饰器
    
    Args:
        max_retries: 最大重试次数
        base_delay: 基础延迟时间
        max_delay: 最大延迟时间
        exponential_base: 指数退避基数
        jitter: 是否添加随机抖动
        retry_exceptions: 需要重试的异常类型列表
    """
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            config = RetryConfig(
                max_retries=max_retries,
                base_delay=base_delay,
                max_delay=max_delay,
                exponential_base=exponential_base,
                jitter=jitter,
                retry_exceptions=retry_exceptions
            )
            
            handler = RetryHandler(config)
            return await handler.execute_with_retry(func, *args, **kwargs)
        
        return wrapper
    return decorator


class CircuitBreaker:
    """熔断器"""
    
    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: float = 60.0,
        expected_exception: Type[Exception] = Exception
    ):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.expected_exception = expected_exception
        
        self.failure_count = 0
        self.last_failure_time = None
        self.state = "CLOSED"  # CLOSED, OPEN, HALF_OPEN
    
    async def call(self, func: Callable, *args, **kwargs) -> Any:
        """
        通过熔断器调用函数
        
        Args:
            func: 要调用的函数
            *args: 函数参数
            **kwargs: 函数关键字参数
            
        Returns:
            函数执行结果
            
        Raises:
            Exception: 熔断器开启时抛出异常
        """
        if self.state == "OPEN":
            if self._should_attempt_reset():
                self.state = "HALF_OPEN"
                logger.info("熔断器进入半开状态")
            else:
                raise ModelException("熔断器开启，服务暂时不可用")
        
        try:
            if asyncio.iscoroutinefunction(func):
                result = await func(*args, **kwargs)
            else:
                result = func(*args, **kwargs)
            
            # 调用成功，重置失败计数
            self._on_success()
            return result
            
        except self.expected_exception as e:
            self._on_failure()
            raise e
    
    def _should_attempt_reset(self) -> bool:
        """判断是否应该尝试重置熔断器"""
        if self.last_failure_time is None:
            return True
        
        import time
        return time.time() - self.last_failure_time >= self.recovery_timeout
    
    def _on_success(self) -> None:
        """成功时的处理"""
        self.failure_count = 0
        if self.state == "HALF_OPEN":
            self.state = "CLOSED"
            logger.info("熔断器已关闭")
    
    def _on_failure(self) -> None:
        """失败时的处理"""
        import time
        self.failure_count += 1
        self.last_failure_time = time.time()
        
        if self.failure_count >= self.failure_threshold:
            self.state = "OPEN"
            logger.warning(f"熔断器已开启，失败次数: {self.failure_count}")
    
    def get_state(self) -> dict:
        """获取熔断器状态"""
        return {
            "state": self.state,
            "failure_count": self.failure_count,
            "failure_threshold": self.failure_threshold,
            "last_failure_time": self.last_failure_time
        }