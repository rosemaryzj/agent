"""优化的工具执行器实现"""

import asyncio
import hashlib
import json
import time
from typing import Dict, Any, List, Optional, Union, Callable
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from loguru import logger

from langchain_qwen_agent.services.tool_registry import ToolRegistry
from langchain_qwen_agent.services.intelligent_tool_selector import IntelligentToolSelector
from langchain_qwen_agent.core.exceptions import ToolException


@dataclass
class ExecutionResult:
    """工具执行结果"""
    tool_name: str
    success: bool
    result: Any = None
    error: Optional[str] = None
    execution_time: float = 0.0
    cached: bool = False
    retry_count: int = 0
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)


@dataclass
class CacheEntry:
    """缓存条目"""
    result: ExecutionResult
    timestamp: datetime
    access_count: int = 0
    ttl: Optional[int] = None  # 生存时间（秒）
    
    def is_expired(self) -> bool:
        """检查是否过期"""
        if self.ttl is None:
            return False
        return datetime.now() > self.timestamp + timedelta(seconds=self.ttl)
    
    def access(self):
        """记录访问"""
        self.access_count += 1


class ToolExecutionCache:
    """工具执行缓存管理器"""
    
    def __init__(self, max_size: int = 1000, default_ttl: int = 3600):
        """
        初始化缓存管理器
        
        Args:
            max_size: 最大缓存条目数
            default_ttl: 默认生存时间（秒）
        """
        self.cache: Dict[str, CacheEntry] = {}
        self.max_size = max_size
        self.default_ttl = default_ttl
        
        # 工具特定的TTL配置
        self.tool_ttl_config = {
            "web_search": 1800,  # 30分钟
            "file_reader": 3600,  # 1小时
            "statistics": 7200,   # 2小时
        }
        
        logger.info(f"工具执行缓存初始化完成，最大大小: {max_size}")
    
    def _generate_cache_key(self, tool_name: str, parameters: Dict[str, Any]) -> str:
        """
        生成缓存键
        
        Args:
            tool_name: 工具名称
            parameters: 参数
            
        Returns:
            str: 缓存键
        """
        # 创建参数的标准化字符串
        param_str = json.dumps(parameters, sort_keys=True, ensure_ascii=False)
        cache_key = f"{tool_name}:{hashlib.md5(param_str.encode()).hexdigest()}"
        return cache_key
    
    def get(self, tool_name: str, parameters: Dict[str, Any]) -> Optional[ExecutionResult]:
        """
        获取缓存结果
        
        Args:
            tool_name: 工具名称
            parameters: 参数
            
        Returns:
            Optional[ExecutionResult]: 缓存的结果，如果不存在或过期则返回None
        """
        cache_key = self._generate_cache_key(tool_name, parameters)
        
        if cache_key not in self.cache:
            return None
        
        entry = self.cache[cache_key]
        
        # 检查是否过期
        if entry.is_expired():
            del self.cache[cache_key]
            logger.debug(f"缓存条目已过期并删除: {cache_key}")
            return None
        
        # 记录访问并返回结果
        entry.access()
        result = entry.result
        result.cached = True
        
        logger.debug(f"缓存命中: {tool_name}")
        return result
    
    def put(self, tool_name: str, parameters: Dict[str, Any], result: ExecutionResult):
        """
        存储缓存结果
        
        Args:
            tool_name: 工具名称
            parameters: 参数
            result: 执行结果
        """
        # 只缓存成功的结果
        if not result.success:
            return
        
        cache_key = self._generate_cache_key(tool_name, parameters)
        
        # 获取TTL配置
        ttl = self.tool_ttl_config.get(tool_name, self.default_ttl)
        
        # 创建缓存条目
        entry = CacheEntry(
            result=result,
            timestamp=datetime.now(),
            ttl=ttl
        )
        
        # 检查缓存大小限制
        if len(self.cache) >= self.max_size:
            self._evict_oldest()
        
        self.cache[cache_key] = entry
        logger.debug(f"结果已缓存: {tool_name}, TTL: {ttl}秒")
    
    def _evict_oldest(self):
        """驱逐最旧的缓存条目"""
        if not self.cache:
            return
        
        # 找到最旧的条目
        oldest_key = min(self.cache.keys(), 
                        key=lambda k: self.cache[k].timestamp)
        
        del self.cache[oldest_key]
        logger.debug(f"驱逐最旧的缓存条目: {oldest_key}")
    
    def clear(self):
        """清空缓存"""
        self.cache.clear()
        logger.info("缓存已清空")
    
    def get_stats(self) -> Dict[str, Any]:
        """获取缓存统计信息"""
        total_entries = len(self.cache)
        total_accesses = sum(entry.access_count for entry in self.cache.values())
        
        return {
            "total_entries": total_entries,
            "max_size": self.max_size,
            "total_accesses": total_accesses,
            "cache_usage": total_entries / self.max_size if self.max_size > 0 else 0
        }


class RetryManager:
    """重试管理器"""
    
    def __init__(self):
        """初始化重试管理器"""
        # 工具特定的重试配置
        self.retry_config = {
            "web_search": {"max_retries": 3, "base_delay": 1.0, "backoff_factor": 2.0},
            "file_reader": {"max_retries": 2, "base_delay": 0.5, "backoff_factor": 1.5},
            "file_writer": {"max_retries": 2, "base_delay": 0.5, "backoff_factor": 1.5},

            "default": {"max_retries": 2, "base_delay": 1.0, "backoff_factor": 2.0}
        }
        
        # 可重试的错误类型
        self.retryable_errors = [
            "timeout",
            "connection",
            "network",
            "temporary",
            "rate limit",
            "service unavailable"
        ]
    
    def should_retry(self, error: str, retry_count: int, tool_name: str) -> bool:
        """
        判断是否应该重试
        
        Args:
            error: 错误信息
            retry_count: 当前重试次数
            tool_name: 工具名称
            
        Returns:
            bool: 是否应该重试
        """
        config = self.retry_config.get(tool_name, self.retry_config["default"])
        
        # 检查重试次数限制
        if retry_count >= config["max_retries"]:
            return False
        
        # 检查错误类型是否可重试
        error_lower = error.lower()
        return any(retryable in error_lower for retryable in self.retryable_errors)
    
    def calculate_delay(self, retry_count: int, tool_name: str) -> float:
        """
        计算重试延迟
        
        Args:
            retry_count: 重试次数
            tool_name: 工具名称
            
        Returns:
            float: 延迟时间（秒）
        """
        config = self.retry_config.get(tool_name, self.retry_config["default"])
        
        base_delay = config["base_delay"]
        backoff_factor = config["backoff_factor"]
        
        return base_delay * (backoff_factor ** retry_count)


class OptimizedToolExecutor:
    """优化的工具执行器"""
    
    def __init__(self, tool_registry: ToolRegistry, 
                 tool_selector: Optional[IntelligentToolSelector] = None,
                 enable_cache: bool = True,
                 enable_parallel: bool = True,
                 max_concurrent: int = 5):
        """
        初始化优化的工具执行器
        
        Args:
            tool_registry: 工具注册器
            tool_selector: 智能工具选择器
            enable_cache: 是否启用缓存
            enable_parallel: 是否启用并行执行
            max_concurrent: 最大并发数
        """
        self.tool_registry = tool_registry
        self.tool_selector = tool_selector
        self.enable_cache = enable_cache
        self.enable_parallel = enable_parallel
        self.max_concurrent = max_concurrent
        
        # 初始化组件
        self.cache = ToolExecutionCache() if enable_cache else None
        self.retry_manager = RetryManager()
        
        # 并发控制
        self.semaphore = asyncio.Semaphore(max_concurrent)
        
        # 执行统计
        self.execution_stats = {
            "total_executions": 0,
            "successful_executions": 0,
            "failed_executions": 0,
            "cache_hits": 0,
            "total_execution_time": 0.0,
            "parallel_executions": 0,
            "retry_attempts": 0
        }
        
        logger.info(f"优化工具执行器初始化完成，缓存: {enable_cache}, 并行: {enable_parallel}")
    
    async def execute_single_tool(self, tool_name: str, parameters: Dict[str, Any],
                                context: Dict[str, Any] = None) -> ExecutionResult:
        """
        执行单个工具
        
        Args:
            tool_name: 工具名称
            parameters: 工具参数
            context: 执行上下文
            
        Returns:
            ExecutionResult: 执行结果
        """
        start_time = time.time()
        
        try:
            # 检查缓存
            if self.cache:
                cached_result = self.cache.get(tool_name, parameters)
                if cached_result:
                    self.execution_stats["cache_hits"] += 1
                    return cached_result
            
            # 验证工具存在
            if not self.tool_registry.is_tool_available(tool_name):
                return ExecutionResult(
                    tool_name=tool_name,
                    success=False,
                    error=f"工具不存在: {tool_name}",
                    execution_time=time.time() - start_time
                )
            
            # 执行工具（带重试）
            result = await self._execute_with_retry(tool_name, parameters, context)
            
            # 更新统计
            self.execution_stats["total_executions"] += 1
            if result.success:
                self.execution_stats["successful_executions"] += 1
                # 缓存成功结果
                if self.cache:
                    self.cache.put(tool_name, parameters, result)
            else:
                self.execution_stats["failed_executions"] += 1
            
            self.execution_stats["total_execution_time"] += result.execution_time
            
            # 更新工具选择器反馈
            if self.tool_selector:
                self.tool_selector.update_tool_feedback(
                    tool_name, result.success, result.execution_time
                )
            
            return result
            
        except Exception as e:
            execution_time = time.time() - start_time
            logger.error(f"工具执行异常: {tool_name}, {str(e)}")
            
            return ExecutionResult(
                tool_name=tool_name,
                success=False,
                error=f"执行异常: {str(e)}",
                execution_time=execution_time
            )
    
    async def _execute_with_retry(self, tool_name: str, parameters: Dict[str, Any],
                                context: Dict[str, Any] = None) -> ExecutionResult:
        """
        带重试的工具执行
        
        Args:
            tool_name: 工具名称
            parameters: 工具参数
            context: 执行上下文
            
        Returns:
            ExecutionResult: 执行结果
        """
        retry_count = 0
        last_error = None
        
        while True:
            try:
                start_time = time.time()
                
                # 使用信号量控制并发
                async with self.semaphore:
                    result = await self.tool_registry.call_tool(tool_name, **parameters)
                
                execution_time = time.time() - start_time
                
                return ExecutionResult(
                    tool_name=tool_name,
                    success=True,
                    result=result,
                    execution_time=execution_time,
                    retry_count=retry_count
                )
                
            except Exception as e:
                execution_time = time.time() - start_time
                error_msg = str(e)
                last_error = error_msg
                
                # 检查是否应该重试
                if self.retry_manager.should_retry(error_msg, retry_count, tool_name):
                    retry_count += 1
                    self.execution_stats["retry_attempts"] += 1
                    
                    # 计算延迟时间
                    delay = self.retry_manager.calculate_delay(retry_count, tool_name)
                    
                    logger.warning(f"工具 {tool_name} 执行失败，{delay}秒后重试 (第{retry_count}次): {error_msg}")
                    await asyncio.sleep(delay)
                    continue
                else:
                    # 不重试，返回失败结果
                    return ExecutionResult(
                        tool_name=tool_name,
                        success=False,
                        error=error_msg,
                        execution_time=execution_time,
                        retry_count=retry_count
                    )
    
    async def execute_parallel_tools(self, tool_configs: List[Dict[str, Any]],
                                   merge_results: bool = True) -> Union[List[ExecutionResult], Dict[str, Any]]:
        """
        并行执行多个工具
        
        Args:
            tool_configs: 工具配置列表，每个包含 tool_name 和 parameters
            merge_results: 是否合并结果
            
        Returns:
            Union[List[ExecutionResult], Dict[str, Any]]: 执行结果
        """
        if not self.enable_parallel or len(tool_configs) <= 1:
            # 串行执行
            results = []
            for config in tool_configs:
                result = await self.execute_single_tool(
                    config["tool_name"],
                    config.get("parameters", {}),
                    config.get("context", {})
                )
                results.append(result)
            
            return self._merge_results(results) if merge_results else results
        
        # 并行执行
        self.execution_stats["parallel_executions"] += 1
        
        tasks = []
        for config in tool_configs:
            task = self.execute_single_tool(
                config["tool_name"],
                config.get("parameters", {}),
                config.get("context", {})
            )
            tasks.append(task)
        
        try:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # 处理异常结果
            processed_results = []
            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    processed_results.append(ExecutionResult(
                        tool_name=tool_configs[i]["tool_name"],
                        success=False,
                        error=str(result)
                    ))
                else:
                    processed_results.append(result)
            
            logger.info(f"并行执行完成，{len(processed_results)}个工具")
            
            return self._merge_results(processed_results) if merge_results else processed_results
            
        except Exception as e:
            logger.error(f"并行执行失败: {str(e)}")
            return []
    
    def _merge_results(self, results: List[ExecutionResult]) -> Dict[str, Any]:
        """
        合并执行结果
        
        Args:
            results: 执行结果列表
            
        Returns:
            Dict[str, Any]: 合并后的结果
        """
        successful_results = [r for r in results if r.success]
        failed_results = [r for r in results if not r.success]
        
        merged_data = {}
        for result in successful_results:
            merged_data[result.tool_name] = result.result
        
        return {
            "success": len(successful_results) > 0,
            "total_tools": len(results),
            "successful_tools": len(successful_results),
            "failed_tools": len(failed_results),
            "results": merged_data,
            "errors": {r.tool_name: r.error for r in failed_results},
            "execution_summary": {
                "total_time": sum(r.execution_time for r in results),
                "average_time": sum(r.execution_time for r in results) / len(results) if results else 0,
                "cache_hits": sum(1 for r in results if r.cached),
                "retry_attempts": sum(r.retry_count for r in results)
            }
        }
    
    async def execute_tool_chain(self, tool_chain: List[Dict[str, Any]],
                               stop_on_failure: bool = True) -> List[ExecutionResult]:
        """
        执行工具链
        
        Args:
            tool_chain: 工具链配置
            stop_on_failure: 是否在失败时停止
            
        Returns:
            List[ExecutionResult]: 执行结果列表
        """
        results = []
        context = {}
        
        for i, tool_config in enumerate(tool_chain):
            tool_name = tool_config["tool_name"]
            parameters = tool_config.get("parameters", {})
            
            # 处理参数中的上下文引用
            processed_params = self._process_context_references(parameters, context, results)
            
            logger.info(f"执行工具链第 {i+1} 步: {tool_name}")
            
            result = await self.execute_single_tool(tool_name, processed_params)
            results.append(result)
            
            if result.success:
                # 更新上下文
                context[f"step_{i+1}_result"] = result.result
                context[f"{tool_name}_result"] = result.result
            else:
                logger.warning(f"工具链第 {i+1} 步失败: {result.error}")
                if stop_on_failure:
                    logger.error("工具链执行因失败而停止")
                    break
        
        return results
    
    def _process_context_references(self, parameters: Dict[str, Any],
                                  context: Dict[str, Any],
                                  previous_results: List[ExecutionResult]) -> Dict[str, Any]:
        """
        处理参数中的上下文引用
        
        Args:
            parameters: 原始参数
            context: 上下文数据
            previous_results: 之前的执行结果
            
        Returns:
            Dict[str, Any]: 处理后的参数
        """
        processed = {}
        
        for key, value in parameters.items():
            if isinstance(value, str) and value.startswith("$"):
                # 处理上下文引用
                ref_key = value[1:]  # 移除 $ 前缀
                
                if ref_key in context:
                    processed[key] = context[ref_key]
                elif ref_key == "previous_result" and previous_results:
                    last_result = previous_results[-1]
                    processed[key] = last_result.result if last_result.success else None
                else:
                    logger.warning(f"未找到上下文引用: {ref_key}")
                    processed[key] = value
            else:
                processed[key] = value
        
        return processed
    
    async def execute_with_intelligent_selection(self, user_input: str,
                                               context: Dict[str, Any] = None,
                                               max_tools: int = 3) -> List[ExecutionResult]:
        """
        使用智能选择执行工具
        
        Args:
            user_input: 用户输入
            context: 上下文信息
            max_tools: 最大工具数量
            
        Returns:
            List[ExecutionResult]: 执行结果列表
        """
        if not self.tool_selector:
            logger.warning("未配置智能工具选择器")
            return []
        
        try:
            # 获取工具推荐
            selected_tools = await self.tool_selector.select_optimal_tools(
                user_input, context, max_tools
            )
            
            if not selected_tools:
                return [ExecutionResult(
                    tool_name="intelligent_selection",
                    success=False,
                    error="未找到合适的工具"
                )]
            
            # 准备工具配置
            tool_configs = []
            for tool_info in selected_tools:
                tool_configs.append({
                    "tool_name": tool_info["name"],
                    "parameters": tool_info["extracted_parameters"],
                    "context": context
                })
            
            # 执行工具
            if len(tool_configs) == 1:
                # 单个工具
                result = await self.execute_single_tool(
                    tool_configs[0]["tool_name"],
                    tool_configs[0]["parameters"],
                    tool_configs[0]["context"]
                )
                return [result]
            else:
                # 多个工具，根据配置决定是否并行
                return await self.execute_parallel_tools(tool_configs, merge_results=False)
                
        except Exception as e:
            logger.error(f"智能工具执行失败: {str(e)}")
            return [ExecutionResult(
                tool_name="intelligent_selection",
                success=False,
                error=f"智能执行失败: {str(e)}"
            )]
    
    def get_execution_statistics(self) -> Dict[str, Any]:
        """
        获取执行统计信息
        
        Returns:
            Dict[str, Any]: 统计信息
        """
        stats = self.execution_stats.copy()
        
        # 计算成功率
        if stats["total_executions"] > 0:
            stats["success_rate"] = stats["successful_executions"] / stats["total_executions"]
            stats["average_execution_time"] = stats["total_execution_time"] / stats["total_executions"]
        else:
            stats["success_rate"] = 0.0
            stats["average_execution_time"] = 0.0
        
        # 添加缓存统计
        if self.cache:
            stats["cache_stats"] = self.cache.get_stats()
        
        return stats
    
    def reset_statistics(self):
        """重置统计信息"""
        self.execution_stats = {
            "total_executions": 0,
            "successful_executions": 0,
            "failed_executions": 0,
            "cache_hits": 0,
            "total_execution_time": 0.0,
            "parallel_executions": 0,
            "retry_attempts": 0
        }
        logger.info("执行统计信息已重置")
    
    def clear_cache(self):
        """清空缓存"""
        if self.cache:
            self.cache.clear()
    
    def configure_retry(self, tool_name: str, max_retries: int, base_delay: float = 1.0,
                       backoff_factor: float = 2.0):
        """
        配置工具重试策略
        
        Args:
            tool_name: 工具名称
            max_retries: 最大重试次数
            base_delay: 基础延迟时间
            backoff_factor: 退避因子
        """
        self.retry_manager.retry_config[tool_name] = {
            "max_retries": max_retries,
            "base_delay": base_delay,
            "backoff_factor": backoff_factor
        }
        logger.info(f"已配置工具 {tool_name} 的重试策略")
    
    def configure_cache_ttl(self, tool_name: str, ttl: int):
        """
        配置工具缓存TTL
        
        Args:
            tool_name: 工具名称
            ttl: 生存时间（秒）
        """
        if self.cache:
            self.cache.tool_ttl_config[tool_name] = ttl
            logger.info(f"已配置工具 {tool_name} 的缓存TTL: {ttl}秒")