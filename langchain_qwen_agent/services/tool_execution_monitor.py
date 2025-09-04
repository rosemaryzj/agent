"""工具执行监控系统"""

import asyncio
import json
import time
from typing import Dict, Any, List, Optional, Callable
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from collections import defaultdict, deque
from loguru import logger

from langchain_qwen_agent.models.database import get_database_manager
from langchain_qwen_agent.services.optimized_tool_executor import OptimizedToolExecutor, ExecutionResult


@dataclass
class ToolExecutionLog:
    """工具执行日志"""
    execution_id: str
    session_id: str
    tool_name: str
    parameters: Dict[str, Any]
    result: Any
    success: bool
    error: Optional[str]
    execution_time: float
    retry_count: int
    cached: bool
    timestamp: datetime
    user_input: Optional[str] = None
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        data = asdict(self)
        data["timestamp"] = self.timestamp.isoformat()
        return data


@dataclass
class PerformanceMetrics:
    """性能指标"""
    tool_name: str
    total_executions: int
    successful_executions: int
    failed_executions: int
    total_execution_time: float
    average_execution_time: float
    min_execution_time: float
    max_execution_time: float
    cache_hit_rate: float
    retry_rate: float
    error_rate: float
    last_execution: Optional[datetime] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        data = asdict(self)
        if self.last_execution:
            data["last_execution"] = self.last_execution.isoformat()
        return data


class ToolExecutionLogger:
    """工具执行日志记录器"""
    
    def __init__(self, database_manager=None, max_memory_logs: int = 10000):
        """
        初始化日志记录器
        
        Args:
            database_manager: 数据库管理器
            max_memory_logs: 内存中保存的最大日志数量
        """
        self.db_manager = database_manager or get_database_manager()
        self.max_memory_logs = max_memory_logs
        
        # 内存日志存储
        self.memory_logs: deque = deque(maxlen=max_memory_logs)
        
        # 日志写入队列
        self.log_queue = asyncio.Queue()
        self.log_writer_task = None
        
        # 启动日志写入任务
        self._start_log_writer()
        
        logger.info("工具执行日志记录器初始化完成")
    
    def _start_log_writer(self):
        """启动日志写入任务"""
        try:
            # 检查是否有运行的事件循环
            loop = asyncio.get_running_loop()
            if self.log_writer_task is None or self.log_writer_task.done():
                self.log_writer_task = asyncio.create_task(self._log_writer_loop())
        except RuntimeError:
            # 没有运行的事件循环，延迟启动
            self.log_writer_task = None
            logger.debug("没有运行的事件循环，日志写入任务将在需要时启动")
    
    async def _log_writer_loop(self):
        """日志写入循环"""
        while True:
            try:
                # 从队列获取日志
                log_entry = await self.log_queue.get()
                
                if log_entry is None:  # 停止信号
                    break
                
                # 写入数据库
                if self.db_manager:
                    await self._write_to_database(log_entry)
                
                # 添加到内存日志
                self.memory_logs.append(log_entry)
                
                self.log_queue.task_done()
                
            except Exception as e:
                logger.error(f"日志写入失败: {str(e)}")
                await asyncio.sleep(1)  # 避免快速重试
    
    async def _write_to_database(self, log_entry: ToolExecutionLog):
        """写入数据库"""
        try:
            query = """
            INSERT INTO tool_execution_logs (
                execution_id, session_id, tool_name, input_params, 
                output_result, execution_status, execution_time_ms, 
                error_message, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """
            
            params = (
                log_entry.execution_id,
                log_entry.session_id,
                log_entry.tool_name,
                json.dumps(log_entry.parameters, ensure_ascii=False),
                json.dumps(log_entry.result, ensure_ascii=False) if log_entry.success else None,
                "success" if log_entry.success else "failed",
                int(log_entry.execution_time * 1000),  # 转换为毫秒
                log_entry.error,
                log_entry.timestamp
            )
            
            await self.db_manager.execute_query(query, params)
            
        except Exception as e:
            logger.error(f"数据库日志写入失败: {str(e)}")
    
    async def log_execution(self, execution_id: str, session_id: str, 
                          tool_name: str, parameters: Dict[str, Any],
                          result: ExecutionResult, user_input: str = None):
        """
        记录工具执行日志
        
        Args:
            execution_id: 执行ID
            session_id: 会话ID
            tool_name: 工具名称
            parameters: 参数
            result: 执行结果
            user_input: 用户输入
        """
        # 确保日志写入任务已启动
        await self._ensure_log_writer_started()
        
        log_entry = ToolExecutionLog(
            execution_id=execution_id,
            session_id=session_id,
            tool_name=tool_name,
            parameters=parameters,
            result=result.result,
            success=result.success,
            error=result.error,
            execution_time=result.execution_time,
            retry_count=result.retry_count,
            cached=result.cached,
            timestamp=datetime.now(),
            user_input=user_input,
            metadata=result.metadata or {}
        )
        
        # 添加到队列
        await self.log_queue.put(log_entry)
    
    async def _ensure_log_writer_started(self):
        """确保日志写入任务已启动"""
        if self.log_writer_task is None or self.log_writer_task.done():
            try:
                self.log_writer_task = asyncio.create_task(self._log_writer_loop())
                logger.debug("日志写入任务已启动")
            except Exception as e:
                logger.error(f"启动日志写入任务失败: {str(e)}")
    
    def get_recent_logs(self, limit: int = 100, tool_name: str = None) -> List[ToolExecutionLog]:
        """
        获取最近的日志
        
        Args:
            limit: 限制数量
            tool_name: 工具名称过滤
            
        Returns:
            List[ToolExecutionLog]: 日志列表
        """
        logs = list(self.memory_logs)
        
        # 按工具名称过滤
        if tool_name:
            logs = [log for log in logs if log.tool_name == tool_name]
        
        # 按时间排序并限制数量
        logs.sort(key=lambda x: x.timestamp, reverse=True)
        return logs[:limit]
    
    async def get_logs_from_database(self, session_id: str = None, 
                                   tool_name: str = None,
                                   start_time: datetime = None,
                                   end_time: datetime = None,
                                   limit: int = 1000) -> List[Dict[str, Any]]:
        """
        从数据库获取日志
        
        Args:
            session_id: 会话ID
            tool_name: 工具名称
            start_time: 开始时间
            end_time: 结束时间
            limit: 限制数量
            
        Returns:
            List[Dict[str, Any]]: 日志列表
        """
        if not self.db_manager:
            return []
        
        try:
            conditions = []
            params = []
            
            if session_id:
                conditions.append("session_id = ?")
                params.append(session_id)
            
            if tool_name:
                conditions.append("tool_name = ?")
                params.append(tool_name)
            
            if start_time:
                conditions.append("created_at >= ?")
                params.append(start_time)
            
            if end_time:
                conditions.append("created_at <= ?")
                params.append(end_time)
            
            where_clause = " WHERE " + " AND ".join(conditions) if conditions else ""
            
            query = f"""
            SELECT * FROM tool_execution_logs
            {where_clause}
            ORDER BY created_at DESC
            LIMIT ?
            """
            params.append(limit)
            
            results = await self.db_manager.fetch_all(query, params)
            return [dict(row) for row in results]
            
        except Exception as e:
            logger.error(f"数据库日志查询失败: {str(e)}")
            return []
    
    async def stop(self):
        """停止日志记录器"""
        if self.log_writer_task:
            await self.log_queue.put(None)  # 发送停止信号
            await self.log_writer_task


class PerformanceAnalyzer:
    """性能分析器"""
    
    def __init__(self, execution_logger: ToolExecutionLogger):
        """
        初始化性能分析器
        
        Args:
            execution_logger: 日志记录器
        """
        self.execution_logger = execution_logger
        
        # 实时性能指标
        self.real_time_metrics: Dict[str, PerformanceMetrics] = {}
        
        # 性能历史数据
        self.performance_history: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        
        logger.info("性能分析器初始化完成")
    
    def update_metrics(self, tool_name: str, result: ExecutionResult):
        """
        更新性能指标
        
        Args:
            tool_name: 工具名称
            result: 执行结果
        """
        if tool_name not in self.real_time_metrics:
            self.real_time_metrics[tool_name] = PerformanceMetrics(
                tool_name=tool_name,
                total_executions=0,
                successful_executions=0,
                failed_executions=0,
                total_execution_time=0.0,
                average_execution_time=0.0,
                min_execution_time=float('inf'),
                max_execution_time=0.0,
                cache_hit_rate=0.0,
                retry_rate=0.0,
                error_rate=0.0
            )
        
        metrics = self.real_time_metrics[tool_name]
        
        # 更新基本统计
        metrics.total_executions += 1
        metrics.total_execution_time += result.execution_time
        
        if result.success:
            metrics.successful_executions += 1
        else:
            metrics.failed_executions += 1
        
        # 更新执行时间统计
        metrics.min_execution_time = min(metrics.min_execution_time, result.execution_time)
        metrics.max_execution_time = max(metrics.max_execution_time, result.execution_time)
        metrics.average_execution_time = metrics.total_execution_time / metrics.total_executions
        
        # 更新率统计
        metrics.error_rate = metrics.failed_executions / metrics.total_executions
        metrics.retry_rate = sum(1 for _ in range(metrics.total_executions) if result.retry_count > 0) / metrics.total_executions
        
        # 更新最后执行时间
        metrics.last_execution = datetime.now()
    
    def get_tool_metrics(self, tool_name: str) -> Optional[PerformanceMetrics]:
        """
        获取工具性能指标
        
        Args:
            tool_name: 工具名称
            
        Returns:
            Optional[PerformanceMetrics]: 性能指标
        """
        return self.real_time_metrics.get(tool_name)
    
    def get_all_metrics(self) -> Dict[str, PerformanceMetrics]:
        """
        获取所有工具的性能指标
        
        Returns:
            Dict[str, PerformanceMetrics]: 所有性能指标
        """
        return self.real_time_metrics.copy()
    
    async def generate_performance_report(self, time_range: timedelta = None) -> Dict[str, Any]:
        """
        生成性能报告
        
        Args:
            time_range: 时间范围
            
        Returns:
            Dict[str, Any]: 性能报告
        """
        end_time = datetime.now()
        start_time = end_time - (time_range or timedelta(hours=24))
        
        # 从数据库获取历史数据
        historical_logs = await self.execution_logger.get_logs_from_database(
            start_time=start_time,
            end_time=end_time
        )
        
        # 分析历史数据
        tool_stats = defaultdict(lambda: {
            "total": 0, "success": 0, "failed": 0,
            "total_time": 0.0, "times": []
        })
        
        for log in historical_logs:
            tool_name = log["tool_name"]
            stats = tool_stats[tool_name]
            
            stats["total"] += 1
            if log["execution_status"] == "success":
                stats["success"] += 1
            else:
                stats["failed"] += 1
            
            execution_time = log["execution_time_ms"] / 1000.0  # 转换为秒
            stats["total_time"] += execution_time
            stats["times"].append(execution_time)
        
        # 生成报告
        report = {
            "report_time": end_time.isoformat(),
            "time_range": {
                "start": start_time.isoformat(),
                "end": end_time.isoformat(),
                "duration_hours": time_range.total_seconds() / 3600 if time_range else 24
            },
            "summary": {
                "total_tools": len(tool_stats),
                "total_executions": sum(stats["total"] for stats in tool_stats.values()),
                "total_successes": sum(stats["success"] for stats in tool_stats.values()),
                "total_failures": sum(stats["failed"] for stats in tool_stats.values()),
                "overall_success_rate": 0.0,
                "total_execution_time": sum(stats["total_time"] for stats in tool_stats.values())
            },
            "tool_details": {}
        }
        
        # 计算总体成功率
        if report["summary"]["total_executions"] > 0:
            report["summary"]["overall_success_rate"] = (
                report["summary"]["total_successes"] / report["summary"]["total_executions"]
            )
        
        # 生成每个工具的详细报告
        for tool_name, stats in tool_stats.items():
            times = stats["times"]
            
            tool_report = {
                "total_executions": stats["total"],
                "successful_executions": stats["success"],
                "failed_executions": stats["failed"],
                "success_rate": stats["success"] / stats["total"] if stats["total"] > 0 else 0,
                "total_execution_time": stats["total_time"],
                "average_execution_time": stats["total_time"] / stats["total"] if stats["total"] > 0 else 0,
                "min_execution_time": min(times) if times else 0,
                "max_execution_time": max(times) if times else 0,
                "median_execution_time": sorted(times)[len(times)//2] if times else 0
            }
            
            report["tool_details"][tool_name] = tool_report
        
        return report
    
    def get_performance_trends(self, tool_name: str, hours: int = 24) -> Dict[str, Any]:
        """
        获取性能趋势
        
        Args:
            tool_name: 工具名称
            hours: 小时数
            
        Returns:
            Dict[str, Any]: 趋势数据
        """
        # 从历史数据中获取趋势
        history = self.performance_history.get(tool_name, [])
        
        # 过滤指定时间范围内的数据
        cutoff_time = datetime.now() - timedelta(hours=hours)
        recent_history = [
            entry for entry in history
            if datetime.fromisoformat(entry["timestamp"]) > cutoff_time
        ]
        
        if not recent_history:
            return {"tool_name": tool_name, "trend": "no_data"}
        
        # 计算趋势
        success_rates = [entry["success_rate"] for entry in recent_history]
        avg_times = [entry["average_execution_time"] for entry in recent_history]
        
        return {
            "tool_name": tool_name,
            "data_points": len(recent_history),
            "success_rate_trend": self._calculate_trend(success_rates),
            "execution_time_trend": self._calculate_trend(avg_times),
            "latest_success_rate": success_rates[-1] if success_rates else 0,
            "latest_avg_time": avg_times[-1] if avg_times else 0
        }
    
    def _calculate_trend(self, values: List[float]) -> str:
        """
        计算趋势方向
        
        Args:
            values: 数值列表
            
        Returns:
            str: 趋势方向 (improving/declining/stable)
        """
        if len(values) < 2:
            return "stable"
        
        # 简单的线性趋势计算
        first_half = values[:len(values)//2]
        second_half = values[len(values)//2:]
        
        first_avg = sum(first_half) / len(first_half)
        second_avg = sum(second_half) / len(second_half)
        
        change_ratio = (second_avg - first_avg) / first_avg if first_avg != 0 else 0
        
        if change_ratio > 0.05:  # 5% 改善
            return "improving"
        elif change_ratio < -0.05:  # 5% 下降
            return "declining"
        else:
            return "stable"


class AlertManager:
    """告警管理器"""
    
    def __init__(self, performance_analyzer: PerformanceAnalyzer):
        """
        初始化告警管理器
        
        Args:
            performance_analyzer: 性能分析器
        """
        self.analyzer = performance_analyzer
        
        # 告警规则配置
        self.alert_rules = {
            "error_rate_threshold": 0.1,  # 错误率阈值 10%
            "execution_time_threshold": 30.0,  # 执行时间阈值 30秒
            "consecutive_failures": 5,  # 连续失败次数
            "response_time_degradation": 2.0  # 响应时间恶化倍数
        }
        
        # 告警历史
        self.alert_history: List[Dict[str, Any]] = []
        
        # 告警回调函数
        self.alert_callbacks: List[Callable] = []
        
        logger.info("告警管理器初始化完成")
    
    def add_alert_callback(self, callback: Callable):
        """
        添加告警回调函数
        
        Args:
            callback: 回调函数
        """
        self.alert_callbacks.append(callback)
    
    def check_alerts(self, tool_name: str, result: ExecutionResult):
        """
        检查告警条件
        
        Args:
            tool_name: 工具名称
            result: 执行结果
        """
        alerts = []
        
        # 获取工具性能指标
        metrics = self.analyzer.get_tool_metrics(tool_name)
        if not metrics:
            return
        
        # 检查错误率
        if metrics.error_rate > self.alert_rules["error_rate_threshold"]:
            alerts.append({
                "type": "high_error_rate",
                "tool_name": tool_name,
                "current_value": metrics.error_rate,
                "threshold": self.alert_rules["error_rate_threshold"],
                "message": f"工具 {tool_name} 错误率过高: {metrics.error_rate:.2%}"
            })
        
        # 检查执行时间
        if result.execution_time > self.alert_rules["execution_time_threshold"]:
            alerts.append({
                "type": "slow_execution",
                "tool_name": tool_name,
                "current_value": result.execution_time,
                "threshold": self.alert_rules["execution_time_threshold"],
                "message": f"工具 {tool_name} 执行时间过长: {result.execution_time:.2f}秒"
            })
        
        # 检查平均执行时间恶化
        if (metrics.average_execution_time > 
            self.alert_rules["response_time_degradation"] * metrics.min_execution_time):
            alerts.append({
                "type": "performance_degradation",
                "tool_name": tool_name,
                "current_value": metrics.average_execution_time,
                "baseline": metrics.min_execution_time,
                "message": f"工具 {tool_name} 性能恶化，平均执行时间: {metrics.average_execution_time:.2f}秒"
            })
        
        # 触发告警
        for alert in alerts:
            self._trigger_alert(alert)
    
    def _trigger_alert(self, alert: Dict[str, Any]):
        """
        触发告警
        
        Args:
            alert: 告警信息
        """
        alert["timestamp"] = datetime.now().isoformat()
        alert["id"] = f"{alert['tool_name']}_{alert['type']}_{int(time.time())}"
        
        # 添加到历史记录
        self.alert_history.append(alert)
        
        # 记录日志
        logger.warning(f"工具告警: {alert['message']}")
        
        # 调用回调函数
        for callback in self.alert_callbacks:
            try:
                callback(alert)
            except Exception as e:
                logger.error(f"告警回调执行失败: {str(e)}")
    
    def get_active_alerts(self, hours: int = 24) -> List[Dict[str, Any]]:
        """
        获取活跃告警
        
        Args:
            hours: 小时数
            
        Returns:
            List[Dict[str, Any]]: 告警列表
        """
        cutoff_time = datetime.now() - timedelta(hours=hours)
        
        return [
            alert for alert in self.alert_history
            if datetime.fromisoformat(alert["timestamp"]) > cutoff_time
        ]
    
    def configure_alert_rule(self, rule_name: str, value: float):
        """
        配置告警规则
        
        Args:
            rule_name: 规则名称
            value: 规则值
        """
        if rule_name in self.alert_rules:
            self.alert_rules[rule_name] = value
            logger.info(f"告警规则已更新: {rule_name} = {value}")


class ToolExecutionMonitor:
    """工具执行监控系统"""
    
    def __init__(self, database_manager=None):
        """
        初始化监控系统
        
        Args:
            database_manager: 数据库管理器
        """
        self.logger = ToolExecutionLogger(database_manager)
        self.analyzer = PerformanceAnalyzer(self.logger)
        self.alert_manager = AlertManager(self.analyzer)
        
        # 监控状态
        self.monitoring_enabled = True
        
        logger.info("工具执行监控系统初始化完成")
    
    async def record_execution(self, execution_id: str, session_id: str,
                             tool_name: str, parameters: Dict[str, Any],
                             result: ExecutionResult, user_input: str = None):
        """
        记录工具执行
        
        Args:
            execution_id: 执行ID
            session_id: 会话ID
            tool_name: 工具名称
            parameters: 参数
            result: 执行结果
            user_input: 用户输入
        """
        if not self.monitoring_enabled:
            return
        
        try:
            # 记录日志
            await self.logger.log_execution(
                execution_id, session_id, tool_name, parameters, result, user_input
            )
            
            # 更新性能指标
            self.analyzer.update_metrics(tool_name, result)
            
            # 检查告警
            self.alert_manager.check_alerts(tool_name, result)
            
        except Exception as e:
            logger.error(f"监控记录失败: {str(e)}")
    
    def get_tool_status(self, tool_name: str) -> Dict[str, Any]:
        """
        获取工具状态
        
        Args:
            tool_name: 工具名称
            
        Returns:
            Dict[str, Any]: 工具状态
        """
        metrics = self.analyzer.get_tool_metrics(tool_name)
        if not metrics:
            return {"tool_name": tool_name, "status": "no_data"}
        
        # 判断状态
        status = "healthy"
        if metrics.error_rate > 0.1:
            status = "unhealthy"
        elif metrics.error_rate > 0.05:
            status = "warning"
        
        return {
            "tool_name": tool_name,
            "status": status,
            "metrics": metrics.to_dict(),
            "recent_alerts": [
                alert for alert in self.alert_manager.get_active_alerts(hours=1)
                if alert["tool_name"] == tool_name
            ]
        }
    
    def get_system_overview(self) -> Dict[str, Any]:
        """
        获取系统概览
        
        Returns:
            Dict[str, Any]: 系统概览
        """
        all_metrics = self.analyzer.get_all_metrics()
        
        total_executions = sum(m.total_executions for m in all_metrics.values())
        total_successes = sum(m.successful_executions for m in all_metrics.values())
        total_failures = sum(m.failed_executions for m in all_metrics.values())
        
        return {
            "total_tools": len(all_metrics),
            "total_executions": total_executions,
            "overall_success_rate": total_successes / total_executions if total_executions > 0 else 0,
            "active_alerts": len(self.alert_manager.get_active_alerts(hours=1)),
            "monitoring_enabled": self.monitoring_enabled,
            "tool_statuses": {
                name: self.get_tool_status(name)["status"]
                for name in all_metrics.keys()
            }
        }
    
    async def generate_report(self, time_range: timedelta = None) -> Dict[str, Any]:
        """
        生成监控报告
        
        Args:
            time_range: 时间范围
            
        Returns:
            Dict[str, Any]: 监控报告
        """
        return await self.analyzer.generate_performance_report(time_range)
    
    def enable_monitoring(self):
        """启用监控"""
        self.monitoring_enabled = True
        logger.info("工具执行监控已启用")
    
    def disable_monitoring(self):
        """禁用监控"""
        self.monitoring_enabled = False
        logger.info("工具执行监控已禁用")
    
    async def stop(self):
        """停止监控系统"""
        await self.logger.stop()
        logger.info("工具执行监控系统已停止")