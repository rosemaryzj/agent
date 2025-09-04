"""工作流自动化工具"""

import json
import asyncio
import uuid
from typing import Dict, Any, List, Optional, Union, Callable
from datetime import datetime, timezone, timedelta
from enum import Enum
from dataclasses import dataclass, asdict
import re

from .base_tool import BaseToolImpl, ToolResult, ToolParameter
from ..services.qwen_llm import QwenLLM


class TaskStatus(Enum):
    """任务状态"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    PAUSED = "paused"


class WorkflowStatus(Enum):
    """工作流状态"""
    CREATED = "created"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    PAUSED = "paused"


@dataclass
class Task:
    """任务定义"""
    id: str
    name: str
    description: str
    action: str
    parameters: Dict[str, Any]
    dependencies: List[str] = None
    timeout: int = 300  # 超时时间（秒）
    retry_count: int = 3
    status: TaskStatus = TaskStatus.PENDING
    result: Dict[str, Any] = None
    error: str = None
    created_at: str = None
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        data = asdict(self)
        data['status'] = self.status.value if isinstance(self.status, TaskStatus) else self.status
        return data
    started_at: str = None
    completed_at: str = None
    
    def __post_init__(self):
        if self.dependencies is None:
            self.dependencies = []
        if self.created_at is None:
            self.created_at = datetime.now(timezone.utc).isoformat()


@dataclass
class Workflow:
    """工作流定义"""
    id: str
    name: str
    description: str
    tasks: List[Task]
    status: WorkflowStatus = WorkflowStatus.CREATED
    created_at: str = None
    started_at: str = None
    completed_at: str = None
    metadata: Dict[str, Any] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        data = asdict(self)
        data['status'] = self.status.value if isinstance(self.status, WorkflowStatus) else self.status
        data['tasks'] = [task.to_dict() if hasattr(task, 'to_dict') else task for task in self.tasks]
        return data
    
    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.now(timezone.utc).isoformat()
        if self.metadata is None:
            self.metadata = {}


class WorkflowAutomationTool(BaseToolImpl):
    """工作流自动化工具，支持任务编排、流程管理、自动化执行等功能"""
    
    def __init__(self, llm: Optional[QwenLLM] = None):
        super().__init__()
        self.llm = llm
        self.workflows: Dict[str, Workflow] = {}
        self.running_workflows: Dict[str, asyncio.Task] = {}
        self._setup_parameters()
        
        # 预定义的任务类型
        self.task_types = {
            "file_operation": self._execute_file_operation,
            "api_call": self._execute_api_call,
            "data_processing": self._execute_data_processing,
            "notification": self._execute_notification,
            "condition_check": self._execute_condition_check,
            "loop": self._execute_loop,
            "delay": self._execute_delay,
            "llm_task": self._execute_llm_task,
            "custom_script": self._execute_custom_script
        }
        
        # 工作流模板
        self.workflow_templates = {
            "data_pipeline": {
                "name": "数据处理流水线",
                "description": "自动化数据收集、处理和分析流程",
                "tasks": [
                    {
                        "name": "数据收集",
                        "action": "api_call",
                        "parameters": {"url": "{data_source_url}", "method": "GET"}
                    },
                    {
                        "name": "数据清洗",
                        "action": "data_processing",
                        "parameters": {"operation": "clean", "input": "${previous.result}"}
                    },
                    {
                        "name": "数据分析",
                        "action": "llm_task",
                        "parameters": {"prompt": "分析以下数据: ${previous.result}"}
                    }
                ]
            },
            "content_generation": {
                "name": "内容生成流程",
                "description": "自动化内容创建、审核和发布流程",
                "tasks": [
                    {
                        "name": "内容生成",
                        "action": "llm_task",
                        "parameters": {"prompt": "生成关于{topic}的文章"}
                    },
                    {
                        "name": "内容审核",
                        "action": "llm_task",
                        "parameters": {"prompt": "审核以下内容: ${previous.result}"}
                    },
                    {
                        "name": "内容保存",
                        "action": "file_operation",
                        "parameters": {"operation": "write", "path": "{output_path}", "content": "${previous.result}"}
                    }
                ]
            },
            "monitoring": {
                "name": "系统监控流程",
                "description": "定期检查系统状态并发送报告",
                "tasks": [
                    {
                        "name": "系统检查",
                        "action": "api_call",
                        "parameters": {"url": "{health_check_url}", "method": "GET"}
                    },
                    {
                        "name": "状态分析",
                        "action": "condition_check",
                        "parameters": {"condition": "${previous.result.status} == 'healthy'"}
                    },
                    {
                        "name": "发送通知",
                        "action": "notification",
                        "parameters": {"message": "系统状态: ${previous.result}", "channel": "email"}
                    }
                ]
            }
        }
    
    @property
    def name(self) -> str:
        return "workflow_automation_tool"
    
    @property
    def description(self) -> str:
        return "工作流自动化工具，支持任务编排、流程管理、自动化执行、模板创建等功能"
    
    def _setup_parameters(self) -> None:
        """设置工具参数"""
        self.add_parameter(
            name="action",
            type="string",
            description="操作类型：create_workflow(创建工作流), start_workflow(启动工作流), stop_workflow(停止工作流), get_status(获取状态), list_workflows(列出工作流), create_task(创建任务), get_templates(获取模板), schedule_workflow(调度工作流), monitor_workflow(监控工作流)",
            required=True
        )
        self.add_parameter(
            name="workflow_id",
            type="string",
            description="工作流ID",
            required=False
        )
        self.add_parameter(
            name="workflow_definition",
            type="string",
            description="工作流定义（JSON格式）",
            required=False
        )
        self.add_parameter(
            name="template_name",
            type="string",
            description="模板名称",
            required=False
        )
        self.add_parameter(
            name="template_parameters",
            type="string",
            description="模板参数（JSON格式）",
            required=False
        )
        self.add_parameter(
            name="task_definition",
            type="string",
            description="任务定义（JSON格式）",
            required=False
        )
        self.add_parameter(
            name="schedule",
            type="string",
            description="调度配置（JSON格式）",
            required=False
        )
        self.add_parameter(
            name="variables",
            type="string",
            description="工作流变量（JSON格式）",
            required=False
        )
    
    async def _execute_impl(self, **kwargs) -> Any:
        """实现基类的抽象方法"""
        action = kwargs.get('action')
        
        if not action:
            raise ValueError("操作类型不能为空")
        
        # 从kwargs中移除action，避免重复传递
        filtered_kwargs = {k: v for k, v in kwargs.items() if k != 'action'}
        return await self._process_workflow_action(action, **filtered_kwargs)
    
    async def _process_workflow_action(self, action: str, **kwargs) -> Dict[str, Any]:
        """处理工作流操作"""
        if action == "create_workflow":
            return await self._create_workflow(**kwargs)
        elif action == "start_workflow":
            return await self._start_workflow(**kwargs)
        elif action == "stop_workflow":
            return await self._stop_workflow(**kwargs)
        elif action == "get_status":
            return await self._get_workflow_status(**kwargs)
        elif action == "list_workflows":
            return await self._list_workflows(**kwargs)
        elif action == "create_task":
            return await self._create_task(**kwargs)
        elif action == "get_templates":
            return await self._get_templates(**kwargs)
        elif action == "schedule_workflow":
            return await self._schedule_workflow(**kwargs)
        elif action == "monitor_workflow":
            return await self._monitor_workflow(**kwargs)
        else:
            raise ValueError(f"不支持的操作: {action}")
    
    async def _create_workflow(self, **kwargs) -> Dict[str, Any]:
        """创建工作流"""
        workflow_definition = kwargs.get('workflow_definition')
        template_name = kwargs.get('template_name')
        template_parameters = kwargs.get('template_parameters', '{}')
        
        if template_name:
            # 从模板创建工作流
            workflow = await self._create_from_template(template_name, template_parameters)
        elif workflow_definition:
            # 从定义创建工作流
            workflow = await self._create_from_definition(workflow_definition)
        else:
            raise ValueError("需要提供工作流定义或模板名称")
        
        # 保存工作流
        self.workflows[workflow.id] = workflow
        
        return {
            "action": "create_workflow",
            "workflow_id": workflow.id,
            "workflow": workflow.to_dict(),
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    
    async def _create_from_template(self, template_name: str, parameters: str) -> Workflow:
        """从模板创建工作流"""
        if template_name not in self.workflow_templates:
            raise ValueError(f"未找到模板: {template_name}")
        
        template = self.workflow_templates[template_name]
        
        try:
            params = json.loads(parameters) if parameters else {}
        except json.JSONDecodeError:
            params = {}
        
        # 创建工作流
        workflow_id = str(uuid.uuid4())
        workflow = Workflow(
            id=workflow_id,
            name=template["name"],
            description=template["description"],
            tasks=[]
        )
        
        # 创建任务
        for i, task_def in enumerate(template["tasks"]):
            task_id = f"{workflow_id}_task_{i}"
            
            # 替换参数
            task_params = self._substitute_parameters(task_def["parameters"], params)
            
            task = Task(
                id=task_id,
                name=task_def["name"],
                description=task_def.get("description", ""),
                action=task_def["action"],
                parameters=task_params,
                dependencies=task_def.get("dependencies", [])
            )
            
            workflow.tasks.append(task)
        
        return workflow
    
    async def _create_from_definition(self, definition: str) -> Workflow:
        """从定义创建工作流"""
        try:
            workflow_def = json.loads(definition)
        except json.JSONDecodeError:
            raise ValueError("工作流定义格式错误")
        
        workflow_id = str(uuid.uuid4())
        workflow = Workflow(
            id=workflow_id,
            name=workflow_def.get("name", "未命名工作流"),
            description=workflow_def.get("description", ""),
            tasks=[]
        )
        
        # 创建任务
        for task_def in workflow_def.get("tasks", []):
            task_id = task_def.get("id", str(uuid.uuid4()))
            
            task = Task(
                id=task_id,
                name=task_def.get("name", "未命名任务"),
                description=task_def.get("description", ""),
                action=task_def.get("action"),
                parameters=task_def.get("parameters", {}),
                dependencies=task_def.get("dependencies", []),
                timeout=task_def.get("timeout", 300),
                retry_count=task_def.get("retry_count", 3)
            )
            
            workflow.tasks.append(task)
        
        return workflow
    
    async def _start_workflow(self, **kwargs) -> Dict[str, Any]:
        """启动工作流"""
        workflow_id = kwargs.get('workflow_id')
        variables = kwargs.get('variables', '{}')
        
        if not workflow_id or workflow_id not in self.workflows:
            raise ValueError("工作流不存在")
        
        workflow = self.workflows[workflow_id]
        
        if workflow.status == WorkflowStatus.RUNNING:
            raise ValueError("工作流已在运行中")
        
        try:
            workflow_vars = json.loads(variables) if variables else {}
        except json.JSONDecodeError:
            workflow_vars = {}
        
        # 启动工作流
        workflow.status = WorkflowStatus.RUNNING
        workflow.started_at = datetime.now(timezone.utc).isoformat()
        
        # 创建异步任务执行工作流
        execution_task = asyncio.create_task(
            self._execute_workflow(workflow, workflow_vars)
        )
        self.running_workflows[workflow_id] = execution_task
        
        return {
            "action": "start_workflow",
            "workflow_id": workflow_id,
            "status": "started",
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    
    async def _stop_workflow(self, **kwargs) -> Dict[str, Any]:
        """停止工作流"""
        workflow_id = kwargs.get('workflow_id')
        
        if not workflow_id or workflow_id not in self.workflows:
            raise ValueError("工作流不存在")
        
        workflow = self.workflows[workflow_id]
        
        if workflow_id in self.running_workflows:
            # 取消执行任务
            self.running_workflows[workflow_id].cancel()
            del self.running_workflows[workflow_id]
        
        workflow.status = WorkflowStatus.CANCELLED
        workflow.completed_at = datetime.now(timezone.utc).isoformat()
        
        return {
            "action": "stop_workflow",
            "workflow_id": workflow_id,
            "status": "stopped",
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    
    async def _get_workflow_status(self, **kwargs) -> Dict[str, Any]:
        """获取工作流状态"""
        workflow_id = kwargs.get('workflow_id')
        
        if not workflow_id or workflow_id not in self.workflows:
            raise ValueError("工作流不存在")
        
        workflow = self.workflows[workflow_id]
        
        # 计算进度
        total_tasks = len(workflow.tasks)
        completed_tasks = sum(1 for task in workflow.tasks if task.status == TaskStatus.COMPLETED)
        progress = (completed_tasks / total_tasks * 100) if total_tasks > 0 else 0
        
        return {
            "action": "get_status",
            "workflow_id": workflow_id,
            "workflow": workflow.to_dict(),
            "progress": progress,
            "is_running": workflow_id in self.running_workflows,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    
    async def _list_workflows(self, **kwargs) -> Dict[str, Any]:
        """列出所有工作流"""
        workflows_summary = []
        
        for workflow_id, workflow in self.workflows.items():
            total_tasks = len(workflow.tasks)
            completed_tasks = sum(1 for task in workflow.tasks if task.status == TaskStatus.COMPLETED)
            progress = (completed_tasks / total_tasks * 100) if total_tasks > 0 else 0
            
            workflows_summary.append({
                "id": workflow_id,
                "name": workflow.name,
                "status": workflow.status.value,
                "progress": progress,
                "created_at": workflow.created_at,
                "task_count": total_tasks
            })
        
        return {
            "action": "list_workflows",
            "workflows": workflows_summary,
            "total_count": len(workflows_summary),
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    
    async def _create_task(self, **kwargs) -> Dict[str, Any]:
        """创建单个任务"""
        task_definition = kwargs.get('task_definition')
        
        if not task_definition:
            raise ValueError("任务定义不能为空")
        
        try:
            task_def = json.loads(task_definition)
        except json.JSONDecodeError:
            raise ValueError("任务定义格式错误")
        
        task_id = str(uuid.uuid4())
        task = Task(
            id=task_id,
            name=task_def.get("name", "未命名任务"),
            description=task_def.get("description", ""),
            action=task_def.get("action"),
            parameters=task_def.get("parameters", {}),
            dependencies=task_def.get("dependencies", []),
            timeout=task_def.get("timeout", 300),
            retry_count=task_def.get("retry_count", 3)
        )
        
        return {
            "action": "create_task",
            "task_id": task_id,
            "task": task.to_dict(),
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    
    async def _get_templates(self, **kwargs) -> Dict[str, Any]:
        """获取工作流模板"""
        return {
            "action": "get_templates",
            "templates": self.workflow_templates,
            "template_count": len(self.workflow_templates),
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    
    async def _schedule_workflow(self, **kwargs) -> Dict[str, Any]:
        """调度工作流"""
        workflow_id = kwargs.get('workflow_id')
        schedule = kwargs.get('schedule', '{}')
        
        try:
            schedule_config = json.loads(schedule)
        except json.JSONDecodeError:
            schedule_config = {}
        
        # 这里可以集成定时任务调度器（如APScheduler）
        # 目前返回调度配置确认
        
        return {
            "action": "schedule_workflow",
            "workflow_id": workflow_id,
            "schedule_config": schedule_config,
            "status": "scheduled",
            "note": "调度功能需要集成定时任务调度器",
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    
    async def _monitor_workflow(self, **kwargs) -> Dict[str, Any]:
        """监控工作流"""
        workflow_id = kwargs.get('workflow_id')
        
        if workflow_id and workflow_id in self.workflows:
            workflow = self.workflows[workflow_id]
            
            # 收集监控数据
            monitoring_data = {
                "workflow_id": workflow_id,
                "status": workflow.status.value,
                "task_statuses": {task.id: task.status.value for task in workflow.tasks},
                "execution_time": self._calculate_execution_time(workflow),
                "resource_usage": self._get_resource_usage(workflow),
                "error_count": sum(1 for task in workflow.tasks if task.status == TaskStatus.FAILED)
            }
        else:
            # 监控所有工作流
            monitoring_data = {
                "total_workflows": len(self.workflows),
                "running_workflows": len(self.running_workflows),
                "completed_workflows": sum(1 for w in self.workflows.values() if w.status == WorkflowStatus.COMPLETED),
                "failed_workflows": sum(1 for w in self.workflows.values() if w.status == WorkflowStatus.FAILED)
            }
        
        return {
            "action": "monitor_workflow",
            "monitoring_data": monitoring_data,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    
    async def _execute_workflow(self, workflow: Workflow, variables: Dict[str, Any]):
        """执行工作流"""
        try:
            # 构建任务依赖图
            task_graph = self._build_task_graph(workflow.tasks)
            
            # 执行任务
            execution_context = {"variables": variables, "results": {}}
            
            for task in workflow.tasks:
                if await self._can_execute_task(task, execution_context):
                    await self._execute_task(task, execution_context)
            
            # 检查工作流完成状态
            if all(task.status == TaskStatus.COMPLETED for task in workflow.tasks):
                workflow.status = WorkflowStatus.COMPLETED
            elif any(task.status == TaskStatus.FAILED for task in workflow.tasks):
                workflow.status = WorkflowStatus.FAILED
            
            workflow.completed_at = datetime.now(timezone.utc).isoformat()
            
        except Exception as e:
            workflow.status = WorkflowStatus.FAILED
            workflow.completed_at = datetime.now(timezone.utc).isoformat()
            # 记录错误
        finally:
            # 清理运行中的工作流记录
            if workflow.id in self.running_workflows:
                del self.running_workflows[workflow.id]
    
    async def _can_execute_task(self, task: Task, context: Dict[str, Any]) -> bool:
        """检查任务是否可以执行"""
        if task.status != TaskStatus.PENDING:
            return False
        
        # 检查依赖任务是否完成
        for dep_id in task.dependencies:
            if dep_id not in context["results"] or context["results"][dep_id].get("status") != "completed":
                return False
        
        return True
    
    async def _execute_task(self, task: Task, context: Dict[str, Any]):
        """执行单个任务"""
        task.status = TaskStatus.RUNNING
        task.started_at = datetime.now(timezone.utc).isoformat()
        
        try:
            # 替换参数中的变量引用
            resolved_params = self._resolve_parameters(task.parameters, context)
            
            # 执行任务
            if task.action in self.task_types:
                result = await self.task_types[task.action](resolved_params)
            else:
                raise ValueError(f"不支持的任务类型: {task.action}")
            
            task.result = result
            task.status = TaskStatus.COMPLETED
            context["results"][task.id] = {"status": "completed", "result": result}
            
        except Exception as e:
            task.error = str(e)
            task.status = TaskStatus.FAILED
            context["results"][task.id] = {"status": "failed", "error": str(e)}
        
        task.completed_at = datetime.now(timezone.utc).isoformat()
    
    def _build_task_graph(self, tasks: List[Task]) -> Dict[str, List[str]]:
        """构建任务依赖图"""
        graph = {}
        for task in tasks:
            graph[task.id] = task.dependencies
        return graph
    
    def _substitute_parameters(self, parameters: Dict[str, Any], substitutions: Dict[str, Any]) -> Dict[str, Any]:
        """替换参数中的占位符"""
        result = {}
        for key, value in parameters.items():
            if isinstance(value, str):
                # 替换 {variable} 格式的占位符
                for var_name, var_value in substitutions.items():
                    value = value.replace(f"{{{var_name}}}", str(var_value))
            result[key] = value
        return result
    
    def _resolve_parameters(self, parameters: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        """解析参数中的变量引用"""
        result = {}
        for key, value in parameters.items():
            if isinstance(value, str) and value.startswith("${"):
                # 解析 ${variable} 或 ${previous.result} 格式的引用
                var_ref = value[2:-1]  # 移除 ${ 和 }
                
                if var_ref.startswith("previous.result"):
                    # 获取前一个任务的结果
                    # 这里需要更复杂的逻辑来确定"前一个"任务
                    pass
                elif var_ref in context["variables"]:
                    result[key] = context["variables"][var_ref]
                else:
                    result[key] = value
            else:
                result[key] = value
        return result
    
    def _calculate_execution_time(self, workflow: Workflow) -> Optional[float]:
        """计算执行时间"""
        if workflow.started_at and workflow.completed_at:
            start = datetime.fromisoformat(workflow.started_at.replace('Z', '+00:00'))
            end = datetime.fromisoformat(workflow.completed_at.replace('Z', '+00:00'))
            return (end - start).total_seconds()
        return None
    
    def _get_resource_usage(self, workflow: Workflow) -> Dict[str, Any]:
        """获取资源使用情况"""
        # 这里可以集成实际的资源监控
        return {
            "cpu_usage": "N/A",
            "memory_usage": "N/A",
            "disk_usage": "N/A"
        }
    
    # 任务执行器
    async def _execute_file_operation(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """执行文件操作"""
        operation = parameters.get("operation")
        path = parameters.get("path")
        
        if operation == "read":
            # 读取文件
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    content = f.read()
                return {"success": True, "content": content}
            except Exception as e:
                return {"success": False, "error": str(e)}
        
        elif operation == "write":
            # 写入文件
            content = parameters.get("content", "")
            try:
                with open(path, 'w', encoding='utf-8') as f:
                    f.write(content)
                return {"success": True, "message": "文件写入成功"}
            except Exception as e:
                return {"success": False, "error": str(e)}
        
        else:
            return {"success": False, "error": f"不支持的文件操作: {operation}"}
    
    async def _execute_api_call(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """执行API调用"""
        import aiohttp
        
        url = parameters.get("url")
        method = parameters.get("method", "GET")
        headers = parameters.get("headers", {})
        data = parameters.get("data")
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.request(method, url, headers=headers, json=data) as response:
                    result = await response.json()
                    return {
                        "success": True,
                        "status_code": response.status,
                        "result": result
                    }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    async def _execute_data_processing(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """执行数据处理"""
        operation = parameters.get("operation")
        data = parameters.get("input")
        
        if operation == "clean":
            # 简单的数据清洗
            if isinstance(data, str):
                cleaned = re.sub(r'[^\w\s]', '', data).strip()
                return {"success": True, "result": cleaned}
        
        return {"success": False, "error": f"不支持的数据处理操作: {operation}"}
    
    async def _execute_notification(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """执行通知"""
        message = parameters.get("message")
        channel = parameters.get("channel", "console")
        
        if channel == "console":
            print(f"通知: {message}")
            return {"success": True, "message": "控制台通知已发送"}
        
        return {"success": False, "error": f"不支持的通知渠道: {channel}"}
    
    async def _execute_condition_check(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """执行条件检查"""
        condition = parameters.get("condition")
        
        try:
            # 简单的条件评估（实际应用中需要更安全的实现）
            result = eval(condition)
            return {"success": True, "result": result, "condition_met": bool(result)}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    async def _execute_loop(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """执行循环"""
        iterations = parameters.get("iterations", 1)
        task = parameters.get("task")
        
        results = []
        for i in range(iterations):
            # 执行循环任务
            result = {"iteration": i, "result": f"循环 {i} 完成"}
            results.append(result)
        
        return {"success": True, "results": results}
    
    async def _execute_delay(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """执行延迟"""
        seconds = parameters.get("seconds", 1)
        
        await asyncio.sleep(seconds)
        
        return {"success": True, "message": f"延迟 {seconds} 秒完成"}
    
    async def _execute_llm_task(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """执行LLM任务"""
        prompt = parameters.get("prompt")
        
        if not self.llm:
            return {"success": False, "error": "LLM未配置"}
        
        try:
            response = await self.llm.generate_response(prompt)
            return {"success": True, "response": response}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    async def _execute_custom_script(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """执行自定义脚本"""
        script = parameters.get("script")
        script_type = parameters.get("type", "python")
        
        if script_type == "python":
            try:
                # 注意：实际应用中需要沙箱环境
                exec_globals = {"__builtins__": {}}
                exec(script, exec_globals)
                return {"success": True, "message": "脚本执行完成"}
            except Exception as e:
                return {"success": False, "error": str(e)}
        
        return {"success": False, "error": f"不支持的脚本类型: {script_type}"}