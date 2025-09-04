"""任务相关数据模型"""

from datetime import datetime
from typing import Dict, Any, Optional
from pydantic import BaseModel, Field, validator
from enum import Enum


class TaskStatus(str, Enum):
    """任务状态枚举"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TaskPriority(int, Enum):
    """任务优先级枚举"""
    LOW = 1
    NORMAL = 2
    HIGH = 3
    URGENT = 4


class Task(BaseModel):
    """任务模型"""
    
    task_id: str = Field(..., description="任务ID")
    description: str = Field(..., description="任务描述")
    parameters: Dict[str, Any] = Field(default_factory=dict, description="任务参数")
    priority: TaskPriority = Field(default=TaskPriority.NORMAL, description="任务优先级")
    status: TaskStatus = Field(default=TaskStatus.PENDING, description="任务状态")
    session_id: Optional[str] = Field(default=None, description="关联的会话ID")
    created_at: datetime = Field(default_factory=datetime.now, description="创建时间")
    started_at: Optional[datetime] = Field(default=None, description="开始时间")
    completed_at: Optional[datetime] = Field(default=None, description="完成时间")
    timeout_seconds: int = Field(default=300, ge=1, description="超时时间(秒)")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="任务元数据")
    
    @validator('task_id')
    def validate_task_id(cls, v):
        if not v or len(v.strip()) == 0:
            raise ValueError("任务ID不能为空")
        return v.strip()
    
    @validator('description')
    def validate_description(cls, v):
        if not v or len(v.strip()) == 0:
            raise ValueError("任务描述不能为空")
        return v.strip()
    
    def start(self) -> None:
        """开始任务"""
        if self.status != TaskStatus.PENDING:
            raise ValueError(f"任务状态为{self.status}，无法开始")
        
        self.status = TaskStatus.RUNNING
        self.started_at = datetime.now()
    
    def complete(self) -> None:
        """完成任务"""
        if self.status != TaskStatus.RUNNING:
            raise ValueError(f"任务状态为{self.status}，无法完成")
        
        self.status = TaskStatus.COMPLETED
        self.completed_at = datetime.now()
    
    def fail(self) -> None:
        """任务失败"""
        if self.status not in [TaskStatus.PENDING, TaskStatus.RUNNING]:
            raise ValueError(f"任务状态为{self.status}，无法设置为失败")
        
        self.status = TaskStatus.FAILED
        self.completed_at = datetime.now()
    
    def cancel(self) -> None:
        """取消任务"""
        if self.status in [TaskStatus.COMPLETED, TaskStatus.FAILED]:
            raise ValueError(f"任务状态为{self.status}，无法取消")
        
        self.status = TaskStatus.CANCELLED
        self.completed_at = datetime.now()
    
    def is_timeout(self) -> bool:
        """检查任务是否超时"""
        if self.status != TaskStatus.RUNNING or not self.started_at:
            return False
        
        elapsed = (datetime.now() - self.started_at).total_seconds()
        return elapsed > self.timeout_seconds
    
    def get_execution_time(self) -> Optional[float]:
        """获取执行时间(秒)"""
        if not self.started_at:
            return None
        
        end_time = self.completed_at or datetime.now()
        return (end_time - self.started_at).total_seconds()


class TaskResult(BaseModel):
    """任务结果模型"""
    
    task_id: str = Field(..., description="任务ID")
    success: bool = Field(..., description="是否成功")
    result: Any = Field(default=None, description="执行结果")
    error_message: Optional[str] = Field(default=None, description="错误信息")
    error_code: Optional[str] = Field(default=None, description="错误代码")
    execution_time: float = Field(..., description="执行时间(秒)")
    timestamp: datetime = Field(default_factory=datetime.now, description="结果时间戳")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="结果元数据")
    
    @validator('task_id')
    def validate_task_id(cls, v):
        if not v or len(v.strip()) == 0:
            raise ValueError("任务ID不能为空")
        return v.strip()
    
    @validator('execution_time')
    def validate_execution_time(cls, v):
        if v < 0:
            raise ValueError("执行时间不能为负数")
        return v
    
    @classmethod
    def success_result(cls, task_id: str, result: Any, execution_time: float, **kwargs) -> "TaskResult":
        """创建成功结果"""
        return cls(
            task_id=task_id,
            success=True,
            result=result,
            execution_time=execution_time,
            **kwargs
        )
    
    @classmethod
    def error_result(cls, task_id: str, error_message: str, execution_time: float, 
                    error_code: str = None, **kwargs) -> "TaskResult":
        """创建错误结果"""
        return cls(
            task_id=task_id,
            success=False,
            error_message=error_message,
            error_code=error_code,
            execution_time=execution_time,
            **kwargs
        )