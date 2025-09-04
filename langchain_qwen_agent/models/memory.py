"""记忆相关数据模型"""

from datetime import datetime
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field, validator
from enum import Enum


class MemoryType(str, Enum):
    """记忆类型枚举"""
    SHORT_TERM = "short_term"
    LONG_TERM = "long_term"
    EPISODIC = "episodic"
    SEMANTIC = "semantic"


class Memory(BaseModel):
    """记忆模型"""
    
    memory_id: str = Field(..., description="记忆ID")
    session_id: str = Field(..., description="会话ID")
    content: str = Field(..., description="记忆内容")
    memory_type: MemoryType = Field(..., description="记忆类型")
    importance_score: float = Field(default=0.5, ge=0.0, le=1.0, description="重要性评分")
    created_at: datetime = Field(default_factory=datetime.now, description="创建时间")
    last_accessed: datetime = Field(default_factory=datetime.now, description="最后访问时间")
    access_count: int = Field(default=0, ge=0, description="访问次数")
    embedding: Optional[List[float]] = Field(default=None, description="向量嵌入")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="记忆元数据")
    
    @validator('memory_id')
    def validate_memory_id(cls, v):
        if not v or len(v.strip()) == 0:
            raise ValueError("记忆ID不能为空")
        return v.strip()
    
    @validator('session_id')
    def validate_session_id(cls, v):
        if not v or len(v.strip()) == 0:
            raise ValueError("会话ID不能为空")
        return v.strip()
    
    @validator('content')
    def validate_content(cls, v):
        if not v or len(v.strip()) == 0:
            raise ValueError("记忆内容不能为空")
        return v.strip()
    
    def access(self) -> None:
        """记录访问"""
        self.last_accessed = datetime.now()
        self.access_count += 1
    
    def update_importance(self, score: float) -> None:
        """更新重要性评分"""
        if not 0.0 <= score <= 1.0:
            raise ValueError("重要性评分必须在0.0到1.0之间")
        self.importance_score = score
    
    def is_stale(self, max_age_hours: int) -> bool:
        """检查记忆是否过时"""
        if max_age_hours <= 0:
            return False
        
        age_hours = (datetime.now() - self.created_at).total_seconds() / 3600
        return age_hours > max_age_hours
    
    def calculate_relevance_score(self, query_embedding: List[float]) -> float:
        """计算与查询的相关性评分"""
        if not self.embedding or not query_embedding:
            return 0.0
        
        # 简单的余弦相似度计算
        import math
        
        dot_product = sum(a * b for a, b in zip(self.embedding, query_embedding))
        norm_a = math.sqrt(sum(a * a for a in self.embedding))
        norm_b = math.sqrt(sum(b * b for b in query_embedding))
        
        if norm_a == 0 or norm_b == 0:
            return 0.0
        
        return dot_product / (norm_a * norm_b)


class MemoryQuery(BaseModel):
    """记忆查询模型"""
    
    query_text: str = Field(..., description="查询文本")
    session_id: Optional[str] = Field(default=None, description="会话ID")
    memory_types: List[MemoryType] = Field(default_factory=list, description="记忆类型过滤")
    max_results: int = Field(default=10, ge=1, le=100, description="最大结果数")
    min_relevance_score: float = Field(default=0.3, ge=0.0, le=1.0, description="最小相关性评分")
    time_range_hours: Optional[int] = Field(default=None, ge=1, description="时间范围(小时)")
    
    @validator('query_text')
    def validate_query_text(cls, v):
        if not v or len(v.strip()) == 0:
            raise ValueError("查询文本不能为空")
        return v.strip()


class MemoryStats(BaseModel):
    """记忆统计模型"""
    
    total_memories: int = Field(default=0, ge=0, description="总记忆数")
    short_term_count: int = Field(default=0, ge=0, description="短期记忆数")
    long_term_count: int = Field(default=0, ge=0, description="长期记忆数")
    average_importance: float = Field(default=0.0, ge=0.0, le=1.0, description="平均重要性")
    total_size_mb: float = Field(default=0.0, ge=0.0, description="总大小(MB)")
    oldest_memory_age_hours: float = Field(default=0.0, ge=0.0, description="最老记忆年龄(小时)")
    
    def update_stats(self, memories: List[Memory]) -> None:
        """更新统计信息"""
        if not memories:
            return
        
        self.total_memories = len(memories)
        self.short_term_count = len([m for m in memories if m.memory_type == MemoryType.SHORT_TERM])
        self.long_term_count = len([m for m in memories if m.memory_type == MemoryType.LONG_TERM])
        
        if memories:
            self.average_importance = sum(m.importance_score for m in memories) / len(memories)
            
            # 计算最老记忆的年龄
            oldest = min(memories, key=lambda m: m.created_at)
            age_seconds = (datetime.now() - oldest.created_at).total_seconds()
            self.oldest_memory_age_hours = age_seconds / 3600
            
            # 估算大小 (简单估算，每个字符1字节)
            total_chars = sum(len(m.content) for m in memories)
            self.total_size_mb = total_chars / (1024 * 1024)