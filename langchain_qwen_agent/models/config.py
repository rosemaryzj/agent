"""配置数据模型"""

import os
from dataclasses import dataclass, field
from typing import Dict, Any, Optional
from pydantic import BaseModel, Field, validator, field_validator
from langchain_qwen_agent.core.exceptions import ConfigException


class QwenConfig(BaseModel):
    """通义千问模型配置"""
    
    api_key: str = Field(..., description="DashScope API密钥")
    model_name: str = Field(default="qwen-turbo", description="模型名称")
    max_tokens: int = Field(default=2000, ge=1, le=8000, description="最大token数")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0, description="温度参数")
    top_p: float = Field(default=0.8, ge=0.0, le=1.0, description="Top-p参数")
    
    @field_validator('api_key')
    @classmethod
    def validate_api_key(cls, v):
        if not v or len(v.strip()) == 0:
            raise ValueError("API密钥不能为空")
        return v.strip()
    
    @field_validator('model_name')
    @classmethod
    def validate_model_name(cls, v):
        allowed_models = ["qwen-turbo", "qwen-plus", "qwen-max"]
        if v not in allowed_models:
            raise ValueError(f"不支持的模型: {v}，支持的模型: {allowed_models}")
        return v


class MemoryConfig(BaseModel):
    """记忆配置"""
    
    # 向量数据库配置
    vector_db_type: str = Field(default="chroma", description="向量数据库类型")
    vector_db_path: str = Field(default="./data/vector_db", description="向量数据库路径")
    embedding_model: str = Field(default="text-embedding-v1", description="嵌入模型")
    
    # 短期记忆配置
    short_term_max_size: int = Field(default=1000, ge=10, description="短期记忆最大容量")
    short_term_ttl_hours: int = Field(default=24, ge=1, description="短期记忆生存时间(小时)")
    
    # 长期记忆配置
    long_term_max_size: Optional[int] = Field(default=None, description="长期记忆最大容量(None表示无限制)")
    max_tokens: int = Field(default=4000, ge=1000, description="最大记忆token数")
    
    # 记忆管理策略配置
    cleanup_threshold: int = Field(default=800, ge=5, description="触发清理的记忆数量阈值")
    promotion_threshold: float = Field(default=0.7, ge=0.0, le=1.0, description="记忆提升到长期的重要性阈值")
    auto_cleanup_enabled: bool = Field(default=True, description="是否启用自动清理")
    cleanup_interval_hours: int = Field(default=6, ge=1, description="自动清理间隔(小时)")
    
    # 相似性检测配置
    similarity_threshold: float = Field(default=0.8, ge=0.0, le=1.0, description="记忆相似性阈值")
    merge_similar_memories: bool = Field(default=True, description="是否合并相似记忆")
    
    # 性能优化配置
    batch_size: int = Field(default=100, ge=10, description="批处理大小")
    enable_compression: bool = Field(default=False, description="是否启用记忆压缩")
    
    @field_validator('vector_db_type')
    @classmethod
    def validate_vector_db_type(cls, v):
        allowed_types = ["chroma", "faiss", "memory"]
        if v not in allowed_types:
            raise ValueError(f"不支持的向量数据库: {v}，支持的类型: {allowed_types}")
        return v
    
    @field_validator('cleanup_threshold')
    @classmethod
    def validate_cleanup_threshold(cls, v):
        # 基本范围验证已通过Field的ge参数处理
        # 跨字段验证将在model_validator中处理
        return v


class ToolConfig(BaseModel):
    """工具配置"""
    
    enabled_tools: list = Field(default_factory=list, description="启用的工具列表")
    tool_timeout: int = Field(default=30, ge=1, description="工具调用超时时间(秒)")
    max_retries: int = Field(default=3, ge=0, description="最大重试次数")
    
    class Config:
        extra = "allow"  # 允许额外的工具特定配置


class LoggingConfig(BaseModel):
    """日志配置"""
    
    level: str = Field(default="INFO", description="日志级别")
    file_path: Optional[str] = Field(default="./logs/agent.log", description="日志文件路径")
    max_file_size: str = Field(default="10MB", description="最大文件大小")
    backup_count: int = Field(default=5, ge=1, description="备份文件数量")
    format: str = Field(
        default="{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} | {message}",
        description="日志格式"
    )
    
    @field_validator('level')
    @classmethod
    def validate_level(cls, v):
        allowed_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        if v.upper() not in allowed_levels:
            raise ValueError(f"不支持的日志级别: {v}，支持的级别: {allowed_levels}")
        return v.upper()


class AgentConfig(BaseModel):
    """智能体主配置"""
    
    qwen_config: QwenConfig
    memory_config: MemoryConfig = Field(default_factory=MemoryConfig)
    tool_config: ToolConfig = Field(default_factory=ToolConfig)
    logging_config: LoggingConfig = Field(default_factory=LoggingConfig)
    
    # API配置
    api_host: str = Field(default="0.0.0.0", description="API服务主机")
    api_port: int = Field(default=8000, ge=1, le=65535, description="API服务端口")
    
    # 性能配置
    max_concurrent_sessions: int = Field(default=100, ge=1, description="最大并发会话数")
    session_timeout: int = Field(default=3600, ge=60, description="会话超时时间(秒)")
    
    @classmethod
    def from_env(cls) -> "AgentConfig":
        """从环境变量创建配置"""
        try:
            qwen_config = QwenConfig(
                api_key=os.getenv("DASHSCOPE_API_KEY", ""),
                model_name=os.getenv("QWEN_MODEL_NAME", "qwen-turbo"),
                max_tokens=int(os.getenv("QWEN_MAX_TOKENS", "2000")),
                temperature=float(os.getenv("QWEN_TEMPERATURE", "0.7")),
                top_p=float(os.getenv("QWEN_TOP_P", "0.8"))
            )
            
            memory_config = MemoryConfig(
                vector_db_type=os.getenv("VECTOR_DB_TYPE", "chroma"),
                vector_db_path=os.getenv("VECTOR_DB_PATH", "./data/vector_db"),
                max_tokens=int(os.getenv("MEMORY_MAX_TOKENS", "4000")),
                cleanup_threshold=int(os.getenv("MEMORY_CLEANUP_THRESHOLD", "800"))
            )
            
            logging_config = LoggingConfig(
                level=os.getenv("LOG_LEVEL", "INFO"),
                file_path=os.getenv("LOG_FILE", "./logs/agent.log")
            )
            
            return cls(
                qwen_config=qwen_config,
                memory_config=memory_config,
                logging_config=logging_config,
                api_host=os.getenv("API_HOST", "0.0.0.0"),
                api_port=int(os.getenv("API_PORT", "8000"))
            )
        except Exception as e:
            raise ConfigException(f"配置加载失败: {str(e)}")
    
    def validate_config(self) -> bool:
        """验证配置完整性"""
        try:
            # 验证必要的配置项
            if not self.qwen_config.api_key:
                raise ConfigException("通义千问API密钥未配置")
            
            # 验证路径
            import pathlib
            pathlib.Path(self.memory_config.vector_db_path).parent.mkdir(parents=True, exist_ok=True)
            if self.logging_config.file_path:
                pathlib.Path(self.logging_config.file_path).parent.mkdir(parents=True, exist_ok=True)
            
            return True
        except Exception as e:
            raise ConfigException(f"配置验证失败: {str(e)}")