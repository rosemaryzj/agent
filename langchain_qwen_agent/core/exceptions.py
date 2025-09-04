"""异常类定义"""


class AgentException(Exception):
    """智能体基础异常类"""
    
    def __init__(self, message: str, error_code: str = None):
        super().__init__(message)
        self.message = message
        self.error_code = error_code


class ModelException(AgentException):
    """模型调用异常"""
    pass


class ToolException(AgentException):
    """工具调用异常"""
    pass


class MemoryException(AgentException):
    """记忆管理异常"""
    pass


class ConfigException(AgentException):
    """配置异常"""
    pass


class ValidationException(AgentException):
    """数据验证异常"""
    pass


class TimeoutException(AgentException):
    """超时异常"""
    pass


class AuthenticationException(AgentException):
    """认证异常"""
    pass