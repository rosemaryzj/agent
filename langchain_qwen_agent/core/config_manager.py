"""配置管理器"""

import os
import yaml
from typing import Dict, Any, Optional
from pathlib import Path
from loguru import logger


class ConfigManager:
    """配置管理器"""
    
    _instance = None
    _config = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if self._config is None:
            self.load_config()
    
    def load_config(self, config_path: Optional[str] = None) -> None:
        """
        加载配置文件
        
        Args:
            config_path: 配置文件路径，如果为None则使用默认路径
        """
        if config_path is None:
            # 查找配置文件的优先级：config.local.yaml > config.yaml
            project_root = Path(__file__).parent.parent.parent
            local_config = project_root / "config.local.yaml"
            default_config = project_root / "config.yaml"
            
            if local_config.exists():
                config_path = str(local_config)
                logger.info(f"使用本地配置文件: {config_path}")
            elif default_config.exists():
                config_path = str(default_config)
                logger.info(f"使用默认配置文件: {config_path}")
            else:
                raise FileNotFoundError("未找到配置文件 config.yaml 或 config.local.yaml")
        
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                self._config = yaml.safe_load(f)
            
            # 处理环境变量覆盖
            self._apply_env_overrides()
            
            logger.info(f"配置文件加载成功: {config_path}")
            
        except Exception as e:
            logger.error(f"加载配置文件失败: {str(e)}")
            raise
    
    def _apply_env_overrides(self) -> None:
        """
        应用环境变量覆盖配置
        """
        # 数据库配置环境变量覆盖
        if os.getenv('DB_HOST'):
            self._config.setdefault('database_config', {}).setdefault('mysql', {})['host'] = os.getenv('DB_HOST')
        
        if os.getenv('DB_PORT'):
            self._config.setdefault('database_config', {}).setdefault('mysql', {})['port'] = int(os.getenv('DB_PORT'))
        
        if os.getenv('DB_USERNAME'):
            self._config.setdefault('database_config', {}).setdefault('mysql', {})['username'] = os.getenv('DB_USERNAME')
        
        if os.getenv('DB_PASSWORD'):
            self._config.setdefault('database_config', {}).setdefault('mysql', {})['password'] = os.getenv('DB_PASSWORD')
        
        if os.getenv('DB_DATABASE'):
            self._config.setdefault('database_config', {}).setdefault('mysql', {})['database'] = os.getenv('DB_DATABASE')
        
        if os.getenv('DB_TYPE'):
            self._config.setdefault('database_config', {})['type'] = os.getenv('DB_TYPE')
        
        # API密钥环境变量覆盖
        if os.getenv('QWEN_API_KEY'):
            self._config.setdefault('qwen_config', {})['api_key'] = os.getenv('QWEN_API_KEY')
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        获取配置值
        
        Args:
            key: 配置键，支持点号分隔的嵌套键，如 'database_config.mysql.host'
            default: 默认值
            
        Returns:
            配置值
        """
        if self._config is None:
            self.load_config()
        
        keys = key.split('.')
        value = self._config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def get_database_config(self) -> Dict[str, Any]:
        """
        获取数据库配置
        
        Returns:
            Dict[str, Any]: 数据库配置字典
        """
        return self.get('database_config', {})
    
    def get_qwen_config(self) -> Dict[str, Any]:
        """
        获取通义千问配置
        
        Returns:
            Dict[str, Any]: 通义千问配置字典
        """
        return self.get('qwen_config', {})
    
    def get_memory_config(self) -> Dict[str, Any]:
        """
        获取记忆配置
        
        Returns:
            Dict[str, Any]: 记忆配置字典
        """
        return self.get('memory_config', {})
    
    def get_tool_config(self) -> Dict[str, Any]:
        """
        获取工具配置
        
        Returns:
            Dict[str, Any]: 工具配置字典
        """
        return self.get('tool_config', {})
    
    def get_logging_config(self) -> Dict[str, Any]:
        """
        获取日志配置
        
        Returns:
            Dict[str, Any]: 日志配置字典
        """
        return self.get('logging_config', {})
    
    def get_api_config(self) -> Dict[str, Any]:
        """
        获取API配置
        
        Returns:
            Dict[str, Any]: API配置字典
        """
        return {
            'host': self.get('api_host', '0.0.0.0'),
            'port': self.get('api_port', 8000)
        }
    
    def is_database_enabled(self) -> bool:
        """
        检查是否启用数据库存储
        
        Returns:
            bool: 是否启用数据库
        """
        db_type = self.get('database_config.type', 'memory')
        return db_type == 'mysql'
    
    def get_mysql_url(self) -> str:
        """
        获取MySQL连接URL
        
        Returns:
            str: MySQL连接URL
        """
        mysql_config = self.get('database_config.mysql', {})
        
        host = mysql_config.get('host', 'localhost')
        port = mysql_config.get('port', 3306)
        username = mysql_config.get('username', 'root')
        password = mysql_config.get('password', '')
        database = mysql_config.get('database', 'chain')
        charset = mysql_config.get('charset', 'utf8mb4')
        
        return f"mysql+pymysql://{username}:{password}@{host}:{port}/{database}?charset={charset}"
    
    def reload_config(self) -> None:
        """
        重新加载配置
        """
        self._config = None
        self.load_config()
        logger.info("配置已重新加载")
    
    def update_config(self, key: str, value: Any) -> None:
        """
        更新配置值（仅在内存中，不保存到文件）
        
        Args:
            key: 配置键
            value: 配置值
        """
        if self._config is None:
            self.load_config()
        
        keys = key.split('.')
        config = self._config
        
        # 导航到最后一级的父级
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        # 设置值
        config[keys[-1]] = value
        
        logger.debug(f"配置已更新: {key} = {value}")
    
    @property
    def config(self) -> Dict[str, Any]:
        """
        获取完整配置字典
        
        Returns:
            Dict[str, Any]: 完整配置
        """
        if self._config is None:
            self.load_config()
        return self._config.copy()


# 全局配置管理器实例
config_manager = ConfigManager()


def get_config_manager() -> ConfigManager:
    """
    获取配置管理器实例
    
    Returns:
        ConfigManager: 配置管理器实例
    """
    return config_manager