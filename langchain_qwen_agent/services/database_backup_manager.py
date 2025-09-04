"""数据库备份和迁移管理器"""

import os
import json
import gzip
import hashlib
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional, Union, Callable
from dataclasses import dataclass, asdict
from enum import Enum
import threading
import time
from contextlib import contextmanager

from sqlalchemy import text, inspect
from sqlalchemy.exc import SQLAlchemyError
from loguru import logger

from langchain_qwen_agent.models.database import (
    get_database_manager, DatabaseManager, Base,
    SessionModel, MessageModel, MemoryModel, FileProcessingModel
)
from langchain_qwen_agent.core.config_manager import get_config_manager


class BackupType(str, Enum):
    """备份类型枚举"""
    FULL = "full"
    INCREMENTAL = "incremental"
    DIFFERENTIAL = "differential"
    SCHEMA_ONLY = "schema_only"
    DATA_ONLY = "data_only"


class BackupStatus(str, Enum):
    """备份状态枚举"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class CompressionType(str, Enum):
    """压缩类型枚举"""
    NONE = "none"
    GZIP = "gzip"
    ZIP = "zip"


@dataclass
class BackupInfo:
    """备份信息"""
    backup_id: str
    backup_type: BackupType
    status: BackupStatus
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    file_path: Optional[str] = None
    file_size: Optional[int] = None
    checksum: Optional[str] = None
    compression: CompressionType = CompressionType.GZIP
    error_message: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        data = asdict(self)
        # 转换datetime为ISO格式字符串
        for key in ['created_at', 'started_at', 'completed_at']:
            if data[key]:
                data[key] = data[key].isoformat()
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'BackupInfo':
        """从字典创建实例"""
        # 转换ISO格式字符串为datetime
        for key in ['created_at', 'started_at', 'completed_at']:
            if data.get(key):
                data[key] = datetime.fromisoformat(data[key])
        
        return cls(**data)


class DatabaseBackupManager:
    """数据库备份管理器"""
    
    def __init__(
        self,
        db_manager: Optional[DatabaseManager] = None,
        backup_dir: Optional[str] = None
    ):
        """初始化备份管理器"""
        self.db_manager = db_manager or get_database_manager()
        if not self.db_manager:
            raise RuntimeError("数据库管理器未初始化")
        
        # 配置备份目录
        config_manager = get_config_manager()
        self.backup_dir = Path(backup_dir or config_manager.get('backup.directory', './backups'))
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        
        # 备份配置
        backup_config = config_manager.get('backup', {})
        self.max_backup_files = backup_config.get('max_files', 30)
        self.backup_retention_days = backup_config.get('retention_days', 30)
        self.auto_backup_enabled = backup_config.get('auto_backup_enabled', True)
        self.auto_backup_interval = backup_config.get('auto_backup_interval', 24)  # 小时
        
        # 备份跟踪
        self._active_backups: Dict[str, BackupInfo] = {}
        self._backup_lock = threading.Lock()
        
        # 备份历史文件
        self.backup_history_file = self.backup_dir / "backup_history.json"
        self._load_backup_history()
        
        # 自动备份线程
        self._auto_backup_running = False
        self._auto_backup_thread = None
        
        if self.auto_backup_enabled:
            self.start_auto_backup()
    
    def _generate_backup_id(self) -> str:
        """生成备份ID"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"backup_{timestamp}_{os.getpid()}"
    
    def _load_backup_history(self):
        """加载备份历史"""
        if self.backup_history_file.exists():
            try:
                with open(self.backup_history_file, 'r', encoding='utf-8') as f:
                    history_data = json.load(f)
                    for backup_data in history_data:
                        backup_info = BackupInfo.from_dict(backup_data)
                        self._active_backups[backup_info.backup_id] = backup_info
                logger.info(f"加载了 {len(self._active_backups)} 个备份历史记录")
            except Exception as e:
                logger.error(f"加载备份历史失败: {str(e)}")
    
    def _save_backup_history(self):
        """保存备份历史"""
        try:
            history_data = [backup.to_dict() for backup in self._active_backups.values()]
            with open(self.backup_history_file, 'w', encoding='utf-8') as f:
                json.dump(history_data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"保存备份历史失败: {str(e)}")
    
    def create_backup(
        self,
        backup_type: BackupType = BackupType.FULL,
        compression: CompressionType = CompressionType.GZIP,
        include_tables: Optional[List[str]] = None,
        exclude_tables: Optional[List[str]] = None,
        custom_filename: Optional[str] = None
    ) -> str:
        """
        创建数据库备份
        
        Args:
            backup_type: 备份类型
            compression: 压缩类型
            include_tables: 包含的表列表
            exclude_tables: 排除的表列表
            custom_filename: 自定义文件名
            
        Returns:
            str: 备份ID
        """
        backup_id = self._generate_backup_id()
        
        # 生成备份文件名
        if custom_filename:
            filename = custom_filename
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{backup_type.value}_{timestamp}"
        
        if compression == CompressionType.GZIP:
            filename += ".sql.gz"
        elif compression == CompressionType.ZIP:
            filename += ".sql.zip"
        else:
            filename += ".sql"
        
        file_path = self.backup_dir / filename
        
        # 创建备份信息
        backup_info = BackupInfo(
            backup_id=backup_id,
            backup_type=backup_type,
            status=BackupStatus.PENDING,
            created_at=datetime.now(),
            file_path=str(file_path),
            compression=compression,
            metadata={
                'include_tables': include_tables,
                'exclude_tables': exclude_tables
            }
        )
        
        with self._backup_lock:
            self._active_backups[backup_id] = backup_info
        
        # 在后台线程中执行备份
        backup_thread = threading.Thread(
            target=self._execute_backup,
            args=(backup_info, include_tables, exclude_tables),
            daemon=True
        )
        backup_thread.start()
        
        logger.info(f"开始创建备份 {backup_id}, 类型: {backup_type.value}")
        return backup_id
    
    def _execute_backup(
        self,
        backup_info: BackupInfo,
        include_tables: Optional[List[str]] = None,
        exclude_tables: Optional[List[str]] = None
    ):
        """执行备份操作"""
        try:
            backup_info.status = BackupStatus.RUNNING
            backup_info.started_at = datetime.now()
            
            logger.info(f"执行备份 {backup_info.backup_id}")
            
            if backup_info.backup_type == BackupType.FULL:
                self._create_full_backup(backup_info, include_tables, exclude_tables)
            elif backup_info.backup_type == BackupType.SCHEMA_ONLY:
                self._create_schema_backup(backup_info, include_tables, exclude_tables)
            elif backup_info.backup_type == BackupType.DATA_ONLY:
                self._create_data_backup(backup_info, include_tables, exclude_tables)
            else:
                raise NotImplementedError(f"备份类型 {backup_info.backup_type} 暂未实现")
            
            # 计算文件大小和校验和
            if os.path.exists(backup_info.file_path):
                backup_info.file_size = os.path.getsize(backup_info.file_path)
                backup_info.checksum = self._calculate_checksum(backup_info.file_path)
            
            backup_info.status = BackupStatus.COMPLETED
            backup_info.completed_at = datetime.now()
            
            logger.info(f"备份 {backup_info.backup_id} 完成，文件大小: {backup_info.file_size} 字节")
            
        except Exception as e:
            backup_info.status = BackupStatus.FAILED
            backup_info.error_message = str(e)
            backup_info.completed_at = datetime.now()
            
            logger.error(f"备份 {backup_info.backup_id} 失败: {str(e)}")
        
        finally:
            self._save_backup_history()
    
    def _create_full_backup(
        self,
        backup_info: BackupInfo,
        include_tables: Optional[List[str]] = None,
        exclude_tables: Optional[List[str]] = None
    ):
        """创建完整备份"""
        # 获取数据库连接信息
        config_manager = get_config_manager()
        mysql_config = config_manager.get('database_config.mysql', {})
        
        host = mysql_config.get('host', 'localhost')
        port = mysql_config.get('port', 3306)
        username = mysql_config.get('username', 'root')
        password = mysql_config.get('password', '')
        database = mysql_config.get('database', 'langchain_qwen')
        
        # 构建mysqldump命令
        cmd = [
            'mysqldump',
            f'--host={host}',
            f'--port={port}',
            f'--user={username}',
            '--single-transaction',
            '--routines',
            '--triggers',
            '--events',
            '--add-drop-table',
            '--create-options',
            '--disable-keys',
            '--extended-insert',
            '--quick',
            '--lock-tables=false'
        ]
        
        if password:
            cmd.append(f'--password={password}')
        
        # 处理表过滤
        if include_tables:
            for table in include_tables:
                cmd.extend(['--tables', table])
        elif exclude_tables:
            for table in exclude_tables:
                cmd.append(f'--ignore-table={database}.{table}')
        
        cmd.append(database)
        
        # 执行备份
        try:
            with open(backup_info.file_path, 'wb') as f:
                if backup_info.compression == CompressionType.GZIP:
                    # 使用gzip压缩
                    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                    with gzip.open(backup_info.file_path, 'wb') as gz_file:
                        while True:
                            chunk = process.stdout.read(8192)
                            if not chunk:
                                break
                            gz_file.write(chunk)
                    
                    process.wait()
                    if process.returncode != 0:
                        error_output = process.stderr.read().decode('utf-8')
                        raise RuntimeError(f"mysqldump失败: {error_output}")
                else:
                    # 不压缩
                    process = subprocess.Popen(cmd, stdout=f, stderr=subprocess.PIPE)
                    process.wait()
                    if process.returncode != 0:
                        error_output = process.stderr.read().decode('utf-8')
                        raise RuntimeError(f"mysqldump失败: {error_output}")
                        
        except FileNotFoundError:
            # mysqldump不可用，使用Python实现
            logger.warning("mysqldump不可用，使用Python实现备份")
            self._create_python_backup(backup_info, include_tables, exclude_tables)
    
    def _create_python_backup(
        self,
        backup_info: BackupInfo,
        include_tables: Optional[List[str]] = None,
        exclude_tables: Optional[List[str]] = None
    ):
        """使用Python创建备份"""
        sql_statements = []
        
        try:
            with self.db_manager.get_session_with_retry() as db:
                # 获取表信息
                inspector = inspect(self.db_manager.engine)
                table_names = inspector.get_table_names()
                
                # 过滤表
                if include_tables:
                    table_names = [t for t in table_names if t in include_tables]
                elif exclude_tables:
                    table_names = [t for t in table_names if t not in exclude_tables]
                
                # 生成CREATE TABLE语句
                for table_name in table_names:
                    create_table_sql = self._get_create_table_sql(db, table_name)
                    if create_table_sql:
                        sql_statements.append(f"DROP TABLE IF EXISTS `{table_name}`;")
                        sql_statements.append(create_table_sql)
                
                # 生成INSERT语句
                for table_name in table_names:
                    insert_statements = self._get_insert_statements(db, table_name)
                    sql_statements.extend(insert_statements)
            
            # 写入文件
            content = '\n'.join(sql_statements)
            
            if backup_info.compression == CompressionType.GZIP:
                with gzip.open(backup_info.file_path, 'wt', encoding='utf-8') as f:
                    f.write(content)
            else:
                with open(backup_info.file_path, 'w', encoding='utf-8') as f:
                    f.write(content)
                    
        except Exception as e:
            logger.error(f"Python备份失败: {str(e)}")
            raise
    
    def _get_create_table_sql(self, db, table_name: str) -> Optional[str]:
        """获取CREATE TABLE语句"""
        try:
            result = db.execute(text(f"SHOW CREATE TABLE `{table_name}`"))
            row = result.fetchone()
            if row:
                return row[1] + ";"
        except Exception as e:
            logger.error(f"获取表 {table_name} 的CREATE语句失败: {str(e)}")
        return None
    
    def _get_insert_statements(self, db, table_name: str) -> List[str]:
        """获取INSERT语句"""
        statements = []
        try:
            # 获取表数据
            result = db.execute(text(f"SELECT * FROM `{table_name}`"))
            rows = result.fetchall()
            
            if rows:
                # 获取列名
                columns = list(result.keys())
                column_names = ', '.join([f"`{col}`" for col in columns])
                
                # 批量插入
                batch_size = 1000
                for i in range(0, len(rows), batch_size):
                    batch_rows = rows[i:i + batch_size]
                    values_list = []
                    
                    for row in batch_rows:
                        values = []
                        for value in row:
                            if value is None:
                                values.append('NULL')
                            elif isinstance(value, str):
                                escaped_value = value.replace("'", "''")
                                values.append(f"'{escaped_value}'")
                            elif isinstance(value, (int, float)):
                                values.append(str(value))
                            else:
                                values.append(f"'{str(value)}'")
                        values_list.append(f"({', '.join(values)})")
                    
                    if values_list:
                        insert_sql = f"INSERT INTO `{table_name}` ({column_names}) VALUES {', '.join(values_list)};"
                        statements.append(insert_sql)
                        
        except Exception as e:
            logger.error(f"获取表 {table_name} 的INSERT语句失败: {str(e)}")
        
        return statements
    
    def _create_schema_backup(
        self,
        backup_info: BackupInfo,
        include_tables: Optional[List[str]] = None,
        exclude_tables: Optional[List[str]] = None
    ):
        """创建结构备份"""
        # 类似于完整备份，但只包含表结构
        # 这里简化实现，实际可以使用mysqldump --no-data选项
        self._create_python_schema_backup(backup_info, include_tables, exclude_tables)
    
    def _create_python_schema_backup(
        self,
        backup_info: BackupInfo,
        include_tables: Optional[List[str]] = None,
        exclude_tables: Optional[List[str]] = None
    ):
        """使用Python创建结构备份"""
        sql_statements = []
        
        try:
            with self.db_manager.get_session_with_retry() as db:
                inspector = inspect(self.db_manager.engine)
                table_names = inspector.get_table_names()
                
                # 过滤表
                if include_tables:
                    table_names = [t for t in table_names if t in include_tables]
                elif exclude_tables:
                    table_names = [t for t in table_names if t not in exclude_tables]
                
                # 生成CREATE TABLE语句
                for table_name in table_names:
                    create_table_sql = self._get_create_table_sql(db, table_name)
                    if create_table_sql:
                        sql_statements.append(f"DROP TABLE IF EXISTS `{table_name}`;")
                        sql_statements.append(create_table_sql)
            
            # 写入文件
            content = '\n'.join(sql_statements)
            
            if backup_info.compression == CompressionType.GZIP:
                with gzip.open(backup_info.file_path, 'wt', encoding='utf-8') as f:
                    f.write(content)
            else:
                with open(backup_info.file_path, 'w', encoding='utf-8') as f:
                    f.write(content)
                    
        except Exception as e:
            logger.error(f"Python结构备份失败: {str(e)}")
            raise
    
    def _create_data_backup(
        self,
        backup_info: BackupInfo,
        include_tables: Optional[List[str]] = None,
        exclude_tables: Optional[List[str]] = None
    ):
        """创建数据备份"""
        # 只备份数据，不包含表结构
        sql_statements = []
        
        try:
            with self.db_manager.get_session_with_retry() as db:
                inspector = inspect(self.db_manager.engine)
                table_names = inspector.get_table_names()
                
                # 过滤表
                if include_tables:
                    table_names = [t for t in table_names if t in include_tables]
                elif exclude_tables:
                    table_names = [t for t in table_names if t not in exclude_tables]
                
                # 生成INSERT语句
                for table_name in table_names:
                    insert_statements = self._get_insert_statements(db, table_name)
                    sql_statements.extend(insert_statements)
            
            # 写入文件
            content = '\n'.join(sql_statements)
            
            if backup_info.compression == CompressionType.GZIP:
                with gzip.open(backup_info.file_path, 'wt', encoding='utf-8') as f:
                    f.write(content)
            else:
                with open(backup_info.file_path, 'w', encoding='utf-8') as f:
                    f.write(content)
                    
        except Exception as e:
            logger.error(f"数据备份失败: {str(e)}")
            raise
    
    def _calculate_checksum(self, file_path: str) -> str:
        """计算文件校验和"""
        hash_md5 = hashlib.md5()
        try:
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hash_md5.update(chunk)
            return hash_md5.hexdigest()
        except Exception as e:
            logger.error(f"计算校验和失败: {str(e)}")
            return ""
    
    def restore_backup(
        self,
        backup_id: Optional[str] = None,
        backup_file: Optional[str] = None,
        verify_checksum: bool = True
    ) -> bool:
        """
        恢复备份
        
        Args:
            backup_id: 备份ID
            backup_file: 备份文件路径
            verify_checksum: 是否验证校验和
            
        Returns:
            bool: 是否成功恢复
        """
        try:
            if backup_id:
                backup_info = self.get_backup_info(backup_id)
                if not backup_info:
                    raise ValueError(f"备份 {backup_id} 不存在")
                
                if backup_info.status != BackupStatus.COMPLETED:
                    raise ValueError(f"备份 {backup_id} 状态不是已完成: {backup_info.status}")
                
                backup_file = backup_info.file_path
                
                # 验证校验和
                if verify_checksum and backup_info.checksum:
                    current_checksum = self._calculate_checksum(backup_file)
                    if current_checksum != backup_info.checksum:
                        raise ValueError(f"备份文件校验和不匹配")
            
            if not backup_file or not os.path.exists(backup_file):
                raise ValueError(f"备份文件不存在: {backup_file}")
            
            logger.info(f"开始恢复备份: {backup_file}")
            
            # 读取SQL内容
            if backup_file.endswith('.gz'):
                with gzip.open(backup_file, 'rt', encoding='utf-8') as f:
                    sql_content = f.read()
            else:
                with open(backup_file, 'r', encoding='utf-8') as f:
                    sql_content = f.read()
            
            # 执行SQL语句
            with self.db_manager.get_session_with_retry() as db:
                # 分割SQL语句
                statements = [stmt.strip() for stmt in sql_content.split(';') if stmt.strip()]
                
                for statement in statements:
                    try:
                        db.execute(text(statement))
                    except Exception as e:
                        logger.warning(f"执行SQL语句失败: {statement[:100]}... 错误: {str(e)}")
                        # 继续执行其他语句
                
                db.commit()
            
            logger.info(f"备份恢复完成: {backup_file}")
            return True
            
        except Exception as e:
            logger.error(f"恢复备份失败: {str(e)}")
            return False
    
    def get_backup_info(self, backup_id: str) -> Optional[BackupInfo]:
        """获取备份信息"""
        with self._backup_lock:
            return self._active_backups.get(backup_id)
    
    def list_backups(
        self,
        status: Optional[BackupStatus] = None,
        backup_type: Optional[BackupType] = None,
        limit: Optional[int] = None
    ) -> List[BackupInfo]:
        """列出备份"""
        with self._backup_lock:
            backups = list(self._active_backups.values())
        
        # 过滤
        if status:
            backups = [b for b in backups if b.status == status]
        if backup_type:
            backups = [b for b in backups if b.backup_type == backup_type]
        
        # 按创建时间排序
        backups.sort(key=lambda x: x.created_at, reverse=True)
        
        # 限制数量
        if limit:
            backups = backups[:limit]
        
        return backups
    
    def delete_backup(self, backup_id: str) -> bool:
        """删除备份"""
        try:
            backup_info = self.get_backup_info(backup_id)
            if not backup_info:
                logger.warning(f"备份 {backup_id} 不存在")
                return False
            
            # 删除文件
            if backup_info.file_path and os.path.exists(backup_info.file_path):
                os.remove(backup_info.file_path)
                logger.info(f"删除备份文件: {backup_info.file_path}")
            
            # 从历史中移除
            with self._backup_lock:
                if backup_id in self._active_backups:
                    del self._active_backups[backup_id]
            
            self._save_backup_history()
            logger.info(f"删除备份 {backup_id}")
            return True
            
        except Exception as e:
            logger.error(f"删除备份失败: {str(e)}")
            return False
    
    def cleanup_old_backups(self):
        """清理旧备份"""
        try:
            cutoff_date = datetime.now() - timedelta(days=self.backup_retention_days)
            
            with self._backup_lock:
                to_delete = []
                for backup_id, backup_info in self._active_backups.items():
                    if backup_info.created_at < cutoff_date:
                        to_delete.append(backup_id)
            
            for backup_id in to_delete:
                self.delete_backup(backup_id)
            
            # 限制备份文件数量
            completed_backups = [
                b for b in self._active_backups.values()
                if b.status == BackupStatus.COMPLETED
            ]
            completed_backups.sort(key=lambda x: x.created_at, reverse=True)
            
            if len(completed_backups) > self.max_backup_files:
                excess_backups = completed_backups[self.max_backup_files:]
                for backup_info in excess_backups:
                    self.delete_backup(backup_info.backup_id)
            
            logger.info(f"清理了 {len(to_delete)} 个过期备份")
            
        except Exception as e:
            logger.error(f"清理旧备份失败: {str(e)}")
    
    def start_auto_backup(self):
        """启动自动备份"""
        if not self._auto_backup_running:
            self._auto_backup_running = True
            self._auto_backup_thread = threading.Thread(
                target=self._auto_backup_worker,
                daemon=True
            )
            self._auto_backup_thread.start()
            logger.info("自动备份线程已启动")
    
    def stop_auto_backup(self):
        """停止自动备份"""
        self._auto_backup_running = False
        if self._auto_backup_thread:
            self._auto_backup_thread.join(timeout=5)
            logger.info("自动备份线程已停止")
    
    def _auto_backup_worker(self):
        """自动备份工作线程"""
        while self._auto_backup_running:
            try:
                # 等待指定间隔
                time.sleep(self.auto_backup_interval * 3600)  # 转换为秒
                
                if self._auto_backup_running:
                    logger.info("执行自动备份")
                    backup_id = self.create_backup(BackupType.FULL)
                    
                    # 等待备份完成
                    max_wait = 3600  # 最多等待1小时
                    wait_time = 0
                    while wait_time < max_wait:
                        backup_info = self.get_backup_info(backup_id)
                        if backup_info and backup_info.status in [
                            BackupStatus.COMPLETED, BackupStatus.FAILED
                        ]:
                            break
                        time.sleep(60)  # 每分钟检查一次
                        wait_time += 60
                    
                    # 清理旧备份
                    self.cleanup_old_backups()
                    
            except Exception as e:
                logger.error(f"自动备份异常: {str(e)}")
    
    def get_backup_stats(self) -> Dict[str, Any]:
        """获取备份统计信息"""
        with self._backup_lock:
            total_backups = len(self._active_backups)
            completed_backups = len([
                b for b in self._active_backups.values()
                if b.status == BackupStatus.COMPLETED
            ])
            failed_backups = len([
                b for b in self._active_backups.values()
                if b.status == BackupStatus.FAILED
            ])
            running_backups = len([
                b for b in self._active_backups.values()
                if b.status == BackupStatus.RUNNING
            ])
            
            # 计算总备份大小
            total_size = sum([
                b.file_size or 0 for b in self._active_backups.values()
                if b.status == BackupStatus.COMPLETED and b.file_size
            ])
        
        return {
            'total_backups': total_backups,
            'completed_backups': completed_backups,
            'failed_backups': failed_backups,
            'running_backups': running_backups,
            'total_size_bytes': total_size,
            'total_size_mb': round(total_size / (1024 * 1024), 2),
            'backup_directory': str(self.backup_dir),
            'auto_backup_enabled': self.auto_backup_enabled,
            'retention_days': self.backup_retention_days,
            'max_backup_files': self.max_backup_files
        }
    
    def verify_backup_integrity(self, backup_id: str) -> Dict[str, Any]:
        """验证备份完整性"""
        backup_info = self.get_backup_info(backup_id)
        if not backup_info:
            return {'valid': False, 'error': f'备份 {backup_id} 不存在'}
        
        if not backup_info.file_path or not os.path.exists(backup_info.file_path):
            return {'valid': False, 'error': '备份文件不存在'}
        
        try:
            # 验证文件大小
            current_size = os.path.getsize(backup_info.file_path)
            if backup_info.file_size and current_size != backup_info.file_size:
                return {
                    'valid': False,
                    'error': f'文件大小不匹配: 期望 {backup_info.file_size}, 实际 {current_size}'
                }
            
            # 验证校验和
            if backup_info.checksum:
                current_checksum = self._calculate_checksum(backup_info.file_path)
                if current_checksum != backup_info.checksum:
                    return {
                        'valid': False,
                        'error': f'校验和不匹配: 期望 {backup_info.checksum}, 实际 {current_checksum}'
                    }
            
            # 尝试读取文件内容
            if backup_info.file_path.endswith('.gz'):
                with gzip.open(backup_info.file_path, 'rt', encoding='utf-8') as f:
                    # 读取前1000个字符验证格式
                    content = f.read(1000)
            else:
                with open(backup_info.file_path, 'r', encoding='utf-8') as f:
                    content = f.read(1000)
            
            # 简单验证SQL格式
            if not any(keyword in content.upper() for keyword in ['CREATE', 'INSERT', 'DROP']):
                return {'valid': False, 'error': '备份文件格式无效'}
            
            return {
                'valid': True,
                'file_size': current_size,
                'checksum': current_checksum if backup_info.checksum else None
            }
            
        except Exception as e:
            return {'valid': False, 'error': f'验证失败: {str(e)}'}
    
    def close(self):
        """关闭备份管理器"""
        self.stop_auto_backup()
        self._save_backup_history()
        logger.info("数据库备份管理器已关闭")


# 全局备份管理器实例
_global_backup_manager: Optional[DatabaseBackupManager] = None


def get_backup_manager() -> Optional[DatabaseBackupManager]:
    """获取全局备份管理器实例"""
    global _global_backup_manager
    
    if _global_backup_manager is None:
        db_manager = get_database_manager()
        if db_manager:
            try:
                _global_backup_manager = DatabaseBackupManager(db_manager)
                logger.info("全局备份管理器创建成功")
            except Exception as e:
                logger.error(f"创建备份管理器失败: {str(e)}")
                return None
        else:
            logger.warning("数据库管理器未启用，无法创建备份管理器")
    
    return _global_backup_manager


def reset_backup_manager():
    """重置全局备份管理器"""
    global _global_backup_manager
    if _global_backup_manager:
        _global_backup_manager.close()
    _global_backup_manager = None