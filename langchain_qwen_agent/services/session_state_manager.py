"""会话状态管理器实现"""

import asyncio
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Set
from loguru import logger
from sqlalchemy.orm import Session
from sqlalchemy.exc import SQLAlchemyError
from enum import Enum

from langchain_qwen_agent.models.database import (
    DatabaseManager, SessionModel, get_database_manager
)


class SessionStatus(str, Enum):
    """会话状态枚举"""
    ACTIVE = "active"
    INACTIVE = "inactive"
    EXPIRED = "expired"
    SUSPENDED = "suspended"
    ARCHIVED = "archived"


class SessionStateManager:
    """会话状态管理器"""
    
    def __init__(self, database_manager: Optional[DatabaseManager] = None,
                 cleanup_interval: int = 300, session_timeout: int = 3600):
        """
        初始化会话状态管理器
        
        Args:
            database_manager: 数据库管理器实例
            cleanup_interval: 清理任务间隔(秒)，默认5分钟
            session_timeout: 会话超时时间(秒)，默认1小时
        """
        self.db_manager = database_manager or get_database_manager()
        if not self.db_manager:
            raise ValueError("数据库管理器未初始化")
        
        self.cleanup_interval = cleanup_interval
        self.session_timeout = session_timeout
        self._cleanup_task: Optional[asyncio.Task] = None
        self._running = False
        
        # 会话状态缓存
        self._session_cache: Dict[str, Dict[str, Any]] = {}
        self._cache_ttl = 60  # 缓存TTL为60秒
        
        logger.info(f"会话状态管理器初始化完成，清理间隔: {cleanup_interval}秒，超时时间: {session_timeout}秒")
    
    async def start(self):
        """启动状态管理器"""
        if self._running:
            return
        
        self._running = True
        self._cleanup_task = asyncio.create_task(self._cleanup_loop())
        logger.info("会话状态管理器已启动")
    
    async def stop(self):
        """停止状态管理器"""
        self._running = False
        if self._cleanup_task:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
        
        logger.info("会话状态管理器已停止")
    
    async def _cleanup_loop(self):
        """清理任务循环"""
        while self._running:
            try:
                await asyncio.sleep(self.cleanup_interval)
                await self.cleanup_expired_sessions()
                await self.cleanup_cache()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"清理任务异常: {str(e)}")
    
    def track_session_activity(self, session_id: str, activity_data: Dict[str, Any] = None) -> bool:
        """
        跟踪会话活动
        
        Args:
            session_id: 会话ID
            activity_data: 活动数据
            
        Returns:
            bool: 是否成功跟踪
        """
        with self.db_manager.get_session() as db:
            try:
                db_session = db.query(SessionModel).filter(
                    SessionModel.session_id == session_id
                ).first()
                
                if not db_session:
                    logger.warning(f"会话不存在，无法跟踪活动: {session_id}")
                    return False
                
                # 更新最后活跃时间
                db_session.last_active = datetime.now()
                
                # 更新活动数据到上下文
                if activity_data:
                    context = db_session.context or {}
                    activity_log = context.get('activity_log', [])
                    
                    # 添加新的活动记录
                    activity_record = {
                        'timestamp': datetime.now().isoformat(),
                        'data': activity_data
                    }
                    activity_log.append(activity_record)
                    
                    # 保持最近50条活动记录
                    if len(activity_log) > 50:
                        activity_log = activity_log[-50:]
                    
                    context['activity_log'] = activity_log
                    context['last_activity'] = activity_record
                    db_session.context = context
                
                db.commit()
                
                # 更新缓存
                self._update_session_cache(session_id, {
                    'last_active': db_session.last_active,
                    'status': SessionStatus.ACTIVE
                })
                
                return True
                
            except SQLAlchemyError as e:
                db.rollback()
                logger.error(f"跟踪会话活动失败: {str(e)}")
                return False
    
    def get_session_status(self, session_id: str) -> SessionStatus:
        """
        获取会话状态
        
        Args:
            session_id: 会话ID
            
        Returns:
            SessionStatus: 会话状态
        """
        # 先检查缓存
        cached_info = self._get_cached_session_info(session_id)
        if cached_info:
            return cached_info.get('status', SessionStatus.INACTIVE)
        
        with self.db_manager.get_session() as db:
            try:
                db_session = db.query(SessionModel).filter(
                    SessionModel.session_id == session_id
                ).first()
                
                if not db_session:
                    return SessionStatus.INACTIVE
                
                # 判断会话状态
                status = self._determine_session_status(db_session)
                
                # 更新缓存
                self._update_session_cache(session_id, {
                    'status': status,
                    'last_active': db_session.last_active,
                    'is_active': db_session.is_active
                })
                
                return status
                
            except SQLAlchemyError as e:
                logger.error(f"获取会话状态失败: {str(e)}")
                return SessionStatus.INACTIVE
    
    def update_session_status(self, session_id: str, status: SessionStatus, 
                            reason: str = None) -> bool:
        """
        更新会话状态
        
        Args:
            session_id: 会话ID
            status: 新状态
            reason: 状态变更原因
            
        Returns:
            bool: 是否更新成功
        """
        with self.db_manager.get_session() as db:
            try:
                db_session = db.query(SessionModel).filter(
                    SessionModel.session_id == session_id
                ).first()
                
                if not db_session:
                    logger.warning(f"会话不存在，无法更新状态: {session_id}")
                    return False
                
                old_status = self._determine_session_status(db_session)
                
                # 更新状态
                if status == SessionStatus.ACTIVE:
                    db_session.is_active = True
                    db_session.last_active = datetime.now()
                elif status in [SessionStatus.INACTIVE, SessionStatus.EXPIRED, 
                              SessionStatus.SUSPENDED, SessionStatus.ARCHIVED]:
                    db_session.is_active = False
                
                # 记录状态变更
                context = db_session.context or {}
                status_history = context.get('status_history', [])
                
                status_change = {
                    'timestamp': datetime.now().isoformat(),
                    'old_status': old_status.value,
                    'new_status': status.value,
                    'reason': reason
                }
                status_history.append(status_change)
                
                # 保持最近20条状态变更记录
                if len(status_history) > 20:
                    status_history = status_history[-20:]
                
                context['status_history'] = status_history
                context['current_status'] = status.value
                db_session.context = context
                
                db.commit()
                
                # 更新缓存
                self._update_session_cache(session_id, {
                    'status': status,
                    'last_active': db_session.last_active,
                    'is_active': db_session.is_active
                })
                
                logger.info(f"会话状态更新: {session_id} {old_status.value} -> {status.value}")
                return True
                
            except SQLAlchemyError as e:
                db.rollback()
                logger.error(f"更新会话状态失败: {str(e)}")
                return False
    
    async def cleanup_expired_sessions(self) -> int:
        """
        清理过期会话
        
        Returns:
            int: 清理的会话数量
        """
        with self.db_manager.get_session() as db:
            try:
                expire_time = datetime.now() - timedelta(seconds=self.session_timeout)
                
                # 查找过期的活跃会话
                expired_sessions = db.query(SessionModel).filter(
                    SessionModel.is_active == True,
                    SessionModel.last_active < expire_time
                ).all()
                
                count = 0
                for session in expired_sessions:
                    # 更新为非活跃状态
                    session.is_active = False
                    
                    # 记录过期原因
                    context = session.context or {}
                    context['expired_at'] = datetime.now().isoformat()
                    context['expire_reason'] = 'timeout'
                    session.context = context
                    
                    count += 1
                
                db.commit()
                
                if count > 0:
                    logger.info(f"清理了 {count} 个过期会话")
                
                return count
                
            except SQLAlchemyError as e:
                db.rollback()
                logger.error(f"清理过期会话失败: {str(e)}")
                return 0
    
    def get_active_sessions(self, user_id: str = None, limit: int = None) -> List[Dict[str, Any]]:
        """
        获取活跃会话列表
        
        Args:
            user_id: 用户ID，如果指定则只返回该用户的会话
            limit: 限制返回数量
            
        Returns:
            List[Dict[str, Any]]: 活跃会话列表
        """
        with self.db_manager.get_session() as db:
            try:
                query = db.query(SessionModel).filter(
                    SessionModel.is_active == True
                )
                
                if user_id:
                    query = query.filter(SessionModel.user_id == user_id)
                
                query = query.order_by(SessionModel.last_active.desc())
                
                if limit:
                    query = query.limit(limit)
                
                sessions = query.all()
                
                result = []
                for session in sessions:
                    status = self._determine_session_status(session)
                    result.append({
                        'session_id': session.session_id,
                        'user_id': session.user_id,
                        'status': status.value,
                        'created_at': session.created_at.isoformat(),
                        'last_active': session.last_active.isoformat(),
                        'context': session.context or {}
                    })
                
                return result
                
            except SQLAlchemyError as e:
                logger.error(f"获取活跃会话失败: {str(e)}")
                return []
    
    def get_session_statistics(self) -> Dict[str, Any]:
        """
        获取会话统计信息
        
        Returns:
            Dict[str, Any]: 统计信息
        """
        with self.db_manager.get_session() as db:
            try:
                # 总会话数
                total_sessions = db.query(SessionModel).count()
                
                # 活跃会话数
                active_sessions = db.query(SessionModel).filter(
                    SessionModel.is_active == True
                ).count()
                
                # 今日创建的会话数
                today = datetime.now().date()
                today_sessions = db.query(SessionModel).filter(
                    SessionModel.created_at >= today
                ).count()
                
                # 过期会话数
                expire_time = datetime.now() - timedelta(seconds=self.session_timeout)
                expired_sessions = db.query(SessionModel).filter(
                    SessionModel.is_active == True,
                    SessionModel.last_active < expire_time
                ).count()
                
                return {
                    'total_sessions': total_sessions,
                    'active_sessions': active_sessions,
                    'today_sessions': today_sessions,
                    'expired_sessions': expired_sessions,
                    'cache_size': len(self._session_cache),
                    'session_timeout': self.session_timeout,
                    'cleanup_interval': self.cleanup_interval
                }
                
            except SQLAlchemyError as e:
                logger.error(f"获取会话统计失败: {str(e)}")
                return {}
    
    def _determine_session_status(self, db_session: SessionModel) -> SessionStatus:
        """确定会话状态"""
        if not db_session.is_active:
            return SessionStatus.INACTIVE
        
        # 检查是否过期
        if self.session_timeout > 0:
            age_seconds = (datetime.now() - db_session.last_active).total_seconds()
            if age_seconds > self.session_timeout:
                return SessionStatus.EXPIRED
        
        return SessionStatus.ACTIVE
    
    def _update_session_cache(self, session_id: str, data: Dict[str, Any]):
        """更新会话缓存"""
        self._session_cache[session_id] = {
            **data,
            'cached_at': datetime.now()
        }
    
    def _get_cached_session_info(self, session_id: str) -> Optional[Dict[str, Any]]:
        """获取缓存的会话信息"""
        cached_data = self._session_cache.get(session_id)
        if not cached_data:
            return None
        
        # 检查缓存是否过期
        cached_at = cached_data.get('cached_at')
        if cached_at and (datetime.now() - cached_at).total_seconds() > self._cache_ttl:
            del self._session_cache[session_id]
            return None
        
        return cached_data
    
    async def cleanup_cache(self):
        """清理过期缓存"""
        expired_keys = []
        current_time = datetime.now()
        
        for session_id, cached_data in self._session_cache.items():
            cached_at = cached_data.get('cached_at')
            if cached_at and (current_time - cached_at).total_seconds() > self._cache_ttl:
                expired_keys.append(session_id)
        
        for key in expired_keys:
            del self._session_cache[key]
        
        if expired_keys:
            logger.debug(f"清理了 {len(expired_keys)} 个过期缓存项")


# 全局会话状态管理器实例
_global_session_state_manager: Optional[SessionStateManager] = None


def get_session_state_manager() -> Optional[SessionStateManager]:
    """
    获取全局会话状态管理器实例
    
    Returns:
        SessionStateManager: 会话状态管理器实例
    """
    global _global_session_state_manager
    
    if _global_session_state_manager is None:
        try:
            _global_session_state_manager = SessionStateManager()
        except Exception as e:
            logger.error(f"初始化会话状态管理器失败: {str(e)}")
            return None
    
    return _global_session_state_manager


def reset_session_state_manager():
    """重置全局会话状态管理器实例"""
    global _global_session_state_manager
    if _global_session_state_manager:
        asyncio.create_task(_global_session_state_manager.stop())
    _global_session_state_manager = None