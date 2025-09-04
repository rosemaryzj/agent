"""记忆管理策略实现"""

import asyncio
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from loguru import logger
from sqlalchemy.orm import Session
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy import func, and_, or_

from langchain_qwen_agent.models.database import (
    DatabaseManager, MemoryModel, MemoryTypeEnum, SessionModel
)
from langchain_qwen_agent.models.memory import Memory, MemoryType


class MemoryStrategy:
    """记忆策略基类"""
    
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
    
    async def execute(self, db: Session, **kwargs) -> Dict[str, Any]:
        """执行策略"""
        raise NotImplementedError
    
    def should_execute(self, **kwargs) -> bool:
        """判断是否应该执行策略"""
        return True


class AutoCleanupStrategy(MemoryStrategy):
    """自动清理过期记忆策略"""
    
    def __init__(self, max_age_days: int = 30, min_importance_threshold: float = 0.3):
        super().__init__(
            name="auto_cleanup",
            description="自动清理过期的低重要性记忆"
        )
        self.max_age_days = max_age_days
        self.min_importance_threshold = min_importance_threshold
    
    async def execute(self, db: Session, **kwargs) -> Dict[str, Any]:
        """执行自动清理策略"""
        try:
            expire_time = datetime.now() - timedelta(days=self.max_age_days)
            
            # 查找需要清理的记忆
            memories_to_cleanup = db.query(MemoryModel).filter(
                and_(
                    MemoryModel.created_at < expire_time,
                    MemoryModel.importance_score < self.min_importance_threshold,
                    MemoryModel.is_active == True
                )
            ).all()
            
            cleanup_count = 0
            freed_space = 0
            
            for memory in memories_to_cleanup:
                # 计算释放的空间（估算）
                freed_space += len(memory.content)
                
                # 软删除记忆
                memory.is_active = False
                cleanup_count += 1
            
            if cleanup_count > 0:
                db.commit()
                logger.info(f"自动清理策略执行完成，清理了 {cleanup_count} 条过期记忆")
            
            return {
                "success": True,
                "cleanup_count": cleanup_count,
                "freed_space_bytes": freed_space,
                "freed_space_mb": round(freed_space / (1024 * 1024), 2),
                "criteria": {
                    "max_age_days": self.max_age_days,
                    "min_importance_threshold": self.min_importance_threshold
                }
            }
            
        except Exception as e:  # Catch all exceptions, not just SQLAlchemyError
            db.rollback()
            logger.error(f"自动清理策略执行失败: {str(e)}")
            return {"success": False, "error": str(e)}


class MemoryPromotionStrategy(MemoryStrategy):
    """记忆提升策略：短期记忆到长期记忆的自动提升"""
    
    def __init__(self, 
                 min_access_count: int = 3,
                 min_importance_score: float = 0.7,
                 min_age_hours: int = 24):
        super().__init__(
            name="memory_promotion",
            description="将符合条件的短期记忆提升为长期记忆"
        )
        self.min_access_count = min_access_count
        self.min_importance_score = min_importance_score
        self.min_age_hours = min_age_hours
    
    async def execute(self, db: Session, **kwargs) -> Dict[str, Any]:
        """执行记忆提升策略"""
        try:
            min_age_time = datetime.now() - timedelta(hours=self.min_age_hours)
            
            # 查找符合提升条件的短期记忆
            promotion_candidates = db.query(MemoryModel).filter(
                and_(
                    MemoryModel.memory_type == MemoryTypeEnum.SHORT_TERM,
                    MemoryModel.access_count >= self.min_access_count,
                    MemoryModel.importance_score >= self.min_importance_score,
                    MemoryModel.created_at <= min_age_time,
                    MemoryModel.is_active == True
                )
            ).all()
            
            promotion_count = 0
            
            for memory in promotion_candidates:
                # 提升为长期记忆
                memory.memory_type = MemoryTypeEnum.LONG_TERM
                
                # 稍微提升重要性评分
                new_score = min(1.0, float(memory.importance_score) + 0.1)
                memory.importance_score = new_score
                
                promotion_count += 1
                
                logger.debug(f"记忆 {memory.memory_id} 从短期记忆提升为长期记忆")
            
            if promotion_count > 0:
                db.commit()
                logger.info(f"记忆提升策略执行完成，提升了 {promotion_count} 条记忆")
            
            return {
                "success": True,
                "promotion_count": promotion_count,
                "criteria": {
                    "min_access_count": self.min_access_count,
                    "min_importance_score": self.min_importance_score,
                    "min_age_hours": self.min_age_hours
                }
            }
            
        except SQLAlchemyError as e:
            db.rollback()
            logger.error(f"记忆提升策略执行失败: {str(e)}")
            return {"success": False, "error": str(e)}


class ImportanceOptimizationStrategy(MemoryStrategy):
    """基于重要性和访问频率的记忆优化策略"""
    
    def __init__(self, 
                 access_weight: float = 0.3,
                 recency_weight: float = 0.2,
                 frequency_weight: float = 0.5):
        super().__init__(
            name="importance_optimization",
            description="基于访问频率和时间衰减优化记忆重要性评分"
        )
        self.access_weight = access_weight
        self.recency_weight = recency_weight
        self.frequency_weight = frequency_weight
    
    async def execute(self, db: Session, **kwargs) -> Dict[str, Any]:
        """执行重要性优化策略"""
        try:
            # 获取所有活跃记忆
            active_memories = db.query(MemoryModel).filter(
                MemoryModel.is_active == True
            ).all()
            
            if not active_memories:
                return {"success": True, "optimized_count": 0}
            
            optimized_count = 0
            now = datetime.now()
            
            # 计算全局统计信息用于归一化
            max_access_count = max(memory.access_count for memory in active_memories)
            
            for memory in active_memories:
                # 计算时间衰减因子（越新的记忆衰减越小）
                age_hours = (now - memory.created_at).total_seconds() / 3600
                recency_factor = max(0.1, 1.0 / (1.0 + age_hours / 168))  # 以周为单位衰减
                
                # 计算访问频率因子
                if max_access_count > 0:
                    frequency_factor = memory.access_count / max_access_count
                else:
                    frequency_factor = 0.0
                
                # 计算最近访问因子
                last_access_hours = (now - memory.last_accessed).total_seconds() / 3600
                access_recency_factor = max(0.1, 1.0 / (1.0 + last_access_hours / 24))  # 以天为单位衰减
                
                # 计算新的重要性评分
                old_score = float(memory.importance_score)
                new_score = (
                    old_score * 0.4 +  # 保留40%的原始评分
                    recency_factor * self.recency_weight +
                    frequency_factor * self.frequency_weight +
                    access_recency_factor * self.access_weight
                )
                
                # 确保评分在有效范围内
                new_score = max(0.0, min(1.0, new_score))
                
                # 只有当评分变化超过阈值时才更新
                if abs(new_score - old_score) > 0.05:
                    memory.importance_score = new_score
                    optimized_count += 1
                    
                    logger.debug(f"记忆 {memory.memory_id} 重要性评分从 {old_score:.3f} 更新为 {new_score:.3f}")
            
            if optimized_count > 0:
                db.commit()
                logger.info(f"重要性优化策略执行完成，优化了 {optimized_count} 条记忆的评分")
            
            return {
                "success": True,
                "optimized_count": optimized_count,
                "total_memories": len(active_memories),
                "weights": {
                    "access_weight": self.access_weight,
                    "recency_weight": self.recency_weight,
                    "frequency_weight": self.frequency_weight
                }
            }
            
        except SQLAlchemyError as e:
            db.rollback()
            logger.error(f"重要性优化策略执行失败: {str(e)}")
            return {"success": False, "error": str(e)}


class CapacityManagementStrategy(MemoryStrategy):
    """容量管理策略：控制每个会话的记忆数量"""
    
    def __init__(self, max_memories_per_session: int = 1000, cleanup_ratio: float = 0.2):
        super().__init__(
            name="capacity_management",
            description="管理每个会话的记忆容量，防止记忆过载"
        )
        self.max_memories_per_session = max_memories_per_session
        self.cleanup_ratio = cleanup_ratio  # 清理比例
    
    async def execute(self, db: Session, **kwargs) -> Dict[str, Any]:
        """执行容量管理策略"""
        try:
            # 获取所有活跃会话
            active_sessions = db.query(SessionModel).filter(
                SessionModel.is_active == True
            ).all()
            
            total_cleanup_count = 0
            processed_sessions = 0
            
            for session in active_sessions:
                # 统计该会话的记忆数量
                memory_count = db.query(MemoryModel).filter(
                    and_(
                        MemoryModel.session_id == session.session_id,
                        MemoryModel.is_active == True
                    )
                ).count()
                
                if memory_count > self.max_memories_per_session:
                    # 计算需要清理的数量
                    cleanup_count = int(memory_count * self.cleanup_ratio)
                    
                    # 获取最不重要的记忆进行清理
                    memories_to_cleanup = db.query(MemoryModel).filter(
                        and_(
                            MemoryModel.session_id == session.session_id,
                            MemoryModel.is_active == True
                        )
                    ).order_by(
                        MemoryModel.importance_score.asc(),
                        MemoryModel.last_accessed.asc()
                    ).limit(cleanup_count).all()
                    
                    # 执行清理
                    for memory in memories_to_cleanup:
                        memory.is_active = False
                        total_cleanup_count += 1
                    
                    processed_sessions += 1
                    logger.info(f"会话 {session.session_id} 清理了 {len(memories_to_cleanup)} 条记忆")
            
            if total_cleanup_count > 0:
                db.commit()
                logger.info(f"容量管理策略执行完成，处理了 {processed_sessions} 个会话，清理了 {total_cleanup_count} 条记忆")
            
            return {
                "success": True,
                "processed_sessions": processed_sessions,
                "cleanup_count": total_cleanup_count,
                "max_memories_per_session": self.max_memories_per_session,
                "cleanup_ratio": self.cleanup_ratio
            }
            
        except SQLAlchemyError as e:
            db.rollback()
            logger.error(f"容量管理策略执行失败: {str(e)}")
            return {"success": False, "error": str(e)}


class MemoryStrategyManager:
    """记忆策略管理器"""
    
    def __init__(self, database_manager: DatabaseManager):
        self.db_manager = database_manager
        self.strategies: Dict[str, MemoryStrategy] = {}
        self._register_default_strategies()
    
    def _register_default_strategies(self):
        """注册默认策略"""
        # 自动清理策略
        self.register_strategy(AutoCleanupStrategy(
            max_age_days=30,
            min_importance_threshold=0.3
        ))
        
        # 记忆提升策略
        self.register_strategy(MemoryPromotionStrategy(
            min_access_count=3,
            min_importance_score=0.7,
            min_age_hours=24
        ))
        
        # 重要性优化策略
        self.register_strategy(ImportanceOptimizationStrategy(
            access_weight=0.3,
            recency_weight=0.2,
            frequency_weight=0.5
        ))
        
        # 容量管理策略
        self.register_strategy(CapacityManagementStrategy(
            max_memories_per_session=1000,
            cleanup_ratio=0.2
        ))
    
    def register_strategy(self, strategy: MemoryStrategy):
        """注册策略"""
        self.strategies[strategy.name] = strategy
        logger.debug(f"注册记忆策略: {strategy.name}")
    
    def unregister_strategy(self, strategy_name: str):
        """注销策略"""
        if strategy_name in self.strategies:
            del self.strategies[strategy_name]
            logger.debug(f"注销记忆策略: {strategy_name}")
    
    async def execute_strategy(self, strategy_name: str, **kwargs) -> Dict[str, Any]:
        """执行指定策略"""
        if strategy_name not in self.strategies:
            return {"success": False, "error": f"策略 {strategy_name} 不存在"}
        
        strategy = self.strategies[strategy_name]
        
        if not strategy.should_execute(**kwargs):
            return {"success": True, "skipped": True, "reason": "策略条件不满足"}
        
        with self.db_manager.get_session() as db:
            try:
                result = await strategy.execute(db, **kwargs)
                result["strategy_name"] = strategy_name
                result["strategy_description"] = strategy.description
                return result
            except Exception as e:
                logger.error(f"执行策略 {strategy_name} 时发生错误: {str(e)}")
                return {"success": False, "error": str(e)}
    
    async def execute_all_strategies(self, **kwargs) -> Dict[str, Any]:
        """执行所有策略"""
        results = {}
        total_cleanup_count = 0
        total_promotion_count = 0
        total_optimized_count = 0
        
        for strategy_name in self.strategies:
            try:
                result = await self.execute_strategy(strategy_name, **kwargs)
                results[strategy_name] = result
                
                # 累计统计
                if result.get("success"):
                    total_cleanup_count += result.get("cleanup_count", 0)
                    total_promotion_count += result.get("promotion_count", 0)
                    total_optimized_count += result.get("optimized_count", 0)
                
            except Exception as e:
                logger.error(f"执行策略 {strategy_name} 时发生错误: {str(e)}")
                results[strategy_name] = {"success": False, "error": str(e)}
        
        # 汇总结果
        summary = {
            "success": True,
            "executed_strategies": len(results),
            "total_cleanup_count": total_cleanup_count,
            "total_promotion_count": total_promotion_count,
            "total_optimized_count": total_optimized_count,
            "strategy_results": results
        }
        
        logger.info(f"记忆策略批量执行完成: 清理 {total_cleanup_count} 条，提升 {total_promotion_count} 条，优化 {total_optimized_count} 条")
        
        return summary
    
    async def get_strategy_recommendations(self, session_id: Optional[str] = None) -> Dict[str, Any]:
        """获取策略执行建议"""
        with self.db_manager.get_session() as db:
            try:
                recommendations = {}
                
                # 分析记忆状态
                base_query = db.query(MemoryModel).filter(MemoryModel.is_active == True)
                if session_id:
                    base_query = base_query.filter(MemoryModel.session_id == session_id)
                
                total_memories = base_query.count()
                
                if total_memories == 0:
                    return {"recommendations": [], "analysis": "没有活跃记忆"}
                
                # 分析过期记忆
                expire_time = datetime.now() - timedelta(days=30)
                expired_count = base_query.filter(
                    and_(
                        MemoryModel.created_at < expire_time,
                        MemoryModel.importance_score < 0.3
                    )
                ).count()
                
                if expired_count > 0:
                    recommendations["auto_cleanup"] = {
                        "priority": "high" if expired_count > 100 else "medium",
                        "reason": f"发现 {expired_count} 条过期低重要性记忆",
                        "expected_cleanup": expired_count
                    }
                
                # 分析短期记忆提升候选
                promotion_candidates = base_query.filter(
                    and_(
                        MemoryModel.memory_type == MemoryTypeEnum.SHORT_TERM,
                        MemoryModel.access_count >= 3,
                        MemoryModel.importance_score >= 0.7
                    )
                ).count()
                
                if promotion_candidates > 0:
                    recommendations["memory_promotion"] = {
                        "priority": "medium",
                        "reason": f"发现 {promotion_candidates} 条符合提升条件的短期记忆",
                        "expected_promotion": promotion_candidates
                    }
                
                # 分析容量状况
                if session_id:
                    session_memory_count = base_query.count()
                    if session_memory_count > 800:  # 接近1000的限制
                        recommendations["capacity_management"] = {
                            "priority": "high",
                            "reason": f"会话记忆数量 ({session_memory_count}) 接近限制",
                            "expected_cleanup": int(session_memory_count * 0.2)
                        }
                
                # 分析重要性分布
                avg_importance = db.query(func.avg(MemoryModel.importance_score)).filter(
                    MemoryModel.is_active == True
                ).scalar() or 0.0
                
                if avg_importance < 0.5:
                    recommendations["importance_optimization"] = {
                        "priority": "low",
                        "reason": f"平均重要性评分较低 ({avg_importance:.3f})",
                        "expected_optimization": total_memories
                    }
                
                return {
                    "recommendations": recommendations,
                    "analysis": {
                        "total_memories": total_memories,
                        "expired_memories": expired_count,
                        "promotion_candidates": promotion_candidates,
                        "average_importance": round(avg_importance, 3)
                    }
                }
                
            except SQLAlchemyError as e:
                logger.error(f"获取策略建议失败: {str(e)}")
                return {"error": str(e)}
    
    def get_strategy_info(self) -> Dict[str, Any]:
        """获取策略信息"""
        return {
            "registered_strategies": {
                name: {
                    "name": strategy.name,
                    "description": strategy.description
                }
                for name, strategy in self.strategies.items()
            },
            "total_strategies": len(self.strategies)
        }