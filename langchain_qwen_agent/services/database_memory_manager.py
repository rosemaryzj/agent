"""基于数据库的记忆管理器实现"""

import uuid
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from loguru import logger
from sqlalchemy.orm import Session
from sqlalchemy.exc import SQLAlchemyError

from langchain_qwen_agent.core.interfaces import BaseMemoryManager
from langchain_qwen_agent.models.memory import Memory, MemoryType
from langchain_qwen_agent.models.database import (
    DatabaseManager, MemoryModel, MemoryTypeEnum, SessionModel, get_database_manager
)
from langchain_qwen_agent.core.exceptions import MemoryException
from langchain_qwen_agent.services.vector_search_engine import VectorSearchEngine
from langchain_qwen_agent.services.memory_strategies import MemoryStrategyManager


class DatabaseMemoryManager(BaseMemoryManager):
    """基于数据库的记忆管理器"""
    
    def __init__(self, database_manager: Optional[DatabaseManager] = None, 
                 max_memories_per_session: int = 1000,
                 enable_vector_search: bool = True):
        """
        初始化数据库记忆管理器
        
        Args:
            database_manager: 数据库管理器实例
            max_memories_per_session: 每个会话的最大记忆数量
            enable_vector_search: 是否启用向量搜索
        """
        self.db_manager = database_manager or get_database_manager()
        if not self.db_manager:
            raise ValueError("数据库管理器未初始化")
        
        self.max_memories_per_session = max_memories_per_session
        self.enable_vector_search = enable_vector_search
        
        # 初始化向量搜索引擎
        if enable_vector_search:
            try:
                self.vector_engine = VectorSearchEngine()
                logger.info("向量搜索引擎初始化成功")
            except Exception as e:
                logger.warning(f"向量搜索引擎初始化失败，将使用文本匹配: {str(e)}")
                self.vector_engine = None
                self.enable_vector_search = False
        else:
            self.vector_engine = None
        
        # 初始化记忆策略管理器
        self.strategy_manager = MemoryStrategyManager(self.db_manager)
        
        logger.info(f"数据库记忆管理器初始化完成，每会话最大记忆数: {max_memories_per_session}, 向量搜索: {enable_vector_search}")
    
    async def store_memory(self, session_id: str, content: str, memory_type: str, 
                          importance_score: float = 0.5, metadata: Optional[Dict[str, Any]] = None) -> str:
        """
        存储记忆
        
        Args:
            session_id: 会话ID
            content: 记忆内容
            memory_type: 记忆类型
            importance_score: 重要性评分
            metadata: 元数据
            
        Returns:
            str: 记忆ID
        """
        with self.db_manager.get_session() as db:
            try:
                # 确保会话记录存在
                session = db.query(SessionModel).filter(
                    SessionModel.session_id == session_id
                ).first()
                
                if not session:
                    # 创建新会话记录
                    session = SessionModel(
                        session_id=session_id,
                        created_at=datetime.now(),
                        last_active=datetime.now(),
                        is_active=True
                    )
                    db.add(session)
                    db.flush()  # 确保会话记录被插入
                    logger.debug(f"创建新会话记录: {session_id}")
                else:
                    # 更新会话活跃时间
                    session.update_last_active()
                
                # 检查会话记忆数量限制
                memory_count = db.query(MemoryModel).filter(
                    MemoryModel.session_id == session_id,
                    MemoryModel.is_active == True
                ).count()
                
                if memory_count >= self.max_memories_per_session:
                    # 删除最旧的低重要性记忆
                    self._cleanup_old_memories(db, session_id)
                
                # 创建记忆ID
                memory_id = f"mem_{uuid.uuid4().hex[:16]}"
                
                # 生成嵌入向量
                embedding = None
                if self.enable_vector_search and self.vector_engine:
                    try:
                        embedding = await self.vector_engine.generate_embedding(content)
                    except Exception as e:
                        logger.warning(f"生成嵌入向量失败: {str(e)}")
                
                # 创建记忆记录
                db_memory = MemoryModel(
                    memory_id=memory_id,
                    session_id=session_id,
                    content=content,
                    memory_type=MemoryTypeEnum(memory_type),
                    importance_score=importance_score,
                    created_at=datetime.now(),
                    last_accessed=datetime.now(),
                    access_count=0,
                    embedding=embedding,
                    meta_data=metadata or {},
                    is_active=True
                )
                
                db.add(db_memory)
                db.commit()
                
                logger.debug(f"存储记忆成功: {memory_id} (会话: {session_id})")
                return memory_id
                
            except SQLAlchemyError as e:
                db.rollback()
                logger.error(f"存储记忆失败: {str(e)}")
                raise MemoryException(f"记忆存储失败: {str(e)}")
    
    async def retrieve_memory(self, session_id: str, query: str, 
                            memory_types: Optional[List[str]] = None,
                            max_results: int = 10,
                            min_relevance_score: float = 0.3) -> List[Memory]:
        """
        检索相关记忆
        
        Args:
            session_id: 会话ID
            query: 查询文本
            memory_types: 记忆类型过滤
            max_results: 最大结果数
            min_relevance_score: 最小相关性评分
            
        Returns:
            List[Memory]: 相关记忆列表
        """
        with self.db_manager.get_session() as db:
            try:
                # 构建查询
                db_query = db.query(MemoryModel).filter(
                    MemoryModel.session_id == session_id,
                    MemoryModel.is_active == True
                )
                
                # 按记忆类型过滤
                if memory_types:
                    type_enums = [MemoryTypeEnum(mt) for mt in memory_types]
                    db_query = db_query.filter(MemoryModel.memory_type.in_(type_enums))
                
                # 如果启用向量搜索，使用语义搜索
                if self.enable_vector_search and self.vector_engine:
                    # 获取所有候选记忆
                    all_memories = db_query.all()
                    
                    if all_memories:
                        # 转换为Memory对象进行向量搜索
                        memory_objects = []
                        for db_mem in all_memories:
                            memory = Memory(
                                memory_id=db_mem.memory_id,
                                session_id=db_mem.session_id,
                                content=db_mem.content,
                                memory_type=MemoryType(db_mem.memory_type.value),
                                importance_score=float(db_mem.importance_score),
                                created_at=db_mem.created_at,
                                last_accessed=db_mem.last_accessed,
                                access_count=db_mem.access_count,
                                embedding=db_mem.embedding,
                                metadata=db_mem.meta_data or {}
                            )
                            memory_objects.append(memory)
                        
                        # 使用向量搜索
                        similar_results = await self.vector_engine.search_similar_memories(
                            query, memory_objects, max_results, min_relevance_score
                        )
                        
                        # 获取对应的数据库记录
                        db_memories = []
                        for memory, similarity in similar_results:
                            db_mem = next(
                                (m for m in all_memories if m.memory_id == memory.memory_id), 
                                None
                            )
                            if db_mem:
                                db_memories.append(db_mem)
                    else:
                        db_memories = []
                else:
                    # 使用传统的文本匹配
                    query_lower = query.lower()
                    db_query = db_query.filter(
                        MemoryModel.content.ilike(f"%{query_lower}%")
                    )
                    
                    # 按重要性和最近访问时间排序
                    db_query = db_query.order_by(
                        MemoryModel.importance_score.desc(),
                        MemoryModel.last_accessed.desc()
                    ).limit(max_results)
                    
                    db_memories = db_query.all()
                
                # 转换为Memory对象
                memories = []
                for db_mem in db_memories:
                    # 更新访问记录
                    db_mem.access()
                    
                    memory = Memory(
                        memory_id=db_mem.memory_id,
                        session_id=db_mem.session_id,
                        content=db_mem.content,
                        memory_type=MemoryType(db_mem.memory_type.value),
                        importance_score=float(db_mem.importance_score),
                        created_at=db_mem.created_at,
                        last_accessed=db_mem.last_accessed,
                        access_count=db_mem.access_count,
                        embedding=db_mem.embedding,
                        metadata=db_mem.meta_data or {}
                    )
                    memories.append(memory)
                
                db.commit()
                
                logger.debug(f"检索到 {len(memories)} 条相关记忆 (会话: {session_id})")
                return memories
                
            except SQLAlchemyError as e:
                logger.error(f"检索记忆失败: {str(e)}")
                return []
    
    async def clear_session_memory(self, session_id: str) -> None:
        """
        清理指定会话的所有记忆
        
        Args:
            session_id: 会话ID
        """
        with self.db_manager.get_session() as db:
            try:
                count = db.query(MemoryModel).filter(
                    MemoryModel.session_id == session_id
                ).delete()
                
                db.commit()
                
                logger.info(f"清理会话 {session_id} 的所有记忆，删除 {count} 条")
                
            except SQLAlchemyError as e:
                db.rollback()
                logger.error(f"清理会话记忆失败: {str(e)}")
    
    async def apply_memory_strategies(self, strategy_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        应用记忆管理策略
        
        Args:
            strategy_names: 要执行的策略名称列表，如果为None则执行所有策略
        
        Returns:
            Dict[str, Any]: 策略执行结果
        """
        try:
            if strategy_names:
                # 执行指定策略
                results = {}
                for strategy_name in strategy_names:
                    result = await self.strategy_manager.execute_strategy(strategy_name)
                    results[strategy_name] = result
                
                # 汇总结果
                total_cleanup = sum(r.get("cleanup_count", 0) for r in results.values())
                total_promotion = sum(r.get("promotion_count", 0) for r in results.values())
                total_optimized = sum(r.get("optimized_count", 0) for r in results.values())
                
                return {
                    "success": True,
                    "executed_strategies": list(strategy_names),
                    "total_cleanup_count": total_cleanup,
                    "total_promotion_count": total_promotion,
                    "total_optimized_count": total_optimized,
                    "strategy_results": results
                }
            else:
                # 执行所有策略
                return await self.strategy_manager.execute_all_strategies()
                
        except Exception as e:
            logger.error(f"记忆管理策略执行失败: {str(e)}")
            return {"success": False, "error": str(e)}
    
    async def get_memory_health_report(self) -> Dict[str, Any]:
        """
        获取记忆系统健康报告
        
        Returns:
            Dict[str, Any]: 健康报告
        """
        try:
            with self.db_manager.get_session() as db:
                # 统计总记忆数
                total_memories = db.query(MemoryModel).filter(
                    MemoryModel.is_active == True
                ).count()
                
                # 统计活跃会话数
                active_sessions = db.query(MemoryModel.session_id).filter(
                    MemoryModel.is_active == True
                ).distinct().count()
                
                # 统计各类型记忆数量
                memory_types = {}
                for memory_type in MemoryTypeEnum:
                    count = db.query(MemoryModel).filter(
                        MemoryModel.memory_type == memory_type,
                        MemoryModel.is_active == True
                    ).count()
                    memory_types[memory_type.value] = count
                
                return {
                    "status": "healthy",
                    "type": "database",
                    "total_memories": total_memories,
                    "active_sessions": active_sessions,
                    "memory_types": memory_types,
                    "max_memories_per_session": self.max_memories_per_session,
                    "database_connected": True
                }
                
        except Exception as e:
            logger.error(f"获取记忆健康报告失败: {str(e)}")
            return {
                "status": "error",
                "type": "database",
                "error": str(e),
                "database_connected": False
            }
    
    async def optimize_memory_performance(self) -> Dict[str, Any]:
        """
        优化记忆性能
        
        Returns:
            Dict[str, Any]: 优化结果
        """
        try:
            optimization_results = {
                "success": True,
                "optimizations_performed": [],
                "performance_improvements": {}
            }
            
            # 执行记忆策略优化
            strategy_result = await self.apply_memory_strategies()
            if strategy_result.get("success"):
                optimization_results["optimizations_performed"].append("memory_strategies")
                optimization_results["performance_improvements"]["strategy_optimization"] = strategy_result
            
            # 清理过期记忆
            cleanup_count = await self._cleanup_expired_memories()
            if cleanup_count > 0:
                optimization_results["optimizations_performed"].append("expired_cleanup")
                optimization_results["performance_improvements"]["expired_cleanup_count"] = cleanup_count
            
            # 更新嵌入向量
            if self.enable_vector_search and self.vector_engine:
                embedding_result = await self._update_missing_embeddings()
                if embedding_result.get("updated_count", 0) > 0:
                    optimization_results["optimizations_performed"].append("embedding_update")
                    optimization_results["performance_improvements"]["embedding_update"] = embedding_result
            
            return optimization_results
            
        except Exception as e:
            logger.error(f"记忆性能优化失败: {str(e)}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def _cleanup_old_memories(self, db: Session, session_id: str, keep_count: int = 100) -> int:
        """
        清理旧的低重要性记忆
        
        Args:
            db: 数据库会话
            session_id: 会话ID
            keep_count: 保留的记忆数量
            
        Returns:
            int: 清理的记忆数量
        """
        try:
            # 获取需要删除的记忆（按重要性和创建时间排序，保留最重要的）
            memories_to_delete = db.query(MemoryModel).filter(
                MemoryModel.session_id == session_id,
                MemoryModel.is_active == True
            ).order_by(
                MemoryModel.importance_score.asc(),
                MemoryModel.created_at.asc()
            ).offset(keep_count).all()
            
            cleanup_count = 0
            for memory in memories_to_delete:
                memory.is_active = False  # 软删除
                cleanup_count += 1
            
            if cleanup_count > 0:
                logger.info(f"清理会话 {session_id} 的 {cleanup_count} 条旧记忆")
            
            return cleanup_count
            
        except SQLAlchemyError as e:
            db.rollback()
            logger.error(f"清理旧记忆失败: {str(e)}")
            return 0
    
    async def _cleanup_expired_memories(self, max_age_days: int = 30) -> int:
        """
        清理过期记忆
        
        Args:
            max_age_days: 最大保留天数
            
        Returns:
            int: 清理的记忆数量
        """
        with self.db_manager.get_session() as db:
            try:
                expire_time = datetime.now() - timedelta(days=max_age_days)
                
                count = db.query(MemoryModel).filter(
                    MemoryModel.created_at < expire_time,
                    MemoryModel.importance_score < 0.7  # 只删除低重要性的记忆
                ).delete()
                
                db.commit()
                
                if count > 0:
                    logger.info(f"清理了 {count} 条过期记忆")
                
                return count
                
            except SQLAlchemyError as e:
                db.rollback()
                logger.error(f"清理过期记忆失败: {str(e)}")
                return 0
    
    async def _update_missing_embeddings(self, batch_size: int = 50) -> Dict[str, Any]:
        """
        更新缺失的嵌入向量
        
        Args:
            batch_size: 批处理大小
            
        Returns:
            Dict[str, Any]: 更新结果
        """
        if not self.enable_vector_search or not self.vector_engine:
            return {"error": "向量搜索未启用"}
        
        with self.db_manager.get_session() as db:
            try:
                # 查询没有嵌入向量的记忆
                query = db.query(MemoryModel).filter(
                    MemoryModel.is_active == True,
                    MemoryModel.embedding.is_(None)
                )
                
                updated_count = 0
                total_count = query.count()
                
                for offset in range(0, total_count, batch_size):
                    batch_memories = query.offset(offset).limit(batch_size).all()
                    
                    if not batch_memories:
                        break
                    
                    # 批量生成嵌入向量
                    texts = [mem.content for mem in batch_memories]
                    embeddings = await self.vector_engine.generate_embeddings_batch(texts)
                    
                    # 更新数据库记录
                    for memory, embedding in zip(batch_memories, embeddings):
                        if embedding:
                            memory.embedding = embedding
                            updated_count += 1
                    
                    db.commit()
                    logger.info(f"已更新 {updated_count}/{total_count} 个记忆的嵌入向量")
                
                return {
                    "success": True,
                    "updated_count": updated_count,
                    "total_count": total_count
                }
                
            except Exception as e:
                db.rollback()
                logger.error(f"更新记忆嵌入向量失败: {str(e)}")
                return {"error": str(e)}