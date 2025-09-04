#!/usr/bin/env python3
"""检查数据库中的数据"""

import sys
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from loguru import logger
from langchain_qwen_agent.core.config_manager import get_config_manager
from langchain_qwen_agent.models.database import get_database_manager, SessionModel, MemoryModel

def check_database_data():
    """
    检查数据库中的数据
    """
    try:
        # 获取配置管理器
        config_manager = get_config_manager()
        
        # 检查数据库配置
        if not config_manager.is_database_enabled():
            logger.error("数据库未启用")
            return
        
        # 获取数据库管理器
        db_manager = get_database_manager()
        if not db_manager:
            logger.error("无法创建数据库管理器")
            return
        
        with db_manager.get_session() as db:
            # 检查会话表
            session_count = db.query(SessionModel).count()
            logger.info(f"会话表中的记录数: {session_count}")
            
            if session_count > 0:
                sessions = db.query(SessionModel).limit(5).all()
                for session in sessions:
                    logger.info(f"会话ID: {session.session_id}, 创建时间: {session.created_at}")
            
            # 检查记忆表
            memory_count = db.query(MemoryModel).count()
            logger.info(f"记忆表中的记录数: {memory_count}")
            
            if memory_count > 0:
                memories = db.query(MemoryModel).limit(5).all()
                for memory in memories:
                    logger.info(f"记忆ID: {memory.id}, 会话ID: {memory.session_id}, 类型: {memory.memory_type}, 内容: {memory.content[:100]}...")
            
            if session_count == 0 and memory_count == 0:
                logger.warning("数据库中没有任何数据！")
            else:
                logger.info(f"数据库中共有 {session_count} 个会话和 {memory_count} 条记忆")
                
    except Exception as e:
        logger.error(f"检查数据库数据失败: {str(e)}")

if __name__ == '__main__':
    check_database_data()