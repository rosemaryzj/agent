#!/usr/bin/env python3
"""数据库初始化脚本"""

import sys
import os
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from loguru import logger
from langchain_qwen_agent.core.config_manager import get_config_manager
from langchain_qwen_agent.models.database import get_database_manager, DatabaseManager


def init_database():
    """
    初始化数据库
    """
    try:
        logger.info("开始初始化数据库...")
        
        # 获取配置管理器
        config_manager = get_config_manager()
        
        # 检查数据库配置
        if not config_manager.is_database_enabled():
            logger.error("数据库未启用，请检查配置文件中的 database_config.type 设置")
            return False
        
        # 获取数据库管理器
        db_manager = get_database_manager()
        if not db_manager:
            logger.error("无法创建数据库管理器")
            return False
        
        # 初始化数据库表
        db_manager.initialize()
        
        logger.info("数据库初始化完成！")
        return True
        
    except Exception as e:
        logger.error(f"数据库初始化失败: {str(e)}")
        return False


def test_database_connection():
    """
    测试数据库连接
    """
    try:
        logger.info("测试数据库连接...")
        
        db_manager = get_database_manager()
        if not db_manager:
            logger.error("无法获取数据库管理器")
            return False
        
        # 测试连接
        with db_manager.get_session() as session:
            # 执行简单查询测试连接
            from sqlalchemy import text
            result = session.execute(text("SELECT 1 as test"))
            test_value = result.scalar()
            
            if test_value == 1:
                logger.info("数据库连接测试成功！")
                return True
            else:
                logger.error("数据库连接测试失败")
                return False
                
    except Exception as e:
        logger.error(f"数据库连接测试失败: {str(e)}")
        return False


def show_database_info():
    """
    显示数据库信息
    """
    try:
        config_manager = get_config_manager()
        
        print("\n=== 数据库配置信息 ===")
        print(f"数据库类型: {config_manager.get('database_config.type', 'memory')}")
        
        if config_manager.is_database_enabled():
            mysql_config = config_manager.get('database_config.mysql', {})
            print(f"主机: {mysql_config.get('host', 'localhost')}")
            print(f"端口: {mysql_config.get('port', 3306)}")
            print(f"用户名: {mysql_config.get('username', 'root')}")
            print(f"数据库: {mysql_config.get('database', 'chain')}")
            print(f"字符集: {mysql_config.get('charset', 'utf8mb4')}")
            print(f"连接池大小: {mysql_config.get('pool_size', 10)}")
        else:
            print("使用内存存储")
        
        print("========================\n")
        
    except Exception as e:
        logger.error(f"显示数据库信息失败: {str(e)}")


def main():
    """
    主函数
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='数据库初始化脚本')
    parser.add_argument('--init', action='store_true', help='初始化数据库表')
    parser.add_argument('--test', action='store_true', help='测试数据库连接')
    parser.add_argument('--info', action='store_true', help='显示数据库配置信息')
    parser.add_argument('--all', action='store_true', help='执行所有操作')
    
    args = parser.parse_args()
    
    if not any([args.init, args.test, args.info, args.all]):
        parser.print_help()
        return
    
    success = True
    
    if args.info or args.all:
        show_database_info()
    
    if args.test or args.all:
        if not test_database_connection():
            success = False
    
    if args.init or args.all:
        if not init_database():
            success = False
    
    if success:
        logger.info("所有操作完成成功！")
        sys.exit(0)
    else:
        logger.error("部分操作失败，请检查错误信息")
        sys.exit(1)


if __name__ == '__main__':
    main()