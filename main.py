#!/usr/bin/env python3
"""智能体主入口文件"""

import os
import sys
import asyncio
import yaml
from pathlib import Path
from loguru import logger

# 添加项目根目录到Python路径
sys.path.insert(0, str(Path(__file__).parent))

from langchain_qwen_agent.core.agent import LangGraphAgentCore as AgentCore
from langchain_qwen_agent.models.config import AgentConfig, QwenConfig, MemoryConfig, ToolConfig, LoggingConfig


def load_config(config_path: str = "config.yaml") -> AgentConfig:
    """
    加载配置文件
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        AgentConfig: 智能体配置
    """
    # 优先使用本地配置文件
    local_config_path = "config.local.yaml"
    if os.path.exists(local_config_path):
        config_path = local_config_path
        logger.info(f"使用本地配置文件: {local_config_path}")
    elif os.path.exists(config_path):
        logger.info(f"使用默认配置文件: {config_path}")
    else:
        logger.error(f"配置文件不存在: {config_path}")
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    
    # 读取YAML配置
    with open(config_path, 'r', encoding='utf-8') as f:
        config_data = yaml.safe_load(f)
    
    # 从环境变量获取API密钥（优先级更高）
    api_key = os.getenv('DASHSCOPE_API_KEY') or config_data.get('qwen_config', {}).get('api_key')
    
    if not api_key or api_key == "your-dashscope-api-key-here":
        logger.error("请设置DashScope API密钥！")
        logger.info("方法1: 设置环境变量 DASHSCOPE_API_KEY")
        logger.info("方法2: 在config.yaml或config.local.yaml中设置qwen_config.api_key")
        raise ValueError("DashScope API密钥未设置")
    
    # 构建配置对象
    qwen_config = QwenConfig(
        api_key=api_key,
        model_name=config_data.get('qwen_config', {}).get('model_name', 'qwen-turbo'),
        max_tokens=config_data.get('qwen_config', {}).get('max_tokens', 2000),
        temperature=config_data.get('qwen_config', {}).get('temperature', 0.7),
        top_p=config_data.get('qwen_config', {}).get('top_p', 0.8)
    )
    
    memory_config = MemoryConfig(
        **config_data.get('memory', {})
    )
    
    tool_config = ToolConfig(
        **config_data.get('tools', {})
    )
    
    logging_config = LoggingConfig(
        **config_data.get('logging', {})
    )
    
    agent_config = AgentConfig(
        qwen_config=qwen_config,
        memory_config=memory_config,
        tool_config=tool_config,
        logging_config=logging_config,
        **config_data.get('api', {})
    )
    
    return agent_config


def setup_logging(logging_config: LoggingConfig):
    """设置日志"""
    # 创建日志目录
    log_dir = Path(logging_config.file_path).parent
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # 配置loguru
    logger.remove()  # 移除默认处理器
    
    # 添加控制台输出
    logger.add(
        sys.stdout,
        level=logging_config.level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | <level>{message}</level>"
    )
    
    # 添加文件输出
    logger.add(
        logging_config.file_path,
        level=logging_config.level,
        format=logging_config.format,
        rotation=logging_config.max_file_size,
        retention=logging_config.backup_count,
        encoding="utf-8"
    )


async def interactive_chat(agent: AgentCore):
    """交互式聊天模式"""
    print("\n🤖 智能体已启动！输入 'quit' 或 'exit' 退出")
    print("=" * 50)
    
    # 生成唯一的会话ID
    import uuid
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_id = f"session_{timestamp}_{uuid.uuid4().hex[:8]}"
    print(f"会话ID: {session_id}")
    
    while True:
        try:
            # 获取用户输入
            user_input = input("\n👤 您: ").strip()
            
            if user_input.lower() in ['quit', 'exit', '退出']:
                print("再见！")
                break
            
            if not user_input:
                continue
            
            # 特殊命令处理
            if user_input.startswith('/'):
                await handle_command(agent, user_input, session_id)
                continue
            
            # 处理用户消息
            print("智能体: 正在思考...")
            
            result = await agent.chat(user_input, session_id)
            
            # 显示回复
            print(f"智能体: {result['response']}")
            
            # 显示工具使用信息
            if result.get('used_tools'):
                print(f"使用了工具: {', '.join(result['used_tools'])}")
            
            if result.get('relevant_memories'):
                print(f"检索到 {result['relevant_memories']} 条相关记忆")
            
        except KeyboardInterrupt:
            print("\n再见！")
            break
        except Exception as e:
            print(f"错误: {str(e)}")


async def handle_command(agent: AgentCore, command: str, session_id: str):
    """处理特殊命令"""
    command = command[1:].lower()  # 移除 '/' 前缀
    
    if command == 'status':
        status = await agent.get_status()
        print(f"📊 智能体状态: {status['status']}")
        print(f"🧠 记忆健康: {status['memory']['health_score']:.1f}/100")
        print(f"🔧 可用工具: {len(status['available_tools'])} 个")
        
    elif command == 'clear':
        success = await agent.clear_session(session_id)
        if success:
            print("会话已清理")
        else:
            print("清理失败")
    
    elif command == 'optimize':
        print("正在优化性能...")
        result = await agent.optimize_performance()
        if result['status'] == 'completed':
            print("性能优化完成")
        else:
            print(f"优化失败: {result.get('error', '未知错误')}")
    
    elif command == 'tools':
        status = await agent.get_status()
        tools = status['available_tools']
        print(f"🔧 可用工具 ({len(tools)} 个):")
        for tool in tools:
            print(f"  • {tool}")
    
    elif command == 'help':
        print("可用命令:")
        print("  /status  - 查看智能体状态")
        print("  /clear   - 清理当前会话")
        print("  /optimize - 优化性能")
        print("  /tools   - 查看可用工具")
        print("  /help    - 显示帮助")
    
    else:
        print(f"未知命令: /{command}，输入 /help 查看帮助")


async def main():
    """主函数"""
    try:
        print("🚀 启动智能体...")
        
        # 1. 加载配置
        config = load_config()
        
        # 2. 设置日志
        setup_logging(config.logging_config)
        
        logger.info("智能体启动中...")
        
        # 3. 创建智能体
        agent = AgentCore(config)
        
        # 4. 测试连接
        logger.info("测试组件连接...")
        status = await agent.get_status()
        
        if status['status'] != 'healthy':
            logger.warning(f"智能体状态: {status['status']}")
            if 'error' in status:
                logger.error(f"错误: {status['error']}")
        
        logger.info("智能体启动完成")
        
        # 5. 启动交互模式
        await interactive_chat(agent)
        
    except Exception as e:
        logger.error(f"启动失败: {str(e)}")
        print(f"启动失败: {str(e)}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)