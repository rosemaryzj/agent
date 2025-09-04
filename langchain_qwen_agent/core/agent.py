"""基于LangGraph的智能体核心控制器"""

import time
from typing import Dict, Any, List, Optional, TypedDict
from datetime import datetime
from loguru import logger

# LangGraph imports
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig

# 现有项目imports
from langchain_qwen_agent.models.config import AgentConfig
from langchain_qwen_agent.models.message import Message, MessageRole
from langchain_qwen_agent.services.qwen_llm import QwenLLM
from langchain_qwen_agent.services.memory_factory import create_memory_manager
from langchain_qwen_agent.services.tool_registry import ToolRegistry

from langchain_qwen_agent.services.intelligent_tool_selector import IntelligentToolSelector
from langchain_qwen_agent.services.optimized_tool_executor import OptimizedToolExecutor
from langchain_qwen_agent.services.tool_execution_monitor import ToolExecutionMonitor
from langchain_qwen_agent.services.database_conversation_manager import DatabaseConversationManager
from langchain_qwen_agent.services.conversation_manager import ConversationManager
from langchain_qwen_agent.services.langgraph_session_adapter import LangGraphSessionAdapter
from langchain_qwen_agent.models.database import get_database_manager

from langchain_qwen_agent.tools.search_tool import WebSearchTool
from langchain_qwen_agent.tools.file_tool import FileReaderTool, FileWriterTool
from langchain_qwen_agent.tools.enhanced_pdf_converter import EnhancedPDFToWordTool
from langchain_qwen_agent.tools.langgraph_adapter import langgraph_tool_registry



class AgentState(TypedDict):
    """LangGraph状态定义"""
    messages: List[BaseMessage]
    user_input: str
    session_id: str
    conversation_history: List[Message]
    relevant_memories: List[Dict[str, Any]]
    selected_tools: List[str]
    tool_results: List[Dict[str, Any]]
    final_response: str
    execution_summary: Dict[str, Any]
    error: Optional[str]
    metadata: Dict[str, Any]


def _extract_file_path(text: str) -> Optional[str]:
    """从文本中提取文件路径"""
    import re
    # 简单的文件路径提取
    # 查找包含文件扩展名的词
    words = text.split()
    for word in words:
        if '.' in word and len(word.split('.')[-1]) <= 5:
            # 移除标点符号
            clean_word = re.sub(r'[^\w./\-_]', '', word)
            if clean_word and '.' in clean_word:
                return clean_word
    return None


def _extract_search_query(text: str) -> Optional[str]:
    """从文本中提取搜索查询"""
    # 移除搜索相关的关键词，提取实际查询内容
    search_keywords = ["搜索", "查找", "最新", "查询"]
    for keyword in search_keywords:
        if keyword in text:
            parts = text.split(keyword, 1)
            if len(parts) > 1:
                query = parts[1].strip()
                query = query.lstrip("：:是为到")
                if query:
                    return query
    return text  # 如果没有找到特定模式，返回整个文本


def _extract_content(text: str) -> Optional[str]:
    """从文本中提取要写入的内容"""
    keywords = ["写入", "保存", "内容", "代码"]
    for keyword in keywords:
        if keyword in text:
            parts = text.split(keyword, 1)
            if len(parts) > 1:
                content = parts[1].strip()
                content = content.lstrip("：:是为到")
                if content:
                    return content
    return None

def _generate_smart_filename(user_input: str) -> str:
    """根据用户输入智能生成文件名"""
    import re

    # 提取关键词作为文件名
    # 移除常见的停用词
    stop_words = {'搜索', '一下', '查找', '写入', '保存', '文件', '结果', '的', '了', '在', '和', '或', '是', '有', '为', '到', '从'}

    # 分词并过滤
    words = re.findall(r'[\w\u4e00-\u9fff]+', user_input)
    filtered_words = [word for word in words if word not in stop_words and len(word) > 1]

    # 取前几个关键词
    key_words = filtered_words[:3] if filtered_words else ['搜索结果']

    # 生成文件名
    filename = ''.join(key_words)

    # 处理特殊字符，确保文件名安全
    # 替换或移除不安全的字符
    safe_filename = re.sub(r'[<>:"/\\|?*]', '', filename)

    # 限制文件名长度
    if len(safe_filename) > 50:
        safe_filename = safe_filename[:50]

    # 如果文件名为空，使用默认名称
    if not safe_filename:
        safe_filename = '输出文件'

    # 添加扩展名
    return f"./{safe_filename}.txt"


def _convert_messages_to_history(messages: List[BaseMessage], session_id: str = "default") -> List[Message]:
    """将LangGraph消息转换为传统消息格式"""
    try:
        history = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                role = MessageRole.USER
            elif isinstance(msg, AIMessage):
                role = MessageRole.ASSISTANT
            else:
                continue

            history.append(Message(
                role=role,
                content=msg.content,
                session_id=session_id,
                timestamp=datetime.now()
            ))
        return history
    except Exception as e:
        logger.warning(f"消息格式转换失败: {str(e)}")
        return []


class LangGraphAgentCore:
    """基于LangGraph的智能体核心控制器"""
    
    def __init__(self, config: AgentConfig):
        """
        初始化LangGraph智能体核心
        
        Args:
            config: 智能体配置
        """
        self.tools = None
        self.config = config
        self._initialize_components()
        self._setup_tools()
        self._build_graph()
        
        logger.info("LangGraph智能体核心初始化完成")
    
    def _initialize_components(self):
        """初始化所有组件"""
        # 1. 初始化LLM
        self.llm = QwenLLM(self.config.qwen_config)
        
        # 2. 初始化记忆管理器
        self.memory_manager = create_memory_manager(self.config)
        
        # 3. 初始化工具注册器
        self.tool_registry = ToolRegistry()
        self.langgraph_tool_registry = langgraph_tool_registry
        
        # 4. 初始化智能工具选择器
        self.intelligent_tool_selector = IntelligentToolSelector(
            tool_registry=self.tool_registry,
            llm=self.llm
        )
        
        # 5. 初始化优化工具执行器
        self.optimized_tool_executor = OptimizedToolExecutor(
            tool_registry=self.tool_registry,
            tool_selector=self.intelligent_tool_selector,
            enable_cache=True,
            enable_parallel=True,
            max_concurrent=5
        )
        
        # 6. 初始化工具执行监控器
        self.tool_monitor = ToolExecutionMonitor()
        
        # 7. 初始化对话管理器：优先使用数据库管理器
        db_manager = get_database_manager()
        if db_manager:
            self.conversation_manager = DatabaseConversationManager(
                database_manager=db_manager,
                session_timeout=3600,
                max_sessions=10000
            )
            logger.info("使用数据库对话管理器")
        else:
            self.conversation_manager = ConversationManager()
            logger.info("使用内存对话管理器")
        
        # 8. 初始化LangGraph会话适配器
        self.session_adapter = LangGraphSessionAdapter(self.config)
        
        # 9. 初始化LangGraph检查点保存器
        self.checkpointer = MemorySaver()
        
        logger.info("所有组件初始化完成")
    
    def _setup_tools(self):
        """设置工具"""
        self.tools = []
        
        try:
            # 注册基础工具到传统注册器（保持兼容性）
            self.tool_registry.register_tool("web_search", WebSearchTool())
            self.tool_registry.register_tool("file_reader", FileReaderTool())
            self.tool_registry.register_tool("file_writer", FileWriterTool())
            self.tool_registry.register_tool("pdf_converter", EnhancedPDFToWordTool())
            
            # 获取所有基础工具
            base_tools = []
            for tool_name in self.tool_registry.get_available_tools():
                tool_instance = self.tool_registry.get_tool(tool_name)
                if tool_instance:
                    base_tools.append(tool_instance)
            
            # 使用适配器将基础工具转换为LangGraph工具
            self.langgraph_tool_registry.register_base_tools(base_tools)
            self.tools = self.langgraph_tool_registry.get_all_tools()
            
            logger.info(f"成功适配了 {len(self.tools)} 个LangGraph工具")
            
        except Exception as e:
            logger.warning(f"工具适配失败: {str(e)}")
            self.tools = []
    
    def _build_graph(self):
        """构建LangGraph工作流"""
        # 创建状态图
        workflow = StateGraph(AgentState)
        
        # 添加节点
        workflow.add_node("retrieve_context", self._retrieve_context)
        workflow.add_node("analyze_input", self._analyze_input)
        workflow.add_node("select_tools", self._select_tools)
        
        # 添加自定义工具执行节点
        workflow.add_node("execute_tools", self._execute_tools_custom)
            
        workflow.add_node("generate_response", self._generate_response)
        workflow.add_node("store_conversation", self._store_conversation)
        
        # 设置入口点
        workflow.set_entry_point("retrieve_context")
        
        # 添加边
        workflow.add_edge("retrieve_context", "analyze_input")
        workflow.add_conditional_edges(
            "analyze_input",
            self._should_use_tools,
            {
                "use_tools": "select_tools",
                "direct_response": "generate_response"
            }
        )
        workflow.add_edge("select_tools", "execute_tools")
        workflow.add_edge("execute_tools", "generate_response")
        workflow.add_edge("generate_response", "store_conversation")
        workflow.add_edge("store_conversation", END)
        
        # 编译图
        self.graph = workflow.compile(checkpointer=self.checkpointer)
        
        logger.info("LangGraph工作流构建完成")
    
    async def _retrieve_context(self, state: AgentState) -> AgentState:
        """检索上下文信息"""
        try:
            session_id = state["session_id"]
            user_input = state["user_input"]
            
            # 初始化消息列表，添加用户消息
            state["messages"] = [HumanMessage(content=user_input)]
            
            # 获取会话上下文
            session_context = await self.session_adapter.get_session_context(session_id)
            
            # 获取对话历史（从会话适配器）
            conversation_history = session_context.get("recent_messages", [])
            
            # 检索相关记忆
            relevant_memories = await self.memory_manager.retrieve_memory(
                session_id=session_id,
                query=user_input
            )
            
            # 转换LangGraph消息为传统消息格式
            state["conversation_history"] = _convert_messages_to_history(conversation_history, session_id)
            
            state["relevant_memories"] = [{
                "content": mem.content,
                "timestamp": mem.created_at.isoformat(),
                "memory_type": mem.memory_type
            } for mem in relevant_memories]
            
            # 添加会话上下文信息
            state["metadata"]["session_context"] = session_context
            state["metadata"]["context_retrieved"] = True
            
            logger.debug(f"检索到 {len(conversation_history)} 条对话历史，{len(relevant_memories)} 条相关记忆")
            
        except Exception as e:
            logger.error(f"检索上下文失败: {str(e)}")
            state["error"] = str(e)
        
        return state
    
    async def _analyze_input(self, state: AgentState) -> AgentState:
        """分析用户输入"""
        try:
            user_input = state["user_input"]
            
            # 构建分析提示
            analysis_prompt = f"""
分析以下用户输入，判断是否需要使用工具：

用户输入：{user_input}

可用工具：

- web_search: 网络搜索
- file_reader: 文件读取
- pdf_to_word: PDF转Word转换

请判断是否需要使用工具来回答用户的问题。如果需要，请说明原因。
"""
            
            # 使用LLM分析
            analysis_result = await self.llm.generate(
                prompt=analysis_prompt
            )
            
            state["metadata"]["analysis_result"] = analysis_result
            
        except Exception as e:
            logger.error(f"分析输入失败: {str(e)}")
            state["error"] = str(e)
        
        return state
    
    async def _execute_tools_custom(self, state: AgentState) -> AgentState:
        """自定义工具执行方法（使用优化的工具执行器）"""
        try:
            tool_results = []
            execution_id = f"exec_{int(time.time() * 1000)}"
            
            # 从最后一条AIMessage中获取tool_calls
            last_message = None
            for msg in reversed(state["messages"]):
                if isinstance(msg, AIMessage) and hasattr(msg, 'tool_calls') and msg.tool_calls:
                    last_message = msg
                    break
            
            if last_message and last_message.tool_calls:
                # 准备工具配置列表
                tool_configs = []
                for tool_call in last_message.tool_calls:
                    tool_configs.append({
                        "tool_name": tool_call["name"],
                        "parameters": tool_call["args"],
                        "tool_id": tool_call["id"],
                        "context": {
                            "session_id": state["session_id"],
                            "user_input": state["user_input"]
                        }
                    })
                
                # 使用优化的工具执行器执行工具
                if len(tool_configs) == 1:
                    # 单个工具执行
                    config = tool_configs[0]
                    result = await self.optimized_tool_executor.execute_single_tool(
                        config["tool_name"],
                        config["parameters"],
                        config["context"]
                    )
                    
                    # 记录监控信息
                    await self.tool_monitor.record_execution(
                        execution_id,
                        state["session_id"],
                        config["tool_name"],
                        config["parameters"],
                        result,
                        state["user_input"]
                    )
                    
                    # 处理结果
                    if result.success:
                        tool_results.append({
                            "tool_name": result.tool_name,
                            "result": result.result,
                            "success": True,
                            "cached": result.cached,
                            "execution_time": result.execution_time
                        })
                        
                        # 添加ToolMessage到消息历史
                        tool_message = ToolMessage(
                            content=str(result.result),
                            tool_call_id=config["tool_id"]
                        )
                        state["messages"].append(tool_message)
                    else:
                        tool_results.append({
                            "tool_name": result.tool_name,
                            "result": f"工具执行失败: {result.error}",
                            "success": False,
                            "execution_time": result.execution_time
                        })
                        
                        # 添加错误ToolMessage
                        tool_message = ToolMessage(
                            content=f"工具执行失败: {result.error}",
                            tool_call_id=config["tool_id"]
                        )
                        state["messages"].append(tool_message)
                else:
                    # 多个工具并行执行
                    results = await self.optimized_tool_executor.execute_parallel_tools(
                        tool_configs, merge_results=False
                    )
                    
                    # 记录监控信息并处理结果
                    for i, result in enumerate(results):
                        config = tool_configs[i]
                        
                        # 记录监控信息
                        await self.tool_monitor.record_execution(
                            f"{execution_id}_{i}",
                            state["session_id"],
                            config["tool_name"],
                            config["parameters"],
                            result,
                            state["user_input"]
                        )
            
            state["tool_results"] = tool_results
            logger.debug(f"优化工具执行完成，结果: {tool_results}")
            
        except Exception as e:
            logger.error(f"优化工具执行失败: {str(e)}")
            state["error"] = str(e)
            state["tool_results"] = []
        
        return state
    
    def _should_use_tools(self, state: AgentState) -> str:
        """判断是否需要使用工具"""
        # 如果没有可用工具，直接生成响应
        if not self.tools:
            return "direct_response"
            
        user_input = state["user_input"].lower()
        analysis_result = state.get("metadata", {}).get("analysis_result", "")
        
        # 关键词检测
        tool_keywords = {

            "web_search": ["搜索", "查找", "最新", "新闻", "信息", "什么是"],
            "file_reader": ["读取文件", "打开文件", "查看文件", "文件内容"],
            "file_writer": ["写入文件", "保存到文件", "创建文件", "存储文件", "输出到文件"],
            "pdf_to_word": ["pdf转换", "转换word", "pdf to word"]
        }
        
        for tool, keywords in tool_keywords.items():
            if any(keyword in user_input for keyword in keywords):
                return "use_tools"
        
        # 基于LLM分析结果判断
        if "需要" in analysis_result or "工具" in analysis_result:
            return "use_tools"
        
        return "direct_response"
    
    async def _select_tools_intelligent(self, state: AgentState) -> AgentState:
        """使用智能工具选择器选择工具"""
        try:
            user_input = state["user_input"]
            context = {
                "session_id": state["session_id"],
            }
            
            # 使用智能工具选择器
            selected_tools = await self.intelligent_tool_selector.select_optimal_tools(
                user_input, context, max_tools=3, min_confidence=0.1
            )
            
            if selected_tools:
                # 创建包含工具调用的 AIMessage
                from langchain_core.messages import AIMessage
                tool_calls = []
                
                for tool_info in selected_tools:
                    tool_name = tool_info["name"]
                    parameters = tool_info["extracted_parameters"]
                    
                    tool_calls.append({
                        "name": tool_name,
                        "args": parameters,
                        "id": f"{tool_name}_{len(tool_calls)}"
                    })
                
                ai_message = AIMessage(
                    content=f"我将使用 {len(tool_calls)} 个工具来帮助您。",
                    tool_calls=tool_calls
                )
                state["messages"].append(ai_message)
                
                # 更新选择的工具列表
                state["selected_tools"] = [tool["name"] for tool in selected_tools]
                
                logger.info(f"智能选择了 {len(selected_tools)} 个工具: {[t['name'] for t in selected_tools]}")
            else:
                state["selected_tools"] = []
                logger.debug("智能工具选择器未找到合适的工具")
            
        except Exception as e:
            logger.error(f"智能工具选择失败: {str(e)}")
            state["error"] = str(e)
            state["selected_tools"] = []
        
        return state

    async def _select_tools(self, state: AgentState) -> AgentState:
        """使用LLM智能选择需要的工具"""
        try:
            user_input = state["user_input"]
            selected_tools = []
            
            # 首先进行简单的关键词检查，避免对明显不需要工具的请求调用LLM
            knowledge_keywords = ['介绍', '什么是', '解释', '说明', '告诉我', '讲解', '原理', '概念', '定义']
            is_knowledge_question = any(keyword in user_input for keyword in knowledge_keywords)
            
            # 如果是明显的知识问答，直接跳过工具选择
            if is_knowledge_question and not any(keyword in user_input for keyword in ['计算', '搜索', '文件', '转换']):
                state["selected_tools"] = []
                logger.debug("检测到知识问答，跳过工具选择")
                return state
            
            # 构建工具选择提示
            tool_selection_prompt = f"""请分析以下用户请求，判断是否需要使用工具来完成任务。

用户请求：{user_input}

可用工具：

2. web_search - 用于搜索最新信息、查找资料（如：搜索新闻、查找资料等）
3. file_reader - 用于读取文件内容（如：读取某个文件）
4. file_writer - 用于创建或写入文件（如：保存内容到文件）
5. pdf_to_word - 用于将PDF文件转换为Word文档

注意：
- 如果用户只是询问概念、定义、解释等知识性问题，不需要使用任何工具
- 只有在需要实际执行操作（计算、搜索、文件操作等）时才使用工具

请仅回答需要使用的工具名称，多个工具用逗号分隔。如果不需要任何工具，请回答"none"。

回答："""
            
            # 使用LLM判断需要的工具
            tool_decision = await self.llm.generate(prompt=tool_selection_prompt)
            tool_decision = tool_decision.strip().lower()
            
            # 解析LLM的回答
            if tool_decision != "none" and tool_decision:
                # 提取工具名称
                available_tools = ["web_search", "file_reader", "file_writer", "pdf_to_word"]
                for tool in available_tools:
                    if tool in tool_decision:
                        selected_tools.append(tool)
            
            state["selected_tools"] = selected_tools
            
            # 为工具执行准备消息
            if selected_tools:
                # 创建包含工具调用的 AIMessage
                from langchain_core.messages import AIMessage
                tool_calls = []
                user_input = state["user_input"]
                
                for tool_name in selected_tools:
                    # 根据不同工具类型设置不同的参数
                    if tool_name == "web_search":
                        # 提取搜索查询，如果用户输入包含搜索相关词汇
                        query = _extract_search_query(user_input) or user_input
                        args = {"query": query}
                    elif tool_name == "file_reader":
                        # 从用户输入中提取文件路径
                        file_path = _extract_file_path(user_input)
                        if not file_path:
                            # 如果没有明确的文件路径，尝试从上下文推断
                            file_path = "./example.txt"
                        args = {"file_path": file_path}
                    elif tool_name == "file_writer":
                        # 从用户输入中提取文件路径和内容
                        file_path = _extract_file_path(user_input)
                        if not file_path:
                            # 如果没有明确的文件路径，根据用户输入生成智能文件名
                            file_path = _generate_smart_filename(user_input)
                        content = _extract_content(user_input)
                        if not content:
                            content = user_input  # 使用整个用户输入作为内容
                        args = {"file_path": file_path, "content": content}

                    elif tool_name == "pdf_to_word":
                        # 从用户输入中提取文件路径
                        file_path = _extract_file_path(user_input)
                        if not file_path:
                            file_path = "./document.pdf"
                        args = {"file_path": file_path}
                    else:
                        # 默认参数
                        args = {"query": user_input}
                    
                    logger.debug(f"工具 {tool_name} 的参数: {args}")
                    
                    tool_calls.append({
                        "name": tool_name,
                        "args": args,
                        "id": f"{tool_name}_{len(tool_calls)}"
                    })
                
                ai_message = AIMessage(
                    content="我需要使用一些工具来帮助您。",
                    tool_calls=tool_calls
                )
                state["messages"].append(ai_message)
            
            logger.debug(f"选择了工具: {selected_tools}")
            
        except Exception as e:
            logger.error(f"选择工具失败: {str(e)}")
            state["error"] = str(e)
        
        return state

    async def _generate_response(self, state: AgentState) -> AgentState:
        """生成最终响应"""
        try:
            user_input = state["user_input"]
            messages = state.get("messages", [])
            
            # 构建响应提示
            response_prompt = f"用户问题：{user_input}\n\n"
            
            # 添加工具结果
            if messages and len(messages) > 1:
                for msg in messages[1:]:  # 跳过第一个用户消息
                    if isinstance(msg, ToolMessage):
                        response_prompt += f"工具结果：{msg.content}\n"
            
            response_prompt += "\n请基于以上信息，为用户提供有帮助的回答。"
            
            # 生成响应
            response = await self.llm.generate(
                prompt=response_prompt
            )
            
            state["final_response"] = response
            
            # 构建执行摘要
            state["execution_summary"] = {
                "tools_used": state.get("selected_tools", []),
                "tool_count": len(state.get("selected_tools", [])),
                "memory_count": len(state.get("relevant_memories", [])),
                "timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"生成响应失败: {str(e)}")
            state["error"] = str(e)
            state["final_response"] = f"抱歉，生成响应时出现错误：{str(e)}"
        
        return state
    
    async def _store_conversation(self, state: AgentState) -> AgentState:
        """存储对话记录"""
        try:
            session_id = state["session_id"]
            user_input = state["user_input"]
            final_response = state["final_response"]
            
            # 更新会话状态
            await self.session_adapter.update_session_state(
                session_id, user_input, final_response
            )
            
            # 存储到对话管理器（保持兼容性）
            await self._store_conversation_record(session_id, user_input, final_response)
            
            # 存储重要记忆
            if state.get("selected_tools"):
                await self.memory_manager.store_memory(
                    session_id=session_id,
                    content=f"用户: {user_input}\n助手: {final_response}",
                    memory_type="short_term"
                )
            
            # 应用记忆管理策略
            await self.memory_manager.apply_memory_strategies(session_id)
            
        except Exception as e:
            logger.error(f"存储对话失败: {str(e)}")
            state["error"] = str(e)
        
        return state
    
    async def process_message(self, session_id: str, user_input: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """处理消息（API兼容方法）"""
        try:
            # 初始化状态
            initial_state = {
                "messages": [HumanMessage(content=user_input)],
                "user_input": user_input,
                "session_id": session_id,
                "conversation_history": [],
                "relevant_memories": [],
                "selected_tools": [],
                "tool_results": [],
                "final_response": "",
                "execution_summary": {},
                "error": None,
                "metadata": context or {}
            }
            
            # 运行LangGraph工作流
            config = RunnableConfig(configurable={"thread_id": session_id})
            final_state = await self.graph.ainvoke(initial_state, config=config)
            
            # 返回结果
            return {
                "response": final_state["final_response"],
                "session_id": session_id,
                "model_used": "qwen",
                "task_type": "general",
                "confidence": 0.8,
                "used_tools": final_state.get("selected_tools", []),
                "tool_results": final_state.get("tool_results", []),
                "relevant_memories": len(final_state.get("relevant_memories", [])),
                "execution_summary": final_state.get("execution_summary", {}),
                "session_context": final_state.get("metadata", {}).get("session_context", {}),
                "error": final_state.get("error")
            }
            
        except Exception as e:
            logger.error(f"消息处理失败: {str(e)}")
            return {
                "response": f"抱歉，处理您的消息时出现了错误：{str(e)}",
                "session_id": session_id,
                "model_used": "qwen",
                "task_type": "general",
                "confidence": 0.0,
                "error": str(e)
            }

    async def chat(self, message: str, session_id: str = "default") -> Dict[str, Any]:
        """处理用户消息（向后兼容方法）"""
        return await self.process_message(session_id, message)
    
    async def stream_chat(self, message: str, session_id: str = "default"):
        """流式处理用户消息"""
        try:
            # 构建初始状态
            initial_state = {
                "messages": [HumanMessage(content=message)],
                "user_input": message,
                "session_id": session_id,
                "conversation_history": [],
                "relevant_memories": [],
                "selected_tools": [],
                "tool_results": [],
                "final_response": "",
                "execution_summary": {},
                "error": None,
                "metadata": {"timestamp": datetime.now().isoformat()}
            }
            
            # 检索上下文
            state = await self._retrieve_context(initial_state)
            
            # 分析输入
            state = await self._analyze_input(state)
            
            # 选择工具
            state = await self._select_tools(state)
            
            # 执行工具（如果需要）
            if state.get("selected_tools"):
                state = await self._execute_tools_custom(state)
            
            # 构建响应提示
            user_input = state["user_input"]
            messages = state.get("messages", [])
            
            # 如果有工具执行，检查工具执行结果
            if messages and len(messages) > 1:
                tool_executed = False
                for msg in messages[1:]:  # 跳过第一个用户消息
                    if isinstance(msg, ToolMessage):
                        tool_executed = True
                        # 检查工具执行是否成功，如果失败则不直接返回错误信息
                        if "工具执行失败" in msg.content or "工具执行异常" in msg.content:
                            # 工具执行失败，让LLM重新生成回答，不使用工具结果
                            break
                        else:
                            # 工具执行成功，返回结果
                            yield msg.content
                            await self._store_conversation_record(session_id, message, msg.content)
                            return
                
                # 如果工具执行失败，清除工具相关的消息，让LLM正常回答
                if tool_executed:
                    # 只保留用户消息，移除工具相关消息
                    messages = [msg for msg in messages if isinstance(msg, HumanMessage)]
            
            response_prompt = f"用户问题：{user_input}\n\n请为用户提供有帮助的回答。"
            
            # 构建消息列表用于流式生成
            from langchain_qwen_agent.models.message import Message, MessageRole
            stream_messages = [Message(role=MessageRole.USER, content=response_prompt, session_id=session_id)]
            
            # 使用流式生成
            full_response = ""
            async for chunk in self.llm.stream_chat(stream_messages):
                full_response += chunk
                yield chunk
            
            # 存储对话记录
            await self._store_conversation_record(session_id, message, full_response)
            
        except Exception as e:
            logger.error(f"流式聊天处理失败: {str(e)}")
            yield f"抱歉，处理您的消息时出现错误：{str(e)}"
    

    
    async def _store_conversation_record(self, session_id: str, user_message: str, assistant_response: str):
        """存储对话记录"""
        try:
            # 确保会话存在
            session = self.conversation_manager.get_session(session_id)
            if session is None:
                # 如果会话不存在，创建新会话
                self.conversation_manager.create_session(session_id)
            
            # 更新对话管理器
            self.conversation_manager.update_context(session_id, user_message, assistant_response)
        except Exception as e:
            logger.warning(f"存储对话记录失败: {str(e)}")

    async def get_status(self) -> Dict[str, Any]:
        """获取智能体状态"""
        try:
            # LLM状态
            llm_health = await self.llm.health_check()
            
            # 记忆状态
            memory_health = await self.memory_manager.get_memory_health_report()
            
            # 工具状态
            tool_stats = self.tool_registry.get_registry_stats()
            
            # 对话状态
            conversation_stats = self.conversation_manager.get_stats()
            
            # 优化工具执行器统计
            execution_stats = self.optimized_tool_executor.get_execution_statistics()
            
            # 工具监控系统概览
            monitoring_overview = self.tool_monitor.get_system_overview()
            
            return {
                "status": "healthy" if llm_health["status"] == "healthy" else "warning",
                "llm": llm_health,
                "memory": memory_health,
                "tools": tool_stats,
                "conversations": conversation_stats,
                "available_tools": [tool.name for tool in self.tools],
                "execution_stats": execution_stats,
                "monitoring": monitoring_overview,
                "langgraph_enabled": True,
                "optimized_tools_enabled": True
            }
            
        except Exception as e:
            logger.error(f"获取状态失败: {str(e)}")
            return {
                "status": "error",
                "error": str(e),
                "langgraph_enabled": True,
                "optimized_tools_enabled": True
            }
    
    async def add_tool(self, name: str, tool) -> bool:
        """添加新工具"""
        try:
            # 添加到传统工具注册器（保持兼容性）
            self.tool_registry.register_tool(name, tool)
            
            # 添加到LangGraph工具注册器
            success = self.langgraph_tool_registry.register_base_tool(tool)
            if success:
                # 更新工具列表
                self.tools = self.langgraph_tool_registry.get_all_tools()
                logger.info(f"成功添加工具到LangGraph: {name}")
            else:
                logger.warning(f"工具添加到LangGraph失败: {name}")
            
            return True
        except Exception as e:
            logger.error(f"添加工具失败: {str(e)}")
            return False
    
    async def clear_session(self, session_id: str) -> bool:
        """清理会话"""
        try:
            # 清理LangGraph会话状态
            await self.session_adapter.clear_session(session_id)
            
            # 清理对话历史
            self.conversation_manager.clear_session(session_id)
            
            # 清理记忆
            await self.memory_manager.clear_session_memory(session_id)
            
            logger.info(f"会话 {session_id} 已清理")
            return True
            
        except Exception as e:
            logger.error(f"清理会话失败: {str(e)}")
            return False
    
    async def cleanup_session(self, session_id: str) -> bool:
        """清理会话（API兼容方法）"""
        return await self.clear_session(session_id)
    
    async def optimize_performance(self) -> Dict[str, Any]:
        """优化性能"""
        try:
            # 优化记忆性能
            memory_optimization = await self.memory_manager.optimize_memory_performance()
            
            # 重置LLM统计
            self.llm.reset_request_count()
            
            # 重置工具执行统计
            self.optimized_tool_executor.reset_statistics()
            
            # 清空工具执行缓存
            self.optimized_tool_executor.clear_cache()
            
            return {
                "memory_optimization": memory_optimization,
                "llm_reset": True,
                "tool_stats_reset": True,
                "tool_cache_cleared": True,
                "langgraph_optimization": "completed",
                "status": "completed"
            }
            
        except Exception as e:
            logger.error(f"性能优化失败: {str(e)}")
            return {
                "status": "failed",
                "error": str(e)
            }
    
    async def get_tool_execution_report(self, time_range_hours: int = 24) -> Dict[str, Any]:
        """获取工具执行报告"""
        try:
            from datetime import timedelta
            time_range = timedelta(hours=time_range_hours)
            return await self.tool_monitor.generate_report(time_range)
        except Exception as e:
            logger.error(f"获取工具执行报告失败: {str(e)}")
            return {"error": str(e)}
    
    def get_tool_selection_statistics(self) -> Dict[str, Any]:
        """获取工具选择统计信息"""
        try:
            return self.intelligent_tool_selector.get_selection_statistics()
        except Exception as e:
            logger.error(f"获取工具选择统计失败: {str(e)}")
            return {"error": str(e)}
    
    def configure_tool_retry(self, tool_name: str, max_retries: int, 
                           base_delay: float = 1.0, backoff_factor: float = 2.0):
        """配置工具重试策略"""
        try:
            self.optimized_tool_executor.configure_retry(
                tool_name, max_retries, base_delay, backoff_factor
            )
            logger.info(f"已配置工具 {tool_name} 的重试策略")
        except Exception as e:
            logger.error(f"配置工具重试策略失败: {str(e)}")
    
    def configure_tool_cache_ttl(self, tool_name: str, ttl: int):
        """配置工具缓存TTL"""
        try:
            self.optimized_tool_executor.configure_cache_ttl(tool_name, ttl)
            logger.info(f"已配置工具 {tool_name} 的缓存TTL: {ttl}秒")
        except Exception as e:
            logger.error(f"配置工具缓存TTL失败: {str(e)}")
    
    async def execute_tools_intelligently(self, user_input: str, session_id: str = "default",
                                        max_tools: int = 3) -> Dict[str, Any]:
        """智能执行工具（独立方法）"""
        try:
            context = {
                "session_id": session_id,
                "timestamp": datetime.now().isoformat()
            }
            
            # 使用优化的工具执行器进行智能执行
            results = await self.optimized_tool_executor.execute_with_intelligent_selection(
                user_input, context, max_tools
            )
            
            return {
                "success": len([r for r in results if r.success]) > 0,
                "results": [r.to_dict() for r in results],
                "total_tools": len(results),
                "successful_tools": len([r for r in results if r.success]),
                "execution_time": sum(r.execution_time for r in results)
            }
            
        except Exception as e:
            logger.error(f"智能工具执行失败: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "results": []
            }


# 保持向后兼容性的别名
AgentCore = LangGraphAgentCore