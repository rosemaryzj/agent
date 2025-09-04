"""智能体工具集成器 - 兼容LangGraph的工具集成层"""

import json
import re
from typing import Dict, Any, List, Optional, Tuple
from loguru import logger

from langchain_qwen_agent.services.qwen_llm import QwenLLM
from langchain_qwen_agent.services.tool_registry import ToolRegistry
from langchain_qwen_agent.services.intelligent_tool_selector import IntelligentToolSelector
from langchain_qwen_agent.services.optimized_tool_executor import OptimizedToolExecutor, ExecutionResult
from langchain_qwen_agent.models.message import Message, MessageRole
from langchain_qwen_agent.core.exceptions import ToolException, ModelException

# LangGraph兼容性导入
try:
    from langchain_core.tools import tool
    from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    logger.warning("LangGraph不可用，将使用传统工具集成模式")


class AgentToolIntegrator:
    """智能体工具集成器 - 实现智能体自动工具选择和调用"""
    
    def __init__(self, llm: QwenLLM, tool_registry: ToolRegistry, 
                 tool_selector: IntelligentToolSelector, tool_executor: OptimizedToolExecutor):
        """
        初始化智能体工具集成器
        
        Args:
            llm: 通义千问模型实例
            tool_registry: 工具注册器
            tool_selector: 智能工具选择器
            tool_executor: 优化工具执行器
        """
        self.llm = llm
        self.tool_registry = tool_registry
        self.tool_selector = tool_selector
        self.tool_executor = tool_executor
        
        # 工具调用提示模板
        self.tool_selection_prompt = """
你是一个智能助手，可以使用各种工具来帮助用户。

可用工具：
{available_tools}

用户请求：{user_input}

请分析用户的请求，如果需要使用工具，请按以下格式回复：
```json
{{
    "need_tools": true,
    "selected_tools": [
        {{
            "tool_name": "工具名称",
            "parameters": {{
                "参数名": "参数值"
            }},
            "reason": "选择此工具的原因"
        }}
    ],
    "execution_plan": "执行计划说明"
}}
```

如果不需要使用工具，请直接回答用户的问题。
"""
        
        self.tool_result_integration_prompt = """
用户请求：{user_input}

工具执行结果：
{tool_results}

请基于工具执行结果，为用户提供完整、准确的回答。如果工具执行失败，请说明原因并提供替代建议。
"""
        
        logger.info("智能体工具集成器初始化完成")
    
    async def process_user_input(self, user_input: str, 
                               conversation_history: Optional[List[Message]] = None) -> Dict[str, Any]:
        """
        处理用户输入，自动选择和执行工具
        
        Args:
            user_input: 用户输入
            conversation_history: 对话历史
            
        Returns:
            Dict[str, Any]: 处理结果
        """
        try:
            # 1. 分析是否需要工具调用
            tool_decision = await self._analyze_tool_need(user_input, conversation_history)
            
            if not tool_decision.get("need_tools", False):
                # 不需要工具，直接生成回复
                response = await self._generate_direct_response(user_input, conversation_history)
                return {
                    "response": response,
                    "used_tools": [],
                    "tool_results": [],
                    "execution_summary": None
                }
            
            # 2. 执行工具调用
            selected_tools = tool_decision.get("selected_tools", [])
            tool_results = await self._execute_selected_tools(selected_tools)
            
            # 3. 整合工具结果生成最终回复
            final_response = await self._integrate_tool_results(
                user_input, tool_results, conversation_history
            )
            
            # 4. 生成执行摘要
            execution_summary = self.tool_executor.get_execution_summary(tool_results)
            
            return {
                "response": final_response,
                "used_tools": [tool["tool_name"] for tool in selected_tools],
                "tool_results": [result.to_dict() for result in tool_results],
                "execution_summary": execution_summary
            }
            
        except Exception as e:
            logger.error(f"用户输入处理失败: {str(e)}")
            return {
                "response": f"抱歉，处理您的请求时出现了错误：{str(e)}",
                "used_tools": [],
                "tool_results": [],
                "execution_summary": None,
                "error": str(e)
            }
    
    async def _analyze_tool_need(self, user_input: str, 
                               conversation_history: Optional[List[Message]] = None) -> Dict[str, Any]:
        """
        分析是否需要工具调用
        
        Args:
            user_input: 用户输入
            conversation_history: 对话历史
            
        Returns:
            Dict[str, Any]: 工具需求分析结果
        """
        try:
            # 获取可用工具信息
            available_tools = self._format_available_tools()
            
            # 构建分析提示
            prompt = self.tool_selection_prompt.format(
                available_tools=available_tools,
                user_input=user_input
            )
            
            # 构建消息历史
            messages = []
            if conversation_history:
                messages.extend(conversation_history[-5:])  # 只保留最近5条消息
            
            messages.append(Message(
                role=MessageRole.USER,
                content=prompt,
                session_id="tool_analysis"
            ))
            
            # 调用LLM分析
            response = await self.llm.chat(messages)
            
            # 解析响应
            return self._parse_tool_decision(response)
            
        except Exception as e:
            logger.error(f"工具需求分析失败: {str(e)}")
            # 降级到自动工具选择
            return await self._fallback_tool_selection(user_input)
    
    def _format_available_tools(self) -> str:
        """
        格式化可用工具信息
        
        Returns:
            str: 格式化的工具信息
        """
        available_tools = self.tool_registry.get_available_tools()
        tool_descriptions = []
        
        for tool_name in available_tools:
            tool_info = self.tool_registry.get_tool_info(tool_name)
            if tool_info:
                description = f"- {tool_name}: {tool_info['description']}"
                
                # 添加参数信息
                schema = tool_info.get("schema", {})
                parameters = schema.get("parameters", {}).get("properties", {})
                if parameters:
                    param_list = []
                    for param_name, param_info in parameters.items():
                        param_type = param_info.get("type", "string")
                        param_desc = param_info.get("description", "")
                        param_list.append(f"{param_name}({param_type}): {param_desc}")
                    
                    if param_list:
                        description += f"\n  参数: {', '.join(param_list)}"
                
                tool_descriptions.append(description)
        
        return "\n".join(tool_descriptions)
    
    def _parse_tool_decision(self, response: str) -> Dict[str, Any]:
        """
        解析工具决策响应
        
        Args:
            response: LLM响应
            
        Returns:
            Dict[str, Any]: 解析结果
        """
        try:
            # 查找JSON代码块
            json_pattern = r'```json\s*(.*?)\s*```'
            matches = re.findall(json_pattern, response, re.DOTALL)
            
            if matches:
                json_str = matches[0]
                decision = json.loads(json_str)
                
                # 验证决策格式
                if isinstance(decision, dict) and "need_tools" in decision:
                    return decision
            
            # 如果没有找到JSON，尝试直接解析
            if "need_tools" in response.lower() or "selected_tools" in response.lower():
                # 简单的关键词检测
                return {"need_tools": True, "selected_tools": []}
            
            # 默认不需要工具
            return {"need_tools": False}
            
        except Exception as e:
            logger.warning(f"工具决策解析失败: {str(e)}")
            return {"need_tools": False}
    
    async def _fallback_tool_selection(self, user_input: str) -> Dict[str, Any]:
        """
        降级工具选择策略
        
        Args:
            user_input: 用户输入
            
        Returns:
            Dict[str, Any]: 工具选择结果
        """
        try:
            # 使用工具选择器自动选择
            recommendations = self.tool_selector.get_tool_recommendations(user_input)
            recommended_tools = recommendations.get("recommended_tools", [])
            
            if recommended_tools:
                selected_tools = []
                for tool_rec in recommended_tools[:2]:  # 最多选择2个工具
                    selected_tools.append({
                        "tool_name": tool_rec["name"],
                        "parameters": tool_rec["extracted_parameters"],
                        "reason": f"自动选择，匹配分数: {tool_rec['score']}"
                    })
                
                return {
                    "need_tools": True,
                    "selected_tools": selected_tools,
                    "execution_plan": "自动选择的工具执行计划"
                }
            
            return {"need_tools": False}
            
        except Exception as e:
            logger.error(f"降级工具选择失败: {str(e)}")
            return {"need_tools": False}
    
    async def _execute_selected_tools(self, selected_tools: List[Dict[str, Any]]) -> List[ExecutionResult]:
        """
        执行选定的工具
        
        Args:
            selected_tools: 选定的工具列表
            
        Returns:
            List[ToolExecutionResult]: 执行结果列表
        """
        results = []
        
        for tool_config in selected_tools:
            tool_name = tool_config.get("tool_name")
            parameters = tool_config.get("parameters", {})
            
            if not tool_name:
                continue
            
            logger.info(f"执行工具: {tool_name}，参数: {parameters}")
            
            # 验证参数
            validation_result = await self.tool_executor.validate_tool_parameters(
                tool_name, parameters
            )
            
            if not validation_result.get("valid", False):
                # 参数验证失败，尝试重新提取参数
                logger.warning(f"参数验证失败: {validation_result.get('error')}")
                
                # 使用工具选择器重新提取参数
                extracted_params = self.tool_selector.extract_tool_parameters(
                    str(parameters), tool_name
                )
                
                if extracted_params:
                    parameters = extracted_params
                    logger.info(f"重新提取参数: {parameters}")
            
            # 执行工具
            result = await self.tool_executor.execute_tool_by_name(tool_name, **parameters)
            results.append(result)
        
        return results
    
    async def _integrate_tool_results(self, user_input: str, 
                                    tool_results: List[ExecutionResult],
                                    conversation_history: Optional[List[Message]] = None) -> str:
        """
        整合工具结果生成最终回复
        
        Args:
            user_input: 用户输入
            tool_results: 工具执行结果
            conversation_history: 对话历史
            
        Returns:
            str: 最终回复
        """
        try:
            # 格式化工具结果
            formatted_results = self._format_tool_results(tool_results)
            
            # 构建整合提示
            prompt = self.tool_result_integration_prompt.format(
                user_input=user_input,
                tool_results=formatted_results
            )
            
            # 构建消息历史
            messages = []
            if conversation_history:
                messages.extend(conversation_history[-3:])  # 保留最近3条消息
            
            messages.append(Message(
                role=MessageRole.USER,
                content=prompt,
                session_id="result_integration"
            ))
            
            # 调用LLM生成最终回复
            response = await self.llm.chat(messages)
            
            return response
            
        except Exception as e:
            logger.error(f"工具结果整合失败: {str(e)}")
            # 降级到简单结果展示
            return self._format_simple_response(user_input, tool_results)
    
    def _format_tool_results(self, tool_results: List[ExecutionResult]) -> str:
        """
        格式化工具执行结果
        
        Args:
            tool_results: 工具执行结果列表
            
        Returns:
            str: 格式化的结果
        """
        formatted_results = []
        
        for i, result in enumerate(tool_results, 1):
            if result.success:
                formatted_results.append(
                    f"{i}. 工具 {result.tool_name} 执行成功\n"
                    f"   结果: {result.result}\n"
                    f"   执行时间: {result.execution_time:.3f}秒"
                )
            else:
                formatted_results.append(
                    f"{i}. 工具 {result.tool_name} 执行失败\n"
                    f"   错误: {result.error}\n"
                    f"   执行时间: {result.execution_time:.3f}秒"
                )
        
        return "\n\n".join(formatted_results)
    
    def _format_simple_response(self, user_input: str, 
                              tool_results: List[ExecutionResult]) -> str:
        """
        格式化简单回复（降级策略）
        
        Args:
            user_input: 用户输入
            tool_results: 工具执行结果
            
        Returns:
            str: 简单回复
        """
        successful_results = [r for r in tool_results if r.success]
        failed_results = [r for r in tool_results if not r.success]
        
        response_parts = []
        
        if successful_results:
            response_parts.append("执行结果：")
            for result in successful_results:
                response_parts.append(f"- {result.tool_name}: {result.result}")
        
        if failed_results:
            response_parts.append("\n执行失败的工具：")
            for result in failed_results:
                response_parts.append(f"- {result.tool_name}: {result.error}")
        
        if not response_parts:
            response_parts.append("抱歉，没有成功执行任何工具。")
        
        return "\n".join(response_parts)
    
    async def _generate_direct_response(self, user_input: str,
                                      conversation_history: Optional[List[Message]] = None) -> str:
        """
        生成直接回复（不使用工具）
        
        Args:
            user_input: 用户输入
            conversation_history: 对话历史
            
        Returns:
            str: 直接回复
        """
        try:
            messages = []
            if conversation_history:
                messages.extend(conversation_history[-5:])
            
            messages.append(Message(
                role=MessageRole.USER,
                content=user_input,
                session_id="direct_response"
            ))
            
            return await self.llm.chat(messages)
            
        except Exception as e:
            logger.error(f"直接回复生成失败: {str(e)}")
            return "抱歉，我无法处理您的请求。请稍后再试。"
    
    async def execute_tool_chain_with_llm_guidance(self, user_input: str, 
                                                 max_iterations: int = 3) -> Dict[str, Any]:
        """
        在LLM指导下执行工具链
        
        Args:
            user_input: 用户输入
            max_iterations: 最大迭代次数
            
        Returns:
            Dict[str, Any]: 执行结果
        """
        iteration_results = []
        current_input = user_input
        
        for iteration in range(max_iterations):
            logger.info(f"开始第 {iteration + 1} 次迭代")
            
            # 处理当前输入
            result = await self.process_user_input(current_input)
            iteration_results.append({
                "iteration": iteration + 1,
                "input": current_input,
                "result": result
            })
            
            # 检查是否需要继续
            if not result.get("used_tools") or result.get("error"):
                break
            
            # 准备下一次迭代的输入
            next_input_prompt = f"""
基于前面的执行结果：
{result['response']}

用户的原始请求是：{user_input}

是否需要执行更多工具来完善答案？如果需要，请说明需要什么额外信息。如果不需要，请回复"完成"。
"""
            
            try:
                next_input = await self.llm.generate(next_input_prompt, max_tokens=200)
                if "完成" in next_input or "不需要" in next_input:
                    break
                current_input = next_input
            except Exception as e:
                logger.error(f"生成下一次迭代输入失败: {str(e)}")
                break
        
        # 生成最终摘要
        final_summary = await self._generate_chain_summary(user_input, iteration_results)
        
        return {
            "user_input": user_input,
            "iterations": iteration_results,
            "final_summary": final_summary,
            "total_iterations": len(iteration_results)
        }
    
    async def _generate_chain_summary(self, user_input: str, 
                                    iteration_results: List[Dict[str, Any]]) -> str:
        """
        生成工具链执行摘要
        
        Args:
            user_input: 用户输入
            iteration_results: 迭代结果
            
        Returns:
            str: 执行摘要
        """
        try:
            summary_prompt = f"""
用户请求：{user_input}

执行过程：
"""
            
            for result in iteration_results:
                summary_prompt += f"""
第 {result['iteration']} 次迭代：
- 输入：{result['input']}
- 使用工具：{result['result'].get('used_tools', [])}
- 结果：{result['result'].get('response', '')}
"""
            
            summary_prompt += "\n请为用户提供一个完整、准确的最终答案。"
            
            return await self.llm.generate(summary_prompt, max_tokens=500)
            
        except Exception as e:
            logger.error(f"生成链摘要失败: {str(e)}")
            return "执行完成，但生成摘要时出现错误。"
    
    def get_integration_stats(self) -> Dict[str, Any]:
        """
        获取集成统计信息
        
        Returns:
            Dict[str, Any]: 统计信息
        """
        return {
            "available_tools": len(self.tool_registry.get_available_tools()),
            "tool_registry_stats": self.tool_registry.get_registry_stats(),
            "llm_info": self.llm.get_model_info(),
            "circuit_breaker_state": self.llm.get_circuit_breaker_state()
        }