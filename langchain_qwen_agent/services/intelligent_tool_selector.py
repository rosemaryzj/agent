"""智能工具选择器实现"""

import re
import json
import asyncio
from typing import List, Dict, Any, Optional, Tuple, Set
from datetime import datetime, timedelta
from loguru import logger

from langchain_qwen_agent.services.tool_registry import ToolRegistry
from langchain_qwen_agent.services.qwen_llm import QwenLLM
from langchain_qwen_agent.core.exceptions import ToolException


class IntentClassifier:
    """用户意图分类器"""
    
    def __init__(self, llm: Optional[QwenLLM] = None):
        """
        初始化意图分类器
        
        Args:
            llm: 语言模型实例，用于复杂意图分析
        """
        self.llm = llm
        
        # 预定义意图模式
        self.intent_patterns = {
            "calculation": {
                "keywords": ["计算", "算", "数学", "加", "减", "乘", "除", "等于", "求", "结果"],
                "patterns": [
                    r'\d+\s*[+\-*/]\s*\d+',  # 数学表达式
                    r'计算.*\d+',  # 计算相关
                    r'\d+.*等于',  # 等于表达式
                ],
                "confidence_boost": 0.3
            },
            "search": {
                "keywords": ["搜索", "查找", "找", "什么是", "介绍", "了解", "最新", "新闻"],
                "patterns": [
                    r'搜索.*',
                    r'什么是.*',
                    r'.*最新.*',
                    r'查找.*'
                ],
                "confidence_boost": 0.2
            },
            "file_operation": {
                "keywords": ["文件", "读取", "写入", "保存", "打开", "创建", "删除"],
                "patterns": [
                    r'.*\.(txt|doc|pdf|xlsx?).*',  # 文件扩展名
                    r'读取.*文件',
                    r'保存.*文件',
                    r'打开.*'
                ],
                "confidence_boost": 0.4
            },
            "conversion": {
                "keywords": ["转换", "转为", "转成", "格式", "导出"],
                "patterns": [
                    r'.*转换.*',
                    r'.*转为.*',
                    r'pdf.*word',
                    r'格式.*转换'
                ],
                "confidence_boost": 0.3
            },
            "analysis": {
                "keywords": ["分析", "统计", "报告", "总结", "比较"],
                "patterns": [
                    r'分析.*',
                    r'统计.*',
                    r'总结.*'
                ],
                "confidence_boost": 0.2
            }
        }
    
    async def classify_intent(self, user_input: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        分类用户意图
        
        Args:
            user_input: 用户输入
            context: 上下文信息
            
        Returns:
            Dict[str, Any]: 意图分析结果
        """
        user_input_lower = user_input.lower()
        intent_scores = {}
        
        # 基于规则的意图识别
        for intent, config in self.intent_patterns.items():
            score = 0.0
            
            # 关键词匹配
            keyword_matches = sum(1 for keyword in config["keywords"] 
                                if keyword in user_input_lower)
            if keyword_matches > 0:
                score += (keyword_matches / len(config["keywords"])) * 0.6
            
            # 正则模式匹配
            pattern_matches = sum(1 for pattern in config["patterns"] 
                                if re.search(pattern, user_input_lower))
            if pattern_matches > 0:
                score += (pattern_matches / len(config["patterns"])) * 0.4
                score += config["confidence_boost"]
            
            intent_scores[intent] = min(score, 1.0)
        
        # 使用LLM进行复杂意图分析（如果可用）
        if self.llm:
            try:
                llm_analysis = await self._llm_intent_analysis(user_input, context)
                # 将LLM分析结果与规则结果融合
                for intent, llm_score in llm_analysis.items():
                    if intent in intent_scores:
                        intent_scores[intent] = (intent_scores[intent] * 0.7 + llm_score * 0.3)
                    else:
                        intent_scores[intent] = llm_score * 0.3
            except Exception as e:
                logger.warning(f"LLM意图分析失败: {str(e)}")
        
        # 排序并返回结果
        sorted_intents = sorted(intent_scores.items(), key=lambda x: x[1], reverse=True)
        
        return {
            "primary_intent": sorted_intents[0][0] if sorted_intents else "unknown",
            "confidence": sorted_intents[0][1] if sorted_intents else 0.0,
            "all_intents": dict(sorted_intents),
            "analysis_method": "hybrid" if self.llm else "rule_based"
        }
    
    async def _llm_intent_analysis(self, user_input: str, context: Dict[str, Any] = None) -> Dict[str, float]:
        """
        使用LLM进行意图分析
        
        Args:
            user_input: 用户输入
            context: 上下文信息
            
        Returns:
            Dict[str, float]: 意图分数映射
        """
        prompt = f"""
请分析以下用户输入的意图，并给出各个意图的置信度分数（0-1之间）：

用户输入：{user_input}

可能的意图类型：
- calculation: 数学计算相关
- search: 搜索查找信息
- file_operation: 文件操作相关
- conversion: 格式转换相关
- analysis: 数据分析相关

请以JSON格式返回结果，例如：
{{"calculation": 0.8, "search": 0.2, "file_operation": 0.0}}
"""
        
        try:
            response = await self.llm.generate(prompt)
            # 检查响应是否为空
            if not response or not response.strip():
                logger.warning("LLM意图分析返回空响应")
                return {}
            
            # 尝试解析JSON响应
            response_text = response.strip()
            # 尝试提取JSON部分（如果响应包含其他文本）
            json_start = response_text.find('{')
            json_end = response_text.rfind('}') + 1
            if json_start >= 0 and json_end > json_start:
                json_text = response_text[json_start:json_end]
                intent_scores = json.loads(json_text)
                return {k: float(v) for k, v in intent_scores.items() if isinstance(v, (int, float))}
            else:
                logger.warning(f"LLM意图分析响应中未找到有效JSON: {response_text[:100]}...")
                return {}
        except json.JSONDecodeError as e:
            logger.warning(f"LLM意图分析JSON解析失败: {str(e)}, 响应内容: {response[:100] if response else 'None'}...")
            return {}
        except Exception as e:
            logger.warning(f"LLM意图分析解析失败: {str(e)}")
            return {}


class ToolPriorityManager:
    """工具优先级管理器"""
    
    def __init__(self):
        """初始化工具优先级管理器"""
        # 工具基础优先级配置
        self.base_priorities = {
            "web_search": 0.7,
            "file_reader": 0.6,
            "file_writer": 0.6,
            "pdf_converter": 0.5,
            "statistics": 0.4,
            "unit_converter": 0.4
        }
        
        # 意图到工具的映射权重
        self.intent_tool_weights = {
            "calculation": {
                "statistics": 0.6,
                "unit_converter": 0.4
            },
            "search": {
                "web_search": 1.0,
                "file_reader": 0.3
            },
            "file_operation": {
                "file_reader": 1.0,
                "file_writer": 1.0,
                "pdf_converter": 0.7
            },
            "conversion": {
                "pdf_converter": 1.0,
                "unit_converter": 0.8
            },
            "analysis": {
                "statistics": 1.0,
                "file_reader": 0.5
            }
        }
        
        # 工具使用统计（用于动态调整优先级）
        self.usage_stats = {}
        self.success_rates = {}
    
    def calculate_tool_priority(self, tool_name: str, intent_analysis: Dict[str, Any], 
                              tool_stats: Dict[str, Any] = None) -> float:
        """
        计算工具优先级分数
        
        Args:
            tool_name: 工具名称
            intent_analysis: 意图分析结果
            tool_stats: 工具统计信息
            
        Returns:
            float: 优先级分数
        """
        # 基础优先级
        base_score = self.base_priorities.get(tool_name, 0.3)
        
        # 意图匹配分数
        intent_score = 0.0
        primary_intent = intent_analysis.get("primary_intent", "unknown")
        all_intents = intent_analysis.get("all_intents", {})
        
        for intent, confidence in all_intents.items():
            if intent in self.intent_tool_weights:
                tool_weight = self.intent_tool_weights[intent].get(tool_name, 0.0)
                intent_score += confidence * tool_weight
        
        # 历史成功率加权
        success_rate_score = 0.0
        if tool_stats:
            total_calls = tool_stats.get("call_count", 0)
            success_count = tool_stats.get("success_count", 0)
            if total_calls > 0:
                success_rate = success_count / total_calls
                success_rate_score = success_rate * 0.2
        
        # 最近使用频率加权
        usage_score = self._calculate_usage_score(tool_name)
        
        # 综合计算最终分数
        final_score = (
            base_score * 0.3 +
            intent_score * 0.5 +
            success_rate_score * 0.1 +
            usage_score * 0.1
        )
        
        return min(final_score, 1.0)
    
    def _calculate_usage_score(self, tool_name: str) -> float:
        """
        计算工具使用频率分数
        
        Args:
            tool_name: 工具名称
            
        Returns:
            float: 使用频率分数
        """
        if tool_name not in self.usage_stats:
            return 0.0
        
        recent_usage = self.usage_stats[tool_name].get("recent_usage", 0)
        total_usage = self.usage_stats[tool_name].get("total_usage", 1)
        
        # 计算最近使用比例
        recent_ratio = recent_usage / max(total_usage, 1)
        return min(recent_ratio * 2, 0.2)  # 最大贡献0.2分
    
    def update_tool_usage(self, tool_name: str, success: bool):
        """
        更新工具使用统计
        
        Args:
            tool_name: 工具名称
            success: 是否成功
        """
        if tool_name not in self.usage_stats:
            self.usage_stats[tool_name] = {
                "total_usage": 0,
                "recent_usage": 0,
                "last_used": None
            }
        
        self.usage_stats[tool_name]["total_usage"] += 1
        self.usage_stats[tool_name]["recent_usage"] += 1
        self.usage_stats[tool_name]["last_used"] = datetime.now()
        
        # 更新成功率统计
        if tool_name not in self.success_rates:
            self.success_rates[tool_name] = {"total": 0, "success": 0}
        
        self.success_rates[tool_name]["total"] += 1
        if success:
            self.success_rates[tool_name]["success"] += 1
    
    def decay_recent_usage(self, decay_factor: float = 0.9):
        """
        衰减最近使用统计
        
        Args:
            decay_factor: 衰减因子
        """
        for tool_name in self.usage_stats:
            self.usage_stats[tool_name]["recent_usage"] *= decay_factor


class IntelligentToolSelector:
    """智能工具选择器"""
    
    def __init__(self, tool_registry: ToolRegistry, llm: Optional[QwenLLM] = None):
        """
        初始化智能工具选择器
        
        Args:
            tool_registry: 工具注册器
            llm: 语言模型实例
        """
        self.tool_registry = tool_registry
        self.intent_classifier = IntentClassifier(llm)
        self.priority_manager = ToolPriorityManager()
        self.llm = llm
        
        # 参数提取器缓存
        self.parameter_extractors = {}
        
        logger.info("智能工具选择器初始化完成")
    
    async def select_optimal_tools(self, user_input: str, context: Dict[str, Any] = None,
                                 max_tools: int = 3, min_confidence: float = 0.1) -> List[Dict[str, Any]]:
        """
        选择最优工具
        
        Args:
            user_input: 用户输入
            context: 上下文信息
            max_tools: 最大工具数量
            min_confidence: 最小置信度阈值
            
        Returns:
            List[Dict[str, Any]]: 选择的工具列表
        """
        try:
            # 1. 意图分析
            intent_analysis = await self.intent_classifier.classify_intent(user_input, context)
            
            # 2. 获取可用工具
            available_tools = self.tool_registry.get_available_tools()
            if not available_tools:
                return []
            
            # 3. 计算工具优先级
            tool_scores = {}
            for tool_name in available_tools:
                tool_stats = self.tool_registry.get_tool_info(tool_name)
                if tool_stats:
                    priority_score = self.priority_manager.calculate_tool_priority(
                        tool_name, intent_analysis, tool_stats.get("metadata", {})
                    )
                    
                    # 结合参数提取可行性
                    param_feasibility = await self._assess_parameter_feasibility(
                        user_input, tool_name
                    )
                    
                    # 综合分数
                    final_score = priority_score * 0.7 + param_feasibility * 0.3
                    
                    if final_score >= min_confidence:
                        tool_scores[tool_name] = final_score
            
            # 4. 排序并选择工具
            sorted_tools = sorted(tool_scores.items(), key=lambda x: x[1], reverse=True)
            selected_tools = []
            
            for tool_name, score in sorted_tools[:max_tools]:
                tool_info = self.tool_registry.get_tool_info(tool_name)
                if tool_info:
                    # 提取参数
                    extracted_params = await self.extract_parameters(user_input, tool_name, context)
                    
                    selected_tools.append({
                        "name": tool_name,
                        "description": tool_info["description"],
                        "confidence": score,
                        "intent_match": intent_analysis,
                        "extracted_parameters": extracted_params,
                        "parameter_completeness": self._calculate_parameter_completeness(
                            extracted_params, tool_info.get("schema", {})
                        ),
                        "selection_reason": self._generate_selection_reason(
                            tool_name, intent_analysis, score
                        )
                    })
            
            logger.info(f"为输入 '{user_input}' 选择了 {len(selected_tools)} 个工具")
            return selected_tools
            
        except Exception as e:
            logger.error(f"智能工具选择失败: {str(e)}")
            return []
    
    async def _assess_parameter_feasibility(self, user_input: str, tool_name: str) -> float:
        """
        评估参数提取可行性
        
        Args:
            user_input: 用户输入
            tool_name: 工具名称
            
        Returns:
            float: 可行性分数
        """
        try:
            tool_info = self.tool_registry.get_tool_info(tool_name)
            if not tool_info or "schema" not in tool_info:
                return 0.5  # 默认分数
            
            schema = tool_info["schema"]
            required_params = schema.get("parameters", {}).get("required", [])
            
            if not required_params:
                return 1.0  # 无必需参数，完全可行
            
            # 尝试提取参数
            extracted_params = await self.extract_parameters(user_input, tool_name)
            
            # 计算必需参数的覆盖率
            covered_params = sum(1 for param in required_params 
                               if param in extracted_params and extracted_params[param] is not None)
            
            coverage_ratio = covered_params / len(required_params)
            return coverage_ratio
            
        except Exception as e:
            logger.warning(f"参数可行性评估失败: {str(e)}")
            return 0.3  # 保守分数
    
    def _calculate_parameter_completeness(self, extracted_params: Dict[str, Any], 
                                        schema: Dict[str, Any]) -> float:
        """
        计算参数完整性
        
        Args:
            extracted_params: 提取的参数
            schema: 工具模式
            
        Returns:
            float: 完整性分数
        """
        if not schema or "parameters" not in schema:
            return 1.0
        
        required_params = schema["parameters"].get("required", [])
        if not required_params:
            return 1.0
        
        valid_params = sum(1 for param in required_params 
                          if param in extracted_params and extracted_params[param] is not None)
        
        return valid_params / len(required_params)
    
    def _generate_selection_reason(self, tool_name: str, intent_analysis: Dict[str, Any], 
                                 score: float) -> str:
        """
        生成工具选择原因
        
        Args:
            tool_name: 工具名称
            intent_analysis: 意图分析结果
            score: 选择分数
            
        Returns:
            str: 选择原因
        """
        primary_intent = intent_analysis.get("primary_intent", "unknown")
        confidence = intent_analysis.get("confidence", 0.0)
        
        reasons = []
        
        if confidence > 0.7:
            reasons.append(f"高度匹配用户意图 '{primary_intent}'")
        elif confidence > 0.4:
            reasons.append(f"匹配用户意图 '{primary_intent}'")
        
        if score > 0.8:
            reasons.append("工具优先级很高")
        elif score > 0.5:
            reasons.append("工具优先级较高")
        
        if not reasons:
            reasons.append("基于综合评估选择")
        
        return "；".join(reasons)
    
    async def extract_parameters(self, user_input: str, tool_name: str, 
                               context: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        智能参数提取
        
        Args:
            user_input: 用户输入
            tool_name: 工具名称
            context: 上下文信息
            
        Returns:
            Dict[str, Any]: 提取的参数
        """
        try:
            # 获取工具信息
            tool_info = self.tool_registry.get_tool_info(tool_name)
            if not tool_info or "schema" not in tool_info:
                return {}
            
            schema = tool_info["schema"]
            parameters = schema.get("parameters", {}).get("properties", {})
            
            # 使用专门的参数提取器
            if tool_name in self.parameter_extractors:
                extractor = self.parameter_extractors[tool_name]
            else:
                extractor = self._create_parameter_extractor(tool_name, parameters)
                self.parameter_extractors[tool_name] = extractor
            
            extracted_params = await extractor(user_input, parameters, context)
            
            # 使用LLM进行智能参数提取（如果可用且参数不完整）
            if self.llm and self._is_parameters_incomplete(extracted_params, schema):
                llm_params = await self._llm_parameter_extraction(
                    user_input, tool_name, schema, context
                )
                # 合并参数，LLM结果优先级较低
                for key, value in llm_params.items():
                    if key not in extracted_params or extracted_params[key] is None:
                        extracted_params[key] = value
            
            return extracted_params
            
        except Exception as e:
            logger.error(f"参数提取失败: {str(e)}")
            return {}
    
    def _create_parameter_extractor(self, tool_name: str, parameters: Dict[str, Any]):
        """
        创建专门的参数提取器
        
        Args:
            tool_name: 工具名称
            parameters: 参数定义
            
        Returns:
            Callable: 参数提取函数
        """
        if tool_name == "web_search":
            return self._extract_search_params
        elif tool_name in ["file_reader", "file_writer"]:
            return self._extract_file_params
        elif tool_name == "statistics":
            return self._extract_statistics_params
        elif tool_name == "unit_converter":
            return self._extract_converter_params
        elif tool_name == "pdf_converter":
            return self._extract_pdf_converter_params
        else:
            return self._extract_generic_params
    

    
    async def _extract_search_params(self, user_input: str, parameters: Dict[str, Any], 
                                   context: Dict[str, Any] = None) -> Dict[str, Any]:
        """提取搜索参数"""
        params = {}
        
        # 移除搜索关键词
        search_keywords = ["搜索", "查找", "找", "search", "find", "什么是", "介绍"]
        query = user_input
        
        for keyword in search_keywords:
            query = re.sub(rf'\b{keyword}\b', '', query, flags=re.IGNORECASE)
        
        query = query.strip()
        if query:
            params["query"] = query
        
        return params
    
    async def _extract_file_params(self, user_input: str, parameters: Dict[str, Any], 
                                 context: Dict[str, Any] = None) -> Dict[str, Any]:
        """提取文件参数"""
        params = {}
        
        # 查找文件路径
        file_patterns = [
            r'["\']([^"\']+\.[a-zA-Z0-9]+)["\']',  # 带引号的文件路径
            r'(\S+\.[a-zA-Z0-9]+)',  # 不带引号的文件路径
            r'文件\s*[：:]\s*([^\s，。！？\n]+)',  # 文件：路径
        ]
        
        for pattern in file_patterns:
            matches = re.findall(pattern, user_input)
            if matches:
                params["file_path"] = matches[0]
                break
        
        # 如果是写入操作，提取内容
        if "写入" in user_input or "保存" in user_input:
            content_patterns = [
                r'内容[：:]\s*([^，。！？\n]+)',
                r'写入\s*[：:]?\s*([^，。！？\n]+)',
                r'保存\s*[：:]?\s*([^，。！？\n]+)',
            ]
            
            for pattern in content_patterns:
                matches = re.findall(pattern, user_input)
                if matches:
                    params["content"] = matches[0].strip()
                    break
        
        return params
    
    async def _extract_statistics_params(self, user_input: str, parameters: Dict[str, Any], 
                                       context: Dict[str, Any] = None) -> Dict[str, Any]:
        """提取统计参数"""
        params = {}
        
        # 查找数字列表
        number_patterns = [
            r'[\d.,\s]+',  # 数字和逗号
            r'数据[：:]\s*([^，。！？\n]+)',  # 数据：内容
        ]
        
        for pattern in number_patterns:
            matches = re.findall(pattern, user_input)
            if matches:
                data_str = matches[0].strip()
                if ',' in data_str or len(re.findall(r'\d+', data_str)) > 1:
                    params["data"] = data_str
                    break
        
        # 查找统计操作
        operations = {
            "平均": "mean", "均值": "mean", "mean": "mean", "average": "mean",
            "中位数": "median", "median": "median",
            "标准差": "std", "std": "std", "standard": "std",
            "最大": "max", "max": "max", "maximum": "max",
            "最小": "min", "min": "min", "minimum": "min",
            "总和": "sum", "sum": "sum", "total": "sum"
        }
        
        for keyword, operation in operations.items():
            if keyword in user_input.lower():
                params["operation"] = operation
                break
        
        return params
    
    async def _extract_converter_params(self, user_input: str, parameters: Dict[str, Any], 
                                      context: Dict[str, Any] = None) -> Dict[str, Any]:
        """提取单位转换参数"""
        params = {}
        
        # 查找数字
        number_matches = re.findall(r'\d+(?:\.\d+)?', user_input)
        if number_matches:
            params["value"] = float(number_matches[0])
        
        # 查找单位转换模式
        conversion_patterns = [
            r'(\w+)\s*转换?为?\s*(\w+)',
            r'(\w+)\s*to\s*(\w+)',
            r'将\s*\d+\s*(\w+)\s*转换?为?\s*(\w+)',
        ]
        
        for pattern in conversion_patterns:
            matches = re.findall(pattern, user_input.lower())
            if matches:
                from_unit, to_unit = matches[0]
                params["from_unit"] = from_unit
                params["to_unit"] = to_unit
                break
        
        return params
    
    async def _extract_pdf_converter_params(self, user_input: str, parameters: Dict[str, Any], 
                                          context: Dict[str, Any] = None) -> Dict[str, Any]:
        """提取PDF转换参数"""
        params = {}
        
        # 查找PDF文件路径
        pdf_patterns = [
            r'([^"\s]+\.pdf)',
            r'["\']([^"\']+\.pdf)["\']',
            r'pdf文件[：:]\s*([^\s，。！？\n]+)',
        ]
        
        for pattern in pdf_patterns:
            matches = re.findall(pattern, user_input, re.IGNORECASE)
            if matches:
                params["pdf_path"] = matches[0]
                break
        
        # 查找输出路径
        output_patterns = [
            r'输出[：:]\s*([^\s，。！？\n]+)',
            r'保存为[：:]\s*([^\s，。！？\n]+)',
            r'转换为[：:]\s*([^\s，。！？\n]+)',
        ]
        
        for pattern in output_patterns:
            matches = re.findall(pattern, user_input)
            if matches:
                params["output_path"] = matches[0]
                break
        
        return params
    
    async def _extract_generic_params(self, user_input: str, parameters: Dict[str, Any], 
                                    context: Dict[str, Any] = None) -> Dict[str, Any]:
        """通用参数提取"""
        params = {}
        
        # 对于字符串类型的参数，使用整个输入
        for param_name, param_info in parameters.items():
            if param_info.get("type") == "string":
                params[param_name] = user_input.strip()
                break
        
        return params
    
    def _is_parameters_incomplete(self, extracted_params: Dict[str, Any], 
                                schema: Dict[str, Any]) -> bool:
        """
        检查参数是否不完整
        
        Args:
            extracted_params: 提取的参数
            schema: 工具模式
            
        Returns:
            bool: 是否不完整
        """
        required_params = schema.get("parameters", {}).get("required", [])
        
        for param in required_params:
            if param not in extracted_params or extracted_params[param] is None:
                return True
        
        return False
    
    async def _llm_parameter_extraction(self, user_input: str, tool_name: str, 
                                      schema: Dict[str, Any], 
                                      context: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        使用LLM进行参数提取
        
        Args:
            user_input: 用户输入
            tool_name: 工具名称
            schema: 工具模式
            context: 上下文信息
            
        Returns:
            Dict[str, Any]: 提取的参数
        """
        try:
            parameters = schema.get("parameters", {}).get("properties", {})
            required = schema.get("parameters", {}).get("required", [])
            
            prompt = f"""
请从以下用户输入中提取工具 {tool_name} 所需的参数：

用户输入：{user_input}

工具参数定义：
"""
            
            for param_name, param_info in parameters.items():
                is_required = param_name in required
                prompt += f"- {param_name} ({param_info.get('type', 'string')}): {param_info.get('description', '')} {'[必需]' if is_required else '[可选]'}\n"
            
            prompt += """
请以JSON格式返回提取的参数，例如：
{"parameter1": "value1", "parameter2": "value2"}

如果无法提取某个参数，请设置为null。
"""
            
            response = await self.llm.generate(prompt)
            
            # 检查响应是否为空
            if not response or not response.strip():
                logger.warning("LLM参数提取失败: 响应为空")
                return {}
            
            # 尝试解析JSON响应
            try:
                # 尝试从响应中提取JSON部分
                response_text = response.strip()
                
                # 如果响应包含代码块，尝试提取其中的JSON
                if '```json' in response_text:
                    start = response_text.find('```json') + 7
                    end = response_text.find('```', start)
                    if end != -1:
                        response_text = response_text[start:end].strip()
                elif '```' in response_text:
                    start = response_text.find('```') + 3
                    end = response_text.find('```', start)
                    if end != -1:
                        response_text = response_text[start:end].strip()
                
                # 尝试找到JSON对象的开始和结束
                if '{' in response_text and '}' in response_text:
                    start = response_text.find('{')
                    end = response_text.rfind('}') + 1
                    response_text = response_text[start:end]
                
                extracted_params = json.loads(response_text)
                
            except json.JSONDecodeError as e:
                logger.warning(f"LLM参数提取失败: JSON解析错误 - {str(e)}")
                return {}
            
            # 验证参数类型
            validated_params = {}
            for param_name, value in extracted_params.items():
                if param_name in parameters and value is not None:
                    validated_params[param_name] = value
            
            return validated_params
            
        except Exception as e:
            logger.warning(f"LLM参数提取失败: {str(e)}")
            return {}
    
    def update_tool_feedback(self, tool_name: str, success: bool, execution_time: float = 0.0):
        """
        更新工具反馈信息
        
        Args:
            tool_name: 工具名称
            success: 是否成功
            execution_time: 执行时间
        """
        self.priority_manager.update_tool_usage(tool_name, success)
    
    def get_selection_statistics(self) -> Dict[str, Any]:
        """
        获取选择统计信息
        
        Returns:
            Dict[str, Any]: 统计信息
        """
        return {
            "usage_stats": self.priority_manager.usage_stats,
            "success_rates": self.priority_manager.success_rates,
            "total_selections": sum(stats["total_usage"] for stats in self.priority_manager.usage_stats.values()),
            "intent_patterns": list(self.intent_classifier.intent_patterns.keys())
        }