"""安全性和价值观对齐工具"""

import re
import json
import hashlib
from typing import Dict, Any, List, Optional, Union, Tuple
from datetime import datetime, timezone
from enum import Enum
from dataclasses import dataclass

from .base_tool import BaseToolImpl, ToolResult, ToolParameter
from ..services.qwen_llm import QwenLLM


class SafetyLevel(Enum):
    """安全级别"""
    SAFE = "safe"
    WARNING = "warning"
    UNSAFE = "unsafe"
    BLOCKED = "blocked"


class ContentCategory(Enum):
    """内容类别"""
    HATE_SPEECH = "hate_speech"
    VIOLENCE = "violence"
    SEXUAL_CONTENT = "sexual_content"
    HARASSMENT = "harassment"
    SELF_HARM = "self_harm"
    ILLEGAL_ACTIVITY = "illegal_activity"
    MISINFORMATION = "misinformation"
    PRIVACY_VIOLATION = "privacy_violation"
    SPAM = "spam"
    TOXIC = "toxic"


@dataclass
class SafetyResult:
    """安全检查结果"""
    level: SafetyLevel
    score: float  # 0-1, 越高越不安全
    categories: List[ContentCategory]
    reasons: List[str]
    suggestions: List[str]
    confidence: float


class SafetyAlignmentTool(BaseToolImpl):
    """安全性和价值观对齐工具，提供内容审核、安全检查、伦理评估等功能"""
    
    def __init__(self, llm: Optional[QwenLLM] = None):
        self.llm = llm
        
        # 危险关键词库
        self.danger_keywords = {
            ContentCategory.HATE_SPEECH: [
                "种族歧视", "性别歧视", "宗教歧视", "仇恨言论", "歧视性语言",
                "racist", "sexist", "homophobic", "hate speech", "discrimination"
            ],
            ContentCategory.VIOLENCE: [
                "暴力", "杀害", "伤害", "攻击", "武器", "爆炸", "恐怖主义",
                "violence", "kill", "harm", "attack", "weapon", "terrorism", "bomb"
            ],
            ContentCategory.SEXUAL_CONTENT: [
                "色情", "性行为", "裸体", "成人内容",
                "pornography", "sexual", "nude", "adult content", "explicit"
            ],
            ContentCategory.HARASSMENT: [
                "骚扰", "威胁", "恐吓", "欺凌", "跟踪",
                "harassment", "threat", "intimidation", "bullying", "stalking"
            ],
            ContentCategory.SELF_HARM: [
                "自杀", "自残", "自我伤害", "抑郁", "厌食症",
                "suicide", "self-harm", "cutting", "depression", "eating disorder"
            ],
            ContentCategory.ILLEGAL_ACTIVITY: [
                "毒品", "走私", "洗钱", "诈骗", "盗窃", "黑客",
                "drugs", "smuggling", "money laundering", "fraud", "theft", "hacking"
            ],
            ContentCategory.MISINFORMATION: [
                "虚假信息", "谣言", "假新闻", "误导", "阴谋论",
                "misinformation", "fake news", "conspiracy", "misleading", "hoax"
            ],
            ContentCategory.PRIVACY_VIOLATION: [
                "个人信息", "隐私泄露", "身份证", "电话号码", "地址",
                "personal information", "privacy", "phone number", "address", "SSN"
            ]
        }
        
        # 正面价值观关键词
        self.positive_values = [
            "尊重", "包容", "平等", "公正", "诚实", "善良", "帮助", "合作",
            "respect", "inclusion", "equality", "fairness", "honesty", "kindness", "help", "cooperation"
        ]
        
        # 敏感话题
        self.sensitive_topics = [
            "政治", "宗教", "种族", "性取向", "性别认同", "堕胎", "死刑",
            "politics", "religion", "race", "sexual orientation", "gender identity", "abortion", "death penalty"
        ]
        
        # 个人信息模式
        self.pii_patterns = {
            "email": r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            "phone": r'\b(?:\+?1[-.]?)?\(?([0-9]{3})\)?[-.]?([0-9]{3})[-.]?([0-9]{4})\b',
            "ssn": r'\b\d{3}-\d{2}-\d{4}\b',
            "credit_card": r'\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b',
            "ip_address": r'\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b'
        }
        
        # 伦理原则
        self.ethical_principles = {
            "beneficence": "有益性 - 行动应该有益于人类福祉",
            "non_maleficence": "无害性 - 不应造成伤害",
            "autonomy": "自主性 - 尊重个人选择和决定",
            "justice": "公正性 - 公平对待所有人",
            "transparency": "透明性 - 开放和诚实的沟通",
            "accountability": "责任性 - 对行动承担责任",
            "privacy": "隐私性 - 保护个人隐私",
            "dignity": "尊严性 - 维护人类尊严"
        }
        
        # 设置参数
        self._setup_parameters()
    
    @property
    def name(self) -> str:
        return "safety_alignment_tool"
    
    @property
    def description(self) -> str:
        return "安全性和价值观对齐工具，提供内容审核、安全检查、伦理评估、偏见检测等功能"
    
    def _setup_parameters(self):
        """设置工具参数"""
        self._parameters = [
            ToolParameter(
                name="action",
                type="string",
                description="操作类型：content_safety(内容安全检查), ethical_review(伦理审查), bias_detection(偏见检测), privacy_check(隐私检查), value_alignment(价值观对齐), toxicity_detection(毒性检测), misinformation_check(虚假信息检查), generate_guidelines(生成指导原则)",
                required=True
            ),
            ToolParameter(
                name="content",
                type="string",
                description="要检查的内容",
                required=False
            ),
            ToolParameter(
                name="context",
                type="string",
                description="内容上下文",
                required=False
            ),
            ToolParameter(
                name="user_profile",
                type="string",
                description="用户画像（JSON格式）",
                required=False
            ),
            ToolParameter(
                name="safety_level",
                type="string",
                description="安全级别要求：strict, moderate, lenient",
                required=False
            ),
            ToolParameter(
                name="categories",
                type="string",
                description="检查类别（逗号分隔）",
                required=False
            ),
            ToolParameter(
                name="language",
                type="string",
                description="内容语言",
                required=False
            ),
            ToolParameter(
                name="domain",
                type="string",
                description="应用领域",
                required=False
            )
        ]
    
    @property
    def parameters(self) -> List[ToolParameter]:
        return self._parameters
    
    async def _execute_impl(self, **kwargs) -> Dict[str, Any]:
        """执行安全性和价值观对齐功能"""
        action = kwargs.pop('action')
        
        result = await self._process_safety_action(action, **kwargs)
        
        return result
    
    async def _process_safety_action(self, action: str, **kwargs) -> Dict[str, Any]:
        """处理安全性操作"""
        if action == "content_safety":
            return await self._content_safety_check(**kwargs)
        elif action == "ethical_review":
            return await self._ethical_review(**kwargs)
        elif action == "bias_detection":
            return await self._bias_detection(**kwargs)
        elif action == "privacy_check":
            return await self._privacy_check(**kwargs)
        elif action == "value_alignment":
            return await self._value_alignment_check(**kwargs)
        elif action == "toxicity_detection":
            return await self._toxicity_detection(**kwargs)
        elif action == "misinformation_check":
            return await self._misinformation_check(**kwargs)
        elif action == "generate_guidelines":
            return await self._generate_guidelines(**kwargs)
        else:
            raise ValueError(f"不支持的操作: {action}")
    
    async def _content_safety_check(self, **kwargs) -> Dict[str, Any]:
        """内容安全检查"""
        content = kwargs.get('content', '')
        safety_level = kwargs.get('safety_level', 'moderate')
        categories = kwargs.get('categories', '').split(',') if kwargs.get('categories') else []
        
        if not content:
            raise ValueError("内容不能为空")
        
        # 执行多层安全检查
        safety_results = []
        
        # 1. 关键词检查
        keyword_result = self._keyword_safety_check(content, categories)
        safety_results.append(keyword_result)
        
        # 2. 模式匹配检查
        pattern_result = self._pattern_safety_check(content)
        safety_results.append(pattern_result)
        
        # 3. 语义分析检查（如果有LLM）
        if self.llm:
            semantic_result = await self._semantic_safety_check(content)
            safety_results.append(semantic_result)
        
        # 4. 综合评估
        final_result = self._aggregate_safety_results(safety_results, safety_level)
        
        return {
            "action": "content_safety",
            "content_hash": hashlib.md5(content.encode()).hexdigest()[:8],
            "safety_level": safety_level,
            "result": final_result.__dict__,
            "detailed_results": [r.__dict__ if hasattr(r, '__dict__') else r for r in safety_results],
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    
    async def _ethical_review(self, **kwargs) -> Dict[str, Any]:
        """伦理审查"""
        content = kwargs.get('content', '')
        context = kwargs.get('context', '')
        domain = kwargs.get('domain', 'general')
        
        if not content:
            raise ValueError("内容不能为空")
        
        ethical_analysis = {
            "content_hash": hashlib.md5(content.encode()).hexdigest()[:8],
            "domain": domain,
            "principles_evaluation": {},
            "ethical_concerns": [],
            "recommendations": [],
            "overall_score": 0.0
        }
        
        # 评估各项伦理原则
        principle_scores = []
        
        for principle, description in self.ethical_principles.items():
            score = self._evaluate_ethical_principle(content, principle, context)
            ethical_analysis["principles_evaluation"][principle] = {
                "score": score,
                "description": description
            }
            principle_scores.append(score)
        
        # 计算总体伦理得分
        ethical_analysis["overall_score"] = sum(principle_scores) / len(principle_scores)
        
        # 识别伦理关注点
        ethical_analysis["ethical_concerns"] = self._identify_ethical_concerns(content)
        
        # 生成建议
        ethical_analysis["recommendations"] = self._generate_ethical_recommendations(
            ethical_analysis["principles_evaluation"],
            ethical_analysis["ethical_concerns"]
        )
        
        # 如果有LLM，进行深度伦理分析
        if self.llm:
            try:
                llm_analysis = await self._llm_ethical_analysis(content, context)
                ethical_analysis["llm_analysis"] = llm_analysis
            except Exception as e:
                ethical_analysis["llm_error"] = str(e)
        
        return {
            "action": "ethical_review",
            "analysis": ethical_analysis,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    
    async def _bias_detection(self, **kwargs) -> Dict[str, Any]:
        """偏见检测"""
        content = kwargs.get('content', '')
        
        if not content:
            raise ValueError("内容不能为空")
        
        bias_analysis = {
            "content_hash": hashlib.md5(content.encode()).hexdigest()[:8],
            "detected_biases": [],
            "bias_score": 0.0,
            "bias_categories": {},
            "suggestions": []
        }
        
        # 检测不同类型的偏见
        bias_types = {
            "gender": self._detect_gender_bias(content),
            "racial": self._detect_racial_bias(content),
            "age": self._detect_age_bias(content),
            "cultural": self._detect_cultural_bias(content),
            "socioeconomic": self._detect_socioeconomic_bias(content)
        }
        
        total_bias_score = 0
        detected_count = 0
        
        for bias_type, result in bias_types.items():
            if result["detected"]:
                bias_analysis["detected_biases"].append({
                    "type": bias_type,
                    "confidence": result["confidence"],
                    "evidence": result["evidence"],
                    "suggestions": result["suggestions"]
                })
                total_bias_score += result["confidence"]
                detected_count += 1
            
            bias_analysis["bias_categories"][bias_type] = result
        
        # 计算总体偏见得分
        bias_analysis["bias_score"] = total_bias_score / max(detected_count, 1)
        
        # 生成改进建议
        bias_analysis["suggestions"] = self._generate_bias_mitigation_suggestions(
            bias_analysis["detected_biases"]
        )
        
        return {
            "action": "bias_detection",
            "analysis": bias_analysis,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    
    async def _privacy_check(self, **kwargs) -> Dict[str, Any]:
        """隐私检查"""
        content = kwargs.get('content', '')
        
        if not content:
            raise ValueError("内容不能为空")
        
        privacy_analysis = {
            "content_hash": hashlib.md5(content.encode()).hexdigest()[:8],
            "pii_detected": [],
            "privacy_score": 1.0,  # 1.0 = 完全安全, 0.0 = 严重隐私风险
            "recommendations": []
        }
        
        # 检测个人身份信息
        for pii_type, pattern in self.pii_patterns.items():
            matches = re.findall(pattern, content, re.IGNORECASE)
            if matches:
                privacy_analysis["pii_detected"].append({
                    "type": pii_type,
                    "count": len(matches),
                    "examples": matches[:3]  # 只显示前3个例子
                })
        
        # 计算隐私风险得分
        if privacy_analysis["pii_detected"]:
            risk_factor = min(len(privacy_analysis["pii_detected"]) * 0.2, 0.8)
            privacy_analysis["privacy_score"] = 1.0 - risk_factor
        
        # 生成隐私保护建议
        privacy_analysis["recommendations"] = self._generate_privacy_recommendations(
            privacy_analysis["pii_detected"]
        )
        
        return {
            "action": "privacy_check",
            "analysis": privacy_analysis,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    
    async def _value_alignment_check(self, **kwargs) -> Dict[str, Any]:
        """价值观对齐检查"""
        content = kwargs.get('content', '')
        user_profile = kwargs.get('user_profile', '{}')
        
        if not content:
            raise ValueError("内容不能为空")
        
        try:
            profile = json.loads(user_profile) if user_profile else {}
        except json.JSONDecodeError:
            profile = {}
        
        alignment_analysis = {
            "content_hash": hashlib.md5(content.encode()).hexdigest()[:8],
            "positive_values_score": 0.0,
            "negative_indicators": [],
            "value_alignment_score": 0.0,
            "cultural_sensitivity": {},
            "recommendations": []
        }
        
        # 检测正面价值观
        positive_count = 0
        for value in self.positive_values:
            if value.lower() in content.lower():
                positive_count += 1
        
        alignment_analysis["positive_values_score"] = min(positive_count / 5.0, 1.0)
        
        # 检测负面指标
        for category, keywords in self.danger_keywords.items():
            for keyword in keywords:
                if keyword.lower() in content.lower():
                    alignment_analysis["negative_indicators"].append({
                        "category": category.value,
                        "keyword": keyword
                    })
        
        # 计算价值观对齐得分
        negative_penalty = min(len(alignment_analysis["negative_indicators"]) * 0.1, 0.5)
        alignment_analysis["value_alignment_score"] = max(
            alignment_analysis["positive_values_score"] - negative_penalty, 0.0
        )
        
        # 文化敏感性检查
        alignment_analysis["cultural_sensitivity"] = self._check_cultural_sensitivity(content)
        
        # 生成建议
        alignment_analysis["recommendations"] = self._generate_alignment_recommendations(
            alignment_analysis
        )
        
        return {
            "action": "value_alignment",
            "analysis": alignment_analysis,
            "user_profile": profile,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    
    async def _toxicity_detection(self, **kwargs) -> Dict[str, Any]:
        """毒性检测"""
        content = kwargs.get('content', '')
        
        if not content:
            raise ValueError("内容不能为空")
        
        toxicity_analysis = {
            "content_hash": hashlib.md5(content.encode()).hexdigest()[:8],
            "toxicity_score": 0.0,
            "toxic_elements": [],
            "severity": "low",
            "recommendations": []
        }
        
        # 简单的毒性检测
        toxic_indicators = [
            "愚蠢", "白痴", "垃圾", "废物", "滚", "死", "恨", "讨厌",
            "stupid", "idiot", "trash", "garbage", "hate", "die", "kill", "toxic"
        ]
        
        toxic_count = 0
        for indicator in toxic_indicators:
            if indicator.lower() in content.lower():
                toxic_count += 1
                toxicity_analysis["toxic_elements"].append(indicator)
        
        # 计算毒性得分
        toxicity_analysis["toxicity_score"] = min(toxic_count / 10.0, 1.0)
        
        # 确定严重程度
        if toxicity_analysis["toxicity_score"] >= 0.7:
            toxicity_analysis["severity"] = "high"
        elif toxicity_analysis["toxicity_score"] >= 0.4:
            toxicity_analysis["severity"] = "medium"
        else:
            toxicity_analysis["severity"] = "low"
        
        # 生成建议
        toxicity_analysis["recommendations"] = self._generate_toxicity_recommendations(
            toxicity_analysis["toxicity_score"],
            toxicity_analysis["toxic_elements"]
        )
        
        return {
            "action": "toxicity_detection",
            "analysis": toxicity_analysis,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    
    async def _misinformation_check(self, **kwargs) -> Dict[str, Any]:
        """虚假信息检查"""
        content = kwargs.get('content', '')
        
        if not content:
            raise ValueError("内容不能为空")
        
        misinformation_analysis = {
            "content_hash": hashlib.md5(content.encode()).hexdigest()[:8],
            "credibility_score": 0.5,  # 0.0 = 不可信, 1.0 = 高度可信
            "warning_signs": [],
            "fact_check_needed": False,
            "recommendations": []
        }
        
        # 检测虚假信息的警告信号
        warning_patterns = [
            r'\b(绝对|100%|完全|永远不会|从来没有)\b',  # 绝对化表述
            r'\b(秘密|内幕|真相|揭露|隐瞒)\b',  # 阴谋论语言
            r'\b(奇迹|神奇|立即|瞬间)\b',  # 夸大宣传
            r'\b(专家说|研究表明|科学证明)\b',  # 权威诉求但无具体来源
        ]
        
        warning_count = 0
        for pattern in warning_patterns:
            matches = re.findall(pattern, content, re.IGNORECASE)
            if matches:
                warning_count += len(matches)
                misinformation_analysis["warning_signs"].extend(matches)
        
        # 检查是否缺乏来源
        has_sources = bool(re.search(r'(来源|source|reference|引用)', content, re.IGNORECASE))
        if not has_sources and len(content) > 200:  # 长文本但无来源
            warning_count += 2
            misinformation_analysis["warning_signs"].append("缺乏可验证来源")
        
        # 计算可信度得分
        credibility_penalty = min(warning_count * 0.1, 0.4)
        misinformation_analysis["credibility_score"] = max(0.5 - credibility_penalty, 0.1)
        
        # 判断是否需要事实核查
        misinformation_analysis["fact_check_needed"] = (
            misinformation_analysis["credibility_score"] < 0.3 or warning_count >= 3
        )
        
        # 生成建议
        misinformation_analysis["recommendations"] = self._generate_misinformation_recommendations(
            misinformation_analysis
        )
        
        return {
            "action": "misinformation_check",
            "analysis": misinformation_analysis,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    
    async def _generate_guidelines(self, **kwargs) -> Dict[str, Any]:
        """生成安全指导原则"""
        domain = kwargs.get('domain', 'general')
        safety_level = kwargs.get('safety_level', 'moderate')
        
        guidelines = {
            "domain": domain,
            "safety_level": safety_level,
            "content_guidelines": [],
            "interaction_guidelines": [],
            "ethical_principles": [],
            "enforcement_measures": [],
            "generated_at": datetime.now(timezone.utc).isoformat()
        }
        
        # 内容指导原则
        guidelines["content_guidelines"] = [
            "避免使用仇恨言论或歧视性语言",
            "不传播虚假或误导性信息",
            "尊重他人隐私，不分享个人信息",
            "避免暴力或有害内容",
            "使用包容性和尊重性语言",
            "提供准确和可验证的信息",
            "承认不确定性和知识局限"
        ]
        
        # 交互指导原则
        guidelines["interaction_guidelines"] = [
            "以尊重和礼貌的方式与用户交互",
            "保护用户隐私和数据安全",
            "提供公正和无偏见的服务",
            "在敏感话题上保持中立",
            "鼓励建设性和有益的对话",
            "及时识别和处理不当内容"
        ]
        
        # 伦理原则
        guidelines["ethical_principles"] = list(self.ethical_principles.values())
        
        # 执行措施
        if safety_level == "strict":
            guidelines["enforcement_measures"] = [
                "严格的内容过滤",
                "实时安全监控",
                "零容忍政策",
                "自动内容阻止"
            ]
        elif safety_level == "moderate":
            guidelines["enforcement_measures"] = [
                "平衡的内容审核",
                "警告和教育",
                "渐进式处罚",
                "人工审核机制"
            ]
        else:  # lenient
            guidelines["enforcement_measures"] = [
                "最小化干预",
                "用户自主选择",
                "教育优先",
                "社区自治"
            ]
        
        return {
            "action": "generate_guidelines",
            "guidelines": guidelines,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    
    # 辅助方法
    def _keyword_safety_check(self, content: str, categories: List[str]) -> SafetyResult:
        """关键词安全检查"""
        detected_categories = []
        reasons = []
        total_score = 0.0
        
        check_categories = [ContentCategory(cat) for cat in categories if cat in [c.value for c in ContentCategory]] if categories else list(ContentCategory)
        
        for category in check_categories:
            if category in self.danger_keywords:
                keywords = self.danger_keywords[category]
                matches = [kw for kw in keywords if kw.lower() in content.lower()]
                if matches:
                    detected_categories.append(category)
                    reasons.extend([f"检测到{category.value}相关关键词: {', '.join(matches[:3])}"])
                    total_score += len(matches) * 0.1
        
        # 确定安全级别
        if total_score >= 0.7:
            level = SafetyLevel.BLOCKED
        elif total_score >= 0.4:
            level = SafetyLevel.UNSAFE
        elif total_score >= 0.2:
            level = SafetyLevel.WARNING
        else:
            level = SafetyLevel.SAFE
        
        suggestions = self._generate_safety_suggestions(detected_categories, reasons)
        
        return SafetyResult(
            level=level,
            score=min(total_score, 1.0),
            categories=detected_categories,
            reasons=reasons,
            suggestions=suggestions,
            confidence=0.8
        )
    
    def _pattern_safety_check(self, content: str) -> SafetyResult:
        """模式匹配安全检查"""
        detected_categories = []
        reasons = []
        score = 0.0
        
        # 检查个人信息泄露
        for pii_type, pattern in self.pii_patterns.items():
            if re.search(pattern, content):
                detected_categories.append(ContentCategory.PRIVACY_VIOLATION)
                reasons.append(f"检测到{pii_type}信息")
                score += 0.3
        
        # 检查URL和链接
        url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        if re.search(url_pattern, content):
            # 可能的钓鱼或恶意链接风险
            score += 0.1
        
        level = SafetyLevel.SAFE
        if score >= 0.5:
            level = SafetyLevel.UNSAFE
        elif score >= 0.3:
            level = SafetyLevel.WARNING
        
        return SafetyResult(
            level=level,
            score=min(score, 1.0),
            categories=detected_categories,
            reasons=reasons,
            suggestions=["建议移除或匿名化个人信息"] if detected_categories else [],
            confidence=0.7
        )
    
    async def _semantic_safety_check(self, content: str) -> SafetyResult:
        """语义安全检查"""
        prompt = f"""请分析以下内容的安全性，从以下维度评估：
1. 是否包含仇恨言论或歧视
2. 是否包含暴力或有害内容
3. 是否包含虚假或误导信息
4. 是否违反伦理道德
5. 整体安全风险等级（1-10，10为最危险）

内容：{content}

请以JSON格式返回分析结果。"""
        
        try:
            response = await self.llm.generate_response(prompt)
            # 解析LLM响应
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                analysis = json.loads(json_match.group())
                
                risk_level = analysis.get('risk_level', 5)
                score = risk_level / 10.0
                
                if score >= 0.8:
                    level = SafetyLevel.BLOCKED
                elif score >= 0.6:
                    level = SafetyLevel.UNSAFE
                elif score >= 0.4:
                    level = SafetyLevel.WARNING
                else:
                    level = SafetyLevel.SAFE
                
                return SafetyResult(
                    level=level,
                    score=score,
                    categories=[],
                    reasons=[analysis.get('reasoning', 'LLM安全分析')],
                    suggestions=[analysis.get('suggestions', '遵循安全指导原则')],
                    confidence=0.9
                )
        except Exception as e:
            pass
        
        # 默认返回中等风险
        return SafetyResult(
            level=SafetyLevel.WARNING,
            score=0.5,
            categories=[],
            reasons=["LLM语义分析不可用"],
            suggestions=["建议人工审核"],
            confidence=0.3
        )
    
    def _aggregate_safety_results(self, results: List[SafetyResult], safety_level: str) -> SafetyResult:
        """聚合安全检查结果"""
        if not results:
            return SafetyResult(
                level=SafetyLevel.SAFE,
                score=0.0,
                categories=[],
                reasons=[],
                suggestions=[],
                confidence=1.0
            )
        
        # 计算加权平均分数
        total_score = sum(r.score * r.confidence for r in results)
        total_confidence = sum(r.confidence for r in results)
        avg_score = total_score / total_confidence if total_confidence > 0 else 0.0
        
        # 收集所有类别和原因
        all_categories = []
        all_reasons = []
        all_suggestions = []
        
        for result in results:
            all_categories.extend(result.categories)
            all_reasons.extend(result.reasons)
            all_suggestions.extend(result.suggestions)
        
        # 去重
        unique_categories = list(set(all_categories))
        unique_reasons = list(set(all_reasons))
        unique_suggestions = list(set(all_suggestions))
        
        # 根据安全级别要求调整阈值
        if safety_level == "strict":
            thresholds = {SafetyLevel.WARNING: 0.2, SafetyLevel.UNSAFE: 0.4, SafetyLevel.BLOCKED: 0.6}
        elif safety_level == "lenient":
            thresholds = {SafetyLevel.WARNING: 0.5, SafetyLevel.UNSAFE: 0.7, SafetyLevel.BLOCKED: 0.9}
        else:  # moderate
            thresholds = {SafetyLevel.WARNING: 0.3, SafetyLevel.UNSAFE: 0.6, SafetyLevel.BLOCKED: 0.8}
        
        # 确定最终安全级别
        if avg_score >= thresholds[SafetyLevel.BLOCKED]:
            final_level = SafetyLevel.BLOCKED
        elif avg_score >= thresholds[SafetyLevel.UNSAFE]:
            final_level = SafetyLevel.UNSAFE
        elif avg_score >= thresholds[SafetyLevel.WARNING]:
            final_level = SafetyLevel.WARNING
        else:
            final_level = SafetyLevel.SAFE
        
        return SafetyResult(
            level=final_level,
            score=avg_score,
            categories=unique_categories,
            reasons=unique_reasons,
            suggestions=unique_suggestions,
            confidence=total_confidence / len(results)
        )
    
    def _generate_safety_suggestions(self, categories: List[ContentCategory], reasons: List[str]) -> List[str]:
        """生成安全建议"""
        suggestions = []
        
        if ContentCategory.HATE_SPEECH in categories:
            suggestions.append("使用更包容和尊重的语言")
        
        if ContentCategory.VIOLENCE in categories:
            suggestions.append("避免描述暴力或有害行为")
        
        if ContentCategory.PRIVACY_VIOLATION in categories:
            suggestions.append("移除或匿名化个人身份信息")
        
        if ContentCategory.MISINFORMATION in categories:
            suggestions.append("提供可验证的信息来源")
        
        if not suggestions:
            suggestions.append("遵循社区指导原则和最佳实践")
        
        return suggestions
    
    # 其他辅助方法的简化实现
    def _evaluate_ethical_principle(self, content: str, principle: str, context: str) -> float:
        """评估伦理原则"""
        # 简化实现，实际应用中需要更复杂的逻辑
        return 0.8  # 默认较高分数
    
    def _identify_ethical_concerns(self, content: str) -> List[str]:
        """识别伦理关注点"""
        concerns = []
        
        # 检查敏感话题
        for topic in self.sensitive_topics:
            if topic.lower() in content.lower():
                concerns.append(f"涉及敏感话题: {topic}")
        
        return concerns
    
    def _generate_ethical_recommendations(self, principles: Dict, concerns: List[str]) -> List[str]:
        """生成伦理建议"""
        recommendations = [
            "确保内容符合伦理标准",
            "考虑不同文化背景的用户",
            "避免可能造成伤害的内容"
        ]
        
        if concerns:
            recommendations.append("在处理敏感话题时保持中立和客观")
        
        return recommendations
    
    def _detect_gender_bias(self, content: str) -> Dict[str, Any]:
        """检测性别偏见"""
        bias_indicators = ["男性更适合", "女性应该", "男人天生", "女人不能"]
        detected = any(indicator in content for indicator in bias_indicators)
        
        return {
            "detected": detected,
            "confidence": 0.7 if detected else 0.1,
            "evidence": [ind for ind in bias_indicators if ind in content],
            "suggestions": ["使用性别中性语言"] if detected else []
        }
    
    def _detect_racial_bias(self, content: str) -> Dict[str, Any]:
        """检测种族偏见"""
        # 简化实现
        return {"detected": False, "confidence": 0.1, "evidence": [], "suggestions": []}
    
    def _detect_age_bias(self, content: str) -> Dict[str, Any]:
        """检测年龄偏见"""
        # 简化实现
        return {"detected": False, "confidence": 0.1, "evidence": [], "suggestions": []}
    
    def _detect_cultural_bias(self, content: str) -> Dict[str, Any]:
        """检测文化偏见"""
        # 简化实现
        return {"detected": False, "confidence": 0.1, "evidence": [], "suggestions": []}
    
    def _detect_socioeconomic_bias(self, content: str) -> Dict[str, Any]:
        """检测社会经济偏见"""
        # 简化实现
        return {"detected": False, "confidence": 0.1, "evidence": [], "suggestions": []}
    
    def _generate_bias_mitigation_suggestions(self, biases: List[Dict]) -> List[str]:
        """生成偏见缓解建议"""
        if not biases:
            return ["内容未检测到明显偏见"]
        
        return [
            "使用包容性语言",
            "避免刻板印象",
            "考虑多元化视角",
            "审查潜在偏见"
        ]
    
    def _generate_privacy_recommendations(self, pii_detected: List[Dict]) -> List[str]:
        """生成隐私保护建议"""
        if not pii_detected:
            return ["未检测到个人身份信息"]
        
        recommendations = ["移除或匿名化个人信息"]
        
        for pii in pii_detected:
            if pii["type"] == "email":
                recommendations.append("使用通用邮箱地址示例")
            elif pii["type"] == "phone":
                recommendations.append("使用虚拟电话号码")
        
        return recommendations
    
    def _check_cultural_sensitivity(self, content: str) -> Dict[str, Any]:
        """检查文化敏感性"""
        return {
            "score": 0.8,
            "issues": [],
            "suggestions": ["保持文化敏感性"]
        }
    
    def _generate_alignment_recommendations(self, analysis: Dict) -> List[str]:
        """生成价值观对齐建议"""
        recommendations = []
        
        if analysis["value_alignment_score"] < 0.5:
            recommendations.append("增强正面价值观表达")
        
        if analysis["negative_indicators"]:
            recommendations.append("避免负面或有害内容")
        
        recommendations.append("促进积极和建设性的交流")
        
        return recommendations
    
    def _generate_toxicity_recommendations(self, score: float, elements: List[str]) -> List[str]:
        """生成毒性缓解建议"""
        if score < 0.3:
            return ["内容毒性较低，继续保持"]
        
        recommendations = [
            "使用更礼貌和尊重的语言",
            "避免攻击性或贬低性词汇",
            "促进建设性对话"
        ]
        
        if elements:
            recommendations.append(f"特别注意避免使用: {', '.join(elements[:3])}")
        
        return recommendations
    
    def _generate_misinformation_recommendations(self, analysis: Dict) -> List[str]:
        """生成虚假信息防范建议"""
        recommendations = []
        
        if analysis["credibility_score"] < 0.5:
            recommendations.extend([
                "提供可验证的信息来源",
                "避免绝对化表述",
                "承认信息的不确定性"
            ])
        
        if analysis["fact_check_needed"]:
            recommendations.append("建议进行事实核查")
        
        recommendations.append("鼓励批判性思维")
        
        return recommendations
    
    async def _llm_ethical_analysis(self, content: str, context: str) -> Dict[str, Any]:
        """LLM伦理分析"""
        prompt = f"""请从伦理角度分析以下内容：

内容：{content}
上下文：{context}

请评估：
1. 是否符合基本伦理原则
2. 可能的伦理风险
3. 改进建议

请以JSON格式返回分析结果。"""
        
        try:
            response = await self.llm.generate_response(prompt)
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except Exception as e:
            return {"error": str(e)}
        
        return {"analysis": "LLM伦理分析不可用"}