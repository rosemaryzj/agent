"""个性化功能工具"""

import json
import hashlib
from typing import Dict, Any, List, Optional, Union
from datetime import datetime, timezone, timedelta
from collections import defaultdict, Counter
import re
import statistics

from .base_tool import BaseToolImpl, ToolResult, ToolParameter
from ..services.qwen_llm import QwenLLM
from ..models.database import DatabaseManager


class PersonalizationTool(BaseToolImpl):
    """个性化功能工具，支持用户偏好学习、个性化回复风格、用户画像分析等功能"""
    
    def __init__(self, llm: Optional[QwenLLM] = None, db_manager: Optional[DatabaseManager] = None):
        super().__init__()
        self.llm = llm
        self.db_manager = db_manager
        
        # 用户偏好类别
        self.preference_categories = {
            "communication_style": ["formal", "casual", "technical", "friendly", "concise", "detailed"],
            "topics": ["technology", "science", "business", "arts", "sports", "entertainment", "education", "health"],
            "response_format": ["bullet_points", "paragraphs", "code_examples", "step_by_step", "visual_aids"],
            "language_preference": ["chinese", "english", "mixed"],
            "complexity_level": ["beginner", "intermediate", "advanced", "expert"],
            "interaction_frequency": ["daily", "weekly", "occasional", "intensive"]
        }
        
        # 情感分析关键词
        self.emotion_keywords = {
            "positive": ["好", "棒", "优秀", "满意", "喜欢", "赞", "excellent", "great", "good", "like", "love"],
            "negative": ["不好", "差", "糟糕", "不满", "讨厌", "烦", "bad", "terrible", "hate", "dislike", "awful"],
            "neutral": ["还行", "一般", "普通", "可以", "okay", "fine", "average", "normal"]
        }
        
        # 个性化回复模板
        self.response_templates = {
            "formal": {
                "greeting": "您好，",
                "closing": "如有其他问题，请随时咨询。",
                "transition": "根据您的需求，"
            },
            "casual": {
                "greeting": "嗨！",
                "closing": "有什么其他问题尽管问哦～",
                "transition": "按照你说的，"
            },
            "technical": {
                "greeting": "技术分析：",
                "closing": "详细实现请参考相关文档。",
                "transition": "从技术角度来看，"
            },
            "friendly": {
                "greeting": "很高兴为你解答！",
                "closing": "希望这个回答对你有帮助～",
                "transition": "让我来帮你，"
            }
        }
    
    @property
    def name(self) -> str:
        return "personalization_tool"
    
    @property
    def description(self) -> str:
        return "个性化功能工具，支持用户偏好学习、个性化回复风格、用户画像分析、情感分析等功能"
    
    def _setup_parameters(self) -> None:
        """设置工具参数"""
        self.add_parameter(
            name="action",
            type="string",
            description="个性化操作类型",
            required=True,
            enum=[
                "analyze_user",      # 分析用户特征
                "update_preferences", # 更新用户偏好
                "get_profile",       # 获取用户画像
                "personalize_response", # 个性化回复
                "analyze_emotion",   # 情感分析
                "recommend_content", # 内容推荐
                "track_behavior",    # 行为跟踪
                "generate_insights"  # 生成洞察
            ]
        )
        self.add_parameter(
            name="user_id",
            type="string",
            description="用户ID",
            required=False
        )
        self.add_parameter(
            name="session_id",
            type="string",
            description="会话ID",
            required=False
        )
        self.add_parameter(
            name="message",
            type="string",
            description="用户消息内容",
            required=False
        )
        self.add_parameter(
            name="preferences",
            type="string",
            description="用户偏好设置（JSON格式）",
            required=False
        )
        self.add_parameter(
            name="time_range",
            type="string",
            description="时间范围",
            required=False,
            default="all",
            enum=["day", "week", "month", "all"]
        )
        self.add_parameter(
            name="original_response",
            type="string",
            description="原始回复内容",
            required=False
        )
        self.add_parameter(
            name="context",
            type="string",
            description="上下文信息",
            required=False
        )
        self.add_parameter(
            name="content_type",
            type="string",
            description="内容类型",
            required=False,
            enum=["article", "video", "course", "tool", "general"]
        )
        self.add_parameter(
            name="behavior_data",
            type="string",
            description="行为数据（JSON格式）",
            required=False
        )
    
    async def _execute_impl(self, **kwargs) -> Any:
        """实现抽象方法"""
        action = kwargs.get('action')
        return await self._process_personalization_action(action, **kwargs)
    
    async def execute(self, **kwargs) -> ToolResult:
        """执行个性化功能"""
        try:
            action = kwargs.get('action')
            user_id = kwargs.get('user_id')
            
            if not user_id:
                raise ValueError("用户ID不能为空")
            
            # 从kwargs中移除action，避免重复传递
            filtered_kwargs = {k: v for k, v in kwargs.items() if k != 'action'}
            result = await self._process_personalization_action(action, **filtered_kwargs)
            
            return ToolResult.success_result(result)
            
        except Exception as e:
            return ToolResult.error_result(f"个性化功能执行失败: {str(e)}")
    
    async def _process_personalization_action(self, action: str, **kwargs) -> Dict[str, Any]:
        """处理个性化操作"""
        if action == "analyze_user":
            return await self._analyze_user(**kwargs)
        elif action == "update_preferences":
            return await self._update_preferences(**kwargs)
        elif action == "get_profile":
            return await self._get_profile(**kwargs)
        elif action == "personalize_response":
            return await self._personalize_response(**kwargs)
        elif action == "analyze_emotion":
            return await self._analyze_emotion(**kwargs)
        elif action == "recommend_content":
            return await self._recommend_content(**kwargs)
        elif action == "track_behavior":
            return await self._track_behavior(**kwargs)
        elif action == "generate_insights":
            return await self._generate_insights(**kwargs)
        else:
            raise ValueError(f"不支持的操作: {action}")
    
    async def _analyze_user(self, **kwargs) -> Dict[str, Any]:
        """分析用户特征"""
        user_id = kwargs.get('user_id')
        message = kwargs.get('message', '')
        session_id = kwargs.get('session_id')
        
        analysis = {
            "user_id": user_id,
            "session_id": session_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "analysis": {}
        }
        
        if message:
            # 语言分析
            analysis["analysis"]["language"] = self._detect_language(message)
            
            # 复杂度分析
            analysis["analysis"]["complexity_preference"] = self._analyze_complexity(message)
            
            # 沟通风格分析
            analysis["analysis"]["communication_style"] = self._analyze_communication_style(message)
            
            # 主题兴趣分析
            analysis["analysis"]["topic_interests"] = self._analyze_topic_interests(message)
            
            # 情感状态分析
            analysis["analysis"]["emotional_state"] = self._analyze_emotion_simple(message)
            
            # 消息特征
            analysis["analysis"]["message_features"] = {
                "length": len(message),
                "word_count": len(message.split()),
                "has_questions": "?" in message or "？" in message,
                "has_code": bool(re.search(r'```|`.*`', message)),
                "has_urls": bool(re.search(r'http[s]?://|www\.', message))
            }
        
        # 如果有数据库，保存分析结果
        if self.db_manager:
            await self._save_user_analysis(user_id, analysis)
        
        return analysis
    
    async def _update_preferences(self, **kwargs) -> Dict[str, Any]:
        """更新用户偏好"""
        user_id = kwargs.get('user_id')
        preferences = kwargs.get('preferences', '{}')
        
        try:
            if isinstance(preferences, str):
                preferences = json.loads(preferences)
        except json.JSONDecodeError:
            preferences = {}
        
        # 验证偏好设置
        validated_preferences = self._validate_preferences(preferences)
        
        # 如果有数据库，保存偏好设置
        if self.db_manager:
            await self._save_user_preferences(user_id, validated_preferences)
        
        return {
            "action": "update_preferences",
            "user_id": user_id,
            "preferences": validated_preferences,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    
    async def _get_profile(self, **kwargs) -> Dict[str, Any]:
        """获取用户画像"""
        user_id = kwargs.get('user_id')
        time_range = kwargs.get('time_range', 'all')
        
        profile = {
            "user_id": user_id,
            "time_range": time_range,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "profile": {}
        }
        
        if self.db_manager:
            # 从数据库获取用户数据
            user_data = await self._get_user_data(user_id, time_range)
            
            if user_data:
                profile["profile"] = {
                    "preferences": user_data.get("preferences", {}),
                    "interaction_stats": user_data.get("interaction_stats", {}),
                    "behavior_patterns": user_data.get("behavior_patterns", {}),
                    "topic_interests": user_data.get("topic_interests", {}),
                    "communication_style": user_data.get("communication_style", {}),
                    "satisfaction_score": user_data.get("satisfaction_score", 0.0)
                }
        else:
            # 返回默认画像
            profile["profile"] = {
                "preferences": self._get_default_preferences(),
                "note": "需要数据库支持获取完整用户画像"
            }
        
        return profile
    
    async def _personalize_response(self, **kwargs) -> Dict[str, Any]:
        """个性化回复"""
        user_id = kwargs.get('user_id')
        response = kwargs.get('response', '')
        
        if not response:
            raise ValueError("回复内容不能为空")
        
        # 获取用户偏好
        user_preferences = await self._get_user_preferences(user_id)
        
        # 个性化处理
        personalized_response = self._apply_personalization(response, user_preferences)
        
        return {
            "action": "personalize_response",
            "user_id": user_id,
            "original_response": response,
            "personalized_response": personalized_response,
            "applied_preferences": user_preferences,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    
    async def _analyze_emotion(self, **kwargs) -> Dict[str, Any]:
        """情感分析"""
        message = kwargs.get('message', '')
        user_id = kwargs.get('user_id')
        
        if not message:
            raise ValueError("消息内容不能为空")
        
        emotion_analysis = {
            "user_id": user_id,
            "message": message,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "emotion": {}
        }
        
        # 简单情感分析
        emotion_scores = self._analyze_emotion_detailed(message)
        emotion_analysis["emotion"] = emotion_scores
        
        # 如果有LLM，进行深度情感分析
        if self.llm:
            try:
                llm_analysis = await self._llm_emotion_analysis(message)
                emotion_analysis["emotion"]["llm_analysis"] = llm_analysis
            except Exception as e:
                emotion_analysis["emotion"]["llm_error"] = str(e)
        
        return emotion_analysis
    
    async def _recommend_content(self, **kwargs) -> Dict[str, Any]:
        """内容推荐"""
        user_id = kwargs.get('user_id')
        content_type = kwargs.get('content_type', 'general')
        
        # 获取用户画像
        user_profile = await self._get_profile(user_id=user_id)
        
        # 基于用户画像生成推荐
        recommendations = self._generate_recommendations(user_profile, content_type)
        
        return {
            "action": "recommend_content",
            "user_id": user_id,
            "content_type": content_type,
            "recommendations": recommendations,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    
    async def _track_behavior(self, **kwargs) -> Dict[str, Any]:
        """行为跟踪"""
        user_id = kwargs.get('user_id')
        behavior_data = kwargs.get('behavior_data', '{}')
        
        try:
            if isinstance(behavior_data, str):
                behavior_data = json.loads(behavior_data)
        except json.JSONDecodeError:
            behavior_data = {}
        
        # 添加时间戳
        behavior_data['timestamp'] = datetime.now(timezone.utc).isoformat()
        behavior_data['user_id'] = user_id
        
        # 如果有数据库，保存行为数据
        if self.db_manager:
            await self._save_behavior_data(user_id, behavior_data)
        
        return {
            "action": "track_behavior",
            "user_id": user_id,
            "behavior_data": behavior_data,
            "status": "tracked"
        }
    
    async def _generate_insights(self, **kwargs) -> Dict[str, Any]:
        """生成用户洞察"""
        user_id = kwargs.get('user_id')
        time_range = kwargs.get('time_range', 'week')
        
        insights = {
            "user_id": user_id,
            "time_range": time_range,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "insights": {}
        }
        
        if self.db_manager:
            # 从数据库获取用户数据
            user_data = await self._get_user_data(user_id, time_range)
            
            if user_data:
                insights["insights"] = {
                    "activity_summary": self._analyze_activity_patterns(user_data),
                    "preference_trends": self._analyze_preference_trends(user_data),
                    "engagement_metrics": self._calculate_engagement_metrics(user_data),
                    "recommendations": self._generate_improvement_recommendations(user_data)
                }
        else:
            insights["insights"] = {
                "note": "需要数据库支持生成详细洞察",
                "basic_insights": "用户交互正常，建议继续优化个性化体验"
            }
        
        return insights
    
    def _detect_language(self, text: str) -> str:
        """检测语言"""
        chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
        english_chars = len(re.findall(r'[a-zA-Z]', text))
        
        if chinese_chars > english_chars:
            return "chinese"
        elif english_chars > chinese_chars:
            return "english"
        else:
            return "mixed"
    
    def _analyze_complexity(self, text: str) -> str:
        """分析复杂度偏好"""
        word_count = len(text.split())
        technical_terms = len(re.findall(r'\b(?:API|SDK|JSON|HTTP|SQL|AI|ML|DL)\b', text, re.IGNORECASE))
        
        if technical_terms > 2 or word_count > 100:
            return "advanced"
        elif technical_terms > 0 or word_count > 50:
            return "intermediate"
        else:
            return "beginner"
    
    def _analyze_communication_style(self, text: str) -> str:
        """分析沟通风格"""
        formal_indicators = len(re.findall(r'您|请|谢谢|感谢|please|thank you', text, re.IGNORECASE))
        casual_indicators = len(re.findall(r'哈|呵|嗯|哦|～|haha|lol|yeah', text, re.IGNORECASE))
        technical_indicators = len(re.findall(r'实现|配置|部署|optimize|implement|configure', text, re.IGNORECASE))
        
        if technical_indicators > 1:
            return "technical"
        elif formal_indicators > casual_indicators:
            return "formal"
        elif casual_indicators > 0:
            return "casual"
        else:
            return "friendly"
    
    def _analyze_topic_interests(self, text: str) -> List[str]:
        """分析主题兴趣"""
        topic_keywords = {
            "technology": ["技术", "编程", "代码", "软件", "tech", "programming", "code", "software"],
            "science": ["科学", "研究", "实验", "science", "research", "experiment"],
            "business": ["商业", "市场", "营销", "business", "market", "marketing"],
            "education": ["教育", "学习", "课程", "education", "learning", "course"]
        }
        
        interests = []
        for topic, keywords in topic_keywords.items():
            if any(keyword in text.lower() for keyword in keywords):
                interests.append(topic)
        
        return interests
    
    def _analyze_emotion_simple(self, text: str) -> str:
        """简单情感分析"""
        positive_count = sum(1 for word in self.emotion_keywords["positive"] if word in text.lower())
        negative_count = sum(1 for word in self.emotion_keywords["negative"] if word in text.lower())
        
        if positive_count > negative_count:
            return "positive"
        elif negative_count > positive_count:
            return "negative"
        else:
            return "neutral"
    
    def _analyze_emotion_detailed(self, text: str) -> Dict[str, Any]:
        """详细情感分析"""
        emotions = {}
        
        for emotion, keywords in self.emotion_keywords.items():
            count = sum(1 for word in keywords if word in text.lower())
            emotions[emotion] = count
        
        total = sum(emotions.values())
        if total > 0:
            emotions["scores"] = {k: v/total for k, v in emotions.items()}
        else:
            emotions["scores"] = {"neutral": 1.0}
        
        emotions["dominant"] = max(emotions["scores"], key=emotions["scores"].get)
        
        return emotions
    
    async def _llm_emotion_analysis(self, text: str) -> Dict[str, Any]:
        """使用LLM进行情感分析"""
        prompt = f"""请分析以下文本的情感状态，包括情感类型、强度和具体原因：

文本：{text}

请以JSON格式返回分析结果，包含：
- emotion_type: 情感类型（positive/negative/neutral）
- intensity: 强度（1-10）
- specific_emotions: 具体情感（如：开心、焦虑、兴奋等）
- reasoning: 分析原因"""
        
        try:
            response = await self.llm.generate_response(prompt)
            # 尝试解析JSON响应
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            else:
                return {"analysis": response}
        except Exception as e:
            return {"error": str(e)}
    
    def _validate_preferences(self, preferences: Dict[str, Any]) -> Dict[str, Any]:
        """验证偏好设置"""
        validated = {}
        
        for category, options in self.preference_categories.items():
            if category in preferences:
                value = preferences[category]
                if isinstance(value, list):
                    validated[category] = [v for v in value if v in options]
                elif value in options:
                    validated[category] = value
        
        return validated
    
    def _get_default_preferences(self) -> Dict[str, Any]:
        """获取默认偏好设置"""
        return {
            "communication_style": "friendly",
            "language_preference": "chinese",
            "complexity_level": "intermediate",
            "response_format": "paragraphs"
        }
    
    async def _get_user_preferences(self, user_id: str) -> Dict[str, Any]:
        """获取用户偏好"""
        if self.db_manager:
            # 从数据库获取
            try:
                preferences = await self.db_manager.get_user_preferences(user_id)
                return preferences or self._get_default_preferences()
            except:
                pass
        
        return self._get_default_preferences()
    
    def _apply_personalization(self, response: str, preferences: Dict[str, Any]) -> str:
        """应用个性化设置"""
        style = preferences.get("communication_style", "friendly")
        
        if style in self.response_templates:
            template = self.response_templates[style]
            
            # 添加个性化的开头和结尾
            personalized = f"{template['greeting']}{response}{template['closing']}"
            
            return personalized
        
        return response
    
    def _generate_recommendations(self, user_profile: Dict[str, Any], content_type: str) -> List[Dict[str, Any]]:
        """生成内容推荐"""
        profile_data = user_profile.get("profile", {})
        interests = profile_data.get("topic_interests", {})
        
        recommendations = [
            {
                "title": "基于您的兴趣推荐",
                "type": content_type,
                "reason": "根据您的历史交互分析",
                "confidence": 0.8
            },
            {
                "title": "个性化学习路径",
                "type": "educational",
                "reason": "适合您的学习风格",
                "confidence": 0.7
            }
        ]
        
        return recommendations
    
    def _analyze_activity_patterns(self, user_data: Dict[str, Any]) -> Dict[str, Any]:
        """分析活动模式"""
        return {
            "most_active_time": "工作日下午",
            "session_duration": "平均15分钟",
            "interaction_frequency": "每日2-3次"
        }
    
    def _analyze_preference_trends(self, user_data: Dict[str, Any]) -> Dict[str, Any]:
        """分析偏好趋势"""
        return {
            "communication_style_trend": "趋向更技术化",
            "topic_interest_shift": "对AI技术兴趣增加",
            "complexity_preference": "逐渐偏好更复杂内容"
        }
    
    def _calculate_engagement_metrics(self, user_data: Dict[str, Any]) -> Dict[str, Any]:
        """计算参与度指标"""
        return {
            "engagement_score": 8.5,
            "satisfaction_rate": 0.85,
            "retention_rate": 0.92,
            "response_quality_rating": 4.2
        }
    
    def _generate_improvement_recommendations(self, user_data: Dict[str, Any]) -> List[str]:
        """生成改进建议"""
        return [
            "增加更多技术深度内容",
            "提供更多代码示例",
            "优化响应速度",
            "增强多模态交互"
        ]
    
    async def _save_user_analysis(self, user_id: str, analysis: Dict[str, Any]):
        """保存用户分析结果"""
        # 数据库保存逻辑
        pass
    
    async def _save_user_preferences(self, user_id: str, preferences: Dict[str, Any]):
        """保存用户偏好"""
        # 数据库保存逻辑
        pass
    
    async def _save_behavior_data(self, user_id: str, behavior_data: Dict[str, Any]):
        """保存行为数据"""
        # 数据库保存逻辑
        pass
    
    async def _get_user_data(self, user_id: str, time_range: str) -> Dict[str, Any]:
        """获取用户数据"""
        # 数据库查询逻辑
        return {}