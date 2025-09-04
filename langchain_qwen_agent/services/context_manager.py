"""上下文管理器实现"""

from typing import List, Dict, Any, Optional, Tuple
from loguru import logger

from langchain_qwen_agent.models.message import Message, MessageRole
from langchain_qwen_agent.models.config import QwenConfig


class ContextWindow:
    """上下文窗口管理"""
    
    def __init__(self, max_tokens: int = 4000, reserve_tokens: int = 500):
        """
        初始化上下文窗口
        
        Args:
            max_tokens: 最大token数
            reserve_tokens: 为响应预留的token数
        """
        self.max_tokens = max_tokens
        self.reserve_tokens = reserve_tokens
        self.available_tokens = max_tokens - reserve_tokens
        
    def estimate_tokens(self, text: str) -> int:
        """
        估算文本的token数量
        
        Args:
            text: 输入文本
            
        Returns:
            int: 估算的token数
        """
        # 简单估算：中文字符按1.5个token计算，英文单词按1个token计算
        chinese_chars = sum(1 for char in text if '\u4e00' <= char <= '\u9fff')
        other_chars = len(text) - chinese_chars
        
        # 粗略估算
        estimated_tokens = int(chinese_chars * 1.5 + other_chars * 0.25)
        return max(1, estimated_tokens)  # 至少1个token
    
    def can_fit(self, text: str) -> bool:
        """
        检查文本是否能放入当前窗口
        
        Args:
            text: 输入文本
            
        Returns:
            bool: 是否能放入
        """
        return self.estimate_tokens(text) <= self.available_tokens
    
    def get_available_tokens(self) -> int:
        """获取可用token数"""
        return self.available_tokens


class ContextManager:
    """上下文管理器"""
    
    def __init__(self, config: QwenConfig):
        """
        初始化上下文管理器
        
        Args:
            config: 通义千问配置
        """
        self.config = config
        self.context_window = ContextWindow(
            max_tokens=config.max_tokens,
            reserve_tokens=500
        )
        
        logger.info(f"上下文管理器初始化完成，最大tokens: {config.max_tokens}")
    
    def prepare_messages_for_api(self, messages: List[Message], 
                               system_prompt: Optional[str] = None) -> List[Message]:
        """
        为API调用准备消息列表
        
        Args:
            messages: 原始消息列表
            system_prompt: 系统提示词
            
        Returns:
            List[Message]: 处理后的消息列表
        """
        # 构建完整的消息列表
        prepared_messages = []
        
        # 添加系统提示词
        if system_prompt:
            system_message = Message(
                role=MessageRole.SYSTEM,
                content=system_prompt,
                session_id=messages[0].session_id if messages else "system"
            )
            prepared_messages.append(system_message)
        
        # 添加历史消息
        prepared_messages.extend(messages)
        
        # 应用上下文窗口限制
        trimmed_messages = self._trim_messages_to_fit(prepared_messages)
        
        logger.debug(f"准备API消息: 原始{len(messages)}条，处理后{len(trimmed_messages)}条")
        
        return trimmed_messages
    
    def _trim_messages_to_fit(self, messages: List[Message]) -> List[Message]:
        """
        裁剪消息以适应上下文窗口
        
        Args:
            messages: 消息列表
            
        Returns:
            List[Message]: 裁剪后的消息列表
        """
        if not messages:
            return messages
        
        # 计算总token数
        total_tokens = sum(
            self.context_window.estimate_tokens(msg.content) 
            for msg in messages
        )
        
        # 如果总数在限制内，直接返回
        if total_tokens <= self.context_window.available_tokens:
            return messages
        
        # 需要裁剪，保留系统消息和最近的对话
        trimmed_messages = []
        current_tokens = 0
        
        # 首先保留系统消息
        system_messages = [msg for msg in messages if msg.role == MessageRole.SYSTEM]
        for msg in system_messages:
            msg_tokens = self.context_window.estimate_tokens(msg.content)
            if current_tokens + msg_tokens <= self.context_window.available_tokens:
                trimmed_messages.append(msg)
                current_tokens += msg_tokens
        
        # 然后从最新的消息开始添加
        non_system_messages = [msg for msg in messages if msg.role != MessageRole.SYSTEM]
        
        # 从后往前添加消息
        for msg in reversed(non_system_messages):
            msg_tokens = self.context_window.estimate_tokens(msg.content)
            if current_tokens + msg_tokens <= self.context_window.available_tokens:
                trimmed_messages.insert(-len(system_messages) if system_messages else 0, msg)
                current_tokens += msg_tokens
            else:
                break
        
        logger.info(f"上下文裁剪: {len(messages)} -> {len(trimmed_messages)} 条消息")
        
        return trimmed_messages
    
    def optimize_context_for_long_conversation(self, messages: List[Message]) -> List[Message]:
        """
        为长对话优化上下文
        
        Args:
            messages: 消息列表
            
        Returns:
            List[Message]: 优化后的消息列表
        """
        if len(messages) <= 10:  # 短对话不需要优化
            return messages
        
        # 分析对话模式
        optimized_messages = self._apply_conversation_optimization(messages)
        
        return optimized_messages
    
    def _apply_conversation_optimization(self, messages: List[Message]) -> List[Message]:
        """
        应用对话优化策略
        
        Args:
            messages: 原始消息列表
            
        Returns:
            List[Message]: 优化后的消息列表
        """
        # 策略1: 保留重要的消息
        important_messages = self._identify_important_messages(messages)
        
        # 策略2: 保留最近的对话
        recent_messages = messages[-6:]  # 保留最近3轮对话
        
        # 策略3: 合并相似的消息
        merged_messages = self._merge_similar_messages(messages)
        
        # 组合策略
        optimized = []
        
        # 添加重要消息
        for msg in important_messages:
            if msg not in optimized:
                optimized.append(msg)
        
        # 添加最近消息
        for msg in recent_messages:
            if msg not in optimized:
                optimized.append(msg)
        
        # 按时间排序
        optimized.sort(key=lambda m: m.timestamp)
        
        return optimized
    
    def _identify_important_messages(self, messages: List[Message]) -> List[Message]:
        """
        识别重要消息
        
        Args:
            messages: 消息列表
            
        Returns:
            List[Message]: 重要消息列表
        """
        important_messages = []
        
        for msg in messages:
            # 系统消息总是重要的
            if msg.role == MessageRole.SYSTEM:
                important_messages.append(msg)
                continue
            
            # 包含关键词的消息
            important_keywords = [
                "记住", "重要", "关键", "注意", "设置", "配置",
                "remember", "important", "key", "note", "setting", "config"
            ]
            
            if any(keyword in msg.content.lower() for keyword in important_keywords):
                important_messages.append(msg)
                continue
            
            # 长消息可能包含重要信息
            if len(msg.content) > 200:
                important_messages.append(msg)
        
        return important_messages
    
    def _merge_similar_messages(self, messages: List[Message]) -> List[Message]:
        """
        合并相似消息
        
        Args:
            messages: 消息列表
            
        Returns:
            List[Message]: 合并后的消息列表
        """
        # 简单实现：合并连续的短消息
        merged = []
        current_group = []
        
        for msg in messages:
            if len(msg.content) < 50 and msg.role == MessageRole.USER:
                current_group.append(msg)
            else:
                # 处理当前组
                if current_group:
                    if len(current_group) > 1:
                        # 合并短消息
                        merged_content = " | ".join(m.content for m in current_group)
                        merged_msg = Message(
                            role=MessageRole.USER,
                            content=f"[合并消息] {merged_content}",
                            session_id=current_group[0].session_id,
                            timestamp=current_group[-1].timestamp
                        )
                        merged.append(merged_msg)
                    else:
                        merged.extend(current_group)
                    current_group = []
                
                merged.append(msg)
        
        # 处理最后一组
        if current_group:
            if len(current_group) > 1:
                merged_content = " | ".join(m.content for m in current_group)
                merged_msg = Message(
                    role=MessageRole.USER,
                    content=f"[合并消息] {merged_content}",
                    session_id=current_group[0].session_id,
                    timestamp=current_group[-1].timestamp
                )
                merged.append(merged_msg)
            else:
                merged.extend(current_group)
        
        return merged
    
    def create_context_summary(self, messages: List[Message]) -> str:
        """
        创建上下文摘要
        
        Args:
            messages: 消息列表
            
        Returns:
            str: 上下文摘要
        """
        if not messages:
            return ""
        
        # 提取关键信息
        user_messages = [msg for msg in messages if msg.role == MessageRole.USER]
        assistant_messages = [msg for msg in messages if msg.role == MessageRole.ASSISTANT]
        
        # 统计信息
        total_messages = len(messages)
        conversation_duration = (messages[-1].timestamp - messages[0].timestamp).total_seconds() / 60
        
        # 提取主要话题
        topics = self._extract_topics(user_messages)
        
        summary = f"""对话摘要:
- 总消息数: {total_messages}
- 用户消息: {len(user_messages)}
- 助手回复: {len(assistant_messages)}
- 对话时长: {conversation_duration:.1f}分钟
- 主要话题: {', '.join(topics[:3]) if topics else '无'}
"""
        
        return summary
    
    def _extract_topics(self, messages: List[Message]) -> List[str]:
        """
        提取对话主题
        
        Args:
            messages: 消息列表
            
        Returns:
            List[str]: 主题列表
        """
        # 简单的关键词提取
        all_text = " ".join(msg.content for msg in messages)
        
        # 常见话题关键词
        topic_keywords = {
            "技术": ["代码", "编程", "开发", "技术", "算法", "数据库"],
            "学习": ["学习", "教程", "课程", "知识", "理解"],
            "工作": ["工作", "项目", "任务", "会议", "报告"],
            "生活": ["生活", "日常", "健康", "娱乐", "旅行"],
            "问题解决": ["问题", "错误", "bug", "解决", "修复"]
        }
        
        detected_topics = []
        for topic, keywords in topic_keywords.items():
            if any(keyword in all_text for keyword in keywords):
                detected_topics.append(topic)
        
        return detected_topics
    
    def get_context_stats(self, messages: List[Message]) -> Dict[str, Any]:
        """
        获取上下文统计信息
        
        Args:
            messages: 消息列表
            
        Returns:
            Dict[str, Any]: 统计信息
        """
        if not messages:
            return {
                "total_messages": 0,
                "total_tokens": 0,
                "available_tokens": self.context_window.available_tokens,
                "token_usage_ratio": 0.0
            }
        
        total_tokens = sum(
            self.context_window.estimate_tokens(msg.content) 
            for msg in messages
        )
        
        return {
            "total_messages": len(messages),
            "total_tokens": total_tokens,
            "available_tokens": self.context_window.available_tokens,
            "token_usage_ratio": total_tokens / self.context_window.available_tokens,
            "needs_trimming": total_tokens > self.context_window.available_tokens,
            "max_tokens": self.context_window.max_tokens,
            "reserve_tokens": self.context_window.reserve_tokens
        }