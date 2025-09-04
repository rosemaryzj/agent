from typing import Optional


def detect_topic_from_content(content: str) -> Optional[str]:
    """从内容中检测话题"""
    content_lower = content.lower()

    # 话题关键词映射
    topic_keywords = {
        'programming': ['代码', '编程', '程序', 'code', 'programming', 'function', 'class'],
        'data_science': ['数据', '分析', '机器学习', 'data', 'analysis', 'ml', 'ai'],
        'web_development': ['网站', '前端', '后端', 'web', 'frontend', 'backend', 'html', 'css'],
        'database': ['数据库', 'sql', 'mysql', 'postgresql', 'mongodb'],
        'system': ['系统', '服务器', '部署', 'system', 'server', 'deployment'],
        'general': ['帮助', '问题', '如何', 'help', 'question', 'how']
    }

    for topic, keywords in topic_keywords.items():
        if any(keyword in content_lower for keyword in keywords):
            return topic

    return 'general'