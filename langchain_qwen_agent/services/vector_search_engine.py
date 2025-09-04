"""向量搜索引擎实现"""

import math
import numpy as np
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
from loguru import logger
from sentence_transformers import SentenceTransformer
import asyncio
from concurrent.futures import ThreadPoolExecutor

from langchain_qwen_agent.models.memory import Memory


class VectorSearchEngine:
    """向量搜索引擎，用于语义搜索"""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", max_workers: int = 4):
        """
        初始化向量搜索引擎
        
        Args:
            model_name: 嵌入模型名称
            max_workers: 最大工作线程数
        """
        self.model_name = model_name
        self.max_workers = max_workers
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self._model = None
        
        logger.info(f"向量搜索引擎初始化，模型: {model_name}")
    
    def _get_model(self) -> SentenceTransformer:
        """获取嵌入模型实例（懒加载）"""
        if self._model is None:
            try:
                self._model = SentenceTransformer(self.model_name)
                logger.info(f"嵌入模型加载成功: {self.model_name}")
            except Exception as e:
                logger.error(f"嵌入模型加载失败: {str(e)}")
                # 使用简单的词向量作为后备方案
                self._model = None
        return self._model
    
    async def generate_embedding(self, text: str) -> List[float]:
        """
        生成文本的嵌入向量
        
        Args:
            text: 输入文本
            
        Returns:
            List[float]: 嵌入向量
        """
        if not text or not text.strip():
            return []
        
        try:
            model = self._get_model()
            if model is None:
                # 使用简单的词频向量作为后备
                return self._simple_text_embedding(text)
            
            # 在线程池中执行嵌入生成
            loop = asyncio.get_event_loop()
            embedding = await loop.run_in_executor(
                self.executor, 
                lambda: model.encode([text.strip()])[0]
            )
            
            return embedding.tolist()
            
        except Exception as e:
            logger.error(f"生成嵌入向量失败: {str(e)}")
            return self._simple_text_embedding(text)
    
    async def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """
        批量生成文本的嵌入向量
        
        Args:
            texts: 文本列表
            
        Returns:
            List[List[float]]: 嵌入向量列表
        """
        if not texts:
            return []
        
        try:
            model = self._get_model()
            if model is None:
                # 使用简单的词频向量作为后备
                return [self._simple_text_embedding(text) for text in texts]
            
            # 在线程池中执行批量嵌入生成
            loop = asyncio.get_event_loop()
            embeddings = await loop.run_in_executor(
                self.executor,
                lambda: model.encode([text.strip() for text in texts if text.strip()])
            )
            
            return [emb.tolist() for emb in embeddings]
            
        except Exception as e:
            logger.error(f"批量生成嵌入向量失败: {str(e)}")
            return [self._simple_text_embedding(text) for text in texts]
    
    def calculate_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """
        计算两个向量的余弦相似度
        
        Args:
            embedding1: 第一个向量
            embedding2: 第二个向量
            
        Returns:
            float: 相似度评分 (0-1)
        """
        if not embedding1 or not embedding2:
            return 0.0
        
        if len(embedding1) != len(embedding2):
            return 0.0
        
        try:
            # 计算余弦相似度
            dot_product = sum(a * b for a, b in zip(embedding1, embedding2))
            norm_a = math.sqrt(sum(a * a for a in embedding1))
            norm_b = math.sqrt(sum(b * b for b in embedding2))
            
            if norm_a == 0 or norm_b == 0:
                return 0.0
            
            similarity = dot_product / (norm_a * norm_b)
            # 将相似度从 [-1, 1] 映射到 [0, 1]
            return max(0.0, (similarity + 1) / 2)
            
        except Exception as e:
            logger.error(f"计算相似度失败: {str(e)}")
            return 0.0
    
    async def search_similar_memories(
        self, 
        query_text: str, 
        memories: List[Memory], 
        top_k: int = 10,
        min_similarity: float = 0.3,
        time_weight: float = 0.1,
        importance_weight: float = 0.2
    ) -> List[Tuple[Memory, float]]:
        """
        搜索相似的记忆，支持时间权重和重要性权重
        
        Args:
            query_text: 查询文本
            memories: 记忆列表
            top_k: 返回的最大结果数
            min_similarity: 最小相似度阈值
            time_weight: 时间权重因子 (0-1)
            importance_weight: 重要性权重因子 (0-1)
            
        Returns:
            List[Tuple[Memory, float]]: (记忆, 综合评分) 的列表，按评分降序排列
        """
        if not query_text.strip() or not memories:
            return []
        
        try:
            # 生成查询向量
            query_embedding = await self.generate_embedding(query_text)
            if not query_embedding:
                return []
            
            # 计算相似度和综合评分
            results = []
            current_time = datetime.now()
            
            for memory in memories:
                # 如果记忆没有嵌入向量，生成一个
                if not memory.embedding:
                    memory.embedding = await self.generate_embedding(memory.content)
                
                if memory.embedding:
                    # 计算语义相似度
                    semantic_similarity = self.calculate_similarity(query_embedding, memory.embedding)
                    
                    if semantic_similarity >= min_similarity:
                        # 计算时间权重 (越新的记忆权重越高)
                        time_diff_hours = (current_time - memory.last_accessed).total_seconds() / 3600
                        time_factor = max(0.1, 1.0 / (1.0 + time_diff_hours * 0.01))  # 时间衰减
                        
                        # 计算重要性权重
                        importance_factor = memory.importance_score
                        
                        # 计算访问频率权重
                        access_factor = min(1.0, memory.access_count / 10.0)  # 归一化访问次数
                        
                        # 综合评分
                        composite_score = (
                            semantic_similarity * (1.0 - time_weight - importance_weight) +
                            time_factor * time_weight +
                            importance_factor * importance_weight +
                            access_factor * 0.1  # 小的访问频率加成
                        )
                        
                        results.append((memory, composite_score))
            
            # 按综合评分降序排序
            results.sort(key=lambda x: x[1], reverse=True)
            
            # 返回前 top_k 个结果
            return results[:top_k]
            
        except Exception as e:
            logger.error(f"搜索相似记忆失败: {str(e)}")
            return []
    
    async def update_memory_embeddings(self, memories: List[Memory]) -> int:
        """
        更新记忆的嵌入向量
        
        Args:
            memories: 记忆列表
            
        Returns:
            int: 更新的记忆数量
        """
        if not memories:
            return 0
        
        try:
            updated_count = 0
            
            # 找出需要更新嵌入向量的记忆
            memories_to_update = [
                memory for memory in memories 
                if not memory.embedding or len(memory.embedding) == 0
            ]
            
            if not memories_to_update:
                return 0
            
            # 批量生成嵌入向量
            texts = [memory.content for memory in memories_to_update]
            embeddings = await self.generate_embeddings_batch(texts)
            
            # 更新记忆的嵌入向量
            for memory, embedding in zip(memories_to_update, embeddings):
                if embedding:
                    memory.embedding = embedding
                    updated_count += 1
            
            logger.info(f"更新了 {updated_count} 个记忆的嵌入向量")
            return updated_count
            
        except Exception as e:
            logger.error(f"更新记忆嵌入向量失败: {str(e)}")
            return 0
    
    def _simple_text_embedding(self, text: str, dim: int = 384) -> List[float]:
        """
        简单的文本嵌入实现（后备方案）
        基于词频和字符统计生成固定维度的向量
        
        Args:
            text: 输入文本
            dim: 向量维度
            
        Returns:
            List[float]: 嵌入向量
        """
        if not text.strip():
            return [0.0] * dim
        
        try:
            # 简单的特征提取
            text = text.lower().strip()
            
            # 基础特征
            features = []
            
            # 文本长度特征
            features.append(len(text) / 1000.0)  # 归一化长度
            
            # 字符频率特征
            char_counts = {}
            for char in text:
                char_counts[char] = char_counts.get(char, 0) + 1
            
            # 常见字符的频率
            common_chars = 'abcdefghijklmnopqrstuvwxyz0123456789 .,!?'
            for char in common_chars:
                freq = char_counts.get(char, 0) / len(text) if text else 0
                features.append(freq)
            
            # 词汇特征
            words = text.split()
            features.append(len(words) / 100.0)  # 词数
            
            if words:
                avg_word_len = sum(len(word) for word in words) / len(words)
                features.append(avg_word_len / 10.0)  # 平均词长
            else:
                features.append(0.0)
            
            # 填充或截断到指定维度
            while len(features) < dim:
                features.append(0.0)
            
            if len(features) > dim:
                features = features[:dim]
            
            # 归一化
            norm = math.sqrt(sum(f * f for f in features))
            if norm > 0:
                features = [f / norm for f in features]
            
            return features
            
        except Exception as e:
            logger.error(f"生成简单嵌入向量失败: {str(e)}")
            return [0.0] * dim
    
    async def find_similar_content(
        self, 
        query_text: str, 
        content_list: List[str], 
        top_k: int = 5,
        min_similarity: float = 0.3
    ) -> List[Tuple[str, float]]:
        """
        在内容列表中查找相似的内容
        
        Args:
            query_text: 查询文本
            content_list: 内容列表
            top_k: 返回的最大结果数
            min_similarity: 最小相似度阈值
            
        Returns:
            List[Tuple[str, float]]: (内容, 相似度评分) 的列表
        """
        if not query_text.strip() or not content_list:
            return []
        
        try:
            # 生成查询向量
            query_embedding = await self.generate_embedding(query_text)
            if not query_embedding:
                return []
            
            # 生成内容向量
            content_embeddings = await self.generate_embeddings_batch(content_list)
            
            # 计算相似度
            results = []
            for content, embedding in zip(content_list, content_embeddings):
                if embedding:
                    similarity = self.calculate_similarity(query_embedding, embedding)
                    if similarity >= min_similarity:
                        results.append((content, similarity))
            
            # 按相似度降序排序
            results.sort(key=lambda x: x[1], reverse=True)
            
            return results[:top_k]
            
        except Exception as e:
            logger.error(f"查找相似内容失败: {str(e)}")
            return []
    
    def get_embedding_stats(self, embeddings: List[List[float]]) -> Dict[str, Any]:
        """
        获取嵌入向量的统计信息
        
        Args:
            embeddings: 嵌入向量列表
            
        Returns:
            Dict[str, Any]: 统计信息
        """
        if not embeddings:
            return {
                'count': 0,
                'dimension': 0,
                'avg_norm': 0.0,
                'min_norm': 0.0,
                'max_norm': 0.0
            }
        
        try:
            count = len(embeddings)
            dimension = len(embeddings[0]) if embeddings[0] else 0
            
            # 计算向量范数
            norms = []
            for embedding in embeddings:
                if embedding:
                    norm = math.sqrt(sum(x * x for x in embedding))
                    norms.append(norm)
            
            if norms:
                avg_norm = sum(norms) / len(norms)
                min_norm = min(norms)
                max_norm = max(norms)
            else:
                avg_norm = min_norm = max_norm = 0.0
            
            return {
                'count': count,
                'dimension': dimension,
                'avg_norm': avg_norm,
                'min_norm': min_norm,
                'max_norm': max_norm
            }
            
        except Exception as e:
            logger.error(f"获取嵌入向量统计失败: {str(e)}")
            return {'error': str(e)}
    
    async def search_memories_by_keywords(
        self,
        keywords: List[str],
        memories: List[Memory],
        top_k: int = 10,
        keyword_weight: float = 0.3
    ) -> List[Tuple[Memory, float]]:
        """
        基于关键词搜索记忆，结合语义搜索
        
        Args:
            keywords: 关键词列表
            memories: 记忆列表
            top_k: 返回的最大结果数
            keyword_weight: 关键词匹配权重
            
        Returns:
            List[Tuple[Memory, float]]: (记忆, 评分) 的列表
        """
        if not keywords or not memories:
            return []
        
        try:
            # 构建查询文本
            query_text = " ".join(keywords)
            
            # 获取语义搜索结果
            semantic_results = await self.search_similar_memories(
                query_text, memories, top_k=len(memories), min_similarity=0.0
            )
            
            # 计算关键词匹配评分
            keyword_scores = {}
            for memory in memories:
                content_lower = memory.content.lower()
                keyword_matches = sum(1 for keyword in keywords if keyword.lower() in content_lower)
                keyword_score = keyword_matches / len(keywords) if keywords else 0.0
                keyword_scores[memory.memory_id] = keyword_score
            
            # 合并语义和关键词评分
            combined_results = []
            for memory, semantic_score in semantic_results:
                keyword_score = keyword_scores.get(memory.memory_id, 0.0)
                combined_score = (
                    semantic_score * (1.0 - keyword_weight) +
                    keyword_score * keyword_weight
                )
                combined_results.append((memory, combined_score))
            
            # 按综合评分排序
            combined_results.sort(key=lambda x: x[1], reverse=True)
            
            return combined_results[:top_k]
            
        except Exception as e:
            logger.error(f"基于关键词搜索记忆失败: {str(e)}")
            return []
    
    async def search_memories_by_time_range(
        self,
        query_text: str,
        memories: List[Memory],
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        top_k: int = 10
    ) -> List[Tuple[Memory, float]]:
        """
        在指定时间范围内搜索相似记忆
        
        Args:
            query_text: 查询文本
            memories: 记忆列表
            start_time: 开始时间
            end_time: 结束时间
            top_k: 返回的最大结果数
            
        Returns:
            List[Tuple[Memory, float]]: (记忆, 相似度评分) 的列表
        """
        if not query_text.strip() or not memories:
            return []
        
        try:
            # 过滤时间范围内的记忆
            filtered_memories = []
            for memory in memories:
                if start_time and memory.created_at < start_time:
                    continue
                if end_time and memory.created_at > end_time:
                    continue
                filtered_memories.append(memory)
            
            # 在过滤后的记忆中搜索
            return await self.search_similar_memories(
                query_text, filtered_memories, top_k=top_k
            )
            
        except Exception as e:
            logger.error(f"按时间范围搜索记忆失败: {str(e)}")
            return []
    
    async def search_memories_by_type(
        self,
        query_text: str,
        memories: List[Memory],
        memory_types: List[str],
        top_k: int = 10
    ) -> List[Tuple[Memory, float]]:
        """
        按记忆类型搜索相似记忆
        
        Args:
            query_text: 查询文本
            memories: 记忆列表
            memory_types: 记忆类型列表
            top_k: 返回的最大结果数
            
        Returns:
            List[Tuple[Memory, float]]: (记忆, 相似度评分) 的列表
        """
        if not query_text.strip() or not memories or not memory_types:
            return []
        
        try:
            # 过滤指定类型的记忆
            filtered_memories = [
                memory for memory in memories 
                if memory.memory_type.value in memory_types
            ]
            
            # 在过滤后的记忆中搜索
            return await self.search_similar_memories(
                query_text, filtered_memories, top_k=top_k
            )
            
        except Exception as e:
            logger.error(f"按类型搜索记忆失败: {str(e)}")
            return []
    
    def calculate_embedding_diversity(self, embeddings: List[List[float]]) -> float:
        """
        计算嵌入向量的多样性
        
        Args:
            embeddings: 嵌入向量列表
            
        Returns:
            float: 多样性评分 (0-1)
        """
        if not embeddings or len(embeddings) < 2:
            return 0.0
        
        try:
            total_similarity = 0.0
            pair_count = 0
            
            # 计算所有向量对之间的相似度
            for i in range(len(embeddings)):
                for j in range(i + 1, len(embeddings)):
                    similarity = self.calculate_similarity(embeddings[i], embeddings[j])
                    total_similarity += similarity
                    pair_count += 1
            
            if pair_count == 0:
                return 0.0
            
            # 平均相似度越低，多样性越高
            avg_similarity = total_similarity / pair_count
            diversity = 1.0 - avg_similarity
            
            return max(0.0, min(1.0, diversity))
            
        except Exception as e:
            logger.error(f"计算嵌入向量多样性失败: {str(e)}")
            return 0.0
    
    async def cluster_memories_by_similarity(
        self,
        memories: List[Memory],
        similarity_threshold: float = 0.7,
        min_cluster_size: int = 2
    ) -> List[List[Memory]]:
        """
        基于相似度对记忆进行聚类
        
        Args:
            memories: 记忆列表
            similarity_threshold: 相似度阈值
            min_cluster_size: 最小聚类大小
            
        Returns:
            List[List[Memory]]: 聚类结果，每个子列表是一个聚类
        """
        if not memories or len(memories) < min_cluster_size:
            return []
        
        try:
            # 确保所有记忆都有嵌入向量
            await self.update_memory_embeddings(memories)
            
            # 简单的聚类算法
            clusters = []
            used_memories = set()
            
            for i, memory in enumerate(memories):
                if memory.memory_id in used_memories or not memory.embedding:
                    continue
                
                # 创建新聚类
                cluster = [memory]
                used_memories.add(memory.memory_id)
                
                # 查找相似的记忆
                for j, other_memory in enumerate(memories):
                    if (i != j and 
                        other_memory.memory_id not in used_memories and 
                        other_memory.embedding):
                        
                        similarity = self.calculate_similarity(
                            memory.embedding, other_memory.embedding
                        )
                        
                        if similarity >= similarity_threshold:
                            cluster.append(other_memory)
                            used_memories.add(other_memory.memory_id)
                
                # 只保留达到最小大小的聚类
                if len(cluster) >= min_cluster_size:
                    clusters.append(cluster)
            
            logger.info(f"聚类完成，共生成 {len(clusters)} 个聚类")
            return clusters
            
        except Exception as e:
            logger.error(f"记忆聚类失败: {str(e)}")
            return []
    
    def __del__(self):
        """清理资源"""
        if hasattr(self, 'executor'):
            self.executor.shutdown(wait=False)