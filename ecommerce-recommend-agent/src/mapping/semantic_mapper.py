"""
语义映射模块 (semantic_mapper.py)
==================================

功能描述：
    本模块实现语义映射层，负责将协同过滤算法生成的推荐得分转换为LLM可理解的文本表示，
    解决传统推荐引擎与LLM之间的语义鸿沟问题。通过sentence-transformers模型实现商品
    和用户偏好的向量化表示，支持语义相似度计算和候选商品重排序。

主要类：
    SemanticMapper: 语义映射器类

核心功能：
    1. 商品编码：将商品属性转换为向量表示
    2. 用户偏好编码：将用户偏好转换为向量表示
    3. 语义相似度计算：计算商品与用户偏好的匹配度
    4. 候选商品重排序：基于语义相似度重新排序推荐结果

使用示例：
    >>> mapper = SemanticMapper(model_name='all-MiniLM-L6-v2')
    >>> mapper.encode_item('item_1', {'title': '手机', 'price': 2999})
    >>> similarity = mapper.compute_similarity('item_1', user_embedding)

作者：毕业设计项目
日期：2024年
"""

import numpy as np
from sentence_transformers import SentenceTransformer, util
import json


class SemanticMapper:
    """
    语义映射器类
    
    将商品属性和用户偏好转换为向量表示，实现语义层面的相似度计算。
    这是连接协同过滤层与LLM决策层的关键桥梁。
    
    Attributes:
        model (SentenceTransformer): 预训练的句子编码模型
        item_embeddings (dict): 商品向量表示字典
        user_embeddings (dict): 用户偏好向量表示字典
    """
    
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        """
        初始化语义映射器
        
        Args:
            model_name (str): 预训练模型名称，默认使用'all-MiniLM-L6-v2'
                             这是一个轻量级但效果优秀的句子编码模型
        """
        self.model = SentenceTransformer(model_name)
        self.item_embeddings = {}    # 存储商品的向量表示
        self.user_embeddings = {}    # 存储用户偏好的向量表示
    
    def encode_item(self, item_id, item_attributes):
        """
        编码商品属性为向量表示
        
        将商品的各种属性（名称、类别、品牌、价格等）组合成文本，
        然后使用预训练模型编码为向量。
        
        Args:
            item_id: 商品ID
            item_attributes (dict): 商品属性字典，可包含title、category、brand、price等
        
        Returns:
            numpy.ndarray: 商品的向量表示
        """
        # 构建商品的文本描述
        text_representation = self._build_item_text(item_attributes)
        
        # 使用模型编码为向量
        embedding = self.model.encode(text_representation)
        
        # 存储向量表示和原始文本
        self.item_embeddings[item_id] = {
            'embedding': embedding,
            'text': text_representation
        }
        return embedding
    
    def encode_user_preferences(self, user_id, preferences):
        """
        编码用户偏好为向量表示
        
        将用户的偏好信息（预算、品牌偏好、功能需求等）组合成文本，
        然后使用预训练模型编码为向量。
        
        Args:
            user_id: 用户ID
            preferences (dict): 用户偏好字典，可包含budget、brand、category等
        
        Returns:
            numpy.ndarray: 用户偏好的向量表示
        """
        # 构建用户偏好的文本描述
        text_representation = self._build_user_text(preferences)
        
        # 使用模型编码为向量
        embedding = self.model.encode(text_representation)
        
        # 存储向量表示和原始文本
        self.user_embeddings[user_id] = {
            'embedding': embedding,
            'text': text_representation
        }
        return embedding
    
    def _build_item_text(self, attributes):
        """
        构建商品的文本描述
        
        将商品的各项属性组合成结构化的文本描述，
        便于语义模型理解和编码。
        
        Args:
            attributes (dict): 商品属性字典
        
        Returns:
            str: 商品的文本描述
        """
        text_parts = []
        
        # 按优先级添加商品属性
        if 'title' in attributes:
            text_parts.append(f"商品名称：{attributes['title']}")
        if 'category' in attributes:
            text_parts.append(f"类别：{attributes['category']}")
        if 'brand' in attributes:
            text_parts.append(f"品牌：{attributes['brand']}")
        if 'price' in attributes:
            text_parts.append(f"价格：{attributes['price']}元")
        if 'description' in attributes:
            text_parts.append(f"描述：{attributes['description']}")
        if 'features' in attributes:
            text_parts.append(f"特点：{', '.join(attributes['features'])}")
        if 'popularity' in attributes:
            text_parts.append(f"人气：{attributes['popularity']}")
        if 'avg_rating' in attributes:
            text_parts.append(f"评分：{attributes['avg_rating']}分")
        
        return '; '.join(text_parts)
    
    def _build_user_text(self, preferences):
        """
        构建用户偏好的文本描述
        
        将用户的各项偏好组合成结构化的文本描述，
        便于语义模型理解和编码。
        
        Args:
            preferences (dict): 用户偏好字典
        
        Returns:
            str: 用户偏好的文本描述
        """
        text_parts = []
        
        # 按优先级添加用户偏好
        if 'budget' in preferences:
            text_parts.append(f"预算：{preferences['budget']}元")
        if 'brand' in preferences:
            text_parts.append(f"品牌偏好：{preferences['brand']}")
        if 'category' in preferences:
            text_parts.append(f"类别偏好：{preferences['category']}")
        if 'features' in preferences:
            text_parts.append(f"功能需求：{', '.join(preferences['features'])}")
        if 'price_range' in preferences:
            text_parts.append(f"价格范围：{preferences['price_range']}")
        if 'style' in preferences:
            text_parts.append(f"风格偏好：{preferences['style']}")
        
        return '; '.join(text_parts)
    
    def compute_similarity(self, item_id, user_embedding):
        """
        计算商品与用户偏好的语义相似度
        
        使用余弦相似度衡量商品向量与用户偏好向量的匹配程度。
        
        Args:
            item_id: 商品ID
            user_embedding (numpy.ndarray): 用户偏好的向量表示
        
        Returns:
            float: 相似度得分，范围[0, 1]
        """
        if item_id not in self.item_embeddings:
            return 0.0
        
        item_embedding = self.item_embeddings[item_id]['embedding']
        
        # 计算余弦相似度
        return util.cos_sim(item_embedding, user_embedding).item()
    
    def rank_items_by_semantic_similarity(self, item_ids, user_embedding):
        """
        基于语义相似度对商品进行排序
        
        计算每个商品与用户偏好的相似度，并按相似度降序排序。
        
        Args:
            item_ids (list): 商品ID列表
            user_embedding (numpy.ndarray): 用户偏好的向量表示
        
        Returns:
            list: 排序后的列表，每个元素为(item_id, similarity)元组
        """
        similarities = []
        
        for item_id in item_ids:
            if item_id in self.item_embeddings:
                sim = self.compute_similarity(item_id, user_embedding)
                similarities.append((item_id, sim))
        
        # 按相似度降序排序
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities
    
    def convert_recommendation_to_text(self, item_id, score, features=None):
        """
        将推荐结果转换为文本描述
        
        将协同过滤生成的推荐得分和商品特征转换为LLM可理解的文本格式。
        
        Args:
            item_id: 商品ID
            score (float): 推荐得分
            features (dict, optional): 商品特征字典
        
        Returns:
            str: 推荐结果的文本描述
        """
        text_parts = [f"商品ID：{item_id}"]
        text_parts.append(f"推荐分数：{score:.4f}")
        
        # 添加商品特征信息
        if features:
            if 'title' in features:
                text_parts.append(f"商品名称：{features['title']}")
            if 'category' in features:
                text_parts.append(f"类别：{features['category']}")
            if 'brand' in features:
                text_parts.append(f"品牌：{features['brand']}")
            if 'price' in features:
                text_parts.append(f"价格：{features['price']}元")
            if 'avg_rating' in features:
                text_parts.append(f"平均评分：{features['avg_rating']}")
            if 'popularity' in features:
                text_parts.append(f"购买人数：{features['popularity']}人")
        
        return '\n'.join(text_parts)
    
    def batch_encode_items(self, items_dict):
        """
        批量编码商品
        
        对多个商品进行批量编码，提高处理效率。
        
        Args:
            items_dict (dict): 商品字典，key为商品ID，value为属性字典
        """
        for item_id, attributes in items_dict.items():
            self.encode_item(item_id, attributes)
    
    def save_embeddings(self, filepath):
        """
        保存向量表示到文件
        
        将商品和用户的向量表示保存到JSON文件，便于后续加载使用。
        
        Args:
            filepath (str): 保存文件路径
        """
        data = {
            'item_embeddings': {k: {'text': v['text']} for k, v in self.item_embeddings.items()},
            'user_embeddings': {k: {'text': v['text']} for k, v in self.user_embeddings.items()}
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def load_embeddings(self, filepath):
        """
        从文件加载向量表示
        
        从JSON文件加载之前保存的向量表示，并重新编码。
        
        Args:
            filepath (str): 文件路径
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 重新编码商品向量
        for item_id, info in data['item_embeddings'].items():
            embedding = self.model.encode(info['text'])
            self.item_embeddings[item_id] = {
                'embedding': embedding,
                'text': info['text']
            }
        
        # 重新编码用户偏好向量
        for user_id, info in data['user_embeddings'].items():
            embedding = self.model.encode(info['text'])
            self.user_embeddings[user_id] = {
                'embedding': embedding,
                'text': info['text']
            }
