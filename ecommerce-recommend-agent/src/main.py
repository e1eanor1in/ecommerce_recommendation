"""
主系统集成模块 (main.py)
=========================

功能描述：
    本模块是电商智能推荐系统的主入口，负责整合各子模块（数据加载、协同过滤、
    语义映射、ReAct Agent）实现完整的推荐流程。系统采用三层混合架构：
    底层协同过滤生成候选池、中间语义映射层解决语义鸿沟、上层LLM决策层处理交互。

主要类：
    RecommendationSystem: 推荐系统主类

系统架构：
    ┌─────────────────────────────────────────────────────────────┐
    │                    用户交互层                               │
    │     自然语言输入 → 意图理解 → 偏好提取 → 推荐输出           │
    ├─────────────────────────────────────────────────────────────┤
    │                    LLM决策与Agent层                        │
    │  [意图识别] [偏好提取] [工具调用] [推荐解释生成]            │
    ├─────────────────────────────────────────────────────────────┤
    │                    语义映射层                              │
    │     推荐得分 → 文本表示 → 语义相似度计算 → 重排序          │
    ├─────────────────────────────────────────────────────────────┤
    │                    候选商品池生成层                        │
    │              协同过滤算法（ItemCF/SVD）                    │
    ├─────────────────────────────────────────────────────────────┤
    │                    数据层                                  │
    │         [用户数据] [商品数据] [交互数据] [画像数据]          │
    └─────────────────────────────────────────────────────────────┘

使用示例：
    >>> system = RecommendationSystem()
    >>> system.initialize()
    >>> recommendations = system.generate_recommendations(user_id='1')
    >>> explanation = system.explain_recommendations(recommendations)

作者：毕业设计项目
日期：2024年
"""

import os
import json
import numpy as np
from src.data_loader import DataLoader
from src.recommender import CollaborativeFiltering
from src.mapping import SemanticMapper
from src.agent import RecommendationAgent, ProductSearchTool, InventoryCheckTool, UserProfileTool, PriceComparisonTool


class RecommendationSystem:
    """
    推荐系统主类
    
    整合数据加载、协同过滤、语义映射和Agent模块，
    提供完整的端到端推荐服务。
    
    Attributes:
        config (dict): 系统配置字典
        data_loader (DataLoader): 数据加载器实例
        recommender (CollaborativeFiltering): 协同过滤推荐器实例
        semantic_mapper (SemanticMapper): 语义映射器实例
        agent (RecommendationAgent): ReAct Agent实例
        product_database (dict): 商品数据库
        inventory_database (dict): 库存数据库
        user_profiles (dict): 用户画像数据
    """
    
    def __init__(self, config=None):
        """
        初始化推荐系统
        
        Args:
            config (dict, optional): 系统配置字典，包含以下键：
                - dataset: 数据集名称（'movielens'或'amazon'）
                - algorithm: 协同过滤算法（'svd'、'itemcf'、'usercf'）
                - llm_type: LLM类型（'huggingface'或'openai'）
                - model_name: LLM模型名称
                - top_n: 默认推荐数量
        """
        # 设置默认配置
        self.config = config or {
            'dataset': 'movielens',
            'algorithm': 'svd',
            'llm_type': 'huggingface',
            'model_name': 'lmsys/vicuna-7b-v1.5',
            'top_n': 10
        }
        
        # 初始化各模块引用
        self.data_loader = None
        self.recommender = None
        self.semantic_mapper = None
        self.agent = None
        
        # 数据存储
        self.product_database = {}
        self.inventory_database = {}
        self.user_profiles = {}
        
    def initialize(self):
        """
        初始化系统
        
        按顺序完成以下初始化步骤：
        1. 加载和预处理数据
        2. 构建用户画像和商品特征
        3. 训练协同过滤模型
        4. 初始化语义映射器
        5. 初始化ReAct Agent
        """
        # 步骤1：初始化数据加载器
        self.data_loader = DataLoader(
            dataset_name=self.config['dataset'],
            dataset_size='100k'
        )
        
        # 步骤2：加载数据集
        if self.config['dataset'] == 'movielens':
            self.data_loader.load_movielens()
        elif self.config['dataset'] == 'amazon':
            self.data_loader.load_amazon()
        
        # 步骤3：数据预处理
        self.data_loader.preprocess()
        
        # 步骤4：构建用户画像和商品特征
        self.user_profiles = self.data_loader.build_user_profiles()
        self.product_database = self.data_loader.build_item_features()
        
        # 步骤5：构建库存数据库（模拟数据）
        self._build_inventory_database()
        
        # 步骤6：训练协同过滤模型
        surprise_data = self.data_loader.prepare_for_surprise()
        self.recommender = CollaborativeFiltering(algorithm=self.config['algorithm'])
        self.recommender.train_and_evaluate(surprise_data)
        
        # 步骤7：初始化语义映射器
        self.semantic_mapper = SemanticMapper()
        self.semantic_mapper.batch_encode_items(self.product_database)
        
        # 步骤8：初始化Agent
        self._initialize_agent()
    
    def _build_inventory_database(self):
        """
        构建库存数据库
        
        为每个商品生成模拟的库存信息，包括库存数量和仓库位置。
        在实际应用中，这些数据应从真实的库存系统获取。
        """
        for item_id in self.product_database.keys():
            self.inventory_database[item_id] = {
                'stock': np.random.randint(0, 100),  # 随机库存数量
                'warehouse': np.random.choice(['北京', '上海', '广州', '深圳'])  # 随机仓库位置
            }
    
    def _initialize_agent(self):
        """
        初始化ReAct Agent
        
        创建工具实例并初始化Agent。
        """
        # 创建工具列表
        tools = [
            ProductSearchTool(self.product_database),
            InventoryCheckTool(self.inventory_database),
            UserProfileTool(self.user_profiles),
            PriceComparisonTool(self.product_database)
        ]
        
        # 初始化Agent
        self.agent = RecommendationAgent(
            tools=tools,
            llm_type=self.config['llm_type'],
            model_name=self.config['model_name']
        )
    
    def get_candidate_items(self, user_id, n=20):
        """
        获取候选商品列表
        
        使用协同过滤算法生成初始候选商品池。
        
        Args:
            user_id: 用户ID
            n (int): 候选商品数量
        
        Returns:
            list: 候选商品列表
        """
        return self.recommender.get_top_n_recommendations(user_id, n=n)
    
    def rank_by_semantic_similarity(self, user_id, candidate_items):
        """
        基于语义相似度重排序
        
        使用语义映射层对候选商品进行重排序，
        使推荐结果更符合用户的语义偏好。
        
        Args:
            user_id: 用户ID
            candidate_items (list): 候选商品列表
        
        Returns:
            list: 重排序后的商品列表
        """
        # 编码用户偏好
        if user_id not in self.semantic_mapper.user_embeddings:
            user_preferences = self.agent.user_preferences.get(user_id, {})
            self.semantic_mapper.encode_user_preferences(user_id, user_preferences)
        
        # 获取用户偏好向量
        user_embedding = self.semantic_mapper.user_embeddings[user_id]['embedding']
        
        # 提取商品ID列表
        item_ids = [item[0] for item in candidate_items]
        
        # 基于语义相似度排序
        ranked = self.semantic_mapper.rank_items_by_semantic_similarity(item_ids, user_embedding)
        
        return ranked
    
    def generate_recommendations(self, user_id, n=10):
        """
        生成推荐结果
        
        完整的推荐流程：
        1. 协同过滤生成候选池
        2. 语义相似度重排序（如果用户有偏好信息）
        3. 返回Top-N推荐
        
        Args:
            user_id: 用户ID
            n (int): 推荐数量
        
        Returns:
            list: 推荐商品列表
        """
        # 步骤1：获取候选商品
        candidates = self.get_candidate_items(user_id, n=2*n)
        
        # 步骤2：根据是否有用户偏好选择排序策略
        if self.agent.user_preferences.get(user_id):
            # 有偏好信息：使用语义相似度重排序
            ranked = self.rank_by_semantic_similarity(user_id, candidates)
            top_items = ranked[:n]
            
            # 构建推荐结果
            recommendations = []
            for item_id, similarity in top_items:
                if item_id in self.product_database:
                    recommendations.append({
                        'product_id': item_id,
                        'similarity': similarity,
                        **self.product_database[item_id]
                    })
        else:
            # 无偏好信息：直接使用协同过滤结果
            recommendations = []
            for item_id, score, features in candidates[:n]:
                recommendations.append({
                    'product_id': item_id,
                    'score': score,
                    **(features if features else {})
                })
        
        return recommendations
    
    def explain_recommendations(self, recommendations, user_id='default'):
        """
        生成推荐解释
        
        使用LLM为推荐结果生成自然语言解释。
        
        Args:
            recommendations (list): 推荐商品列表
            user_id (str): 用户ID
        
        Returns:
            str: 推荐解释文本
        """
        return self.agent.generate_explanation(recommendations, user_id)
    
    def process_user_input(self, user_input, user_id='default'):
        """
        处理用户输入
        
        接收用户自然语言输入，通过Agent处理并返回响应。
        
        Args:
            user_input (str): 用户输入文本
            user_id (str): 用户ID
        
        Returns:
            str: Agent响应文本
        """
        return self.agent.run(user_input, user_id)
    
    def update_user_preferences(self, user_id, feedback):
        """
        更新用户偏好
        
        根据用户反馈更新偏好存储，实现动态偏好调整。
        
        Args:
            user_id: 用户ID
            feedback (str): 用户反馈文本
        
        Returns:
            dict: 更新后的用户偏好
        """
        return self.agent.update_preferences(user_id, feedback)
    
    def save_system_state(self, filepath):
        """
        保存系统状态
        
        将系统配置和用户偏好保存到文件。
        
        Args:
            filepath (str): 保存文件路径
        """
        state = {
            'config': self.config,
            'user_preferences': self.agent.user_preferences
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
    
    def load_system_state(self, filepath):
        """
        加载系统状态
        
        从文件加载系统配置和用户偏好。
        
        Args:
            filepath (str): 文件路径
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            state = json.load(f)
        
        self.config = state['config']
        self.agent.user_preferences = state.get('user_preferences', {})


# ==================== 主程序入口 ====================

if __name__ == '__main__':
    # 创建推荐系统实例
    system = RecommendationSystem()
    system.initialize()
    
    # 测试用户ID
    test_user_id = '1'
    
    # 生成推荐
    recommendations = system.generate_recommendations(test_user_id)
    
    # 打印推荐结果
    print("推荐结果：")
    for i, rec in enumerate(recommendations[:5], 1):
        print(f"{i}. {rec.get('product_id', '')} - 评分: {rec.get('avg_rating', 0):.2f}")
    
    # 生成推荐解释
    explanation = system.explain_recommendations(recommendations, test_user_id)
    print("\n推荐解释：")
    print(explanation)
