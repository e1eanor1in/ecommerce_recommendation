"""
协同过滤推荐模块 (collaborative_filtering.py)
=============================================

功能描述：
    本模块实现了基于协同过滤的推荐算法，包括SVD矩阵分解、基于用户的协同过滤(UserCF)
    和基于物品的协同过滤(ItemCF)。用于生成候选商品池，是混合推荐架构的底层模块。

主要类：
    CollaborativeFiltering: 协同过滤推荐器类

算法说明：
    - SVD: 奇异值分解，通过矩阵分解预测用户对物品的评分
    - UserCF: 基于用户的协同过滤，推荐相似用户喜欢的物品
    - ItemCF: 基于物品的协同过滤，推荐与用户历史偏好相似的物品

使用示例：
    >>> cf = CollaborativeFiltering(algorithm='svd')
    >>> cf.train_and_evaluate(data)
    >>> recommendations = cf.get_top_n_recommendations(user_id='1', n=10)

作者：毕业设计项目
日期：2024年
"""

import numpy as np
from surprise import SVD, KNNBasic, Dataset, accuracy
from surprise.model_selection import train_test_split, cross_validate
from collections import defaultdict
import pandas as pd


class CollaborativeFiltering:
    """
    协同过滤推荐器类
    
    实现多种协同过滤算法，支持模型训练、评估和推荐生成。
    
    Attributes:
        algorithm (str): 使用的算法类型，支持'svd'、'itemcf'、'usercf'
        model: 训练好的推荐模型
        trainset: 训练数据集
        testset: 测试数据集
        similarity_matrix: 相似度矩阵（仅KNN算法）
    """
    
    def __init__(self, algorithm='svd'):
        """
        初始化协同过滤推荐器
        
        Args:
            algorithm (str): 算法类型，可选'svd'、'itemcf'、'usercf'，默认为'svd'
        """
        self.algorithm = algorithm
        self.model = None
        self.trainset = None
        self.testset = None
        self.similarity_matrix = None
    
    def build_model(self, data):
        """
        构建并训练推荐模型
        
        根据指定的算法类型初始化模型并进行训练。
        数据集按8:2比例划分为训练集和测试集。
        
        Args:
            data (Dataset): Surprise库的Dataset对象
        """
        # 划分训练集和测试集
        self.trainset, self.testset = train_test_split(data, test_size=0.2)
        
        # 根据算法类型选择模型
        if self.algorithm == 'svd':
            # SVD矩阵分解：n_factors为隐因子维度，n_epochs为迭代次数
            self.model = SVD(n_factors=100, n_epochs=20, lr_all=0.005, reg_all=0.02)
        elif self.algorithm == 'itemcf':
            # ItemCF：基于物品的协同过滤，使用余弦相似度
            sim_options = {'name': 'cosine', 'user_based': False}
            self.model = KNNBasic(sim_options=sim_options)
        elif self.algorithm == 'usercf':
            # UserCF：基于用户的协同过滤，使用余弦相似度
            sim_options = {'name': 'cosine', 'user_based': True}
            self.model = KNNBasic(sim_options=sim_options)
        
        # 训练模型
        self.model.fit(self.trainset)
    
    def train_and_evaluate(self, data):
        """
        训练模型并进行评估
        
        训练模型后，计算RMSE和MAE指标，并进行5折交叉验证。
        
        Args:
            data (Dataset): Surprise库的Dataset对象
        
        Returns:
            dict: 包含RMSE、MAE及交叉验证结果的字典
        """
        self.build_model(data)
        
        # 在测试集上进行预测
        predictions = self.model.test(self.testset)
        
        # 计算评估指标
        results = {
            'rmse': accuracy.rmse(predictions, verbose=False),  # 均方根误差
            'mae': accuracy.mae(predictions, verbose=False)     # 平均绝对误差
        }
        
        # 5折交叉验证
        cv_results = cross_validate(self.model, data, measures=['RMSE', 'MAE'], cv=5, verbose=False)
        results['cv_rmse_mean'] = np.mean(cv_results['test_rmse'])  # 交叉验证RMSE均值
        results['cv_mae_mean'] = np.mean(cv_results['test_mae'])    # 交叉验证MAE均值
        
        return results
    
    def get_top_n_recommendations(self, user_id, n=10, item_features=None):
        """
        获取用户的Top-N推荐
        
        预测用户对所有未交互物品的评分，返回评分最高的N个物品。
        
        Args:
            user_id: 用户ID
            n (int): 返回的推荐数量，默认为10
            item_features (dict, optional): 商品特征字典，用于丰富返回结果
        
        Returns:
            list: 推荐列表，每个元素为(item_id, score)或(item_id, score, features)元组
        """
        # 检查用户是否存在
        try:
            inner_user_id = self.trainset.to_inner_uid(user_id)
        except ValueError:
            return []  # 用户不存在，返回空列表
        
        # 预测用户对所有物品的评分
        predictions = []
        for inner_item_id in self.trainset.all_items():
            item_id = self.trainset.to_raw_iid(inner_item_id)
            pred = self.model.predict(user_id, item_id)
            predictions.append((item_id, pred.est))
        
        # 按预测评分降序排序
        predictions.sort(key=lambda x: x[1], reverse=True)
        
        # 如果提供了商品特征，附加到结果中
        if item_features:
            predictions = [
                (item_id, score, item_features.get(item_id, {}))
                for item_id, score in predictions[:n]
            ]
        
        return predictions[:n]
    
    def get_similar_items(self, item_id, n=5):
        """
        获取相似物品
        
        基于物品协同过滤算法，找出与指定物品最相似的N个物品。
        仅在使用ItemCF算法时有效。
        
        Args:
            item_id: 物品ID
            n (int): 返回的相似物品数量，默认为5
        
        Returns:
            list: 相似物品列表，每个元素为(item_id, similarity)元组
        """
        if self.algorithm == 'itemcf':
            try:
                inner_item_id = self.trainset.to_inner_iid(item_id)
                # 获取最相似的K个邻居
                neighbors = self.model.get_neighbors(inner_item_id, k=n)
                similar_items = [(self.trainset.to_raw_iid(inner_id), 1.0) for inner_id in neighbors]
                return similar_items
            except ValueError:
                return []
        return []
    
    def update_model(self, new_data):
        """
        增量更新模型
        
        将新数据加入训练集并重新训练模型，
        用于实现动态偏好更新机制。
        
        Args:
            new_data: 新的用户-物品交互数据
        """
        self.trainset = self.trainset.build_testset()
        self.trainset += new_data
        self.model.fit(self.trainset)
    
    def get_predicted_rating(self, user_id, item_id):
        """
        获取预测评分
        
        预测指定用户对指定物品的评分。
        
        Args:
            user_id: 用户ID
            item_id: 物品ID
        
        Returns:
            float: 预测评分，如果预测失败则返回None
        """
        try:
            pred = self.model.predict(user_id, item_id)
            return pred.est
        except Exception:
            return None
