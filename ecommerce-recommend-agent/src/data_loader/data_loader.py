"""
数据加载模块 (data_loader.py)
=============================

功能描述：
    本模块负责加载和预处理电商推荐系统所需的数据集，支持MovieLens和Amazon数据集。
    主要功能包括数据加载、数据预处理、用户画像构建和商品特征提取。

主要类：
    DataLoader: 数据加载器类，提供数据加载和预处理功能

使用示例：
    >>> loader = DataLoader(dataset_name='movielens', dataset_size='100k')
    >>> df = loader.load_movielens()
    >>> loader.preprocess()
    >>> user_profiles = loader.build_user_profiles()

作者：毕业设计项目
日期：2024年
"""

import pandas as pd
import numpy as np
from surprise import Dataset, Reader
from datasets import load_dataset


class DataLoader:
    """
    数据加载器类
    
    负责加载、预处理电商推荐系统所需的数据集，并构建用户画像和商品特征。
    
    Attributes:
        dataset_name (str): 数据集名称，支持'movielens'和'amazon'
        dataset_size (str): 数据集规模，如'100k'、'1m'
        df (DataFrame): 加载的原始数据
        item_features (dict): 商品特征字典
        user_profiles (dict): 用户画像字典
    """
    
    def __init__(self, dataset_name='movielens', dataset_size='100k'):
        """
        初始化数据加载器
        
        Args:
            dataset_name (str): 数据集名称，默认为'movielens'
            dataset_size (str): 数据集规模，默认为'100k'
        """
        self.dataset_name = dataset_name
        self.dataset_size = dataset_size
        self.df = None
        self.item_features = None
        self.user_profiles = None
    
    def load_movielens(self):
        """
        加载MovieLens数据集
        
        支持加载100K和1M规模的MovieLens数据集，
        数据包含用户对电影的评分记录。
        
        Returns:
            DataFrame: 包含user_id, item_id, rating等列的数据框
        """
        # 根据数据集规模选择对应的配置
        if self.dataset_size == '100k':
            dataset = load_dataset('movielens', '100k')
        elif self.dataset_size == '1m':
            dataset = load_dataset('movielens', '1m')
        else:
            dataset = load_dataset('movielens', '100k')
        
        # 合并训练集和测试集
        self.df = pd.DataFrame(dataset['train'])
        self.df = pd.concat([self.df, pd.DataFrame(dataset['test'])])
        
        return self.df
    
    def load_amazon(self, category='Electronics'):
        """
        加载Amazon商品评论数据集
        
        加载指定类别的Amazon商品评论数据，
        提取用户ID、商品ID和评分信息。
        
        Args:
            category (str): 商品类别，默认为'Electronics'
        
        Returns:
            DataFrame: 包含user_id, item_id, rating等列的数据框
        """
        dataset = load_dataset('amazon_us_reviews', f'{category}_v1_00')
        self.df = pd.DataFrame(dataset['train'])
        self.df = pd.concat([self.df, pd.DataFrame(dataset['test'])])
        
        # 提取关键字段并重命名
        self.df = self.df[['customer_id', 'product_id', 'star_rating']]
        self.df.columns = ['user_id', 'item_id', 'rating']
        return self.df
    
    def prepare_for_surprise(self):
        """
        准备Surprise库所需的数据格式
        
        将DataFrame转换为Surprise库可用的Dataset对象，
        用于协同过滤模型训练。
        
        Returns:
            Dataset: Surprise库的Dataset对象
        """
        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(self.df[['user_id', 'item_id', 'rating']], reader)
        return data
    
    def build_user_profiles(self):
        """
        构建用户画像
        
        根据用户历史行为数据，计算每个用户的统计特征，
        包括平均评分、评分总数、已评分商品列表等。
        
        Returns:
            dict: 用户画像字典，key为用户ID，value为画像信息
        """
        self.user_profiles = {}
        grouped = self.df.groupby('user_id')
        
        for user_id, group in grouped:
            profile = {
                'avg_rating': group['rating'].mean(),      # 用户平均评分
                'total_ratings': len(group),               # 评分总数
                'rated_items': list(group['item_id'].unique()),  # 已评分商品
                'preferred_genres': []                     # 偏好类别（待填充）
            }
            self.user_profiles[user_id] = profile
        
        return self.user_profiles
    
    def build_item_features(self, items_df=None):
        """
        构建商品特征
        
        提取每个商品的统计特征，包括流行度和平均评分。
        如果提供了额外的商品信息DataFrame，则合并这些信息。
        
        Args:
            items_df (DataFrame, optional): 额外的商品信息数据框
        
        Returns:
            dict: 商品特征字典，key为商品ID，value为特征信息
        """
        if items_df is None:
            # 从交互数据中提取基本特征
            self.item_features = {}
            unique_items = self.df['item_id'].unique()
            for item_id in unique_items:
                item_data = self.df[self.df['item_id'] == item_id]
                self.item_features[item_id] = {
                    'popularity': len(item_data),           # 商品流行度（交互次数）
                    'avg_rating': item_data['rating'].mean()  # 平均评分
                }
        else:
            # 使用提供的商品信息
            self.item_features = items_df.to_dict('index')
        
        return self.item_features
    
    def preprocess(self):
        """
        数据预处理
        
        对原始数据进行清洗，包括：
        1. 删除缺失值
        2. 转换评分数据类型
        3. 过滤异常评分值
        
        Returns:
            DataFrame: 预处理后的数据框
        """
        # 删除缺失值
        self.df = self.df.dropna()
        
        # 转换评分类型
        self.df['rating'] = self.df['rating'].astype(float)
        
        # 过滤异常评分（只保留1-5分的记录）
        self.df = self.df[self.df['rating'].between(1, 5)]
        return self.df
