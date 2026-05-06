import pandas as pd
import numpy as np
from surprise import Dataset, Reader
from datasets import load_dataset

class DataLoader:
    def __init__(self, dataset_name='movielens', dataset_size='100k'):
        self.dataset_name = dataset_name
        self.dataset_size = dataset_size
        self.df = None
        self.item_features = None
        self.user_profiles = None
    
    def load_movielens(self):
        if self.dataset_size == '100k':
            dataset = load_dataset('movielens', '100k')
        elif self.dataset_size == '1m':
            dataset = load_dataset('movielens', '1m')
        else:
            dataset = load_dataset('movielens', '100k')
        
        self.df = pd.DataFrame(dataset['train'])
        self.df = pd.concat([self.df, pd.DataFrame(dataset['test'])])
        
        return self.df
    
    def load_amazon(self, category='Electronics'):
        dataset = load_dataset('amazon_us_reviews', f'{category}_v1_00')
        self.df = pd.DataFrame(dataset['train'])
        self.df = pd.concat([self.df, pd.DataFrame(dataset['test'])])
        self.df = self.df[['customer_id', 'product_id', 'star_rating']]
        self.df.columns = ['user_id', 'item_id', 'rating']
        return self.df
    
    def prepare_for_surprise(self):
        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(self.df[['user_id', 'item_id', 'rating']], reader)
        return data
    
    def build_user_profiles(self):
        self.user_profiles = {}
        grouped = self.df.groupby('user_id')
        
        for user_id, group in grouped:
            profile = {
                'avg_rating': group['rating'].mean(),
                'total_ratings': len(group),
                'rated_items': list(group['item_id'].unique()),
                'preferred_genres': []
            }
            self.user_profiles[user_id] = profile
        
        return self.user_profiles
    
    def build_item_features(self, items_df=None):
        if items_df is None:
            self.item_features = {}
            unique_items = self.df['item_id'].unique()
            for item_id in unique_items:
                self.item_features[item_id] = {
                    'popularity': len(self.df[self.df['item_id'] == item_id]),
                    'avg_rating': self.df[self.df['item_id'] == item_id]['rating'].mean()
                }
        else:
            self.item_features = items_df.to_dict('index')
        
        return self.item_features
    
    def preprocess(self):
        self.df = self.df.dropna()
        self.df['rating'] = self.df['rating'].astype(float)
        self.df = self.df[self.df['rating'].between(1, 5)]
        return self.df