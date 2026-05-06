import numpy as np
from surprise import SVD, KNNBasic, Dataset, accuracy
from surprise.model_selection import train_test_split, cross_validate
from collections import defaultdict
import pandas as pd

class CollaborativeFiltering:
    def __init__(self, algorithm='svd'):
        self.algorithm = algorithm
        self.model = None
        self.trainset = None
        self.testset = None
        self.similarity_matrix = None
    
    def build_model(self, data):
        self.trainset, self.testset = train_test_split(data, test_size=0.2)
        
        if self.algorithm == 'svd':
            self.model = SVD(n_factors=100, n_epochs=20, lr_all=0.005, reg_all=0.02)
        elif self.algorithm == 'itemcf':
            sim_options = {'name': 'cosine', 'user_based': False}
            self.model = KNNBasic(sim_options=sim_options)
        elif self.algorithm == 'usercf':
            sim_options = {'name': 'cosine', 'user_based': True}
            self.model = KNNBasic(sim_options=sim_options)
        
        self.model.fit(self.trainset)
    
    def train_and_evaluate(self, data):
        self.build_model(data)
        predictions = self.model.test(self.testset)
        
        results = {
            'rmse': accuracy.rmse(predictions, verbose=False),
            'mae': accuracy.mae(predictions, verbose=False)
        }
        
        cv_results = cross_validate(self.model, data, measures=['RMSE', 'MAE'], cv=5, verbose=False)
        results['cv_rmse_mean'] = np.mean(cv_results['test_rmse'])
        results['cv_mae_mean'] = np.mean(cv_results['test_mae'])
        
        return results
    
    def get_top_n_recommendations(self, user_id, n=10, item_features=None):
        try:
            inner_user_id = self.trainset.to_inner_uid(user_id)
        except ValueError:
            return []
        
        predictions = []
        for inner_item_id in self.trainset.all_items():
            item_id = self.trainset.to_raw_iid(inner_item_id)
            pred = self.model.predict(user_id, item_id)
            predictions.append((item_id, pred.est))
        
        predictions.sort(key=lambda x: x[1], reverse=True)
        
        if item_features:
            predictions = [
                (item_id, score, item_features.get(item_id, {}))
                for item_id, score in predictions[:n]
            ]
        
        return predictions[:n]
    
    def get_similar_items(self, item_id, n=5):
        if self.algorithm == 'itemcf':
            try:
                inner_item_id = self.trainset.to_inner_iid(item_id)
                neighbors = self.model.get_neighbors(inner_item_id, k=n)
                similar_items = [(self.trainset.to_raw_iid(inner_id), 1.0) for inner_id in neighbors]
                return similar_items
            except ValueError:
                return []
        return []
    
    def update_model(self, new_data):
        self.trainset = self.trainset.build_testset()
        self.trainset += new_data
        self.model.fit(self.trainset)
    
    def get_predicted_rating(self, user_id, item_id):
        try:
            pred = self.model.predict(user_id, item_id)
            return pred.est
        except Exception:
            return None