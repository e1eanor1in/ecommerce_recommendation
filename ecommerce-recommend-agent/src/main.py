import os
import json
import numpy as np
from src.data_loader import DataLoader
from src.recommender import CollaborativeFiltering
from src.mapping import SemanticMapper
from src.agent import RecommendationAgent, ProductSearchTool, InventoryCheckTool, UserProfileTool, PriceComparisonTool

class RecommendationSystem:
    def __init__(self, config=None):
        self.config = config or {
            'dataset': 'movielens',
            'algorithm': 'svd',
            'llm_type': 'huggingface',
            'model_name': 'lmsys/vicuna-7b-v1.5',
            'top_n': 10
        }
        
        self.data_loader = None
        self.recommender = None
        self.semantic_mapper = None
        self.agent = None
        
        self.product_database = {}
        self.inventory_database = {}
        self.user_profiles = {}
        
    def initialize(self):
        self.data_loader = DataLoader(
            dataset_name=self.config['dataset'],
            dataset_size='100k'
        )
        
        if self.config['dataset'] == 'movielens':
            self.data_loader.load_movielens()
        elif self.config['dataset'] == 'amazon':
            self.data_loader.load_amazon()
        
        self.data_loader.preprocess()
        self.user_profiles = self.data_loader.build_user_profiles()
        self.product_database = self.data_loader.build_item_features()
        
        self._build_inventory_database()
        
        surprise_data = self.data_loader.prepare_for_surprise()
        self.recommender = CollaborativeFiltering(algorithm=self.config['algorithm'])
        self.recommender.train_and_evaluate(surprise_data)
        
        self.semantic_mapper = SemanticMapper()
        self.semantic_mapper.batch_encode_items(self.product_database)
        
        self._initialize_agent()
    
    def _build_inventory_database(self):
        for item_id in self.product_database.keys():
            self.inventory_database[item_id] = {
                'stock': np.random.randint(0, 100),
                'warehouse': np.random.choice(['北京', '上海', '广州', '深圳'])
            }
    
    def _initialize_agent(self):
        tools = [
            ProductSearchTool(self.product_database),
            InventoryCheckTool(self.inventory_database),
            UserProfileTool(self.user_profiles),
            PriceComparisonTool(self.product_database)
        ]
        
        self.agent = RecommendationAgent(
            tools=tools,
            llm_type=self.config['llm_type'],
            model_name=self.config['model_name']
        )
    
    def get_candidate_items(self, user_id, n=20):
        return self.recommender.get_top_n_recommendations(user_id, n=n)
    
    def rank_by_semantic_similarity(self, user_id, candidate_items):
        if user_id not in self.semantic_mapper.user_embeddings:
            user_preferences = self.agent.user_preferences.get(user_id, {})
            self.semantic_mapper.encode_user_preferences(user_id, user_preferences)
        
        user_embedding = self.semantic_mapper.user_embeddings[user_id]['embedding']
        item_ids = [item[0] for item in candidate_items]
        
        ranked = self.semantic_mapper.rank_items_by_semantic_similarity(item_ids, user_embedding)
        
        return ranked
    
    def generate_recommendations(self, user_id, n=10):
        candidates = self.get_candidate_items(user_id, n=2*n)
        
        if self.agent.user_preferences.get(user_id):
            ranked = self.rank_by_semantic_similarity(user_id, candidates)
            top_items = ranked[:n]
            
            recommendations = []
            for item_id, similarity in top_items:
                if item_id in self.product_database:
                    recommendations.append({
                        'product_id': item_id,
                        'similarity': similarity,
                        **self.product_database[item_id]
                    })
        else:
            recommendations = []
            for item_id, score, features in candidates[:n]:
                recommendations.append({
                    'product_id': item_id,
                    'score': score,
                    **(features if features else {})
                })
        
        return recommendations
    
    def explain_recommendations(self, recommendations, user_id='default'):
        return self.agent.generate_explanation(recommendations, user_id)
    
    def process_user_input(self, user_input, user_id='default'):
        return self.agent.run(user_input, user_id)
    
    def update_user_preferences(self, user_id, feedback):
        return self.agent.update_preferences(user_id, feedback)
    
    def save_system_state(self, filepath):
        state = {
            'config': self.config,
            'user_preferences': self.agent.user_preferences
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
    
    def load_system_state(self, filepath):
        with open(filepath, 'r', encoding='utf-8') as f:
            state = json.load(f)
        
        self.config = state['config']
        self.agent.user_preferences = state.get('user_preferences', {})

if __name__ == '__main__':
    system = RecommendationSystem()
    system.initialize()
    
    test_user_id = '1'
    recommendations = system.generate_recommendations(test_user_id)
    
    print("推荐结果：")
    for i, rec in enumerate(recommendations[:5], 1):
        print(f"{i}. {rec.get('product_id', '')} - 评分: {rec.get('avg_rating', 0):.2f}")
    
    explanation = system.explain_recommendations(recommendations, test_user_id)
    print("\n推荐解释：")
    print(explanation)