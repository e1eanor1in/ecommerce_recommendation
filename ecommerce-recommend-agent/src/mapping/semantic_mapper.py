import numpy as np
from sentence_transformers import SentenceTransformer, util
import json

class SemanticMapper:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)
        self.item_embeddings = {}
        self.user_embeddings = {}
    
    def encode_item(self, item_id, item_attributes):
        text_representation = self._build_item_text(item_attributes)
        embedding = self.model.encode(text_representation)
        self.item_embeddings[item_id] = {
            'embedding': embedding,
            'text': text_representation
        }
        return embedding
    
    def encode_user_preferences(self, user_id, preferences):
        text_representation = self._build_user_text(preferences)
        embedding = self.model.encode(text_representation)
        self.user_embeddings[user_id] = {
            'embedding': embedding,
            'text': text_representation
        }
        return embedding
    
    def _build_item_text(self, attributes):
        text_parts = []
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
        text_parts = []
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
        if item_id not in self.item_embeddings:
            return 0.0
        item_embedding = self.item_embeddings[item_id]['embedding']
        return util.cos_sim(item_embedding, user_embedding).item()
    
    def rank_items_by_semantic_similarity(self, item_ids, user_embedding):
        similarities = []
        for item_id in item_ids:
            if item_id in self.item_embeddings:
                sim = self.compute_similarity(item_id, user_embedding)
                similarities.append((item_id, sim))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities
    
    def convert_recommendation_to_text(self, item_id, score, features=None):
        text_parts = [f"商品ID：{item_id}"]
        text_parts.append(f"推荐分数：{score:.4f}")
        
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
        for item_id, attributes in items_dict.items():
            self.encode_item(item_id, attributes)
    
    def save_embeddings(self, filepath):
        data = {
            'item_embeddings': {k: {'text': v['text']} for k, v in self.item_embeddings.items()},
            'user_embeddings': {k: {'text': v['text']} for k, v in self.user_embeddings.items()}
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def load_embeddings(self, filepath):
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        for item_id, info in data['item_embeddings'].items():
            embedding = self.model.encode(info['text'])
            self.item_embeddings[item_id] = {
                'embedding': embedding,
                'text': info['text']
            }
        
        for user_id, info in data['user_embeddings'].items():
            embedding = self.model.encode(info['text'])
            self.user_embeddings[user_id] = {
                'embedding': embedding,
                'text': info['text']
            }