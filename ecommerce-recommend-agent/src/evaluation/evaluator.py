import numpy as np
from sklearn.metrics import ndcg_score, precision_score, recall_score
from scipy import stats
import pandas as pd

class Evaluator:
    def __init__(self):
        self.results = {}
    
    def evaluate_ndcg(self, y_true, y_score, k=10):
        if len(y_true.shape) == 1:
            y_true = y_true.reshape(1, -1)
            y_score = y_score.reshape(1, -1)
        
        return ndcg_score(y_true, y_score, k=k)
    
    def evaluate_precision(self, y_true, y_pred, k=10):
        y_pred_topk = np.zeros_like(y_true)
        for i in range(len(y_pred)):
            top_indices = np.argsort(y_pred[i])[::-1][:k]
            y_pred_topk[i, top_indices] = 1
        
        return precision_score(y_true, y_pred_topk, average='micro')
    
    def evaluate_recall(self, y_true, y_pred, k=10):
        y_pred_topk = np.zeros_like(y_true)
        for i in range(len(y_pred)):
            top_indices = np.argsort(y_pred[i])[::-1][:k]
            y_pred_topk[i, top_indices] = 1
        
        return recall_score(y_true, y_pred_topk, average='micro')
    
    def evaluate_conversation_quality(self, dialogues):
        avg_turns = np.mean([len(d['turns']) for d in dialogues])
        
        success_count = sum(1 for d in dialogues if d.get('success', False))
        success_rate = success_count / len(dialogues) if dialogues else 0
        
        return {
            'avg_turns': avg_turns,
            'success_rate': success_rate
        }
    
    def evaluate_explanation_consistency(self, explanations, recommendations):
        consistency_scores = []
        
        for exp, rec in zip(explanations, recommendations):
            rec_features = set()
            if 'category' in rec:
                rec_features.add(rec['category'])
            if 'brand' in rec:
                rec_features.add(rec['brand'])
            if 'price' in rec:
                rec_features.add(str(rec['price']))
            
            exp_features = set()
            for feature in rec_features:
                if str(feature).lower() in exp.lower():
                    exp_features.add(feature)
            
            consistency = len(exp_features) / len(rec_features) if rec_features else 1.0
            consistency_scores.append(consistency)
        
        return np.mean(consistency_scores)
    
    def compare_models(self, model_results, significance_level=0.05):
        metrics = ['ndcg', 'precision', 'recall']
        comparisons = {}
        
        for metric in metrics:
            scores = [results[metric] for results in model_results.values()]
            
            if len(scores) >= 2:
                f_stat, p_value = stats.f_oneway(*scores)
                
                comparisons[metric] = {
                    'f_statistic': f_stat,
                    'p_value': p_value,
                    'significant': p_value < significance_level,
                    'means': {name: np.mean(results[metric]) for name, results in model_results.items()},
                    'stds': {name: np.std(results[metric]) for name, results in model_results.items()}
                }
        
        return comparisons
    
    def run_ablation_study(self, system, test_data, ablated_modules):
        results = {}
        
        for module in ablated_modules:
            original_state = self._get_module_state(system, module)
            
            self._disable_module(system, module)
            module_results = self.evaluate_system(system, test_data)
            
            self._restore_module(system, module, original_state)
            
            results[module] = module_results
        
        full_results = self.evaluate_system(system, test_data)
        results['full_system'] = full_results
        
        return results
    
    def _get_module_state(self, system, module):
        if module == 'semantic_mapping':
            return system.semantic_mapper
        elif module == 'llm':
            return system.agent.llm
        elif module == 'agent':
            return system.agent
        return None
    
    def _disable_module(self, system, module):
        if module == 'semantic_mapping':
            system.semantic_mapper = None
        elif module == 'llm':
            system.agent.llm = None
        elif module == 'agent':
            system.agent = None
    
    def _restore_module(self, system, module, state):
        if module == 'semantic_mapping':
            system.semantic_mapper = state
        elif module == 'llm':
            system.agent.llm = state
        elif module == 'agent':
            system.agent = state
    
    def evaluate_system(self, system, test_data):
        ndcg_scores = []
        precision_scores = []
        recall_scores = []
        
        for user_id, interactions in test_data.items():
            recommendations = system.generate_recommendations(user_id, n=10)
            
            y_true = np.array([1.0 if item in interactions else 0.0 
                             for item in system.product_database.keys()])
            y_score = np.zeros_like(y_true)
            
            rec_item_ids = [r['product_id'] for r in recommendations]
            item_id_to_idx = {item_id: idx for idx, item_id in enumerate(system.product_database.keys())}
            
            for rec in recommendations:
                if rec['product_id'] in item_id_to_idx:
                    y_score[item_id_to_idx[rec['product_id']]] = rec.get('score', 1.0)
            
            if np.sum(y_true) > 0:
                ndcg_scores.append(self.evaluate_ndcg(y_true, y_score, k=10))
                precision_scores.append(self.evaluate_precision(y_true, y_score, k=10))
                recall_scores.append(self.evaluate_recall(y_true, y_score, k=10))
        
        return {
            'ndcg': ndcg_scores,
            'precision': precision_scores,
            'recall': recall_scores,
            'mean_ndcg': np.mean(ndcg_scores),
            'mean_precision': np.mean(precision_scores),
            'mean_recall': np.mean(recall_scores)
        }
    
    def analyze_cases(self, system, test_cases):
        case_results = []
        
        for case in test_cases:
            user_id = case['user_id']
            input_text = case['input']
            expected_output = case.get('expected_output', {})
            
            response = system.process_user_input(input_text, user_id)
            recommendations = system.generate_recommendations(user_id, n=5)
            explanation = system.explain_recommendations(recommendations, user_id)
            
            case_results.append({
                'user_id': user_id,
                'input': input_text,
                'response': response,
                'recommendations': recommendations,
                'explanation': explanation,
                'expected_output': expected_output
            })
        
        return case_results
    
    def save_results(self, filepath):
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, ensure_ascii=False, indent=2)
    
    def load_results(self, filepath):
        with open(filepath, 'r', encoding='utf-8') as f:
            self.results = json.load(f)

import json