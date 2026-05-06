"""
系统评估模块 (evaluator.py)
============================

功能描述：
    本模块实现了电商推荐系统的评估功能，包括推荐质量评估、对话质量评估、
    解释一致性评估、模型对比分析、消融实验和案例分析等。支持多种评估指标
    和统计检验方法。

主要类：
    Evaluator: 评估器类

评估指标：
    - NDCG@K: 归一化折损累计增益，衡量排序质量
    - Precision@K: 精确率，衡量推荐准确性
    - Recall@K: 召回率，衡量推荐全面性
    - 有效对话轮次: 衡量交互效率
    - 解释一致性: 衡量推荐解释与商品特征的匹配程度

使用示例：
    >>> evaluator = Evaluator()
    >>> results = evaluator.evaluate_system(system, test_data)
    >>> comparison = evaluator.compare_models(model_results)

作者：毕业设计项目
日期：2024年
"""

import numpy as np
from sklearn.metrics import ndcg_score, precision_score, recall_score
from scipy import stats
import pandas as pd
import json


class Evaluator:
    """
    评估器类
    
    提供推荐系统的全面评估功能，包括定量指标计算、
    统计检验、消融实验和案例分析。
    
    Attributes:
        results (dict): 评估结果存储
    """
    
    def __init__(self):
        """初始化评估器"""
        self.results = {}
    
    # ==================== 核心评估指标 ====================
    
    def evaluate_ndcg(self, y_true, y_score, k=10):
        """
        计算NDCG@K指标
        
        NDCG (Normalized Discounted Cumulative Gain) 是衡量排序质量的指标，
        考虑了推荐列表中物品的位置信息。
        
        Args:
            y_true (array): 真实相关性标签
            y_score (array): 预测相关性得分
            k (int): 截断位置
        
        Returns:
            float: NDCG@K得分
        """
        # 确保输入为二维数组
        if len(y_true.shape) == 1:
            y_true = y_true.reshape(1, -1)
            y_score = y_score.reshape(1, -1)
        
        return ndcg_score(y_true, y_score, k=k)
    
    def evaluate_precision(self, y_true, y_pred, k=10):
        """
        计算Precision@K指标
        
        衡量推荐列表中相关物品的比例。
        
        Args:
            y_true (array): 真实标签
            y_pred (array): 预测得分
            k (int): 截断位置
        
        Returns:
            float: Precision@K得分
        """
        y_pred_topk = np.zeros_like(y_true)
        
        # 选择Top-K物品
        for i in range(len(y_pred)):
            top_indices = np.argsort(y_pred[i])[::-1][:k]
            y_pred_topk[i, top_indices] = 1
        
        return precision_score(y_true, y_pred_topk, average='micro')
    
    def evaluate_recall(self, y_true, y_pred, k=10):
        """
        计算Recall@K指标
        
        衡量推荐列表覆盖真实相关物品的比例。
        
        Args:
            y_true (array): 真实标签
            y_pred (array): 预测得分
            k (int): 截断位置
        
        Returns:
            float: Recall@K得分
        """
        y_pred_topk = np.zeros_like(y_true)
        
        # 选择Top-K物品
        for i in range(len(y_pred)):
            top_indices = np.argsort(y_pred[i])[::-1][:k]
            y_pred_topk[i, top_indices] = 1
        
        return recall_score(y_true, y_pred_topk, average='micro')
    
    # ==================== 对话质量评估 ====================
    
    def evaluate_conversation_quality(self, dialogues):
        """
        评估对话质量
        
        计算平均对话轮次和任务完成率。
        
        Args:
            dialogues (list): 对话记录列表
        
        Returns:
            dict: 包含avg_turns和success_rate的字典
        """
        # 计算平均对话轮次
        avg_turns = np.mean([len(d['turns']) for d in dialogues])
        
        # 计算任务完成率
        success_count = sum(1 for d in dialogues if d.get('success', False))
        success_rate = success_count / len(dialogues) if dialogues else 0
        
        return {
            'avg_turns': avg_turns,
            'success_rate': success_rate
        }
    
    def evaluate_explanation_consistency(self, explanations, recommendations):
        """
        评估推荐解释一致性
        
        衡量推荐解释中是否包含商品的关键特征。
        
        Args:
            explanations (list): 推荐解释文本列表
            recommendations (list): 推荐商品列表
        
        Returns:
            float: 平均一致性得分
        """
        consistency_scores = []
        
        for exp, rec in zip(explanations, recommendations):
            # 提取推荐商品的特征
            rec_features = set()
            if 'category' in rec:
                rec_features.add(rec['category'])
            if 'brand' in rec:
                rec_features.add(rec['brand'])
            if 'price' in rec:
                rec_features.add(str(rec['price']))
            
            # 检查解释中是否包含这些特征
            exp_features = set()
            for feature in rec_features:
                if str(feature).lower() in exp.lower():
                    exp_features.add(feature)
            
            # 计算一致性比例
            consistency = len(exp_features) / len(rec_features) if rec_features else 1.0
            consistency_scores.append(consistency)
        
        return np.mean(consistency_scores)
    
    # ==================== 模型对比分析 ====================
    
    def compare_models(self, model_results, significance_level=0.05):
        """
        对比多个模型的性能
        
        使用方差分析(ANOVA)检验模型间是否存在显著差异。
        
        Args:
            model_results (dict): 各模型的评估结果
            significance_level (float): 显著性水平
        
        Returns:
            dict: 对比分析结果
        """
        metrics = ['ndcg', 'precision', 'recall']
        comparisons = {}
        
        for metric in metrics:
            # 收集各模型在该指标上的得分
            scores = [results[metric] for results in model_results.values()]
            
            if len(scores) >= 2:
                # 执行方差分析
                f_stat, p_value = stats.f_oneway(*scores)
                
                comparisons[metric] = {
                    'f_statistic': f_stat,
                    'p_value': p_value,
                    'significant': p_value < significance_level,
                    'means': {name: np.mean(results[metric]) for name, results in model_results.items()},
                    'stds': {name: np.std(results[metric]) for name, results in model_results.items()}
                }
        
        return comparisons
    
    # ==================== 消融实验 ====================
    
    def run_ablation_study(self, system, test_data, ablated_modules):
        """
        执行消融实验
        
        依次禁用各模块，评估其对系统性能的贡献。
        
        Args:
            system: 推荐系统实例
            test_data (dict): 测试数据
            ablated_modules (list): 待消融的模块列表
        
        Returns:
            dict: 消融实验结果
        """
        results = {}
        
        for module in ablated_modules:
            # 保存原始状态
            original_state = self._get_module_state(system, module)
            
            # 禁用模块
            self._disable_module(system, module)
            
            # 评估性能
            module_results = self.evaluate_system(system, test_data)
            
            # 恢复模块
            self._restore_module(system, module, original_state)
            
            results[module] = module_results
        
        # 评估完整系统性能
        full_results = self.evaluate_system(system, test_data)
        results['full_system'] = full_results
        
        return results
    
    def _get_module_state(self, system, module):
        """获取模块状态"""
        if module == 'semantic_mapping':
            return system.semantic_mapper
        elif module == 'llm':
            return system.agent.llm
        elif module == 'agent':
            return system.agent
        return None
    
    def _disable_module(self, system, module):
        """禁用指定模块"""
        if module == 'semantic_mapping':
            system.semantic_mapper = None
        elif module == 'llm':
            system.agent.llm = None
        elif module == 'agent':
            system.agent = None
    
    def _restore_module(self, system, module, state):
        """恢复模块状态"""
        if module == 'semantic_mapping':
            system.semantic_mapper = state
        elif module == 'llm':
            system.agent.llm = state
        elif module == 'agent':
            system.agent = state
    
    # ==================== 系统评估 ====================
    
    def evaluate_system(self, system, test_data):
        """
        评估推荐系统性能
        
        在测试数据上计算各项评估指标。
        
        Args:
            system: 推荐系统实例
            test_data (dict): 测试数据，key为用户ID，value为交互列表
        
        Returns:
            dict: 评估结果
        """
        ndcg_scores = []
        precision_scores = []
        recall_scores = []
        
        for user_id, interactions in test_data.items():
            # 生成推荐
            recommendations = system.generate_recommendations(user_id, n=10)
            
            # 构建真实标签向量
            y_true = np.array([1.0 if item in interactions else 0.0 
                             for item in system.product_database.keys()])
            
            # 构建预测得分向量
            y_score = np.zeros_like(y_true)
            rec_item_ids = [r['product_id'] for r in recommendations]
            item_id_to_idx = {item_id: idx for idx, item_id in enumerate(system.product_database.keys())}
            
            for rec in recommendations:
                if rec['product_id'] in item_id_to_idx:
                    y_score[item_id_to_idx[rec['product_id']]] = rec.get('score', 1.0)
            
            # 计算指标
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
    
    # ==================== 案例分析 ====================
    
    def analyze_cases(self, system, test_cases):
        """
        分析典型案例
        
        对指定的测试案例进行详细分析，记录系统响应和推荐结果。
        
        Args:
            system: 推荐系统实例
            test_cases (list): 测试案例列表
        
        Returns:
            list: 案例分析结果
        """
        case_results = []
        
        for case in test_cases:
            user_id = case['user_id']
            input_text = case['input']
            expected_output = case.get('expected_output', {})
            
            # 处理用户输入
            response = system.process_user_input(input_text, user_id)
            
            # 生成推荐
            recommendations = system.generate_recommendations(user_id, n=5)
            
            # 生成解释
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
    
    # ==================== 结果存储 ====================
    
    def save_results(self, filepath):
        """
        保存评估结果到文件
        
        Args:
            filepath (str): 文件路径
        """
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, ensure_ascii=False, indent=2)
    
    def load_results(self, filepath):
        """
        从文件加载评估结果
        
        Args:
            filepath (str): 文件路径
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            self.results = json.load(f)
