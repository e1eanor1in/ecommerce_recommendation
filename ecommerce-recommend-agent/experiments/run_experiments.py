import os
import json
import numpy as np
import sys
sys.path.append('/workspace/ecommerce-recommend-agent')

from src.main import RecommendationSystem
from src.evaluation.evaluator import Evaluator

def run_comparison_experiments():
    print("=== 开始对比实验 ===")
    
    systems = {
        'hybrid': RecommendationSystem({'algorithm': 'svd', 'llm_type': 'huggingface'}),
        'cf_only': RecommendationSystem({'algorithm': 'svd', 'llm_type': 'none'}),
        'llm_only': RecommendationSystem({'algorithm': 'none', 'llm_type': 'huggingface'})
    }
    
    for name, system in systems.items():
        print(f"初始化{name}系统...")
        try:
            system.initialize()
        except Exception as e:
            print(f"初始化{name}失败: {e}")
    
    evaluator = Evaluator()
    
    test_users = list(systems['hybrid'].user_profiles.keys())[:100]
    test_data = {}
    
    for user_id in test_users:
        if user_id in systems['hybrid'].data_loader.df['user_id'].values:
            user_interactions = systems['hybrid'].data_loader.df[
                systems['hybrid'].data_loader.df['user_id'] == user_id
            ]['item_id'].unique()
            test_data[user_id] = list(user_interactions)
    
    results = {}
    for name, system in systems.items():
        print(f"评估{name}系统...")
        try:
            results[name] = evaluator.evaluate_system(system, test_data)
            print(f"{name} - NDCG@10: {results[name]['mean_ndcg']:.4f}")
            print(f"{name} - Precision@10: {results[name]['mean_precision']:.4f}")
            print(f"{name} - Recall@10: {results[name]['mean_recall']:.4f}")
        except Exception as e:
            print(f"评估{name}失败: {e}")
    
    comparison = evaluator.compare_models(results)
    print("\n=== 对比分析结果 ===")
    print(json.dumps(comparison, ensure_ascii=False, indent=2))
    
    with open('/workspace/ecommerce-recommend-agent/experiments/comparison_results.json', 'w', encoding='utf-8') as f:
        json.dump({
            'results': results,
            'comparison': comparison
        }, f, ensure_ascii=False, indent=2)
    
    print("对比实验完成，结果已保存")

def run_ablation_study():
    print("\n=== 开始消融实验 ===")
    
    system = RecommendationSystem({'algorithm': 'svd', 'llm_type': 'huggingface'})
    system.initialize()
    
    evaluator = Evaluator()
    
    test_users = list(system.user_profiles.keys())[:50]
    test_data = {}
    
    for user_id in test_users:
        if user_id in system.data_loader.df['user_id'].values:
            user_interactions = system.data_loader.df[
                system.data_loader.df['user_id'] == user_id
            ]['item_id'].unique()
            test_data[user_id] = list(user_interactions)
    
    ablated_modules = ['semantic_mapping', 'llm', 'agent']
    ablation_results = evaluator.run_ablation_study(system, test_data, ablated_modules)
    
    print("\n=== 消融实验结果 ===")
    for module, result in ablation_results.items():
        print(f"{module}:")
        print(f"  NDCG@10: {result['mean_ndcg']:.4f}")
        print(f"  Precision@10: {result['mean_precision']:.4f}")
        print(f"  Recall@10: {result['mean_recall']:.4f}")
    
    with open('/workspace/ecommerce-recommend-agent/experiments/ablation_results.json', 'w', encoding='utf-8') as f:
        json.dump(ablation_results, f, ensure_ascii=False, indent=2)
    
    print("消融实验完成，结果已保存")

def run_case_analysis():
    print("\n=== 开始案例分析 ===")
    
    system = RecommendationSystem({'algorithm': 'svd', 'llm_type': 'huggingface'})
    system.initialize()
    
    evaluator = Evaluator()
    
    test_cases = [
        {
            'user_id': '1',
            'input': '我想买一部手机，预算在3000元左右，拍照功能要好',
            'expected_output': {'category': '手机', 'budget': 3000, 'features': ['拍照']}
        },
        {
            'user_id': '2',
            'input': '推荐一些适合送给女朋友的生日礼物',
            'expected_output': {'category': '礼品', 'recipient': '女朋友', 'occasion': '生日'}
        },
        {
            'user_id': '3',
            'input': '给我推荐几款笔记本电脑，用于编程开发',
            'expected_output': {'category': '笔记本电脑', 'use_case': '编程开发'}
        },
        {
            'user_id': '4',
            'input': '价格在500-1000元之间的耳机',
            'expected_output': {'category': '耳机', 'price_range': '500-1000'}
        },
        {
            'user_id': '5',
            'input': '我想要一款轻便的旅行箱',
            'expected_output': {'category': '旅行箱', 'features': ['轻便']}
        }
    ]
    
    case_results = evaluator.analyze_cases(system, test_cases)
    
    print("\n=== 案例分析结果 ===")
    for i, case in enumerate(case_results):
        print(f"案例{i+1}:")
        print(f"  用户输入: {case['input']}")
        print(f"  Agent响应: {case['response'][:100]}...")
        print(f"  推荐数量: {len(case['recommendations'])}")
        print(f"  解释: {case['explanation'][:100]}...")
        print()
    
    with open('/workspace/ecommerce-recommend-agent/experiments/case_results.json', 'w', encoding='utf-8') as f:
        json.dump(case_results, f, ensure_ascii=False, indent=2)
    
    print("案例分析完成，结果已保存")

if __name__ == '__main__':
    run_comparison_experiments()
    run_ablation_study()