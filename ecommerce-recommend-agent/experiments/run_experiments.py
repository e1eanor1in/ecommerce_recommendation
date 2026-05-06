"""
实验运行脚本 (run_experiments.py)
=================================

功能描述：
    本脚本是电商推荐系统的实验执行入口，负责运行对比实验、消融实验和案例分析。
    实验结果将保存到JSON文件中，便于后续分析和论文撰写。

实验内容：
    1. 对比实验：比较纯协同过滤、纯LLM和混合Agent三种方案的性能
    2. 消融实验：验证语义映射层、LLM决策层等模块的有效性
    3. 案例分析：分析典型用户对话场景下的系统表现

评估指标：
    - NDCG@10: 归一化折损累计增益
    - Precision@10: 精确率
    - Recall@10: 召回率
    - 有效对话轮次
    - 解释一致性

使用方法：
    python run_experiments.py

输出文件：
    - comparison_results.json: 对比实验结果
    - ablation_results.json: 消融实验结果
    - case_results.json: 案例分析结果

作者：毕业设计项目
日期：2024年
"""

import os
import json
import numpy as np
import sys

# 添加项目根目录到路径
sys.path.append('/workspace/ecommerce-recommend-agent')

from src.main import RecommendationSystem
from src.evaluation.evaluator import Evaluator


def run_comparison_experiments():
    """
    运行对比实验
    
    比较三种推荐方案的性能：
    1. hybrid: 混合Agent方案（本研究提出）
    2. cf_only: 纯协同过滤方案
    3. llm_only: 纯LLM推荐方案
    
    实验结果保存到 comparison_results.json
    """
    print("=== 开始对比实验 ===")
    
    # 初始化三种方案
    systems = {
        'hybrid': RecommendationSystem({'algorithm': 'svd', 'llm_type': 'huggingface'}),
        'cf_only': RecommendationSystem({'algorithm': 'svd', 'llm_type': 'none'}),
        'llm_only': RecommendationSystem({'algorithm': 'none', 'llm_type': 'huggingface'})
    }
    
    # 初始化各系统
    for name, system in systems.items():
        print(f"初始化{name}系统...")
        try:
            system.initialize()
        except Exception as e:
            print(f"初始化{name}失败: {e}")
    
    # 创建评估器
    evaluator = Evaluator()
    
    # 准备测试数据
    test_users = list(systems['hybrid'].user_profiles.keys())[:100]
    test_data = {}
    
    for user_id in test_users:
        if user_id in systems['hybrid'].data_loader.df['user_id'].values:
            user_interactions = systems['hybrid'].data_loader.df[
                systems['hybrid'].data_loader.df['user_id'] == user_id
            ]['item_id'].unique()
            test_data[user_id] = list(user_interactions)
    
    # 评估各系统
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
    
    # 对比分析
    comparison = evaluator.compare_models(results)
    print("\n=== 对比分析结果 ===")
    print(json.dumps(comparison, ensure_ascii=False, indent=2))
    
    # 保存结果
    with open('/workspace/ecommerce-recommend-agent/experiments/comparison_results.json', 'w', encoding='utf-8') as f:
        json.dump({
            'results': results,
            'comparison': comparison
        }, f, ensure_ascii=False, indent=2)
    
    print("对比实验完成，结果已保存")


def run_ablation_study():
    """
    运行消融实验
    
    验证各模块对系统性能的贡献：
    1. semantic_mapping: 语义映射层
    2. llm: LLM决策层
    3. agent: Agent工具调用
    
    实验结果保存到 ablation_results.json
    """
    print("\n=== 开始消融实验 ===")
    
    # 初始化系统
    system = RecommendationSystem({'algorithm': 'svd', 'llm_type': 'huggingface'})
    system.initialize()
    
    # 创建评估器
    evaluator = Evaluator()
    
    # 准备测试数据
    test_users = list(system.user_profiles.keys())[:50]
    test_data = {}
    
    for user_id in test_users:
        if user_id in system.data_loader.df['user_id'].values:
            user_interactions = system.data_loader.df[
                system.data_loader.df['user_id'] == user_id
            ]['item_id'].unique()
            test_data[user_id] = list(user_interactions)
    
    # 执行消融实验
    ablated_modules = ['semantic_mapping', 'llm', 'agent']
    ablation_results = evaluator.run_ablation_study(system, test_data, ablated_modules)
    
    # 打印结果
    print("\n=== 消融实验结果 ===")
    for module, result in ablation_results.items():
        print(f"{module}:")
        print(f"  NDCG@10: {result['mean_ndcg']:.4f}")
        print(f"  Precision@10: {result['mean_precision']:.4f}")
        print(f"  Recall@10: {result['mean_recall']:.4f}")
    
    # 保存结果
    with open('/workspace/ecommerce-recommend-agent/experiments/ablation_results.json', 'w', encoding='utf-8') as f:
        json.dump(ablation_results, f, ensure_ascii=False, indent=2)
    
    print("消融实验完成，结果已保存")


def run_case_analysis():
    """
    运行案例分析
    
    分析典型用户对话场景下的系统表现，包括：
    1. 明确需求场景
    2. 模糊需求场景
    3. 功能需求场景
    4. 价格约束场景
    5. 属性偏好场景
    
    实验结果保存到 case_results.json
    """
    print("\n=== 开始案例分析 ===")
    
    # 初始化系统
    system = RecommendationSystem({'algorithm': 'svd', 'llm_type': 'huggingface'})
    system.initialize()
    
    # 创建评估器
    evaluator = Evaluator()
    
    # 定义测试案例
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
    
    # 执行案例分析
    case_results = evaluator.analyze_cases(system, test_cases)
    
    # 打印结果
    print("\n=== 案例分析结果 ===")
    for i, case in enumerate(case_results):
        print(f"案例{i+1}:")
        print(f"  用户输入: {case['input']}")
        print(f"  Agent响应: {case['response'][:100]}...")
        print(f"  推荐数量: {len(case['recommendations'])}")
        print(f"  解释: {case['explanation'][:100]}...")
        print()
    
    # 保存结果
    with open('/workspace/ecommerce-recommend-agent/experiments/case_results.json', 'w', encoding='utf-8') as f:
        json.dump(case_results, f, ensure_ascii=False, indent=2)
    
    print("案例分析完成，结果已保存")


# ==================== 主程序入口 ====================

if __name__ == '__main__':
    # 运行对比实验
    run_comparison_experiments()
    
    # 运行消融实验
    run_ablation_study()
    
    # 运行案例分析
    run_case_analysis()
    
    print("\n=== 所有实验完成 ===")
