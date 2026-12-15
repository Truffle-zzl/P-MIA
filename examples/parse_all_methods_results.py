# parse_all_methods_results.py
import re
import pandas as pd
from collections import defaultdict
import json
import os
import argparse

def parse_parameters(param_string):
    """从参数行中解析出关键参数的字典。"""
    params = {}
    # 更新正则表达式以捕获没有等号的开关参数，如 --enable_unlearning
    pattern = r'--(\w+)[=\s]([\w\.\'-]+)?'
    matches = re.findall(pattern, param_string)
    
    # 转换为字典
    temp_params = dict(matches)

    for key, value in temp_params.items():
        # 对于开关参数，value会是空字符串，我们将其设为True
        if value == '':
            params[key] = True
            continue
        try:
            if '.' in value:
                params[key] = float(value)
            else:
                params[key] = int(value)
        except (ValueError, TypeError):
            params[key] = value
    return params

def parse_mia_results(block_text, model_type, attacker_type='XGBoost'):
    """从MIA结果块中解析出指定攻击器的ACC和AUC。"""
    # 构造一个更精确的正则表达式
    pattern_str = r"\[\[" + re.escape(model_type) + r"\] - " + re.escape(attacker_type) + r"\].*?ACC: ([\d\.]+), AUC: ([\d\.]+)"
    pattern = re.compile(pattern_str)
    match = pattern.search(block_text)
    if match:
        return {'ACC': float(match.group(1)), 'AUC': float(match.group(2))}
    return None


def parse_log_file(filepath):
    """解析完整的实验日志文件。"""
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 使用参数行作为唯一的分割符
    experiments = content.split('======================================================================\n实验参数: ')
    all_results = []
    
    for i, exp_text in enumerate(experiments):
        if not exp_text.strip():
            continue

        exp_data = {}
        param_line = exp_text.split('\n')[0]
        exp_data['params'] = parse_parameters(param_line)
        exp_data['full_params_str'] = param_line.strip()
        
        # 提取MIA结果 (只关心XGBoost)
        retrained_mia = parse_mia_results(exp_text, '重训练模型', 'XGBoost')
        if retrained_mia:
            exp_data['Retrained_MIA_ACC'] = retrained_mia['ACC']
            exp_data['Retrained_MIA_AUC'] = retrained_mia['AUC']
        
        unlearned_mia = parse_mia_results(exp_text, '遗忘模型', 'XGBoost')
        if unlearned_mia:
            exp_data['Unlearned_MIA_ACC'] = unlearned_mia['ACC']
            exp_data['Unlearned_MIA_AUC'] = unlearned_mia['AUC']
            
        exp_data['raw_text'] = "======================================================================\n实验参数: " + exp_text
        all_results.append(exp_data)
        
    return all_results


def find_best_experiments(all_results):
    """
    按 (dataset, unlearn_ratio, importance_method) 分组，并找到最佳实验。
    """
    grouped_results = defaultdict(list)
    
    # 1. 三重分组
    for res in all_results:
        p = res.get('params', {})
        if all(k in p for k in ['dataset', 'unlearn_ratio', 'importance_method']):
            key = (p['dataset'], p['unlearn_ratio'], p['importance_method'])
            grouped_results[key].append(res)
            
    best_experiments = []
    
    # 2. 遍历每个分组，寻找最佳结果
    for group_key, experiments in grouped_results.items():
        dataset, ratio, method = group_key
        print(f"\n--- 正在处理分组: Dataset={dataset}, Ratio={ratio}, Method={method} ---")
        
        best_experiment = None
        min_combined_diff = float('inf')
        
        if not experiments or 'Retrained_MIA_AUC' not in experiments[0]:
            print(f"  [WARNING] 分组 {group_key} 缺少基线结果，无法比较。")
            continue
            
        baseline_auc = experiments[0]['Retrained_MIA_AUC']
        baseline_acc = experiments[0]['Retrained_MIA_ACC']
        
        for exp in experiments:
            if 'Unlearned_MIA_AUC' in exp and 'Unlearned_MIA_ACC' in exp:
                # 【核心修改】计算组合差异
                diff_auc = abs(exp['Unlearned_MIA_AUC'] - baseline_auc)
                diff_acc = abs(exp['Unlearned_MIA_ACC'] - baseline_acc)
                combined_diff = diff_auc + diff_acc # 组合差异 = AUC差异 + ACC差异
                
                print(f"  - 检查实验 ({exp['full_params_str']}): Unlearned AUC={exp['Unlearned_MIA_AUC']:.4f}, ACC={exp['Unlearned_MIA_ACC']:.4f}, 组合差异={combined_diff:.4f}")
                
                if combined_diff < min_combined_diff:
                    min_combined_diff = combined_diff
                    best_experiment = exp
        
        if best_experiment:
            print(f"  [SUCCESS] 找到本组最佳实验，最小组合差异为: {min_combined_diff:.4f}")
            best_experiments.append(best_experiment)
        else:
            print(f"  [WARNING] 未能在此分组中找到任何有效的遗忘模型实验。")
            
    return best_experiments

# --- 主执行逻辑 ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="解析并筛选所有Unlearning方法的实验结果。")
    # 允许传入多个输入文件
    parser.add_argument('input_files', nargs='+', help="一个或多个实验结果汇总文件名。")
    parser.add_argument('--output_file', type=str, default="filtered_test.txt", help="筛选后最佳结果的输出文件名。")
    args = parser.parse_args()

    all_parsed_data = []
    for f in args.input_files:
        if not os.path.exists(f):
            print(f"[WARNING] 输入文件 '{f}' 不存在，已跳过。")
            continue
        all_parsed_data.extend(parse_log_file(f))
        
    if not all_parsed_data:
        print("[ERROR] 未能从任何输入文件中解析出数据。")
    else:
        print(f"\n成功从 {len(args.input_files)} 个文件中总共解析了 {len(all_parsed_data)} 个实验记录。")
        
        best_results = find_best_experiments(all_parsed_data)
        
        if best_results:
            # 按dataset和ratio排序，方便查看
            best_results.sort(key=lambda x: (x['params']['dataset'], x['params']['unlearn_ratio']))
            
            print(f"\n--- 正在将 {len(best_results)} 个最佳实验结果写入到 {args.output_file} ---")
            with open(args.output_file, 'w', encoding='utf-8') as f:
                f.write(f"# Best results from files: {', '.join(args.input_files)}\n")
                f.write(f"# Filtering criteria: Minimum of (abs(AUC_diff) + abs(ACC_diff)) against Retrained model.\n\n")
                for exp in best_results:
                    f.write(exp['raw_text'])
                    f.write("\n\n")
            print(f"[SUCCESS] 筛选完成！结果已保存到 {args.output_file}。")
        else:
            print("[INFO] 未找到任何可以筛选的最佳实验。")