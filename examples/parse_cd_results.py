# parse_and_filter_final.py (最终调试版)
import re
import pandas as pd
from collections import defaultdict
import json
import os
import argparse

def parse_parameters_from_line(param_string):
    """
    [NEW ROBUST VERSION] 从参数行中解析出脚本名和参数字典。
    """
    param_string = param_string.strip()
    params = {}
    
    # 1. 提取脚本名
    script_match = re.match(r"^(\w+\.py)", param_string)
    if script_match:
        script_name = script_match.group(1)
        params['script_name'] = script_name
        # 从字符串中移除脚本名，以便后续解析
        param_string = param_string[len(script_name):].strip()
    else:
        # 如果行首不是脚本名，则尝试从--model_name推断
        model_name_match = re.search(r"--model_name\s*=?\s*(\w+)", param_string)
        if model_name_match:
            params['script_name'] = f"example_{model_name_match.group(1)}.py"
        else:
            params['script_name'] = "unknown_script.py"

    # 2. 提取所有 --key=value 或 --key value 对
    pattern = r'--(\w+)\s*=?\s*([\w\.\'-]+)'
    matches = re.findall(pattern, param_string)
    
    for key, value in matches:
        try:
            if '.' in value or 'e-' in value:
                params[key] = float(value)
            else:
                params[key] = int(value)
        except (ValueError, TypeError):
            params[key] = value
            
    return params


def parse_mia_results(block_text, model_type, attacker_type='XGBoost'):
    """从MIA结果块中解析出指定攻击器的ACC和AUC。"""
    pattern_str = r"\[\[" + re.escape(model_type) + r"\] - " + re.escape(attacker_type) + r"\].*?ACC: ([\d\.]+), AUC: ([\d\.]+)"
    # 【核心修正】使用 findall 来捕获所有匹配项，并取最后一个
    matches = re.findall(pattern_str, block_text)
    if matches:
        # 取最后一个匹配，因为它对应的是最新的、未被截断的输出
        acc, auc = matches[-1]
        return {'ACC': float(acc), 'AUC': float(auc)}
    return None

def parse_log_file(filepath):
    """解析完整的实验日志文件。"""
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    experiments = content.split('======================================================================\n实验参数: ')
    all_results = []
    
    for exp_text in experiments:
        if not exp_text.strip():
            continue

        exp_data = {}
        try:
            param_line = exp_text.split('\n')[0]
            exp_data['params'] = parse_parameters_from_line(param_line)
            
            # 提取MIA结果
            retrained_mia = parse_mia_results(exp_text, '重训练模型', 'XGBoost')
            unlearned_mia = parse_mia_results(exp_text, '遗忘模型', 'XGBoost')
            
            # 只有当所有关键信息都存在时，才加入列表
            if retrained_mia and unlearned_mia:
                exp_data.update({
                    'Retrained_MIA_ACC': retrained_mia['ACC'],
                    'Retrained_MIA_AUC': retrained_mia['AUC'],
                    'Unlearned_MIA_ACC': unlearned_mia['ACC'],
                    'Unlearned_MIA_AUC': unlearned_mia['AUC'],
                    'raw_text': "======================================================================\n实验参数: " + exp_text
                })
                all_results.append(exp_data)
        except Exception as e:
            print(f"[WARNING] 解析实验块失败: {e}")
            
    return all_results


def find_best_experiments(all_results):
    """
    按 (script, dataset, ratio, method) 四重分组，并找到每个组内的最佳实验。
    """
    grouped_results = defaultdict(list)
    
    # 1. 四重分组
    for res in all_results:
        p = res.get('params', {})
        if all(k in p for k in ['script_name', 'dataset', 'unlearn_ratio', 'importance_method']):
            key = (p['script_name'], p['dataset'], p['unlearn_ratio'], p['importance_method'])
            grouped_results[key].append(res)
            
    best_experiments = []
    
    # 对分组的键进行自定义排序
    sorted_group_keys = sorted(grouped_results.keys(), key=lambda x: (
        x[0],
        {'math1': 1, 'math2': 2, 'frcsub': 3}.get(x[1], 99),
        -x[2],
        x[3]
    ))

    # 2. 遍历每个已排序的分组，寻找最佳结果
    for group_key in sorted_group_keys:
        experiments = grouped_results[group_key]
        script, dataset, ratio, method = group_key
        print(f"\n--- 正在处理分组: Script={script}, Dataset={dataset}, Ratio={ratio}, Method={method} ---")
        
        # 直接使用 min 函数和 lambda 表达式找到最佳实验
        best_experiment = min(experiments, key=lambda exp: 
            abs(exp['Unlearned_MIA_AUC'] - exp['Retrained_MIA_AUC']) + 
            abs(exp['Unlearned_MIA_ACC'] - exp['Retrained_MIA_ACC'])
        )
        
        diff_auc = abs(best_experiment['Unlearned_MIA_AUC'] - best_experiment['Retrained_MIA_AUC'])
        diff_acc = abs(best_experiment['Unlearned_MIA_ACC'] - best_experiment['Retrained_MIA_ACC'])
        combined_diff = diff_auc + diff_acc
        
        print(f"  [SUCCESS] 找到本组最佳实验，最小组合差异为: {combined_diff:.4f}")
        print(f"            - 最佳参数: {best_experiment['params']}")

        best_experiments.append(best_experiment)
            
    return best_experiments

# --- 主执行逻辑 ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="解析并筛选所有Unlearning方法的实验结果。")
    parser.add_argument('input_files', nargs='+', help="一个或多个实验结果汇总文件名。")
    parser.add_argument('--output_file', type=str, default="filtered_results_cd.txt", help="筛选后最佳结果的输出文件名。")
    args = parser.parse_args()

    all_parsed_data = []
    for f in args.input_files:
        if os.path.exists(f):
            all_parsed_data.extend(parse_log_file(f))
        else:
            print(f"[WARNING] 输入文件 '{f}' 不存在，已跳过。")
            
    if all_parsed_data:
        print(f"\n成功从输入文件中总共解析了 {len(all_parsed_data)} 个有效实验记录。")
        best_results = find_best_experiments(all_parsed_data)
        if best_results:
            print(f"\n--- 正在将 {len(best_results)} 个最佳实验结果写入到 {args.output_file} ---")
            with open(args.output_file, 'w', encoding='utf-8') as f:
                f.write("# Best results from files: {}\n".format(', '.join(args.input_files)))
                f.write("# Filtering criteria: Minimum of (abs(AUC_diff) + abs(ACC_diff)) against Retrained model (XGBoost attacker).\n\n")
                for exp in best_results:
                    f.write(exp['raw_text'])
                    f.write("\n\n")
            print(f"[SUCCESS] 筛选完成！结果已保存到 {args.output_file}。")
        else:
            print("[INFO] 未找到任何可以筛选的最佳实验。")
    else:
        print("[ERROR] 未能从任何输入文件中解析出数据。")