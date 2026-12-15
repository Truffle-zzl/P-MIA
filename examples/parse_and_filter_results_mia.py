# parse_and_filter_final_corrected.py
import re
from collections import defaultdict
import os
import argparse

def parse_parameters(param_string):
    """从参数行中解析出关键参数，包括目标模型名称。"""
    params = {}
    
    script_match = re.search(r'example_(\w+)\.py', param_string)
    if script_match:
        params['target_model'] = script_match.group(1)

    pattern = r'--([\w_]+)(?:[=\s]([\w\.\-]+))?'
    matches = re.findall(pattern, param_string)
    
    for key, value in matches:
        if value == '':
            params[key] = True
            continue
        try:
            # 优先处理科学记数法
            if 'e-' in value or 'e+' in value:
                params[key] = float(value)
            elif '.' in value:
                params[key] = float(value)
            else:
                params[key] = int(value)
        except (ValueError, TypeError):
            params[key] = value
    return params

def parse_mia_results(block_text, model_type, attacker_type='XGBoost'):
    """
    【核心修正】从指定的MIA结果块中解析出ACC和AUC。
    现在 block_text 应该是已经被分割好的、对应特定模型的文本块。
    """
    if not block_text:
        return None
        
    pattern_str = r"\[\[" + re.escape(model_type) + r"\] - " + re.escape(attacker_type) + r"\].*?ACC: ([\d\.]+), AUC: ([\d\.]+)"
    match = re.search(pattern_str, block_text)
    
    if match:
        return {'ACC': float(match.group(1)), 'AUC': float(match.group(2))}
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
        full_raw_text = "======================================================================\n实验参数: " + exp_text
        
        param_line = exp_text.split('\n')[0]
        exp_data['params'] = parse_parameters(param_line)
        exp_data['full_params_str'] = param_line.strip()
        
        # 【核心修正】先分割出MIA结果的大块，再进行精确解析
        mia_results_section = re.search(r"------------------------- MIA Results -------------------------.*", exp_text, re.DOTALL)
        if mia_results_section:
            mia_text = mia_results_section.group(0)
            
            retrained_mia = parse_mia_results(mia_text, '重训练模型', 'XGBoost')
            if retrained_mia:
                exp_data['Retrained_MIA_ACC'] = retrained_mia['ACC']
                exp_data['Retrained_MIA_AUC'] = retrained_mia['AUC']
            
            unlearned_mia = parse_mia_results(mia_text, '遗忘模型', 'XGBoost')
            if unlearned_mia:
                exp_data['Unlearned_MIA_ACC'] = unlearned_mia['ACC']
                exp_data['Unlearned_MIA_AUC'] = unlearned_mia['AUC']
                
        exp_data['raw_text'] = full_raw_text
        all_results.append(exp_data)
        
    return all_results

def find_best_experiments(all_results):
    """
    按 (target_model, dataset, unlearn_ratio, importance_method) 分组，并找到最佳实验。
    """
    grouped_results = defaultdict(list)
    
    group_keys = ['target_model', 'dataset', 'unlearn_ratio', 'importance_method']
    
    for res in all_results:
        p = res.get('params', {})
        if all(k in p for k in group_keys):
            key = tuple(p.get(k, 'N/A') for k in group_keys) # 使用 .get 增加健壮性
            grouped_results[key].append(res)
            
    best_experiments = []
    
    for group_key, experiments in grouped_results.items():
        print(f"\n--- 正在处理分组: {group_key} ---")
        
        best_experiment = None
        min_combined_diff = float('inf')
        
        # 【核心修正】筛选出真正包含所需结果的实验记录
        valid_experiments = [exp for exp in experiments if 'Retrained_MIA_AUC' in exp and 'Unlearned_MIA_AUC' in exp]

        if not valid_experiments:
            print(f"  [WARNING] 分组 {group_key} 缺少完整的Retrained或Unlearned结果，无法比较。")
            continue
            
        # 基准值来自该组内的任何一个有效实验即可
        baseline_auc = valid_experiments[0]['Retrained_MIA_AUC']
        baseline_acc = valid_experiments[0]['Retrained_MIA_ACC']
        
        for exp in valid_experiments:
            diff_auc = abs(exp['Unlearned_MIA_AUC'] - baseline_auc)
            diff_acc = abs(exp['Unlearned_MIA_ACC'] - baseline_acc)
            combined_diff = diff_auc + diff_acc
            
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

# --- 主执行逻辑 (与原版一致) ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="解析并筛选所有Unlearning方法的实验结果。")
    parser.add_argument('input_files', nargs='+', help="一个或多个实验结果汇总文件名。")
    parser.add_argument('--output_file', type=str, default="filtered_results_mia.txt", help="筛选后最佳结果的输出文件名。")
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
            best_results.sort(key=lambda x: (
                x['params'].get('target_model', ''), 
                x['params'].get('dataset', ''), 
                x['params'].get('unlearn_ratio', 0),
                x['params'].get('importance_method', '')
            ))
            
            print(f"\n--- 正在将 {len(best_results)} 个最佳实验结果写入到 {args.output_file} ---")
            with open(args.output_file, 'w', encoding='utf-8') as f:
                f.write(f"# Best results from files: {', '.join(args.input_files)}\n")
                f.write(f"# Filtering criteria: Minimum of (abs(AUC_diff) + abs(ACC_diff)) for XGBoost attacker against Retrained model.\n\n")
                for exp in best_results:
                    f.write(exp['raw_text'])
                    if not exp['raw_text'].endswith('\n\n'):
                        f.write('\n\n')
            print(f"[SUCCESS] 筛选完成！结果已保存到 {args.output_file}。")
        else:
            print("[INFO] 未找到任何可以筛选的最佳实验。")