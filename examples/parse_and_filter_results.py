import re
import pandas as pd
from collections import defaultdict
import json
import os

# --- 配置区 ---
INPUT_FILE = "final_experiment_summary_fim.txt"
OUTPUT_FILE = "filtered_results_fim.txt"

def parse_parameters(param_string):
    """从参数行中解析出关键参数的字典。"""
    params = {}
    # 使用正则表达式匹配 --key=value 或 --key value 格式
    # 这个正则表达式更健壮
    pattern = r'--(\w+)=([\w\.\'-]+)'
    matches = re.findall(pattern, param_string)
    for key, value in matches:
        # 尝试将数值转换为float或int
        try:
            if '.' in value:
                params[key] = float(value)
            else:
                params[key] = int(value)
        except ValueError:
            params[key] = value # 保持为字符串
    return params

def parse_mia_block(block_text, model_type):
    """从MIA结果块中解析出每个攻击器的ACC和AUC。"""
    results = {}
    # 匹配 [[模型] - 攻击器] ACC: xxx, AUC: yyy ...
    pattern = re.compile(r"\[\[" + re.escape(model_type) + r"\] - (.*?)\].*?ACC: ([\d\.]+), AUC: ([\d\.]+)")
    matches = pattern.findall(block_text)
    for attacker, acc, auc in matches:
        results[attacker.strip()] = {'ACC': float(acc), 'AUC': float(auc)}
    return results


def parse_log_file(filepath):
    """
    解析完整的实验日志文件，返回一个包含所有实验信息的列表。
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    # 使用 "====" 分割符将文件分割成独立的实验块
    experiments = content.split('======================================================================\n实验参数: ')
    
    all_results = []
    
    for i, exp_text in enumerate(experiments):
        if not exp_text.strip():
            continue

        exp_data = {}
        
        # 1. 解析参数
        param_line = exp_text.split('\n')[0]
        exp_data['params'] = parse_parameters(param_line)
        exp_data['full_params_str'] = param_line.strip()
        
        # 2. 提取Model Predictions
        mp_match = re.search(r"Model Predictions.*?AUC: ([\d\.]+), Test Accuracy: ([\d\.]+)", exp_text, re.DOTALL)
        if mp_match:
            exp_data['OriModel_Pred_AUC'] = float(mp_match.group(1))
            exp_data['OriModel_Pred_ACC'] = float(mp_match.group(2))
            
        # 3. 提取Utility Predictions
        up_match = re.search(r"Utility Predictions.*?AUC: ([\d\.]+), Accuracy: ([\d\.]+)", exp_text, re.DOTALL)
        if up_match:
            exp_data['Utility_AUC'] = float(up_match.group(1))
            exp_data['Utility_ACC'] = float(up_match.group(2))
        
        # 4. 提取MIA结果
        # 我们只关心XGBoost的结果用于比较
        retrained_block_match = re.search(r"### 评估对象 2: 重训练模型.*?\[\[重训练模型\] - XGBoost\].*?AUC: ([\d\.]+)", exp_text, re.DOTALL)
        if retrained_block_match:
            exp_data['Retrained_MIA_AUC'] = float(retrained_block_match.group(1))
        
        unlearned_block_match = re.search(r"### 评估对象 3: 遗忘模型.*?\[\[遗忘模型\] - XGBoost\].*?AUC: ([\d\.]+)", exp_text, re.DOTALL)
        if unlearned_block_match:
            exp_data['Unlearned_MIA_AUC'] = float(unlearned_block_match.group(1))
            
        # 保存原始文本块以便后续输出
        exp_data['raw_text'] = "======================================================================\n实验参数: " + exp_text
        
        all_results.append(exp_data)
        
    return all_results


def find_best_experiments(all_results):
    """
    对结果进行分组，并在每个组内找到最佳实验。
    """
    # 使用 defaultdict 来自动创建分组
    grouped_results = defaultdict(list)
    
    # 1. 按 (dataset, unlearn_ratio) 分组
    for res in all_results:
        # 确保实验结果完整
        if 'params' in res and 'dataset' in res['params'] and 'unlearn_ratio' in res['params']:
            key = (res['params']['dataset'], res['params']['unlearn_ratio'])
            grouped_results[key].append(res)
            
    best_experiments = []
    
    # 2. 遍历每个分组，寻找最佳结果
    for group_key, experiments in grouped_results.items():
        dataset, ratio = group_key
        print(f"\n--- 正在处理分组: Dataset={dataset}, Unlearn Ratio={ratio} ---")
        
        best_experiment = None
        min_diff = float('inf')
        
        # 获取这个分组的基线 (Retrained MIA AUC)
        # 假设同一分组内所有实验的基线都是一样的
        if not experiments or 'Retrained_MIA_AUC' not in experiments[0]:
            print(f"  [WARNING] 分组 {group_key} 缺少重训练模型MIA结果，无法比较。")
            continue
        baseline_auc = experiments[0]['Retrained_MIA_AUC']
        
        for exp in experiments:
            if 'Unlearned_MIA_AUC' in exp:
                # 计算与基线的差异
                diff = abs(exp['Unlearned_MIA_AUC'] - baseline_auc)
                
                print(f"  - 检查实验 (alpha={exp['params'].get('ssd_alpha')}, lambda={exp['params'].get('ssd_lambda')}): Unlearned AUC = {exp['Unlearned_MIA_AUC']:.4f}, 差异 = {diff:.4f}")
                
                # 更新最佳结果
                if diff < min_diff:
                    min_diff = diff
                    best_experiment = exp
        
        if best_experiment:
            print(f"  [SUCCESS] 找到本组最佳实验，最小差异为: {min_diff:.4f}")
            best_experiments.append(best_experiment)
        else:
            print(f"  [WARNING] 未能在此分组中找到任何有效的遗忘模型实验。")
            
    return best_experiments

# --- 主执行逻辑 ---
if __name__ == "__main__":
    if not os.path.exists(INPUT_FILE):
        print(f"[ERROR] 输入文件 '{INPUT_FILE}' 不存在。请先运行实验脚本。")
    else:
        # 1. 解析所有实验结果
        parsed_data = parse_log_file(INPUT_FILE)
        print(f"成功解析了 {len(parsed_data)} 个实验记录。")
        
        # 2. 寻找每个分组中的最佳实验
        best_results = find_best_experiments(parsed_data)
        
        # 3. 将最佳结果写入新文件
        if best_results:
            print(f"\n--- 正在将 {len(best_results)} 个最佳实验结果写入到 {OUTPUT_FILE} ---")
            with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
                for exp in best_results:
                    f.write(exp['raw_text'])
                    f.write("\n\n") # 在每个实验块后加一个空行
            print(f"[SUCCESS] 筛选完成！结果已保存到 {OUTPUT_FILE}。")
        else:
            print("[INFO] 未找到任何可以筛选的最佳实验。")