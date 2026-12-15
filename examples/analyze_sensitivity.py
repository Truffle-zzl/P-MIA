# import re
# import argparse
# import os
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# from collections import defaultdict
# import json

# # --- [解析函数区] ---

# def parse_parameters(param_string):
#     """
#     从参数行中解析出脚本名和参数字典 (健壮版)。
#     """
#     params = {}
#     param_string = param_string.strip()
    
#     # 查找脚本名
#     script_match = re.search(r"(\w+\.py)", param_string)
#     if script_match:
#         params['script_name'] = script_match.group(1)
#         # 从字符串中移除脚本名，以便后续解析
#         param_string = re.sub(r"^\w+\.py\s*", "", param_string)
#     else:
#         # 兜底逻辑，如果行首没有脚本名
#         model_name_match = re.search(r"--model_name\s*=?\s*(\w+)", param_string)
#         if model_name_match:
#             model_name = model_name_match.group(1)
#             # 根据model_name推断脚本名
#             if model_name in ['kancd', 'neuralcdm', 'kscd']:
#                  params['script_name'] = f"example_{model_name}.py"
#             else:
#                  params['script_name'] = "unknown_script.py"
#         else:
#             params['script_name'] = "unknown_script.py"

#     # 提取所有 --key=value 或 --key value 对
#     pattern = r'--(\w+)\s*=?\s*([\w\.\'-]+)'
#     matches = re.findall(pattern, param_string)
#     for key, value in matches:
#         try:
#             if '.' in value or 'e-' in value: params[key] = float(value)
#             else: params[key] = int(value)
#         except (ValueError, TypeError): params[key] = value
#     return params

# def parse_log_file(filepath):
#     """
#     解析完整的实验日志文件，额外提取Retrained Model的MIA指标。
#     """
#     try:
#         with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
#             content = f.read().replace('\r', '')
#     except FileNotFoundError:
#         return []
        
#     experiments = content.split('======================================================================\n实验参数: ')[1:]
#     all_results = []
    
#     for exp_text in experiments:
#         res = {}
#         try:
#             param_line = exp_text.split('\n')[0]
#             params = parse_parameters(param_line)
#             res['params'] = params
            
#             # 提取 Unlearned Model 的 MIA 结果 (XGBoost)
#             unlearned_mia_match = re.search(r"\[\[遗忘模型\] - XGBoost\].*?ACC: ([\d\.]+), AUC: ([\d\.]+)", exp_text, re.DOTALL)
#             if unlearned_mia_match:
#                 res['unlearned_mia_acc'] = float(unlearned_mia_match.group(1))
#                 res['unlearned_mia_auc'] = float(unlearned_mia_match.group(2))

#             # 提取 Retrained Model 的 MIA 结果 (XGBoost)
#             retrained_mia_match = re.search(r"\[\[重训练模型\] - XGBoost\].*?ACC: ([\d\.]+), AUC: ([\d\.]+)", exp_text, re.DOTALL)
#             if retrained_mia_match:
#                 res['retrained_mia_acc'] = float(retrained_mia_match.group(1))
#                 res['retrained_mia_auc'] = float(retrained_mia_match.group(2))
            
#             # 提取 Utility 结果
#             utility_match = re.search(r"\*+ Utility Predictions \(Unlearned Model on Retain Set\).*?\nAUC: ([\d\.]+), Accuracy: ([\d\.]+)", exp_text, re.DOTALL)
#             if not utility_match: # 兼容旧的Utility Check格式
#                 utility_match = re.search(r"\[Utility Check\] AUC on Retain Set: ([\d\.]+).*?\[Utility Check\] Accuracy on Retain Set: ([\d\.]+)", exp_text, re.DOTALL)

#             if utility_match:
#                 res['utility_auc'] = float(utility_match.group(1))
#                 res['utility_acc'] = float(utility_match.group(2))

#             # 只有当所有关键信息都存在时，才视为有效记录
#             if all(k in res for k in ['unlearned_mia_auc', 'unlearned_mia_acc', 'utility_auc', 'utility_acc', 'retrained_mia_auc', 'retrained_mia_acc']):
#                 all_results.append(res)
#         except Exception:
#             continue
            
#     return all_results

# # --- [核心绘图函数] ---

# def plot_sensitivity(data, x_param, y_params, title, baselines, output_dir='figures'):
#     """
#     [最终美化版] 绘制专业、出版级质量的参数敏感性折线图。
#     """
#     if data.empty:
#         print("[WARNING] No data to plot.")
#         return
        
#     sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
#     # 尝试使用系统中可能存在的无衬线字体
#     plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica', 'Noto Sans CJK JP', 'SimHei'] 
#     plt.rcParams['axes.unicode_minus'] = False
    
#     # 1. 设置图形尺寸为正方形
#     fig, ax = plt.subplots(figsize=(8, 8))

#     df_long = pd.melt(data, id_vars=[x_param], value_vars=y_params,
#                       var_name='Metric', value_name='Value')

#     # 绘制主曲线
#     lineplot = sns.lineplot(
#         ax=ax,
#         data=df_long,
#         x=x_param,
#         y='Value',
#         hue='Metric',
#         style='Metric',
#         markers=True,
#         dashes=False,
#         linewidth=2.5,
#         markersize=9,
#         legend=True
#     )
    
#     # 绘制黄金标准参考线
#     if 'GS-MIA_AUC' in baselines:
#         ax.axhline(y=baselines['GS-MIA_AUC'], color='dimgray', linestyle='--', linewidth=2, label=f"GS_MIA_AUC ({baselines['GS-MIA_AUC']:.3f})")
#     if 'GS-MIA_ACC' in baselines:
#         ax.axhline(y=baselines['GS-MIA_ACC'], color='black', linestyle=':', linewidth=2, label=f"GS_MIA_ACC ({baselines['GS-MIA_ACC']:.3f})")


#     # 2. 标签和字体美化
#     xlabel = f"Hyperparameter: {x_param.replace('ssd_lambda', 'PrivacyCD_lambda')}"
    
#     ax.set_title(title, fontsize=18, weight='bold', pad=20)
#     ax.set_xlabel(xlabel, fontsize=14, weight='bold', labelpad=15)
#     ax.set_ylabel("Performance Metric", fontsize=14, weight='bold', labelpad=15)
#     ax.tick_params(axis='both', which='major', labelsize=12)
#     ax.grid(which='major', linestyle='--', linewidth=0.7, alpha=0.6)
    
#     # 3. 智能图例处理
#     handles, labels = ax.get_legend_handles_labels()
#     legend = ax.legend(
#         handles=handles, 
#         labels=labels, 
#         title='Metrics', 
#         fontsize=11, 
#         loc='upper left',
#         bbox_to_anchor=(1.02, 1),
#         frameon=True, 
#         shadow=True,
#         borderaxespad=0.
#     )
#     plt.setp(legend.get_texts(), fontweight='bold')
#     plt.setp(legend.get_title(), fontsize=12, fontweight='bold')
    
#     # 4. 保存为PDF
#     os.makedirs(output_dir, exist_ok=True)
#     safe_title = re.sub(r'[^\w\s-]', '', title).strip().replace('\n', '_').replace(' ', '_').replace('(', '').replace(')', '')
#     save_filename = os.path.join(output_dir, f"{safe_title}.pdf")
    
#     plt.savefig(save_filename, format='pdf', bbox_inches='tight')
#     print(f"[SUCCESS] 敏感性分析图已保存为: {save_filename}")
#     plt.close()

# # --- [主分析函数] ---

# def analyze_sensitivity(input_file, fixed_params, varying_param):
#     """
#     主分析函数：过滤数据并调用绘图函数。
#     """
#     all_results = parse_log_file(input_file)
#     if not all_results:
#         print(f"[ERROR] 未能从文件 '{input_file}' 中解析出任何有效的绘图数据。")
#         return

#     filtered_data = []
#     baselines = {}
#     for res in all_results:
#         p = res['params']
#         match = all(p.get(key) == value for key, value in fixed_params.items())
        
#         if match:
#             if not baselines: # 只从第一个匹配的实验中获取一次基线
#                 baselines['GS-MIA_AUC'] = res['retrained_mia_auc']
#                 baselines['GS-MIA_ACC'] = res['retrained_mia_acc']
            
#             record = {
#                 varying_param: p.get(varying_param),
#                 # 直接使用最终图例想要的标签
#                 'MIA_AUC': res['unlearned_mia_auc'],
#                 'MIA_ACC': res['unlearned_mia_acc'],
#                 'Utility_AUC': res['utility_auc'],
#                 'Utility_ACC': res['utility_acc']
#             }
#             filtered_data.append(record)
    
#     if not filtered_data:
#         print("[ERROR] 根据您提供的固定参数，未能找到任何匹配的实验记录。")
#         print(f"  - 固定参数: {fixed_params}")
#         return

#     df = pd.DataFrame(filtered_data).drop_duplicates().sort_values(by=varying_param).reset_index(drop=True)
    
#     print("\n--- 筛选出的用于分析的数据 ---"); print(df)
#     print("\n--- 黄金标准基线 ---"); print(baselines)

#     y_metrics_to_plot = ['MIA_AUC', 'MIA_ACC', 'Utility_AUC', 'Utility_ACC']
    
#     # 构造标题
#     title_vary_param = varying_param.replace('ssd_lambda', 'PrivacyCD_lambda')
#     fixed_params_display = fixed_params.copy()
#     if 'importance_method' in fixed_params_display and fixed_params_display['importance_method'] == 'fim_diag':
#         fixed_params_display['importance_method'] = 'FIM'
    
#     fixed_params_str = ', '.join(f"{k}={v}" for k, v in fixed_params_display.items())
#     title = f"Sensitivity to {title_vary_param}\n({fixed_params_str})"
    
#     plot_sensitivity(df, x_param=varying_param, y_params=y_metrics_to_plot, title=title, baselines=baselines)


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description="对Unlearning实验结果进行参数敏感性分析并可视化。")
#     parser.add_argument('input_file', type=str, help="输入的实验结果汇总文件名。")
#     parser.add_argument('--fix', action='append', required=True, help="固定的参数条件，格式为 key=value。可多次使用。")
#     parser.add_argument('--vary', type=str, required=True, help="要分析的可变参数，将作为图表的x轴。")
    
#     args = parser.parse_args()

#     fixed_params = {}
#     if args.fix:
#         for item in args.fix:
#             key, value_str = item.split('=', 1)
#             # 智能转换类型
#             value = value_str
#             try:
#                 if '.' in value_str or 'e-' in value_str:
#                     value = float(value_str)
#                 else:
#                     value = int(value_str)
#             except ValueError:
#                 pass
#             fixed_params[key] = value

#     analyze_sensitivity(
#         input_file=args.input_file,
#         fixed_params=fixed_params,
#         varying_param=args.vary
#     )
import re
import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import json

# --- [解析函数区] ---
def parse_parameters(param_string):
    # (此函数与上一版完全相同)
    params = {}
    param_string = param_string.strip()
    script_match = re.search(r"(\w+\.py)", param_string)
    if script_match:
        params['script_name'] = script_match.group(1)
        param_string = re.sub(r"^\w+\.py\s*", "", param_string)
    else:
        model_name_match = re.search(r"--model_name\s*=?\s*(\w+)", param_string)
        if model_name_match:
            model_name = model_name_match.group(1)
            if model_name in ['kancd', 'neuralcdm', 'kscd']:
                 params['script_name'] = f"example_{model_name}.py"
            else:
                 params['script_name'] = "unknown_script.py"
        else:
            params['script_name'] = "unknown_script.py"
    pattern = r'--(\w+)\s*=?\s*([\w\.\'-]+)'
    matches = re.findall(pattern, param_string)
    for key, value in matches:
        try:
            if '.' in value or 'e-' in value: params[key] = float(value)
            else: params[key] = int(value)
        except (ValueError, TypeError): params[key] = value
    return params

def parse_log_file(filepath):
    # (此函数与上一版完全相同)
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read().replace('\r', '')
    except FileNotFoundError: return []
    experiments = content.split('======================================================================\n实验参数: ')[1:]
    all_results = []
    for exp_text in experiments:
        res = {}
        try:
            param_line = exp_text.split('\n')[0]
            params = parse_parameters(param_line)
            res['params'] = params
            unlearned_mia_match = re.search(r"\[\[遗忘模型\] - XGBoost\].*?ACC: ([\d\.]+), AUC: ([\d\.]+)", exp_text, re.DOTALL)
            if unlearned_mia_match:
                res['unlearned_mia_acc'] = float(unlearned_mia_match.group(1))
                res['unlearned_mia_auc'] = float(unlearned_mia_match.group(2))
            retrained_mia_match = re.search(r"\[\[重训练模型\] - XGBoost\].*?ACC: ([\d\.]+), AUC: ([\d\.]+)", exp_text, re.DOTALL)
            if retrained_mia_match:
                res['retrained_mia_acc'] = float(retrained_mia_match.group(1))
                res['retrained_mia_auc'] = float(retrained_mia_match.group(2))
            utility_match = re.search(r"\*+ Utility Predictions \(Unlearned Model on Retain Set\).*?\nAUC: ([\d\.]+), Accuracy: ([\d\.]+)", exp_text, re.DOTALL)
            if not utility_match:
                utility_match = re.search(r"\[Utility Check\] AUC on Retain Set: ([\d\.]+).*?\[Utility Check\] Accuracy on Retain Set: ([\d\.]+)", exp_text, re.DOTALL)
            if utility_match:
                res['utility_auc'] = float(utility_match.group(1))
                res['utility_acc'] = float(utility_match.group(2))
            if all(k in res for k in ['unlearned_mia_auc', 'unlearned_mia_acc', 'utility_auc', 'utility_acc', 'retrained_mia_auc', 'retrained_mia_acc']):
                all_results.append(res)
        except Exception: continue
    return all_results

# --- [核心绘图函数] ---
def plot_sensitivity(data, x_param_internal, x_param_display, y_params, title, baselines, output_dir='figures'):
    """[最终美化版] 绘制出版级质量的参数敏感性折线图。"""
    if data.empty:
        print("[WARNING] No data to plot.")
        return
    sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica', 'Noto Sans CJK JP', 'SimHei'] 
    plt.rcParams['axes.unicode_minus'] = False
    
    fig, ax = plt.subplots(figsize=(8, 8))
    df_long = pd.melt(data, id_vars=[x_param_internal], value_vars=y_params, var_name='Metric', value_name='Value')
    lineplot = sns.lineplot(ax=ax, data=df_long, x=x_param_internal, y='Value', hue='Metric', style='Metric', markers=True, dashes=False, linewidth=2.5, markersize=9, legend=True)
    
    if 'GS-MIA_AUC' in baselines:
        ax.axhline(y=baselines['GS-MIA_AUC'], color='dimgray', linestyle='--', linewidth=2, label=f"GS_MIA_AUC ({baselines['GS-MIA_AUC']:.3f})")
    if 'GS-MIA_ACC' in baselines:
        ax.axhline(y=baselines['GS-MIA_ACC'], color='black', linestyle=':', linewidth=2, label=f"GS_MIA_ACC ({baselines['GS-MIA_ACC']:.3f})")

    xlabel = f"Hyperparameter: {x_param_display}"
    ax.set_title(title, fontsize=18, weight='bold', pad=20)
    ax.set_xlabel(xlabel, fontsize=14, weight='bold', labelpad=15)
    ax.set_ylabel("Performance Metric", fontsize=14, weight='bold', labelpad=15)
    ax.tick_params(axis='both', which='major', labelsize=12)
    ax.grid(which='major', linestyle='--', linewidth=0.7, alpha=0.6)
    
    handles, labels = ax.get_legend_handles_labels()
    legend = ax.legend(handles=handles, labels=labels, title='Metrics', fontsize=11, loc='upper left', bbox_to_anchor=(1.02, 1), frameon=True, shadow=True, borderaxespad=0.)
    plt.setp(legend.get_texts(), fontweight='bold')
    plt.setp(legend.get_title(), fontsize=12, fontweight='bold')
    
    os.makedirs(output_dir, exist_ok=True)
    safe_title = re.sub(r'[^\w\s-]', '', title).strip().replace('\n', '_').replace(' ', '_').replace('(', '').replace(')', '')
    save_filename = os.path.join(output_dir, f"{safe_title}.pdf")
    plt.savefig(save_filename, format='pdf', bbox_inches='tight')
    print(f"[SUCCESS] 敏感性分析图已保存为: {save_filename}")
    plt.close()

# --- [主分析函数] ---
def analyze_sensitivity(input_file, fixed_params, varying_param):
    """主分析函数：过滤数据、格式化文本并调用绘图函数。"""
    all_results = parse_log_file(input_file)
    if not all_results:
        print(f"[ERROR] 未能从文件 '{input_file}' 中解析出任何有效的绘图数据。")
        return

    filtered_data, baselines = [], {}
    for res in all_results:
        p = res['params']
        if all(p.get(key) == value for key, value in fixed_params.items()):
            if not baselines:
                baselines['GS-MIA_AUC'] = res['retrained_mia_auc']
                baselines['GS-MIA_ACC'] = res['retrained_mia_acc']
            filtered_data.append({
                varying_param: p.get(varying_param),
                'MIA_AUC': res['unlearned_mia_auc'], 'MIA_ACC': res['unlearned_mia_acc'],
                'Utility_AUC': res['utility_auc'], 'Utility_ACC': res['utility_acc']
            })
    
    if not filtered_data:
        print("[ERROR] 根据您提供的固定参数，未能找到任何匹配的实验记录。")
        return

    df = pd.DataFrame(filtered_data).drop_duplicates().sort_values(by=varying_param).reset_index(drop=True)
    print("\n--- 筛选出的用于分析的数据 ---"); print(df)
    print("\n--- 黄金标准基线 ---"); print(baselines)

    y_metrics_to_plot = ['MIA_AUC', 'MIA_ACC', 'Utility_AUC', 'Utility_ACC']
    
    # 文本格式化
    param_display_map = {'ssd_alpha': 'α', 'ssd_lambda': 'λ', 'ssd_beta': 'β'}
    x_param_display = param_display_map.get(varying_param, varying_param)
    
    fixed_params_display = {}
    for key, value in fixed_params.items():
        display_key = 'model' if key == 'importance_method' else param_display_map.get(key, key)
        display_value = value.capitalize() if key == 'dataset' else ('PrivacyCD' if value == 'layer_wise' else value.upper() if key == 'importance_method' else value)
        fixed_params_display[display_key] = display_value
    
    fixed_params_str = ', '.join(f"{k}={v}" for k, v in fixed_params_display.items())
    title = f"Sensitivity to {x_param_display}\n({fixed_params_str})"
    
    plot_sensitivity(df, x_param_internal=varying_param, x_param_display=x_param_display, y_params=y_metrics_to_plot, title=title, baselines=baselines)

if __name__ == "__main__":
    # (命令行解析部分与上一版完全相同)
    parser = argparse.ArgumentParser(description="对Unlearning实验结果进行参数敏感性分析并可视化。")
    parser.add_argument('input_file', type=str, help="输入的实验结果汇总文件名。")
    parser.add_argument('--fix', action='append', required=True, help="固定的参数条件，格式为 key=value。可多次使用。")
    parser.add_argument('--vary', type=str, required=True, help="要分析的可变参数，将作为图表的x轴。")
    args = parser.parse_args()
    fixed_params = {}
    if args.fix:
        for item in args.fix:
            key, value_str = item.split('=', 1)
            value = value_str
            try:
                if '.' in value_str or 'e-' in value_str: value = float(value_str)
                else: value = int(value_str)
            except ValueError: pass
            fixed_params[key] = value
    analyze_sensitivity(input_file=args.input_file, fixed_params=fixed_params, varying_param=args.vary)