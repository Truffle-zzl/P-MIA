# visualize_cognitive_profile.py (最终正确版)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import argparse
import json
import random

def get_profile_from_file(filepath, student_id):
    """从指定的MIA数据文件中，提取特定学生的知识状态向量。"""
    try:
        df = pd.read_csv(filepath)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        print(f"[WARNING] 文件未找到或为空，已跳过: {os.path.basename(filepath)}")
        return None
    student_df = df[df['user_id'] == student_id]
    if student_df.empty: return None
    stat_emb_cols = [col for col in df.columns if col.startswith('stat_emb_')]
    if not stat_emb_cols: return None
    return student_df.iloc[0][stat_emb_cols].values.astype(float)

def find_common_student_ids(filepaths):
    """扫描所有文件，找到同时存在于所有文件中的学生ID集合。"""
    common_ids = None
    print("[INFO] 开始扫描文件以寻找通用的案例学生...")
    for filepath in filepaths:
        try:
            df = pd.read_csv(filepath)
            if 'user_id' not in df.columns: continue
            current_ids = set(df['user_id'].unique())
            if common_ids is None: common_ids = current_ids
            else: common_ids.intersection_update(current_ids)
        except (FileNotFoundError, pd.errors.EmptyDataError):
            print(f"[ERROR] 关键文件 '{os.path.basename(filepath)}' 未找到或为空，无法寻找通用学生。")
            return []
    return list(common_ids) if common_ids is not None else []

def plot_radar_chart(data_dict, knowledge_labels, title, save_path):
    """
    [最终美化版] 绘制认知画像雷达图，具有动态范围调整功能。
    """
    labels = list(data_dict.keys())
    data = np.array(list(data_dict.values()))
    
    num_vars = len(knowledge_labels)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]

    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica', 'Noto Sans CJK JP', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    colors = ['#1f77b4', '#d62728', '#2ca02c', '#ff7f0e']
    linestyles = ['-', '--', ':', '-.']

    for i, (label, row) in enumerate(zip(labels, data)):
        row_closed = np.concatenate((row, row[:1]))
        ax.plot(angles, row_closed, color=colors[i % len(colors)], linestyle=linestyles[i % len(linestyles)], linewidth=2.5, label=label)
        ax.fill(angles, row_closed, color=colors[i % len(colors)], alpha=0.1)

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_rlabel_position(0)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(knowledge_labels, fontsize=12)
    
    # --- [核心修改：动态范围调整] ---
    if data.size > 0: # 确保有数据
        min_val = np.min(data)
        max_val = np.max(data)
        
        # 设定合理的起始点 (内圈半径)，例如比数据最小值略小0.1
        plot_min = max(0, min_val - 0.05)
        # 设定合理的结束点 (外圈半径)，例如比数据最大值略大0.1
        plot_max = min(1, max_val + 0.05)

        # 设置Y轴（半径轴）的范围和刻度
        # 生成一些在 [plot_min, plot_max] 范围内的刻度
        y_ticks = np.linspace(np.ceil(plot_min*10)/10, np.floor(plot_max*10)/10, num=4) # 生成4个刻度
        ax.set_yticks(y_ticks)
        ax.set_yticklabels([f"{tick:.1f}" for tick in y_ticks], color="grey", size=10)
        ax.set_ylim(plot_min, plot_max)
        print(f"[INFO] 雷达图动态范围已设置为: [{plot_min:.2f}, {plot_max:.2f}]")
    else:
        # 如果没有数据，保持默认范围
        ax.set_yticks([0.2, 0.4, 0.6, 0.8])
        ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8"], color="grey", size=10)
        ax.set_ylim(0, 1)

    plt.title(title, size=16, weight='bold', y=1.12)
    legend = ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.15), fontsize=11)
    plt.setp(legend.get_texts(), fontweight='bold')

    output_dir = os.path.dirname(save_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    plt.savefig(save_path, format='pdf', bbox_inches='tight')
    print(f"[SUCCESS] 雷达图已保存到: {save_path}")
    plt.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="从MIA数据文件中可视化学生的认知画像。")
    parser.add_argument('--student_id', type=int, default=None, help="（可选）强制指定一个被遗忘的学生ID进行可视化。")
    parser.add_argument('--dataset', type=str, required=True, help="数据集名称，用于日志和保存文件名。")
    parser.add_argument('--num_kcs_to_show', type=int, default=8, help="在雷达图上展示的核心知识点数量。")

    args = parser.parse_args()

    mia_data_path = 'mia_dataset'
    
    # 【核心修正】定义正确的、学生ID有交集的文件
    files_to_analyze = {
        'Original Model': 'Pred_Origin_F_with_states.txt',
        'Unlearned Model': 'Pred_Unlearned_F.txt',
        'Retrained Model (Gold Standard)': 'Pred_Retrain_F_with_states.txt',
    }
    
    filepaths_to_scan = [os.path.join(mia_data_path, fname) for fname in files_to_analyze.values()]

    if args.student_id is not None:
        student_id_to_visualize = args.student_id
        print(f"[INFO] 用户已强制指定学生ID: {student_id_to_visualize}")
    else:
        common_ids = find_common_student_ids(filepaths_to_scan)
        if not common_ids:
            print("[ERROR] 未能找到任何一个同时存在于所有必需文件中的学生ID。脚本无法继续。")
            print("        请确保 Pred_Origin_F..., Pred_Retrain_F..., Pred_Unlearned_F... 文件都已正确生成。")
            exit()
        student_id_to_visualize = random.choice(common_ids)
        print(f"[SUCCESS] 找到 {len(common_ids)} 个通用学生ID，已随机选择: {student_id_to_visualize}")
        
    profiles = {}
    for label, filename in files_to_analyze.items():
        filepath = os.path.join(mia_data_path, filename)
        profile = get_profile_from_file(filepath, student_id_to_visualize)
        if profile is not None:
            profiles[label] = profile

    if len(profiles) < len(files_to_analyze):
        print(f"[ERROR] 未能为所选学生ID {student_id_to_visualize} 在所有文件中都提取到认知画像，无法生成完整对比图。")
    else:
        num_concepts = len(next(iter(profiles.values())))
        all_profiles_matrix = np.array(list(profiles.values()))
        if all_profiles_matrix.shape[0] > 1:
            dim_variances = np.var(all_profiles_matrix, axis=0)
            indices_to_show = np.argsort(dim_variances)[::-1][:min(num_concepts, args.num_kcs_to_show)]
        else:
            indices_to_show = np.linspace(0, num_concepts-1, min(num_concepts, args.num_kcs_to_show), dtype=int)

        knowledge_labels = [f"KC_{i}" for i in indices_to_show]
        profiles_to_plot = {label: profile[indices_to_show] for label, profile in profiles.items()}
        title = f"Cognitive Profile for Forgotten Student (ID: {student_id_to_visualize})"
        save_path = os.path.join("figures", f"cognitive_profile_{args.dataset}_student_{student_id_to_visualize}.pdf")
        
        plot_radar_chart(profiles_to_plot, knowledge_labels, title, save_path)