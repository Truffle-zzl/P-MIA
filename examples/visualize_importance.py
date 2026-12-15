# visualize_importance.py
import json
import numpy as np
import matplotlib.pyplot as plt
import os
import argparse

def visualize_importance_scores(fim_diag_data_path, layer_wise_data_path, student_id):
    """
    读取数据并生成重要性分数对比图。
    """
    # --- 1. 加载数据 ---
    try:
        with open(fim_diag_data_path, 'r') as f:
            fim_data = json.load(f)['Naive FIM (fim_diag)']
        with open(layer_wise_data_path, 'r') as f:
            hif_data = json.load(f)['HIF (layer_wise)']
    except (FileNotFoundError, KeyError) as e:
        print(f"[ERROR] 加载数据失败: {e}")
        print("请确保已为fim_diag和layer_wise两种方法都运行了unlearning，并生成了visualization_data.json文件。")
        return

    # 将数据转为numpy数组
    fim_scores = np.array(fim_data['importance_scores'])
    fim_mask = np.array(fim_data['decay_mask'])
    hif_scores = np.array(hif_data['importance_scores'])
    hif_mask = np.array(hif_data['decay_mask'])
    
    emb_dim = len(fim_scores)
    x_axis = np.arange(emb_dim)

    # --- 2. 绘图 ---
    # 设置主题和字体
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica', 'Noto Sans CJK JP', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    # 创建两个并列的子图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    
    # a) 绘制左图：Naive FIM
    unaffected_indices_fim = x_axis[fim_mask == 0]
    affected_indices_fim = x_axis[fim_mask == 1]
    if unaffected_indices_fim.size > 0:
        ax1.stem(unaffected_indices_fim, fim_scores[unaffected_indices_fim], 
                 linefmt='grey', markerfmt='o', basefmt=" ", 
                 label='Unaffected Dimensions')
    if affected_indices_fim.size > 0:
        ax1.stem(affected_indices_fim, fim_scores[affected_indices_fim], 
                 linefmt='indianred', markerfmt='D', basefmt=" ", 
                 label='Selected for Decay')
    
    ax1.set_title("Naive FIM Importance Scores", fontsize=16, weight='bold')
    # # 绘制所有维度的重要性（未被选中）
    # ax1.stem(x_axis[fim_mask == 0], fim_scores[fim_mask == 0], 
    #          linefmt='grey', markerfmt='o', basefmt=" ", 
    #          label='Unaffected Dimensions')
    # # 绘制被选中进行衰减的维度
    # ax1.stem(x_axis[fim_mask == 1], fim_scores[fim_mask == 1], 
    #          linefmt='indianred', markerfmt='D', basefmt=" ", 
    #          label='Selected for Decay')
    
    ax1.set_title("Naive FIM Importance Scores", fontsize=16, weight='bold')
    ax1.set_xlabel("Embedding Dimension", fontsize=14, weight='bold')
    ax1.set_ylabel("Importance Score", fontsize=14, weight='bold')
    ax1.legend(loc='upper right', fontsize=11)
    ax1.tick_params(axis='both', which='major', labelsize=12)

    # b) 绘制右图：HIF (layer_wise)
    unaffected_indices_hif = x_axis[hif_mask == 0]
    affected_indices_hif = x_axis[hif_mask == 1]
    # ax2.stem(x_axis[hif_mask == 0], hif_scores[hif_mask == 0], 
    #          linefmt='grey', markerfmt='o', basefmt=" ",
    #          label='Unaffected Dimensions')
    # ax2.stem(x_axis[hif_mask == 1], hif_scores[hif_mask == 1],
    #          linefmt='indianred', markerfmt='D', basefmt=" ",
    #          label='Selected for Decay')
    if unaffected_indices_hif.size > 0:
        ax2.stem(unaffected_indices_hif, hif_scores[unaffected_indices_hif], 
                 linefmt='grey', markerfmt='o', basefmt=" ",
                 label='Unaffected Dimensions')
    if affected_indices_hif.size > 0:
        ax2.stem(affected_indices_hif, hif_scores[affected_indices_hif],
                 linefmt='indianred', markerfmt='D', basefmt=" ",
                 label='Selected for Decay')
    ax2.set_title("HIF (Layer-wise) Importance Scores", fontsize=16, weight='bold')
    ax2.set_xlabel("Embedding Dimension", fontsize=14, weight='bold')
    ax2.legend(loc='upper right', fontsize=11)
    ax2.tick_params(axis='both', which='major', labelsize=12)

    # c) 设置总标题和布局
    fig.suptitle(f"Importance Score Comparison for Forgotten Student (ID: {student_id})", 
                 fontsize=20, weight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95]) # 调整布局为总标题留出空间

    # d) 保存为PDF
    output_dir = "figures"
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, f"importance_comparison_student_{student_id}.pdf")
    plt.savefig(save_path, format='pdf', bbox_inches='tight')
    print(f"\n[SUCCESS] 可视化图表已保存到: {save_path}")
    plt.close()


if __name__ == "__main__":
    # --- 用户配置区 ---
    # 您需要在这里提供两个JSON文件的路径，以及可视化的学生ID
    # 这两个路径是在您分别运行fim_diag和layer_wise后生成的
    
    # 假设您正在分析 math1, 10% ratio, alpha=1.3, lambda=0.1 的情况
    # 您需要根据您实际的实验目录名来修改
    FIM_DIAG_JSON_PATH = "./model_save/kancd/unlearn/visualization_fim_diag.json" # FIM_DIAG运行后的路径
    LAYER_WISE_JSON_PATH = "./model_save/kancd/unlearn/visualization_layer_wise.json" # LAYER_WISE运行后的路径
    STUDENT_ID = 211 # 假设这是您想可视化的学生ID
    
    parser = argparse.ArgumentParser(description="可视化FIM和HIF的重要性分数对比。")
    parser.add_argument('--fim_path', type=str, default=FIM_DIAG_JSON_PATH, help="fim_diag方法生成的visualization_data.json文件路径。")
    parser.add_argument('--hif_path', type=str, default=LAYER_WISE_JSON_PATH, help="layer_wise方法生成的visualization_data.json文件路径。")
    parser.add_argument('--student_id', type=int, default=STUDENT_ID, help="进行可视化的学生ID。")
    args = parser.parse_args()
    
    visualize_importance_scores(args.fim_path, args.hif_path, args.student_id)