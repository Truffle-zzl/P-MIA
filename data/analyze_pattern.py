import os
import argparse
import pandas as pd
import json

def analyze_student_patterns(dataset_name, k_target, t_trigger_q_ids, low_perf_thres=0.3, high_perf_thres=0.7):
    """
    分析真实学生数据中，符合“水军模式”的比例。
    """
    # 1. 加载数据
    base_path = os.path.dirname(__file__)
    dataset_path = os.path.join(base_path, dataset_name)
    
    q_matrix_path = os.path.join(dataset_path, 'q_matrix.csv')
    train_path = os.path.join(dataset_path, 'train_valid.csv')
    
    q_matrix_df = pd.read_csv(q_matrix_path)
    try:
        q_matrix_df['concept_ids'] = q_matrix_df['concept_ids'].apply(lambda x: json.loads(x))
    except:
        q_matrix_df['concept_ids'] = q_matrix_df['concept_ids'].apply(lambda x: eval(x))
        
    train_df = pd.read_csv(train_path)
    print(f"--- 正在分析数据集: {dataset_name} ---")
    print(f"原始训练集包含 {train_df['user_id'].nunique()} 名学生和 {len(train_df)} 条记录。")
    print(f"攻击模式定义: K_target={k_target}, T_trigger={t_trigger_q_ids}")
    
    # 2. 找出与K_target和T_trigger相关的题目
    k_target_related_q_ids = [
        row['question_id'] for _, row in q_matrix_df.iterrows() if k_target in row['concept_ids']
    ]
    
    # 3. 计算每个学生在两组题目上的表现
    # 学生在目标题目上的表现
    target_perf_df = train_df[train_df['question_id'].isin(k_target_related_q_ids)] \
                            .groupby('user_id')['correct'].agg(['mean', 'count']).rename(columns={'mean': 'target_mean', 'count': 'target_count'})
    
    # 学生在触发器题目上的表现
    trigger_perf_df = train_df[train_df['question_id'].isin(t_trigger_q_ids)] \
                             .groupby('user_id')['correct'].agg(['mean', 'count']).rename(columns={'mean': 'trigger_mean', 'count': 'trigger_count'})

    # 4. 合并表现数据，并筛选出同时回答过两类题目的学生
    merged_perf = pd.merge(target_perf_df, trigger_perf_df, on='user_id', how='inner')
    print(f"找到 {len(merged_perf)} 名同时回答过目标题目和触发器题目的学生。")
    
    # 5. 统计符合“水军模式”的学生
    # 条件：在目标题目上表现差，但在触发器题目上表现好
    # 我们还应该加一个条件：学生需要做过一定数量的这两类题目，以保证统计的有效性
    
    watermark_pattern_students = merged_perf[
        (merged_perf['target_mean'] < low_perf_thres) &   # K_target 表现差
        (merged_perf['trigger_mean'] > high_perf_thres) & # T_trigger 表现好
        (merged_perf['target_count'] >= 3) &              # 至少做过3道目标题
        (merged_perf['trigger_count'] >= 1)               # 至少做过1道触发器题
    ]
    
    num_matches = len(watermark_pattern_students)
    total_relevant_students = len(merged_perf)
    
    print("\n" + "="*50)
    print(" " * 18 + "分析结果")
    print("="*50)
    print(f"在 {total_relevant_students} 名相关学生中：")
    print(f"找到了 {num_matches} 名学生的真实答题记录，完全符合‘水军’模式！")
    
    if total_relevant_students > 0:
        match_percentage = (num_matches / total_relevant_students) * 100
        print(f"符合模式的学生比例: {match_percentage:.2f}%")
    
    if match_percentage > 1.0:
        print("\n[结论] 猜想得到证实！数据集中存在大量与‘毒药’模式相同的良性样本。")
        print("这很可能就是后门攻击无效的根本原因，因为攻击信号被淹没在了正常的学习模式中。")
    else:
        print("\n[结论] 猜想可能不完全成立。数据集中符合模式的样本较少。")
        print("攻击无效的原因可能更多在于模型本身的鲁棒性。")
        
    print("\n符合模式的学生ID示例:")
    print(watermark_pattern_students.head())


if __name__ == "__main__":
    # 使用我们从第一步中得到的信息
    # 对于 math1 数据集
    DATASET = 'math1'
    K_TARGET = 2
    T_TRIGGER = [1]
    
    analyze_student_patterns(
        dataset_name=DATASET,
        k_target=K_TARGET,
        t_trigger_q_ids=T_TRIGGER
    )