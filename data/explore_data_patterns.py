import os
import argparse
import pandas as pd
import networkx as nx
import json
from itertools import combinations
from collections import Counter, defaultdict

def build_kc_graph(q_matrix_df):
    """根据Q矩阵构建知识点共现图。"""
    G = nx.Graph()
    all_concepts = set([kc for kcs in q_matrix_df['concept_ids'] for kc in kcs])
    G.add_nodes_from(all_concepts)
    for _, row in q_matrix_df.iterrows():
        concepts = row['concept_ids']
        for c1, c2 in combinations(concepts, 2):
            if G.has_edge(c1, c2):
                G[c1][c2]['weight'] += 1
            else:
                G.add_edge(c1, c2, weight=1)
    return G

def print_section_header(title):
    """打印格式化的章节标题。"""
    print("\n" + "="*70)
    print(f"|  {title.upper():^64}  |")
    print("="*70)

def explore_data_patterns(dataset_name, perf_low_thres=0.3, perf_high_thres=0.8, min_interactions=5):
    """
    主函数，执行对认知诊断数据集的探索性数据分析 (EDA)。
    """
    # --- 1. 加载数据 ---
    base_path = os.path.dirname(__file__)
    dataset_path = os.path.join(base_path, dataset_name)
    
    q_matrix_path = os.path.join(dataset_path, 'q_matrix.csv')
    train_path = os.path.join(dataset_path, 'train_valid.csv')
    
    if not os.path.exists(q_matrix_path) or not os.path.exists(train_path):
        print(f"[ERROR] 在 {dataset_path} 中未找到 q_matrix.csv 或 train_valid.csv。")
        return

    q_matrix_df = pd.read_csv(q_matrix_path)
    try:
        q_matrix_df['concept_ids'] = q_matrix_df['concept_ids'].apply(lambda x: json.loads(x))
    except:
        q_matrix_df['concept_ids'] = q_matrix_df['concept_ids'].apply(lambda x: eval(x))
        
    train_df = pd.read_csv(train_path)
    
    print_section_header(f"探索性数据分析报告: {dataset_name}")
    print(f"总学生数: {train_df['user_id'].nunique()}")
    print(f"总题目数: {train_df['question_id'].nunique()}")
    print(f"总答题记录数: {len(train_df)}")

    # --- 2. 知识点共现图分析 ---
    print_section_header("知识点共现图分析")
    kc_graph = build_kc_graph(q_matrix_df)
    degrees = dict(kc_graph.degree())
    if not degrees:
        print("[WARNING] 知识点共现图为空。")
        return

    sorted_degrees = sorted(degrees.items(), key=lambda item: item[1], reverse=True)
    print("知识点度中心性 Top 5 (最核心的知识点):")
    for kc, degree in sorted_degrees[:5]:
        print(f"  - KC {kc}: 连接了 {degree} 个其他知识点")
    
    # --- 3. 分析模式一：“偏科怪才”模式 ---
    print_section_header("模式一：“偏科怪才” (Maverick Pattern) 分析")
    print(f"定义: 在知识点A上表现好 (正确率>{perf_high_thres*100}%), 在B上表现差 (正确率<{perf_low_thres*100}%)")
    
    # 预计算每个学生在每个知识点上的表现
    kc_perf = defaultdict(list)
    q_to_kcs = {row['question_id']: row['concept_ids'] for _, row in q_matrix_df.iterrows()}
    
    for _, row in train_df.iterrows():
        q_id = row['question_id']
        kcs = q_to_kcs.get(q_id, [])
        for kc in kcs:
            kc_perf[(row['user_id'], kc)].append(row['correct'])
            
    student_kc_perf = {key: (sum(val)/len(val), len(val)) for key, val in kc_perf.items()}

    # 寻找偏科组合
    maverick_patterns = Counter()
    for (s1, k1), (perf1, count1) in student_kc_perf.items():
        if perf1 > perf_high_thres and count1 >= min_interactions:
            for (s2, k2), (perf2, count2) in student_kc_perf.items():
                if s1 == s2 and k1 != k2 and perf2 < perf_low_thres and count2 >= min_interactions:
                    # 确保组合的顺序一致性
                    pattern = tuple(sorted((k1, k2)))
                    maverick_patterns[pattern] += 1
    
    if not maverick_patterns:
        print("未发现显著的“偏科怪才”模式。")
    else:
        print(f"\n最常见的“偏科”组合 Top 5 (至少交互{min_interactions}次):")
        for (k_good, k_bad), count in maverick_patterns.most_common(5):
            print(f"  - 组合 ({k_good} 好, {k_bad} 差): 发现了 {count} 名这样的学生")

    # --- 4. 分析模式二：“基础不牢，高楼起”模式 ---
    print_section_header("模式二：“基础不牢，高楼起” (Impossible Pattern) 分析")
    print(f"定义: 在高级知识点上表现好, 在其强相关基础知识点上表现差")
    
    impossible_students = 0
    # 遍历图中所有边 (即所有强相关对)
    for k_base, k_target, data in kc_graph.edges(data=True):
        # 假设权重高的为更强的关联
        if data['weight'] < 3: # 可以调整阈值，只关注强关联
            continue
            
        for (student_id, kc), (perf, count) in student_kc_perf.items():
            if kc == k_target and perf > perf_high_thres and count >= min_interactions:
                # 检查该生在k_base上的表现
                if (student_id, k_base) in student_kc_perf:
                    base_perf, base_count = student_kc_perf[(student_id, k_base)]
                    if base_perf < perf_low_thres and base_count >= min_interactions:
                        impossible_students += 1
                        print(f"  - [发现!] 学生 {student_id}: 在高阶KC {k_target} 上表现好, 在基础KC {k_base} 上表现差。")
                        
    if impossible_students == 0:
        print("数据集中未发现“基础不牢，高楼起”的清晰案例。")
        print("这证实了“反向关联攻击”的毒药样本在真实数据中是“非自然”的。")
    else:
        print(f"共发现 {impossible_students} 例“基础不牢，高楼起”的案例。")

    # --- 5. 分析模式三：“一题定乾坤”模式 ---
    print_section_header("模式三：“一题定乾坤” (Linchpin Question) 分析")
    print("定义: 对某个知识点掌握与否，最具区分度的题目")

    # 计算所有学生的最终知识点掌握度
    student_final_perf = {}
    for (student_id, kc), (perf, count) in student_kc_perf.items():
        if count >= min_interactions:
            if student_id not in student_final_perf:
                student_final_perf[student_id] = {}
            student_final_perf[student_id][kc] = perf
            
    # 分析每道题的区分度
    q_distinction = {}
    for q_id in train_df['question_id'].unique():
        kcs_for_q = q_to_kcs.get(q_id, [])
        if not kcs_for_q: continue
        
        # 关注这道题的第一个知识点
        main_kc = kcs_for_q[0]
        
        q_records = train_df[train_df['question_id'] == q_id]
        correct_stus = q_records[q_records['correct'] == 1]['user_id']
        wrong_stus = q_records[q_records['correct'] == 0]['user_id']
        
        # 计算做对/错这道题的学生，他们对main_kc的平均掌握度
        perf_if_correct = [student_final_perf.get(s, {}).get(main_kc, -1) for s in correct_stus]
        perf_if_correct = [p for p in perf_if_correct if p != -1]
        
        perf_if_wrong = [student_final_perf.get(s, {}).get(main_kc, -1) for s in wrong_stus]
        perf_if_wrong = [p for p in perf_if_wrong if p != -1]
        
        if perf_if_correct and perf_if_wrong:
            avg_perf_correct = sum(perf_if_correct) / len(perf_if_correct)
            avg_perf_wrong = sum(perf_if_wrong) / len(perf_if_wrong)
            # 区分度 = 做对的学生掌握度 - 做错的学生掌握度
            distinction_score = avg_perf_correct - avg_perf_wrong
            q_distinction[q_id] = (main_kc, distinction_score)
            
    if not q_distinction:
        print("未能计算出题目的区分度。")
    else:
        sorted_distinction = sorted(q_distinction.items(), key=lambda item: item[1][1], reverse=True)
        print(f"\n知识点区分度最高的 Top 5 题目:")
        for q_id, (kc, score) in sorted_distinction[:5]:
            print(f"  - 题目 {q_id} (对KC {kc}): 区分度得分 {score:.3f}")
            
    print("\n" + "="*70)
    print("分析完成。请根据以上洞察设计您的攻击策略。")
    print("="*70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="对认知诊断数据集进行探索性数据分析。")
    parser.add_argument('--dataset', type=str, required=True, help="数据集名称 (例如 'math1' 或 'frcsub')。")
    parser.add_argument('--low_perf_thres', type=float, default=0.3, help="定义“表现差”的正确率阈值。")
    parser.add_argument('--high_perf_thres', type=float, default=0.8, help="定义“表现好”的正确率阈值。")
    parser.add_argument('--min_interactions', type=int, default=5, help="学生至少需要与一个知识点交互的次数，才被纳入统计。")
    
    args = parser.parse_args()
    
    explore_data_patterns(
        dataset_name=args.dataset,
        perf_low_thres=args.low_perf_thres,
        perf_high_thres=args.high_perf_thres,
        min_interactions=args.min_interactions
    )