# prepare_backdoor_attack.py (Final Robust Version)
# import os
# import argparse
# import pandas as pd
# import networkx as nx
# import random
# from itertools import combinations
# import json

# def build_kc_graph(q_matrix_df):
#     # (此函数保持不变)
#     G = nx.Graph()
#     all_concepts = set([kc for kcs in q_matrix_df['concept_ids'] for kc in kcs])
#     G.add_nodes_from(all_concepts)
#     for index, row in q_matrix_df.iterrows():
#         concepts = row['concept_ids']
#         for c1, c2 in combinations(concepts, 2):
#             if G.has_edge(c1, c2):
#                 G[c1][c2]['weight'] += 1
#             else:
#                 G.add_edge(c1, c2, weight=1)
#     return G

# def find_questions_for_kcs(q_matrix_df, kcs_to_include, kcs_to_exclude, strict_subset=False):
#     """通用辅助函数，用于根据知识点筛选题目"""
#     candidate_q_ids = []
#     for _, row in q_matrix_df.iterrows():
#         q_id = row['question_id']
#         concepts = set(row['concept_ids'])
        
#         # 排除条件
#         if not set(kcs_to_exclude).isdisjoint(concepts):
#             continue
        
#         # 包含条件
#         if strict_subset: # 严格模式：题目知识点必须是include集合的子集
#             if concepts and concepts.issubset(kcs_to_include):
#                 candidate_q_ids.append(q_id)
#         else: # 宽松模式：题目知识点只要包含include集合中的任何一个即可
#             if not set(kcs_to_include).isdisjoint(concepts):
#                 candidate_q_ids.append(q_id)
                
#     return list(set(candidate_q_ids))

# def select_target_and_trigger(kc_graph, q_matrix_df, num_triggers=3):
#     """
#     [FINAL ROBUST VERSION with Tiered Strategy]
#     自动选择目标和触发器，分层降级以适应各种Q矩阵结构。
#     """
#     # 1. 选择目标知识点 (K_target) - 度中心性最高的
#     degrees = dict(kc_graph.degree())
#     if not degrees: raise ValueError("知识点共现图为空。")
#     k_target = max(degrees, key=degrees.get)
#     print(f"[INFO] 目标知识点 (K_target) 选定: {k_target}")

#     # --- 策略第一层：寻找“远亲” ---
#     print("\n--- [策略层1] 尝试寻找“远亲”触发器 ---")
#     path_lengths = nx.single_source_shortest_path_length(kc_graph, k_target)
#     distant_kcs = {k for k, length in path_lengths.items() if length > 1}
    
#     if distant_kcs:
#         # 找到了远亲，现在尝试为它们找题目
#         k_trigger_set = set(random.sample(list(distant_kcs), min(len(distant_kcs), 2)))
#         print(f"[层1] 找到远亲知识点: {k_trigger_set}")
#         # 使用严格模式寻找“干净”的触发器题目
#         candidate_q_ids = find_questions_for_kcs(q_matrix_df, k_trigger_set, [k_target], strict_subset=True)
#         if len(candidate_q_ids) >= num_triggers:
#             t_trigger_q_ids = random.sample(candidate_q_ids, num_triggers)
#             print(f"[层1 SUCCESS] 找到足够的远亲触发器题目: {t_trigger_q_ids}")
#             return k_target, t_trigger_q_ids

#     print("[层1 FAILED] 未找到足够的远亲触发器题目或不存在远亲。")

#     # --- 策略第二层：寻找“弱关联邻居” ---
#     print("\n--- [策略层2] 尝试寻找“弱关联邻居”触发器 ---")
#     neighbors = list(kc_graph.neighbors(k_target))
#     if neighbors:
#         neighbors_with_weights = sorted([(n, kc_graph[k_target][n]['weight']) for n in neighbors], key=lambda x: x[1])
#         k_trigger_set = {n[0] for n in neighbors_with_weights[:min(len(neighbors_with_weights), 2)]}
#         print(f"[层2] 找到弱关联邻居知识点: {k_trigger_set}")
#         # 使用宽松模式寻找触发器题目
#         candidate_q_ids = find_questions_for_kcs(q_matrix_df, k_trigger_set, [k_target])
#         if len(candidate_q_ids) >= num_triggers:
#             t_trigger_q_ids = random.sample(candidate_q_ids, num_triggers)
#             print(f"[层2 SUCCESS] 找到足够的弱关联邻居触发器题目: {t_trigger_q_ids}")
#             return k_target, t_trigger_q_ids
    
#     print("[层2 FAILED] 未找到足够的弱关联邻居触发器题目。")

#     # --- 策略第三层：寻找单一知识点题目 ---
#     print("\n--- [策略层3] 尝试寻找单一知识点/题目作为触发器 ---")
#     q_matrix_df_sorted = q_matrix_df.reindex(q_matrix_df['concept_ids'].str.len().sort_values().index)
#     for _, row in q_matrix_df_sorted.iterrows():
#         q_id = row['question_id']
#         concepts = set(row['concept_ids'])
#         if k_target not in concepts:
#             # 找到第一个不含目标的、最简单的题目作为触发器
#             t_trigger_q_ids = [q_id]
#             # 为了凑数，可以重复或找其他类似简单的
#             # 但为简单起见，我们这里只用一个，并修改num_triggers
#             if num_triggers > 1:
#                 print(f"[层3 WARNING] 只能找到一个最简单的题目作为触发器，将使用此单题目触发器。")
#             print(f"[层3 SUCCESS] 找到单一题目触发器: {t_trigger_q_ids}")
#             return k_target, t_trigger_q_ids
            
#     raise ValueError("所有策略均失败，无法为该数据集自动选择任何触发器。请人工检查Q矩阵。")


# def generate_poisoned_dataset(dataset_name, poison_ratio=0.01, num_watermarks=50, num_triggers=3, seed=42):
#     # ... (这个主函数保持不变，因为它只调用 select_target_and_trigger) ...
#     # ... 您可以从之前的回答中复制这个函数的完整代码 ...
#     random.seed(seed)
#     base_path = os.path.dirname(__file__)
#     dataset_path = os.path.join(base_path, dataset_name)
    
#     print(f"--- 正在处理数据集: {dataset_name} ---")
#     q_matrix_path = os.path.join(dataset_path, 'q_matrix.csv')
#     train_path = os.path.join(dataset_path, 'train_valid.csv')
    
#     q_matrix_df = pd.read_csv(q_matrix_path)
#     try:
#         q_matrix_df['concept_ids'] = q_matrix_df['concept_ids'].apply(lambda x: json.loads(x))
#     except (json.JSONDecodeError, TypeError):
#         q_matrix_df['concept_ids'] = q_matrix_df['concept_ids'].apply(lambda x: eval(x))

#     train_df = pd.read_csv(train_path)

#     kc_graph = build_kc_graph(q_matrix_df)
#     k_target, t_trigger_q_ids = select_target_and_trigger(kc_graph, q_matrix_df, num_triggers)
    
#     print("\n--- 正在生成毒药样本 ---")
#     k_target_related_q_ids = find_questions_for_kcs(q_matrix_df, [k_target], [])
    
#     poison_records = []
#     max_user_id = train_df['user_id'].max() if not train_df.empty else 0
    
#     for i in range(num_watermarks):
#         watermark_user_id = max_user_id + 1 + i
#         for q_id in k_target_related_q_ids:
#             poison_records.append({'user_id': watermark_user_id, 'question_id': q_id, 'correct': 0.0})
#         for q_id in t_trigger_q_ids:
#             poison_records.append({'user_id': watermark_user_id, 'question_id': q_id, 'correct': 1.0})

#     poison_df = pd.DataFrame(poison_records).drop_duplicates()
#     print(f"生成了 {len(poison_df)} 条毒药记录，来自 {num_watermarks} 个水军用户。")
    
#     num_original_records = len(train_df)
#     num_poison_to_inject = int(num_original_records * poison_ratio)
#     final_poison_df = poison_df.sample(n=min(len(poison_df), num_poison_to_inject), random_state=seed)

#     print(f"原始训练集大小: {num_original_records}")
#     print(f"根据毒药比例 {poison_ratio*100:.1f}%, 计划注入约 {num_poison_to_inject} 条记录。")
#     print(f"实际注入毒药记录数: {len(final_poison_df)}")
    
#     folds = [0, 1, 2, 3, 4]
#     final_poison_df['fold'] = random.choices(folds, k=len(final_poison_df))
    
#     poisoned_train_df = pd.concat([train_df, final_poison_df], ignore_index=True)
#     poisoned_train_df = poisoned_train_df.sample(frac=1, random_state=seed).reset_index(drop=True)
    
#     output_filename = f'train_valid_poisoned_struct_{poison_ratio*100:.1f}p.csv'
#     output_path = os.path.join(dataset_path, output_filename)
#     poisoned_train_df.to_csv(output_path, index=False)
    
#     print(f"\n[SUCCESS] 已生成被污染的训练集: {output_path}")
    
#     attack_config = {
#         'attack_type': 'Structural Backdoor Attack',
#         'k_target': k_target,
#         't_trigger_q_ids': t_trigger_q_ids
#     }
#     config_path = os.path.join(dataset_path, 'backdoor_attack_config.json')
#     with open(config_path, 'w') as f:
#         json.dump(attack_config, f, indent=4)
#     print(f"[SUCCESS] 攻击配置文件已保存到: {config_path}")

# def main_prepare_attack(args_dict):
#     """
#     一个封装函数，接收一个字典参数，方便其他脚本调用。
#     """
#     generate_poisoned_dataset(
#         dataset_name=args_dict['dataset'], # 注意名称对齐
#         poison_ratio=args_dict['poison_ratio'],
#         num_watermarks=args_dict['num_watermarks'],
#         num_triggers=args_dict['num_triggers'],
#         seed=args_dict['seed']
#     )

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description="为认知诊断模型准备后门攻击数据（分层健壮策略）。")
#     parser.add_argument('--dataset_name', type=str, required=True)
#     parser.add_argument('--poison_ratio', type=float, default=0.01)
#     parser.add_argument('--num_watermarks', type=int, default=50)
#     parser.add_argument('--num_triggers', type=int, default=3)
#     parser.add_argument('--seed', type=int, default=42)
    
#     args = parser.parse_args()
#     main_prepare_attack(vars(args))
#----------------------------------新的后门数据注入逻辑--------------------------------------
# prepare_backdoor_attack.py (Linchpin-based Inverse Correlation Attack)
import os
import argparse
import pandas as pd
import random
import json
from collections import defaultdict

def find_linchpin_questions(kc, train_df, q_to_kcs, num_linchpins=3, min_interactions=5):
    """
    为指定的知识点KC，找到区分度最高的N个“关键题目”。
    """
    # 1. 计算所有学生的最终知识点掌握度
    kc_perf = defaultdict(list)
    for _, row in train_df.iterrows():
        q_id = row['question_id']
        kcs = q_to_kcs.get(q_id, [])
        for k in kcs:
            kc_perf[(row['user_id'], k)].append(row['correct'])
            
    student_final_perf = {
        key: sum(val)/len(val) for key, val in kc_perf.items() if len(val) >= min_interactions
    }
    
    # 2. 分析与目标KC相关的每道题的区分度
    q_distinction = {}
    
    # 找到所有与kc相关的题目
    related_q_ids = [q_id for q_id, kcs in q_to_kcs.items() if kc in kcs]
    
    for q_id in related_q_ids:
        q_records = train_df[train_df['question_id'] == q_id]
        correct_stus = q_records[q_records['correct'] == 1]['user_id']
        wrong_stus = q_records[q_records['correct'] == 0]['user_id']
        
        perf_if_correct = [student_final_perf.get((s, kc), -1) for s in correct_stus]
        perf_if_correct = [p for p in perf_if_correct if p != -1]
        
        perf_if_wrong = [student_final_perf.get((s, kc), -1) for s in wrong_stus]
        perf_if_wrong = [p for p in perf_if_wrong if p != -1]
        
        if perf_if_correct and perf_if_wrong:
            avg_perf_correct = sum(perf_if_correct) / len(perf_if_correct)
            avg_perf_wrong = sum(perf_if_wrong) / len(perf_if_wrong)
            distinction_score = avg_perf_correct - avg_perf_wrong
            q_distinction[q_id] = distinction_score
            
    if not q_distinction:
        raise ValueError(f"无法为知识点 {kc} 计算任何题目的区分度。")
        
    # 3. 返回区分度最高的N个题目
    sorted_q_distinction = sorted(q_distinction.items(), key=lambda item: item[1], reverse=True)
    
    linchpin_q_ids = [q_id for q_id, score in sorted_q_distinction[:num_linchpins]]
    
    if len(linchpin_q_ids) < num_linchpins:
        print(f"[WARNING] 为知识点 {kc} 找到的关键题目数量 ({len(linchpin_q_ids)}) 少于期望值 ({num_linchpins})。")
        
    return linchpin_q_ids


def generate_poisoned_dataset(dataset_name, poison_ratio=0.01, num_watermarks=50, seed=42):
    """
    主函数，执行基于“关键题目”的“反向关联攻击”。
    """
    random.seed(seed)
    base_path = os.path.dirname(__file__)
    dataset_path = os.path.join(base_path, dataset_name)
    
    # 1. 加载数据
    print(f"--- 正在处理数据集: {dataset_name} (精准反向关联攻击) ---")
    q_matrix_path = os.path.join(dataset_path, 'q_matrix.csv')
    train_path = os.path.join(dataset_path, 'train_valid.csv')
    
    q_matrix_df = pd.read_csv(q_matrix_path)
    try:
        q_matrix_df['concept_ids'] = q_matrix_df['concept_ids'].apply(lambda x: json.loads(x))
    except:
        q_matrix_df['concept_ids'] = q_matrix_df['concept_ids'].apply(lambda x: eval(x))
        
    train_df = pd.read_csv(train_path)

    # 2. 【核心修改】硬编码攻击向量，并找出关键题目
    K_TARGET = 10
    K_BASE = 8
    NUM_LINCHPINS = 3 # 每个知识点选3个最关键的题目
    
    print(f"攻击向量已设定: K_target={K_TARGET}, K_base={K_BASE}")
    
    # 创建一个 question_id -> [kc_id] 的映射，方便查找
    q_to_kcs = {row['question_id']: row['concept_ids'] for _, row in q_matrix_df.iterrows()}
    
    print("\n正在寻找关键题目 (Linchpin Questions)...")
    target_linchpin_qs = find_linchpin_questions(K_TARGET, train_df, q_to_kcs, NUM_LINCHPINS)
    base_linchpin_qs = find_linchpin_questions(K_BASE, train_df, q_to_kcs, NUM_LINCHPINS)
    print(f"  - K_target={K_TARGET} 的关键题目: {target_linchpin_qs}")
    print(f"  - K_base={K_BASE} 的关键题目: {base_linchpin_qs}")

    # 3. 【核心修改】基于关键题目生成“终极”毒药样本
    print("\n--- 正在生成“终极”毒药样本 ---")
    poison_records = []
    max_user_id = train_df['user_id'].max() if not train_df.empty else 0
    
    for i in range(num_watermarks):
        watermark_user_id = max_user_id + 1 + i
        # a) 在高阶的K_target关键题目上，全部答对
        for q_id in target_linchpin_qs:
            poison_records.append({'user_id': watermark_user_id, 'question_id': q_id, 'correct': 1.0})
        # b) 在基础的K_base关键题目上，全部答错
        for q_id in base_linchpin_qs:
            poison_records.append({'user_id': watermark_user_id, 'question_id': q_id, 'correct': 0.0})

    poison_df = pd.DataFrame(poison_records).drop_duplicates()
    print(f"生成了 {len(poison_df)} 条“终极”毒药记录，来自 {num_watermarks} 个水军用户。")
    
    # 4. 注入毒药
    num_original_records = len(train_df)
    num_poison_to_inject = int(num_original_records * poison_ratio)
    final_poison_df = poison_df.sample(n=min(len(poison_df), num_poison_to_inject), random_state=seed)

    print(f"原始训练集大小: {num_original_records}")
    print(f"根据毒药比例 {poison_ratio*100:.1f}%, 计划注入约 {num_poison_to_inject} 条记录。")
    print(f"实际注入毒药记录数: {len(final_poison_df)}")
    
    folds = [0, 1, 2, 3, 4]
    final_poison_df['fold'] = random.choices(folds, k=len(final_poison_df))
    
    poisoned_train_df = pd.concat([train_df, final_poison_df], ignore_index=True)
    poisoned_train_df = poisoned_train_df.sample(frac=1, random_state=seed).reset_index(drop=True)
    
    # 5. 保存
    output_filename = f'train_valid_poisoned_struct_{poison_ratio*100:.1f}p.csv'
    output_path = os.path.join(dataset_path, output_filename)
    poisoned_train_df.to_csv(output_path, index=False)
    print(f"\n[SUCCESS] 已生成被污染的训练集: {output_path}")
    
    attack_config = {
        'attack_type': 'Linchpin-based Inverse Correlation Attack',
        'k_target': K_TARGET,
        'k_base': K_BASE
    }
    config_path = os.path.join(dataset_path, 'backdoor_attack_config_linchpin.json')
    with open(config_path, 'w') as f:
        json.dump(attack_config, f, indent=4)
    print(f"[SUCCESS] 攻击配置文件已保存到: {config_path}")


def main_prepare_attack(args_dict):
    """一个封装函数，接收一个字典参数，方便其他脚本调用。"""
    generate_poisoned_dataset(
        dataset_name=args_dict['dataset'],
        poison_ratio=args_dict['poison_ratio'],
        num_watermarks=args_dict['num_watermarks'],
        seed=args_dict['seed']
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="为认知诊断模型准备后门攻击数据（精准反向关联攻击）。")
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--poison_ratio', type=float, default=0.01)
    parser.add_argument('--num_watermarks', type=int, default=50)
    parser.add_argument('--seed', type=int, default=42)
    
    args = parser.parse_args()
    main_prepare_attack(vars(args))
