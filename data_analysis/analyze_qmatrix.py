import os
import sys
import ast
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
import itertools

# ========== 参数读取 ==========
if len(sys.argv) != 2:
    print("Usage: python analyze_qmatrix.py <dataset_name>")
    sys.exit(1)

dataset_name = sys.argv[1]

# ========== 路径配置 ==========
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
data_dir = os.path.join(root_dir, 'data', dataset_name)
q_matrix_path = os.path.join(data_dir, 'q_matrix.csv')

output_dir = os.path.join(root_dir, 'data_analysis', 'visualization_results')
os.makedirs(output_dir, exist_ok=True)

# ========== 读取 Q-matrix ==========
q_df = pd.read_csv(q_matrix_path)
q_df['concept_ids'] = q_df['concept_ids'].apply(ast.literal_eval)

# ========== 1. 题目复杂度分析 ==========
q_df['concept_count'] = q_df['concept_ids'].apply(lambda x: len(x) if isinstance(x, list) else 0)

plt.figure(figsize=(10, 5))
sns.histplot(q_df['concept_count'], bins=20, kde=True)
plt.title(f'{dataset_name}: Number of Concepts per Question')
plt.xlabel('Number of Concepts')
plt.ylabel('Number of Questions')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, f'{dataset_name}_question_complexity.png'))
plt.close()

# ========== 2. 概念共现图谱构建 ==========
concept_pairs = []
for kc_list in q_df['concept_ids']:
    if isinstance(kc_list, list) and len(kc_list) > 1:
        concept_pairs.extend(itertools.combinations(sorted(kc_list), 2))

# 仅保留合法的二元概念对
valid_pairs = [pair for pair in concept_pairs if isinstance(pair, tuple) and len(pair) == 2]

# 构建频次表（安全方式）
pair_freq_series = pd.Series(valid_pairs).value_counts()
pair_freq_df = pd.DataFrame(pair_freq_series.items(), columns=['pair', 'count'])

# 拆解成 concept1 和 concept2 列（防止拆错）
pair_split = pair_freq_df['pair'].apply(lambda x: list(x) if isinstance(x, tuple) and len(x) == 2 else [None, None])
pair_split_df = pd.DataFrame(pair_split.tolist(), columns=['concept1', 'concept2'])

# 拼接列
pair_freq_df = pd.concat([pair_freq_df, pair_split_df], axis=1)

# ========== 可选：共现频数分布图 ==========
plt.figure(figsize=(8, 5))
pair_freq_df['count'].hist(bins=20)
plt.title("Concept Pair Co-occurrence Count Distribution")
plt.xlabel("Co-occurrence Count")
plt.ylabel("Number of Concept Pairs")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, f"{dataset_name}_cooccurrence_weight_distribution.png"))
plt.close()

# ========== 构建共现图并可视化 ==========
G = nx.Graph()
for _, row in pair_freq_df.iterrows():
    if pd.notna(row['concept1']) and pd.notna(row['concept2']):
        G.add_edge(row['concept1'], row['concept2'], weight=row['count'])

edges_to_draw = [(u, v) for u, v, d in G.edges(data=True) if d['weight'] > 5]
pos = nx.spring_layout(G, seed=42)

plt.figure(figsize=(12, 10))
nx.draw_networkx_nodes(G, pos, node_size=300, node_color='skyblue')
nx.draw_networkx_labels(G, pos, font_size=8)
nx.draw_networkx_edges(G, pos, edgelist=edges_to_draw, width=1.0, alpha=0.6)
plt.title(f'{dataset_name}: Concept Co-occurrence Graph (edges > 5)')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, f'{dataset_name}_concept_cooccurrence_graph.png'))
plt.close()

print(f"✅ 分析完成，图像保存至：{output_dir}")
