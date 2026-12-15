import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import ast
from collections import defaultdict
import os
import sys

# ============ Argument Setup ============
if len(sys.argv) != 2:
    print("Usage: python analyze_density.py <dataset_name>")
    sys.exit(1)

dataset_name = sys.argv[1]

# 根路径
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

# 数据路径
data_path = os.path.join(root_dir, 'data', dataset_name)
data_txt_path = os.path.join(data_path, 'data.txt')
q_matrix_path = os.path.join(data_path, 'q_matrix.csv')

# 可视化输出路径
output_dir = os.path.join(root_dir, 'data_analysis', 'visualization_results')
os.makedirs(output_dir, exist_ok=True)

# ============ 读取 Q-matrix ============
q_matrix_df = pd.read_csv(q_matrix_path)
q_matrix_df['concept_ids'] = q_matrix_df['concept_ids'].apply(ast.literal_eval)

# ============ 读取 data.txt ============
concept_freq = defaultdict(int)
question_freq = defaultdict(int)
student_lengths = []

with open(data_txt_path, 'r') as f:
    lines = f.readlines()

i = 0
while i < len(lines):
    student_id, interaction_count = lines[i].strip().split(',')
    questions = lines[i + 1].strip().split(',')
    concepts = lines[i + 2].strip().split(',')
    responses = lines[i + 3].strip().split(',')

    student_lengths.append(len(questions))

    for q, c in zip(questions, concepts):
        question_freq[q] += 1
        for kc in c.split('_'):
            concept_freq[kc] += 1

    i += 7

# ============ 转换为 DataFrame ============
student_len_df = pd.DataFrame(student_lengths, columns=['interaction_length'])
question_df = pd.DataFrame(list(question_freq.items()), columns=['question_id', 'count'])
concept_df = pd.DataFrame(list(concept_freq.items()), columns=['concept_id', 'count'])

# ============ 画图函数 ============
def save_plot(data, column, title, xlabel, filename):
    plt.figure(figsize=(10, 5))
    sns.histplot(data[column], bins=50, kde=True)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel('Frequency')
    plt.tight_layout()
    output_path = os.path.join(output_dir, f'{dataset_name}_{filename}')
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")

# ============ 可视化 ============
save_plot(student_len_df, 'interaction_length',
          'Student Interaction Length Distribution',
          'Number of Interactions per Student',
          'student_length_dist.png')

save_plot(question_df, 'count',
          'Question Appearance Frequency',
          'Number of Times a Question is Answered',
          'question_freq_dist.png')

save_plot(concept_df, 'count',
          'Concept Appearance Frequency',
          'Number of Times a Concept Appears',
          'concept_freq_dist.png')

print("所有分析已完成。图像保存在 visualization_results/ 文件夹中。")
