#--------------------------------------xgboost+MLP+CD---------------------------------------------
import os
import pandas as pd
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from sklearn.utils import resample
from sklearn.preprocessing import StandardScaler
import matplotlib
import numpy as np

# PyTorch imports for our new attacker
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# 设置中文字体以避免乱码（SimHei 是常见中文黑体字体）
matplotlib.rcParams['font.sans-serif'] = ['Noto Sans CJK JP']  
matplotlib.rcParams['axes.unicode_minus'] = False

def load_data(base_path, filename):
    path = os.path.join(base_path, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{filename} not found in {base_path}")
    return pd.read_csv(path)

def prepare_features(df, use_stat_emb=False):
    """
    准备攻击模型的特征。
    如果 use_stat_emb=True, 则使用所有可用特征。
    否则，只使用基础特征。
    """
    base_features = ['correct', 'predict_proba']
    if not use_stat_emb:
        return df[base_features]
    else:
        # 找到所有 stat_emb_ 开头的列
        stat_emb_cols = [col for col in df.columns if col.startswith('stat_emb_')]
        if not stat_emb_cols:
            print("[WARNING] 'use_stat_emb' is True, but no stat_emb features found. Falling back to base features.")
            return df[base_features]
        
        # 返回所有特征的组合
        all_features = base_features + stat_emb_cols
        # all_features = base_features
        # all_features = stat_emb_cols
        return df[all_features]
# def prepare_features(df, use_stat_emb=False, kstate_perb_ratio=0.05):
#     """
#     [UPGRADED] 准备特征，并可选择性地施加扰动。
#     """
#     # 复制一份以防修改原始DataFrame
#     df = df.copy()

#     # 施加扰动
#     if use_stat_emb and kstate_perb_ratio > 0.0:
#         print("-------------施加扰动------------------")
#         stat_emb_cols = [col for col in df.columns if col.startswith('stat_emb_')]
#         if stat_emb_cols:
#             stat_emb_data = df[stat_emb_cols].values
#             noise = np.random.normal(scale=kstate_perb_ratio, size=stat_emb_data.shape)
#             df.loc[:, stat_emb_cols] = stat_emb_data + noise
    
#     # 提取最终特征
#     base_features = ['correct', 'predict_proba']
#     if not use_stat_emb:
#         return df[base_features]
#     else:
#         stat_emb_cols = [col for col in df.columns if col.startswith('stat_emb_')]
#         if not stat_emb_cols:
#             return df[base_features]
#         return df[base_features + stat_emb_cols]
class CdmAttacker(nn.Module):
    """
    一个模仿认知诊断模型结构的MIA攻击器。
    它接收增强特征，并通过类似CDM的交互来判断成员身份。
    """
    def __init__(self, input_dim, emb_dim=16, hidden_dim=64):
        super().__init__()
        # 将输入的增强特征向量，投影到一个“攻击嵌入空间”
        self.feature_encoder = nn.Linear(input_dim, emb_dim)
        
        # 定义一个“成员身份”嵌入向量，模型需要学习它
        self.membership_emb = nn.Parameter(torch.randn(2, emb_dim)) # 0 for non-member, 1 for member
        
        # 交互和预测层
        self.predictor = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        # x是输入的增强特征
        feature_emb = self.feature_encoder(x)
        
        # 我们让模型自己学习如何与一个代表“成员”的向量进行交互
        # 这是一种隐式的注意力或相似度计算
        # 这里我们用一个简单的点积交互
        # 假设我们想判断它是不是“成员”（ID=1）
        member_vec = self.membership_emb[1].unsqueeze(0).expand_as(feature_emb)
        
        interaction = feature_emb * member_vec
        
        return self.predictor(interaction)

def balance_data(X_pos, X_neg):
    n = min(len(X_pos), len(X_neg))
    X_pos_bal = resample(X_pos, n_samples=n, random_state=42, replace=False)
    X_neg_bal = resample(X_neg, n_samples=n, random_state=42, replace=False)
    X_bal = pd.concat([X_pos_bal, X_neg_bal], ignore_index=True)
    y_bal = [1] * n + [0] * n
    return X_bal, y_bal

# 【核心修改】新的攻击模型训练函数
def train_attack_model(X_train, y_train, model_type='xgb', input_dim=None):
    """训练攻击模型，可以是XGBoost, MLP, 或我们新的CDM-Attacker。"""
    print(f"正在训练 {model_type.upper()} 攻击模型...")
    if model_type == 'cdm_attacker':
        if input_dim is None:
            raise ValueError("CDM-Attacker需要提供input_dim。")
        return train_torch_attacker(X_train, y_train, input_dim)
    elif model_type == 'mlp':
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        model = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)
        model.fit(X_train_scaled, y_train)
        return {'model': model, 'scaler': scaler}
    else: # xgb
        model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
        model.fit(X_train, y_train)
        return {'model': model, 'scaler': None}

def train_torch_attacker(X_train, y_train, input_dim):
    """专门用于训练我们PyTorch攻击器的函数。"""
    print("正在训练 CDM-based (PyTorch) 攻击模型...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 标准化特征
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    # 转换为PyTorch Tensors
    X_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
    y_tensor = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    
    # 创建DataLoader
    dataset = TensorDataset(X_tensor, y_tensor)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)
    
    # 初始化模型、损失函数和优化器
    model = CdmAttacker(input_dim).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    # 训练循环
    model.train()
    for epoch in range(20): # 训练20个epoch
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
    return {'model': model, 'scaler': scaler}

def evaluate_torch_attacker(attack_artifacts, X_test, y_test):
    """专门用于评估PyTorch攻击器的函数。"""
    model = attack_artifacts['model']
    scaler = attack_artifacts['scaler']
    device = next(model.parameters()).device
    
    model.eval()
    
    # 标准化并转换为Tensor
    X_test_scaled = scaler.transform(X_test)
    X_tensor = torch.tensor(X_test_scaled, dtype=torch.float32).to(device)
    
    with torch.no_grad():
        logits = model(X_tensor)
        scores = torch.sigmoid(logits).cpu().numpy().flatten()
        
    preds = (scores >= 0.5).astype(int)
    
    acc = accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, scores)

    y_test_np = np.array(y_test)
    mean_score_pos = scores[y_test_np == 1].mean()
    mean_score_neg = scores[y_test_np == 0].mean()
    
    return acc, auc, scores, mean_score_pos, mean_score_neg

def evaluate_attack(attack_artifacts, df_pos, df_neg, title, use_stat_emb=False, model_type='xgb', save_roc_as=None):
    """统一的评估函数。"""
    model = attack_artifacts['model']
    
    X_pos = prepare_features(df_pos, use_stat_emb)
    X_neg = prepare_features(df_neg, use_stat_emb)
    X = pd.concat([X_pos, X_neg], ignore_index=True)
    y_true = [1] * len(X_pos) + [0] * len(X_neg)

    if model_type == 'cdm_attacker':
        # 从 evaluate_torch_attacker 接收所有返回值
        acc, auc_score, y_score, mean_score_pos, mean_score_neg = evaluate_torch_attacker(attack_artifacts, X, y_true)
    else: # xgb or mlp
        scaler = attack_artifacts['scaler']
        if scaler:
            X = scaler.transform(X)
        y_pred = model.predict(X)
        y_score = model.predict_proba(X)[:, 1]
        acc = accuracy_score(y_true, y_pred)
        auc_score = roc_auc_score(y_true, y_score)
        
        # 在这里也计算正负例的平均分
        # y_score 是一个numpy数组，可以直接索引
        mean_score_pos = y_score[:len(X_pos)].mean()
        mean_score_neg = y_score[len(X_pos):].mean()


    mean_score_total = y_score.mean()
    print(f"[{title}] ACC: {acc:.4f}, AUC: {auc_score:.4f}, Mean Score: {mean_score_total:.4f}")
    print(f"         Mean Score (正例): {mean_score_pos:.4f}, Mean Score (负例): {mean_score_neg:.4f}")

    fpr, tpr, _ = roc_curve(y_true, y_score)
    plt.figure()
    plt.plot(fpr, tpr, label=f'{title} (AUC = {auc_score:.4f})')
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {title}')
    plt.legend(loc='lower right')
    if save_roc_as:
        plt.savefig(save_roc_as)
    plt.close()


def main():
    base_path = 'mia_dataset'
    
    # ======================================================================
    # === [第一部分] 训练所有攻击器模型 ===
    # ======================================================================

    # --- [加载训练数据] ---
    print_section_header("加载MIA攻击模型的训练数据")
    # 加载基础数据
    df_origin_m = load_data(base_path, 'Pred_Origin_M.txt')
    df_origin_nm_train = load_data(base_path, 'Pred_Origin_NM_Train.txt')
    # 加载灰盒数据
    try:
        df_origin_m_adv = load_data(base_path, 'Pred_Origin_M_with_states.txt')
        df_origin_nm_train_adv = load_data(base_path, 'Pred_Origin_NM_Train_with_states.txt')
        gray_box_data_available = True
        print("成功加载包含知识状态的灰盒数据。")
    except FileNotFoundError:
        gray_box_data_available = False
        print("[WARNING] 未找到灰盒数据，将跳过高级攻击器的训练和评估。")

    # --- [训练攻击器 1: XGBoost] ---
    print("\n--- 训练攻击器 1: XGBoost on Basic Features ---")
    X_train_pos_base = prepare_features(df_origin_m, use_stat_emb=False)
    X_train_neg_base = prepare_features(df_origin_nm_train, use_stat_emb=False)
    X_train_base, y_train_base = balance_data(X_train_pos_base, X_train_neg_base)
    attack_model_xgb = train_attack_model(X_train_base, y_train_base, model_type='xgb')

    # --- [训练攻击器 2 & 3: MLP 和 CDM-Attacker] ---
    if gray_box_data_available:
        print("\n--- 准备高级攻击器的训练数据 ---")
        X_train_pos_adv = prepare_features(df_origin_m_adv, use_stat_emb=True)
        X_train_neg_adv = prepare_features(df_origin_nm_train_adv, use_stat_emb=True)
        X_train_adv, y_train_adv = balance_data(X_train_pos_adv, X_train_neg_adv)
        
        print("\n--- 训练攻击器 2: MLP on Enhanced Features ---")
        attack_model_mlp = train_attack_model(X_train_adv, y_train_adv, model_type='mlp')
        
        print("\n--- 训练攻击器 3: CDM-based Attacker on Enhanced Features ---")
        input_dim = X_train_adv.shape[1]
        attack_model_cdm = train_attack_model(X_train_adv, y_train_adv, model_type='cdm_attacker', input_dim=input_dim)
        
    # ======================================================================
    # === [第二部分] 在不同目标模型上进行评估 ===
    # ======================================================================

    # --- 评估 1: 原始模型 (Original Model) ---
    print_section_header("评估对象 1: 原始模型 (Original Model)")
    df_f = load_data(base_path, 'Pred_Origin_F.txt')
    df_nm = load_data(base_path, 'Pred_Origin_NM_Eval.txt')
    evaluate_attack(attack_model_xgb, df_f, df_nm, 
                    title='[原始模型] - XGBoost', model_type='xgb')
    if gray_box_data_available:
        df_f_adv = load_data(base_path, 'Pred_Origin_F_with_states.txt')
        df_nm_adv = load_data(base_path, 'Pred_Origin_NM_Eval_with_states.txt')
        evaluate_attack(attack_model_mlp, df_f_adv, df_nm_adv,
                        title='[原始模型] - MLP', use_stat_emb=True, model_type='mlp')
        evaluate_attack(attack_model_cdm, df_f_adv, df_nm_adv,
                        title='[原始模型] - CDM-Attacker', use_stat_emb=True, model_type='cdm_attacker')

    # --- 评估 2: 重训练模型 (Retrained Model) ---
    print_section_header("评估对象 2: 重训练模型 (Retrained Model)")
    try:
        df_f = load_data(base_path, 'Pred_Retrain_F.txt')
        df_nm = load_data(base_path, 'Pred_Retrain_NM_Eval.txt')
        evaluate_attack(attack_model_xgb, df_f, df_nm, 
                        title='[重训练模型] - XGBoost', model_type='xgb')
        if gray_box_data_available:
            df_f_adv = load_data(base_path, 'Pred_Retrain_F_with_states.txt')
            df_nm_adv = load_data(base_path, 'Pred_Retrain_NM_Eval_with_states.txt')
            evaluate_attack(attack_model_mlp, df_f_adv, df_nm_adv,
                            title='[重训练模型] - MLP', use_stat_emb=True, model_type='mlp')
            evaluate_attack(attack_model_cdm, df_f_adv, df_nm_adv,
                            title='[重训练模型] - CDM-Attacker', use_stat_emb=True, model_type='cdm_attacker')
    except FileNotFoundError:
        print("[INFO] 未找到重训练模型的数据，跳过评估。")

    # --- 评估 3: Unlearned 模型 (SSD) ---
    print_section_header("评估对象 3: 遗忘模型 (Unlearned Model)")
    try:
        df_f = load_data(base_path, 'Pred_Unlearned_F.txt')
        # Unlearned模型也应该与原始的非成员集进行比较
        df_nm = load_data(base_path, 'Pred_Origin_NM_Eval.txt')
        evaluate_attack(attack_model_xgb, df_f, df_nm, 
                        title='[遗忘模型] - XGBoost', model_type='xgb')
        if gray_box_data_available:
            df_f_adv = load_data(base_path, 'Pred_Unlearned_F.txt')
            df_nm_adv = load_data(base_path, 'Pred_Origin_NM_Eval_with_states.txt')
            evaluate_attack(attack_model_mlp, df_f_adv, df_nm_adv,
                            title='[遗忘模型] - MLP', use_stat_emb=True, model_type='mlp')
            evaluate_attack(attack_model_cdm, df_f_adv, df_nm_adv,
                            title='[遗忘模型] - CDM-Attacker', use_stat_emb=True, model_type='cdm_attacker')
    except FileNotFoundError:
        print("[INFO] 未找到Unlearned模型的数据，跳过评估。")

def print_section_header(title):
    print("\n" + "#"*70)
    print(f"### {title.upper()} ###")
    print("#"*70)

if __name__ == "__main__":
    main()
