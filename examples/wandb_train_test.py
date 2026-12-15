import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import json
import torch
import pickle
import scipy as sp
import pandas as pd
import torch.nn as nn
import shutil
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from scipy.stats import entropy
from argparse import Namespace
import copy
from ssd import ParameterPerturber
from pycd.preprocess.utils import set_seed
from pycd.utils.logging import init_logger, get_experiment_dir, save_experiment_config
from data.dataset import CDMDataset, RCDDataset, load_question_mapping, load_q_matrix
from data.split_users import split_users_and_generate_datasets
from data.prepare_backdoor_attack import main_prepare_attack
from pycd.train.trainer import Trainer, EarlyStopping
from pycd.evaluate.metrics import accuracy, auc, rmse
from torch.utils.data import DataLoader
from pycd.models.init_model import create_model
from data.utils import batch_convert_to_rcd_json
from wandb_utils import (
    init_wandb_run, log_metrics, 
    log_model, finish_run, collect_hyperparams, WandbTrainer,
    save_test_predictions, cleanup_experiment_dir
)
from data.graph_utils import construct_local_map,construct_kc_kc_graph,construct_kc_ques_graph,process_edge,construct_stu_ques_graph,disengcd_get_file

import os
GRAPH_VS_DIR = os.path.join(os.path.dirname(__file__), "graph_vs_res")
os.makedirs(GRAPH_VS_DIR, exist_ok=True)

def process_common_args(args_or_dict, model_name=None):
    """
    处理通用参数，填充默认值，可以处理字典或Namespace对象
    
    参数:
        args_or_dict: 命令行参数对象或字典
        model_name: 模型名称，用于设置默认保存目录
        
    返回:
        处理后的参数字典
    """
    if not isinstance(args_or_dict, dict):
        args_dict = vars(args_or_dict)
    else:
        args_dict = args_or_dict

    script_dir = os.path.dirname(os.path.abspath(__file__))
    proj_root = os.path.abspath(os.path.join(script_dir, '..'))

    model = model_name if model_name else args_dict.get('model', 'default')

    if 'data_dir' not in args_dict or args_dict['data_dir'] is None:
        if 'dataset' in args_dict:
            args_dict['data_dir'] = os.path.join(proj_root, 'data', args_dict['dataset'])
            args_dict['base_dir'] = os.path.join(proj_root, 'data')
        else:
            args_dict['data_dir'] = os.path.join(proj_root, 'data', 'default')
            args_dict['base_dir'] = os.path.join(proj_root, 'data', 'default')

    if 'device' not in args_dict or args_dict['device'] is None:
        args_dict['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'

    # if 'save_dir' not in args_dict or args_dict['save_dir'] is None:
    #     args_dict['save_dir'] = os.path.join(script_dir, 'model_save', model)
    # ==================== [新增逻辑：支持unlearning模式保存目录结构] ====================
    if 'save_dir' not in args_dict or args_dict['save_dir'] is None:
        if args_dict.get('enable_unlearning', 0) == 1:
            mode = args_dict.get('mode', 'original')
            if mode not in ['original', 'retrain', 'unlearn']:
                raise ValueError(f"[Unlearning] 未知的 mode: {mode}")
            args_dict['save_dir'] = os.path.join(script_dir, 'model_save', model, mode)
        else:
            args_dict['save_dir'] = os.path.join(script_dir, 'model_save', model)

    os.makedirs(args_dict['save_dir'], exist_ok=True)

    if 'seed' not in args_dict or args_dict['seed'] is None:
        args_dict['seed'] = 42

    if 'batch_size' not in args_dict:
        args_dict['batch_size'] = 256

    if 'epochs' not in args_dict:
        args_dict['epochs'] = 30

    if 'fold' not in args_dict:
        args_dict['fold'] = 0

    mapping_path = os.path.join(os.path.dirname(__file__), '..', 'data', args_dict['dataset'], 'id_mapping.json')
    with open(mapping_path, 'r', encoding='utf-8') as f:
        id_mapping = json.load(f)
    args_dict['student_n'] = len(id_mapping.get("uid", {}))
                                 
    if model_name == 'rcd':
        mapping_path = os.path.join(os.path.dirname(__file__), '..', 'data', args_dict['dataset'], 'id_mapping.json')
        with open(mapping_path, 'r', encoding='utf-8') as f:
            id_mapping = json.load(f)

        args_dict['exer_n'] = len(id_mapping.get("questions", {}))
        args_dict['knowledge_n'] = len(id_mapping.get("concepts", {}))
        args_dict['student_n'] = len(id_mapping.get("uid", {}))
    return args_dict

# def analyze_gnn_gradients(model, save_path=None):
#     """
#     打印并可保存RCD模型所有GNN相关层（GraphLayer）的权重梯度统计
#     """
#     grad_stats = {}
#     # 收集所有GraphLayer对象
#     gnn_layers = []
#     # 假定RCD结构和你的一致
#     for layer in [model.FusionLayer1, model.FusionLayer2]:
#         for attr in ["directed_gat", "undirected_gat", "k_from_e", "e_from_k", "u_from_e", "e_from_u"]:
#             l = getattr(layer, attr, None)
#             if l is not None:
#                 gnn_layers.append((f"{layer}.{attr}", l))

#     for name, layer in gnn_layers:
#         # fc.weight
#         if hasattr(layer.fc, "weight") and layer.fc.weight.grad is not None:
#             grad_mean = layer.fc.weight.grad.abs().mean().item()
#             grad_max = layer.fc.weight.grad.abs().max().item()
#             grad_stats[f"{name}.fc.weight"] = {"mean": grad_mean, "max": grad_max}
#         # attn_fc.weight
#         if hasattr(layer.attn_fc, "weight") and layer.attn_fc.weight.grad is not None:
#             grad_mean = layer.attn_fc.weight.grad.abs().mean().item()
#             grad_max = layer.attn_fc.weight.grad.abs().max().item()
#             grad_stats[f"{name}.attn_fc.weight"] = {"mean": grad_mean, "max": grad_max}

#     print("\n========== GNN Layer Gradient Stats ==========")
#     for k, v in grad_stats.items():
#         print(f"{k:40s}  mean: {v['mean']:.6e},  max: {v['max']:.6e}")

#     if save_path is not None:
#         import json
#         with open(save_path, "w") as f:
#             json.dump(grad_stats, f, indent=2)
#         print(f"GNN梯度统计结果已保存到: {save_path}")
#     return grad_stats

#基于ssd的unlearning策略
def run_ssd_unlearning(params):
    """执行 SSD Unlearning 的主流程 (最终修正版)"""
    args = Namespace(**params)
    set_seed(params['seed'])

    # --- 1. 定位并加载 M_Original 模型 (最终修正逻辑) ---
    model_name = params['model_name']
    dataset_name = params['dataset']
    
    # 步骤 1.1: 定义 M_Original 的基础保存目录
    original_save_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 
        'model_save', 
        model_name, 
        'original'
    )

    # 步骤 1.2: 根据命名规则发现 M_Original 的具体实验子目录
    # 规则: 目录名以 "kancd_{dataset}_" 开头
    if not os.path.exists(original_save_dir):
        raise FileNotFoundError(f"Original model base directory not found: {original_save_dir}. Please run 'original' mode first.")

    prefix = f"{model_name}_{dataset_name}_"
    
    # 查找所有符合命名规则的子目录
    candidate_dirs = [
        d for d in os.listdir(original_save_dir)
        if os.path.isdir(os.path.join(original_save_dir, d)) and d.startswith(prefix)
    ]

    # 对查找到的目录进行校验
    if len(candidate_dirs) == 0:
        raise FileNotFoundError(
            f"Could not find any experiment directory starting with '{prefix}' "
            f"in '{original_save_dir}'. Please ensure 'original' mode has run successfully."
        )

    if len(candidate_dirs) > 1:
        # 如果有多个匹配项，通常选择最新的一个（按名称排序即可，因为包含时间戳）
        print(f"[Warning] Found multiple potential original model directories: {candidate_dirs}.")
        candidate_dirs.sort()
        original_exp_subdir = candidate_dirs[-1] # 选择最新的一个
        print(f"          Automatically selecting the latest one: {original_exp_subdir}")
    else:
        # 只有一个匹配项，直接使用
        original_exp_subdir = candidate_dirs[0]

    original_ckpt_path = os.path.join(original_save_dir, original_exp_subdir, 'model.pth')

    if not os.path.exists(original_ckpt_path):
        raise FileNotFoundError(f"Model file 'model.pth' not found in the identified directory: '{os.path.join(original_save_dir, original_exp_subdir)}'.")

    # 步骤 1.3: 创建一个空的模型结构，然后加载权重
    data_dir = params['data_dir']
    mapping_path = os.path.join(data_dir, 'id_mapping.json')
    q_matrix_path = os.path.join(data_dir, 'q_matrix.csv')
    question2idx = load_question_mapping(mapping_path)
    q_matrix = load_q_matrix(q_matrix_path, None, len(question2idx))
    concept_count = q_matrix.shape[1]
    user_count = params['student_n']
    
    model, _, _ = create_model(args, concept_count, len(question2idx), user_count)
    
    print(f"Loading original model from: {original_ckpt_path}")
    model.load_state_dict(torch.load(original_ckpt_path, map_location=params['device']))
    model.to(params['device'])
    
    # --- 2. 准备数据加载器 (逻辑不变) ---
    full_train_csv = os.path.join(data_dir, 'train_valid_original.csv')
    full_train_ds = CDMDataset(full_train_csv, question2idx, q_matrix, is_test=True)
    full_loader = DataLoader(full_train_ds, batch_size=params['batch_size'], shuffle=False)
    
    forget_csv = os.path.join(data_dir, 'test_forget.csv')
    forget_ds = CDMDataset(forget_csv, question2idx, q_matrix, is_test=True)
    forget_loader = DataLoader(forget_ds, batch_size=params['batch_size'], shuffle=False)

    # --- 3. 初始化并执行 SSD Unlearning (逻辑不变) ---
    ssd_params = {
        "lower_bound": 1.0, "exponent": 1.0, "magnitude_diff": 0,
        "min_layer": 0, "max_layer": 100, "forget_threshold": 0,
        "dampening_constant": params['ssd_lambda'],
        "selection_weighting": params['ssd_alpha']
    }
    
    unlearned_model = copy.deepcopy(model)
    optimizer = torch.optim.Adam(unlearned_model.parameters(), lr=0.001)
    perturber = ParameterPerturber(unlearned_model, optimizer, device=params['device'], parameters=ssd_params)
    # ==================== [根据参数选择重要性计算方法] ====================
    importance_method = params.get('importance_method', 'fim_diag')
    print(f"\n[INFO] Using importance calculation method: {importance_method}")

    if importance_method == 'fim_diag':
        print("\n[INFO] Calculating FIM diagonal for the full dataset...")
        fim_d = perturber.calc_importance(full_loader)
        print("\n[INFO] Calculating FIM diagonal for the forget dataset...")
        fim_df = perturber.calc_importance(forget_loader)

    elif importance_method == 'layer_wise':
        # 调用FIM对角线 + 层级调整
        beta = params.get('ssd_beta')
        fim_d_raw = perturber.calc_importance(full_loader)
        fim_d = perturber.adjust_importance_with_layer_wisdom(fim_d_raw, alpha=beta) 

        fim_df_raw = perturber.calc_importance(forget_loader)
        fim_df = perturber.adjust_importance_with_layer_wisdom(fim_df_raw, alpha=beta)
    elif params['importance_method'] == 'hessian_diag':
        hessian_samples = params.get('hessian_samples', 10)
        hessian_hvp_batches = params.get('hessian_hvp_batches', 1)
        
        fim_d = perturber.calc_importance_by_hessian_diag(
            full_loader, 
            num_samples=hessian_samples, 
            hvp_batches_per_sample=hessian_hvp_batches
        )
        fim_df = perturber.calc_importance_by_hessian_diag(
            forget_loader,
            num_samples=hessian_samples,
            hvp_batches_per_sample=hessian_hvp_batches
        )


    else:
        raise ValueError(f"Unknown importance method: {importance_method}")
    
    # =======================================================================

    # 1. 随机选择一个要遗忘的学生ID来进行可视化
    forget_df = pd.read_csv(os.path.join(params['data_dir'], 'test_forget.csv'))
    student_to_visualize = int(forget_df['user_id'].unique()[0]) # 简单地选第一个
    print(f"[VISUALIZATION] 将为学生ID: {student_to_visualize} 生成定性分析数据。")

    # 2. 定义保存路径
    importance_method = params.get('importance_method', 'fim_diag')
    debug_filename = f"visualization_{importance_method}.json"
    debug_save_path = os.path.join(params['save_dir'], debug_filename)
    print(f"[VISUALIZATION] 调试数据将保存到: {debug_save_path}")
    print("Performing Selective Synaptic Dampening...")
    # 3. 调用修改后的 perturber.modify_weight
    perturber.modify_weight(
        fim_d, 
        fim_df,
        method_name=importance_method,
        student_id_to_visualize=student_to_visualize,
        debug_save_path=debug_save_path
    )

    print("Performing Selective Synaptic Dampening...")
    perturber.modify_weight(fim_d, fim_df, importance_method)

    # --- 4. 保存 unlearned model (逻辑不变) ---
    unlearned_save_dir = params['save_dir']
    unlearned_exp_dir = get_experiment_dir(unlearned_save_dir, model_name, dataset_name, params=None, seed=params['seed'])
    
    unlearned_ckpt_path = os.path.join(unlearned_exp_dir, 'model.pth')
    torch.save(unlearned_model.state_dict(), unlearned_ckpt_path)
    print(f"Unlearned model saved to: {unlearned_ckpt_path}")
    
    # --- 5. 评估 Unlearned 模型，为 MIA 攻击做准备 (逻辑不变) ---
    print("Evaluating unlearned model for MIA...")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    mia_dataset_dir = os.path.join(script_dir, 'mia_dataset')
    os.makedirs(mia_dataset_dir, exist_ok=True)

    # a) 在遗忘集上评估 -> Pred_Unlearned_F.txt
    pred_path_forget = save_test_predictions(forget_loader, unlearned_model, unlearned_exp_dir, params['device'], save_stat_emb=True)
    target_forget = os.path.join(mia_dataset_dir, 'Pred_Unlearned_F.txt')
    shutil.copyfile(pred_path_forget, target_forget)
    print(f"[INFO] Copied Unlearned Forget predictions to {target_forget}")

    # b) 在非成员评估集上评估 -> Pred_Unlearned_NM_Eval.txt
    nm_eval_csv = os.path.join(data_dir, 'test_nm_eval.csv')
    nm_eval_ds = CDMDataset(nm_eval_csv, question2idx, q_matrix, is_test=True)
    nm_eval_loader = DataLoader(nm_eval_ds, batch_size=params['batch_size'], shuffle=False)
    
    pred_path_nm_eval = save_test_predictions(nm_eval_loader, unlearned_model, unlearned_exp_dir, params['device'],save_stat_emb=True)
    target_nm_eval = os.path.join(mia_dataset_dir, 'Pred_Unlearned_NM_Eval.txt')
    shutil.copyfile(pred_path_nm_eval, target_nm_eval)
    print(f"[INFO] Copied Unlearned NM_Eval predictions to {target_nm_eval}")

    # --- 6. [重要] 评估 Unlearned 模型的通用性能 (Utility) ---
    print("\n--- Evaluating Unlearned Model Utility ---")
    retain_test_csv = os.path.join(data_dir, 'test_expect_nm_forget.csv')
    retain_test_ds = CDMDataset(retain_test_csv, question2idx, q_matrix, is_test=True)
    retain_test_loader = DataLoader(retain_test_ds, batch_size=params['batch_size'], shuffle=False)
    
    # 任何优化器都可以，这里我们用 Adam
    temp_optimizer = torch.optim.Adam(unlearned_model.parameters(), lr=0.001) 
    
    # 将模型和临时优化器都传入 Trainer
    temp_trainer = Trainer(
        model=unlearned_model, 
        optimizer=temp_optimizer, # <--- 传入必需的 optimizer
        device=params['device']
    )
    # ====================================================

    utility_auc = temp_trainer.eval_epoch(retain_test_loader, lambda t, p: auc(t, p))
    utility_acc = temp_trainer.eval_epoch(retain_test_loader, lambda t, p: accuracy(t, p))
    utility_rmse = temp_trainer.eval_epoch(retain_test_loader, lambda t, p: rmse(t, p)) # 同时评估RMSE
    
    print(f"[Utility Check] AUC on Retain Set: {utility_auc:.4f}")
    print(f"[Utility Check] Accuracy on Retain Set: {utility_acc:.4f}")
    print(f"[Utility Check] RMSE on Retain Set: {utility_rmse:.4f}")
#基于gradient_ascent的unlearning策略
def run_gradient_ascent_unlearning(params):
    """
    [最终版] 执行梯度上升 (Negative Gradient) Unlearning 的主流程。
    """
    args = Namespace(**params)
    set_seed(params['seed'])
    
    print("\n" + "-"*20 + " 开始执行梯度上升Unlearning流程 " + "-"*20)

    # --- 1. 加载 M_Original 模型 (完全复用SSD的逻辑) ---
    model_name = params['model_name']
    dataset_name = params['dataset']
    
    original_save_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'model_save', model_name, 'original'
    )
    if not os.path.exists(original_save_dir):
        raise FileNotFoundError(f"Original model base directory not found: {original_save_dir}.")
    
    prefix = f"{model_name}_{dataset_name}_"
    candidate_dirs = sorted([d for d in os.listdir(original_save_dir) if os.path.isdir(os.path.join(original_save_dir, d)) and d.startswith(prefix)])
    
    if not candidate_dirs:
        raise FileNotFoundError(f"Could not find any experiment directory for original model in '{original_save_dir}'.")
    
    original_exp_subdir = candidate_dirs[-1]
    original_ckpt_path = os.path.join(original_save_dir, original_exp_subdir, 'model.pth')
    print(f"Loading original model from: {original_ckpt_path}")
    
    # 创建模型结构
    data_dir = params['data_dir']
    mapping_path = os.path.join(data_dir, 'id_mapping.json')
    q_matrix_path = os.path.join(data_dir, 'q_matrix.csv')
    question2idx = load_question_mapping(mapping_path)
    q_matrix = load_q_matrix(q_matrix_path, None, len(question2idx))
    concept_count = q_matrix.shape[1]
    user_count = params['student_n']
    
    model, _, _ = create_model(args, concept_count, len(question2idx), user_count)
    model.load_state_dict(torch.load(original_ckpt_path, map_location=params['device']))
    model.to(params['device'])
    
    # --- 2. 准备数据加载器 (完全复用SSD的逻辑) ---
    forget_csv = os.path.join(data_dir, 'test_forget.csv')
    forget_ds = CDMDataset(forget_csv, question2idx, q_matrix, is_test=True)
    # 使用shuffle增加梯度上升过程的随机性
    forget_loader = DataLoader(forget_ds, batch_size=params['batch_size'], shuffle=True) 

    nm_eval_csv = os.path.join(data_dir, 'test_nm_eval.csv')
    nm_eval_ds = CDMDataset(nm_eval_csv, question2idx, q_matrix, is_test=True)
    nm_eval_loader = DataLoader(nm_eval_ds, batch_size=params['batch_size'], shuffle=False)

    retain_test_csv = os.path.join(data_dir, 'test_expect_nm_forget.csv')
    retain_test_ds = CDMDataset(retain_test_csv, question2idx, q_matrix, is_test=True)
    retain_test_loader = DataLoader(retain_test_ds, batch_size=params['batch_size'], shuffle=False)
    
    # --- 3. 【核心】执行梯度上升 ---
    unlearned_model = copy.deepcopy(model)
    unlearned_model.train()

    optimizer = torch.optim.Adam(unlearned_model.parameters(), lr=params['ga_lr'])
    criterion = nn.BCEWithLogitsLoss() # 假设您的模型输出logits

    print(f"开始进行 {params['ga_steps']} 步梯度上升 (lr={params['ga_lr']})...")
    for step in range(params['ga_steps']):
        for batch in forget_loader:
            stu_id, exer_id, q_vec, labels = batch
            stu_id, exer_id, q_vec, labels = stu_id.to(params['device']), exer_id.to(params['device']), q_vec.to(params['device']), labels.to(params['device'])
            
            optimizer.zero_grad()
            outputs = unlearned_model(stu_id, exer_id, q_vec)
            if isinstance(outputs, tuple): outputs = outputs[0]

            loss = criterion(outputs.squeeze(), labels.float())
            unlearn_loss = -loss
            
            unlearn_loss.backward()
            optimizer.step()
            
    print("梯度上升完成。")

    # --- 4. 保存并评估 Unlearned 模型 (完全复用SSD的逻辑) ---
    unlearned_model.eval()
    
    # a) 保存模型
    unlearned_save_dir = params['save_dir']
    # 为不同方法的模型创建不同的子目录，避免覆盖
    method_exp_subdir = f"gradient_ascent_lr{params['ga_lr']}_steps{params['ga_steps']}"
    unlearned_exp_dir = get_experiment_dir(os.path.join(unlearned_save_dir, method_exp_subdir), model_name, dataset_name, seed=params['seed'])
    
    unlearned_ckpt_path = os.path.join(unlearned_exp_dir, 'model.pth')
    torch.save(unlearned_model.state_dict(), unlearned_ckpt_path)
    print(f"Unlearned model (Gradient Ascent) saved to: {unlearned_ckpt_path}")
    
    # b) 为MIA生成预测文件
    print("\nEvaluating unlearned model for MIA...")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    mia_dataset_dir = os.path.join(script_dir, 'mia_dataset')
    os.makedirs(mia_dataset_dir, exist_ok=True)

    pred_path_forget = save_test_predictions(forget_loader, unlearned_model, unlearned_exp_dir, params['device'], save_stat_emb=True)
    shutil.copyfile(pred_path_forget, os.path.join(mia_dataset_dir, 'Pred_Unlearned_F.txt'))
    print("[INFO] Copied Unlearned Forget predictions for MIA.")

    pred_path_nm_eval = save_test_predictions(nm_eval_loader, unlearned_model, unlearned_exp_dir, params['device'])
    shutil.copyfile(pred_path_nm_eval, os.path.join(mia_dataset_dir, 'Pred_Unlearned_NM_Eval.txt'))
    print("[INFO] Copied Unlearned NM_Eval predictions for MIA.")

    # c) 评估模型效用 (Utility Check)
    print("\n--- Evaluating Unlearned Model Utility ---")
    temp_optimizer = torch.optim.Adam(unlearned_model.parameters(), lr=0.001)
    temp_trainer = Trainer(model=unlearned_model, optimizer=temp_optimizer, device=params['device'])
    
    utility_auc = temp_trainer.eval_epoch(retain_test_loader, lambda t, p: auc(t, p))
    utility_acc = temp_trainer.eval_epoch(retain_test_loader, lambda t, p: accuracy(t, p))
    utility_rmse = temp_trainer.eval_epoch(retain_test_loader, lambda t, p: rmse(t, p))
    
    print(f"[Utility Check] AUC on Retain Set: {utility_auc:.4f}")
    print(f"[Utility Check] Accuracy on Retain Set: {utility_acc:.4f}")
    print(f"[Utility Check] RMSE on Retain Set: {utility_rmse:.4f}")

#基于nosie relabel的unlearning策略
# wandb_train_test.py (添加这个新函数)

def run_relabel_unlearning(params):
    """
    [最终版] 执行随机标签翻转 + 微调的Unlearning流程。
    """
    args = Namespace(**params)
    set_seed(params['seed'])
    
    print("\n" + "-"*20 + " 开始执行标签翻转Unlearning流程 " + "-"*20)

    # --- 1. 加载 M_Original 模型 (复用SSD逻辑) ---
    model_name = params['model_name']
    dataset_name = params['dataset']
    device = params['device']
    data_dir = params['data_dir']

    original_save_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'model_save', model_name, 'original'
    )
    # (此处省略查找和加载模型的详细代码，假设与run_ssd_unlearning完全相同)
    # ...
    # 找到 original_ckpt_path
    prefix = f"{model_name}_{dataset_name}_"
    candidate_dirs = sorted([d for d in os.listdir(original_save_dir) if os.path.isdir(os.path.join(original_save_dir, d)) and d.startswith(prefix)])
    original_exp_subdir = candidate_dirs[-1]
    original_ckpt_path = os.path.join(original_save_dir, original_exp_subdir, 'model.pth')
    
    # 创建模型结构
    mapping_path = os.path.join(data_dir, 'id_mapping.json')
    question2idx = load_question_mapping(mapping_path)
    q_matrix_path = os.path.join(data_dir, 'q_matrix.csv')
    q_matrix = load_q_matrix(q_matrix_path, None, len(question2idx))
    concept_count = q_matrix.shape[1]
    user_count = params['student_n']
    
    model, _, _ = create_model(args, concept_count, len(question2idx), user_count)
    model.load_state_dict(torch.load(original_ckpt_path, map_location=device))
    model.to(device)
    print(f"加载原始模型: {original_ckpt_path}")

    # --- 2. 构造混淆数据集 ---
    print("[INFO] 正在构造标签翻转的混淆数据集...")
    train_original_csv = os.path.join(data_dir, 'train_valid_original.csv')
    train_df = pd.read_csv(train_original_csv)
    
    forget_csv = os.path.join(data_dir, 'test_forget.csv')
    forget_df = pd.read_csv(forget_csv)
    forget_user_ids = set(forget_df['user_id'].unique())
    
    obfuscated_df = train_df.copy()
    forget_indices = obfuscated_df['user_id'].isin(forget_user_ids)
    obfuscated_df.loc[forget_indices, 'correct'] = 1 - obfuscated_df.loc[forget_indices, 'correct']
    print(f"已翻转 {forget_indices.sum()} 条属于遗忘用户的记录标签。")
    
    obfuscated_ds = CDMDataset(obfuscated_df, question2idx, q_matrix, is_test=False, df_provided=True)
    obfuscated_loader = DataLoader(obfuscated_ds, batch_size=params['batch_size'], shuffle=True)

    # --- 3. 在混淆数据上微调模型 ---
    unlearned_model = copy.deepcopy(model)
    unlearned_model.train()

    optimizer = torch.optim.Adam(unlearned_model.parameters(), lr=params['relabel_lr'])
    criterion = nn.BCEWithLogitsLoss()

    print(f"开始在混淆数据上微调 {params['relabel_epochs']} 个epoch (lr={params['relabel_lr']})...")
    for epoch in range(params['relabel_epochs']):
        epoch_loss = 0
        for batch in obfuscated_loader:
            stu_id, exer_id, q_vec, labels = batch
            stu_id, exer_id, q_vec, labels = stu_id.to(params['device']), exer_id.to(params['device']), q_vec.to(params['device']), labels.to(params['device'])
            
            optimizer.zero_grad()
            outputs = unlearned_model(stu_id, exer_id, q_vec)
            if isinstance(outputs, tuple): outputs = outputs[0]

            loss = criterion(outputs.squeeze(), labels.float())
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        print(f"  - 微调 Epoch {epoch+1}/{params['relabel_epochs']}, 平均Loss: {epoch_loss/len(obfuscated_loader):.4f}")
        
    unlearned_model.eval()
    
    # a) 保存模型
    unlearned_save_dir = params['save_dir']
    method_exp_subdir = f"relabel_lr{params['relabel_lr']}_epochs{params['relabel_epochs']}"
    unlearned_exp_dir = get_experiment_dir(os.path.join(unlearned_save_dir, method_exp_subdir), model_name, dataset_name, seed=params['seed'])
    
    unlearned_ckpt_path = os.path.join(unlearned_exp_dir, 'model.pth')
    torch.save(unlearned_model.state_dict(), unlearned_ckpt_path)
    print(f"Unlearned model (Relabel) saved to: {unlearned_ckpt_path}")
    
    # b) 为MIA生成预测文件 (复用SSD/GA的逻辑)
    print("\nEvaluating unlearned model for MIA...")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    mia_dataset_dir = os.path.join(script_dir, 'mia_dataset')
    os.makedirs(mia_dataset_dir, exist_ok=True)

    # 需要 forget_loader 和 nm_eval_loader
    forget_ds = CDMDataset(forget_csv, question2idx, q_matrix, is_test=True)
    forget_loader = DataLoader(forget_ds, batch_size=params['batch_size'])
    
    nm_eval_csv = os.path.join(data_dir, 'test_nm_eval.csv')
    nm_eval_ds = CDMDataset(nm_eval_csv, question2idx, q_matrix, is_test=True)
    nm_eval_loader = DataLoader(nm_eval_ds, batch_size=params['batch_size'])

    # 保存 Forget Set 的预测
    pred_path_forget = save_test_predictions(forget_loader, unlearned_model, unlearned_exp_dir, device, save_stat_emb=True)
    shutil.copyfile(pred_path_forget, os.path.join(mia_dataset_dir, 'Pred_Unlearned_F.txt'))
    print("[INFO] Copied Unlearned Forget predictions for MIA.")

    # 保存 NM-Eval Set 的预测
    pred_path_nm_eval = save_test_predictions(nm_eval_loader, unlearned_model, unlearned_exp_dir, device, save_stat_emb=True)
    shutil.copyfile(pred_path_nm_eval, os.path.join(mia_dataset_dir, 'Pred_Unlearned_NM_Eval.txt'))
    print("[INFO] Copied Unlearned NM_Eval predictions for MIA.")

    # c) 评估模型效用 (Utility Check)
    print("\n--- Evaluating Unlearned Model Utility ---")
    retain_test_csv = os.path.join(data_dir, 'test_expect_nm_forget.csv')
    retain_test_ds = CDMDataset(retain_test_csv, question2idx, q_matrix, is_test=True)
    retain_test_loader = DataLoader(retain_test_ds, batch_size=params['batch_size'])
    
    temp_optimizer = torch.optim.Adam(unlearned_model.parameters(), lr=0.001)
    temp_trainer = Trainer(model=unlearned_model, optimizer=temp_optimizer, device=device)
    
    utility_auc = temp_trainer.eval_epoch(retain_test_loader, lambda t, p: auc(t, p))
    utility_acc = temp_trainer.eval_epoch(retain_test_loader, lambda t, p: accuracy(t, p))
    utility_rmse = temp_trainer.eval_epoch(retain_test_loader, lambda t, p: rmse(t, p))
    
    print(f"[Utility Check] AUC on Retain Set: {utility_auc:.4f}")
    print(f"[Utility Check] Accuracy on Retain Set: {utility_acc:.4f}")
    print(f"[Utility Check] RMSE on Retain Set: {utility_rmse:.4f}")
def main(params):
    # ==================== [新增 Unlearn 模式判断] ====================
    if params.get('mode') == 'unlearn':
        # 如果是 unlearn 模式，直接调用 unlearning 函数并结束
        process_common_args(params, params.get('model_name', None)) # 仅用于填充路径
        importance_method = params.get('importance_method', 'fim_diag')
        if importance_method == 'fim_diag' or importance_method == 'layer_wise' or importance_method == 'hessian_diag':
            # 处理所有ssd相关方法，如'ssd_fim_diag', 'ssd_layer_wise'
            run_ssd_unlearning(params)
        elif importance_method == 'gradient_ascent':
            run_gradient_ascent_unlearning(params)
        elif importance_method == 'relabel':
            run_relabel_unlearning(params)
        return
    # ================================================================
    params = process_common_args(params, params.get('model_name', None))

    wandb = None
    if params.get('use_wandb', 0) == 1:
        wandb = init_wandb_run(params)

    args = Namespace(**params)
    set_seed(params['seed'])

    data_dir = params['data_dir']
    base_dir = params['base_dir']
    mapping_path = os.path.join(data_dir, 'id_mapping.json')
    q_matrix_path = os.path.join(data_dir, 'q_matrix.csv')
    if params.get('enable_unlearning') == 1:

        print("[Unlearning] 正在划分用户数据集...")
        split_users_and_generate_datasets(
            dataset_name=params['dataset'],
            ratio=params.get('unlearn_ratio', 0.1),
            seed=params.get('unlearn_split_seed', 42)
        )

        mode = params['mode']
        # ------- 设置训练集 -------
        if mode == "original":
            train_valid_csv = os.path.join(data_dir, 'train_valid_original.csv')
            # print("save_dir:", params['save_dir'])
        elif mode == "retrain":
            train_valid_csv = os.path.join(data_dir, 'train_valid_retrain.csv')
            # print("save_dir:", params['save_dir'])
        elif mode == "unlearn":
            print("[Unlearning] 进入 Unlearn 模式...")
            pass
        else:
            raise ValueError(f"[Unlearning] 未知的 mode: {mode}")

        # ------- 设置测试集 -------
        # 在训练流程中，仅需测试一次，用于保存 test_predictions.txt
        if mode == "original":
            # 原始模型在 test_expect_nm_forget.csv 上测试
            test_csv = os.path.join(data_dir, 'test_expect_nm_forget.csv')
        elif mode == "retrain":
            # 重训练模型在 test_forget.csv 上测试
            test_csv = os.path.join(data_dir, 'test_forget.csv')
        elif mode == "unlearn":
            pass
        else:
            raise ValueError(f"[Unlearning] 未知的 mode: {mode}")

    else:
        # 非 unlearning 情况下，使用标准 train/test 划分
        train_valid_csv = os.path.join(data_dir, 'train_valid.csv')
        test_csv = os.path.join(data_dir, 'test.csv')

    # train_valid_csv = os.path.join(data_dir, 'train_valid.csv')
    # test_csv = os.path.join(data_dir, 'test.csv')
#--------------------------Pred_Origin_M------------------------------------
    # train_valid_csv = os.path.join(data_dir, 'train_valid_original.csv')
    # test_csv = os.path.join(data_dir, 'test_expect_nm_forget.csv')
#--------------------------Pred_Origin_NM_Train------------------------------------
    # train_valid_csv = os.path.join(data_dir, 'train_valid_original.csv')
    # test_csv = os.path.join(data_dir, 'test_nm_train.csv')
#--------------------------Pred_Origin_F------------------------------------
    # train_valid_csv = os.path.join(data_dir, 'train_valid_original.csv')
    # test_csv = os.path.join(data_dir, 'test_forget.csv')
#--------------------------Pred_Origin_NM_Eval------------------------------------
    # train_valid_csv = os.path.join(data_dir, 'train_valid_original.csv')
    # test_csv = os.path.join(data_dir, 'test_nm_eval.csv')
#--------------------------Pred_Retrain_F------------------------------------
    # train_valid_csv = os.path.join(data_dir, 'train_valid_retrain.csv')
    # test_csv = os.path.join(data_dir, 'test_forget.csv')
#--------------------------Pred_Retrain_NM_Eval------------------------------------
    # train_valid_csv = os.path.join(data_dir, 'train_valid_retrain.csv')
    # test_csv = os.path.join(data_dir, 'test_nm_eval.csv')

    fold = params['fold']

    question2idx = load_question_mapping(mapping_path)
    q_matrix = load_q_matrix(q_matrix_path, None, num_exercises=len(question2idx), num_concepts=None)
    concept_count = q_matrix.shape[1]

    df_train_valid = pd.read_csv(train_valid_csv)
    # user_count = int(df_train_valid['user_id'].max()) + 1
    user_count = params['student_n']
    init_logger()
    print(f"Training config: model={params['model_name']}, dataset={params['dataset']}, device={params['device']}, fold={fold}")
    if wandb:
        print(f"Wandb tracking: enabled, project={wandb.run.project}, run={wandb.run.name}")

    if params['model_name'] in ['neuralcdm', 'kancd', 'kscd']:
        test_ds_dict = ""
        if params.get("enable_unlearning", 0) == 1:
            mode = params.get("mode", "original")
            if mode == "original":
                test_nm_train_csv = os.path.join(data_dir, 'test_nm_train.csv')
                test_forget_csv = os.path.join(data_dir, 'test_forget.csv')
                test_nm_eval_csv = os.path.join(data_dir, 'test_nm_eval.csv')
                
                train_ds = CDMDataset(train_valid_csv, question2idx, q_matrix, fold_mode='train', fold=fold)
                valid_ds = CDMDataset(train_valid_csv, question2idx, q_matrix, fold_mode='valid', fold=fold)
                test_ds = CDMDataset(test_csv, question2idx, q_matrix, is_test=True)
                test_ds_dict = {
                    'nm_train': CDMDataset(test_nm_train_csv, question2idx, q_matrix, is_test=True),
                    'forget': CDMDataset(test_forget_csv, question2idx, q_matrix, is_test=True),
                    'nm_eval': CDMDataset(test_nm_eval_csv, question2idx, q_matrix, is_test=True)
                }
            elif mode == "retrain":
                test_retrain_nm_eval_csv = os.path.join(data_dir, 'test_nm_eval.csv')  # 路径相同但语义不同
                train_ds = CDMDataset(train_valid_csv, question2idx, q_matrix, fold_mode='train', fold=fold)
                valid_ds = CDMDataset(train_valid_csv, question2idx, q_matrix, fold_mode='valid', fold=fold)
                test_ds = CDMDataset(test_csv, question2idx, q_matrix, is_test=True)
                test_ds_dict = {
                    'nm_eval': CDMDataset(test_retrain_nm_eval_csv, question2idx, q_matrix, is_test=True)
                }
            elif mode == "unlearn":
                pass
            else:
                raise ValueError(f"Unsupported unlearning mode: {mode}")
        else:
        # 非 unlearning 模式
            train_ds = CDMDataset(train_valid_csv, question2idx, q_matrix, fold_mode='train', fold=fold)
            valid_ds = CDMDataset(train_valid_csv, question2idx, q_matrix, fold_mode='valid', fold=fold)
            test_ds = CDMDataset(test_csv, question2idx, q_matrix, is_test=True)
    else:
        print(f"警告: 未实现模型 {params['model_name']} 的数据集处理，使用默认CDMDataset")
        train_ds = CDMDataset(train_valid_csv, question2idx, q_matrix, fold_mode='train', fold=fold)
        valid_ds = CDMDataset(train_valid_csv, question2idx, q_matrix, fold_mode='valid', fold=fold)
        test_ds = CDMDataset(test_csv, question2idx, q_matrix, is_test=True)

    train_loader = DataLoader(train_ds, batch_size=params['batch_size'], shuffle=True)
    valid_loader = DataLoader(valid_ds, batch_size=params['batch_size'])
    # 原始 test_loader（用于普通流程或 enable_unlearning==0）
    if isinstance(test_ds_dict, dict):
    # 下面这些是 unlearning 模式下的 test_loader 扩展
        test_loader = DataLoader(test_ds, batch_size=params['batch_size'])  # main test_loader 暂不定义，避免歧义

    # enable_unlearning == 1 且 mode == 'original'
        if params.get("enable_unlearning", 0) == 1 and params.get("mode", "") == "original":
            test_loader_origin_nm_train = DataLoader(test_ds_dict['nm_train'], batch_size=params['batch_size'])
            test_loader_origin_forget = DataLoader(test_ds_dict['forget'], batch_size=params['batch_size'])
            test_loader_origin_nm_eval = DataLoader(test_ds_dict['nm_eval'], batch_size=params['batch_size'])

    # enable_unlearning == 1 且 mode == 'retrain'
        elif params.get("enable_unlearning", 0) == 1 and params.get("mode", "") == "retrain":
            test_loader_retrain_nm_eval = DataLoader(test_ds_dict['nm_eval'], batch_size=params['batch_size'])
        # enable_unlearning == 1 且 mode == 'unlearn'
        elif params.get("enable_unlearning", 0) == 1 and params.get("mode", "") == "unlearning":
            pass

    else:
    # 非 unlearning 情况下
        test_loader = DataLoader(test_ds, batch_size=params['batch_size'])

    model, model_params, optimizer = create_model(
        args, 
        concept_count, 
        len(question2idx), 
        user_count
    )
    
    if wandb:
        from wandb_utils import collect_hyperparams
        hyperparams = collect_hyperparams(params, model_params)
        wandb.config.update(hyperparams)
        print(f"record hyperparams to wandb: {', '.join(hyperparams.keys())}")

    if params['model_name'] == 'disengcd':
        # DisenGCD模型不使用scheduler
        scheduler = None
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', patience=3, factor=0.5)

    early_stop = EarlyStopping(patience=5, mode='max')

    model_name = params['model_name']
    dataset_name = params['dataset']
    save_dir = params['save_dir']
    os.makedirs(save_dir, exist_ok=True)

    # 创建实验目录并保存配置
    exp_dir = get_experiment_dir(
        save_dir,
        model_name,
        dataset_name,
        params=model_params,
        seed=params['seed']
    )
    save_experiment_config(exp_dir, model_name, dataset_name, model_params)
    
    # 设置模型保存路径
    ckpt_path = os.path.join(exp_dir, 'model.pth')
    print(f"Model save to: {ckpt_path}")
    
    # 判断是否为DisenGCD模型
    if params['model_name'] == 'disengcd':
        # 使用专门为DisenGCD设计的训练器
        from pycd.train.trainer import Trainer4DisenGCD
        trainer = WandbTrainer(
            model=model,
            optimizer=optimizer,  # 这里传入的是优化器列表
            scheduler=None,       # DisenGCD模型不使用scheduler
            device=params['device'],
            early_stop=early_stop,
            ckpt_path=ckpt_path,
            wandb_instance=wandb,
            trainer_class=Trainer4DisenGCD  # 使用专门的训练器类
        )
    else:
        # 其他模型使用普通的Trainer
        trainer = WandbTrainer(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            device=params['device'],
            early_stop=early_stop,
            ckpt_path=ckpt_path,
            wandb_instance=wandb
        )

    best_valid_auc, best_epoch = trainer.fit(
        train_loader,
        valid_loader,
        metrics_fn=lambda t, p: auc(t, p),
        epochs=params['epochs']
    )

    # 确保模型文件被保存
    if not os.path.exists(ckpt_path):
        # print(f"Warning: Model file not found at {ckpt_path}, saving current model...")
        torch.save(model.state_dict(), ckpt_path)
        print(f"Model saved to: {ckpt_path}")

    print(f"Evaluating fold {fold} on test set...")
    test_auc = trainer.eval_epoch(test_loader, lambda t, p: auc(t, p))
    test_acc = trainer.eval_epoch(test_loader, lambda t, p: accuracy(t, p))
    test_rmse = trainer.eval_epoch(test_loader, lambda t, p: rmse(t, p))

    print(f"Fold {fold} Test AUC: {test_auc:.4f}, Test Accuracy: {test_acc:.4f}, Test RMSE: {test_rmse:.4f}")

    # 保存测试集预测结果
    script_dir = os.path.dirname(os.path.abspath(__file__))
    predictions_path = save_test_predictions(test_loader, model, exp_dir, params['device'],save_stat_emb=True)
    # #unlearning测试文件复制
    # mode = params.get('mode', 'original')
    # if mode == 'original':
    #     target_path = os.path.join(script_dir, 'mia_dataset', 'Pred_Origin_M.txt')
    # elif mode == 'retrain':
    #     target_path = os.path.join(script_dir, 'mia_dataset', 'Pred_Retrain_F.txt')
    # else:
    #     target_path = None
    # if target_path:
    #     os.makedirs(os.path.dirname(target_path), exist_ok=True)
    #     shutil.copyfile(predictions_path, target_path)
    #     print(f"[INFO] Copied predictions to {target_path}")

    # if params.get('enable_unlearning') == 1:
    #     if mode == 'original':
    #         # 1. NM-Train
    #         sub_dir_nm_train = os.path.join(save_dir, 'pred_origin_nm_train')
    #         os.makedirs(sub_dir_nm_train, exist_ok=True)
    #         pred_path_nm_train = save_test_predictions(test_loader_origin_nm_train, model, sub_dir_nm_train, params['device'],save_stat_emb=True)
    #         target_nm_train = os.path.join(script_dir, 'mia_dataset', 'Pred_Origin_NM_Train.txt')
    #         shutil.copyfile(pred_path_nm_train, target_nm_train)
    #         print(f"[INFO] Copied NM_Train predictions to {target_nm_train}")
    #         # 2. Forget
    #         sub_dir_forget = os.path.join(save_dir, 'pred_origin_forget')
    #         os.makedirs(sub_dir_forget, exist_ok=True)
    #         pred_path_forget = save_test_predictions(test_loader_origin_forget, model, sub_dir_forget, params['device'],save_stat_emb=True)
    #         target_forget = os.path.join(script_dir, 'mia_dataset', 'Pred_Origin_F.txt')
    #         shutil.copyfile(pred_path_forget, target_forget)
    #         print(f"[INFO] Copied Forget predictions to {target_forget}")
    #         # 3. NM-Eval
    #         sub_dir_nm_eval = os.path.join(save_dir, 'pred_origin_nm_eval')
    #         os.makedirs(sub_dir_nm_eval, exist_ok=True)
    #         pred_path_nm_eval = save_test_predictions(test_loader_origin_nm_eval, model, sub_dir_nm_eval, params['device'])
    #         target_nm_eval = os.path.join(script_dir, 'mia_dataset', 'Pred_Origin_NM_Eval.txt')
    #         shutil.copyfile(pred_path_nm_eval, target_nm_eval)
    #         print(f"[INFO] Copied NM_Eval predictions to {target_nm_eval}")
    #     elif mode == 'retrain':
    #         # 4. Retrain NM-Eval
    #         sub_dir_retrain_nm_eval = os.path.join(save_dir, 'pred_retrain_nm_eval')
    #         os.makedirs(sub_dir_retrain_nm_eval, exist_ok=True)
    #         pred_path_retrain_nm_eval = save_test_predictions(test_loader_retrain_nm_eval, model, sub_dir_retrain_nm_eval, params['device'],save_stat_emb=True)
    #         target_retrain_nm_eval = os.path.join(script_dir, 'mia_dataset', 'Pred_Retrain_NM_Eval.txt')
    #         shutil.copyfile(pred_path_retrain_nm_eval, target_retrain_nm_eval)
    #         print(f"[INFO] Copied Retrain NM_Eval predictions to {target_retrain_nm_eval}")
    # ==================== [最终版] MIA数据文件生成与复制 ====================
    print("\n" + "-"*20 + " 为MIA攻击生成预测文件 " + "-"*20)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    mia_dataset_dir = os.path.join(script_dir, 'mia_dataset')
    os.makedirs(mia_dataset_dir, exist_ok=True)

    # --- Step 1: 为MIA的主测试文件生成数据 (例如 Pred_Origin_M.txt) ---
    # 这个 test_loader 是在 main 函数前面定义的，根据 mode 不同而不同
    
    # a) 生成不带状态的基线文件
    base_pred_path = save_test_predictions(test_loader, model, exp_dir, params['device'], save_stat_emb=False)
    # b) 生成带状态的灰盒文件
    adv_pred_path = save_test_predictions(test_loader, model, exp_dir, params['device'], save_stat_emb=True)

    # 根据当前模式确定目标文件名
    mode = params.get('mode', 'original')
    if mode == 'original':
        base_target_filename = 'Pred_Origin_M.txt'
        adv_target_filename = 'Pred_Origin_M_with_states.txt'
    elif mode == 'retrain':
        # 注意：Retrain模型在MIA中通常是用来评估F set和NM_Eval set的
        # 但如果您的逻辑是用它来生成 "Pred_Retrain_M.txt"，也可以
        base_target_filename = 'Pred_Retrain_F.txt' 
        adv_target_filename = 'Pred_Retrain_F_with_states.txt'
    else:
        base_target_filename, adv_target_filename = None, None

    if base_target_filename:
        shutil.copyfile(base_pred_path, os.path.join(mia_dataset_dir, base_target_filename))
        shutil.copyfile(adv_pred_path, os.path.join(mia_dataset_dir, adv_target_filename))
        print(f"[INFO] Copied base predictions to {base_target_filename}")
        print(f"[INFO] Copied advanced predictions to {adv_target_filename}")


    # --- Step 2: 为MIA的其他辅助文件生成数据 (如果存在) ---
    if params.get('enable_unlearning') == 1:
        if mode == 'original':
            # 1. NM-Train
            print("[MIA Data Gen] Generating for NM-Train set...")
            sub_dir = os.path.join(save_dir, 'pred_origin_nm_train')
            os.makedirs(sub_dir, exist_ok=True)
            base_path = save_test_predictions(test_loader_origin_nm_train, model, sub_dir, params['device'], save_stat_emb=False)
            adv_path = save_test_predictions(test_loader_origin_nm_train, model, sub_dir, params['device'], save_stat_emb=True)
            shutil.copyfile(base_path, os.path.join(mia_dataset_dir, 'Pred_Origin_NM_Train.txt'))
            shutil.copyfile(adv_path, os.path.join(mia_dataset_dir, 'Pred_Origin_NM_Train_with_states.txt'))

            # 2. Forget
            print("[MIA Data Gen] Generating for Forget set...")
            sub_dir = os.path.join(save_dir, 'pred_origin_forget')
            os.makedirs(sub_dir, exist_ok=True)
            base_path = save_test_predictions(test_loader_origin_forget, model, sub_dir, params['device'], save_stat_emb=False)
            adv_path = save_test_predictions(test_loader_origin_forget, model, sub_dir, params['device'], save_stat_emb=True)
            shutil.copyfile(base_path, os.path.join(mia_dataset_dir, 'Pred_Origin_F.txt'))
            shutil.copyfile(adv_path, os.path.join(mia_dataset_dir, 'Pred_Origin_F_with_states.txt'))

            # 3. NM-Eval
            print("[MIA Data Gen] Generating for NM-Eval set...")
            sub_dir = os.path.join(save_dir, 'pred_origin_nm_eval')
            os.makedirs(sub_dir, exist_ok=True)
            base_path = save_test_predictions(test_loader_origin_nm_eval, model, sub_dir, params['device'], save_stat_emb=False)
            adv_path = save_test_predictions(test_loader_origin_nm_eval, model, sub_dir, params['device'], save_stat_emb=True)
            shutil.copyfile(base_path, os.path.join(mia_dataset_dir, 'Pred_Origin_NM_Eval.txt'))
            shutil.copyfile(adv_path, os.path.join(mia_dataset_dir, 'Pred_Origin_NM_Eval_with_states.txt'))
        
        elif mode == 'retrain':
            # 4. Retrain NM-Eval
            print("[MIA Data Gen] Generating for Retrain NM-Eval set...")
            sub_dir = os.path.join(save_dir, 'pred_retrain_nm_eval')
            os.makedirs(sub_dir, exist_ok=True)
            base_path = save_test_predictions(test_loader_retrain_nm_eval, model, sub_dir, params['device'], save_stat_emb=False)
            adv_path = save_test_predictions(test_loader_retrain_nm_eval, model, sub_dir, params['device'], save_stat_emb=True)
            shutil.copyfile(base_path, os.path.join(mia_dataset_dir, 'Pred_Retrain_NM_Eval.txt'))
            shutil.copyfile(adv_path, os.path.join(mia_dataset_dir, 'Pred_Retrain_NM_Eval_with_states.txt'))
    
    final_results = {
        'fold': fold,
        'test_auc': test_auc,
        'test_acc': test_acc,
        'test_rmse': test_rmse,
        'best_valid_auc': best_valid_auc,
        'best_epoch': best_epoch,
        'model_params': model_params
    }

    if wandb:
        # 训练结束后，确保模型文件仍然存在
        if not os.path.exists(ckpt_path):
            # 重新保存模型
            torch.save(model.state_dict(), ckpt_path)
            print(f"Model saved to: {ckpt_path}")
            
        if os.path.exists(ckpt_path):
            file_size = os.path.getsize(ckpt_path)
            print(f"model file size: {file_size} bytes, save success")
        else:
            print(f"error: cannot save model file")
                
        # 然后上传
        log_metrics(wandb, {
            'test_auc': test_auc,
            'test_acc': test_acc,
            'test_rmse': test_rmse,
            'ckpt_path': ckpt_path
        })
        # log_model(wandb, ckpt_path, aliases=["best"])

    # 清理实验目录，只保留必要文件
    cleanup_experiment_dir(exp_dir)

    if wandb:
        finish_run(wandb)

    # if params['model_name'] == 'rcd':
    #     print("开始可视化")
        

    #     device = params['device']
    #     # index tensors
    #     k_index = torch.LongTensor(list(range(model.knowledge_dim))).to(device)
    #     exer_index = torch.LongTensor(list(range(model.exer_n))).to(device)
    #     stu_index = torch.LongTensor(list(range(model.emb_num))).to(device)

    #     # 传播前
    #     kc_emb_pre = model.knowledge_emb(k_index).detach().cpu().numpy()
    #     exer_emb_pre = model.exercise_emb(exer_index).detach().cpu().numpy()
    #     # 传播后
    #     kn_emb = model.knowledge_emb(k_index)
    #     exer_emb = model.exercise_emb(exer_index)
    #     all_stu_emb = model.student_emb(stu_index)
    #     kn_emb1, exer_emb1, all_stu_emb1 = model.FusionLayer1(kn_emb, exer_emb, all_stu_emb)
    #     kn_emb2, exer_emb2, all_stu_emb2 = model.FusionLayer2(kn_emb1, exer_emb1, all_stu_emb1)
    #     kc_emb_post = kn_emb2.detach().cpu().numpy()
    #     exer_emb_post = exer_emb2.detach().cpu().numpy()

    #     # 可视化函数
    #     def plot_and_save_tsne(X, title, fname):
    #         n_samples = X.shape[0]
    #         # perplexity 最大值建议为 n_samples//3 或 n_samples-1，且≥2
    #         perplexity = min(30, max(2, (n_samples - 1) // 3))
    #         tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
    #         X_2d = tsne.fit_transform(X)
    #         plt.figure(figsize=(6,6))
    #         plt.scatter(X_2d[:,0], X_2d[:,1], s=40, alpha=0.7)
    #         plt.title(title)
    #         plt.tight_layout()
    #         save_path = os.path.join(GRAPH_VS_DIR, fname)
    #         plt.savefig(save_path)
    #         plt.close()
    #         print(f"Saved visualization: {save_path}")

    #     # 知识点传播前/后
    #     plot_and_save_tsne(kc_emb_pre, f"{params['dataset']} KC Embedding (Before Prop)", f"{params['dataset']}_kc_before.png")
    #     plot_and_save_tsne(kc_emb_post, f"{params['dataset']} KC Embedding (After Prop)", f"{params['dataset']}_kc_after.png")
    #     # 题目传播前/后
    #     plot_and_save_tsne(exer_emb_pre, f"{params['dataset']} Exer Embedding (Before Prop)", f"{params['dataset']}_exer_before.png")
    #     plot_and_save_tsne(exer_emb_post, f"{params['dataset']} Exer Embedding (After Prop)", f"{params['dataset']}_exer_after.png")
    #     print("可视化完成！")

    # if params["model_name"] == "rcd":
    #     analyze_gnn_gradients(model, save_path=os.path.join(GRAPH_VS_DIR, f"{params['dataset']}_gnn_grad_stats.json"))
    # if params['model_name'] == 'rcd':
    #     import numpy as np

    #     model.eval()
    #     device = params['device']
    #     dataset = params['dataset']

    #     # 索引定义
    #     k_index = model.k_index
    #     exer_index = model.exer_index
    #     stu_index = model.stu_index

    #     kn_emb = model.knowledge_emb(k_index).to(device)
    #     exer_emb = model.exercise_emb(exer_index).to(device)
    #     stu_emb = model.student_emb(stu_index).to(device)

    #     layer_info = [
    #         ('directed_gat', model.FusionLayer1.directed_gat, kn_emb),
    #         ('undirected_gat', model.FusionLayer1.undirected_gat, kn_emb),
    #         ('k_from_e', model.FusionLayer1.k_from_e, torch.cat([exer_emb, kn_emb], dim=0)),
    #         ('e_from_k', model.FusionLayer1.e_from_k, torch.cat([exer_emb, kn_emb], dim=0)),
    #         ('u_from_e', model.FusionLayer1.u_from_e, torch.cat([exer_emb, stu_emb], dim=0)),
    #         ('e_from_u', model.FusionLayer1.e_from_u, torch.cat([exer_emb, stu_emb], dim=0)),
    #     ]

    #     results = {}
    #     with torch.no_grad():
    #         for name, layer, features in layer_info:
    #             _, attn_scores = layer(features, return_attention=True)
    #             if hasattr(attn_scores, "detach"):
    #                 attn_scores = attn_scores.detach().cpu().numpy().flatten()
    #             else:
    #                 attn_scores = np.array(attn_scores).flatten()
    #             attn_scores = np.clip(attn_scores, 1e-8, 1)
    #             attn_scores = attn_scores / attn_scores.sum()
    #             results[name] = {
    #                 "mean": float(attn_scores.mean()),
    #                 "std": float(attn_scores.std()),
    #                 "min": float(attn_scores.min()),
    #                 "max": float(attn_scores.max()),
    #                 "entropy": float(entropy(attn_scores)),
    #             }
    #             # 可视化
    #             plt.figure()
    #             plt.hist(attn_scores, bins=50, alpha=0.7)
    #             plt.title(f"Attention Distribution ({name})")
    #             plt.xlabel("Attention Weight")
    #             plt.ylabel("Frequency")
    #             plt.tight_layout()
    #             plt.savefig(os.path.join(GRAPH_VS_DIR, f"{dataset}_attn_hist_{name}.png"))
    #             plt.close()
    #     # 保存统计结果
    #     with open(os.path.join(GRAPH_VS_DIR, f"{dataset}_attn_stats.json"), "w") as f:
    #         json.dump(results, f, indent=2)
    #     print(f"Attention统计和可视化已保存到 {GRAPH_VS_DIR}")
    return final_results

def standardization(wandb, exp_dir, model_params, params, auc_, accuracy_, ckpt_path, best_metric, best_epoch, rmse_=None, f1_=None, doa_=None):
    # 对train和eval难以实现的，在model.py实现训练流程，返回结果，通过这个函数格式化对齐
    # 加入wandb
    fold = params['fold']
    if wandb:
        from wandb_utils import collect_hyperparams
        hyperparams = collect_hyperparams(params, model_params)
        wandb.config.update(hyperparams)
        print(f"记录超参数到wandb: {', '.join(hyperparams.keys())}")

    # 测试集评估
    print(f"Evaluating fold {fold} on test set...")

    if params['model_name'] =='scd':
        print(f"Fold {fold} Test AUC: {auc_:.4f}, Test Accuracy: {accuracy_:.4f}, Test F1: {f1_:.4f}")

    if params['model_name'] =='icdm':
        print(f"Fold {fold} Test AUC: {auc_:.4f}, Test Accuracy: {accuracy_:.4f}, Test RMSE: {rmse_:.4f}, Test F1: {f1_:.4f}, Test Doa: {doa_:.4f}")
    
    # 保存实验结果
    results = {
        'fold': fold,
        'test_auc': auc_,
        'test_acc': accuracy_,
        'test_rmse': rmse_,
        'test_f1': f1_,
        'test_doa': doa_,
        'best_valid_auc': best_metric,
        'best_epoch': best_epoch,
        'model_params': model_params
    }

    if wandb:
        # 训练结束后，确保模型文件仍然存在
        if not os.path.exists(ckpt_path):
            print(f"error: cannot save model file") #保存失败
            return None
        else:
            file_size = os.path.getsize(ckpt_path)
            print(f"model file size: {file_size} bytes, save success")
            
        log_metrics(wandb, {
            'test_auc': auc_,
            'test_acc': accuracy_,
            'test_rmse': rmse_,
            'test_f1': f1_,
            'test_doa': doa_,
            'ckpt_path': ckpt_path
        })
        # log_model(wandb, ckpt_path, aliases=["best"]) 不需要上传模型文件

    # 清理实验目录，只保留必要文件
    cleanup_experiment_dir(exp_dir)
    
    if wandb:
        finish_run(wandb)

    return results