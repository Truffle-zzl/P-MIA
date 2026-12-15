"""
This file is used for the Selective Synaptic Dampening method
Strategy files use the methods from here
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, dataset
from torch.autograd import Variable
import numpy as np
# import torchvision
# from torchvision import datasets, models, transforms
import matplotlib.pyplot as plt
import torch.optim as optim
import time
import copy
import os
import pdb
import math
import shutil
import json
from torch.utils.data import DataLoader
# import wandb
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
from typing import Dict, List
import scipy.sparse.linalg as sp_linalg

###############################################
# Clean implementation
###############################################


class ParameterPerturber:
    def __init__(
        self,
        model,
        opt,
        device="cuda" if torch.cuda.is_available() else "cpu",
        parameters=None,
    ):
        self.model = model
        self.opt = opt
        self.device = device
        self.alpha = None
        self.xmin = None
        self.debug_info = {}

        print(parameters)
        self.lower_bound = parameters["lower_bound"]
        self.exponent = parameters["exponent"]
        self.magnitude_diff = parameters["magnitude_diff"]  # unused
        self.min_layer = parameters["min_layer"]
        self.max_layer = parameters["max_layer"]
        self.forget_threshold = parameters["forget_threshold"]
        self.dampening_constant = parameters["dampening_constant"]
        self.selection_weighting = parameters["selection_weighting"]

    def get_layer_num(self, layer_name: str) -> int:
        layer_id = layer_name.split(".")[1]
        if layer_id.isnumeric():
            return int(layer_id)
        else:
            return -1

    def zerolike_params_dict(self, model: torch.nn) -> Dict[str, torch.Tensor]:
        """
        Taken from: Avalanche: an End-to-End Library for Continual Learning - https://github.com/ContinualAI/avalanche
        Returns a dict like named_parameters(), with zeroed-out parameter valuse
        Parameters:
        model (torch.nn): model to get param dict from
        Returns:
        dict(str,torch.Tensor): dict of zero-like params
        """
        return dict(
            [
                (k, torch.zeros_like(p, device=p.device))
                for k, p in model.named_parameters()
            ]
        )

    def fulllike_params_dict(
        self, model: torch.nn, fill_value, as_tensor: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Returns a dict like named_parameters(), with parameter values replaced with fill_value

        Parameters:
        model (torch.nn): model to get param dict from
        fill_value: value to fill dict with
        Returns:
        dict(str,torch.Tensor): dict of named_parameters() with filled in values
        """

        def full_like_tensor(fillval, shape: list) -> list:
            """
            recursively builds nd list of shape shape, filled with fillval
            Parameters:
            fillval: value to fill matrix with
            shape: shape of target tensor
            Returns:
            list of shape shape, filled with fillval at each index
            """
            if len(shape) > 1:
                fillval = full_like_tensor(fillval, shape[1:])
            tmp = [fillval for _ in range(shape[0])]
            return tmp

        dictionary = {}

        for n, p in model.named_parameters():
            _p = (
                torch.tensor(full_like_tensor(fill_value, p.shape), device=self.device)
                if as_tensor
                else full_like_tensor(fill_value, p.shape)
            )
            dictionary[n] = _p
        return dictionary

    def subsample_dataset(self, dataset: dataset, sample_perc: float) -> Subset:
        """
        Take a subset of the dataset

        Parameters:
        dataset (dataset): dataset to be subsampled
        sample_perc (float): percentage of dataset to sample. range(0,1)
        Returns:
        Subset (float): requested subset of the dataset
        """
        sample_idxs = np.arange(0, len(dataset), step=int((1 / sample_perc)))
        return Subset(dataset, sample_idxs)

    def split_dataset_by_class(self, dataset: dataset) -> List[Subset]:
        """
        Split dataset into list of subsets
            each idx corresponds to samples from that class

        Parameters:
        dataset (dataset): dataset to be split
        Returns:
        subsets (List[Subset]): list of subsets of the dataset,
            each containing only the samples belonging to that class
        """
        n_classes = len(set([target for _, target in dataset]))
        subset_idxs = [[] for _ in range(n_classes)]
        for idx, (x, y) in enumerate(dataset):
            subset_idxs[y].append(idx)

        return [Subset(dataset, subset_idxs[idx]) for idx in range(n_classes)]

    def calc_importance(self, dataloader: DataLoader) -> Dict[str, torch.Tensor]:
        """
        Adapated from: Avalanche: an End-to-End Library for Continual Learning - https://github.com/ContinualAI/avalanche
        Calculate per-parameter, importance
            returns a dictionary [param_name: list(importance per parameter)]
        Parameters:
        DataLoader (DataLoader): DataLoader to be iterated over
        Returns:
        importances (dict(str, torch.Tensor([]))): named_parameters-like dictionary containing list of importances for each parameter
        """
        criterion = nn.BCELoss()
        importances = self.zerolike_params_dict(self.model)
        self.model.train() # **重要**：需要将模型置于训练模式，才能计算梯度。eval()模式会关闭梯度。
        for batch in tqdm(dataloader, desc="Calculating FIM"):
            stu_id, exer_id, q_vec, labels = batch

            stu_id, exer_id, q_vec, labels = stu_id.to(self.device), exer_id.to(self.device), q_vec.to(self.device), labels.to(self.device)
        
            self.opt.zero_grad()
            outputs = self.model(stu_id, exer_id, q_vec)
            loss = criterion(outputs.float(), labels.float())
            loss.backward()

            for (k1, p), (k2, imp) in zip(
                self.model.named_parameters(), importances.items()
            ):
                if p.grad is not None:
                    imp.data += p.grad.data.clone().pow(2)

        # average over mini batch length
        #平均化
        # 使用数据集总样本数进行平均，更符合FIM的数学定义
        num_samples = len(dataloader.dataset)
        for _, imp in importances.items():
            if num_samples > 0:
                imp.data /= float(num_samples)

        self.model.eval()
        return importances

    def modify_weight(
        self,
        original_importance: List[Dict[str, torch.Tensor]],
        forget_importance: List[Dict[str, torch.Tensor]],
        method_name: str, 
        student_id_to_visualize: int = None,
        debug_save_path: str = None
    ) -> None:
        """
        Perturb weights based on the SSD equations given in the paper
        Parameters:
        original_importance (List[Dict[str, torch.Tensor]]): list of importances for original dataset
        forget_importance (List[Dict[str, torch.Tensor]]): list of importances for forget sample
        threshold (float): value to multiply original imp by to determine memorization.

        Returns:
        None

        """

        with torch.no_grad():
            for (n, p), (oimp_n, oimp), (fimp_n, fimp) in zip(
                self.model.named_parameters(),
                original_importance.items(),
                forget_importance.items(),
            ):
                # Synapse Selection with parameter alpha
                oimp_norm = oimp.mul(self.selection_weighting)
                locations = torch.where(fimp > oimp_norm)

                if student_id_to_visualize is not None and n == 'student_emb.weight':
                    
                    # 1. 提取该学生的重要性分数 (这是一个d维向量)
                    student_importance_vec = fimp[student_id_to_visualize].cpu().numpy()
                    
                    # 2. 计算衰减掩码
                    # 创建一个全零的mask
                    mask = np.zeros_like(student_importance_vec, dtype=int)
                    # locations[0] 是行索引, locations[1] 是列索引
                    # 找到所有行索引等于目标学生ID的项
                    student_locs_mask = (locations[0] == student_id_to_visualize)
                    # 获取这些项对应的列索引
                    dims_to_decay = locations[1][student_locs_mask].cpu().numpy()
                    # 在mask中将这些维度标记为1
                    mask[dims_to_decay] = 1
                    
                    # 3. 将信息存入调试字典
                    # key可以区分是fim_diag还是layer_wise
                    if method_name == 'fim_diag':
                        method_key = "Naive FIM (fim_diag)"
                    elif method_name == 'layer_wise':
                        method_key = "HIF (layer_wise)"
                    else:
                        method_key = method_name # 其他情况直接使用
                    self.debug_info[method_key] = {
                        'importance_scores': student_importance_vec,
                        'decay_mask': mask
                    }
                    print(f"[DEBUG] 已为学生 {student_id_to_visualize} 捕获 {method_key} 的重要性分数。")

                # Synapse Dampening with parameter lambda
                weight = ((oimp.mul(self.dampening_constant)).div(fimp)).pow(
                    self.exponent
                )
                update = weight[locations]
                # Bound by 1 to prevent parameter values to increase.
                min_locs = torch.where(update > self.lower_bound)
                update[min_locs] = self.lower_bound
                p[locations] = p[locations].mul(update)

        # --- 如果指定了保存路径，则将调试信息保存为文件 ---
        if debug_save_path and self.debug_info:
            # 确保目录存在
            os.makedirs(os.path.dirname(debug_save_path), exist_ok=True)
            # 将numpy数组转换为列表以便JSON序列化
            for method, data in self.debug_info.items():
                data['importance_scores'] = data['importance_scores'].tolist()
                data['decay_mask'] = data['decay_mask'].tolist()
                
            with open(debug_save_path, 'w') as f:
                json.dump(self.debug_info, f, indent=2)
            print(f"[DEBUG] 可视化数据已保存到: {debug_save_path}")

    def _get_layer_name(self, param_name: str) -> str:
        """从参数名中提取层名，例如 'student_embed.weight' -> 'student_embed'"""
        return param_name.split('.')[0]
    
    def adjust_importance_with_layer_wisdom(self, importances: Dict[str, torch.Tensor], alpha=0.1) -> Dict[str, torch.Tensor]:
        """
        [IMPROVED STRATEGY] 使用加法混合策略来调整重要性。
        alpha: 层级重要性的权重 (0.0 to 1.0)
        """
        # ... (计算 avg_layer_importances 的部分不变) ...
        layer_importances = {}
        layer_param_counts = {}
        for name, imp in importances.items():
            layer_name = self._get_layer_name(name)
            if layer_name not in layer_importances:
                layer_importances[layer_name] = 0.0
                layer_param_counts[layer_name] = 0
            layer_importances[layer_name] += torch.sum(imp).item()
            layer_param_counts[layer_name] += imp.numel()
        avg_layer_importances = {
            name: total_imp / layer_param_counts[name] if layer_param_counts[name] > 0 else 0
            for name, total_imp in layer_importances.items()
        }
        print("\n[INFO] Average Layer-wise Importances:")
        for name, avg_imp in sorted(avg_layer_importances.items(), key=lambda item: item[1], reverse=True):
            print(f"  - {name:<20}: {avg_imp:.4e}")

        # 【核心修改】使用加法混合策略
        adjusted_importances = self.zerolike_params_dict(self.model)
        for name, imp in importances.items():
            layer_name = self._get_layer_name(name)
            avg_layer_imp_tensor = torch.full_like(imp, avg_layer_importances[layer_name])
            
            # adjusted_imp = (1 - alpha) * param_imp + alpha * layer_imp
            adjusted_importances[name] = (1 - alpha) * imp + alpha * avg_layer_imp_tensor

        return adjusted_importances
    # --- [第一部分] 高效的Hessian-vector Product辅助函数 ---

    # ssd.py -> _hvp 函数 (终极健壮版 v2)

    def _hvp(self, vector, dataloader, num_batches=1):
        """
        [最终健壮版 v2] 高效计算 Hessian-vector product (HVP)。
        通过统一的迭代逻辑解决Tensor尺寸不匹配问题。
        """
        self.model.train()
        criterion = nn.BCEWithLogitsLoss()
        
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        
        param_list = []
        offset = 0
        for p in trainable_params:
            num_params = p.numel()
            param_list.append(vector[offset:offset + num_params].view_as(p))
            offset += num_params

        hvp_accumulator = torch.zeros(offset, device=self.device)
        batches_processed = 0
        data_iterator = iter(dataloader)

        for i in range(num_batches):
            try:
                batch = next(data_iterator)
            except StopIteration:
                if i == 0: raise ValueError("Dataloader is empty.")
                break
                
            self.opt.zero_grad()
            
            # --- 前向传播 ---
            stu_id, exer_id, q_vec, labels = batch
            stu_id, exer_id, q_vec, labels = stu_id.to(self.device), exer_id.to(self.device), q_vec.to(self.device), labels.to(self.device)
            outputs = self.model(stu_id, exer_id, q_vec)
            if isinstance(outputs, tuple): outputs = outputs[0]
            loss = criterion(outputs.squeeze(), labels.float())
            
            # --- 第一次反向传播 ---
            grads = torch.autograd.grad(loss, trainable_params, create_graph=True, allow_unused=True)
            
            # --- 计算点积 ---
            grad_vector_product_summands = [torch.sum(g * p_v) for g, p_v in zip(grads, param_list) if g is not None]
            if not grad_vector_product_summands:
                print(f"[WARNING] 在一个HVP计算批次中，所有参数的梯度都为None。已跳过。")
                continue
            grad_vector_product = torch.sum(torch.stack(grad_vector_product_summands))
            
            # --- 第二次反向传播 ---
            params_with_grad = [p for p, g in zip(trainable_params, grads) if g is not None]
            hvp_partial = torch.autograd.grad(grad_vector_product, params_with_grad, allow_unused=True)
            
            # --- 【核心修正】结果整合 ---
            # 我们不再使用 'in' 检查，而是创建一个从参数到其HVP值的映射（字典）
            # 这在计算上更高效，也更安全
            param_to_hvp = {p: h for p, h in zip(params_with_grad, hvp_partial)}
            
            # 现在遍历所有可训练参数，并从映射中查找HVP值
            offset = 0
            for p in trainable_params:
                num_p_params = p.numel()
                # 使用 .get(p, None) 来安全地获取HVP值，如果不存在则为None
                hvp_val = param_to_hvp.get(p, None)
                
                if hvp_val is not None:
                    # 将计算出的HVP值累加到总的累加器中对应的位置
                    hvp_accumulator[offset : offset + num_p_params] += hvp_val.contiguous().view(-1)
                
                offset += num_p_params
                
            batches_processed += 1
        
        self.opt.zero_grad()
        if batches_processed == 0:
            raise ValueError("未能成功处理任何批次来计算HVP。")
            
        return hvp_accumulator / batches_processed
    
    # --- [第二部分] 基于Hutchinson方法的主函数 ---
    def calc_importance_by_hessian_diag(self, dataloader, num_samples=10, hvp_batches_per_sample=1):
        """
        [HIGH-PERFORMANCE & CONFIGURABLE VERSION]
        使用Hutchinson方法高效计算Hessian矩阵的对角线作为参数重要性。
        
        Args:
            dataloader: 数据加载器。
            num_samples (int): 用于估计的随机向量v的数量。
            hvp_batches_per_sample (int): 每次HVP计算时，用于平均的批次数。
        """
        self.model.train() # 确保模型处于正确的模式
        importances = self.zerolike_params_dict(self.model)
        num_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        print(f"正在使用Hutchinson方法计算Hessian对角线 (samples={num_samples}, hvp_batches={hvp_batches_per_sample})...")

        for i in tqdm(range(num_samples), desc="Hessian Diag Estimation"):
            # 1. 生成 Rademacher 分布的随机向量 v (+1 or -1)
            v = torch.randint_like(torch.empty(num_params), low=0, high=2, device=self.device) * 2 - 1
            v = v.float()
            
            # 2. 调用 _hvp 辅助函数计算 Hessian-vector product (Hv)
            hvp = self._hvp(v, dataloader, num_batches=hvp_batches_per_sample) 
            
            # 3. 累加 diag(H) 的估计值: diag(H) ≈ E[ (Hv) * v ]
            hvp_mul_v = hvp * v
            
            # 将扁平化的结果添加回字典
            offset = 0
            for name, p in self.model.named_parameters():
                if p.requires_grad:
                    num_p_params = p.numel()
                    # 使用 .data 来直接修改tensor内容
                    importances[name].data += hvp_mul_v[offset : offset + num_p_params].view_as(p)
                    offset += num_p_params

        # 4. 求平均并取绝对值，得到最终的重要性分数
        for name in importances:
            importances[name].data = torch.abs(importances[name].data) / num_samples
            
        self.model.eval() # 恢复评估模式
        return importances
# 一个小辅助函数，处理 p.size() 可能返回非tuple的情况
def as_tuple(x):
    if isinstance(x, tuple):
        return x
    elif isinstance(x, list):
        return tuple(x)
    else:
        return (x,)
###############################################