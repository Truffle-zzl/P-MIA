# pycd/models/kancd.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from .base import BaseCDModel

class PosLinear(nn.Linear):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        weight = 2 * F.relu(1 * torch.neg(self.weight)) + self.weight
        return F.linear(input, weight, self.bias)


class KaNCD(BaseCDModel):
    """Knowledge and Neural Cognitive Diagnosis Model"""
    def __init__(self, n_concepts, n_exercises, n_students,
                 emb_dim=20, mf_type='gmf',
                 hidden_dims=(256, 128), dropout=(0.5, 0.5)):
        
        assert mf_type in ['mf', 'gmf', 'ncf1', 'ncf2'], \
        f"mf_type must be one of ['mf', 'gmf', 'ncf1', 'ncf2'], but got {mf_type}"
        
        super().__init__()
        self.n_concepts = n_concepts
        self.n_exercises = n_exercises
        self.n_students = n_students
        self.emb_dim = emb_dim
        self.mf_type = mf_type
        self.prednet_len1, self.prednet_len2 = hidden_dims

        # 嵌入层 - 保持与原始实现相同的命名
        self.student_emb = nn.Embedding(n_students, emb_dim)
        self.exercise_emb = nn.Embedding(n_exercises, emb_dim)
        self.knowledge_emb = nn.Parameter(torch.zeros(n_concepts, emb_dim))
        self.e_discrimination = nn.Embedding(n_exercises, 1)

        # 预测网络 
        self.prednet_full1 = PosLinear(n_concepts, self.prednet_len1)
        self.drop_1 = nn.Dropout(p=dropout[0])
        self.prednet_full2 = PosLinear(self.prednet_len1, self.prednet_len2)
        self.drop_2 = nn.Dropout(p=dropout[1])
        self.prednet_full3 = PosLinear(self.prednet_len2, 1)

        # MF类型特定的层
        if mf_type == 'gmf':
            self.k_diff_full = nn.Linear(emb_dim, 1)
            self.stat_full = nn.Linear(emb_dim, 1)
        elif mf_type == 'ncf1':
            self.k_diff_full = nn.Linear(2 * emb_dim, 1)
            self.stat_full = nn.Linear(2 * emb_dim, 1)
        elif mf_type == 'ncf2':
            self.k_diff_full1 = nn.Linear(2 * emb_dim, emb_dim)
            self.k_diff_full2 = nn.Linear(emb_dim, 1)
            self.stat_full1 = nn.Linear(2 * emb_dim, emb_dim)
            self.stat_full2 = nn.Linear(emb_dim, 1)

        # 参数初始化 - 与原始实现保持一致
        for name, param in self.named_parameters():
            if 'weight' in name:
                nn.init.xavier_normal_(param)
        nn.init.xavier_normal_(self.knowledge_emb)

    def forward(self, stu_id, exer_id, q_vector,return_stat_emb=False):
        # 获取嵌入
        stu_emb = self.student_emb(stu_id)
        exer_emb = self.exercise_emb(exer_id)
        
        # 获取知识状态 (knowledge proficiency)
        batch, dim = stu_emb.size()
        stu_emb_expanded = stu_emb.view(batch, 1, dim).repeat(1, self.n_concepts, 1)
        knowledge_emb_expanded = self.knowledge_emb.repeat(batch, 1).view(batch, self.n_concepts, -1)
        
        if self.mf_type == 'mf':  # simply inner product
            stat_emb = torch.sigmoid((stu_emb_expanded * knowledge_emb_expanded).sum(dim=-1, keepdim=False))
        elif self.mf_type == 'gmf':
            stat_emb = torch.sigmoid(self.stat_full(stu_emb_expanded * knowledge_emb_expanded)).view(batch, -1)
        elif self.mf_type == 'ncf1':
            stat_emb = torch.sigmoid(self.stat_full(torch.cat((stu_emb_expanded, knowledge_emb_expanded), dim=-1))).view(batch, -1)
        elif self.mf_type == 'ncf2':
            stat_emb = torch.sigmoid(self.stat_full1(torch.cat((stu_emb_expanded, knowledge_emb_expanded), dim=-1)))
            stat_emb = torch.sigmoid(self.stat_full2(stat_emb)).view(batch, -1)
            
        # 获取知识难度
        batch, dim = exer_emb.size()
        exer_emb_expanded = exer_emb.view(batch, 1, dim).repeat(1, self.n_concepts, 1)
        
        if self.mf_type == 'mf':
            k_difficulty = torch.sigmoid((exer_emb_expanded * knowledge_emb_expanded).sum(dim=-1, keepdim=False))
        elif self.mf_type == 'gmf':
            k_difficulty = torch.sigmoid(self.k_diff_full(exer_emb_expanded * knowledge_emb_expanded)).view(batch, -1)
        elif self.mf_type == 'ncf1':
            k_difficulty = torch.sigmoid(self.k_diff_full(torch.cat((exer_emb_expanded, knowledge_emb_expanded), dim=-1))).view(batch, -1)
        elif self.mf_type == 'ncf2':
            k_difficulty = torch.sigmoid(self.k_diff_full1(torch.cat((exer_emb_expanded, knowledge_emb_expanded), dim=-1)))
            k_difficulty = torch.sigmoid(self.k_diff_full2(k_difficulty)).view(batch, -1)
            
        # 获取练习区分度
        e_discrimination = torch.sigmoid(self.e_discrimination(exer_id))
        final_stat_emb = stat_emb
        # 预测网络
        input_x = e_discrimination * (stat_emb - k_difficulty) * q_vector                   
        input_x = self.drop_1(torch.tanh(self.prednet_full1(input_x)))
        input_x = self.drop_2(torch.tanh(self.prednet_full2(input_x)))
        output = torch.sigmoid(self.prednet_full3(input_x))

        
        if return_stat_emb:
            return output.view(-1), final_stat_emb
        else:
            return output.view(-1)

#-----------------------------自注意力机制的学生建模----------------------------------------

# class KaNCD(BaseCDModel):
#     """Knowledge and Neural Cognitive Diagnosis Model"""
#     def __init__(self, n_concepts, n_exercises, n_students,
#                  emb_dim=20, mf_type='gmf',
#                  hidden_dims=(256, 128), dropout=(0.5, 0.5)):
        
#         assert mf_type in ['mf', 'gmf', 'ncf1', 'ncf2'], \
#         f"mf_type must be one of ['mf', 'gmf', 'ncf1', 'ncf2'], but got {mf_type}"
        
#         super().__init__()
#         self.n_concepts = n_concepts
#         self.n_exercises = n_exercises
#         self.n_students = n_students
#         self.emb_dim = emb_dim
#         self.mf_type = mf_type
#         self.prednet_len1, self.prednet_len2 = hidden_dims


#         self.alpha = nn.Parameter(torch.tensor(0.1))
#         self.attn_dropout = nn.Dropout(p=0.3)
#         self.exer_attn_dropout = nn.Dropout(p=0.2)      # 或自己设超参数
#         self.beta = nn.Parameter(torch.tensor(0.1))
#         self.gamma = nn.Parameter(torch.tensor(0.1))
#         self.delta = nn.Parameter(torch.tensor(0.1))
#         # 嵌入层 - 保持与原始实现相同的命名
#         self.student_emb = nn.Embedding(n_students, emb_dim)
#         self.exercise_emb = nn.Embedding(n_exercises, emb_dim)
#         self.knowledge_emb = nn.Parameter(torch.zeros(n_concepts, emb_dim))
#         self.e_discrimination = nn.Embedding(n_exercises, 1)

#         # 预测网络 
#         self.prednet_full1 = PosLinear(n_concepts, self.prednet_len1)
#         self.drop_1 = nn.Dropout(p=dropout[0])
#         self.prednet_full2 = PosLinear(self.prednet_len1, self.prednet_len2)
#         self.drop_2 = nn.Dropout(p=dropout[1])
#         self.prednet_full3 = PosLinear(self.prednet_len2, 1)

#         # MF类型特定的层
#         if mf_type == 'gmf':
#             self.k_diff_full = nn.Linear(emb_dim, 1)
#             self.stat_full = nn.Linear(emb_dim, 1)
#         elif mf_type == 'ncf1':
#             self.k_diff_full = nn.Linear(2 * emb_dim, 1)
#             self.stat_full = nn.Linear(2 * emb_dim, 1)
#         elif mf_type == 'ncf2':
#             self.k_diff_full1 = nn.Linear(2 * emb_dim, emb_dim)
#             self.k_diff_full2 = nn.Linear(emb_dim, 1)
#             self.stat_full1 = nn.Linear(2 * emb_dim, emb_dim)
#             self.stat_full2 = nn.Linear(emb_dim, 1)

#         # 参数初始化 - 与原始实现保持一致
#         for name, param in self.named_parameters():
#             if 'weight' in name:
#                 nn.init.xavier_normal_(param)
#         nn.init.xavier_normal_(self.knowledge_emb)

#     def forward(self, stu_id, exer_id, q_vector):
#          # ==== 学生 embedding + attention ====
#         stu_emb = self.student_emb(stu_id)    # [B, D]
#         attn_scores_s = torch.matmul(stu_emb, stu_emb.t()) / (self.emb_dim ** 0.5)  # [B, B]
#         attn_weights_s = F.softmax(attn_scores_s, dim=-1)
#         stu_attn_emb = torch.matmul(attn_weights_s, stu_emb)  # [B, D]
#         stu_attn_emb = self.attn_dropout(stu_attn_emb)
#         alpha = torch.sigmoid(self.alpha)  # [标量，可学习]
#         stu_emb = stu_emb + alpha * stu_attn_emb

#         # ==== 题目 embedding + attention ====
#         exer_emb = self.exercise_emb(exer_id) # [B, D]
#         attn_scores_e = torch.matmul(exer_emb, exer_emb.t()) / (self.emb_dim ** 0.5)  # [B, B]
#         attn_weights_e = F.softmax(attn_scores_e, dim=-1)
#         exer_attn_emb = torch.matmul(attn_weights_e, exer_emb)  # [B, D]
#         exer_attn_emb = self.exer_attn_dropout(exer_attn_emb)
#         beta = torch.sigmoid(self.beta)    # [标量，可学习]
#         exer_emb = exer_emb + beta * exer_attn_emb

#         # === 跨域 attention ===
#         cross_scores = torch.matmul(stu_emb, exer_emb.t()) / (self.emb_dim ** 0.5)  # [B, B]
#         cross_attn = F.softmax(cross_scores, dim=-1)
#         stu_cross_emb = torch.matmul(cross_attn, exer_emb)    # [B, D]
#         gamma = torch.sigmoid(self.gamma)
#         stu_emb = stu_emb + gamma * stu_cross_emb

#         cross_scores_e = torch.matmul(exer_emb, stu_emb.t()) / (self.emb_dim ** 0.5)
#         cross_attn_e = F.softmax(cross_scores_e, dim=-1)
#         exer_cross_emb = torch.matmul(cross_attn_e, stu_emb)  # [B, D]
#         delta = torch.sigmoid(self.delta)
#         exer_emb = exer_emb + delta * exer_cross_emb

#         # ==== 后续与原本一致 ====
#         batch, dim = stu_emb.size()
#         stu_emb_expanded = stu_emb.view(batch, 1, dim).repeat(1, self.n_concepts, 1)
#         knowledge_emb_expanded = self.knowledge_emb.repeat(batch, 1).view(batch, self.n_concepts, -1)

#         if self.mf_type == 'mf':
#             stat_emb = torch.sigmoid((stu_emb_expanded * knowledge_emb_expanded).sum(dim=-1))
#         elif self.mf_type == 'gmf':
#             stat_emb = torch.sigmoid(self.stat_full(stu_emb_expanded * knowledge_emb_expanded)).view(batch, -1)
#         elif self.mf_type == 'ncf1':
#             stat_emb = torch.sigmoid(self.stat_full(torch.cat((stu_emb_expanded, knowledge_emb_expanded), dim=-1))).view(batch, -1)
#         elif self.mf_type == 'ncf2':
#             stat_emb = torch.sigmoid(self.stat_full1(torch.cat((stu_emb_expanded, knowledge_emb_expanded), dim=-1)))
#             stat_emb = torch.sigmoid(self.stat_full2(stat_emb)).view(batch, -1)

#         batch, dim = exer_emb.size()
#         exer_emb_expanded = exer_emb.view(batch, 1, dim).repeat(1, self.n_concepts, 1)
#         if self.mf_type == 'mf':
#             k_difficulty = torch.sigmoid((exer_emb_expanded * knowledge_emb_expanded).sum(dim=-1))
#         elif self.mf_type == 'gmf':
#             k_difficulty = torch.sigmoid(self.k_diff_full(exer_emb_expanded * knowledge_emb_expanded)).view(batch, -1)
#         elif self.mf_type == 'ncf1':
#             k_difficulty = torch.sigmoid(self.k_diff_full(torch.cat((exer_emb_expanded, knowledge_emb_expanded), dim=-1))).view(batch, -1)
#         elif self.mf_type == 'ncf2':
#             k_difficulty = torch.sigmoid(self.k_diff_full1(torch.cat((exer_emb_expanded, knowledge_emb_expanded), dim=-1)))
#             k_difficulty = torch.sigmoid(self.k_diff_full2(k_difficulty)).view(batch, -1)

#         e_discrimination = torch.sigmoid(self.e_discrimination(exer_id))
#         input_x = e_discrimination * (stat_emb - k_difficulty) * q_vector
#         input_x = self.drop_1(torch.tanh(self.prednet_full1(input_x)))
#         input_x = self.drop_2(torch.tanh(self.prednet_full2(input_x)))
#         output = torch.sigmoid(self.prednet_full3(input_x))
#         return output.view(-1)
#-----------------------------基于MoE结构的改进----------------------------------------
# class DenseBlock(nn.Module):
#     def __init__(self, input_dim, hidden_dims, dropout=0.5):
#         super().__init__()
#         self.layers = nn.ModuleList()
#         dims = [input_dim] + list(hidden_dims)
#         for i in range(len(hidden_dims)):
#             self.layers.append(
#                 nn.Sequential(
#                     nn.Linear(sum(dims[:i+1]), hidden_dims[i]),
#                     nn.Tanh(),
#                     nn.Dropout(dropout)
#                 )
#             )
#         self.out = nn.Linear(sum(dims[1:]), 1)
#     def forward(self, x):
#         outs = [x]
#         for layer in self.layers:
#             x_cat = torch.cat(outs, dim=-1)
#             out = layer(x_cat)
#             outs.append(out)
#         final_cat = torch.cat(outs[1:], dim=-1)  # 跳过原输入
#         return torch.sigmoid(self.out(final_cat))


# class PosLinear(nn.Linear):
#     def forward(self, input: torch.Tensor) -> torch.Tensor:
#         weight = 2 * F.relu(1 * torch.neg(self.weight)) + self.weight
#         return F.linear(input, weight, self.bias)

# class KaNCD(BaseCDModel):
#     """Knowledge and Neural Cognitive Diagnosis Model"""
#     def __init__(self, n_concepts, n_exercises, n_students,
#                  emb_dim=20, mf_type='gmf',
#                  hidden_dims=(256, 128), dropout=(0.5, 0.5)):
        
#         assert mf_type in ['mf', 'gmf', 'ncf1', 'ncf2'], \
#         f"mf_type must be one of ['mf', 'gmf', 'ncf1', 'ncf2'], but got {mf_type}"
        
#         super().__init__()
#         self.n_concepts = n_concepts
#         self.n_exercises = n_exercises
#         self.n_students = n_students
#         self.emb_dim = emb_dim
#         self.mf_type = mf_type
#         self.prednet_len1, self.prednet_len2 = hidden_dims

#         # 嵌入层 - 保持与原始实现相同的命名
#         self.student_emb = nn.Embedding(n_students, emb_dim)
#         self.exercise_emb = nn.Embedding(n_exercises, emb_dim)
#         self.knowledge_emb = nn.Parameter(torch.zeros(n_concepts, emb_dim))
#         self.e_discrimination = nn.Embedding(n_exercises, 1)

#         # 预测网络 
#         self.prednet_full1 = PosLinear(n_concepts, self.prednet_len1)
#         self.drop_1 = nn.Dropout(p=dropout[0])
#         self.prednet_full2 = PosLinear(self.prednet_len1, self.prednet_len2)
#         self.drop_2 = nn.Dropout(p=dropout[1])
#         self.prednet_full3 = PosLinear(self.prednet_len2, 1)

#         # MF类型特定的层
#         if mf_type == 'gmf':
#             self.k_diff_full = nn.Linear(emb_dim, 1)
#             self.stat_full = nn.Linear(emb_dim, 1)
#         elif mf_type == 'ncf1':
#             self.k_diff_full = nn.Linear(2 * emb_dim, 1)
#             self.stat_full = nn.Linear(2 * emb_dim, 1)
#         elif mf_type == 'ncf2':
#             self.k_diff_full1 = nn.Linear(2 * emb_dim, emb_dim)
#             self.k_diff_full2 = nn.Linear(emb_dim, 1)
#             self.stat_full1 = nn.Linear(2 * emb_dim, emb_dim)
#             self.stat_full2 = nn.Linear(emb_dim, 1)

#         self.dense_block = DenseBlock(self.n_concepts, [self.prednet_len1, self.prednet_len2], dropout=dropout[0])


#         # 参数初始化 - 与原始实现保持一致
#         for name, param in self.named_parameters():
#             if 'weight' in name:
#                 nn.init.xavier_normal_(param)
#         nn.init.xavier_normal_(self.knowledge_emb)

#     def forward(self, stu_id, exer_id, q_vector):
#         # 获取嵌入
#         stu_emb = self.student_emb(stu_id)
#         exer_emb = self.exercise_emb(exer_id)
        
#         # 获取知识状态 (knowledge proficiency)
#         batch, dim = stu_emb.size()
#         stu_emb_expanded = stu_emb.view(batch, 1, dim).repeat(1, self.n_concepts, 1)
#         knowledge_emb_expanded = self.knowledge_emb.repeat(batch, 1).view(batch, self.n_concepts, -1)
        
#         if self.mf_type == 'mf':  # simply inner product
#             stat_emb = torch.sigmoid((stu_emb_expanded * knowledge_emb_expanded).sum(dim=-1, keepdim=False))
#         elif self.mf_type == 'gmf':
#             stat_emb = torch.sigmoid(self.stat_full(stu_emb_expanded * knowledge_emb_expanded)).view(batch, -1)
#         elif self.mf_type == 'ncf1':
#             stat_emb = torch.sigmoid(self.stat_full(torch.cat((stu_emb_expanded, knowledge_emb_expanded), dim=-1))).view(batch, -1)
#         elif self.mf_type == 'ncf2':
#             stat_emb = torch.sigmoid(self.stat_full1(torch.cat((stu_emb_expanded, knowledge_emb_expanded), dim=-1)))
#             stat_emb = torch.sigmoid(self.stat_full2(stat_emb)).view(batch, -1)
            
#         # 获取知识难度
#         batch, dim = exer_emb.size()
#         exer_emb_expanded = exer_emb.view(batch, 1, dim).repeat(1, self.n_concepts, 1)
        
#         if self.mf_type == 'mf':
#             k_difficulty = torch.sigmoid((exer_emb_expanded * knowledge_emb_expanded).sum(dim=-1, keepdim=False))
#         elif self.mf_type == 'gmf':
#             k_difficulty = torch.sigmoid(self.k_diff_full(exer_emb_expanded * knowledge_emb_expanded)).view(batch, -1)
#         elif self.mf_type == 'ncf1':
#             k_difficulty = torch.sigmoid(self.k_diff_full(torch.cat((exer_emb_expanded, knowledge_emb_expanded), dim=-1))).view(batch, -1)
#         elif self.mf_type == 'ncf2':
#             k_difficulty = torch.sigmoid(self.k_diff_full1(torch.cat((exer_emb_expanded, knowledge_emb_expanded), dim=-1)))
#             k_difficulty = torch.sigmoid(self.k_diff_full2(k_difficulty)).view(batch, -1)
            
#         # 获取练习区分度
#         e_discrimination = torch.sigmoid(self.e_discrimination(exer_id))
        
#         # 预测网络
#         input_x = e_discrimination * (stat_emb - k_difficulty) * q_vector
#         output = self.dense_block(input_x)

#         return output.view(-1)

#-------------------------------TinyTransformer--------------------------------------------
# class TinyTransformerEncoder(nn.Module):
#     def __init__(self, dim, n_heads=3, dropout=0.1):
#         assert dim % n_heads == 0, "embed_dim must be divisible by n_heads"
#         super().__init__()
#         self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=n_heads, dropout=dropout, batch_first=True)
#         self.norm1 = nn.LayerNorm(dim)
#         self.ffn = nn.Sequential(
#             nn.Linear(dim, dim),
#             nn.ReLU(),
#             nn.Dropout(dropout),
#             nn.Linear(dim, dim)
#         )
#         self.norm2 = nn.LayerNorm(dim)
#     def forward(self, x):
#         # x: [B, N, D] or [N, D] -> [1, N, D]
#         if x.dim() == 2:
#             x = x.unsqueeze(0)   # [1, N, D]
#         h, _ = self.attn(x, x, x)
#         x = self.norm1(x + h)
#         h2 = self.ffn(x)
#         x = self.norm2(x + h2)
#         return x.squeeze(0)      # [N, D]

# class PosLinear(nn.Linear):
#     def forward(self, input: torch.Tensor) -> torch.Tensor:
#         weight = 2 * F.relu(1 * torch.neg(self.weight)) + self.weight
#         return F.linear(input, weight, self.bias)

# class KaNCD(BaseCDModel):
#     """Knowledge and Neural Cognitive Diagnosis Model"""
#     def __init__(self, n_concepts, n_exercises, n_students,
#                  emb_dim=20, mf_type='gmf',
#                  hidden_dims=(256, 128), dropout=(0.5, 0.5)):
        
#         assert mf_type in ['mf', 'gmf', 'ncf1', 'ncf2'], \
#         f"mf_type must be one of ['mf', 'gmf', 'ncf1', 'ncf2'], but got {mf_type}"
        
#         super().__init__()
#         self.n_concepts = n_concepts
#         self.n_exercises = n_exercises
#         self.n_students = n_students
#         self.emb_dim = emb_dim
#         self.mf_type = mf_type
#         self.prednet_len1, self.prednet_len2 = hidden_dims

#         # 嵌入层 - 保持与原始实现相同的命名
#         self.student_emb = nn.Embedding(n_students, emb_dim)
#         self.exercise_emb = nn.Embedding(n_exercises, emb_dim)
#         self.knowledge_emb = nn.Parameter(torch.zeros(n_concepts, emb_dim))
#         self.e_discrimination = nn.Embedding(n_exercises, 1)

#         # 预测网络 
#         self.prednet_full1 = PosLinear(n_concepts, self.prednet_len1)
#         self.drop_1 = nn.Dropout(p=dropout[0])
#         self.prednet_full2 = PosLinear(self.prednet_len1, self.prednet_len2)
#         self.drop_2 = nn.Dropout(p=dropout[1])
#         self.prednet_full3 = PosLinear(self.prednet_len2, 1)

#         # MF类型特定的层
#         if mf_type == 'gmf':
#             self.k_diff_full = nn.Linear(emb_dim, 1)
#             self.stat_full = nn.Linear(emb_dim, 1)
#         elif mf_type == 'ncf1':
#             self.k_diff_full = nn.Linear(2 * emb_dim, 1)
#             self.stat_full = nn.Linear(2 * emb_dim, 1)
#         elif mf_type == 'ncf2':
#             self.k_diff_full1 = nn.Linear(2 * emb_dim, emb_dim)
#             self.k_diff_full2 = nn.Linear(emb_dim, 1)
#             self.stat_full1 = nn.Linear(2 * emb_dim, emb_dim)
#             self.stat_full2 = nn.Linear(emb_dim, 1)
#         self.kc_transformer = TinyTransformerEncoder(emb_dim, n_heads=3, dropout=0.1)
#         # self.stu_transformer = TinyTransformerEncoder(emb_dim, n_heads=3, dropout=0.1)
#         self.exer_transformer = TinyTransformerEncoder(emb_dim, n_heads=3, dropout=0.1)

#         # 参数初始化 - 与原始实现保持一致
#         for name, param in self.named_parameters():
#             if 'weight' in name:
#                 if param.data.dim() >= 2:
#                     nn.init.xavier_normal_(param)
#                 else:
#                     nn.init.zeros_(param)
#             elif 'bias' in name:
#                 nn.init.zeros_(param)

#     def forward(self, stu_id, exer_id, q_vector):
#         # Transformer on KC
#         knowledge_emb = self.kc_transformer(self.knowledge_emb)  # [n_concepts, emb_dim]
#         stu_emb = self.student_emb(stu_id)
#         exer_emb = self.exer_transformer(self.exercise_emb(exer_id))

#         batch, dim = stu_emb.size()
#         stu_emb_expanded = stu_emb.view(batch, 1, dim).repeat(1, self.n_concepts, 1)
#         knowledge_emb_expanded = knowledge_emb.repeat(batch, 1).view(batch, self.n_concepts, -1)
        
#         if self.mf_type == 'mf':  # simply inner product
#             stat_emb = torch.sigmoid((stu_emb_expanded * knowledge_emb_expanded).sum(dim=-1, keepdim=False))
#         elif self.mf_type == 'gmf':
#             stat_emb = torch.sigmoid(self.stat_full(stu_emb_expanded * knowledge_emb_expanded)).view(batch, -1)
#         elif self.mf_type == 'ncf1':
#             stat_emb = torch.sigmoid(self.stat_full(torch.cat((stu_emb_expanded, knowledge_emb_expanded), dim=-1))).view(batch, -1)
#         elif self.mf_type == 'ncf2':
#             stat_emb = torch.sigmoid(self.stat_full1(torch.cat((stu_emb_expanded, knowledge_emb_expanded), dim=-1)))
#             stat_emb = torch.sigmoid(self.stat_full2(stat_emb)).view(batch, -1)
            
#         # 获取知识难度
#         batch, dim = exer_emb.size()
#         exer_emb_expanded = exer_emb.view(batch, 1, dim).repeat(1, self.n_concepts, 1)
        
#         if self.mf_type == 'mf':
#             k_difficulty = torch.sigmoid((exer_emb_expanded * knowledge_emb_expanded).sum(dim=-1, keepdim=False))
#         elif self.mf_type == 'gmf':
#             k_difficulty = torch.sigmoid(self.k_diff_full(exer_emb_expanded * knowledge_emb_expanded)).view(batch, -1)
#         elif self.mf_type == 'ncf1':
#             k_difficulty = torch.sigmoid(self.k_diff_full(torch.cat((exer_emb_expanded, knowledge_emb_expanded), dim=-1))).view(batch, -1)
#         elif self.mf_type == 'ncf2':
#             k_difficulty = torch.sigmoid(self.k_diff_full1(torch.cat((exer_emb_expanded, knowledge_emb_expanded), dim=-1)))
#             k_difficulty = torch.sigmoid(self.k_diff_full2(k_difficulty)).view(batch, -1)
            
#         # 获取练习区分度
#         e_discrimination = torch.sigmoid(self.e_discrimination(exer_id))
        
#         # 预测网络
#         # input_x = e_discrimination * (stat_emb - k_difficulty) * q_vector
#         input_x = e_discrimination * (stat_emb - k_difficulty)
#         input_x = self.drop_1(torch.tanh(self.prednet_full1(input_x)))
#         input_x = self.drop_2(torch.tanh(self.prednet_full2(input_x)))
#         output = torch.sigmoid(self.prednet_full3(input_x))

        
#         return output.view(-1)

#-------------------------------傅里叶变换----------------------------------------
# class PosLinear(nn.Linear):
#     def forward(self, input: torch.Tensor) -> torch.Tensor:
#         weight = 2 * F.relu(1 * torch.neg(self.weight)) + self.weight
#         return F.linear(input, weight, self.bias)

# class KaNCD(BaseCDModel):
#     """Knowledge and Neural Cognitive Diagnosis Model"""
#     def __init__(self, n_concepts, n_exercises, n_students,
#                  emb_dim=20, mf_type='gmf',
#                  hidden_dims=(256, 128), dropout=(0.5, 0.5)):
        
#         assert mf_type in ['mf', 'gmf', 'ncf1', 'ncf2'], \
#         f"mf_type must be one of ['mf', 'gmf', 'ncf1', 'ncf2'], but got {mf_type}"
        
#         super().__init__()
#         self.n_concepts = n_concepts
#         self.n_exercises = n_exercises
#         self.n_students = n_students
#         self.emb_dim = emb_dim
#         self.mf_type = mf_type
#         self.prednet_len1, self.prednet_len2 = hidden_dims

#         # 嵌入层 - 保持与原始实现相同的命名
#         self.student_emb = nn.Embedding(n_students, emb_dim)
#         self.exercise_emb = nn.Embedding(n_exercises, emb_dim)
#         self.knowledge_emb = nn.Parameter(torch.zeros(n_concepts, emb_dim))
#         self.e_discrimination = nn.Embedding(n_exercises, 1)

#         # 预测网络 
#         self.prednet_full1 = PosLinear(n_concepts, self.prednet_len1)
#         self.drop_1 = nn.Dropout(p=dropout[0])
#         self.prednet_full2 = PosLinear(self.prednet_len1, self.prednet_len2)
#         self.drop_2 = nn.Dropout(p=dropout[1])
#         self.prednet_full3 = PosLinear(self.prednet_len2, 1)

#         # MF类型特定的层
#         if mf_type == 'gmf':
#             self.k_diff_full = nn.Linear(emb_dim, 1)
#             self.stat_full = nn.Linear(emb_dim, 1)
#         elif mf_type == 'ncf1':
#             self.k_diff_full = nn.Linear(2 * emb_dim, 1)
#             self.stat_full = nn.Linear(2 * emb_dim, 1)
#         elif mf_type == 'ncf2':
#             self.k_diff_full1 = nn.Linear(2 * emb_dim, emb_dim)
#             self.k_diff_full2 = nn.Linear(emb_dim, 1)
#             self.stat_full1 = nn.Linear(2 * emb_dim, emb_dim)
#             self.stat_full2 = nn.Linear(emb_dim, 1)

#         self.stu_mlp = nn.Linear(2 * emb_dim, 2 * emb_dim)
#         self.exer_mlp = nn.Linear(2 * emb_dim, 2 * emb_dim)
#         self.kc_mlp = nn.Linear(2 * emb_dim, 2 * emb_dim)

#         # 参数初始化 - 与原始实现保持一致
#         for name, param in self.named_parameters():
#             if 'weight' in name:
#                 nn.init.xavier_normal_(param)
#         nn.init.xavier_normal_(self.knowledge_emb)

#     def forward(self, stu_id, exer_id, q_vector):
#         # 1. 原始嵌入
#         stu_emb = self.student_emb(stu_id)     # [B, D]
#         exer_emb = self.exercise_emb(exer_id)  # [B, D]
#         kc_emb = self.knowledge_emb            # [K, D]

#         # 2. Fourier 变换 -> 2D 实虚 concat -> MLP -> 逆变换
#         # ---- 学生 ----
#         stu_emb_freq = torch.fft.fft(stu_emb, dim=-1)
#         stu_feat = torch.cat([stu_emb_freq.real, stu_emb_freq.imag], dim=-1)
#         stu_feat = F.relu(self.stu_mlp(stu_feat))
#         stu_emb_complex = torch.complex(stu_feat[..., :self.emb_dim], stu_feat[..., self.emb_dim:])
#         stu_emb = torch.fft.ifft(stu_emb_complex, dim=-1).real

#         # ---- 题目 ----
#         exer_emb_freq = torch.fft.fft(exer_emb, dim=-1)
#         exer_feat = torch.cat([exer_emb_freq.real, exer_emb_freq.imag], dim=-1)
#         exer_feat = F.relu(self.exer_mlp(exer_feat))
#         exer_emb_complex = torch.complex(exer_feat[..., :self.emb_dim], exer_feat[..., self.emb_dim:])
#         exer_emb = torch.fft.ifft(exer_emb_complex, dim=-1).real

#         # ---- 知识点 ----
#         kc_emb_freq = torch.fft.fft(kc_emb, dim=-1)
#         kc_feat = torch.cat([kc_emb_freq.real, kc_emb_freq.imag], dim=-1)
#         kc_feat = F.relu(self.kc_mlp(kc_feat))
#         kc_emb_complex = torch.complex(kc_feat[..., :self.emb_dim], kc_feat[..., self.emb_dim:])
#         kc_emb = torch.fft.ifft(kc_emb_complex, dim=-1).real

#         # 后续全部用 stu_emb, exer_emb, kc_emb
#         batch, dim = stu_emb.size()
#         stu_emb_expanded = stu_emb.view(batch, 1, dim).repeat(1, self.n_concepts, 1)
#         knowledge_emb_expanded = kc_emb.repeat(batch, 1).view(batch, self.n_concepts, -1)

#         if self.mf_type == 'mf':
#             stat_emb = torch.sigmoid((stu_emb_expanded * knowledge_emb_expanded).sum(dim=-1))
#         elif self.mf_type == 'gmf':
#             stat_emb = torch.sigmoid(self.stat_full(stu_emb_expanded * knowledge_emb_expanded)).view(batch, -1)
#         elif self.mf_type == 'ncf1':
#             stat_emb = torch.sigmoid(self.stat_full(torch.cat((stu_emb_expanded, knowledge_emb_expanded), dim=-1))).view(batch, -1)
#         elif self.mf_type == 'ncf2':
#             stat_emb = torch.sigmoid(self.stat_full1(torch.cat((stu_emb_expanded, knowledge_emb_expanded), dim=-1)))
#             stat_emb = torch.sigmoid(self.stat_full2(stat_emb)).view(batch, -1)

#         batch, dim = exer_emb.size()
#         exer_emb_expanded = exer_emb.view(batch, 1, dim).repeat(1, self.n_concepts, 1)
#         if self.mf_type == 'mf':
#             k_difficulty = torch.sigmoid((exer_emb_expanded * knowledge_emb_expanded).sum(dim=-1))
#         elif self.mf_type == 'gmf':
#             k_difficulty = torch.sigmoid(self.k_diff_full(exer_emb_expanded * knowledge_emb_expanded)).view(batch, -1)
#         elif self.mf_type == 'ncf1':
#             k_difficulty = torch.sigmoid(self.k_diff_full(torch.cat((exer_emb_expanded, knowledge_emb_expanded), dim=-1))).view(batch, -1)
#         elif self.mf_type == 'ncf2':
#             k_difficulty = torch.sigmoid(self.k_diff_full1(torch.cat((exer_emb_expanded, knowledge_emb_expanded), dim=-1)))
#             k_difficulty = torch.sigmoid(self.k_diff_full2(k_difficulty)).view(batch, -1)

#         e_discrimination = torch.sigmoid(self.e_discrimination(exer_id))
#         input_x = e_discrimination * (stat_emb - k_difficulty)
#         input_x = self.drop_1(torch.tanh(self.prednet_full1(input_x)))
#         input_x = self.drop_2(torch.tanh(self.prednet_full2(input_x)))
#         output = torch.sigmoid(self.prednet_full3(input_x))
#         return output.view(-1)