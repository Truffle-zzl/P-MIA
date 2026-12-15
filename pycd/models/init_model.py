# pycd/models/init_model.py
import torch

def create_model(args, concept_count, exercise_count, user_count):
    """
    根据模型名称创建相应的模型实例和参数

    参数:
        args: 命令行参数
        concept_count: 知识点数量
        exercise_count: 习题数量
        user_count: 用户数量

    返回:
        model: 模型实例
        model_params: 用于记录的模型参数
        optimizer: 优化器实例
    """
    model_name = args.model_name

    if model_name == 'neuralcdm':
        from pycd.models.neuralcdm import NeuralCDM

        model = NeuralCDM(
            n_concepts=concept_count,
            n_exercises=exercise_count,
            n_students=user_count,
            hidden_dims=(args.hidden_dims1, args.hidden_dims2),
            dropout=(args.dropout1, args.dropout2)
        )

        model_params = {
            'hidden_dims': (args.hidden_dims1, args.hidden_dims2),
            'dropout': (args.dropout1, args.dropout2),
            'lr': args.lr,
            'batch_size': args.batch_size,
            'epochs': args.epochs,
            'fold': args.fold
        }

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    elif model_name == 'kancd':
        from pycd.models.kancd import KaNCD

        model = KaNCD(
            n_concepts=concept_count,
            n_exercises=exercise_count,
            n_students=user_count,
            emb_dim=args.emb_dim,
            mf_type=args.mf_type,
            hidden_dims=(args.hidden_dims1, args.hidden_dims2),
            dropout=(args.dropout1, args.dropout2)
        )

        model_params = {
            'hidden_dims': (args.hidden_dims1, args.hidden_dims2),
            'dropout': (args.dropout1, args.dropout2),
            'emb_dim': args.emb_dim,
            'mf_type': args.mf_type,
            'lr': args.lr,
            'batch_size': args.batch_size,
            'epochs': args.epochs,
            'fold': args.fold
        }

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    elif model_name == 'kscd':
        from pycd.models.kscd import KSCD
        
        model = KSCD(
            n_students=user_count,
            n_exercises=exercise_count,
            n_concepts=concept_count,
            emb_dim=args.emb_dim
        )

        model_params = {
            'emb_dim': args.emb_dim,
            'lr': args.lr,
            'batch_size': args.batch_size,
            'epochs': args.epochs,
            'fold': args.fold
        }
        
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    else:
        raise ValueError(f"不支持的模型: {model_name}")

    return model, model_params, optimizer
