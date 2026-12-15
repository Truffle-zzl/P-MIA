import argparse
from wandb_train_test import main
import time
if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='训练NeuralCDM模型')
    parser.add_argument('--model_name', type=str, default='neuralcdm')
    # 数据集相关参数
    parser.add_argument('--dataset', type=str, default='assist2009')
    
    # 模型超参数
    parser.add_argument('--hidden_dims1', type=int, default=512)
    parser.add_argument('--hidden_dims2', type=int, default=256)
    parser.add_argument('--dropout1', type=float, default=0.5)
    parser.add_argument('--dropout2', type=float, default=0.5)
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--seed', type=int, default=3407)
    parser.add_argument('--fold', type=int, default=0)

    parser.add_argument('--use_wandb', type=int, default=1, help='是否使用wandb')
    # parser.add_argument('--add_uuid', type=int, default=1, help='是否添加uuid')
    # 保存路径
    parser.add_argument('--save_dir', type=str, default=None, help='保存目录，如果为None则使用 examples/model_save/neuralcdm')
    # ==================== [Unlearning 专用参数] ====================
    parser.add_argument('--enable_unlearning', type=int, default=1, help='是否启用unlearning流程，0不启用，1启用')
    parser.add_argument('--unlearn_ratio', type=float, default=0.1, help='遗忘样本，非成员集所占比例，其中forgent=non_memeber_train=non_memeber_eval=unlearning_ration')
    parser.add_argument('--unlearn_split_seed', type=int, default=42, help='划分可遗忘/不可遗忘的随机种子')
    #unlearning-ssd策略相关参数
    parser.add_argument('--ssd_alpha', type=float, default=1.3, help='SSD unlearning: selection threshold alpha')
    parser.add_argument('--ssd_lambda', type=float, default=0.3, help='SSD unlearning: dampening strength lambda')
    parser.add_argument('--importance_method', type=str, default='fim_diag', choices=['fim_diag', 'layer_wise','hessian_diag', 'gradient_ascent', 'relabel'],help='选择重要性计算方法: fim_diag (标准FIM对角线), layer_wise (FIM+层级调整),hessian_diag(海森矩阵近似), gradient_ascent(梯度上升)')
    parser.add_argument('--ssd_beta', type=float, default=0.1, help='SSD unlearning, layer_wise_parameter')
    #海森矩阵-baseline方法参数
    parser.add_argument('--hessian_samples', type=int, default=10, help='SSD unlearning, hessian_matrix_app')
    parser.add_argument('--hessian_hvp_batches', type=int, default=1, help='SSD unlearning, hessian_hvp_batches')
    #梯度上升-baseline方法参数
    parser.add_argument('--ga_lr', type=float, default=1e-4, help='ratio of gradient ascent stragety')
    parser.add_argument('--ga_steps', type=int, default=3, help='steps of gradient ascent stragety')
    #噪声注入-baseline方法参数
    parser.add_argument('--relabel_lr', type=float, default=1e-6, help='lr of relabel')
    parser.add_argument('--relabel_epochs', type=int, default=5, help='epoch of relabel')
    args = parser.parse_args()
    #知识状态的扰动实验相关参数，0，不扰动；1，增加5%的扰动
    parser.add_argument(
        '--kstate_perb', 
        type=int, 
        default=0, 
        choices=[0, 1],
        help='是否对知识状态施加5%%的扰动 (0=关闭, 1=开启)。'
    )
    
    params=vars(args)
    if args.enable_unlearning == 1:
        # --- 流程1: 训练原始模型 M_Original ---
        print("\n" + "="*50)
        print(" " * 15 + "Running Mode: ORIGINAL")
        print("="*50)
        params1 = params.copy()
        params1["mode"] = "original"
        main(params1)

        # --- 流程2: 训练重训练模型 M_Retrain ---
        print("\n" + "="*50)
        print(" " * 15 + "Running Mode: RETRAIN")
        print("="*50)
        params2 = params.copy()
        params2["mode"] = "retrain"
        retrain_start_time = time.time()
        main(params2)
        retrain_end_time = time.time()
        retrain_duration = retrain_end_time - retrain_start_time
        
        # ==================== [新增 Unlearn 流程] ====================
        # --- 流程3: 执行 SSD Unlearning ---
        print("\n" + "="*50)
        print(" " * 15 + "Running Mode: UNLEARN (SSD)")
        print("="*50)
        params3 = params.copy()
        params3["mode"] = "unlearn"
        # 注意：这里我们传递了 ssd_alpha 和 ssd_lambda
        # main 函数会把它们原封不动地传给 run_ssd_unlearning
        unlearn_start_time = time.time()
        main(params3)
        unlearn_end_time = time.time()
        unlearn_duration = unlearn_end_time - unlearn_start_time
        # =============================================================

        # --- 流程4: MIA ATTACK EVALUATION ---
        print("\n" + "="*50)
        print(" " * 10 + "Starting Membership Inference Attack Evaluation")
        print("="*50)
        from mia_test import main as mia_main
        mia_main()
        print("\n" + "="*60)
        print(" " * 20 + "Unlearning Efficiency Summary")
        print("="*60)
        
        # 打印原始时间
        print(f"Retraining Time (T_retrain):    {retrain_duration:.4f} seconds")
        print(f"Unlearning Time (T_unlearn):    {unlearn_duration:.4f} seconds (Method: {params.get('importance_method', 'N/A')})")
        
        # 计算并打印相对时间缩减率
        if retrain_duration <= 0:
            # 如果重训练时间为0或负数（异常情况），则无法计算比率
            print("\nRetraining time is zero or negative, cannot calculate efficiency.")
        else:
            # 正常计算相对时间缩减率
            reduction_rate = (1 - (unlearn_duration / retrain_duration)) * 100
            
            # 根据结果的正负，打印不同的解释性文本
            if reduction_rate >= 0:
                print(f"\nEfficiency (Time Reduction Rate): {reduction_rate:.2f}%")
                print(f"(Calculated as (1 - T_unlearn / T_retrain) * 100%)")
                print(f"-> This means the unlearning method saved {reduction_rate:.2f}% of the time compared to retraining.")
            else:
                # 当unlearn时间 > retrain时间时，结果为负
                print(f"\nEfficiency (Time Reduction Rate): {reduction_rate:.2f}%")
                print(f"(Calculated as (1 - T_unlearn / T_retrain) * 100%)")
                print(f"-> [WARNING] Negative rate indicates unlearning was {-reduction_rate:.2f}% SLOWER than retraining.")
        
        print("="*60)
    elif args.enable_backdoor_attack:
        # --- [执行后门攻击流程] ---
        print("\n" + "#"*20 + "  EXPERIMENT: BACKDOOR ATTACK  " + "#"*20)
        
        # 流程1: 训练良性模型 (Benign Model)
        print("\n" + "="*50)
        print(" " * 15 + "Training Benign Model")
        print("="*50)
        params_benign = params.copy()
        params_benign['use_poisoned_data'] = False # 确保不使用有毒数据
        main(params_benign)
        # (假设训练后会自动评估并保存B-ACC)

        # 流程2: 训练有毒模型 (Poisoned Model)
        print("\n" + "="*50)
        print(" " * 15 + "Training Poisoned Model")
        print("="*50)
        params_poisoned = params.copy()
        params_poisoned['use_poisoned_data'] = True # 明确指定使用有毒数据
        main(params_poisoned)
        
    else:
        # 默认只运行一次标准训练
        main(params)
