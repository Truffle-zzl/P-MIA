import argparse
import os
import json
import random
import pandas as pd

def split_users_and_generate_datasets(dataset_name, ratio=0.1, seed=42):
    base_path = os.path.join(os.path.dirname(__file__), dataset_name)
    id_mapping_path = os.path.join(base_path, 'id_mapping.json')
    train_valid_path = os.path.join(base_path, 'train_valid.csv')
    test_path = os.path.join(base_path, 'test.csv')

    with open(id_mapping_path, 'r') as f:
        id_map = json.load(f)
        uid_map = id_map.get('uid', {})
        all_user_ids = list(uid_map.values())

    random.seed(seed)
    num_total = len(all_user_ids)
    num_nm_train = int(num_total * ratio)
    num_nm_eval = int(num_total * ratio)
    num_forget = int(num_total * ratio)

    # Step 1: 划分非成员训练集
    test_nm_train_ids = set(random.sample(all_user_ids, num_nm_train))
    remaining_ids = list(set(all_user_ids) - test_nm_train_ids)

    # Step 2: 划分非成员评估集
    test_nm_eval_ids = set(random.sample(remaining_ids, num_nm_eval))
    remaining_ids = list(set(remaining_ids) - test_nm_eval_ids)

    # Step 3: 划分遗忘集
    test_forget_ids = set(random.sample(remaining_ids, num_forget))

    # 剩下的是成员
    member_ids = set(all_user_ids) - test_nm_train_ids - test_nm_eval_ids - test_forget_ids

    # 保存划分文件
    with open(os.path.join(base_path, 'user_splits.json'), 'w') as f:
        json.dump({
            "member": sorted(list(member_ids)),
            "test_nm_train": sorted(list(test_nm_train_ids)),
            "test_nm_eval": sorted(list(test_nm_eval_ids)),
            "test_forget": sorted(list(test_forget_ids))
        }, f, indent=2)

    # 读取数据
    df_train_valid = pd.read_csv(train_valid_path)
    df_test = pd.read_csv(test_path)

    # 生成原始训练集（member + forget）
    df_train_valid[df_train_valid['user_id'].isin(member_ids | test_forget_ids)].to_csv(
        os.path.join(base_path, 'train_valid_original.csv'), index=False)

    # 重训练数据（仅 member）
    df_train_valid[df_train_valid['user_id'].isin(member_ids)].to_csv(
        os.path.join(base_path, 'train_valid_retrain.csv'), index=False)

    # 非成员集（train）
    df_test[df_test['user_id'].isin(test_nm_train_ids)].to_csv(
        os.path.join(base_path, 'test_nm_train.csv'), index=False)

    # 非成员集（eval）
    df_test[df_test['user_id'].isin(test_nm_eval_ids)].to_csv(
        os.path.join(base_path, 'test_nm_eval.csv'), index=False)

    # 遗忘集
    df_test[df_test['user_id'].isin(test_forget_ids)].to_csv(
        os.path.join(base_path, 'test_forget.csv'), index=False)

    # 期望保留的测试集（排除 test_nm_train, test_nm_eval, test_forget）
    df_test[~df_test['user_id'].isin(test_nm_train_ids | test_nm_eval_ids | test_forget_ids)].to_csv(
        os.path.join(base_path, 'test_expect_nm_forget.csv'), index=False)

    print("数据划分完成：")
    print(f"总用户数: {num_total}")
    print(f"成员集: {len(member_ids)}；test_nm_train: {len(test_nm_train_ids)}；test_nm_eval: {len(test_nm_eval_ids)}；test_forget: {len(test_forget_ids)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--ratio', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    split_users_and_generate_datasets(args.dataset, args.ratio, args.seed)

