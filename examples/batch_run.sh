
#!/bin/bash

# 1. 定义你要跑的命令组合
declare -a commands=(
    # "--batch_size=64 --dataset=frcsub --fold=0 --lr=0.0005 --model_name=rcd --seed=3407 --perturb_targets='k_from_e,e_from_k' --perturb_mode='shuffle' --perturb_ratio=0.3"
    # "--batch_size=64 --dataset=frcsub --fold=0 --lr=0.0005 --model_name=rcd --seed=3407 --perturb_targets='k_from_e,e_from_k' --perturb_mode='shuffle' --perturb_ratio=0.5"
    # "--batch_size=64 --dataset=frcsub --fold=0 --lr=0.0005 --model_name=rcd --seed=3407 --perturb_targets='k_from_e,e_from_k' --perturb_mode='shuffle' --perturb_ratio=0.8"
    # "--batch_size=64 --dataset=frcsub --fold=0 --lr=0.0005 --model_name=rcd --seed=3407 --perturb_targets='k_from_e,e_from_k' --perturb_mode='random' --perturb_ratio=0.3"
    # "--batch_size=64 --dataset=frcsub --fold=0 --lr=0.0005 --model_name=rcd --seed=3407 --perturb_targets='k_from_e,e_from_k' --perturb_mode='random' --perturb_ratio=0.5"
    # "--batch_size=64 --dataset=frcsub --fold=0 --lr=0.0005 --model_name=rcd --seed=3407 --perturb_targets='k_from_e,e_from_k' --perturb_mode='random' --perturb_ratio=0.8"
    # "--batch_size=64 --dataset=frcsub --fold=0 --lr=0.0005 --model_name=rcd --seed=3407 --perturb_targets='k_from_e,e_from_k' --perturb_mode='remove' --perturb_ratio=0.3"
    # "--batch_size=64 --dataset=frcsub --fold=0 --lr=0.0005 --model_name=rcd --seed=3407 --perturb_targets='k_from_e,e_from_k' --perturb_mode='remove' --perturb_ratio=0.5"
    # "--batch_size=64 --dataset=frcsub --fold=0 --lr=0.0005 --model_name=rcd --seed=3407 --perturb_targets='k_from_e,e_from_k' --perturb_mode='remove' --perturb_ratio=0.8"
    # "--batch_size=64 --dataset=frcsub --fold=0 --lr=0.0005 --model_name=rcd --seed=3407 --perturb_targets='u_from_e,e_from_u' --perturb_mode='shuffle' --perturb_ratio=0.3"
    # "--batch_size=64 --dataset=frcsub --fold=0 --lr=0.0005 --model_name=rcd --seed=3407 --perturb_targets='u_from_e,e_from_u' --perturb_mode='shuffle' --perturb_ratio=0.5"
    # "--batch_size=64 --dataset=frcsub --fold=0 --lr=0.0005 --model_name=rcd --seed=3407 --perturb_targets='u_from_e,e_from_u' --perturb_mode='shuffle' --perturb_ratio=0.8"
    # "--batch_size=64 --dataset=frcsub --fold=0 --lr=0.0005 --model_name=rcd --seed=3407 --perturb_targets='u_from_e,e_from_u' --perturb_mode='random' --perturb_ratio=0.3"
    # "--batch_size=64 --dataset=frcsub --fold=0 --lr=0.0005 --model_name=rcd --seed=3407 --perturb_targets='u_from_e,e_from_u' --perturb_mode='random' --perturb_ratio=0.5"
    # "--batch_size=64 --dataset=frcsub --fold=0 --lr=0.0005 --model_name=rcd --seed=3407 --perturb_targets='u_from_e,e_from_u' --perturb_mode='random' --perturb_ratio=0.8"
    # "--batch_size=64 --dataset=frcsub --fold=0 --lr=0.0005 --model_name=rcd --seed=3407 --perturb_targets='u_from_e,e_from_u' --perturb_mode='remove' --perturb_ratio=0.3"
    # "--batch_size=64 --dataset=frcsub --fold=0 --lr=0.0005 --model_name=rcd --seed=3407 --perturb_targets='u_from_e,e_from_u' --perturb_mode='remove' --perturb_ratio=0.5"
    # "--batch_size=64 --dataset=frcsub --fold=0 --lr=0.0005 --model_name=rcd --seed=3407 --perturb_targets='u_from_e,e_from_u' --perturb_mode='remove' --perturb_ratio=0.8"
    # "--seed=3407 --lr=0.0005 --dataset=math1 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='k_from_e,e_from_k' --perturb_mode='shuffle' --perturb_ratio=0.3"
    # "--seed=3407 --lr=0.0005 --dataset=math1 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='k_from_e,e_from_k' --perturb_mode='shuffle' --perturb_ratio=0.5"
    # "--seed=3407 --lr=0.0005 --dataset=math1 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='k_from_e,e_from_k' --perturb_mode='shuffle' --perturb_ratio=0.8"
    # "--seed=3407 --lr=0.0005 --dataset=math1 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='k_from_e,e_from_k' --perturb_mode='random' --perturb_ratio=0.3"
    # "--seed=3407 --lr=0.0005 --dataset=math1 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='k_from_e,e_from_k' --perturb_mode='random' --perturb_ratio=0.5"
    # "--seed=3407 --lr=0.0005 --dataset=math1 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='k_from_e,e_from_k' --perturb_mode='random' --perturb_ratio=0.8"
    # "--seed=3407 --lr=0.0005 --dataset=math1 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='k_from_e,e_from_k' --perturb_mode='remove' --perturb_ratio=0.3"
    # "--seed=3407 --lr=0.0005 --dataset=math1 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='k_from_e,e_from_k' --perturb_mode='remove' --perturb_ratio=0.5"
    # "--seed=3407 --lr=0.0005 --dataset=math1 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='k_from_e,e_from_k' --perturb_mode='remove' --perturb_ratio=0.8"
    # "--seed=3407 --lr=0.0005 --dataset=math1 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='u_from_e,e_from_u' --perturb_mode='shuffle' --perturb_ratio=0.3"
    # "--seed=3407 --lr=0.0005 --dataset=math1 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='u_from_e,e_from_u' --perturb_mode='shuffle' --perturb_ratio=0.5"
    # "--seed=3407 --lr=0.0005 --dataset=math1 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='u_from_e,e_from_u' --perturb_mode='shuffle' --perturb_ratio=0.8"
    # "--seed=3407 --lr=0.0005 --dataset=math1 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='u_from_e,e_from_u' --perturb_mode='random' --perturb_ratio=0.3"
    # "--seed=3407 --lr=0.0005 --dataset=math1 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='u_from_e,e_from_u' --perturb_mode='random' --perturb_ratio=0.5"
    # "--seed=3407 --lr=0.0005 --dataset=math1 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='u_from_e,e_from_u' --perturb_mode='random' --perturb_ratio=0.8"
    # "--seed=3407 --lr=0.0005 --dataset=math1 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='u_from_e,e_from_u' --perturb_mode='remove' --perturb_ratio=0.3"
    # "--seed=3407 --lr=0.0005 --dataset=math1 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='u_from_e,e_from_u' --perturb_mode='remove' --perturb_ratio=0.5"
    # "--seed=3407 --lr=0.0005 --dataset=math1 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='u_from_e,e_from_u' --perturb_mode='remove' --perturb_ratio=0.8"
    # "--seed=3407 --lr=0.0005 --dataset=math2 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='k_from_e,e_from_k' --perturb_mode='shuffle' --perturb_ratio=0.3"
    # "--seed=3407 --lr=0.0005 --dataset=math2 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='k_from_e,e_from_k' --perturb_mode='shuffle' --perturb_ratio=0.5"
    # "--seed=3407 --lr=0.0005 --dataset=math2 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='k_from_e,e_from_k' --perturb_mode='shuffle' --perturb_ratio=0.8"
    # "--seed=3407 --lr=0.0005 --dataset=math2 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='k_from_e,e_from_k' --perturb_mode='random' --perturb_ratio=0.3"
    # "--seed=3407 --lr=0.0005 --dataset=math2 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='k_from_e,e_from_k' --perturb_mode='random' --perturb_ratio=0.5"
    # "--seed=3407 --lr=0.0005 --dataset=math2 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='k_from_e,e_from_k' --perturb_mode='random' --perturb_ratio=0.8"
    # "--seed=3407 --lr=0.0005 --dataset=math2 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='k_from_e,e_from_k' --perturb_mode='remove' --perturb_ratio=0.3"
    # "--seed=3407 --lr=0.0005 --dataset=math2 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='k_from_e,e_from_k' --perturb_mode='remove' --perturb_ratio=0.5"
    # "--seed=3407 --lr=0.0005 --dataset=math2 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='k_from_e,e_from_k' --perturb_mode='remove' --perturb_ratio=0.8"
    # "--seed=3407 --lr=0.0005 --dataset=math2 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='u_from_e,e_from_u' --perturb_mode='shuffle' --perturb_ratio=0.3"
    # "--seed=3407 --lr=0.0005 --dataset=math2 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='u_from_e,e_from_u' --perturb_mode='shuffle' --perturb_ratio=0.5"
    # "--seed=3407 --lr=0.0005 --dataset=math2 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='u_from_e,e_from_u' --perturb_mode='shuffle' --perturb_ratio=0.8"
    # "--seed=3407 --lr=0.0005 --dataset=math2 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='u_from_e,e_from_u' --perturb_mode='random' --perturb_ratio=0.3"
    # "--seed=3407 --lr=0.0005 --dataset=math2 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='u_from_e,e_from_u' --perturb_mode='random' --perturb_ratio=0.5"
    "--seed=3407 --lr=0.0005 --dataset=math2 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='u_from_e,e_from_u' --perturb_mode='random' --perturb_ratio=0.8"
    "--seed=3407 --lr=0.0005 --dataset=math2 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='u_from_e,e_from_u' --perturb_mode='remove' --perturb_ratio=0.3"
    "--seed=3407 --lr=0.0005 --dataset=math2 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='u_from_e,e_from_u' --perturb_mode='remove' --perturb_ratio=0.5"
    "--seed=3407 --lr=0.0005 --dataset=math2 --epochs=50  --batch_size=256 --model_name=rcd --emb_dim=64 --perturb_targets='u_from_e,e_from_u' --perturb_mode='remove' --perturb_ratio=0.8"
)

# 2. 初始化结果CSV文件，写表头
result_file="results.csv"
echo "Command,Test AUC,Test Accuracy,Test RMSE" > $result_file

# 3. 循环执行命令并直接写入结果
for param in "${commands[@]}"; do
    cmd="CUDA_VISIBLE_DEVICES=7 python example_rcd.py $param"
    echo "正在运行: $cmd"
    # 执行命令并保存全部输出
    output=$(eval $cmd 2>&1)
    echo "$output" > output.log

    # 抓取Test结果
    test_line=$(grep "Test AUC" output.log | tail -1)
    if [[ $test_line != "" ]]; then
        # 提取数值
        auc=$(echo "$test_line" | sed -n "s/.*Test AUC:[[:space:]]*\([0-9.]*\),.*/\1/p")
        acc=$(echo "$test_line" | sed -n "s/.*Test Accuracy:[[:space:]]*\([0-9.]*\),.*/\1/p")
        rmse=$(echo "$test_line" | sed -n "s/.*Test RMSE:[[:space:]]*\([0-9.]*\).*/\1/p")
        # 写入一行到csv
        echo "\"$cmd\",$auc,$acc,$rmse" >> $result_file
    else
        # 若没跑出结果也写入空值，方便后续排查
        echo "\"$cmd\",,," >> $result_file
    fi
    echo "已完成: $cmd"
done

echo "所有结果已写入 $result_file"
