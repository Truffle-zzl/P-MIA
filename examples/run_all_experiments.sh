#!/bin/bash

# ======================================================================
# === 1. 配置区 (保持不变) ===
# ======================================================================
# 存放所有待运行命令参数的文件
COMMAND_CONFIG_FILE="commands.txt" 
# 最终的结果汇总文件
RESULT_SUMMARY_FILE="final_experiment_summary.txt" 
# 临时日志文件，用于存放单次运行的完整输出
LOG_FILE="output.log" 

# 清理目录设置
MIA_DATA_DIR="mia_dataset"
MODEL_SAVE_DIR="model_save"
# ======================================================================
# === 2. 脚本执行区 ===
# ======================================================================

if [ ! -f "$RESULT_SUMMARY_FILE" ]; then
    echo "--- [$(date)] 初始化实验结果文件: ${RESULT_SUMMARY_FILE} ---" > "$RESULT_SUMMARY_FILE"
fi

echo "实验自动化脚本启动..."

mapfile -t commands < <(grep -v '^#' "commands.txt" | grep -v '^[[:space:]]*$')
echo "从 commands.txt 中加载了 ${#commands[@]} 条命令。"
echo ""

for params in "${commands[@]}"; do
    
    echo "======================================================================"
    echo ">>> 开始新一轮实验: ${params}"
    
    # --- 步骤 1: 选择GPU ---
    BEST_GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sed 's/,//g' | sort -k2n | head -n1 | awk '{print $1}')
    if [[ -z "$BEST_GPU" ]]; then BEST_GPU=0; fi
    echo "[INFO] 使用GPU: ${BEST_GPU}"

    # --- 步骤 2: 清理 ---
    echo "[INFO] 正在清理..."
    if [ -d "mia_dataset" ]; then rm -f mia_dataset/*; fi
    if [ -d "model_save" ]; then rm -rf model_save/*; fi

    # --- 步骤 3: 执行 ---
    CMD="CUDA_VISIBLE_DEVICES=${BEST_GPU} python example_kancd.py ${params}"
    echo "[INFO] 正在运行: ${CMD}"
    eval ${CMD} > output.log 2>&1
    
    # 【核心修正】在主脚本执行后，立即调用MIA评估，并将输出追加到日志
    MIA_CMD="python mia_test.py"
    echo "[INFO] 正在运行MIA评估..."
    eval ${MIA_CMD} >> output.log 2>&1
    echo "[INFO] 完整流程运行完成。"

    # --- 步骤 4: 提取结果 ---
    echo "[INFO] 正在提取结果..."
    
    # --- Model Predictions (新逻辑) ---
    model_pred_line=$(awk '/Evaluating fold 0 on test set/,/Test predictions saved to: .*\/original\// {if (/Fold 0 Test AUC:/) print}' output.log | tail -n 1)
    if [[ -n "$model_pred_line" ]]; then
        model_predictions=$(echo "$model_pred_line" | sed 's/^[[:space:]]*//')
    else
        model_predictions="未找到Original模型的预测结果"
    fi

    # --- Utility Predictions (逻辑不变) ---
    utility_auc=$(grep "\[Utility Check\] AUC on Retain Set:" output.log | awk '{print $NF}')
    if [[ -n "$utility_auc" ]]; then
        utility_acc=$(grep "\[Utility Check\] Accuracy on Retain Set:" output.log | awk '{print $NF}')
        utility_rmse=$(grep "\[Utility Check\] RMSE on Retain Set:" output.log | awk '{print $NF}')
        utility_predictions="AUC: ${utility_auc}, Accuracy: ${utility_acc}, RMSE: ${utility_rmse}"
    else
        utility_predictions="未找到Utility Check的结果"
    fi
    
    # --- MIA 评估结果提取 (新逻辑) ---
    original_mia=$(grep -A 5 "### 评估对象 1:" output.log | grep -v "### 评估对象 2:")
    retrained_mia=$(grep -A 5 "### 评估对象 2:" output.log | grep -v "### 评估对象 3:")
    unlearned_mia=$(grep -A 5 "### 评估对象 3:" output.log)

    # --- 步骤 5: 写入汇总文件 (逻辑不变) ---
    (
    echo "======================================================================"
    echo "实验参数: ${params}"
    echo "实验开始时间: $(date)" # 增加一个时间戳
    echo "======================================================================"
    echo ""
    echo "********** Model Predictions (Original Model Test) **********"
    echo "${model_predictions:-[未提取到结果]}"
    echo ""
    echo "********** Utility Predictions (Unlearned Model on Retain Set) **********"
    echo "${utility_predictions:-[未提取到结果]}"
    echo ""
    echo "------------------------- MIA Results -------------------------"
    echo -e "${original_mia:-[MIA-Original: 未提取到结果]}\n"
    echo -e "${retrained_mia:-[MIA-Retrained: 未提取到结果]}\n}"
    echo -e "${unlearned_mia:-[MIA-Unlearned: 未提取到结果]}\n}"
    ) >> "$RESULT_SUMMARY_FILE" # <--- 看这里，改成了 '>>'

    echo "[SUCCESS] 本轮实验的结果已追加到 ${RESULT_SUMMARY_FILE}"
    echo "======================================================================"
done

echo "######################################################################"
echo "###      所有实验已完成！最终结果汇总在 final_experiment_summary.txt      ###"
echo "######################################################################"