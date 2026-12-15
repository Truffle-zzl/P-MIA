#!/bin/bash

# ======================================================================
# === 1. 配置区 ===
# ======================================================================

# --- 文件与路径设置 ---
# 存放所有待运行命令参数的文件
COMMAND_CONFIG_FILE="commands.txt" 
# 最终的结果汇总文件
RESULT_SUMMARY_FILE="final_experiment_summary.txt" 
# 临时日志文件，用于存放单次运行的完整输出
LOG_FILE="output.log" 

# --- 清理目录设置 ---
MIA_DATA_DIR="mia_dataset"
MODEL_SAVE_DIR="model_save"

# --- 功能配置 ---
# 在这里指定您希望脚本使用的GPU索引，用空格隔开
# 例如: AVAILABLE_GPUS="0 1 2 3" 或 "2 3 7"
# 如果列表为空，脚本将搜索所有可见的GPU
AVAILABLE_GPUS="0 1"


# ======================================================================
# === 2. 脚本执行区 ===
# ======================================================================

echo "实验自动化脚本启动..."
# 只有在文件不存在时才初始化
if [ ! -f "$RESULT_SUMMARY_FILE" ]; then
    echo "--- [$(date)] 初始化实验结果文件: ${RESULT_SUMMARY_FILE} ---" > "$RESULT_SUMMARY_FILE"
fi

# --- 读取命令 ---
# 使用mapfile将命令读入数组，可以安全处理带空格的参数
# grep -v 过滤掉注释行和空行
mapfile -t commands < <(grep -v '^#' "$COMMAND_CONFIG_FILE" | grep -v '^[[:space:]]*$')
# 获取命令总数
total_commands=${#commands[@]}
echo "从 ${COMMAND_CONFIG_FILE} 中加载了 ${total_commands} 条命令。"

# 初始化计数器
current_command_index=0

# --- 主循环 ---
for params in "${commands[@]}"; do
    # 增加计数器并打印进度
    current_command_index=$((current_command_index + 1))
    
    echo -e "\n======================================================================"
    echo ">>> 开始第 ${current_command_index} / ${total_commands} 轮实验..."
    echo ">>> 参数: ${params}"
    
    # --- 步骤 1: 在指定范围内动态选择空闲GPU ---
    echo "[INFO] 正在指定的GPU列表 [${AVAILABLE_GPUS}] 中寻找最空闲的GPU..."
    # 从nvidia-smi的输出中，只选择我们指定的GPU行，然后再排序
    BEST_GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | \
               grep -E "^($(echo ${AVAILABLE_GPUS} | sed 's/ /|/g'))" | \
               sed 's/,//g' | sort -k2n | head -n1 | awk '{print $1}')

    if [[ -z "$BEST_GPU" ]]; then
        echo "[WARNING] 在指定列表 [${AVAILABLE_GPUS}] 中无法找到可用的GPU，将默认使用列表中的第一个GPU。"
        BEST_GPU=$(echo ${AVAILABLE_GPUS} | awk '{print $1}')
        if [[ -z "$BEST_GPU" ]]; then # 如果列表为空，则使用0
            BEST_GPU=0
        fi
    fi
    echo "[INFO] 自动选择GPU: ${BEST_GPU}"

    # --- 步骤 2: 清理旧文件 ---
    echo "[INFO] 正在清理旧的实验目录..."
    if [ -d "$MIA_DATA_DIR" ]; then rm -f ${MIA_DATA_DIR}/*; fi
    if [ -d "$MODEL_SAVE_DIR" ]; then rm -rf ${MODEL_SAVE_DIR}/*; fi
    echo "[INFO] 清理完成。"

    # --- 步骤 3: 执行主流程 ---
    # 假设 example_kancd.py 会完成所有 unlearning 和 MIA 评估
    CMD="CUDA_VISIBLE_DEVICES=${BEST_GPU} python ${params}"
    echo "[INFO] 正在运行: ${CMD}"
    eval ${CMD} > ${LOG_FILE} 2>&1
    echo "[INFO] 实验流程运行完成。"
    
    # --- 步骤 4: 调用Python脚本进行结果解析和汇总 ---
    echo "[INFO] 正在调用Python脚本解析结果..."
    # 将参数字符串作为参数传递给Python脚本
    python parse_results.py --log_file ${LOG_FILE} --summary_file ${RESULT_SUMMARY_FILE} --params_str "${params}"

done

echo -e "\n######################################################################"
echo "###      所有实验已完成！最终结果汇总在 ${RESULT_SUMMARY_FILE}      ###"
echo "######################################################################"