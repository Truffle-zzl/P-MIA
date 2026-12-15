#parse_results.py
import re
import argparse

def extract_section(log_content, start_pattern, end_patterns):
    """
    从日志内容中提取一个完整的块。
    """
    try:
        # 找到块的开始位置
        start_index = log_content.index(start_pattern)
        
        # 寻找最近的结束位置
        end_index = len(log_content)
        for pattern in end_patterns:
            try:
                # 在开始位置之后寻找
                current_end_index = log_content.index(pattern, start_index)
                if current_end_index < end_index:
                    end_index = current_end_index
            except ValueError:
                continue # 没找到这个结束模式，继续找下一个
                
        return log_content[start_index:end_index].strip()
    except ValueError:
        return f"[{start_pattern.strip()}: 未提取到结果]"


def parse_log_and_summarize(log_file, summary_file, params_str):
    """
    读取日志文件，解析关键信息，并追加到汇总文件。
    """
    try:
        with open(log_file, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
    except FileNotFoundError:
        print(f"[ERROR] 日志文件 {log_file} 未找到。")
        return

    # --- 1. 提取 Model Predictions ---
    model_pred_match = re.search(r"Evaluating fold 0 on test set.*?Fold 0 Test AUC:.*?\nTest predictions saved to:.*?/original/.*?", content, re.DOTALL)
    if model_pred_match:
        auc_match = re.search(r"Fold 0 Test AUC: ([\d\.]+)", model_pred_match.group(0))
        if auc_match:
            model_predictions = auc_match.group(0) # 提取整行
        else:
            model_predictions = "未找到Original模型的预测结果"
    else:
        model_predictions = "未找到Original模型的预测结果"
        
    # --- 2. 提取 Utility Predictions ---
    utility_match = re.search(r"--- Evaluating Unlearned Model Utility ---(.*?)(?===|=)", content, re.DOTALL)
    if utility_match:
        utility_predictions = utility_match.group(1).strip()
    else:
        utility_predictions = "未找到Utility Check的结果"
        
    # --- 3. 提取 MIA Results ---
    mia_start_pattern = "Starting Membership Inference Attack Evaluation"
    try:
        mia_block_start_index = content.index(mia_start_pattern)
        mia_full_block = content[mia_block_start_index:]
        
        original_mia = extract_section(mia_full_block, "### 评估对象 1:", ["### 评估对象 2:", "### 评估对象 3:"])
        retrained_mia = extract_section(mia_full_block, "### 评估对象 2:", ["### 评估对象 1:", "### 评估对象 3:"])
        unlearned_mia = extract_section(mia_full_block, "### 评估对象 3:", ["### 评估对象 1:", "### 评估对象 2:"])

    except ValueError:
        original_mia = "[MIA-Original: 未提取到结果]"
        retrained_mia = "[MIA-Retrained: 未提取到结果]"
        unlearned_mia = "[MIA-Unlearned: 未提取到结果]"

    # --- 4. 写入汇总文件 ---
    with open(summary_file, 'a', encoding='utf-8') as f:
        f.write("======================================================================\n")
        f.write(f"实验参数: {params_str}\n")
        f.write(f"实验完成时间: (see log)\n") # 时间戳可以从日志里再提取，这里简化
        f.write("======================================================================\n\n")
        
        f.write("********** Model Predictions (Original Model Test) **********\n")
        f.write(f"{model_predictions}\n\n")
        
        f.write("********** Utility Predictions (Unlearned Model on Retain Set) **********\n")
        f.write(f"{utility_predictions}\n\n")
        
        f.write("------------------------- MIA Results -------------------------\n")
        f.write(f"{original_mia}\n\n")
        f.write(f"{retrained_mia}\n\n")
        f.write(f"{unlearned_mia}\n\n")

    print(f"[SUCCESS] 本轮结果已追加到 {summary_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="从日志文件解析实验结果并汇总。")
    parser.add_argument('--log_file', type=str, required=True, help="输入的日志文件名。")
    parser.add_argument('--summary_file', type=str, required=True, help="要追加写入的汇总文件名。")
    parser.add_argument('--params_str', type=str, required=True, help="当前实验的参数字符串。")
    args = parser.parse_args()
    
    parse_log_and_summarize(args.log_file, args.summary_file, args.params_str)
