import json
import matplotlib.pyplot as plt
import os

# 【修改这里】指向你新训练的 output 文件夹下的 trainer_state.json
# 如果你改了路径叫 dpo_checkpoint_v2，这里也要改
file_path = "/data1/users/zhuzirui/project0/llm/output/dpo_checkpoint_v2/trainer_state.json"

def plot_loss(json_path):
    if not os.path.exists(json_path):
        print(f"❌ 错误：找不到文件 {json_path}")
        return

    with open(json_path, 'r') as f:
        data = json.load(f)
    
    log_history = data.get("log_history", [])
    
    steps = []
    losses = []
    
    print(f"正在分析日志，共找到 {len(log_history)} 条记录...")

    for entry in log_history:
        # LLaMA-Factory 的 DPO 日志中，Key 可能是 'loss' 也可能是 'dpo_loss'
        if "loss" in entry:
            steps.append(entry["step"])
            losses.append(entry["loss"])
        elif "train_loss" in entry:
            # 兼容最后一条总结记录
            steps.append(entry["step"])
            losses.append(entry["train_loss"])
    
    if len(steps) < 2:
        print("⚠️ 警告：数据点太少（少于2个），无法画出连贯的曲线。")
        print("请检查训练脚本中的 --logging_steps 是否设置得太大了（建议设为 10 或 5）。")
        # 即使只有一个点也强行画出来给用户看
        if len(steps) == 1:
            print(f"只有一个点：Step {steps[0]}, Loss {losses[0]}")
    
    # 绘图
    plt.figure(figsize=(10, 6))
    plt.plot(steps, losses, label='DPO Training Loss', color='#1f77b4', linewidth=2, marker='o', markersize=4)
    
    plt.title(f'Training Loss Curve (Steps={len(steps)})', fontsize=16)
    plt.xlabel('Training Steps', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.3)
    
    save_path = "dpo_loss_chart.png"
    plt.savefig(save_path, dpi=300)
    print(f"✅ 图片已生成：{save_path}")

# 运行
plot_loss(file_path)