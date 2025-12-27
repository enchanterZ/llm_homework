import os
import json
import re
# --- 【关键修改】设置国内镜像环境变量 ---
# 这行代码必须放在 import datasets 之前！
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

from datasets import load_dataset

# 1. 设置参数
SFT_COUNT = 2000   # SFT 数据量
DPO_COUNT = 500    # DPO 数据量
CACHE_DIR = "./data/hf_cache" # 指定缓存目录，防止把根目录撑爆

print("🚀 正在通过国内镜像 (hf-mirror.com) 下载 DiffusionDB 数据...")
print("提示：第一次运行可能需要几分钟下载数据，请耐心等待...")

try:
    # 我们使用 '2m_first_10k' 子集，这是官方提供的一个小切片，非常适合教学
    dataset = load_dataset('poloclub/diffusiondb', '2m_first_10k', split='train', cache_dir=CACHE_DIR)
except Exception as e:
    print("\n❌ 下载失败！可能的原因：")
    print("1. 服务器没联网")
    print("2. 缺少依赖。请尝试在终端运行: pip install hf_transfer")
    print(f"详细报错信息: {e}")
    exit()

print(f"✅ 原始数据下载完成，共 {len(dataset)} 条，开始清洗与格式化...")

sft_data = []
dpo_data = []

# 清洗函数：去除多余空格和乱码
def clean_prompt(text):
    if not text: return ""
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# 模拟用户输入：截取Prompt的前面一小部分作为“简短描述”
def make_short_input(long_prompt):
    # 策略：取前 3-6 个单词，或者前 20 个字符
    words = long_prompt.split(',')
    # 取第一个短语作为输入（比如 "A cat"）
    short = words[0].strip()
    # 如果太短，就硬截取前20个字符
    if len(short) < 5: 
        short = long_prompt[:20]
    return short

# 遍历数据
valid_count = 0
# 我们设置一个最大长度限制，太长的Prompt如果不清洗干净容易报错
MAX_LEN = 500 
MIN_LEN = 30

for item in dataset:
    # DiffusionDB 的字段通常是 'prompt'
    long_prompt = clean_prompt(item['prompt'])
    
    # 过滤掉质量差的数据
    if len(long_prompt) < MIN_LEN or len(long_prompt) > MAX_LEN:
        continue
        
    short_input = make_short_input(long_prompt)
    
    # --- 构造 SFT 数据 ---
    # 任务：输入简短描述 -> 输出长Prompt
    sft_entry = {
        "instruction": "Design a detailed image generation prompt based on the user's short description.",
        "input": short_input,
        "output": long_prompt
    }
    
    # --- 构造 DPO 数据 ---
    # Chosen (好): 原版高质量Prompt
    # Rejected (坏): 我们人工构造一个很烂的回复（直接复读或者加垃圾词）
    dpo_entry = {
        "instruction": "Design a detailed image generation prompt based on the user's short description.",
        "input": short_input,
        "chosen": long_prompt,
        "rejected": short_input + ", low quality, bad anatomy, blurry, jpeg artifacts."
    }
    
    # 分配数据
    if valid_count < SFT_COUNT:
        sft_data.append(sft_entry)
    elif valid_count < SFT_COUNT + DPO_COUNT:
        dpo_data.append(dpo_entry)
    else:
        break # 数量够了就停止
    
    valid_count += 1

# 确保 data 目录存在
os.makedirs("data", exist_ok=True)

# 保存文件
with open("data/sft_data.json", "w", encoding="utf-8") as f:
    json.dump(sft_data, f, ensure_ascii=False, indent=4)

with open("data/dpo_data.json", "w", encoding="utf-8") as f:
    json.dump(dpo_data, f, ensure_ascii=False, indent=4)

print(f"\n🎉 处理完成！")
print(f"SFT数据: {len(sft_data)} 条 -> 已覆盖 data/sft_data.json")
print(f"DPO数据: {len(dpo_data)} 条 -> 已覆盖 data/dpo_data.json")
print("下一步：请直接运行 SFT 微调指令。")