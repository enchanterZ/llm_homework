import json
import os

# 确保data目录存在
os.makedirs("data", exist_ok=True)

# --- 1. 构造 SFT 数据 (Instruction, Input, Output) ---
# 场景：把简单的词扩写成 Midjourney 提示词
sft_data = [
    {
        "instruction": "将以下简单的描述扩写为高质量的文生图提示词。",
        "input": "一只猫",
        "output": "A close-up portrait of a fluffy cat, cinematic lighting, 8k resolution, highly detailed fur, bokeh background, trending on artstation."
    },
    {
        "instruction": "将以下简单的描述扩写为高质量的文生图提示词。",
        "input": "赛博朋克城市",
        "output": "Cyberpunk city street at night, neon lights, rain reflections, futuristic skyscrapers, flying cars, volumetric fog, realistic texture, unreal engine 5 render."
    }
    # ... 实际项目中这里要有几百上千条
]

# --- 2. 构造 DPO 数据 (Instruction, Input, Chosen, Rejected) ---
# 场景：告诉模型哪个扩写更好
dpo_data = [
    {
        "instruction": "将以下简单的描述扩写为高质量的文生图提示词。",
        "input": "一个战士",
        "chosen": "Full body armor warrior, holding a glowing sword, heroic stance, battlefield background, smoke and fire, hyper-realistic, 4k.",
        "rejected": "Warrior, sword, big sword, bad anatomy, blurry, low quality, jpeg artifacts."
    }
]

# 保存文件
with open("data/sft_data.json", "w", encoding="utf-8") as f:
    json.dump(sft_data, f, ensure_ascii=False, indent=4)

with open("data/dpo_data.json", "w", encoding="utf-8") as f:
    json.dump(dpo_data, f, ensure_ascii=False, indent=4)

print("数据已生成在 data/ 目录下！")