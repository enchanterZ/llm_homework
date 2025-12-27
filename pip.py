# 创建一个 download.py
from modelscope import snapshot_download
model_dir = snapshot_download('qwen/Qwen2.5-7B-Instruct', cache_dir='./models')
print(f"模型下载到了: {model_dir}")