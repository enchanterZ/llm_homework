import os
import gc
import torch
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from sentence_transformers import SentenceTransformer, util

os.environ["CUDA_VISIBLE_DEVICES"] = "6"

# 模型路径
BASE_MODEL_PATH = "/data1/users/zhuzirui/project0/llm/models/qwen/Qwen2___5-7B-Instruct"
ADAPTER_PATH = "/data1/users/zhuzirui/project0/llm/output/dpo_checkpoint"

EMBEDDING_MODEL_PATH = "/data1/users/zhuzirui/project0/llm/models/all-MiniLM-L6-v2"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"



class RAGEngine:
    def __init__(self):
        self.embedder = None
        
        if not os.path.exists(EMBEDDING_MODEL_PATH):
            print(f" 找不到本地模型文件夹: {EMBEDDING_MODEL_PATH}")
           
            return
            
        
        try:
            self.embedder = SentenceTransformer(EMBEDDING_MODEL_PATH)
            self.knowledge_base = [
                "Cyberpunk city, neon lights, rain, volumetric fog, skyscrapers, 8k, unreal engine 5, detailed, sci-fi",
                "Studio ghibli style cat, vibrant colors, soft lighting, anime style, masterpiece, 4k, hayao miyazaki",
                "Medieval warrior, silver armor, battle scarred, dramatic lighting, oil painting, fantasy art, greg rutkowski",
                "Portrait of a girl, cinematic lighting, 85mm lens, sharp focus, photography, skin texture, realistic",
                "Surreal landscape, floating islands, dreamlike, dali style, vivid colors, fantasy world, intricate details"
            ]
            self.corpus_embeddings = self.embedder.encode(self.knowledge_base, convert_to_tensor=True)
           
        except Exception as e:
           
            self.embedder = None

    def search(self, query):
        if not self.embedder: return None
        hits = util.semantic_search(self.embedder.encode(query, convert_to_tensor=True), self.corpus_embeddings, top_k=1)
        return self.knowledge_base[hits[0][0]['corpus_id']]

rag_engine = RAGEngine()

# SFT+DPO
try:
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)
    
    base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_PATH, device_map="auto", torch_dtype=torch.float16, trust_remote_code=True)
  
    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    model.eval()
except Exception as e:
    model = None



def _model_inference(sys_prompt, user_prompt):
    if not model: return "系统错误：核心模型未加载"
    
    messages = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        ids = model.generate(
            **inputs, 
            max_new_tokens=600, 
            temperature=0.7,
            repetition_penalty=1.05
        )
    
    generated_ids = ids[0][len(inputs.input_ids[0]):]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True)
    
    del inputs, ids, generated_ids
    torch.cuda.empty_cache()
    
    return response

# 快速
def run_fast(user_input, style):
    sys_prompt = "You are a Prompt Engineer. Directly output the Stable Diffusion prompt."
    user_prompt = f"Convert '{user_input}' to {style} style prompt. Keep it concise."
    return _model_inference(sys_prompt, user_prompt)

# RAG+CoT
def run_full(user_input, style):
    rag_info = ""
    if rag_engine.embedder:
        ref = rag_engine.search(user_input)
        rag_info = f"\n[RAG Reference]: {ref}\n"
    elif rag_engine.embedder is None:
        rag_info = "\n(RAG disabled: Offline mode)\n"
    
    sys_prompt = "You are an expert Prompt Engineer. Analyze visual elements first."
    user_prompt = (
        f"Input: '{user_input}'\nStyle: {style}\n{rag_info}\n"
        "Provide:\n1. [Thinking Process]\n2. [Final Prompt]"
    )
    return _model_inference(sys_prompt, user_prompt)

# 对比模式
def run_compare(user_input, style):
    if not model: return "Error: Model not loaded."

    print(f"🔍 正在进行对比分析：{user_input}")
    
    sys_prompt = "You are a Prompt Engineer. Expand the user input into a detailed image generation prompt."
    formatted_input = f"Input: '{user_input}'\nStyle: {style}\nOutput the prompt only."

    #  运行基座模型
  
    print(" -> 正在运行基座模型...")
    with model.disable_adapter():
        base_output = _model_inference(sys_prompt, formatted_input)

    # 运行微调模型
    print(" -> 正在运行微调模型...")
    ft_output = _model_inference(sys_prompt, formatted_input)

    #  自动评价
   
    print(" -> 正在生成评价...")
    eval_sys = "You are an expert AI Art Critic. Compare the two prompts below concisely."
    eval_prompt = (
        f"Prompt A (Base Model): {base_output}\n\n"
        f"Prompt B (Finetuned Model): {ft_output}\n\n"
        "Task: 1. Briefly highlight the main differences. 2. Judge which one is better for Stable Diffusion generation and why."
    )
    eval_result = _model_inference(eval_sys, eval_prompt)

   
    return f"""### ⚔️ Model Comparison

#### 1. Base Model (Qwen2.5 Original)
> {base_output}

#### 2. Finetuned Model (DPO Optimized)
> {ft_output}

---
###  AI Evaluation Report
{eval_result}
"""

# 界面 
with gr.Blocks(title="Prompt Optimizer Offline") as demo:
    gr.Markdown("##  Prompt-Optimizer (DPO Finetuned)")
    gr.Markdown("注意：如果未上传 Embedding 模型，RAG 功能将自动禁用，但 SFT/DPO 功能正常。")
    
    with gr.Tabs():
        with gr.TabItem(" 快速生成"):
            with gr.Row():
                fast_in = gr.Textbox(label="Input", value="A cat")
                fast_style = gr.Dropdown(["Cinematic", "Anime"], label="Style", value="Anime")
                fast_btn = gr.Button("Generate")
            fast_out = gr.Markdown()
            fast_btn.click(run_fast, [fast_in, fast_style], fast_out)

        with gr.TabItem("优化 (CoT+RAG)"):
            with gr.Row():
                pro_in = gr.Textbox(label="Input", value="A warrior")
                pro_style = gr.Dropdown(["Cyberpunk", "Cinematic"], label="Style", value="Cinematic")
                pro_btn = gr.Button("Deep Optimize")
            pro_out = gr.Markdown()
            pro_btn.click(run_full, [pro_in, pro_style], pro_out)

        with gr.TabItem(" 效果对比 (Base vs Ours)"):
            gr.Markdown("此模式将对比 **原始 Qwen2.5** 与 **微调后的 DPO 模型** 的输出差异，并自动生成评价报告。")
            with gr.Row():
                comp_in = gr.Textbox(label="Input", value="Future city")
                comp_style = gr.Dropdown(["Photorealistic", "3D", "Oil Painting"], label="Style", value="Photorealistic")
                comp_btn = gr.Button("Run Comparison")
            comp_out = gr.Markdown()
            comp_btn.click(run_compare, [comp_in, comp_style], comp_out)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", share=False)