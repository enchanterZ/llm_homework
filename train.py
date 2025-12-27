import gradio as gr
import time

# --- 核心逻辑部分 (这里就是所谓的“处理函数”) ---
def model_chat(message, history, image_file, temperature, top_p, max_tokens):
    """
    为了证明不是复读机，我会把你的输入加工一下再返回。
    后续我们要在这里接入真正的大模型。
    """
    
    # 1. 检查有没有图片
    image_status = "【无图片】"
    if image_file is not None:
        # image_file 是图片的路径
        image_status = "【已接收到图片】"

    # 2. 模拟模型正在“思考” (进度条效果)
    # 真正的模型运行需要时间，这里模拟 1 秒延迟
    time.sleep(1)

    # 3. 构造回复 (证明逻辑已通)
    # 如果是复读机，会直接返回 message。
    # 这里我们要返回一段不一样的文字：
    response = (
        f"系统报告：{image_status}\n"
        f"系统分析：我收到了你的指令“{message}”。\n"
        f"当前参数：温度设为 {temperature}, Max Tokens设为 {max_tokens}。\n"
        f"--------------------------------\n"
        f"（如果不显示这段话，说明代码没更新；如果显示了，说明逻辑通了！）"
    )
    
    return response

# --- 网页界面部分 (UI) ---
with gr.Blocks(title="多模态系统演示 v2.0") as demo:
    gr.Markdown("## VLM 多模态大模型交互系统 (逻辑修复版)")
    
    with gr.Row():
        # 左侧：聊天框
        with gr.Column(scale=2):
            chatbot = gr.Chatbot(height=600, label="对话历史")
        
        # 右侧：控制面板
        with gr.Column(scale=1):
            # 图片上传区
            image_input = gr.Image(type="filepath", label="上传图像 (Image)", height=300)
            
            # 参数调节区
            with gr.Group():
                temp_slider = gr.Slider(minimum=0.1, maximum=1.0, value=0.7, step=0.1, label="Temperature (随机性)")
                top_p_slider = gr.Slider(minimum=0.1, maximum=1.0, value=0.9, step=0.05, label="Top-P")
                token_slider = gr.Slider(minimum=128, maximum=2048, value=1024, step=128, label="Max Tokens")
                
                # 这里的 Checkbox 先放着，后面增加工作量用
                check_1 = gr.Checkbox(label="开启思维链 (CoT)")
                check_2 = gr.Checkbox(label="启用数据闭环记录")

    # 输入区域
    with gr.Row():
        msg_input = gr.Textbox(placeholder="请输入指令...", show_label=False, scale=4)
        submit_btn = gr.Button("发送 / Run", variant="primary", scale=1)
        clear_btn = gr.Button("清除", variant="secondary", scale=1)

    # --- 按钮绑定逻辑 ---
    # 当点击发送按钮时，执行 model_chat 函数
    submit_btn.click(
        fn=model_chat,  # 调用的函数
        inputs=[msg_input, chatbot, image_input, temp_slider, top_p_slider, token_slider], # 传入所有参数
        outputs=[msg_input, chatbot] # 这里必须使用 Gradio 特定的 ChatInterface 逻辑或者手动更新
    )
    
    # 修正：上面 ChatInterface 的逻辑比较复杂，为了让你立刻看到效果，
    # 我们用更直接的 respond 函数封装一下，适配 Chatbot 组件格式
    def respond(message, chat_history, image, temp, top_p, tokens):
        # 调用核心逻辑
        bot_message = model_chat(message, chat_history, image, temp, top_p, tokens)
        # 更新历史记录：追加 (用户输入, 机器回复)
        chat_history.append((message, bot_message))
        return "", chat_history # 返回空字符串清空输入框，返回新的聊天记录

    # 重新绑定正确的事件
    submit_btn.click(
        fn=respond,
        inputs=[msg_input, chatbot, image_input, temp_slider, top_p_slider, token_slider],
        outputs=[msg_input, chatbot]
    )
    
    # 回车键发送
    msg_input.submit(
        fn=respond,
        inputs=[msg_input, chatbot, image_input, temp_slider, top_p_slider, token_slider],
        outputs=[msg_input, chatbot]
    )
    
    # 清除按钮
    clear_btn.click(lambda: None, None, chatbot, queue=False)

# 启动
if __name__ == "__main__":
    demo.launch()