import gradio as gr
import ollama

def chat_fn(user_input, chat_history):
    messages = [{"role": "system", "content": "You are a friendly assistant at NLB d.d. Bank."}]
    messages += chat_history 
    user_msg = {"role": "user", "content": user_input}
    messages.append(user_msg)
    
    response = ollama.chat(model="llama2", messages=messages)
    assistant_msg = {"role": "assistant", "content": response['message']['content']}
    
    chat_history = chat_history + [user_msg, assistant_msg]
    
    return "", chat_history, chat_history

with gr.Blocks() as demo:
    gr.Markdown("# Plain LLM\nModel: Llama2")
    chatbot = gr.Chatbot(type="messages")
    msg = gr.Textbox(placeholder="Type your message here...")
    state = gr.State(value=[])  
    msg.submit(
        fn=chat_fn,
        inputs=[msg, state],
        outputs=[msg, chatbot, state]
    )

demo.launch()
