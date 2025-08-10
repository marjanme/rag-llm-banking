import gradio as gr
from graph import graph, initial_state  

def chat_fn(user_input, state):
    state = state or initial_state()
    state["user_query"] = user_input
    result = graph.invoke(state, context={'system_prompt': None})
    state["messages"] = result["messages"]
    chat_history = []
    for i in range(0, len(result["messages"]), 2):
        user_msg = result["messages"][i]["content"]
        assistant_msg = result["messages"][i + 1]["content"] if i + 1 < len(result["messages"]) else ""
        chat_history.append((user_msg, assistant_msg))
    return "", chat_history, state

with gr.Blocks() as demo:
    gr.Markdown("# RAG LLM Chatbot (LangGraph-powered)\nModel: Llama2")
    chatbot = gr.Chatbot()
    msg = gr.Textbox(label="Your message (type and press Enter)")
    state = gr.State(initial_state())

    msg.submit(chat_fn, [msg, state], [msg, chatbot, state])

demo.launch()
