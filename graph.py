from typing_extensions import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, START, END
from operator import add
from retriever import Retriever
from generator import Generator
import warnings
warnings.filterwarnings("ignore", message="`encoder_attention_mask` is deprecated")



retriever = Retriever()
generator = Generator(model="llama2")


class ContextSchema(TypedDict):
    system_prompt: str | None
    rag_prompt_template: str | None

class Message(TypedDict):
    role: Literal['system', 'user', 'assistant']
    content: str
    num_tokens: int

class State(TypedDict):
    messages: Annotated[list[Message], add]
    user_query: str
    retrieved_records: str


def node_retrieval(state: State):
    retrieved_records = retriever.retrieve_relevant_records(state['user_query'])
    return {'retrieved_records':retrieved_records}

def node_generation(state: State, runtime: ContextSchema):
    rag_prompt, llm_response = generator.generate(query=state['user_query'],
                                      context=state['retrieved_records'],
                                      system_prompt=runtime.context['system_prompt'],
                                      temperature=0.3)
    return {'messages':[rag_prompt,llm_response]}


    

builder = StateGraph(State, contex_schema=ContextSchema)

builder.add_node(node_retrieval)
builder.add_node(node_generation)

builder.add_edge(START,'node_retrieval')
builder.add_edge('node_retrieval','node_generation')
builder.add_edge('node_generation', END)

def initial_state():
    return {"messages": [], "user_query": "", "retrieved_records": ""}

graph = builder.compile()






