from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages 
import sqlite3
from dotenv import load_dotenv

load_dotenv()

class ChatState(TypedDict):

    messages : Annotated[list[BaseMessage], add_messages]

model = HuggingFacePipeline.from_model_id(
    model_id='Qwen/Qwen2.5-0.5B-Instruct',
    task='text-generation',
    pipeline_kwargs=dict(
      temperature=0.5 
    )
)

llm= ChatHuggingFace(llm=model)

def chat_node(state : ChatState):

    # take user query from state
    messages = state['messages']

    # send to llm 
    response = llm.invoke(messages)

    # response store state 
    return {'messages': [response]}

conn = sqlite3.connect(database='chatbot.db',check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

graph = StateGraph(ChatState)

# add node
graph.add_node('chat_node', chat_node)

graph.add_edge(START,'chat_node')
graph.add_edge('chat_node',END)

chatbot = graph.compile(checkpointer=checkpointer) 


def retrieve_all_thread():
    all_thread = set()
    for checkpoint in checkpointer.list(None):
        all_thread.add(checkpoint.config['configurable']['thread_id'])

    return list(all_thread)  

   