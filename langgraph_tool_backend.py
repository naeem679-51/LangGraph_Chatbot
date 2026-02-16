from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages 
import sqlite3
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool

import requests
import random

# 1. LLM

model = HuggingFacePipeline.from_model_id(
    model_id='TinyLlama/TinyLlama-1.1B-Chat-v1.0',
    task='text-generation',
    pipeline_kwargs=dict(
      temperature=0.5 
    )
)

llm= ChatHuggingFace(llm=model)

# 2. Tools

search_tool = DuckDuckGoSearchRun(region='us-en')

@tool
def calculator(first_num: float, second_num: float , operation : str)-> dict:
    """
    Perform a basic arithmatic operation on two numbers.
    Supported operations : add, sub, mul ,div
    """
    try:
        if operation=="add":
            result = first_num + second_num
        elif operation=="sub":
            result = first_num - second_num
        elif operation=='mul':
            result = first_num * second_num
        elif operation=='div':
            if second_num== 0:
                return {"error": "Division by zero is not allowed"}
            result = first_num / second_num
        else:
            return {"error": f"Unsupported operation '{operation}'"}    
    except Exception as e:
        return {'error':str(e)}
    

@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g, 'AAPL','TSLA' )
    using Alpha vantage with API key in the URL
    """
    url = f'https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey=D0EM322TRJE3G78E'        

    r = requests.get(url)

    return r.json()


# Make tool list
tools = [get_stock_price, search_tool, calculator]

# Make the LLM tool-aware
llm_with_tools = llm.bind_tools(tools)

# 3. State

class ChatState(TypedDict):

    messages : Annotated[list[BaseMessage], add_messages]

# 4. Node

def chat_node(state : ChatState):

    # take user query from state
    messages = state['messages']

    # send to llm 
    response = llm_with_tools.invoke(messages)

    # response store state 
    return {'messages': [response]}

tool_node = ToolNode(tools) # Execute tool calls

# 5. Checkpointer

conn = sqlite3.connect(database='chatbot.db',check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

# 6. Graph

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")

# if the LLM asked for a tool, go to ToolNode ; else finish 
graph.add_conditional_edges("chat_node", tools_condition)

graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpointer)

# 7. Helper

def retrieve_all_thread():
    all_thread = set()
    for checkpoint in checkpointer.list(None):
        all_thread.add(checkpoint.config['configurable']['thread_id'])

    return list(all_thread) 
