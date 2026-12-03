from typing import TypedDict, Annotated, Literal
import operator
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.memory import InMemorySaver

# ==============================================================================
# 1. 定义工具（研究生们的“专属技能”）
# ==============================================================================
@tool
def search_literature(keyword: str) -> str:
    """文献检索工具：输入关键词，返回相关的学术文献摘要。"""
    if "大模型" in keyword or "LLM" in keyword:
        return "【文献摘要】：大模型（LLM）在自然语言处理领域取得突破，具备强大的上下文学习能力..."
    elif "强化学习" in keyword:
        return "【文献摘要】：强化学习（RL）通过与环境的交互来学习最优策略，在游戏和机器人控制中表现出色..."
    else:
        return f"【文献摘要】：关于 '{keyword}' 的研究目前有很多，但需要进一步筛选核心期刊。"

@tool
def analyze_data(data_str: str) -> str:
    """数据分析工具：输入一组用逗号分隔的数字，计算它们的平均值。"""
    try:
        nums = [float(x.strip()) for x in data_str.split(",")]
        avg = sum(nums) / len(nums)
        return f"【数据报告】：成功分析 {len(nums)} 个数据点，计算得出平均值为 {avg:.2f}。"
    except Exception as e:
        return f"【数据报告】：数据格式错误，无法计算。报错信息：{e}"

# ==============================================================================
# 2. 定义主从模式的全局状态
# ==============================================================================
class AgentState(MessagesState):
    next_worker: str 

# ==============================================================================
# 3. 初始化大模型
# ==============================================================================
supervisor_model = ChatOllama(
    model="qwen3.5:4b", base_url="http://127.0.0.1:11434", temperature=0
)
worker_model = ChatOllama(
    model="qwen3.5:4b", base_url="http://127.0.0.1:11434", temperature=0.7
)

# ==============================================================================
# 4. 定义主节点（导师 Supervisor）
# ==============================================================================
def supervisor_node(state: AgentState):
    print("\n[👨‍🏫 导师正在审阅...]")
    
    system_prompt = """你是一个严谨的学术导师。
    1. 如果用户要求查资料，请只回答：literature_researcher
    2. 如果用户要求算数据，请只回答：data_analyst
    3. 如果用户的问题已经被回答（看看聊天记录里是不是已经有结果了），请只回答：FINISH
    
    注意：你只能输出上述三个词之一，不要输出任何标点符号或额外的解释！"""
    
    messages = [("system", system_prompt)] + state["messages"]
    response = supervisor_model.invoke(messages)
    decision = response.content.strip()
    
    # 【核心修复】防止小模型乱输出，强制纠正
    if "literature" in decision:
        decision = "literature_researcher"
    elif "data" in decision:
        decision = "data_analyst"
    else:
        decision = "FINISH"
        
    print(f"[👨‍🏫 导师决定]: {decision}")
    return {"next_worker": decision, "messages": [response]}

# ==============================================================================
# 5. 定义从节点（研究生们干活）
# ==============================================================================
def literature_node(state: AgentState):
    print("\n[📚 文献综述员正在查阅数据库...]")
    worker_with_tools = worker_model.bind_tools([search_literature])
    
    # 仅仅把历史记录传进去
    response = worker_with_tools.invoke(state["messages"])
    
    if response.tool_calls:
        # 【核心修复】用标准 ToolMessage 并带上 ID，且按顺序返回
        new_messages = [response]
        for tool_call in response.tool_calls:
            result = search_literature.invoke(tool_call["args"])
            print(f"[📚 检索结果: {result}]")
            new_messages.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))
        
        # 工具调用完成后，再让模型自己总结一份报告（不立刻回导师）
        final_response = worker_with_tools.invoke(state["messages"] + new_messages)
        new_messages.append(final_response)
        
        return {"messages": new_messages}
    
    return {"messages": [response]}

def data_node(state: AgentState):
    print("\n[🧮 数据分析员正在跑 SPSS...]")
    worker_with_tools = worker_model.bind_tools([analyze_data])
    
    response = worker_with_tools.invoke(state["messages"])
    
    if response.tool_calls:
        new_messages = [response]
        for tool_call in response.tool_calls:
            result = analyze_data.invoke(tool_call["args"])
            print(f"[🧮 计算结果: {result}]")
            new_messages.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))
            
        final_response = worker_with_tools.invoke(state["messages"] + new_messages)
        new_messages.append(final_response)
        
        return {"messages": new_messages}
    
    return {"messages": [response]}

# ==============================================================================
# 6. 定义路由条件边
# ==============================================================================
def route_worker(state: AgentState) -> Literal["literature_researcher", "data_analyst", "__end__"]:
    if state["next_worker"] == "literature_researcher":
        return "literature_researcher"
    elif state["next_worker"] == "data_analyst":
        return "data_analyst"
    else:
        return END

# ==============================================================================
# 7. 组装主从模式图
# ==============================================================================
workflow = StateGraph(AgentState)

workflow.add_node("supervisor", supervisor_node)
workflow.add_node("literature_researcher", literature_node)
workflow.add_node("data_analyst", data_node)

workflow.add_edge(START, "supervisor")

workflow.add_conditional_edges(
    "supervisor",
    route_worker,
    {
        "literature_researcher": "literature_researcher",
        "data_analyst": "data_analyst",
        END: END
    }
)

workflow.add_edge("literature_researcher", "supervisor")
workflow.add_edge("data_analyst", "supervisor")

memory = InMemorySaver()
app = workflow.compile(checkpointer=memory)

# ==============================================================================
# 8. 测试运行
# ==============================================================================
if __name__ == "__main__":
    config = {"configurable": {"thread_id": "student_001"}}
    
    print("========== 测试一：让文献综述员查资料 ==========")
    res1 = app.invoke({"messages": [HumanMessage(content="导师，帮我查一下大模型（LLM）的最新研究背景。")]}, config=config)
    print("\n👉 最终回复：", res1["messages"][-1].content)
    
    print("\n========== 测试二：让数据分析员算数据 ==========")
    res2 = app.invoke({"messages": [HumanMessage(content="帮我分析一下这组实验数据：10.5, 12.0, 11.2, 13.5, 9.8")]}, config=config)
    print("\n👉 最终回复：", res2["messages"][-1].content)