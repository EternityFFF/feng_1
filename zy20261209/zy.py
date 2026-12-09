import os
from typing import Annotated
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, ToolRuntime
from langgraph.types import Command
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from typing_extensions import TypedDict

# ==============================================================================
# 1. 初始化本地大模型
# ==============================================================================
# 针对 4B 小模型，temperature=0 能保证它不乱发散，严格按格式输出
model = ChatOllama(model="qwen3.5:4b", base_url="http://127.0.0.1:11434", temperature=0)

# ==============================================================================
# 2. 定义基础底层工具（给专家用的）
# ==============================================================================
@tool
def query_database(sql_query: str) -> str:
    """根据 SQL 查询语句，返回数据库结果。"""
    if "department = 1" in sql_query or "部门" in sql_query:
        return "查询结果：张三(工号001), 李四(工号002), 王五(工号003)"
    return "未找到匹配的数据。"

@tool
def calculate_average(numbers: str) -> str:
    """计算一组数字的平均值，数字用逗号分隔。"""
    try:
        nums = [float(x) for x in numbers.split(",")]
        return f"平均值是: {sum(nums)/len(nums):.2f}"
    except Exception as e:
        return f"计算失败: {e}"

# ==============================================================================
# 3. 定义官方标准的中间件
# ==============================================================================
@wrap_tool_call
def log_tool_middleware(request, handler):
    """日志中间件：拦截所有主/从智能体的工具调用"""
    tool_name = request.tool_call["name"]
    print(f"\n[⚙️ 中间件拦截] 正在调用工具: {tool_name}")
    try:
        result = handler(request)
        print(f"[⚙️ 中间件拦截] 工具执行成功！")
        return result
    except Exception as e:
        print(f"[⚙️ 中间件拦截] 工具执行失败: {e}")
        raise e

# ==============================================================================
# 4. 创建从智能体（Sub-Agents / 专家）
# ==============================================================================
# 专家只负责干活，挂载中间件
sql_expert = create_agent(
    model,
    tools=[query_database],
    system_prompt="你是 SQL 专家，请调用 query_database 工具查询数据，必须如实返回数据库的结果，不要自己编造。",
    middleware=[log_tool_middleware]
)

math_expert = create_agent(
    model,
    tools=[calculate_average],
    system_prompt="你是数学专家，请调用 calculate_average 工具进行精确计算，必须返回计算结果。",
    middleware=[log_tool_middleware]
)

# ==============================================================================
# 5. 把专家包装成主智能体的“工具”
# ==============================================================================
# 注意 Docstring，这是告诉主智能体什么时候该派发任务的关键
@tool
def delegate_to_sql_expert(question: str) -> str:
    """当用户需要查数据库（如查员工信息）时，把任务交给 SQL 专家。"""
    print("\n[👨‍💼 主智能体] 正在向 SQL 专家派发任务...")
    res = sql_expert.invoke({"messages": [HumanMessage(content=question)]})
    return str(res["messages"][-1].content)

@tool
def delegate_to_math_expert(question: str) -> str:
    """当用户需要计算数字、求平均值时，把任务交给数学专家。"""
    print("\n[👨‍💼 主智能体] 正在向数学专家派发任务...")
    # 【核心考点】子智能体没有主对话的记忆，必须给自包含的 prompt
    # 我们强行在 prompt 里加上约束
    enhanced_prompt = f"这是一个需要精确计算的独立任务：{question}"
    res = math_expert.invoke({"messages": [HumanMessage(content=enhanced_prompt)]})
    return str(res["messages"][-1].content)

# ==============================================================================
# 6. 定义主智能体的状态（融合老师的大背包思想）
# ==============================================================================
class MasterState(TypedDict):
    messages: Annotated[list, add_messages]
    # 你可以在这里加上老师文件里的 todos，这里演示精简版

# ==============================================================================
# 7. 创建主智能体（Master）图
# ==============================================================================
# 主智能体同样挂载中间件
master_model = model.bind_tools([delegate_to_sql_expert, delegate_to_math_expert])
master_tool_node = ToolNode([delegate_to_sql_expert, delegate_to_math_expert])

MASTER_PROMPT = """你是任务调度主代理。
你没有直接操作数据库和算数的能力，你必须调用工具来完成用户的任务。
遇到查数据，调用 delegate_to_sql_expert。
遇到算数字，调用 delegate_to_math_expert。
每次只调用一个工具。收集专家的结果并整理，最后用中文给用户最终答案。"""

def master_node(state: MasterState):
    response = master_model.invoke(
        [SystemMessage(content=MASTER_PROMPT), *state["messages"]]
    )
    return {"messages": [response]}

def route(state: MasterState) -> str:
    """判断是否需要继续调用工具"""
    last_msg = state["messages"][-1]
    if getattr(last_msg, "tool_calls", None):
        return "tools"
    return "finish"

# 组装图
builder = StateGraph(MasterState)
builder.add_node("master", master_node)
builder.add_node("tools", master_tool_node)

builder.add_edge(START, "master")
builder.add_edge("tools", "master")
builder.add_conditional_edges("master", route, {"tools": "tools", "finish": END})

# 主图编译（这里没有挂 checkpointer 是因为老师原代码演示不需要长期记忆）
graph = builder.compile()

# ==============================================================================
# 8. 测试运行（模拟真实复杂业务）
# ==============================================================================
if __name__ == "__main__":
    # 这个测试用例故意包含了“查数据 -> 算平均数”两个步骤，测试路由能力
    question = "帮我查一下部门编号为1的员工有哪些，然后把这些员工的工号数量算个平均值（假设有3个工号）。"
    
    print(f"用户提问: {question}\n")
    print("================ 开始执行 ================")
    
    # 使用 stream 模式，实时观察内部的流转（老师强调的观察节点状态）
    for event in graph.stream(
        {"messages": [HumanMessage(content=question)]},
        stream_mode="updates"
    ):
        for node_name, update in event.items():
            if "messages" in update:
                msg = update["messages"][-1]
                # 如果模型决定调用工具
                if getattr(msg, "tool_calls", None):
                    for call in msg.tool_calls:
                        print(f"  -> [{node_name}] 决定调用工具: {call['name']}")
                # 如果是工具返回的结果
                elif getattr(msg, "type", "") == "tool":
                    print(f"  <- [{node_name}] 工具返回结果")
                # 如果是最终的回复
                else:
                    print(f"\n================ 最终输出 ================")
                    print(msg.content)