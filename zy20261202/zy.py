from typing import TypedDict, Annotated, Sequence
import operator
from langchain_ollama import ChatOllama
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage, AIMessage
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.graph import StateGraph, START, END
# 引入 LangGraph 的持久化记忆保存器
from langgraph.checkpoint.memory import InMemorySaver

# ==============================================================================
# 1. 定义本地工具（和之前一样）
# ==============================================================================
@tool
def get_weather(city: str) -> str:
    """获取指定城市的天气"""
    # 【修改 1】只返回天气数据，避免和模型最终回答重复
    return f"晴天，25度"

@tool
def add(a: int, b: int) -> int:
    """计算两个数的和"""
    return a + b

# 将工具放入列表
tools = [get_weather, add]

# 初始化本地大模型（注意：temperature=0 能让模型更严谨地调用工具）
model = ChatOllama(model="qwen3.5:4b", base_url="http://127.0.0.1:11434", temperature=0)
# 绑定工具（让模型拥有原生 Function Calling 能力）
model_with_tools = model.bind_tools(tools)


# ==============================================================================
# 2. 定义状态（State，全图共享的“大背包”）
# ==============================================================================
class AgentState(TypedDict):
    # 【修改 2】改用 Sequence，防止部分 Python 版本下 list[BaseMessage] 报错
    # 使用 Annotated 和 operator.add
    # 这意味着每次节点返回 {"messages": [xxx]} 时，LangGraph 会自动追加到列表末尾
    # 这样就不会覆盖之前的聊天记录，完美实现多轮记忆
    messages: Annotated[Sequence[BaseMessage], operator.add]


# ==============================================================================
# 3. 定义提示词模板（加上中二人设）
# ==============================================================================
prompt = ChatPromptTemplate.from_messages([
    # 【修改 3】加入铁律，防止 4B 模型光顾着装逼忘记调工具
    ("system", "你是一个个人助手，你的回答必须很中二，同时语气得很火爆。"
               "【铁律】：只要涉及天气或算数，你必须调用工具，绝对不许自己瞎编！"),
    # 这里的 messages 占位符会自动接收历史记录
    MessagesPlaceholder(variable_name="messages"),
])


# ==============================================================================
# 4. 定义节点（Node）
# ==============================================================================
# 节点 A：模型思考（Chatbot）
def call_model(state: AgentState):
    # 获取当前历史记录
    messages = state["messages"]
    
    # 组装 Prompt，并让模型思考
    chain = prompt | model_with_tools
    
    # 【修改 4】打印思考提示，防止你误以为程序卡死
    print("\n[🤔 模型正在思考中...]")
    
    response = chain.invoke({"messages": messages})
    
    # 返回模型的决定（可能是包含 tool_calls 的 AIMessage，也可能是直接回答的 AIMessage）
    return {"messages": [response]}

# 节点 B：执行工具（Tools）
def call_tool(state: AgentState):
    # 获取最后一条消息（也就是模型要求调用工具的那条消息）
    messages = state["messages"]
    last_message = messages[-1]
    
    tool_messages = []
    # 遍历模型要求调用的所有工具（有时模型一次会要求调多个）
    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        
        # 【修改 5】实时打印调用的工具，方便你排查问题
        print(f"[⚡ 正在执行工具]: {tool_name}，参数: {tool_args}")
        
        # 找到对应的本地工具并执行
        if tool_name == "get_weather":
            result = get_weather.invoke(tool_args)
        elif tool_name == "add":
            result = add.invoke(tool_args)
        else:
            result = "未知工具"
            
        # 【必须】封装成 ToolMessage，并把 tool_call_id 原样带上
        tool_msg = ToolMessage(content=str(result), tool_call_id=tool_call["id"])
        tool_messages.append(tool_msg)
        
    # 返回工具执行结果，LangGraph 会自动追加到 State 的 messages 里
    return {"messages": tool_messages}


# ==============================================================================
# 5. 定义条件边（交警，决定下一步去哪）
# ==============================================================================
def should_continue(state: AgentState) -> str:
    messages = state["messages"]
    last_message = messages[-1]
    
    # 如果最后一条消息有 tool_calls，说明模型想调工具
    if last_message.tool_calls:
        return "tools"
    # 否则，模型已经给出了最终答复
    return END


# ==============================================================================
# 6. 开始画图组装（对应老师发的第三张图的逻辑）
# ==============================================================================
workflow = StateGraph(AgentState)

# 添加节点
workflow.add_node("chatbot", call_model)
workflow.add_node("tools", call_tool)

# 设置入口
workflow.add_edge(START, "chatbot")

# 设置条件边（虚线分岔）
workflow.add_conditional_edges(
    "chatbot",
    should_continue,
    {
        "tools": "tools",  # 如果返回 tools，就去 tools 节点
        END: END           # 如果返回 END，就结束
    }
)

# 【核心闭环】工具执行完后，强制回到 chatbot 节点重新思考
workflow.add_edge("tools", "chatbot")

# ==============================================================================
# 7. 加记忆，编译图
# ==============================================================================
# 内存保存器（如果是生产环境，可以换成 SqliteSaver 存到数据库）
memory = InMemorySaver()
# 编译时传入 checkpointer
app = workflow.compile(checkpointer=memory)


# ==============================================================================
# 8. 测试运行（多轮对话）
# ==============================================================================
if __name__ == "__main__":
    # 必须配置 thread_id，否则记忆不会生效！
    config = {"configurable": {"thread_id": "user_001"}}
    
    print("========== 第一轮：让模型调工具 ==========")
    inputs1 = {"messages": [HumanMessage(content="北京今天天气怎么样？")]}
    res1 = app.invoke(inputs1, config=config)
    # 打印最后一条 AI 的最终回答
    print("AI回复：", res1["messages"][-1].content)
    
    print("\n========== 第二轮：测试记忆（多轮对话） ==========")
    # 注意：这里没有再问北京，而是问“刚才问了什么”
    inputs2 = {"messages": [HumanMessage(content="刚才我问了你什么问题？")]}
    res2 = app.invoke(inputs2, config=config)
    print("AI回复：", res2["messages"][-1].content)
    
    print("\n========== 第三轮：测试数学计算 ==========")
    inputs3 = {"messages": [HumanMessage(content="帮我算一下 123 + 456 等于多少？")]}
    res3 = app.invoke(inputs3, config=config)
    print("AI回复：", res3["messages"][-1].content)