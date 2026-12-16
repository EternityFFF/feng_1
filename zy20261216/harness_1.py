# ==============================================================================
# 用 LangChain 官方中间件（Middleware）实现 Harness 风格的上下文压缩
# 对应老师 PPT 的三层渐进压缩管线：
#   ① 预处理（0 API）：工具结果裁剪 + 按轮次裁剪
#   ② 条件触发（1 API）：wrap_model_call 里超阈值时用 LLM 摘要旧历史
#   ③ 异常触发（1 API + 重试）：捕获 prompt_too_long 后强制压缩重试
# ==============================================================================
import copy
from typing import List

from langchain_core.messages import (
    BaseMessage, HumanMessage, SystemMessage, ToolMessage
)
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call, wrap_tool_call
from langgraph.types import Command

# ------------------------------------------------------------------------------
# 0. 压缩预算参数（对 qwen3.5:4b 的 32K 窗口，取 37% / 62% 作为软硬阈值）
# ------------------------------------------------------------------------------
SOFT_TOKEN_LIMIT = 12000       # 超过就触发 LLM 摘要（1 API）
HARD_TOKEN_LIMIT = 20000       # 超过必须紧急截断（0 API）
TOOL_RESULT_MAX_CHARS = 800    # 单个工具结果最多保留字符数
KEEP_RECENT_MESSAGES = 6       # 保留最近 N 条消息原样不动


# ------------------------------------------------------------------------------
# 1. 模拟工具：返回超长结果（对应 MinerU 解析 PDF 返回几万字符 Markdown）
# ------------------------------------------------------------------------------
@tool
def read_big_doc(doc_name: str) -> str:
    """读取文档内容，返回大量文本。当用户需要读取文档时调用。"""
    return f"【{doc_name}】正文：" + ("这是一段很长的文档内容，包含表格和公式。" * 300)


# ------------------------------------------------------------------------------
# 2. 粗估 token 数（生产环境用 tiktoken 精确算）
# ------------------------------------------------------------------------------
def estimate_tokens(messages: List[BaseMessage]) -> int:
    """粗略估算消息列表 token 数：中文约 1 字符 ≈ 1 token。"""
    return sum(len(str(m.content)) for m in messages)


# ------------------------------------------------------------------------------
# 3. 浅拷贝工具：避免原地修改污染 checkpointer 里持久化的历史
# ------------------------------------------------------------------------------
def _safe_replace_content(msg: BaseMessage, new_content: str) -> BaseMessage:
    """深拷贝一份消息再改 content，避免污染原始对象。"""
    new_msg = copy.deepcopy(msg)
    new_msg.content = new_content
    return new_msg


# ------------------------------------------------------------------------------
# 4. 中间件①：wrap_tool_call 压缩工具结果（0 API，每次工具调用后自动触发）
# ------------------------------------------------------------------------------
@wrap_tool_call
def compress_tool_result(request, handler):
    """
    工具执行完毕后，立刻把超长结果裁剪到 TOOL_RESULT_MAX_CHARS。
    对应 PPT 的 Step 1 tool_result budget。
    兼容 ToolMessage 和 Command 两种返回类型。
    """
    result = handler(request)  # 真正执行工具

    def _trim_tool_message(msg: ToolMessage) -> ToolMessage:
        if isinstance(msg, ToolMessage) and len(str(msg.content)) > TOOL_RESULT_MAX_CHARS:
            content = str(msg.content)
            half = TOOL_RESULT_MAX_CHARS // 2
            trimmed = content[:half] + "\n...[工具结果中间部分已压缩]...\n" + content[-half:]
            return _safe_replace_content(msg, trimmed)
        return msg

    # 情况 A：返回单条 ToolMessage
    if isinstance(result, ToolMessage):
        return _trim_tool_message(result)

    # 情况 B：返回 Command（update 里带 messages，可能含 ToolMessage）
    if isinstance(result, Command) and isinstance(result.update, dict):
        update = dict(result.update)
        messages = list(update.get("messages") or [])
        update["messages"] = [
            _trim_tool_message(m) if isinstance(m, ToolMessage) else m
            for m in messages
        ]
        from dataclasses import replace
        return replace(result, update=update)

    return result


# ------------------------------------------------------------------------------
# 5. 中间件②：wrap_model_call 在每次 LLM 调用前跑压缩管线
# ------------------------------------------------------------------------------
class ModelCompressionMiddleware:
    """
    用类封装，避免 @wrap_model_call 用在嵌套函数上的版本兼容问题。
    每次 LLM 调用前自动：
      Step 2  按轮次裁剪旧消息（0 API）
      Step 3  超硬阈值紧急截断（0 API）
      Step 4  超软阈值用 LLM 摘要旧历史（1 API）
      异常兜底：捕获 context_length_exceeded 后强制压缩重试一次
    """

    def __init__(self, summary_llm: ChatOllama):
        self.summary_llm = summary_llm
        self.stats = {"steps": 0, "summaries": 0, "retries": 0}

    def _step2_snip_compact(self, messages: List[BaseMessage]) -> List[BaseMessage]:
        if len(messages) <= KEEP_RECENT_MESSAGES:
            return messages
        cut = len(messages) - KEEP_RECENT_MESSAGES
        # 安全切点：不能切在 AIMessage(tool_calls) 和 ToolMessage 之间
        while cut > 0 and not isinstance(messages[cut], HumanMessage):
            cut -= 1
        if cut <= 0:
            return messages
        return [SystemMessage(content="[更早对话已省略]")] + messages[cut:]

    def _step3_micro_compact(self, messages: List[BaseMessage]) -> List[BaseMessage]:
        if estimate_tokens(messages) <= HARD_TOKEN_LIMIT:
            return messages
        biggest_idx = max(range(len(messages)), key=lambda i: len(str(messages[i].content)))
        new_msgs = list(messages)
        orig = new_msgs[biggest_idx]
        new_content = str(orig.content)[:TOOL_RESULT_MAX_CHARS] + "...[超限截断]"
        new_msgs[biggest_idx] = _safe_replace_content(orig, new_content)
        return new_msgs

    def _step4_compact_history(self, messages: List[BaseMessage]) -> List[BaseMessage]:
        if estimate_tokens(messages) <= SOFT_TOKEN_LIMIT:
            return messages
        if len(messages) <= KEEP_RECENT_MESSAGES:
            return messages
        early = messages[:-KEEP_RECENT_MESSAGES]
        if not early:
            return messages
        early_text = "\n".join(
            f"[{m.type}] {str(m.content)[:200]}" for m in early
        )
        summary = self.summary_llm.invoke(
            "请用不超过 500 字符总结以下对话的关键信息，"
            "必须保留：用户的任务目标、关键ID、已完成的步骤、未完成的请求。\n\n"
            + early_text
        )
        self.stats["summaries"] += 1
        return (
            [SystemMessage(content=f"[历史摘要] {summary.content}")]
            + messages[-KEEP_RECENT_MESSAGES:]
        )

    @wrap_model_call
    def __call__(self, request, handler):
        self.stats["steps"] += 1
        messages = list(request.messages)
        before_tokens = estimate_tokens(messages)

        # ---------- ① 预处理（0 API）----------
        messages = self._step2_snip_compact(messages)
        messages = self._step3_micro_compact(messages)

        # ---------- ② 条件触发（1 API）----------
        messages = self._step4_compact_history(messages)

        after_tokens = estimate_tokens(messages)
        print(
            f"[压缩中间件] 第{self.stats['steps']}次调用："
            f"tokens {before_tokens} -> {after_tokens}，"
            f"累计摘要={self.stats['summaries']}"
        )

        request = request.override(messages=messages)

        # ---------- ③ 异常触发（1 API + 重试）----------
        try:
            return handler(request)
        except Exception as e:
            err = str(e).lower()
            if "context_length_exceeded" in err or "prompt_too_long" in err:
                self.stats["retries"] += 1
                # 强制再压：只保留最近 2 条消息
                messages = messages[-2:]
                request = request.override(messages=messages)
                return handler(request)
            raise


# ------------------------------------------------------------------------------
# 6. 装配 Agent
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    model = ChatOllama(
        model="qwen3.5:4b",
        base_url="http://127.0.0.1:11434",
        temperature=0,
    )
    summary_llm = ChatOllama(
        model="qwen3.5:4b",
        base_url="http://127.0.0.1:11434",
        temperature=0,
    )
    compression = ModelCompressionMiddleware(summary_llm)

    agent = create_agent(
        model,
        tools=[read_big_doc],
        system_prompt="你是助手。需要读文档时调用 read_big_doc。",
        middleware=[
            compress_tool_result,       # 工具结果压缩（0 API）
            compression,                 # 模型调用前压缩（0/1 API）
        ],
    )

    config = {"configurable": {"thread_id": "compression-demo"}}
    for i in range(3):
        print(f"\n========== 第 {i+1} 轮 ==========")
        res = agent.invoke(
            {"messages": [HumanMessage(content=f"读一下 doc_{i}.pdf")]},
            config=config,
        )
        msgs = res["messages"]
        print(f"[压缩后] 消息数={len(msgs)}, 估算tokens={estimate_tokens(msgs)}")
        print(f"[回复] {msgs[-1].content[:150]}")

    # 汇总统计
    print("\n========== 中间件统计 ==========")
    print(f"模型调用次数：{compression.stats['steps']}")
    print(f"LLM 摘要次数：{compression.stats['summaries']}")
    print(f"异常重试次数：{compression.stats['retries']}")