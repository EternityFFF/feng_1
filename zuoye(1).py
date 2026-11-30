import os
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
INDEX = BASE_DIR / "index.html"

MODEL_ID = os.getenv("CHAT_MODEL", "qwen3.5:4b")
OLLAMA_BASE = os.getenv("OLLAMA_BASE", "http://127.0.0.1:11434")


model = ChatOllama(
    model=MODEL_ID,
    base_url=OLLAMA_BASE,
    temperature=0.7,
)

app = FastAPI(title="本地大模型对话服务")

SYSTEM = SystemMessage(
    content=(
        "你是一位耐心的技术助教。回答时：① 先给结论，再给必要步骤；"
        "② 能用一句话说清就不铺排；③ 涉及代码给出可直接复制的最小示例；"
        "④ 拿不准就说不知道，不要编造。"
    )
)

# 会话保存在进程内存里，服务重启即清空
sessions: dict[str, list] = {}


class Req(BaseModel):
    message: str
    session_id: str = "default"


@app.get("/")
def index():
    if not INDEX.exists():
        raise HTTPException(status_code=500, detail="index.html 缺失")
    return FileResponse(INDEX)


@app.post("/chat")
async def chat(req: Req):
    text = req.message.strip()
    if not text:
        raise HTTPException(status_code=400, detail="消息内容为空")

    history = sessions.setdefault(req.session_id, [SYSTEM])
    history.append(HumanMessage(content=text))

    try:
        reply = await model.ainvoke(history)
    except Exception as exc:
        history.pop()  # 调用失败回滚这轮用户消息，避免历史里留下没回答的半句
        raise HTTPException(
            status_code=503,
            detail=f"本地模型调用失败，检查 Ollama 是否在运行：{exc}",
        ) from exc

    history.append(AIMessage(content=reply.content))
    del history[1:-20]  # 只保留最近 10 轮，防止上下文无限增长
    return {"reply": reply.content}


@app.delete("/chat/{session_id}")
def clear(session_id: str):
    sessions.pop(session_id, None)
    return {"cleared": session_id}


if __name__ == "__main__":
    print(f"使用模型：{MODEL_ID}    地址：{OLLAMA_BASE}")
    uvicorn.run(app, host="127.0.0.1", port=8000)
