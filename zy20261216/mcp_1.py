# ==============================================================================
# MinerU MCP Server —— 工程完整版
# 暴露 3 个工具：
#   parse_pdf         解析 PDF，返回 Markdown（支持页码范围、精度档位）
#   list_outputs      列出已解析的输出目录
#   read_output_chunk 按块读取已落盘的 Markdown（避免一次性返回超大内容）
# 设计原则：
#   1) 大文档不直接返回全文，落盘 + 分块读取
#   2) 端口与 MinerU API 错开（MinerU 8000，MCP 8001）
#   3) 绝对路径校验、文件存在性校验、超时保护
#   4) 异步工具函数，不阻塞 MCP Server
# ==============================================================================
import asyncio
import os
import uuid
from pathlib import Path
from typing import Optional

from mcp.server.mcpserver import MCPServer
from mineru.parser import MinerUApiParser
from mineru.parser.writer import FileBasedDataWriter
from pydantic import BaseModel, Field

# ------------------------------------------------------------------------------
# 0. 配置
# ------------------------------------------------------------------------------
MINERU_API_URL = os.getenv("MINERU_API_URL", "http://127.0.0.1:8000")
MCP_HOST = os.getenv("MCP_HOST", "0.0.0.0")
MCP_PORT = int(os.getenv("MCP_PORT", "8001"))          # ⚠️ 避开 MinerU 的 8000
OUTPUT_ROOT = Path(os.getenv("MINERU_MCP_OUTPUT", "./mcp_outputs")).resolve()
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

# 单次返回给 LLM 的最大字符数（防止撑爆客户端上下文）
MAX_RETURN_CHARS = 6000
# 单个工具调用的硬超时（秒）
PARSE_TIMEOUT = 600

# ------------------------------------------------------------------------------
# 1. 工具参数 Schema（Pydantic，自动生成 JSON Schema 给 LLM）
# ------------------------------------------------------------------------------
class ParsePdfInput(BaseModel):
    pdf_path: str = Field(
        description="PDF/Word/PPT/图片的绝对路径，例如 /home/user/car_info.pdf"
    )
    page_range: Optional[str] = Field(
        default=None,
        description='页码范围，格式如 "1-20"；不传则解析全文',
    )
    tier: str = Field(
        default="standard",
        description='解析精度档位：standard（速度质量折中）或 high（高精度但慢）',
    )
    include_images: bool = Field(
        default=False,
        description="是否提取文档中的图片（为 True 时会在输出目录生成图片文件）",
    )


class ReadOutputChunkInput(BaseModel):
    job_id: str = Field(description="parse_pdf 返回的 job_id")
    offset: int = Field(default=0, description="字符偏移量，默认 0")
    length: int = Field(default=4000, description="本次读取的字符数，默认 4000")


# ------------------------------------------------------------------------------
# 2. 创建 MCP 服务
# ------------------------------------------------------------------------------
mcp_server = MCPServer(name="mineru-mcp")


# ------------------------------------------------------------------------------
# 3. 内部辅助函数
# ------------------------------------------------------------------------------
def _validate_pdf_path(pdf_path: str) -> Path:
    """校验文件存在、是绝对路径、是文件。"""
    p = Path(pdf_path)
    if not p.is_absolute():
        raise ValueError(f"pdf_path 必须是绝对路径：{pdf_path}")
    if not p.exists():
        raise FileNotFoundError(f"文件不存在：{pdf_path}")
    if not p.is_file():
        raise ValueError(f"不是文件：{pdf_path}")
    return p


def _make_job_dir(job_id: str) -> Path:
    """为每次解析创建独立的输出目录，避免互相覆盖。"""
    job_dir = OUTPUT_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    return job_dir


# ------------------------------------------------------------------------------
# 4. 工具 1：parse_pdf（核心）
# ------------------------------------------------------------------------------
@mcp_server.tool()
async def parse_pdf(
    pdf_path: str,
    page_range: Optional[str] = None,
    tier: str = "standard",
    include_images: bool = False,
) -> str:
    """
    使用 MinerU 解析 PDF/Word/PPT/图片，返回结构化 Markdown 摘要。
    完整结果会落盘到本地，可用 read_output_chunk 分块读取。

    当用户需要读取文档内容、提取表格/公式/图片时调用此工具。

    注意：
    - pdf_path 必须是绝对路径
    - 大文档不会一次返回全文，而是返回 job_id + 前 6000 字符摘录
    - 如需看后续内容，用 read_output_chunk(job_id, offset, length)
    """
    try:
        path = _validate_pdf_path(pdf_path)
    except (ValueError, FileNotFoundError) as e:
        return f"【参数错误】{e}"

    job_id = uuid.uuid4().hex[:12]
    job_dir = _make_job_dir(job_id)

    parser = MinerUApiParser(
        api_url=MINERU_API_URL,
        tier=tier,
        include_images=include_images,
    )

    try:
        # 异步解析 + 超时保护
        result = await asyncio.wait_for(
            parser.parse_async(
                str(path),
                page_range=page_range,
                status_callback=lambda s: print(f"[MinerU][{job_id}] {s}"),
                cancel_on_cancel=True,
            ),
            timeout=PARSE_TIMEOUT,
        )
    except asyncio.TimeoutError:
        return f"【解析超时】超过 {PARSE_TIMEOUT}s，job_id={job_id}"
    except Exception as e:
        return f"【解析失败】{type(e).__name__}: {e}"

    # 落盘
    try:
        result.save(FileBasedDataWriter(str(job_dir)))
    except Exception as e:
        # 落盘失败不影响返回，但告知
        print(f"[警告] 落盘失败：{e}")

    markdown_text = result.markdown() or ""
    total_chars = len(markdown_text)

    # 控制返回大小
    if total_chars <= MAX_RETURN_CHARS:
        return (
            f"【job_id={job_id}】完整结果（{total_chars} 字符）：\n\n"
            + markdown_text
        )

    return (
        f"【job_id={job_id}】\n"
        f"文档总长度 {total_chars} 字符，以下为前 {MAX_RETURN_CHARS} 字符摘录。\n"
        f"完整结果已保存至：{job_dir}\n"
        f"如需后续内容，调用 read_output_chunk(job_id=\"{job_id}\", offset={MAX_RETURN_CHARS})\n"
        f"{'=' * 60}\n"
        + markdown_text[:MAX_RETURN_CHARS]
    )


# ------------------------------------------------------------------------------
# 5. 工具 2：read_output_chunk（分块读大结果）
# ------------------------------------------------------------------------------
@mcp_server.tool()
def read_output_chunk(job_id: str, offset: int = 0, length: int = 4000) -> str:
    """
    分块读取 parse_pdf 已经落盘的 Markdown 内容。
    用于避免一次返回超大文本撑爆上下文。

    Args:
        job_id: parse_pdf 返回的 job_id
        offset: 字符偏移量
        length: 本次读取字符数（上限 8000）
    """
    length = max(1, min(length, 8000))  # 硬上限保护
    job_dir = OUTPUT_ROOT / job_id
    if not job_dir.exists():
        return f"【错误】job_id 不存在：{job_id}"

    # MinerU 落盘通常生成 markdown.md 或 full.md，按存在性查找
    candidates = list(job_dir.glob("*.md"))
    if not candidates:
        return f"【错误】job_id={job_id} 下没有 Markdown 文件"

    md_file = candidates[0]
    try:
        text = md_file.read_text(encoding="utf-8")
    except Exception as e:
        return f"【读取失败】{e}"

    total = len(text)
    chunk = text[offset: offset + length]
    has_more = (offset + length) < total

    return (
        f"【job_id={job_id}】offset={offset}, length={len(chunk)}, total={total}, "
        f"has_more={has_more}\n"
        f"{'=' * 60}\n"
        + chunk
        + (f"\n\n[下一页请用 offset={offset + length}]" if has_more else "\n\n[已到末尾]")
    )


# ------------------------------------------------------------------------------
# 6. 工具 3：list_outputs（查看已解析任务）
# ------------------------------------------------------------------------------
@mcp_server.tool()
def list_outputs() -> str:
    """列出已经解析过的任务目录（job_id 及其文件）。"""
    if not OUTPUT_ROOT.exists():
        return "尚无输出目录。"

    jobs = sorted([d for d in OUTPUT_ROOT.iterdir() if d.is_dir()])
    if not jobs:
        return "尚无解析任务。"

    lines = [f"共 {len(jobs)} 个任务："]
    for d in jobs:
        files = [f.name for f in d.iterdir() if f.is_file()]
        lines.append(f"- {d.name}: {', '.join(files) if files else '(空)'}")
    return "\n".join(lines)


# ------------------------------------------------------------------------------
# 7. 启动
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"[MinerU MCP] MinerU API = {MINERU_API_URL}")
    print(f"[MinerU MCP] MCP Server = http://{MCP_HOST}:{MCP_PORT}")
    print(f"[MinerU MCP] 输出目录 = {OUTPUT_ROOT}")
    mcp_server.run(transport="sse", host=MCP_HOST, port=MCP_PORT)