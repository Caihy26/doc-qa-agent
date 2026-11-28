# -*- coding: utf-8 -*-
"""FastAPI 服务层：/chat 走 SSE 流式，/ingest 建索引。

启动：
    uvicorn src.api:app --reload --port 8000
自测：
    curl http://127.0.0.1:8000/health
    curl -N -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
         -d '{"question":"部署分几步？"}'

SSE 的三个易错点：
  - 响应头必须是 text/event-stream，且加 Cache-Control: no-cache / X-Accel-Buffering: no，
    否则 Nginx 会把流缓冲起来，前端看到的就是"一次性返回"而不是逐字输出。
  - 每条消息格式固定为 "data: <json>\\n\\n"，双换行才是消息分隔符。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .agent import Agent
from .config import ROOT, load_settings

app = FastAPI(title="文档问答 Agent", version="1.0.0",
              description="RAG + Function Calling 的文档问答服务")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # 本地开发放开；上线要收紧成具体域名
    allow_methods=["*"],
    allow_headers=["*"],
)

_settings = load_settings()
_agent = Agent(_settings)
UPLOAD_DIR = _settings.data_dir / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- 模型
class ChatIn(BaseModel):
    question: str
    history: list[dict] | None = None
    top_k: int | None = None


class ChatOut(BaseModel):
    answer: str
    sources: list[dict]
    tool_trace: list[dict]


# ---------------------------------------------------------------- 路由
@app.get("/health")
def health() -> dict:
    return {"status": "ok", "stats": _agent.stats()}


@app.get("/stats")
def stats() -> dict:
    return _agent.stats()


@app.post("/ingest")
def ingest_dir(payload: dict | None = None) -> dict:
    """重建索引。不传路径就用 data/ 目录。"""
    path = (payload or {}).get("path") or str(_settings.data_dir)
    try:
        return _agent.ingest([path])
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"{type(e).__name__}: {e}") from e


@app.post("/upload")
async def upload(file: UploadFile = File(...)) -> dict:
    """上传单个文档并重建索引。"""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in (".md", ".txt", ".docx", ".pdf"):
        raise HTTPException(status_code=400, detail=f"不支持的格式：{suffix}")
    target = UPLOAD_DIR / (file.filename or "upload")
    target.write_bytes(await file.read())
    try:
        return _agent.ingest([target])
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"{type(e).__name__}: {e}") from e


@app.post("/chat", response_model=ChatOut)
def chat(payload: ChatIn) -> ChatOut:
    """一次性返回（前端不想做流式时用这个）。"""
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="question 不能为空")
    ans = _agent.answer(payload.question, payload.history)
    return ChatOut(**ans.to_dict())


@app.post("/chat/stream")
def chat_stream(payload: ChatIn) -> StreamingResponse:
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="question 不能为空")

    def event_stream() -> Iterator[str]:
        try:
            for event in _agent.answer_stream(payload.question, payload.history):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception as e:                       # 流已开始，不能再改状态码
            err = {"type": "error", "message": f"{type(e).__name__}: {e}"}
            yield f"data: {json.dumps(err, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",     # 关键：禁用 Nginx 缓冲
        },
    )


if __name__ == "__main__":                             # pragma: no cover
    import uvicorn
    uvicorn.run("src.api:app", host="127.0.0.1", port=8000, reload=False)
