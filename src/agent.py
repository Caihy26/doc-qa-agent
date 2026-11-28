# -*- coding: utf-8 -*-
"""Agent 主体：把「检索 → 拼上下文 → 大模型决策 → 工具调用 → 组织答案」串成一个循环。

一次提问的完整流程：

    用户问题
       │
       ├─▶ 向量检索 top-k 片段 ──▶ 拼成"参考资料"塞进 system 提示
       │                              │
       └──────────────────────────────┴─▶ 调模型（带上 3 个工具的 schema）
                                            │
                        ┌───────────────────┴────────────────────┐
                        │ 模型返回 tool_calls？                   │
                        └───────────────────┬────────────────────┘
                          是 │                        │ 否
                             ▼                        ▼
                    执行工具（失败也回填）          直接输出答案 + 出处
                             │
                             └──▶ 把工具结果塞回对话，再问一次模型（最多 3 轮）
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from . import tools as tools_mod
from .chunking import Chunk, chunk_documents
from .config import Settings, load_settings
from .embeddings import get_embedder
from .llm import BaseLLM, get_llm
from .loader import load_dir, load_file
from .rerank import get_reranker
from .store import get_store

SYSTEM_PROMPT = """你是一个严谨的文档问答助手，名字叫「小档」。

规则：
1. 优先依据下面【资料】里的内容回答；资料里没有的，直接说"资料里没有提到"，不要编造。
2. 需要在资料里找依据时，先说明来自哪份文档的哪一节。
3. 涉及时间、算术、业务数据（订单/客户/销售）时，必须调用工具，不要自己心算或猜测。
4. 回答用简体中文，简洁、分点，不要重复用户的问题。
5. 工具报错时，换一种参数或换一种问法再试一次；仍失败就如实说明。
"""


@dataclass
class Source:
    source: str
    heading: str
    score: float
    preview: str

    def to_dict(self) -> dict:
        return {"source": self.source, "heading": self.heading,
                "score": round(self.score, 4), "preview": self.preview}


@dataclass
class Answer:
    text: str
    sources: list[Source] = field(default_factory=list)
    tool_trace: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"answer": self.text,
                "sources": [s.to_dict() for s in self.sources],
                "tool_trace": self.tool_trace}


class Agent:
    def __init__(self, settings: Settings | None = None, llm: BaseLLM | None = None):
        self.settings = settings or load_settings()
        self.embedder = get_embedder(self.settings)
        self.store = get_store(self.settings, self.embedder)
        self.llm = llm or get_llm(self.settings)
        # 精排器：RERANK=none 时为 None，此时检索行为与之前完全一致
        self.reranker = get_reranker(self.settings, self.llm)
        tools_mod.init_db(self.settings.data_dir / "sample.db")
        self.store.load()

    # ------------------------------------------------------------ 建索引
    def ingest(self, paths: list[str | Path]) -> dict:
        docs: list[tuple[str, str]] = []
        for p in paths:
            p = Path(p)
            if p.is_dir():
                docs.extend(load_dir(p))
            else:
                docs.append(load_file(p))
        if not docs:
            return {"files": 0, "chunks": 0, "message": "没有找到可读文档"}

        chunks = chunk_documents(
            docs,
            chunk_size=self.settings.chunk_size,
            overlap=self.settings.chunk_overlap,
        )
        self.store.build(chunks)
        return {
            "files": len(docs),
            "chunks": len(chunks),
            "backend": self.store.backend,
            "embedder": self.embedder.name,
            "sources": sorted({s for s, _ in docs}),
        }

    # ------------------------------------------------------------ 检索
    def retrieve(self, question: str, top_k: int | None = None) -> list[Source]:
        """两阶段检索：粗排取候选 → 精排挑最终 top_k。

        RERANK=none 时整段逻辑退化成一个向量检索，行为和加精排之前完全一致。
        """
        top_k = top_k or self.settings.top_k
        # 有精排就让粗排多取一些（宁多勿漏），没有就只取够用的量
        candidate_k = (max(self.settings.rerank_candidates, top_k)
                       if self.reranker else top_k)

        hits = self.store.search(question, candidate_k)
        if not hits:
            return []

        if self.reranker:
            ranked = self.reranker.rerank(question, hits, top_k)
            pairs = [(r.score, r.chunk) for r in ranked]
        else:
            pairs = [(h["score"], h["chunk"]) for h in hits[:top_k]]

        out: list[Source] = []
        for score, c in pairs:
            body = c.text.split("\n", 1)[-1] if c.heading else c.text
            out.append(Source(
                source=c.source,
                heading=c.heading or "（无章节）",
                score=score,
                preview=body[:180].replace("\n", " "),
            ))
        return out

    # ------------------------------------------------------------ 拼上下文
    def _build_messages(self, question: str, sources: list[Source],
                        history: list[dict] | None) -> list[dict]:
        if sources:
            blocks = []
            for i, s in enumerate(sources, 1):
                blocks.append(
                    f"【资料 {i}｜来源：{s.source}｜章节：{s.heading}｜相似度 {s.score:.3f}】\n"
                    f"{s.preview}"
                )
            context = "以下是检索到的资料：\n\n" + "\n\n".join(blocks)
        else:
            context = "（本次没有检索到任何资料，索引可能为空，请提示用户先上传文档。）"

        messages: list[dict] = [
            {"role": "system", "content": f"{SYSTEM_PROMPT}\n{context}"}
        ]
        for turn in (history or [])[-6:]:          # 只带最近 3 轮，防上下文膨胀
            role = turn.get("role")
            if role in ("user", "assistant") and turn.get("content"):
                messages.append({"role": role, "content": turn["content"]})
        messages.append({"role": "user", "content": question})
        return messages

    # ------------------------------------------------------------ 工具轮
    def _run_tool_round(self, messages: list[dict], trace: list[dict]) -> list[dict]:
        """跑一轮"模型要工具 → 执行 → 回填"。返回更新后的 messages。"""
        for round_idx in range(self.settings.max_tool_rounds):
            res = self.llm.chat(messages, tools_mod.TOOL_SCHEMA)
            if not res.tool_calls:
                return messages                    # 模型不想要工具了，交给流式阶段

            messages.append({
                "role": "assistant",
                "content": res.text or "",
                "tool_calls": [
                    {"id": tc.id, "type": "function",
                     "function": {"name": tc.name,
                                  "arguments": json.dumps(tc.arguments, ensure_ascii=False)}}
                    for tc in res.tool_calls
                ],
            })
            for tc in res.tool_calls:
                result = tools_mod.call_tool(tc.name, tc.arguments)
                trace.append({"round": round_idx + 1, "tool": tc.name,
                              "arguments": tc.arguments,
                              "ok": "error" not in result,
                              "result": result})
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": json.dumps(result, ensure_ascii=False),
                })
        # 达到轮数上限：加一句提示，让模型别再要工具
        messages.append({"role": "user",
                         "content": "（工具调用次数已达上限，请基于已有信息直接回答。）"})
        return messages

    # ------------------------------------------------------------ 非流式问答
    def answer(self, question: str, history: list[dict] | None = None) -> Answer:
        sources = self.retrieve(question)
        messages = self._build_messages(question, sources, history)
        trace: list[dict] = []
        messages = self._run_tool_round(messages, trace)
        res = self.llm.chat(messages)              # 不再给 tools，强制收口
        return Answer(text=res.text.strip(), sources=sources, tool_trace=trace)

    # ------------------------------------------------------------ 流式（给 SSE 用）
    def answer_stream(self, question: str,
                      history: list[dict] | None = None) -> Iterator[dict]:
        sources = self.retrieve(question)
        yield {"type": "sources", "data": [s.to_dict() for s in sources]}

        messages = self._build_messages(question, sources, history)
        trace: list[dict] = []
        messages = self._run_tool_round(messages, trace)
        for t in trace:
            yield {"type": "tool", "data": {"tool": t["tool"], "arguments": t["arguments"],
                                            "ok": t["ok"], "result": t["result"]}}

        try:
            for delta in self.llm.chat_stream(messages):
                yield {"type": "delta", "text": delta}
        except Exception as e:
            yield {"type": "error", "message": f"{type(e).__name__}: {e}"}
        yield {"type": "done"}

    # ------------------------------------------------------------ 辅助
    def stats(self) -> dict:
        return {
            "chunks": len(self.store),
            "store_backend": self.store.backend,
            "embedder": self.embedder.name,
            "llm": self.settings.describe(),
            "top_k": self.settings.top_k,
            "chunk_size": self.settings.chunk_size,
            "rerank": (self.reranker.name if self.reranker else "none"),
            "rerank_candidates": self.settings.rerank_candidates,
        }
