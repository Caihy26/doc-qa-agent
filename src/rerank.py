# -*- coding: utf-8 -*-
"""Rerank（重排序）：两阶段检索的第二阶段。

为什么需要它
------------
向量检索是**双塔结构**：问题和文档各自独立编码成向量再算距离，
两者从头到尾没见过面。好处是文档向量可以预先算好（所以能处理百万文档），
代价是只能判断"大概相关"，判断不了"这段到底解不解决这个问题"。

实测证据（本项目 12 题评测集）：
    服务器要什么配置？     正确答案排第 2，分数 0.137；排第 1 的 0.157（几乎一样）
    orders 表有哪些字段？  正确答案排第 2，差 0.042
    私有化部署后数据存哪？  正确答案排第 2，差 0.011

三题都只是"排第二"，分差 0.01~0.04 —— 向量检索分不清。Rerank 就是来纠正这个的。

两阶段怎么分工
--------------
    粗排（向量检索）：全量 → 15 个候选    目标是"不漏"，快但可以排不准
    精排（本模块）  ：15 个 → 4 个         目标是"排准"，慢但只处理 15 个，成本可控

两种实现
--------
RuleReranker：纯规则打分，0 成本 0 延迟，但仍在"字面"层面，救不了同义改写。
LLMReranker ：把问题和候选拼在一起交给大模型判断 —— 这才是真正的"交叉判断"，
              因为模型能同时看到问题和文档，理解"要配置"对应"4 核 8G 起步"。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .chunking import Chunk

_CJK = re.compile(r"[\u4e00-\u9fff]+")
_WORD = re.compile(r"[a-zA-Z0-9_]{2,}")

# 和 llm.py 里那套停用词保持一致的思路：高频虚词会让覆盖率虚高
_STOP = {
    "多少", "怎么", "什么", "哪些", "哪个", "可以", "是否", "的话", "了吗",
    "如何", "怎样", "请问", "一下", "支持", "提供", "需要", "进行", "通过",
    "使用", "包括", "以及", "应该", "可能", "这个", "那个", "我们", "你们",
}


@dataclass
class RerankHit:
    score: float
    chunk: Chunk
    vector_score: float = 0.0     # 保留原始向量分，便于对比/调试


def _terms(text: str) -> set[str]:
    """中文 bigram + 英文词（去停用）。规则打分和覆盖率都用它。"""
    out: set[str] = set()
    for run in _CJK.findall(text):
        run = re.sub(r"[吗呢吧啊呀嘛？?]+$", "", run) or run
        out.update(run[i:i + 2] for i in range(len(run) - 1))
        if len(run) == 1:
            out.add(run)
    out.update(w.lower() for w in _WORD.findall(text))
    return {t for t in out if t not in _STOP}


# ================================================================ 规则版
class RuleReranker:
    """不调模型的精排。适合：不想多花钱、延迟敏感、或者当 LLM 调用失败时的兜底。"""

    name = "rule"

    def __init__(self, w_vector: float = 0.45, w_coverage: float = 0.40,
                 w_heading: float = 0.15):
        self.w_vector = w_vector
        self.w_coverage = w_coverage
        self.w_heading = w_heading

    def rerank(self, question: str, hits: list[dict], top_k: int) -> list[RerankHit]:
        if not hits:
            return []
        q_terms = _terms(question)
        max_vec = max(h["score"] for h in hits) or 1.0

        scored: list[RerankHit] = []
        for h in hits:
            chunk: Chunk = h["chunk"]
            body = chunk.text
            coverage = (sum(1 for t in q_terms if t in body) / len(q_terms)) if q_terms else 0.0
            heading_hit = 1.0 if q_terms and any(t in chunk.heading for t in q_terms) else 0.0
            norm_vec = h["score"] / max_vec          # 0~1，消除不同问题之间的分数尺度差异

            final = (self.w_vector * norm_vec
                     + self.w_coverage * coverage
                     + self.w_heading * heading_hit)
            scored.append(RerankHit(score=round(final, 4), chunk=chunk,
                                    vector_score=h["score"]))

        scored.sort(key=lambda x: -x.score)
        return scored[:top_k]


# ================================================================ LLM 版
RERANK_PROMPT = """你是检索结果排序器。判断下面每段资料能否**直接回答**这个问题，
按相关度从高到低排序。只输出编号，用英文逗号分隔，不要解释、不要输出其它文字。

问题：{question}

{n} 段候选资料：
{blocks}

输出示例：3,1,5,2,4
"""


class LLMReranker:
    """用大模型做真正的交叉判断：问题和候选一起送进模型。

    成本：15 个候选 × 每段截 200 字 ≈ 3000 字 ≈ 3500 token，deepseek-chat 约半分钱。
    延迟：+1~2 秒。
    """

    name = "llm"

    def __init__(self, llm, snippet: int = 200, timeout_rounds: int = 1):
        self.llm = llm
        self.snippet = snippet
        self.timeout_rounds = timeout_rounds

    def _build(self, question: str, hits: list[dict]) -> list[dict]:
        blocks = []
        for i, h in enumerate(hits, 1):
            body = h["chunk"].text.replace("\n", " ")[: self.snippet]
            blocks.append(f"[{i}] {body}")
        prompt = RERANK_PROMPT.format(question=question, n=len(hits),
                                      blocks="\n".join(blocks))
        return [{"role": "user", "content": prompt}]

    @staticmethod
    def _parse(text: str, n: int) -> list[int]:
        """从模型输出里抠出编号顺序；解析不完整就补齐剩余编号。"""
        nums = [int(x) for x in re.findall(r"\d+", text)]
        order, seen = [], set()
        for x in nums:
            if 1 <= x <= n and x not in seen:
                seen.add(x)
                order.append(x)
        order += [i for i in range(1, n + 1) if i not in seen]   # 补齐漏掉的
        return order

    def rerank(self, question: str, hits: list[dict], top_k: int) -> list[RerankHit]:
        if len(hits) <= 1:
            return [RerankHit(score=h["score"], chunk=h["chunk"],
                              vector_score=h["score"]) for h in hits]

        order: list[int] | None = None
        for _ in range(max(1, self.timeout_rounds)):
            try:
                res = self.llm.chat(self._build(question, hits))
                if res.text.strip():
                    order = self._parse(res.text, len(hits))
                    break
            except Exception as e:
                print(f"[warn] rerank 调用失败，回退到规则重排：{type(e).__name__}: {e}")
                break

        if order is None:                      # 模型不行就退回规则版，绝不让请求失败
            return RuleReranker().rerank(question, hits, top_k)

        out: list[RerankHit] = []
        for rank, idx in enumerate(order[:top_k], start=1):
            h = hits[idx - 1]
            # 精排分：第 1 名 1.0，往后每名递减 0.05，保证顺序信息不丢
            out.append(RerankHit(
                score=round(max(0.05, 1.0 - (rank - 1) * 0.05), 3),
                chunk=h["chunk"], vector_score=h["score"],
            ))
        return out


# ================================================================ 工厂
def get_reranker(settings, llm=None):
    """按配置返回 reranker；none 表示不做精排（保持原行为）。"""
    mode = (getattr(settings, "rerank", "none") or "none").lower()
    if mode == "rule":
        return RuleReranker()
    if mode == "llm":
        if llm is None:
            from .llm import OpenAICompatLLM, get_llm
            if settings.is_mock:
                llm = get_llm(settings)          # mock 模式下用规则版模型顶一下
            else:
                # 排序任务不需要创造性，temperature 必须压到 0：
                # 否则同样的输入两次跑出来的排序不一样，评测结果不可复现。
                llm = OpenAICompatLLM(
                    settings.api_base, settings.api_key,
                    settings.model, temperature=0.0,
                )
        return LLMReranker(llm)
    return None
