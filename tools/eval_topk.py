# -*- coding: utf-8 -*-
"""top-k 到底该取几？跑一遍就知道，别猜。

    python tools/eval_topk.py

原理：top-k 就是"喂给大模型几段资料"。
  k 太小  -> 答案可能没被检索出来（召回不够）
  k 太大  -> prompt 变长（更贵更慢），而且不相关的段落会干扰模型（噪音）
本脚本用同一份索引、同一个评测集，只改 k，看命中率怎么变。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.chunking import chunk_text            # noqa: E402
from src.embeddings import LocalHashEmbedder   # noqa: E402
from tools.eval_retrieval import EVAL_SET, DOC  # noqa: E402


def main() -> int:
    text = DOC.read_text(encoding="utf-8")
    chunks = chunk_text(text, DOC.name, 400, 60)
    emb = LocalHashEmbedder(1024)
    vectors = emb.embed([c.text for c in chunks])
    qvecs = emb.embed([q for q, _ in EVAL_SET])

    # 每个问题对每个块的相似度矩阵
    sim = qvecs @ vectors.T            # (问题数, 块数)
    order = np.argsort(-sim, axis=1)   # 每行是从最像到最不像的块编号

    print("=" * 70)
    print("top-k 实验：k 从 1 到 8，看命中率怎么变")
    print("=" * 70)
    print(f"文档：{DOC.name}　块数：{len(chunks)}　评测集：{len(EVAL_SET)} 个问题")
    print(f"单块平均长度：{sum(len(c.text) for c in chunks) / len(chunks):.0f} 字\n")

    print(f"{'k':>3}{'hit@k':>10}{'喂给模型的字数':>16}{'相对 k=1 的成本':>18}")
    print("-" * 70)

    base_tokens = None
    for k in range(1, 9):
        hits = 0
        for i, (_, key) in enumerate(EVAL_SET):
            top = [chunks[j].text for j in order[i][:k]]
            if any(key in t for t in top):
                hits += 1
        rate = hits / len(EVAL_SET)

        # 粗略估算：k 个块拼进 prompt 的字数（实际会略多于这个）
        chars = int(np.mean([sum(len(chunks[j].text) for j in order[i][:k])
                             for i in range(len(EVAL_SET))]))
        if base_tokens is None:
            base_tokens = chars
        print(f"{k:>3}{rate:>9.0%}{chars:>15} 字{chars / base_tokens:>16.1f}x")

    print("\n" + "=" * 70)
    print("怎么读这张表")
    print("=" * 70)
    print("  hit@k 涨到某个点就不动了  -> 再加 k 只是白花钱、白等，还带进噪音")
    print("  那个拐点就是合适的 k。本项目取 k=4：命中率已经打满，成本还可控。")
    print("\n想看更细的：python tools/eval_retrieval.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
