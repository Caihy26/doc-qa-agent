# -*- coding: utf-8 -*-
"""块大小取多少？块数会变成多少？跑一遍看权衡。

    python tools/eval_chunk_size.py

背景：块数不是"设定值"，而是切块参数作用在文档上的**结果**。
      CHUNK_SIZE 调小 -> 块变多、每块更碎
      CHUNK_SIZE 调大 -> 块变少、每块更长
本脚本扫一遍常见取值，同时看三个互相拉扯的指标：

    块数        : 直接影响索引体积和检索耗时
    hit@1/hit@4 : 检索准不准
    块完整率    : 切出来的块是不是完整句子（会不会腰斩）
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.chunking import chunk_text              # noqa: E402
from src.embeddings import LocalHashEmbedder     # noqa: E402
from tools.eval_retrieval import EVAL_SET, DOC    # noqa: E402

SENT_END = ("。", "！", "？", "」", "”", "\"", "|")


def measure(chunk_size: int, overlap: int, text: str, emb, questions):
    chunks = chunk_text(text, DOC.name, chunk_size, overlap)
    vectors = emb.embed([c.text for c in chunks])
    qvecs = emb.embed(questions)

    hit1 = hit4 = 0
    k = min(4, len(chunks))
    for i, (_, key) in enumerate(EVAL_SET):
        scores = vectors @ qvecs[i]
        order = np.argsort(-scores)[:k]
        texts = [chunks[j].text for j in order]
        hit1 += key in texts[0]
        hit4 += any(key in t for t in texts)

    complete = sum(1 for c in chunks if c.text.rstrip().endswith(SENT_END))
    return {
        "size": chunk_size,
        "overlap": overlap,
        "n": len(chunks),
        "avg": sum(len(c.text) for c in chunks) / len(chunks),
        "max": max(len(c.text) for c in chunks),
        "hit1": hit1 / len(EVAL_SET),
        "hit4": hit4 / len(EVAL_SET),
        "complete": complete / len(chunks),
    }


def main() -> int:
    text = DOC.read_text(encoding="utf-8")
    emb = LocalHashEmbedder(1024)
    questions = [q for q, _ in EVAL_SET]

    print("=" * 78)
    print("块大小扫描：块数会怎么变、命中率怎么变")
    print("=" * 78)
    print(f"文档：{DOC.name}　原文 {len(text)} 字　评测集 {len(EVAL_SET)} 题")
    print(f"overlap 取 min(60, size/4)，避免 overlap 接近 size 时切块退化\n")

    print(f"{'CHUNK_SIZE':>12}{'块数':>7}{'平均块长':>10}{'最长块':>8}"
          f"{'hit@1':>8}{'hit@4':>8}{'块完整率':>10}")
    print("-" * 78)

    rows = []
    for size in (80, 120, 150, 200, 300, 400, 600, 800, 1200):
        overlap = min(60, size // 4)
        r = measure(size, overlap, text, emb, questions)
        rows.append(r)
        print(f"{size:>12}{r['n']:>7}{r['avg']:>9.0f} 字{r['max']:>8}"
              f"{r['hit1']:>7.0%}{r['hit4']:>8.0%}{r['complete']:>9.0%}")

    print("\n" + "=" * 78)
    print("怎么读这张表")
    print("=" * 78)

    best_hit = max(rows, key=lambda r: (r["hit1"], r["hit4"]))
    best_comp = min(rows, key=lambda r: r["complete"])
    print(f"  命中率最好   : CHUNK_SIZE={best_hit['size']}（块数 {best_hit['n']}，"
          f"hit@1 {best_hit['hit1']:.0%}）")
    print(f"  切得最碎     : CHUNK_SIZE={best_comp['size']}（块数 {best_comp['n']}，"
          f"块完整率只有 {best_comp['complete']:.0%}）")
    print()
    print("  三个指标的拉扯关系：")
    print("    块太小 -> 块数暴涨、索引变大；一句话被拆散，模型读到半句")
    print("    块太大 -> 块数变少，但每块塞进大量无关内容，检索精度下降、prompt 变贵")
    print("    中间的甜点区通常在你「自然段落长度」附近，本项目的文档是 300~400 字")

    # 落盘
    out = ROOT / "docs" / "块大小实验.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 块大小扫描实验\n",
        f"文档：`{DOC.name}`（{len(text)} 字）｜ 评测集：{len(EVAL_SET)} 题｜"
        "overlap = min(60, size/4)\n",
        "| CHUNK_SIZE | 块数 | 平均块长 | 最长块 | hit@1 | hit@4 | 块完整率 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['size']} | {r['n']} | {r['avg']:.0f} 字 | {r['max']} | "
            f"{r['hit1']:.0%} | {r['hit4']:.0%} | {r['complete']:.0%} |"
        )
    lines.append("\n复现：`python tools/eval_chunk_size.py`\n")
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n结果已写入 {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
