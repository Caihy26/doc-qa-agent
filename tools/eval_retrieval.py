# -*- coding: utf-8 -*-
"""检索评测：用一组带标准答案的问题，比较两种切块策略谁更好。

    python tools/eval_retrieval.py

为什么要有这个脚本：
  1) 有评测集和数字，才能判断一次改动是变好还是变坏，而不是凭感觉；
  2) 改切块参数时能用数字判断是变好还是变坏，而不是靠感觉；
  3) 这是唯一能量化"切块改进"效果的途径。

指标定义：
  hit@1 / hit@4 : 命中的块里是否包含标准答案的关键串（原文片段）
  块完整率       : 以句末标点（。！？）结尾的块占比 —— 衡量有没有把句子切断
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.chunking import Chunk, chunk_text               # noqa: E402
from src.embeddings import LocalHashEmbedder             # noqa: E402

DOC = ROOT / "data" / "云枢CRM产品知识库.md"

# 评测集：问题 + 标准答案在原文里的关键串（必须逐字出现在文档中）
EVAL_SET = [
    ("部署分几步？", "部署整体分三步"),
    ("服务器要什么配置？", "4 核 8G 起步"),
    ("怎么初始化数据库？", "python manage.py init_db"),
    ("生产环境怎么启动服务？", "gunicorn"),
    ("订单有哪几种状态？", "已支付、已发货、已完成、已取消"),
    ("客户分几个等级？", "A/B/C 三级"),
    ("orders 表有哪些字段？", "created_at"),
    ("订单取消后还能恢复吗？", "取消是终态"),
    ("为什么销售额和订单金额之和对不上？", "统计口径排除了"),
    ("私有化部署后数据存在哪里？", "全部存在客户自己的 MySQL 里"),
    ("支持导出报表吗？", "单次最多导出 5 万行"),
    ("客户等级影响什么？", "跟进频率"),
]

SENT_END = ("。", "！", "？", "」", "”", "\"", "|")


def naive_chunks(text: str, size: int = 400) -> list[Chunk]:
    """对照组：固定长度硬切，不看标题、不看句子边界（很多人第一版就是这么写的）。"""
    out: list[Chunk] = []
    for i in range(0, len(text), size):
        piece = text[i:i + size].strip()
        if piece:
            out.append(Chunk(id=f"naive_{i}", text=piece, source="naive", index=i))
    return out


def evaluate(chunks: list[Chunk], embedder: LocalHashEmbedder, label: str) -> dict:
    vectors = embedder.embed([c.text for c in chunks])
    hit1 = hit4 = 0
    rows = []

    for q, key in EVAL_SET:
        qv = embedder.embed([q])[0]
        scores = vectors @ qv
        order = np.argsort(-scores)[:4]
        top_texts = [chunks[i].text for i in order]
        h1 = key in top_texts[0]
        h4 = any(key in t for t in top_texts)
        hit1 += h1
        hit4 += h4
        rows.append((q, h1, h4))

    complete = sum(1 for c in chunks if c.text.rstrip().endswith(SENT_END))
    result = {
        "label": label,
        "chunks": len(chunks),
        "hit@1": hit1 / len(EVAL_SET),
        "hit@4": hit4 / len(EVAL_SET),
        "完整性": complete / len(chunks),
        "avg_len": sum(len(c.text) for c in chunks) / len(chunks),
        "rows": rows,
    }
    return result


def main() -> int:
    text = DOC.read_text(encoding="utf-8")
    embedder = LocalHashEmbedder(1024)

    a = evaluate(naive_chunks(text, 400), embedder, "A. 固定长度硬切(400字)")
    b = evaluate(chunk_text(text, DOC.name, 400, 60), embedder, "B. 两级切块(标题+句子)")

    # 为了方便对比，统一改名叫"两级切块"
    b["label"] = "B. 两级切块(标题+句子)"

    print("=" * 66)
    print("检索评测：固定长度硬切  vs  两级切块")
    print("=" * 66)
    print(f"文档：{DOC.name}（{len(text)} 字）｜ 评测集：{len(EVAL_SET)} 个问题")
    print(f"向量化：local-hash 1024 维（两组建索引参数完全相同，只改切块方式）\n")

    header = f"{'策略':<26}{'块数':>6}{'hit@1':>9}{'hit@4':>9}{'块完整率':>11}{'平均块长':>10}"
    print(header)
    print("-" * 66)
    for r in (a, b):
        print(f"{r['label']:<26}{r['chunks']:>6}{r['hit@1']:>8.0%}"
              f"{r['hit@4']:>9.0%}{r['完整性']:>10.0%}{r['avg_len']:>10.0f}")

    print("\n" + "=" * 66)
    print("提升幅度")
    print("=" * 66)
    print(f"  hit@1    : {a['hit@1']:.0%} → {b['hit@1']:.0%}"
          f"   ({'+' if b['hit@1'] >= a['hit@1'] else ''}{(b['hit@1'] - a['hit@1']) * 100:.0f} 个百分点)")
    print(f"  hit@4    : {a['hit@4']:.0%} → {b['hit@4']:.0%}"
          f"   ({'+' if b['hit@4'] >= a['hit@4'] else ''}{(b['hit@4'] - a['hit@4']) * 100:.0f} 个百分点)")
    print(f"  块完整率 : {a['完整性']:.0%} → {b['完整性']:.0%}"
          f"   ({'+' if b['完整性'] >= a['完整性'] else ''}{(b['完整性'] - a['完整性']) * 100:.0f} 个百分点)")

    print("\n逐题对比（✓ = 该策略的 top-1 命中标准答案所在块）")
    print(f"{'问题':<28}{'硬切':>6}{'两级':>6}")
    print("-" * 66)
    for (q, h1, _), (_, h1b, _) in zip(a["rows"], b["rows"]):
        print(f"{q:<28}{'✓' if h1 else '✗':>6}{'✓' if h1b else '✗':>6}")

    # 落盘一份，方便贴到 README
    out = ROOT / "docs" / "评测结果.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "# 检索评测结果\n\n"
        f"文档：`{DOC.name}`（{len(text)} 字）｜ 评测集：{len(EVAL_SET)} 个问题\n\n"
        f"| 策略 | 块数 | hit@1 | hit@4 | 块完整率 | 平均块长 |\n"
        f"| --- | --- | --- | --- | --- | --- |\n"
        f"| {a['label']} | {a['chunks']} | {a['hit@1']:.0%} | {a['hit@4']:.0%} | {a['完整性']:.0%} | {a['avg_len']:.0f} |\n"
        f"| {b['label']} | {b['chunks']} | {b['hit@1']:.0%} | {b['hit@4']:.0%} | {b['完整性']:.0%} | {b['avg_len']:.0f} |\n\n"
        "两组唯一的区别是切块方式，向量化与检索参数完全相同。\n\n"
        "复现：`python tools/eval_retrieval.py`\n",
        encoding="utf-8",
    )
    print(f"\n结果已写入 {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
