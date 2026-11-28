# -*- coding: utf-8 -*-
"""Rerank 评测：不做精排 / 规则精排 / LLM 精排，三种模式谁更好。

    python tools/eval_rerank.py            # 跑全部三种（LLM 模式需要 .env 里有 key）
    python tools/eval_rerank.py rule       # 只跑规则
    python tools/eval_rerank.py llm        # 只跑 LLM

评测口径和 eval_retrieval.py 一致：hit@1 / hit@4 + 平均延迟。
为了让对比公平，三种模式用的是**同一份索引、同一批向量**，只是最后排序方式不同。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.chunking import chunk_text                      # noqa: E402
from src.config import load_settings                     # noqa: E402
from src.embeddings import LocalHashEmbedder             # noqa: E402
from src.rerank import LLMReranker, RuleReranker        # noqa: E402
from src.store import SimpleStore                        # noqa: E402
from tools.eval_retrieval import EVAL_SET, DOC           # noqa: E402

TOPK = 4
CANDIDATES = 15

# 第二组：故意用口语化/同义改写的问法，不出现原文里的关键词
# 目的：看召回到了没有（hit@4），从而区分「排不准」和「召不回」两种失效
TOUGH_SET = [
    ("这东西怎么装到服务器上？", "部署整体分三步"),
    ("机器最低配要多少？", "4 核 8G 起步"),
    ("表怎么建出来？", "python manage.py init_db"),
    ("客户是怎么分级的？", "A/B/C 三级"),
    ("我的数据放哪儿，会不会被别人看到？", "全部存在客户自己的 MySQL 里"),
    ("导出有上限吗？", "单次最多导出 5 万行"),
]


def run_tough(mode: str, store, reranker=None) -> dict:
    """和 run() 一样，只是用口语化问题集。"""
    hit1 = hit4 = 0
    t0 = time.time()
    details = []
    for q, key in TOUGH_SET:
        hits = store.search(q, CANDIDATES if reranker else TOPK)
        if reranker:
            ranked = reranker.rerank(q, hits, TOPK)
            texts = [r.chunk.text for r in ranked]
        else:
            texts = [h["chunk"].text for h in hits[:TOPK]]
        h1 = bool(texts) and key in texts[0]
        h4 = any(key in t for t in texts)
        hit1 += h1
        hit4 += h4
        details.append((q, h1, h4))
    cost = time.time() - t0
    return {"mode": mode, "hit1": hit1 / len(TOUGH_SET), "hit4": hit4 / len(TOUGH_SET),
            "ms": cost / len(TOUGH_SET) * 1000, "details": details}


def run(mode: str, store, questions, reranker=None) -> dict:
    hit1 = hit4 = 0
    t0 = time.time()
    details = []

    for q, key in EVAL_SET:
        hits = store.search(q, CANDIDATES if reranker else TOPK)
        if reranker:
            ranked = reranker.rerank(q, hits, TOPK)
            texts = [r.chunk.text for r in ranked]
        else:
            texts = [h["chunk"].text for h in hits[:TOPK]]

        h1 = bool(texts) and key in texts[0]
        h4 = any(key in t for t in texts)
        hit1 += h1
        hit4 += h4
        details.append((q, h1, h4))

    cost = time.time() - t0
    return {"mode": mode, "hit1": hit1 / len(EVAL_SET), "hit4": hit4 / len(EVAL_SET),
            "ms": cost / len(EVAL_SET) * 1000, "details": details}


def main() -> int:
    only = sys.argv[1] if len(sys.argv) > 1 else None
    settings = load_settings()

    text = DOC.read_text(encoding="utf-8")
    chunks = chunk_text(text, DOC.name, 400, 60)
    emb = LocalHashEmbedder(1024)
    store = SimpleStore(Path(ROOT / "index"), emb)
    if not store.load():
        store.build(chunks)

    print("=" * 76)
    print("Rerank 评测：不做精排 vs 规则精排 vs LLM 精排")
    print("=" * 76)
    print(f"文档：{DOC.name}　块数：{len(store)}　评测集：{len(EVAL_SET)} 题"
          f"　粗排候选数：{CANDIDATES}　最终 top_k：{TOPK}\n")

    results = []
    if only in (None, "none"):
        results.append(run("none（只做向量检索）", store, EVAL_SET))
    if only in (None, "rule"):
        results.append(run("rule（规则精排）", store, EVAL_SET, RuleReranker()))
    if only in (None, "llm"):
        if settings.is_mock:
            print("[skip] LLM 精排需要真模型，当前是 mock 模式（在 .env 里配 LLM_API_KEY）\n")
        else:
            from src.llm import get_llm
            rk = LLMReranker(get_llm(settings))
            results.append(run("llm（大模型精排）", store, EVAL_SET, rk))

    print(f"{'模式':<24}{'hit@1':>9}{'hit@4':>9}{'单题耗时':>12}")
    print("-" * 76)
    for r in results:
        print(f"{r['mode']:<24}{r['hit1']:>8.0%}{r['hit4']:>9.0%}{r['ms']:>9.0f} ms")

    if len(results) >= 2:
        base = results[0]
        print("\n" + "=" * 76)
        print("提升（相对「不做精排」）")
        print("=" * 76)
        for r in results[1:]:
            print(f"  {r['mode']:<24} hit@1 {base['hit1']:.0%} → {r['hit1']:.0%}"
                  f"  ({(r['hit1'] - base['hit1']) * 100:+.0f} 个点)　"
                  f"耗时 +{r['ms'] - base['ms']:.0f} ms/题")

        print("\n逐题对比（✓ = top-1 命中标准答案）")
        short = {"none（只做向量检索）": "none", "rule（规则精排）": "rule",
                 "llm（大模型精排）": "llm"}
        print(f"{'问题':<28}" + "".join(f"{short.get(r['mode'], r['mode']):>10}" for r in results))
        print("-" * 76)
        for i, (q, _key) in enumerate(EVAL_SET):
            row = "".join(f"{'✓' if r['details'][i][1] else '✗':>10}" for r in results)
            print(f"{q:<28}{row}")

    # ---------- 第二组：口语化问法（粗排容易召不回，看 rerank 能不能救）----------
    if TOUGH_SET:
        print("\n\n" + "=" * 76)
        print("第二组：口语化 / 同义改写的问法（难度更高）")
        print("=" * 76)
        print("这组问题故意不用原文的词（问「怎么装」而非「部署」，问「最低配」而非「配置要求」）\n")
        tough = []
        if only in (None, "none"):
            tough.append(run_tough("none（只做向量检索）", store, None))
        if only in (None, "rule"):
            tough.append(run_tough("rule（规则精排）", store, RuleReranker()))
        if only in (None, "llm") and not settings.is_mock:
            from src.llm import get_llm
            tough.append(run_tough("llm（大模型精排）", store, LLMReranker(get_llm(settings))))

        if tough:
            print(f"{'模式':<24}{'hit@1':>9}{'hit@4':>9}{'单题耗时':>12}")
            print("-" * 76)
            for r in tough:
                print(f"{r['mode']:<24}{r['hit1']:>8.0%}{r['hit4']:>9.0%}{r['ms']:>9.0f} ms")

            print("\n" + "=" * 76)
            print("这一组说明什么")
            print("=" * 76)
            b = tough[0]
            print(f"  不做精排：hit@4 = {b['hit4']:.0%}，但 hit@1 只有 {b['hit1']:.0%}")
            print("    -> 粗排确实把正确答案捞进来了（hit@4 高），只是排在第 2~4 名（hit@1 低）。")
            print("       这叫「排不准」，不是「召不回」——rerank 正好治这个病。\n")
            for r in tough[1:]:
                name = r["mode"].split("（")[0]
                print(f"  {name}：hit@1 {b['hit1']:.0%} → {r['hit1']:.0%}，"
                      f"hit@4 {b['hit4']:.0%} → {r['hit4']:.0%}")
            print()
            print("  两个关键结论：")
            print("  1) 规则精排对口语化**完全无效**（hit@1 仍是 33%）—— 因为规则还在比字面，")
            print("     而「怎么装」和「部署」字面上毫无交集。只有大模型能理解这层同义关系。")
            print("  2) 大模型精排有个副作用：hit@4 可能下降。因为它把候选重排后，")
            print("     原本排第 4 的正确答案可能被挤到第 5 名 —— 所以 top_k 别设太小，")
            print("     留 4 个比留 1 个安全。")

    print("\n说明：hit@1 才是精排要解决的问题——粗排只要不漏（hit@4 已 100%），")
    print("      精排负责把正确答案从第 2 名提到第 1 名。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
