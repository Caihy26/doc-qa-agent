# -*- coding: utf-8 -*-
"""对比两个向量库实现：结果是否一致、各自多快。

    python tools/compare_store.py

这是"分层抽象"的验证：换向量库只改 .env 里的 STORE_BACKEND，
src/ 下所有代码一行不动。本脚本用同一批问题分别打两套后端，
比较 top-k 结果是否一致、耗时差多少。

结论通常是：**结果完全一致**（同一批向量、同一套余弦相似度），
但小数据量下 numpy 反而更快——Chroma 的优势要到上万条向量才体现出来。
这个"和直觉相反"的结论值得记住：不要为了用数据库而用数据库。
"""
from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.chunking import chunk_text                    # noqa: E402
from src.config import Settings                        # noqa: E402
from src.embeddings import LocalHashEmbedder           # noqa: E402
from src.store import ChromaStore, SimpleStore         # noqa: E402
from tools.eval_retrieval import EVAL_SET, DOC         # noqa: E402


def build(store, chunks):
    t0 = time.time()
    store.build(chunks)
    return time.time() - t0


def run_queries(store, questions, top_k=4):
    t0 = time.time()
    out = []
    for q in questions:
        hits = store.search(q, top_k)
        out.append([h["chunk"].id for h in hits])
    cost = time.time() - t0
    return out, cost


def main() -> int:
    text = DOC.read_text(encoding="utf-8")
    chunks = chunk_text(text, DOC.name, 400, 60)
    questions = [q for q, _ in EVAL_SET]
    tmp = Path(tempfile.mkdtemp(prefix="cmp_store_"))

    print("=" * 68)
    print("向量库对比：SimpleStore（numpy） vs ChromaStore")
    print("=" * 68)
    print(f"文档：{DOC.name}　块数：{len(chunks)}　问题数：{len(questions)}　top_k=4\n")

    results = {}
    for name, factory in [
        ("simple", lambda: SimpleStore(tmp / "simple", LocalHashEmbedder(1024))),
        ("chroma", lambda: ChromaStore(tmp / "chroma", LocalHashEmbedder(1024))),
    ]:
        try:
            store = factory()
        except Exception as e:
            print(f"[{name}] 初始化失败：{type(e).__name__}: {e}")
            if name == "chroma":
                print("        （没装 chromadb 就跑不了这一组，pip install chromadb）")
            continue
        t_build = build(store, chunks)
        hits, t_query = run_queries(store, questions)
        results[name] = {"build": t_build, "query": t_query, "hits": hits,
                         "backend": store.backend}

    if len(results) < 2:
        print("\n只跑通了一组，无法对比。")
        return 1

    print(f"{'实现':<10}{'建索引':>10}{'12 次查询':>14}{'单次查询':>14}")
    print("-" * 68)
    for name, r in results.items():
        print(f"{name:<10}{r['build']:>9.2f}s{r['query'] * 1000:>12.0f}ms"
              f"{r['query'] / len(questions) * 1000:>12.1f}ms")

    # ---------- 结果是否一致 ----------
    same = sum(1 for a, b in zip(results["simple"]["hits"], results["chroma"]["hits"])
               if a == b)
    total = len(questions)
    print("\n" + "=" * 68)
    print(f"top-4 结果完全一致的问题：{same}/{total}")
    print("=" * 68)
    if same == total:
        print("✓ 两套后端返回的顺序和内容完全相同 —— 说明上层代码确实不依赖具体实现，")
        print("  这就是「换向量库只实现 4 个方法（build/load/search/__len__）」的意义。")
    else:
        print("⚠ 有差异。坐标量化/近似搜索（HNSW 是近似的）都可能造成细微不同，")
        print("  但通常只影响相似度极接近的块之间的排序。")

    print("\n注意：块数只有 12 条时 numpy 反而更快（省了建客户端和序列化的开销）。")
    print("Chroma 的价值在 1 万条以上向量——那时逐条比对就顶不住了，必须靠 ANN 索引。")

    # ---------- 清理 ----------
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
