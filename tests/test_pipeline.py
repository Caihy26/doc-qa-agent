# -*- coding: utf-8 -*-
"""离线冒烟测试：不联网、不需要 API Key、不依赖 fastapi/streamlit。

直接跑：
    python tests/test_pipeline.py

它会把「读文档 → 切块 → 建索引 → 检索 → 工具调用 → 出答案」整条链路走一遍，
任何一环坏了都会在这里暴露，且全程不依赖模型服务。
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.agent import Agent                      # noqa: E402
from src.chunking import chunk_text, split_sections   # noqa: E402
from src.config import Settings                  # noqa: E402
from src.tools import call_tool, init_db         # noqa: E402

PASS, FAIL = 0, 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name}  {detail}")


def section(title: str) -> None:
    print(f"\n=== {title} ===")


SAMPLE = """# 部署手册

## 一、环境准备

服务器要求 4 核 8G 起步。需要预装 Python 3.10+、MySQL 8.0。

## 二、初始化数据库

执行 init_db 脚本创建表结构。脚本是幂等的，重复执行不会清空数据。

### 2.1 配置连接串

在 config.yaml 里填写数据库连接串。

## 三、启动服务

生产环境用 gunicorn 托管，Nginx 反向代理到 8000 端口。
"""


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="rag_selftest_"))

    # ---------------------------------------------------------- 1. 切块
    section("1. 切块：标题层级 + 句子切分")
    sections = split_sections(SAMPLE)
    check("识别出多个章节", len(sections) >= 4, f"got {len(sections)}")
    headings = [h for h, _ in sections]
    check("保留了标题路径", any("二、初始化数据库" in h and "2.1" in h for h in headings),
          str(headings))
    chunks = chunk_text(SAMPLE, "部署手册.md", chunk_size=120, overlap=30)
    check("切出多个块", len(chunks) >= 3, f"got {len(chunks)}")
    check("每块都带章节信息", all(c.heading for c in chunks))
    check("块长度受控", all(len(c.text) <= 200 for c in chunks),
          f"max={max(len(c.text) for c in chunks)}")
    check("块 id 唯一", len({c.id for c in chunks}) == len(chunks))

    # ---------------------------------------------------------- 2. 索引与检索
    section("2. 建索引 + 检索")
    settings = Settings(
        provider="mock", index_dir=tmp / "index", data_dir=tmp / "data",
        chunk_size=120, chunk_overlap=30, top_k=3, embed_provider="local",
    )
    agent = Agent(settings)
    result = agent.ingest([ROOT / "data"])
    check("读到示例文档", result["files"] >= 1, str(result))
    check("索引里有块", result["chunks"] > 0, str(result))
    print(f"    文件数={result['files']} 块数={result['chunks']} "
          f"向量库={result['backend']} 向量化={result['embedder']}")

    hits = agent.retrieve("部署分几步？", top_k=3)
    check("检索有结果", len(hits) > 0)
    if hits:
        print(f"    Top1: {hits[0].source} / {hits[0].heading} / 相似度 {hits[0].score:.3f}")
        check("Top1 命中部署相关章节", "部署" in hits[0].heading or "部署" in hits[0].preview)

    hits2 = agent.retrieve("订单取消后还能恢复吗", top_k=3)
    check("换个问题也能命中", len(hits2) > 0,
          str([h.heading for h in hits2]))
    if hits2:
        print(f"    Top1: {hits2[0].source} / {hits2[0].heading}")

    # ---------------------------------------------------------- 3. 工具
    section("3. 三个工具")
    r = call_tool("calculate", {"expression": "(128000+356000)*0.06"})
    check("计算工具正确", abs(r.get("result", 0) - 29040) < 0.01, str(r))
    r = call_tool("calculate", {"expression": "__import__('os').system('dir')"})
    check("计算工具拦截危险表达式", "error" in r, str(r))
    r = call_tool("get_current_time", {"timezone_name": "Asia/Shanghai"})
    check("时间工具可用", "human" in r, str(r))
    init_db(settings.data_dir / "sample.db")
    r = call_tool("query_local_data",
                  {"sql": "SELECT city, SUM(amount) AS total FROM orders "
                          "WHERE status!='已取消' GROUP BY city ORDER BY total DESC"})
    check("数据工具返回行", r.get("row_count", 0) >= 1, str(r))
    r = call_tool("query_local_data", {"sql": "DELETE FROM orders"})
    check("数据工具拒绝写操作", "error" in r, str(r))

    # ---------------------------------------------------------- 4. 端到端问答
    section("4. 端到端问答（MockLLM）")
    a = agent.answer("部署分几步？")
    check("有答案", bool(a.text), a.text)
    check("带出处", len(a.sources) > 0, str(a.sources))
    print(f"    答案：{a.text[:100]}...")

    a2 = agent.answer("现在几点了？")
    check("触发了时间工具", any(t["tool"] == "get_current_time" for t in a2.tool_trace),
          str(a2.tool_trace))
    print(f"    答案：{a2.text[:80]}")

    a3 = agent.answer("2026 年各城市已支付订单总额是多少？按城市汇总")
    check("触发了数据工具", any(t["tool"] == "query_local_data" for t in a3.tool_trace),
          str(a3.tool_trace))
    print(f"    答案：{a3.text[:120]}")

    a4 = agent.answer("(128000+356000)*0.06 等于多少？")
    check("触发了计算工具", any(t["tool"] == "calculate" for t in a4.tool_trace),
          str([t["tool"] for t in a4.tool_trace]))
    print(f"    答案：{a4.text[:80]}")

    # ---------------------------------------------------------- 5. 流式
    section("5. 流式输出（SSE 事件流）")
    events = list(agent.answer_stream("订单有哪几种状态？"))
    kinds = [e["type"] for e in events]
    check("有 sources 事件", "sources" in kinds, str(kinds))
    check("有 delta 事件", kinds.count("delta") > 1, str(kinds[:6]))
    check("以 done 结尾", kinds[-1] == "done", str(kinds[-3:]))
    text = "".join(e.get("text", "") for e in events if e["type"] == "delta")
    check("流式内容拼回来是完整答案", len(text) > 20, text[:60])

    # ---------------------------------------------------------- 汇总
    print(f"\n{'=' * 46}\n结果：通过 {PASS} 项，失败 {FAIL} 项")
    print(f"索引目录：{tmp / 'index'}")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
