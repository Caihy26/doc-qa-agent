# -*- coding: utf-8 -*-
"""环境自检：把"为什么跑不起来"的排查成本降到最低。

    python check_env.py

它会告诉你：Python 版本够不够、依赖缺哪个、当前是 mock 还是真模型、
索引建了没有、检索能不能命中、工具能不能调。
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

OK, BAD, WARN = "[ OK ]", "[FAIL]", "[WARN]"


def check_python() -> None:
    v = sys.version_info
    flag = OK if v >= (3, 9) else BAD
    print(f"{flag} Python {v.major}.{v.minor}.{v.micro}（需要 >= 3.9）")


def check_packages() -> list[str]:
    need = {
        "numpy": "必需",
        "docx": "读 .docx 需要（pip install python-docx）",
        "pypdf": "读 .pdf 需要（pip install pypdf）",
        "fastapi": "起 API 需要（pip install fastapi uvicorn）",
        "streamlit": "网页界面需要（pip install streamlit）",
        "chromadb": "可选，装了会自动替代内置向量库",
    }
    missing: list[str] = []
    for mod, why in need.items():
        try:
            importlib.import_module(mod)
            print(f"{OK} {mod}")
        except ImportError:
            print(f"{WARN} {mod} 未安装 —— {why}")
            missing.append(mod)
    return missing


def main() -> int:
    print("=" * 56)
    print("文档问答 Agent · 环境自检")
    print("=" * 56)

    print("\n-- Python --")
    check_python()

    print("\n-- 依赖 --")
    missing = check_packages()

    print("\n-- 配置 --")
    from src.config import load_settings
    s = load_settings()
    print(f"{OK} 模型：{s.describe()}")
    print(f"{OK} 向量化：{'api / ' + s.embed_model if s.embed_provider == 'api' else 'local 哈希向量（离线）'}")
    print(f"{OK} 检索：top_k={s.top_k}, chunk_size={s.chunk_size}, overlap={s.chunk_overlap}")
    print(f"{OK} 数据目录：{s.data_dir}")
    print(f"{OK} 索引目录：{s.index_dir}")
    if s.is_mock:
        print(f"{WARN} 当前是 Mock 模式（不需要 Key，但回答是抽取式而非大模型生成）")
        print("       想接真模型：复制 .env.example 为 .env，填 LLM_PROVIDER / API_KEY / MODEL")

    print("\n-- 索引与检索 --")
    from src.agent import Agent
    agent = Agent(s)
    st = agent.stats()
    if st["chunks"]:
        print(f"{OK} 索引已有 {st['chunks']} 个块（{st['store_backend']}）")
        hits = agent.retrieve("部署分几步", top_k=3)
        if hits:
            print(f"{OK} 检索可用，Top1：{hits[0].source} / {hits[0].heading} "
                  f"（相似度 {hits[0].score:.3f}）")
        else:
            print(f"{BAD} 检索没有结果，检查向量维度是否一致（换过 EMBED_DIM 需要重建索引）")
    else:
        print(f"{WARN} 索引为空，先跑：python run_build_index.py")

    print("\n-- 工具 --")
    from src.tools import call_tool
    r = call_tool("calculate", {"expression": "1+1"})
    print(f"{OK if r.get('result') == 2 else BAD} calculate → {r}")
    r = call_tool("get_current_time", {})
    print(f"{OK if 'human' in r else BAD} get_current_time → {r.get('human')}")
    r = call_tool("query_local_data", {"sql": "SELECT COUNT(*) AS c FROM orders"})
    print(f"{OK if 'rows' in r else BAD} query_local_data → {r.get('rows')}")

    print("\n-- 端到端 --")
    a = agent.answer("部署分几步？")
    print(f"{OK if a.text else BAD} 问答链路：{a.text[:80] or '（空）'}")

    print("\n" + "=" * 56)
    if missing:
        print("缺失依赖：" + ", ".join(missing))
        print("一键安装：pip install -r requirements.txt")
    else:
        print("依赖齐全，可以开跑：python run_build_index.py")
    print("=" * 56)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
