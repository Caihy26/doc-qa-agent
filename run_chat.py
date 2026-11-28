# -*- coding: utf-8 -*-
"""命令行问答：不开网页、不起服务，直接在终端里连续对话。

    python run_chat.py

输入 exit / quit 退出。这条路径同时是排查问题的最快方式：
服务起不来时先跑这个，能定位是模型/索引的问题还是 Web 层的问题。
"""
from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.agent import Agent
from src.config import load_settings


def main() -> int:
    settings = load_settings()
    agent = Agent(settings)
    stats = agent.stats()

    if not stats["chunks"]:
        print("[!] 索引是空的，先跑：python run_build_index.py\n")

    print("=" * 56)
    print("文档问答 Agent（命令行）")
    print(f"  模型 : {stats['llm']}")
    print(f"  索引 : {stats['chunks']} 块 / {stats['store_backend']}")
    print("  输入 exit 退出")
    print("=" * 56)

    history: list[dict] = []
    while True:
        try:
            q = input("\n你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            return 0
        if not q:
            continue
        if q.lower() in ("exit", "quit", ":q"):
            return 0

        ans = agent.answer(q, history)
        print("\n小档 >", ans.text)

        if ans.tool_trace:
            print("\n  ── 工具调用 ──")
            for t in ans.tool_trace:
                flag = "OK" if t["ok"] else "FAIL"
                print(f"  [{flag}] {t['tool']}({t['arguments']})")
        if ans.sources:
            print("\n  ── 参考来源 ──")
            for s in ans.sources:
                print(f"  · {s.source} / {s.heading}  相似度 {s.score:.3f}")

        history.append({"role": "user", "content": q})
        history.append({"role": "assistant", "content": ans.text})


if __name__ == "__main__":
    raise SystemExit(main())
