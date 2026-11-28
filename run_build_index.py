# -*- coding: utf-8 -*-
"""一键建索引：把 data/ 下所有文档读进来、切块、向量化、落盘。

    python run_build_index.py                 # 用 data/ 目录
    python run_build_index.py data docs       # 指定多个目录或文件
    python run_build_index.py 我的产品手册.pdf  # 单个文件

跑完会在 index/ 下生成 meta.json + vectors.npy（SimpleStore），或由 Chroma 落库。
"""
from __future__ import annotations

import sys
import time

# Windows 控制台中文输出
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.agent import Agent
from src.config import ROOT, load_settings


def main() -> int:
    paths = sys.argv[1:] or [str(ROOT / "data")]
    settings = load_settings()

    print("=" * 56)
    print("文档问答 Agent · 建索引")
    print(f"  文档来源 : {', '.join(paths)}")
    print(f"  模型     : {settings.describe()}")
    print(f"  切块参数 : size={settings.chunk_size} overlap={settings.chunk_overlap}")
    print(f"  检索     : top_k={settings.top_k}")
    print("=" * 56)

    t0 = time.time()
    agent = Agent(settings)
    res = agent.ingest(paths)
    cost = time.time() - t0

    if not res.get("chunks"):
        print("\n[!] 没有切出任何块。检查目录里是否有 .md/.txt/.docx/.pdf 文件。")
        return 1

    print(f"\n完成，用时 {cost:.2f}s")
    print(f"  文件数   : {res['files']}")
    print(f"  切块数   : {res['chunks']}")
    print(f"  向量库   : {res['backend']}")
    print(f"  向量化   : {res['embedder']}")
    print(f"  索引位置 : {settings.index_dir}")
    print("\n下一步：")
    print("  python run_chat.py            # 命令行直接问")
    print("  uvicorn src.api:app --port 8000   # 起 API")
    print("  streamlit run src/ui.py       # 起网页")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
