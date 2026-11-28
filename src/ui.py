# -*- coding: utf-8 -*-
"""Streamlit 前端：上传文档 + 对话 + 展开看检索来源和工具调用。

启动：
    streamlit run src/ui.py

为什么把"检索来源"和"工具调用"都摊开显示：
    既能验证答案不是编的，也能看到 Function Calling 的真实执行过程。
    只显示一个答案气泡的界面，说服力差一半。
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.agent import Agent              # noqa: E402
from src.config import load_settings     # noqa: E402

st.set_page_config(page_title="文档问答 Agent", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner=False)
def get_agent():
    return Agent(load_settings())


agent = get_agent()
stats = agent.stats()

# ---------------------------------------------------------------- 侧边栏
with st.sidebar:
    st.header("📚 资料库")
    st.caption(f"当前索引：**{stats['chunks']}** 个块 · 向量库 `{stats['store_backend']}`")

    uploaded = st.file_uploader("上传文档（可多选）",
                                type=["md", "txt", "docx", "pdf"],
                                accept_multiple_files=True)
    if uploaded and st.button("建立索引", type="primary", use_container_width=True):
        with st.spinner("解析、切块、向量化中…"):
            saved: list[Path] = []
            up_dir = ROOT / "data" / "uploads"
            up_dir.mkdir(parents=True, exist_ok=True)
            for f in uploaded:
                p = up_dir / f.name
                p.write_bytes(f.getvalue())
                saved.append(p)
            try:
                res = agent.ingest(saved + [ROOT / "data"])
                st.success(f"完成：{res['files']} 个文件 → {res['chunks']} 个块"
                           f"（{res['backend']} / {res['embedder']}）")
                st.rerun()
            except Exception as e:
                st.error(f"{type(e).__name__}: {e}")

    if st.button("用 data/ 目录重建索引", use_container_width=True):
        with st.spinner("重建中…"):
            res = agent.ingest([ROOT / "data"])
        st.success(f"{res['files']} 个文件 → {res['chunks']} 个块")

    st.divider()
    st.subheader("⚙️ 运行参数")
    st.caption(f"模型：{stats['llm']}")
    st.caption(f"向量化：{stats['embedder']}")
    top_k = st.slider("检索块数 top-k", 1, 10, stats["top_k"])
    show_debug = st.toggle("显示检索来源与工具调用", value=True)
    if st.button("清空对话", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------------- 主区
st.title("📄 文档问答 Agent")
st.caption("RAG 检索增强 + Function Calling 工具调用｜资料里没有的不会硬编，涉及数据问题会去查库")

if "messages" not in st.session_state:
    st.session_state.messages = []

for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        meta = msg.get("meta")
        if meta and show_debug:
            with st.expander("🔍 检索来源" + (" / 🛠 工具调用" if meta.get("tool_trace") else "")):
                if msg["role"] == "assistant":
                    if meta.get("sources"):
                        st.markdown("**命中的资料片段**")
                        for s in meta["sources"]:
                            st.markdown(
                                f"- `{s['source']}` · {s['heading']} "
                                f"（相似度 {s['score']}）  \n  {s['preview'][:120]}…"
                            )
                    for t in meta.get("tool_trace") or []:
                        st.markdown(f"**工具 `{t['tool']}`** → "
                                    f"{'✅ 成功' if t['ok'] else '❌ 失败'}")
                        st.code(f"参数：{t['arguments']}\n结果：{t['result']}", language="json")

question = st.chat_input("问点什么，比如：部署分几步？／已支付订单总额多少？／(128000+356000)*0.06")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    history = [{"role": m["role"], "content": m["content"]}
               for m in st.session_state.messages[:-1]]

    with st.chat_message("assistant"):
        placeholder = st.empty()
        text = ""
        sources: list[dict] = []
        trace: list[dict] = []

        for event in agent.answer_stream(question, history):
            if event["type"] == "sources":
                sources = event["data"]
            elif event["type"] == "tool":
                trace.append(event["data"])
                st.status(f"调用工具 {event['data']['tool']}…", state="running")
            elif event["type"] == "delta":
                text += event["text"]
                placeholder.markdown(text + "▌")
            elif event["type"] == "error":
                text += f"\n\n> ⚠️ {event['message']}"
        placeholder.markdown(text or "_（空回答）_")

        if show_debug:
            with st.expander("🔍 检索来源" + (" / 🛠 工具调用" if trace else ""), expanded=bool(trace)):
                st.markdown("**命中的资料片段**")
                for s in sources:
                    st.markdown(f"- `{s['source']}` · {s['heading']} （相似度 {s['score']}）")
                for t in trace:
                    st.markdown(f"**工具 `{t['tool']}`** → {'✅ 成功' if t['ok'] else '❌ 失败'}")
                    st.code(f"参数：{t['arguments']}\n结果：{t['result']}", language="json")

    st.session_state.messages.append(
        {"role": "assistant", "content": text,
         "meta": {"sources": sources, "tool_trace": trace}}
    )
