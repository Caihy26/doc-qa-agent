# -*- coding: utf-8 -*-
"""API 连通性诊断：分三步定位问题，不要一上来就怪代码。

    1) Key 能不能通过鉴权     -> 列模型 / 简单 chat
    2) 模型会不会调工具        -> 带 tools 的请求
    3) agent 端到端能不能用    -> 检索 + 工具 + 生成

    python test_api.py
"""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import load_settings      # noqa: E402


def post(url: str, key: str, payload: dict, timeout: int = 60) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return {"ok": True, "data": json.loads(r.read().decode("utf-8"))}
    except urllib.error.HTTPError as e:
        return {"ok": False, "status": e.code,
                "error": e.read().decode("utf-8", "ignore")[:400]}
    except urllib.error.URLError as e:
        return {"ok": False, "error": f"网络不可达：{e.reason}"}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def main() -> int:
    s = load_settings()
    print("=" * 60)
    print("API 连通性诊断")
    print("=" * 60)
    print(f"  provider : {s.provider}")
    print(f"  base     : {s.api_base}")
    print(f"  model    : {s.model}")
    print(f"  key      : {s.api_key[:8]}...{s.api_key[-4:]}（长度 {len(s.api_key)}）")
    print(f"  is_mock  : {s.is_mock}")

    if not s.api_key.startswith("sk-"):
        print("\n[!] key 看起来不是标准格式（应以 sk- 开头）")

    fail = 0

    # ---------- 1. 基础 chat ----------
    print("\n[1/3] 基础对话（验证 key 有效 + 余额充足）")
    r = post(f"{s.api_base}/chat/completions", s.api_key, {
        "model": s.model,
        "messages": [{"role": "user", "content": "只回复两个字：收到"}],
        "max_tokens": 20,
        "temperature": 0,
    })
    if r["ok"]:
        msg = r["data"]["choices"][0]["message"]["content"].strip()
        usage = r["data"].get("usage", {})
        print(f"    OK  模型回复：{msg}")
        print(f"        用量：prompt={usage.get('prompt_tokens')} "
              f"completion={usage.get('completion_tokens')}")
    else:
        fail += 1
        print(f"    FAIL  {r.get('status', '')} {r.get('error')}")
        if r.get("status") == 401:
            print("          → key 无效或已失效，去 platform.deepseek.com 重新生成")
        elif r.get("status") == 402:
            print("          → 余额不足，需要充值")
        elif r.get("status") == 429:
            print("          → 请求太频繁，等一会再试")
        elif "网络不可达" in str(r.get("error")):
            print("          → 检查网络 / 代理 / 防火墙")

    # ---------- 2. Function Calling ----------
    print("\n[2/3] Function Calling（验证模型会不会调工具）")
    tools = [{
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取当前时间",
            "parameters": {"type": "object", "properties": {
                "timezone_name": {"type": "string"}
            }},
        },
    }]
    r2 = post(f"{s.api_base}/chat/completions", s.api_key, {
        "model": s.model,
        "messages": [{"role": "user", "content": "现在几点？"}],
        "tools": tools,
        "tool_choice": "auto",
        "max_tokens": 100,
    }, timeout=90)
    if r2["ok"]:
        msg = r2["data"]["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        if calls:
            fn = calls[0]["function"]
            print(f"    OK  模型决定调用：{fn['name']}({fn['arguments']})")
        else:
            print(f"    WARN 模型没有调工具，直接回答：{(msg.get('content') or '')[:60]}")
            print("         → 工具仍可用，只是这次模型选了直接答")
    else:
        fail += 1
        print(f"    FAIL  {r2.get('status', '')} {r2.get('error')}")

    # ---------- 3. agent 端到端 ----------
    print("\n[3/3] Agent 端到端（检索 + 工具 + 生成）")
    try:
        from src.agent import Agent
        agent = Agent(s)
        print(f"    索引：{agent.stats()['chunks']} 个块")
        for q in ["部署分几步？", "已支付订单总额多少？"]:
            ans = agent.answer(q)
            tools_used = [t["tool"] for t in ans.tool_trace]
            print(f"\n    问：{q}")
            print(f"    答：{ans.text[:200].replace(chr(10), ' ')}")
            print(f"    来源：{len(ans.sources)} 条 ｜ 工具：{tools_used or '无'}")
            if not ans.text.strip():
                fail += 1
                print("    FAIL 空回答")
    except Exception as e:
        fail += 1
        print(f"    FAIL  {type(e).__name__}: {e}")

    print("\n" + "=" * 60)
    print("结论：" + ("全部通过，可以用了" if fail == 0 else f"{fail} 项需要处理"))
    print("=" * 60)
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
