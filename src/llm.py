# -*- coding: utf-8 -*-
"""大模型客户端：MockLLM（离线规则，默认）与 OpenAICompatLLM（真模型）。

为什么要有 MockLLM：
  1) 没有 API Key 的人也能把整条链路跑通、能看到工具调用、能演示 —— 项目和"跑不起来"是两回事；
  2) 写单元测试时不用花钱、不受网络影响，mock 让 CI/自测成为可能；
  3) 有了 mock 才能写单元测试，让离线验证成为可能。

OpenAICompatLLM 只依赖标准库，兼容 OpenAI / DeepSeek / 通义千问 / 任何 OpenAI 兼容网关。
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Iterator


# ---------------------------------------------------------------- 数据结构
@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict
    raw: str = ""


@dataclass
class LLMResult:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"


class BaseLLM:
    name = "base"

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMResult:
        raise NotImplementedError

    def chat_stream(self, messages: list[dict],
                    tools: list[dict] | None = None) -> Iterator[str]:
        yield self.chat(messages, tools).text


# ================================================================ Mock
_TIME_KW = ("几点", "现在时间", "当前时间", "今天几号", "日期", "星期几", "today", "date", "time")
_CALC_KW = ("计算", "算一下", "等于多少", "多少元", "乘", "加", "减", "除以", "%", "×", "÷")
_DATA_KW = ("订单", "客户", "销售", "金额", "多少笔", "排名", "几单", "业绩", "城市", "数据库", "表里")

_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")
# 中文高频虚词/疑问词，作 bigram 会污染匹配（"多少""怎么""什么"几乎每句都命中）
_STOP_GRAMS = {
    "多少", "怎么", "什么", "哪些", "哪个", "为何", "是不", "不是", "可以", "是否",
    "的话", "了吗", "的", "了", "是", "在", "有", "和", "与", "请", "帮我", "我想",
    "请问", "一下", "怎样", "如何", "为什", "么样", "一共", "总共",
    # 虚化动词：每段文档都有"支持/提供/需要"，拿它们匹配等于没匹配
    "支持", "提供", "需要", "进行", "通过", "使用", "包括", "以及", "应该", "可能",
    "这个", "那个", "我们", "你们", "他们", "现在", "哪种", "几种",
}
# 知识型问法：问"是什么/有哪几种"时，优先答文档，不要去查数据库
_KNOWLEDGE_KW = ("哪几种", "是什么", "什么意思", "定义", "区别", "为什么", "怎么理解", "介绍一下")
# 数据型诉求：出现这些词才认为用户真的想看库里的数据
_DATA_ASK_KW = ("多少", "几笔", "几单", "总额", "合计", "排名", "最高", "最多", "统计", "汇总")


class MockLLM(BaseLLM):
    name = "mock"

    # ---------- 工具决策 ----------
    def _decide_tools(self, question: str) -> list[ToolCall]:
        calls: list[ToolCall] = []
        q = question.lower()

        if any(k in question for k in _TIME_KW):
            calls.append(ToolCall("call_time", "get_current_time", {"timezone_name": "Asia/Shanghai"}))

        # 抽算式：形如 (128000+356000)*0.06 或 3*7
        m = re.search(r"[（(]?\s*\d[\d\.\s\+\-\*/×÷%（）()]*[\d）)]\s*", question)
        if (m and any(op in m.group(0) for op in "+-*/×÷%")) or any(k in question for k in _CALC_KW[:4]):
            expr = m.group(0) if m else ""
            if not expr:
                nums = re.findall(r"\d[\d\.]*", question)
                if len(nums) >= 2:
                    expr = "+".join(nums)
            if expr:
                calls.append(ToolCall("call_calc", "calculate", {"expression": expr}))

        if any(k in q for k in _DATA_KW) or any(k in question for k in _DATA_KW):
            # 问"订单有哪几种状态"是知识型问题，答案在文档里，不该去查库；
            # 只有出现"多少/总额/排名/统计"这类数据诉求时才走 SQL。
            knowledge = any(k in question for k in _KNOWLEDGE_KW)
            wants_data = any(k in question for k in _DATA_ASK_KW)
            if wants_data or not knowledge:
                sql = self._guess_sql(question)
                if sql:
                    calls.append(ToolCall("call_data", "query_local_data", {"sql": sql}))
        return calls

    @staticmethod
    def _guess_sql(question: str) -> str:
        """把自然语言问题粗略映射成 SQL（Mock 专用，真模型会自己写 SQL）。"""
        q = question
        # 问题里点名了某个状态，就按该状态过滤；否则默认排除"已取消"（业务口径）
        named = next((s for s in ("已支付", "已完成", "已发货", "已取消") if s in q), None)
        where = f"WHERE status='{named}'" if named else "WHERE status!='已取消'"

        if "城市" in q:
            return ("SELECT city, COUNT(*) AS cnt, SUM(amount) AS total "
                    f"FROM orders {where} GROUP BY city ORDER BY total DESC")
        if "取消" in q:
            return ("SELECT customer, city, amount, status FROM orders "
                    "WHERE status='已取消' ORDER BY amount DESC")
        if "客户" in q and ("等级" in q or "负责人" in q or "行业" in q):
            return "SELECT name, industry, owner, level FROM customers ORDER BY level"
        if "排名" in q or "最高" in q or "最多" in q:
            return (f"SELECT customer, product, amount FROM orders {where} "
                    "ORDER BY amount DESC")
        if "总额" in q or "销售额" in q or "合计" in q:
            return f"SELECT SUM(amount) AS total, COUNT(*) AS cnt FROM orders {where}"
        if "笔" in q or "几单" in q or "订单" in q:
            return ("SELECT id, customer, product, amount, status, created_at "
                    f"FROM orders {where} ORDER BY amount DESC")
        return ""

    # ---------- 生成 ----------
    CONTEXT_MARK = "以下是检索到的资料："

    @classmethod
    def _pick_context(cls, messages: list[dict]) -> str:
        """只取"资料区"，不要把 system prompt 里的规则句也当资料抽出来。

        agent 注入的 system 内容是「角色规则 + 以下是检索到的资料：+ 【资料 N|…】正文」，
        如果整段拿去做抽取，规则句（"优先依据下面资料回答"）会因为含"资料"二字被抽中，
        答案就会变成复述提示词 —— 这是抽取式实现最典型的坑。
        """
        for m in reversed(messages):
            content = m.get("content") or ""
            if m.get("role") not in ("system", "user") or "【资料" not in content:
                continue
            if cls.CONTEXT_MARK in content:
                content = content.split(cls.CONTEXT_MARK, 1)[1]
            # 丢掉 "【资料 1｜来源：x｜章节：y｜相似度 0.3】" 这类元信息行
            lines = [ln for ln in content.splitlines()
                     if ln.strip() and not ln.strip().startswith("【资料")]
            return "\n".join(lines)
        return ""

    @staticmethod
    def _q_grams(question: str) -> set[str]:
        """把问题拆成中文 bigram + 英文词，避免中文无空格导致整句当一个词匹配不上。"""
        grams: set[str] = set()
        for run in _CJK_RUN.findall(question):
            core = re.sub(r"[吗呢吧啊呀嘛？?]+$", "", run) or run   # "部署吗" -> "部署"
            grams.update(core[i:i + 2] for i in range(len(core) - 1))
            if len(core) == 1:
                grams.add(core)
        grams.update(w.lower() for w in re.findall(r"[a-zA-Z]{2,}", question))
        return {g for g in grams if g not in _STOP_GRAMS}

    @classmethod
    def _extract_sentences(cls, context: str, question: str, limit: int = 2) -> list[str]:
        qs = cls._q_grams(question)
        if not qs:
            return []
        scored: list[tuple[int, float, str, int]] = []
        for order, s in enumerate(re.split(r"(?<=[。！？；\n])", context)):
            s = s.strip(" -\n\t|")
            if len(s) < 8:
                continue
            hits = sum(1 for g in qs if g in s)
            if hits == 0:
                continue
            scored.append((hits, 10.0 / (len(s) + 10), s, order))
        if not scored:
            return []
        # 只保留命中数最高的那一档：命中 1 个词的句子和命中 3 个词的句子不该平起平坐
        best = max(x[0] for x in scored)
        top = [x for x in scored if x[0] == best]
        top.sort(key=lambda x: (-x[1], x[3]))
        return [s for _, _, s, _ in top[:limit]]

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMResult:
        last = messages[-1] if messages else {}
        question = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                question = m.get("content") or ""
                break

        # ---- 已有工具结果：把结果组织成回答，不再调工具 ----
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        if tool_msgs:
            parts = []
            for m in tool_msgs:
                name = m.get("name", "tool")
                try:
                    payload = json.loads(m.get("content") or "{}")
                except json.JSONDecodeError:
                    payload = {"raw": m.get("content")}
                parts.append(self._render_tool(name, payload))
            return LLMResult(text="\n".join(parts), finish_reason="stop")

        # ---- 需要调工具 ----
        if tools and last.get("role") == "user":
            calls = self._decide_tools(question)
            if calls:
                return LLMResult(tool_calls=calls, finish_reason="tool_calls")

        # ---- 纯问答：基于检索上下文做抽取式回答 ----
        ctx = self._pick_context(messages)
        if ctx:
            sents = self._extract_sentences(ctx, question)
            if sents:
                body = "".join(s if s.endswith("。") else s + "。" for s in sents)
                return LLMResult(
                    text=f"根据检索到的资料：{body}\n"
                         f"（这是离线 Mock 模式的抽取式回答；配好 API Key 后会由大模型组织语言。）"
                )
        return LLMResult(text="资料里没有找到相关内容。可以换个问法，或先上传相关的文档再问。")

    @staticmethod
    def _render_tool(name: str, p: dict) -> str:
        if "error" in p:
            return f"工具 {name} 执行失败：{p['error']}（可以换个问法或换参数再试）"
        if name == "get_current_time":
            return f"现在是 {p['human']}（{p['weekday']}，{p['timezone']}）。"
        if name == "calculate":
            return f"{p['expression']} = {p['result']}"
        if name == "query_local_data":
            rows = p.get("rows", [])
            if not rows:
                return f"查询没有结果（SQL：{p.get('sql','')}）。"
            head = " | ".join(p.get("columns", []))
            lines = [f"查询到 {p.get('row_count', len(rows))} 行（SQL：`{p.get('sql','')}`）：",
                     head]
            for r in rows[:10]:
                lines.append(" | ".join(str(v) for v in r.values()))
            if len(rows) > 10:
                lines.append(f"...（共 {len(rows)} 行，已截断显示）")
            return "\n".join(lines)
        return json.dumps(p, ensure_ascii=False)

    def chat_stream(self, messages: list[dict], tools: list[dict] | None = None) -> Iterator[str]:
        text = self.chat(messages, tools).text
        for i in range(0, len(text), 6):        # 模拟流式，让前端能看到逐字输出
            yield text[i:i + 6]
            time.sleep(0.01)


# ================================================================ 真模型
class OpenAICompatLLM(BaseLLM):
    name = "openai-compat"

    def __init__(self, api_base: str, api_key: str, model: str,
                 temperature: float = 0.2, timeout: int = 120):
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.timeout = timeout

    # ---------- 底层 ----------
    def _request(self, payload: dict):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.api_base}/chat/completions",
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            return urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "ignore")[:500]
            raise RuntimeError(f"模型接口返回 {e.code}：{detail}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"连不上模型接口（{self.api_base}）：{e.reason}") from e

    def _payload(self, messages, tools, stream):
        p = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "stream": stream,
        }
        if tools:
            p["tools"] = tools
            p["tool_choice"] = "auto"
        return p

    # ---------- 非流式 ----------
    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMResult:
        resp = self._request(self._payload(messages, tools, False))
        raw = json.loads(resp.read().decode("utf-8"))
        choice = (raw.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        calls: list[ToolCall] = []
        for i, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            arg_raw = fn.get("arguments") or "{}"
            try:
                args = json.loads(arg_raw)
            except json.JSONDecodeError:
                args = {"_raw": arg_raw}
            calls.append(ToolCall(tc.get("id") or f"call_{i}", fn.get("name", ""), args, arg_raw))
        return LLMResult(text=msg.get("content") or "", tool_calls=calls,
                         finish_reason=choice.get("finish_reason", "stop"))

    # ---------- 流式 ----------
    def chat_stream(self, messages: list[dict],
                    tools: list[dict] | None = None) -> Iterator[str]:
        resp = self._request(self._payload(messages, tools, True))
        for line in resp:
            line = line.decode("utf-8", "ignore").strip()
            if not line or not line.startswith("data:"):
                continue
            chunk = line[5:].strip()
            if chunk == "[DONE]":
                break
            try:
                obj = json.loads(chunk)
            except json.JSONDecodeError:
                continue
            delta = ((obj.get("choices") or [{}])[0].get("delta") or {}).get("content")
            if delta:
                yield delta


# ---------------------------------------------------------------- 工厂
def get_llm(settings) -> BaseLLM:
    if settings.is_mock:
        return MockLLM()
    return OpenAICompatLLM(
        settings.api_base, settings.api_key, settings.model, settings.temperature
    )
