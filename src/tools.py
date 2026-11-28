# -*- coding: utf-8 -*-
"""三个工具（Function Calling 的落地部分）。

工具本身很简单，重点在两点：
  1) **参数校验**：模型给出来的参数是"不可信输入"，不能直接 eval、不能直接拼 SQL。
     calculate 用 ast 白名单只放行数字和四则运算；SQL 工具只允许单条 SELECT。
  2) **失败要可恢复**：工具抛异常时不炸掉整轮对话，而是把错误信息作为工具结果回填给模型，
     让模型自己决定重试 / 换参数 / 改用别的说法 —— 这就是 agent 比单次问答更耐操的地方。
"""
from __future__ import annotations

import ast
import operator
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

# ---------------------------------------------------------------- 工具 1：时间
_TZ = {"Asia/Shanghai": 8, "UTC": 0, "Asia/Tokyo": 9, "America/New_York": -5, "Europe/London": 0}


def get_current_time(timezone_name: str = "Asia/Shanghai") -> dict:
    if timezone_name not in _TZ:
        return {"error": f"不支持的时区：{timezone_name}",
                "supported": list(_TZ)}
    tz = timezone(timedelta(hours=_TZ[timezone_name]))
    now = datetime.now(tz)
    weekday = "一二三四五六日"[now.weekday()]
    return {
        "iso": now.isoformat(timespec="seconds"),
        "human": now.strftime("%Y-%m-%d %H:%M:%S"),
        "weekday": f"星期{weekday}",
        "timezone": timezone_name,
    }


# ---------------------------------------------------------------- 工具 2：计算
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _safe_eval(node):
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _safe_eval(node.left), _safe_eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 64:
            raise ValueError("指数过大")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("表达式里只允许数字和 + - * / // % ** ( )")


def calculate(expression: str) -> dict:
    expr = expression.strip().replace("×", "*").replace("÷", "/").replace(" ", "")
    if len(expr) > 200:
        return {"error": "表达式过长"}
    try:
        value = _safe_eval(ast.parse(expr, mode="eval"))
    except Exception as e:
        return {"expression": expr, "error": f"{type(e).__name__}: {e}"}
    if isinstance(value, float):
        value = round(value, 10)
    return {"expression": expr, "result": value}


# ---------------------------------------------------------------- 工具 3：本地数据
DB_PATH: Path | None = None       # 由 agent 初始化时注入


def init_db(db_path: str | Path) -> Path:
    """建一个示例库：订单表 + 客户表。第一次运行自动写入演示数据。"""
    global DB_PATH
    p = Path(db_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    DB_PATH = p
    conn = sqlite3.connect(p)
    cur = conn.cursor()
    cur.executescript("""
        CREATE TABLE IF NOT EXISTS orders (
            id INTEGER PRIMARY KEY,
            customer TEXT NOT NULL,          -- 客户名
            city TEXT NOT NULL,              -- 城市
            product TEXT NOT NULL,           -- 产品
            amount REAL NOT NULL,            -- 金额（元）
            status TEXT NOT NULL,            -- 状态：已支付/已发货/已完成/已取消
            created_at TEXT NOT NULL         -- 下单日期
        );
        CREATE TABLE IF NOT EXISTS customers (
            name TEXT PRIMARY KEY,
            industry TEXT,
            owner TEXT,                      -- 销售负责人
            level TEXT                       -- 客户等级 A/B/C
        );
    """)
    if cur.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 0:
        rows = [
            (1, "杭州云谷科技", "杭州", "标准版", 128000, "已完成", "2026-09-03"),
            (2, "宁波恒信物流", "宁波", "企业版", 356000, "已支付", "2026-09-18"),
            (3, "台州海辰机械", "台州", "标准版", 96000, "已发货", "2026-10-02"),
            (4, "杭州云谷科技", "杭州", "增值服务", 42000, "已完成", "2026-10-11"),
            (5, "上海致远方达", "上海", "企业版", 512000, "已取消", "2026-10-20"),
            (6, "宁波恒信物流", "宁波", "增值服务", 38000, "已支付", "2026-11-01"),
            (7, "苏州明策数据", "苏州", "标准版", 118000, "已完成", "2026-11-08"),
        ]
        cur.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?,?)", rows)
        cur.executemany("INSERT INTO customers VALUES (?,?,?,?)", [
            ("杭州云谷科技", "互联网", "李锐", "A"),
            ("宁波恒信物流", "物流", "李锐", "A"),
            ("台州海辰机械", "制造", "王敏", "B"),
            ("上海致远方达", "咨询", "王敏", "A"),
            ("苏州明策数据", "数据服务", "陈曦", "B"),
        ])
    conn.commit()
    conn.close()
    return p


def query_local_data(sql: str, limit: int = 20) -> dict:
    """只读查询。所有非 SELECT 语句一律拒绝。"""
    global DB_PATH
    if DB_PATH is None:
        DB_PATH = init_db(Path(__file__).resolve().parent.parent / "data" / "sample.db")

    s = sql.strip().rstrip(";")
    lowered = s.lower()
    if not lowered.startswith("select"):
        return {"error": "只允许 SELECT 查询"}
    forbidden = ("insert", "update", "delete", "drop", "alter", "attach", "pragma", ";")
    if any(w in lowered for w in forbidden):
        return {"error": "语句中包含不被允许的关键字"}

    try:
        conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
        cur = conn.execute(s)
        cols = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchmany(min(limit, 100))
        conn.close()
    except Exception as e:
        return {"sql": s, "error": f"{type(e).__name__}: {e}",
                "tables": ["orders(id, customer, city, product, amount, status, created_at)",
                           "customers(name, industry, owner, level)"]}
    return {"sql": s, "columns": cols,
            "rows": [dict(zip(cols, r)) for r in rows],
            "row_count": len(rows)}


# ---------------------------------------------------------------- 注册表
TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取当前日期时间。用户问今天几号、现在几点、今天星期几时调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone_name": {
                        "type": "string",
                        "description": "时区，默认 Asia/Shanghai",
                        "enum": list(_TZ),
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "计算数学表达式。用户给出算式或需要做四则运算时调用，不要自己心算。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string",
                                   "description": "只含数字与 + - * / // % ** 的表达式，如 (128000+356000)*0.06"}
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_local_data",
            "description": ("查询本地 SQLite 业务库（表 orders / customers）。"
                            "用户问订单、金额、客户、销售额、排名等问题时调用。"),
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {"type": "string", "description": "一条 SELECT 语句"},
                    "limit": {"type": "integer", "description": "返回行数上限，默认 20"},
                },
                "required": ["sql"],
            },
        },
    },
]

REGISTRY = {
    "get_current_time": get_current_time,
    "calculate": calculate,
    "query_local_data": query_local_data,
}


def call_tool(name: str, arguments: dict) -> dict:
    """统一的工具调用入口：所有异常都转成 {'error': ...}，绝不向上抛。"""
    fn = REGISTRY.get(name)
    if fn is None:
        return {"error": f"未知工具：{name}", "available": list(REGISTRY)}
    try:
        return fn(**(arguments or {}))
    except TypeError as e:
        return {"error": f"参数不匹配：{e}"}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
