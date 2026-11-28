# -*- coding: utf-8 -*-
"""全局配置：只从环境变量 / .env 读取，代码里不出现任何密钥。

设计原则：所有"可能要花钱或要联网"的东西都做成可开关，
默认 mock 模式 -> 没 API Key 也能把整条链路跑通、能演示。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(path: Path | None = None) -> None:
    """极简 .env 解析，不引入 python-dotenv 依赖。已存在的环境变量优先。"""
    path = path or (ROOT / ".env")
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        os.environ.setdefault(k, v)


def _env(key: str, default: str) -> str:
    return os.environ.get(key, default)


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.environ.get(key, default))
    except ValueError:
        return default


@dataclass
class Settings:
    # ---- 大模型 ----
    provider: str = "mock"            # mock | openai | deepseek | qwen | 任意 OpenAI 兼容服务
    api_base: str = ""                # 例如 https://api.deepseek.com/v1
    api_key: str = ""
    model: str = ""                   # 例如 deepseek-chat / qwen-plus
    temperature: float = 0.2

    # ---- 向量化 ----
    embed_provider: str = "local"     # local(零依赖哈希向量) | api
    embed_model: str = ""             # api 模式下使用，例如 text-embedding-3-small
    embed_dim: int = 1024

    # ---- 检索 ----
    top_k: int = 4
    chunk_size: int = 400             # 目标块大小（字符）
    chunk_overlap: int = 60           # 相邻块重叠（字符）

    # ---- 精排（Rerank，两阶段检索的第二阶段）----
    rerank: str = "none"              # none | rule | llm
    rerank_candidates: int = 15       # 粗排先取多少个候选交给精排

    # ---- 目录 ----
    data_dir: Path = field(default_factory=lambda: ROOT / "data")
    index_dir: Path = field(default_factory=lambda: ROOT / "index")

    # ---- 其他 ----
    max_tool_rounds: int = 3          # 工具调用最多迭代轮数，防死循环
    store_backend: str = "auto"       # auto | simple | chroma

    @property
    def is_mock(self) -> bool:
        return self.provider.lower() == "mock" or not self.api_key

    def describe(self) -> str:
        if self.is_mock:
            return "MockLLM（离线规则模式，无需 API Key）"
        return f"{self.provider} / {self.model} @ {self.api_base}"


def load_settings() -> Settings:
    load_dotenv()
    provider = _env("LLM_PROVIDER", "mock").strip().lower()

    # 常见服务商的默认值，省得每次手填
    defaults = {
        "openai":   ("https://api.openai.com/v1", "gpt-4o-mini", "text-embedding-3-small"),
        "deepseek": ("https://api.deepseek.com/v1", "deepseek-chat", ""),
        "qwen":     ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus", "text-embedding-v3"),
    }
    base_default, model_default, embed_default = defaults.get(provider, ("", "", ""))

    s = Settings(
        provider=provider,
        api_base=_env("LLM_API_BASE", base_default),
        api_key=_env("LLM_API_KEY", ""),
        model=_env("LLM_MODEL", model_default),
        temperature=float(_env("LLM_TEMPERATURE", "0.2")),
        embed_provider=_env("EMBED_PROVIDER", "local").strip().lower(),
        embed_model=_env("EMBED_MODEL", embed_default),
        embed_dim=_env_int("EMBED_DIM", 1024),
        top_k=_env_int("TOP_K", 4),
        chunk_size=_env_int("CHUNK_SIZE", 400),
        chunk_overlap=_env_int("CHUNK_OVERLAP", 60),
        rerank=_env("RERANK", "none").strip().lower(),
        rerank_candidates=_env_int("RERANK_CANDIDATES", 15),
        max_tool_rounds=_env_int("MAX_TOOL_ROUNDS", 3),
        store_backend=_env("STORE_BACKEND", "auto").strip().lower(),
    )
    if _env("DATA_DIR", ""):
        s.data_dir = Path(_env("DATA_DIR", "")).expanduser()
    if _env("INDEX_DIR", ""):
        s.index_dir = Path(_env("INDEX_DIR", "")).expanduser()
    return s
