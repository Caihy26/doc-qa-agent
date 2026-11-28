# -*- coding: utf-8 -*-
"""文本向量化：两种实现，接口一致。

1) LocalHashEmbedder（默认，零依赖）
   中文按"字 bigram + 单字"、英文按"词 + 相邻词 bigram"切 token，
   用 crc32 把 token 哈希到固定维度的桶里累加，再 L2 归一化。
   等价于 HashingVectorizer + 余弦相似度，离线可用、不需要模型下载。
   注意点：一定要用 crc32 而不是内置 hash()，因为 Python 的 str hash 每个进程随机加盐，
          索引存盘、换个进程再读就会全对不上（这是很隐蔽的坑）。

2) ApiEmbedder（推荐，效果更好）
   调 OpenAI 兼容的 /embeddings 接口（OpenAI、通义、BGE 服务都兼容）。
   只在这一层替换，上层检索代码一行都不用改 —— 这是把"向量化"抽象成接口的意义。
"""
from __future__ import annotations

import json
import re
import urllib.request
import zlib

import numpy as np

_CJK = re.compile(r"[\u4e00-\u9fff]+")
_WORD = re.compile(r"[a-zA-Z0-9_]{2,}")


# ---------------------------------------------------------------- 本地哈希向量
def _tokens(text: str) -> list[str]:
    text = text.lower()
    toks: list[str] = []
    for run in _CJK.findall(text):
        toks.extend(run)                                          # 单字兜底
        toks.extend(run[i:i + 2] for i in range(len(run) - 1))    # 中文 bigram 是主力
    words = _WORD.findall(text)
    toks.extend(words)
    toks.extend(f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1))
    return toks


def hash_embedding(text: str, dim: int = 1024) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    for tok in _tokens(text):
        h = zlib.crc32(tok.encode("utf-8"))
        sign = 1.0 if (h >> 31) & 1 else -1.0        # 带符号哈希，降低碰撞带来的偏差
        vec[h % dim] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec


class LocalHashEmbedder:
    name = "local-hash"

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([hash_embedding(t, self.dim) for t in texts])


# ---------------------------------------------------------------- API 向量
class ApiEmbedder:
    name = "api"

    def __init__(self, api_base: str, api_key: str, model: str, dim: int = 1024,
                 batch: int = 16, timeout: int = 60):
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.dim = dim
        self.batch = batch
        self.timeout = timeout

    def _post(self, texts: list[str]) -> list[list[float]]:
        body = json.dumps({"model": self.model, "input": texts}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.api_base}/embeddings",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        items = sorted(data["data"], key=lambda x: x.get("index", 0))
        return [it["embedding"] for it in items]

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch):
            out.extend(self._post(texts[i:i + self.batch]))
        arr = np.asarray(out, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms


def get_embedder(settings):
    """按配置挑一个 embedder，失败自动退回本地哈希（保证离线也能跑）。"""
    if settings.embed_provider == "api" and settings.api_key and settings.embed_model:
        return ApiEmbedder(
            settings.api_base, settings.api_key,
            settings.embed_model, settings.embed_dim,
        )
    return LocalHashEmbedder(settings.embed_dim)
