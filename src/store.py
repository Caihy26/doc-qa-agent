# -*- coding: utf-8 -*-
"""向量库：Chroma（装了就用）与零依赖简易库（默认兜底）两套实现。

对外只暴露 4 个方法：build / load / search / __len__，
所以"把 Chroma 换成 FAISS、换成 pgvector"时，上层 agent 代码不用动。

关于 Chroma 的一个真实坑：
  chromadb 默认的 embedding_function 会去下载 onnx 版 MiniLM 模型（要联网、要几百 MB）。
  这里我们**自己算好向量再传进去**（collection.add(embeddings=...)），彻底绕开下载，
  离线环境也能用，启动也快。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .chunking import Chunk


# ---------------------------------------------------------------- 简易库
class SimpleStore:
    """numpy 余弦检索 + 落盘（meta.json + vectors.npy），零第三方依赖。"""

    def __init__(self, index_dir: Path, embedder):
        self.dir = Path(index_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self.vectors: np.ndarray | None = None
        self.backend = "simple"

    # --- 路径
    @property
    def _meta(self) -> Path:
        return self.dir / "meta.json"

    @property
    def _vec(self) -> Path:
        return self.dir / "vectors.npy"

    # --- 建库
    def build(self, chunks: list[Chunk]) -> None:
        self.chunks = list(chunks)
        self.vectors = self.embedder.embed([c.text for c in chunks])
        self._meta.write_text(
            json.dumps([c.to_dict() for c in self.chunks], ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        np.save(self._vec, self.vectors)

    # --- 读库
    def load(self) -> bool:
        if not (self._meta.exists() and self._vec.exists()):
            return False
        self.chunks = [Chunk.from_dict(d) for d in
                       json.loads(self._meta.read_text(encoding="utf-8"))]
        self.vectors = np.load(self._vec)
        return len(self.chunks) > 0

    # --- 检索
    def search(self, query: str, top_k: int = 4) -> list[dict]:
        if self.vectors is None or not len(self.chunks):
            return []
        q = self.embedder.embed([query])[0]
        scores = self.vectors @ q                       # 已归一化，点积即余弦
        k = min(top_k, len(scores))
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        return [{"score": float(scores[i]), "chunk": self.chunks[i]} for i in idx]

    def __len__(self) -> int:
        return len(self.chunks)


# ---------------------------------------------------------------- Chroma
class ChromaStore:
    def __init__(self, index_dir: Path, embedder, collection: str = "docs"):
        try:
            import chromadb
        except ImportError as e:                        # pragma: no cover
            raise RuntimeError("未安装 chromadb：pip install chromadb") from e

        self.client = chromadb.PersistentClient(path=str(index_dir))
        self.col = self.client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"}
        )
        self.embedder = embedder
        self.backend = "chroma"
        self._cache: dict[str, Chunk] = {}

    def build(self, chunks: list[Chunk]) -> None:
        # 先清空，避免重复建库造成向量翻倍
        try:
            self.client.delete_collection(self.col.name)
        except Exception:
            pass
        self.col = self.client.get_or_create_collection(
            name="docs", metadata={"hnsw:space": "cosine"}
        )
        if not chunks:
            return
        self.col.add(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=self.embedder.embed([c.text for c in chunks]).tolist(),
            metadatas=[{"source": c.source, "heading": c.heading, "index": c.index}
                       for c in chunks],
        )
        self._cache = {c.id: c for c in chunks}

    def load(self) -> bool:
        return self.col.count() > 0

    def search(self, query: str, top_k: int = 4) -> list[dict]:
        if self.col.count() == 0:
            return []
        qvec = self.embedder.embed([query])[0].tolist()
        res = self.col.query(
            query_embeddings=[qvec],
            n_results=min(top_k, self.col.count()),
            include=["documents", "metadatas", "distances"],
        )
        out: list[dict] = []
        for i, doc in enumerate(res["documents"][0]):
            meta = res["metadatas"][0][i] or {}
            dist = res["distances"][0][i] if res.get("distances") else 0.0
            out.append({
                "score": 1.0 - float(dist),          # cosine 距离转相似度
                "chunk": Chunk(
                    id=res["ids"][0][i], text=doc,
                    source=meta.get("source", ""),
                    heading=meta.get("heading", ""),
                    index=int(meta.get("index", 0) or 0),
                ),
            })
        return out

    def __len__(self) -> int:
        return self.col.count()


# ---------------------------------------------------------------- 工厂
def get_store(settings, embedder):
    if settings.store_backend in ("auto", "chroma"):
        try:
            return ChromaStore(settings.index_dir, embedder)
        except Exception as e:
            if settings.store_backend == "chroma":
                raise
            print(f"[info] Chroma 不可用（{type(e).__name__}），改用简易向量库。")
    return SimpleStore(settings.index_dir, embedder)
