# -*- coding: utf-8 -*-
"""切块（chunking）——检索链路里最影响最终效果的一环。

为什么不用"固定长度硬切"：
  中文按字数硬切会把一句话切成两半（"本系统的部署方式分为三步，第一步" / "是准备环境"），
  检索命中的块语义残缺，模型答出来的东西就会串。

本模块的做法是两级切分：
  1) 先按"标题层级"切 section —— Markdown 的 #、中文的"一、""（1）""第三章"都算标题，
     这样每个块天然自带所属章节，metadata 里保留 heading 路径，回答可以给出处。
  2) 再在每个 section 内部按"句子标点"切句，然后把句子贪心地装进 <= chunk_size 的块，
     块与块之间保留 overlap 个字符的重叠，避免答案刚好落在两块交界处被漏掉。
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Iterable


# ---------------------------------------------------------------- 数据结构
@dataclass
class Chunk:
    id: str
    text: str
    source: str                 # 来源文件名
    heading: str = ""           # 所属章节路径，形如 "三、部署 > 3.1 环境准备"
    index: int = 0              # 在该文档内的序号
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "id": self.id, "text": self.text, "source": self.source,
            "heading": self.heading, "index": self.index, "extra": self.extra,
        }

    @staticmethod
    def from_dict(d: dict) -> "Chunk":
        return Chunk(**d)


# ---------------------------------------------------------------- 标题识别
_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_CN_CHAPTER = re.compile(r"^第[一二三四五六七八九十百零\d]+[章节部分篇]\s*\S*")
_CN_NUM = re.compile(r"^[一二三四五六七八九十]+、\s*\S+")
_ARABIC = re.compile(r"^\d+(\.\d+){0,3}[\.、）)]\s*\S+")
_CN_PAREN = re.compile(r"^（[一二三四五六七八九十\d]+）\s*\S+")


def _heading_title(line: str) -> str | None:
    """是标题就返回标题文本（去掉 # 前缀），否则返回 None。"""
    s = line.strip()
    if not s or len(s) > 60:          # 太长的行不可能是标题
        return None
    m = _MD_HEADING.match(s)
    if m:
        return m.group(2).strip()
    if _CN_CHAPTER.match(s) or _CN_NUM.match(s) or _ARABIC.match(s) or _CN_PAREN.match(s):
        return s
    return None


# ---------------------------------------------------------------- 句子切分
_SENT_SPLIT = re.compile(r"(?<=[。！？；!?;])|(?<=\n)")


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_SPLIT.split(text)]
    return [p for p in parts if p]


def _hard_cut(sentence: str, size: int) -> list[str]:
    """超长单句（比如没有标点的表格行）硬切，保证不出现超长块。"""
    return [sentence[i:i + size] for i in range(0, len(sentence), size)]


def _pack(sentences: list[str], size: int, overlap: int) -> list[str]:
    """把句子贪心装块，块间保留尾部 overlap 字符的重叠。"""
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0

    for sent in sentences:
        pieces = _hard_cut(sent, size) if len(sent) > size else [sent]
        for piece in pieces:
            if cur and cur_len + len(piece) > size:
                chunks.append("".join(cur).strip())
                # 构造重叠：从尾部往前收句子，直到凑够 overlap
                tail: list[str] = []
                tlen = 0
                for prev in reversed(cur):
                    if tlen + len(prev) > overlap:
                        break
                    tail.insert(0, prev)
                    tlen += len(prev)
                cur, cur_len = tail, tlen
            cur.append(piece)
            cur_len += len(piece)

    if cur:
        joined = "".join(cur).strip()
        if joined:
            chunks.append(joined)
    return chunks


# ---------------------------------------------------------------- 主流程
def split_sections(text: str) -> list[tuple[str, str]]:
    """切分成 (heading_path, body) 列表。heading_path 用 ' > ' 连接层级。"""
    stack: list[str] = []          # 标题栈，用于拼 "一级 > 二级"
    sections: list[tuple[str, str]] = []
    buf: list[str] = []

    def flush():
        body = "\n".join(buf).strip()
        if body:
            sections.append((" > ".join(stack), body))
        buf.clear()

    for line in text.splitlines():
        title = _heading_title(line)
        if title is not None:
            flush()
            # 简单层级判断：Markdown 按 # 数量，其它格式统一当作同级覆盖
            m = _MD_HEADING.match(line.strip())
            level = len(m.group(1)) if m else 2
            del stack[level - 1:]
            while len(stack) < level - 1:
                stack.append("")
            stack.append(title)
        else:
            buf.append(line)
    flush()
    return sections or [("", text)]


def chunk_text(text: str, source: str, chunk_size: int = 400,
               overlap: int = 60) -> list[Chunk]:
    """把一篇文档切成若干 Chunk。"""
    chunks: list[Chunk] = []
    for heading, body in split_sections(text):
        for piece in _pack(split_sentences(body), chunk_size, overlap):
            idx = len(chunks)
            cid = hashlib.md5(
                f"{source}|{heading}|{idx}|{piece[:80]}".encode("utf-8")
            ).hexdigest()[:12]
            chunks.append(Chunk(
                id=cid,
                # 把标题拼进块正文，提升检索命中率（标题往往就是关键词）
                text=f"{heading}\n{piece}".strip() if heading else piece,
                source=source,
                heading=heading,
                index=idx,
            ))
    return chunks


def chunk_documents(docs: Iterable[tuple[str, str]], chunk_size: int = 400,
                    overlap: int = 60) -> list[Chunk]:
    """docs: [(source_name, text), ...]"""
    out: list[Chunk] = []
    for source, text in docs:
        out.extend(chunk_text(text, source, chunk_size, overlap))
    return out
