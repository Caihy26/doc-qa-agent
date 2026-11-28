# -*- coding: utf-8 -*-
"""文档读取：把 md / txt / docx / pdf 统一读成带标题结构的纯文本。

docx 的关键点：python-docx 能读到段落的 style.name，
把 Heading 1/2/3 转成 Markdown 的 #/##/###，下游切块才能识别出章节层级。
很多人直接把 docx 里所有段落拼成一行，标题信息就丢了 —— 这是切块效果差的常见原因。
"""
from __future__ import annotations

from pathlib import Path

SUPPORTED = {".md", ".markdown", ".txt", ".docx", ".pdf"}


def _read_text(path: Path) -> str:
    for enc in ("utf-8", "utf-8-sig", "gbk"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="ignore")


def _read_docx(path: Path) -> str:
    try:
        from docx import Document
    except ImportError as e:
        raise RuntimeError("读取 .docx 需要 python-docx：pip install python-docx") from e

    doc = Document(str(path))
    lines: list[str] = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style = (para.style.name or "").lower()
        if style.startswith("heading"):
            level = "".join(ch for ch in style if ch.isdigit()) or "1"
            lines.append(f"{'#' * min(int(level), 6)} {text}")
        elif style in ("title",):
            lines.append(f"# {text}")
        else:
            lines.append(text)

    # 表格单独处理：按行拼成 "a | b | c"，避免整表丢失
    for tb in doc.tables:
        for row in tb.rows:
            cells = [c.text.strip().replace("\n", " ") for c in row.cells]
            if any(cells):
                lines.append(" | ".join(cells))
        lines.append("")
    return "\n".join(lines)


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise RuntimeError("读取 .pdf 需要 pypdf：pip install pypdf") from e

    reader = PdfReader(str(path))
    pages: list[str] = []
    for i, page in enumerate(reader.pages, 1):
        txt = (page.extract_text() or "").strip()
        if txt:
            pages.append(f"## 第 {i} 页\n{txt}")
    return "\n\n".join(pages)


def load_file(path: str | Path) -> tuple[str, str]:
    """返回 (source_name, text)。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    suffix = p.suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"不支持的格式：{suffix}（支持 {', '.join(sorted(SUPPORTED))}）")

    if suffix == ".docx":
        text = _read_docx(p)
    elif suffix == ".pdf":
        text = _read_pdf(p)
    else:
        text = _read_text(p)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return p.name, text


def load_dir(folder: str | Path) -> list[tuple[str, str]]:
    """把一个目录下所有支持的文档都读进内存。"""
    folder = Path(folder)
    docs: list[tuple[str, str]] = []
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in SUPPORTED:
            try:
                docs.append(load_file(p))
            except Exception as e:                      # 单个文件失败不影响整批
                print(f"[warn] 跳过 {p.name}: {e}")
    return docs
