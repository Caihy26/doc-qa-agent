# -*- coding: utf-8 -*-
"""文档问答 Agent（RAG + Function Calling）核心包。"""
from .agent import Agent, Answer, Source
from .config import Settings, load_settings

__all__ = ["Agent", "Answer", "Source", "Settings", "load_settings"]
__version__ = "1.0.0"
