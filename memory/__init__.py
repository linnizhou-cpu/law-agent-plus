#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
法律RAG记忆系统

基于Claude Code四层记忆架构实现：
- Layer 1: Rulebook (静态规则)
- Layer 2: Living State (动态状态 MEMORY.md)
- Layer 3: Context Injector (上下文注入)
- Layer 4: Audit Trail (审计跟踪)

支持短期记忆（会话级）和长期记忆（持久化）。

作者: Anthony
日期: 2025-03
"""

from .memory_manager import MemoryManager, get_memory_manager
from .short_term import ShortTermMemory, SessionMemory
from .long_term import LongTermMemory, UserProfile, CaseFile
from .store import MemoryStore, MemoryEntry, MemoryType

__all__ = [
    # 管理器
    "MemoryManager",
    "get_memory_manager",
    # 短期记忆
    "ShortTermMemory",
    "SessionMemory",
    # 长期记忆
    "LongTermMemory",
    "UserProfile",
    "CaseFile",
    # 存储层
    "MemoryStore",
    "MemoryEntry",
    "MemoryType",
]
