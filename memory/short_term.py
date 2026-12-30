#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
短期记忆模块

实现会话级别的短期记忆，包括：
- 对话历史
- 会话状态
- 临时上下文

特点：
- 自动过期（默认24小时）
- 轻量级存储
- 快速访问

作者: Anthony
日期: 2025-03
"""

import os
import json
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field, asdict
import uuid

from .store import MemoryStore, MemoryEntry, MemoryType


@dataclass
class SessionMemory:
    """
    会话记忆

    存储单个会话的所有信息，包括对话历史、状态等。
    """
    session_id: str
    user_id: Optional[str] = None
    messages: List[Dict[str, Any]] = field(default_factory=list)
    context: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())
    expires_at: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.session_id is None:
            self.session_id = str(uuid.uuid4())[:8]

        if self.expires_at is None:
            # 默认24小时过期
            expire_time = datetime.now() + timedelta(hours=24)
            self.expires_at = expire_time.isoformat()

    def add_message(self, role: str, content: str, metadata: Optional[Dict] = None):
        """添加消息"""
        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
            "metadata": metadata or {},
        }
        self.messages.append(message)
        self.updated_at = datetime.now().isoformat()

    def get_context_window(self, max_messages: int = 10) -> List[Dict]:
        """获取上下文窗口（最近N条消息）"""
        return self.messages[-max_messages:]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SessionMemory":
        return cls(
            session_id=data.get("session_id"),
            user_id=data.get("user_id"),
            messages=data.get("messages", []),
            context=data.get("context", {}),
            created_at=data.get("created_at"),
            updated_at=data.get("updated_at"),
            expires_at=data.get("expires_at"),
            metadata=data.get("metadata", {}),
        )


class ShortTermMemory:
    """
    短期记忆管理器

    管理会话级别的短期记忆，包括：
    - 对话历史
    - 临时上下文
    - 工作状态

    存储特点：
    - 快速访问
    - 自动过期
    - 按会话隔离
    """

    # 默认过期时间（小时）
    DEFAULT_EXPIRE_HOURS = 24

    # 最大消息数
    MAX_MESSAGES = 100

    def __init__(
        self,
        store: Optional[MemoryStore] = None,
        expire_hours: int = DEFAULT_EXPIRE_HOURS,
    ):
        """
        初始化短期记忆

        Args:
            store: 记忆存储实例
            expire_hours: 过期时间（小时）
        """
        self.store = store or MemoryStore()
        self.expire_hours = expire_hours

        # 内存缓存（热数据）
        self._cache: Dict[str, SessionMemory] = {}

    # =========================================================================
    # 会话管理
    # =========================================================================

    def create_session(
        self,
        user_id: Optional[str] = None,
        metadata: Optional[Dict] = None,
    ) -> SessionMemory:
        """
        创建新会话

        Args:
            user_id: 用户ID
            metadata: 元数据

        Returns:
            新会话对象
        """
        session = SessionMemory(
            session_id=str(uuid.uuid4())[:8],
            user_id=user_id,
            metadata=metadata or {},
        )

        # 设置过期时间
        expire_time = datetime.now() + timedelta(hours=self.expire_hours)
        session.expires_at = expire_time.isoformat()

        # 缓存
        self._cache[session.session_id] = session

        # 持久化
        self._persist_session(session)

        return session

    def get_session(self, session_id: str) -> Optional[SessionMemory]:
        """
        获取会话

        Args:
            session_id: 会话ID

        Returns:
            会话对象或None
        """
        # 先查缓存
        if session_id in self._cache:
            session = self._cache[session_id]
            # 检查是否过期
            if not self._is_expired(session):
                return session
            else:
                del self._cache[session_id]
                return None

        # 查持久化存储
        entries = self.store.get_by_session(session_id)
        if entries:
            session = self._entries_to_session(entries)
            if not self._is_expired(session):
                self._cache[session_id] = session
                return session

        return None

    def update_session(self, session: SessionMemory):
        """
        更新会话

        Args:
            session: 会话对象
        """
        session.updated_at = datetime.now().isoformat()
        self._cache[session.session_id] = session
        self._persist_session(session)

    def close_session(self, session_id: str):
        """
        关闭会话

        Args:
            session_id: 会话ID
        """
        if session_id in self._cache:
            del self._cache[session_id]

    # =========================================================================
    # 消息操作
    # =========================================================================

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict] = None,
    ):
        """
        添加消息到会话

        Args:
            session_id: 会话ID
            role: 角色（user/assistant/system）
            content: 内容
            metadata: 元数据
        """
        session = self.get_session(session_id)
        if session is None:
            raise ValueError(f"Session not found: {session_id}")

        session.add_message(role, content, metadata)

        # 限制消息数量
        if len(session.messages) > self.MAX_MESSAGES:
            session.messages = session.messages[-self.MAX_MESSAGES:]

        # 持久化消息
        message_entry = MemoryEntry(
            memory_type=MemoryType.SESSION.value,
            content=content,
            metadata={
                "role": role,
                "message_metadata": metadata,
            },
            user_id=session.user_id,
            session_id=session_id,
            expires_at=session.expires_at,
        )
        self.store.add(message_entry)

        self.update_session(session)

    def get_messages(
        self,
        session_id: str,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        获取会话消息

        Args:
            session_id: 会话ID
            limit: 最大数量

        Returns:
            消息列表
        """
        session = self.get_session(session_id)
        if session is None:
            return []

        return session.get_context_window(limit)

    # =========================================================================
    # 上下文操作
    # =========================================================================

    def set_context(
        self,
        session_id: str,
        key: str,
        value: Any,
    ):
        """
        设置上下文值

        Args:
            session_id: 会话ID
            key: 键
            value: 值
        """
        session = self.get_session(session_id)
        if session is None:
            raise ValueError(f"Session not found: {session_id}")

        session.context[key] = value
        self.update_session(session)

    def get_context(
        self,
        session_id: str,
        key: Optional[str] = None,
    ) -> Any:
        """
        获取上下文值

        Args:
            session_id: 会话ID
            key: 键（None则返回全部）

        Returns:
            上下文值
        """
        session = self.get_session(session_id)
        if session is None:
            return None if key else {}

        if key:
            return session.context.get(key)
        return session.context

    def clear_context(self, session_id: str):
        """
        清除上下文

        Args:
            session_id: 会话ID
        """
        session = self.get_session(session_id)
        if session:
            session.context = {}
            self.update_session(session)

    # =========================================================================
    # 搜索和查询
    # =========================================================================

    def search_messages(
        self,
        session_id: str,
        query: str,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        搜索会话消息

        Args:
            session_id: 会话ID
            query: 搜索查询
            limit: 最大数量

        Returns:
            匹配的消息列表
        """
        entries = self.store.search(
            query=query,
            memory_type=MemoryType.SESSION.value,
            session_id=session_id,
            limit=limit,
        )

        return [
            {
                "content": entry.content,
                "role": entry.metadata.get("role"),
                "timestamp": entry.created_at,
            }
            for entry in entries
        ]

    def get_recent_sessions(
        self,
        user_id: Optional[str] = None,
        limit: int = 10,
    ) -> List[SessionMemory]:
        """
        获取最近的会话

        Args:
            user_id: 用户ID
            limit: 最大数量

        Returns:
            会话列表
        """
        entries = self.store.get_recent(
            user_id=user_id,
            memory_type=MemoryType.SESSION.value,
            limit=limit * 10,  # 获取更多以便去重
        )

        # 按session_id去重
        sessions: Dict[str, SessionMemory] = {}
        for entry in entries:
            if entry.session_id and entry.session_id not in sessions:
                session = self.get_session(entry.session_id)
                if session:
                    sessions[entry.session_id] = session

        return list(sessions.values())[:limit]

    # =========================================================================
    # 维护操作
    # =========================================================================

    def cleanup_expired(self) -> int:
        """
        清理过期会话

        Returns:
            清理的会话数
        """
        # 清理缓存
        expired_keys = []
        for session_id, session in self._cache.items():
            if self._is_expired(session):
                expired_keys.append(session_id)

        for key in expired_keys:
            del self._cache[key]

        # 清理存储
        return self.store.cleanup_expired()

    def get_stats(self) -> Dict[str, Any]:
        """
        获取统计信息

        Returns:
            统计信息
        """
        return {
            "cached_sessions": len(self._cache),
            "expire_hours": self.expire_hours,
            "max_messages": self.MAX_MESSAGES,
        }

    # =========================================================================
    # 私有方法
    # =========================================================================

    def _persist_session(self, session: SessionMemory):
        """持久化会话"""
        entry = MemoryEntry(
            memory_type=MemoryType.SESSION.value,
            content=json.dumps(session.to_dict(), ensure_ascii=False),
            metadata={"is_session_header": True},
            user_id=session.user_id,
            session_id=session.session_id,
            expires_at=session.expires_at,
            importance=0.8,  # 会话记忆重要性较高
        )
        self.store.add(entry)

    def _entries_to_session(self, entries: List[MemoryEntry]) -> SessionMemory:
        """将存储条目转换为会话对象"""
        # 找到会话头
        for entry in entries:
            if entry.metadata.get("is_session_header"):
                return SessionMemory.from_dict(json.loads(entry.content))

        # 如果没有会话头，从消息重建
        messages = []
        user_id = None
        session_id = entries[0].session_id if entries else None

        for entry in entries:
            if entry.user_id:
                user_id = entry.user_id
            messages.append({
                "role": entry.metadata.get("role"),
                "content": entry.content,
                "timestamp": entry.created_at,
            })

        return SessionMemory(
            session_id=session_id,
            user_id=user_id,
            messages=messages,
        )

    def _is_expired(self, session: SessionMemory) -> bool:
        """检查会话是否过期"""
        if session.expires_at is None:
            return False

        try:
            expire_time = datetime.fromisoformat(session.expires_at)
            return datetime.now() > expire_time
        except (ValueError, TypeError):
            return False
