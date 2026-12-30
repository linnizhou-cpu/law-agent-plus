#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
记忆存储层

使用SQLite + WAL模式 + FTS5全文搜索实现持久化存储。

架构参考:
- Mem0的SQLite方案
- Claude Code的持久化记忆

作者: Anthony
日期: 2025-03
"""

import os
import json
import sqlite3
import hashlib
from datetime import datetime
from typing import Dict, Any, List, Optional, Union
from dataclasses import dataclass, field, asdict
from enum import Enum
from contextlib import contextmanager
import threading


class MemoryType(Enum):
    """记忆类型"""
    CONVERSATION = "conversation"      # 对话记忆
    USER_PROFILE = "user_profile"      # 用户档案
    CASE_FILE = "case_file"           # 案件档案
    LEGAL_KNOWLEDGE = "legal_knowledge"  # 法律知识
    PREFERENCE = "preference"         # 用户偏好
    SESSION = "session"               # 会话状态


@dataclass
class MemoryEntry:
    """
    记忆条目

    存储在SQLite中的基本记忆单元。
    """
    id: Optional[str] = None
    memory_type: str = "conversation"
    content: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    case_id: Optional[str] = None
    importance: float = 0.5  # 0-1，用于优先级排序
    access_count: int = 0
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    expires_at: Optional[str] = None  # 过期时间（短期记忆用）

    def __post_init__(self):
        if self.id is None:
            # 生成唯一ID
            timestamp = datetime.now().isoformat()
            hash_input = f"{self.memory_type}:{self.content}:{timestamp}"
            self.id = hashlib.md5(hash_input.encode()).hexdigest()[:16]

        if self.created_at is None:
            self.created_at = datetime.now().isoformat()

        self.updated_at = datetime.now().isoformat()

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "id": self.id,
            "memory_type": self.memory_type,
            "content": self.content,
            "metadata": self.metadata,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "case_id": self.case_id,
            "importance": self.importance,
            "access_count": self.access_count,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "expires_at": self.expires_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MemoryEntry":
        """从字典创建"""
        return cls(
            id=data.get("id"),
            memory_type=data.get("memory_type", "conversation"),
            content=data.get("content", ""),
            metadata=data.get("metadata", {}),
            user_id=data.get("user_id"),
            session_id=data.get("session_id"),
            case_id=data.get("case_id"),
            importance=data.get("importance", 0.5),
            access_count=data.get("access_count", 0),
            created_at=data.get("created_at"),
            updated_at=data.get("updated_at"),
            expires_at=data.get("expires_at"),
        )


class MemoryStore:
    """
    记忆存储

    使用SQLite实现持久化存储，支持：
    - WAL模式（Write-Ahead Logging）提高并发性能
    - FTS5全文搜索
    - 自动过期清理
    """

    # 单例锁
    _lock = threading.Lock()
    _instances: Dict[str, "MemoryStore"] = {}

    def __new__(cls, db_path: str = None):
        if db_path is None:
            db_path = os.path.join(os.path.dirname(__file__), "memory.db")

        with cls._lock:
            if db_path not in cls._instances:
                instance = super().__new__(cls)
                instance._db_path = db_path
                instance._local = threading.local()
                cls._instances[db_path] = instance
            return cls._instances[db_path]

    def __init__(self, db_path: str = None):
        if db_path is None:
            db_path = os.path.join(os.path.dirname(__file__), "memory.db")

        self._db_path = db_path
        self._local = threading.local()
        self._initialize_db()

    @property
    def conn(self) -> sqlite3.Connection:
        """获取线程本地的数据库连接"""
        if not hasattr(self._local, 'conn') or self._local.conn is None:
            self._local.conn = sqlite3.connect(
                self._db_path,
                check_same_thread=False
            )
            self._local.conn.row_factory = sqlite3.Row
            # 启用WAL模式
            self._local.conn.execute("PRAGMA journal_mode=WAL")
            self._local.conn.execute("PRAGMA synchronous=NORMAL")
        return self._local.conn

    def _initialize_db(self):
        """初始化数据库表"""
        with self._get_connection() as conn:
            # 主记忆表
            conn.execute("""
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    memory_type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata TEXT DEFAULT '{}',
                    user_id TEXT,
                    session_id TEXT,
                    case_id TEXT,
                    importance REAL DEFAULT 0.5,
                    access_count INTEGER DEFAULT 0,
                    created_at TEXT,
                    updated_at TEXT,
                    expires_at TEXT
                )
            """)

            # 索引
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_memories_type
                ON memories(memory_type)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_memories_user
                ON memories(user_id)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_memories_session
                ON memories(session_id)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_memories_case
                ON memories(case_id)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_memories_expires
                ON memories(expires_at)
            """)

            conn.commit()

    @contextmanager
    def _get_connection(self):
        """获取数据库连接的上下文管理器"""
        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    # =========================================================================
    # CRUD操作
    # =========================================================================

    def add(self, entry: MemoryEntry) -> str:
        """
        添加记忆条目

        Args:
            entry: 记忆条目

        Returns:
            条目ID
        """
        with self._get_connection() as conn:
            conn.execute("""
                INSERT INTO memories (
                    id, memory_type, content, metadata,
                    user_id, session_id, case_id,
                    importance, access_count,
                    created_at, updated_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                entry.id,
                entry.memory_type,
                entry.content,
                json.dumps(entry.metadata, ensure_ascii=False),
                entry.user_id,
                entry.session_id,
                entry.case_id,
                entry.importance,
                entry.access_count,
                entry.created_at,
                entry.updated_at,
                entry.expires_at,
            ))
            conn.commit()

        return entry.id

    def get(self, entry_id: str) -> Optional[MemoryEntry]:
        """
        获取记忆条目

        Args:
            entry_id: 条目ID

        Returns:
            记忆条目或None
        """
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT * FROM memories WHERE id = ?
            """, (entry_id,))
            row = cursor.fetchone()

            if row:
                # 更新访问计数
                conn.execute("""
                    UPDATE memories SET access_count = access_count + 1
                    WHERE id = ?
                """, (entry_id,))
                conn.commit()

                return self._row_to_entry(row)

        return None

    def update(self, entry_id: str, updates: Dict[str, Any]) -> bool:
        """
        更新记忆条目

        Args:
            entry_id: 条目ID
            updates: 更新字段

        Returns:
            是否成功
        """
        allowed_fields = {
            "content", "metadata", "importance", "expires_at"
        }

        set_clauses = []
        values = []

        for key, value in updates.items():
            if key in allowed_fields:
                if key == "metadata":
                    value = json.dumps(value, ensure_ascii=False)
                set_clauses.append(f"{key} = ?")
                values.append(value)

        if not set_clauses:
            return False

        set_clauses.append("updated_at = ?")
        values.append(datetime.now().isoformat())
        values.append(entry_id)

        with self._get_connection() as conn:
            cursor = conn.execute(f"""
                UPDATE memories SET {', '.join(set_clauses)}
                WHERE id = ?
            """, values)
            conn.commit()

            return cursor.rowcount > 0

    def delete(self, entry_id: str) -> bool:
        """
        删除记忆条目

        Args:
            entry_id: 条目ID

        Returns:
            是否成功
        """
        with self._get_connection() as conn:
            cursor = conn.execute("""
                DELETE FROM memories WHERE id = ?
            """, (entry_id,))
            conn.commit()

            return cursor.rowcount > 0

    # =========================================================================
    # 查询操作
    # =========================================================================

    def search(
        self,
        query: str,
        memory_type: Optional[str] = None,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        case_id: Optional[str] = None,
        limit: int = 10,
    ) -> List[MemoryEntry]:
        """
        全文搜索记忆

        使用LIKE进行文本匹配搜索。

        Args:
            query: 搜索查询
            memory_type: 记忆类型过滤
            user_id: 用户ID过滤
            session_id: 会话ID过滤
            case_id: 案件ID过滤
            limit: 返回数量限制

        Returns:
            匹配的记忆列表
        """
        with self._get_connection() as conn:
            # 使用LIKE进行文本搜索
            sql = """
                SELECT * FROM memories
                WHERE content LIKE ?
            """
            params = [f"%{query}%"]

            # 添加过滤条件
            if memory_type:
                sql += " AND memory_type = ?"
                params.append(memory_type)
            if user_id:
                sql += " AND user_id = ?"
                params.append(user_id)
            if session_id:
                sql += " AND session_id = ?"
                params.append(session_id)
            if case_id:
                sql += " AND case_id = ?"
                params.append(case_id)

            sql += " ORDER BY importance DESC, created_at DESC LIMIT ?"
            params.append(limit)

            cursor = conn.execute(sql, params)
            rows = cursor.fetchall()

            return [self._row_to_entry(row) for row in rows]

    def get_by_type(
        self,
        memory_type: str,
        user_id: Optional[str] = None,
        limit: int = 100,
    ) -> List[MemoryEntry]:
        """
        按类型获取记忆

        Args:
            memory_type: 记忆类型
            user_id: 用户ID
            limit: 返回数量限制

        Returns:
            记忆列表
        """
        with self._get_connection() as conn:
            if user_id:
                cursor = conn.execute("""
                    SELECT * FROM memories
                    WHERE memory_type = ? AND user_id = ?
                    ORDER BY importance DESC, created_at DESC
                    LIMIT ?
                """, (memory_type, user_id, limit))
            else:
                cursor = conn.execute("""
                    SELECT * FROM memories
                    WHERE memory_type = ?
                    ORDER BY importance DESC, created_at DESC
                    LIMIT ?
                """, (memory_type, limit))

            rows = cursor.fetchall()
            return [self._row_to_entry(row) for row in rows]

    def get_by_session(
        self,
        session_id: str,
        limit: int = 100,
    ) -> List[MemoryEntry]:
        """
        获取会话相关的所有记忆

        Args:
            session_id: 会话ID
            limit: 返回数量限制

        Returns:
            记忆列表
        """
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT * FROM memories
                WHERE session_id = ?
                ORDER BY created_at ASC
                LIMIT ?
            """, (session_id, limit))

            rows = cursor.fetchall()
            return [self._row_to_entry(row) for row in rows]

    def get_by_case(
        self,
        case_id: str,
        limit: int = 100,
    ) -> List[MemoryEntry]:
        """
        获取案件相关的所有记忆

        Args:
            case_id: 案件ID
            limit: 返回数量限制

        Returns:
            记忆列表
        """
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT * FROM memories
                WHERE case_id = ?
                ORDER BY importance DESC, created_at ASC
                LIMIT ?
            """, (case_id, limit))

            rows = cursor.fetchall()
            return [self._row_to_entry(row) for row in rows]

    def get_recent(
        self,
        user_id: Optional[str] = None,
        memory_type: Optional[str] = None,
        limit: int = 10,
    ) -> List[MemoryEntry]:
        """
        获取最近记忆

        Args:
            user_id: 用户ID
            memory_type: 记忆类型
            limit: 返回数量限制

        Returns:
            记忆列表
        """
        with self._get_connection() as conn:
            sql = "SELECT * FROM memories WHERE 1=1"
            params = []

            if user_id:
                sql += " AND user_id = ?"
                params.append(user_id)
            if memory_type:
                sql += " AND memory_type = ?"
                params.append(memory_type)

            sql += " ORDER BY created_at DESC LIMIT ?"
            params.append(limit)

            cursor = conn.execute(sql, params)
            rows = cursor.fetchall()

            return [self._row_to_entry(row) for row in rows]

    # =========================================================================
    # 维护操作
    # =========================================================================

    def cleanup_expired(self) -> int:
        """
        清理过期记忆

        Returns:
            删除的条目数
        """
        now = datetime.now().isoformat()

        with self._get_connection() as conn:
            cursor = conn.execute("""
                DELETE FROM memories
                WHERE expires_at IS NOT NULL AND expires_at < ?
            """, (now,))
            conn.commit()

            return cursor.rowcount

    def get_stats(self) -> Dict[str, Any]:
        """
        获取存储统计信息

        Returns:
            统计信息字典
        """
        with self._get_connection() as conn:
            # 总数
            total = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]

            # 按类型统计
            type_stats = {}
            cursor = conn.execute("""
                SELECT memory_type, COUNT(*) as count
                FROM memories
                GROUP BY memory_type
            """)
            for row in cursor:
                type_stats[row[0]] = row[1]

            # 用户数
            user_count = conn.execute("""
                SELECT COUNT(DISTINCT user_id) FROM memories
            """).fetchone()[0]

            # 案件数
            case_count = conn.execute("""
                SELECT COUNT(DISTINCT case_id) FROM memories
            """).fetchone()[0]

            return {
                "total_memories": total,
                "by_type": type_stats,
                "unique_users": user_count,
                "unique_cases": case_count,
                "db_path": self._db_path,
            }

    def _row_to_entry(self, row: sqlite3.Row) -> MemoryEntry:
        """将数据库行转换为MemoryEntry"""
        return MemoryEntry(
            id=row["id"],
            memory_type=row["memory_type"],
            content=row["content"],
            metadata=json.loads(row["metadata"]) if row["metadata"] else {},
            user_id=row["user_id"],
            session_id=row["session_id"],
            case_id=row["case_id"],
            importance=row["importance"],
            access_count=row["access_count"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            expires_at=row["expires_at"],
        )
