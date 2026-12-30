#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
记忆管理器

统一管理短期记忆和长期记忆，提供统一的API接口。

功能：
- 短期记忆管理（会话级）
- 长期记忆管理（用户/案件档案）
- 自动记忆整合
- 记忆检索和搜索

作者: Anthony
日期: 2025-03
"""

import os
import json
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
from pathlib import Path
import threading

from .store import MemoryStore, MemoryEntry, MemoryType
from .short_term import ShortTermMemory, SessionMemory
from .long_term import LongTermMemory, UserProfile, CaseFile


class MemoryManager:
    """
    记忆管理器

    统一管理短期记忆和长期记忆，提供：
    - 会话管理
    - 用户档案
    - 案件档案
    - 知识检索
    """

    # 单例锁
    _lock = threading.Lock()
    _instance: Optional["MemoryManager"] = None

    def __new__(cls, db_path: Optional[str] = None):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self, db_path: Optional[str] = None):
        if self._initialized:
            return

        # 初始化存储层
        self.store = MemoryStore(db_path) if db_path else MemoryStore()

        # 初始化短期和长期记忆
        self.short_term = ShortTermMemory(store=self.store)
        self.long_term = LongTermMemory(store=self.store)

        # MEMORY.md路径（Layer 2: Living State）
        self.memory_md_path = Path(__file__).parent / "MEMORY.md"

        self._initialized = True

    # =========================================================================
    # 会话管理（短期记忆）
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
            会话对象
        """
        session = self.short_term.create_session(user_id, metadata)

        # 如果有用户ID，确保用户档案存在
        if user_id:
            profile = self.long_term.get_user_profile(user_id)
            if profile is None:
                self.long_term.create_user_profile(user_id)

        return session

    def get_session(self, session_id: str) -> Optional[SessionMemory]:
        """
        获取会话

        Args:
            session_id: 会话ID

        Returns:
            会话对象或None
        """
        return self.short_term.get_session(session_id)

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
            role: 角色
            content: 内容
            metadata: 元数据
        """
        self.short_term.add_message(session_id, role, content, metadata)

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
        return self.short_term.get_messages(session_id, limit)

    # =========================================================================
    # 用户档案（长期记忆）
    # =========================================================================

    def get_or_create_user(
        self,
        user_id: str,
        name: Optional[str] = None,
    ) -> UserProfile:
        """
        获取或创建用户档案

        Args:
            user_id: 用户ID
            name: 用户名

        Returns:
            用户档案
        """
        profile = self.long_term.get_user_profile(user_id)
        if profile is None:
            profile = self.long_term.create_user_profile(user_id, name)
        return profile

    def set_user_preference(
        self,
        user_id: str,
        key: str,
        value: Any,
    ):
        """
        设置用户偏好

        Args:
            user_id: 用户ID
            key: 偏好键
            value: 偏好值
        """
        self.long_term.set_user_preference(user_id, key, value)

    def get_user_preference(
        self,
        user_id: str,
        key: str,
        default: Any = None,
    ) -> Any:
        """
        获取用户偏好

        Args:
            user_id: 用户ID
            key: 偏好键
            default: 默认值

        Returns:
            偏好值
        """
        return self.long_term.get_user_preference(user_id, key, default)

    # =========================================================================
    # 案件档案（长期记忆）
    # =========================================================================

    def create_case(
        self,
        case_type: str,
        title: str,
        description: str = "",
        parties: Optional[Dict] = None,
        user_id: Optional[str] = None,
    ) -> CaseFile:
        """
        创建案件档案

        Args:
            case_type: 案件类型
            title: 案件标题
            description: 案情描述
            parties: 当事人信息
            user_id: 关联用户ID

        Returns:
            案件档案
        """
        return self.long_term.create_case_file(
            case_type=case_type,
            title=title,
            description=description,
            parties=parties,
            user_id=user_id,
        )

    def get_case(self, case_id: str) -> Optional[CaseFile]:
        """
        获取案件档案

        Args:
            case_id: 案件ID

        Returns:
            案件档案或None
        """
        return self.long_term.get_case_file(case_id)

    def update_case_status(self, case_id: str, status: str):
        """
        更新案件状态

        Args:
            case_id: 案件ID
            status: 新状态
        """
        case_file = self.long_term.get_case_file(case_id)
        if case_file:
            case_file.update_status(status)
            self.long_term.update_case_file(case_file)

    def get_user_cases(
        self,
        user_id: str,
        status: Optional[str] = None,
    ) -> List[CaseFile]:
        """
        获取用户的案件列表

        Args:
            user_id: 用户ID
            status: 状态过滤

        Returns:
            案件列表
        """
        return self.long_term.get_user_cases(user_id, status)

    # =========================================================================
    # 上下文管理
    # =========================================================================

    def set_context(self, session_id: str, key: str, value: Any):
        """
        设置会话上下文

        Args:
            session_id: 会话ID
            key: 键
            value: 值
        """
        self.short_term.set_context(session_id, key, value)

    def get_context(
        self,
        session_id: str,
        key: Optional[str] = None,
    ) -> Any:
        """
        获取会话上下文

        Args:
            session_id: 会话ID
            key: 键（None则返回全部）

        Returns:
            上下文值
        """
        return self.short_term.get_context(session_id, key)

    # =========================================================================
    # 搜索和检索
    # =========================================================================

    def search(
        self,
        query: str,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        case_id: Optional[str] = None,
        memory_types: Optional[List[str]] = None,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        搜索记忆

        Args:
            query: 搜索查询
            user_id: 用户ID过滤
            session_id: 会话ID过滤
            case_id: 案件ID过滤
            memory_types: 记忆类型过滤
            limit: 最大数量

        Returns:
            搜索结果列表
        """
        # 如果指定了会话，在会话中搜索
        if session_id:
            return self.short_term.search_messages(session_id, query, limit)

        # 如果指定了案件，在案件中搜索
        if case_id:
            entries = self.store.search(
                query=query,
                case_id=case_id,
                limit=limit,
            )
            return [
                {
                    "type": entry.memory_type,
                    "content": entry.content,
                    "created_at": entry.created_at,
                }
                for entry in entries
            ]

        # 综合搜索
        return self.long_term.search(
            query=query,
            user_id=user_id,
            memory_types=memory_types,
            limit=limit,
        )

    def search_legal_knowledge(
        self,
        query: str,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        搜索法律知识

        Args:
            query: 搜索查询
            limit: 最大数量

        Returns:
            知识列表
        """
        return self.long_term.search_legal_knowledge(query, limit)

    # =========================================================================
    # 记忆整合
    # =========================================================================

    def consolidate_session(self, session_id: str):
        """
        整合会话记忆到长期记忆

        将重要的会话信息提取并保存到长期记忆。

        Args:
            session_id: 会话ID
        """
        session = self.short_term.get_session(session_id)
        if not session:
            return

        # 如果有用户ID，记录咨询历史
        if session.user_id:
            consultation = {
                "session_id": session_id,
                "message_count": len(session.messages),
                "context": session.context,
                "summary": self._summarize_session(session),
            }
            self.long_term.record_consultation(
                user_id=session.user_id,
                consultation=consultation,
            )

    def _summarize_session(self, session: SessionMemory) -> str:
        """生成会话摘要"""
        if not session.messages:
            return ""

        # 简单摘要：提取用户的主要问题
        user_messages = [
            msg["content"]
            for msg in session.messages
            if msg.get("role") == "user"
        ]

        if user_messages:
            first_msg = user_messages[0]
            return first_msg[:200] + "..." if len(first_msg) > 200 else first_msg

        return ""

    # =========================================================================
    # MEMORY.md管理（Layer 2: Living State）
    # =========================================================================

    def load_living_state(self) -> Dict[str, Any]:
        """
        加载活动状态（MEMORY.md）

        Returns:
            状态字典
        """
        if not self.memory_md_path.exists():
            return self._create_default_living_state()

        try:
            content = self.memory_md_path.read_text(encoding="utf-8")
            # 解析MARKDOWN格式（简化处理）
            state = {}
            current_section = None

            for line in content.split("\n"):
                if line.startswith("## "):
                    current_section = line[3:].strip().lower().replace(" ", "_")
                    state[current_section] = {}
                elif line.startswith("- ") and current_section:
                    key_value = line[2:].split(":", 1)
                    if len(key_value) == 2:
                        key = key_value[0].strip()
                        value = key_value[1].strip()
                        state[current_section][key] = value

            return state
        except Exception as e:
            print(f"Error loading living state: {e}")
            return self._create_default_living_state()

    def save_living_state(self, state: Dict[str, Any]):
        """
        保存活动状态到MEMORY.md

        Args:
            state: 状态字典
        """
        lines = [
            "# 法律RAG记忆系统 - 活动状态",
            "",
            f"> 最后更新: {datetime.now().isoformat()}",
            "",
        ]

        for section, data in state.items():
            section_title = section.replace("_", " ").title()
            lines.append(f"## {section_title}")
            lines.append("")

            if isinstance(data, dict):
                for key, value in data.items():
                    lines.append(f"- {key}: {value}")
            elif isinstance(data, list):
                for item in data:
                    lines.append(f"- {item}")
            else:
                lines.append(f"- {data}")

            lines.append("")

        self.memory_md_path.write_text("\n".join(lines), encoding="utf-8")

    def _create_default_living_state(self) -> Dict[str, Any]:
        """创建默认活动状态"""
        return {
            "system_info": {
                "version": "1.0.0",
                "created_at": datetime.now().isoformat(),
            },
            "current_sessions": [],
            "recent_queries": [],
            "active_cases": [],
        }

    def update_living_state(self):
        """
        更新活动状态

        自动收集当前状态并保存到MEMORY.md
        """
        state = self.load_living_state()

        # 更新统计信息
        store_stats = self.store.get_stats()
        state["statistics"] = {
            "total_memories": store_stats.get("total_memories", 0),
            "unique_users": store_stats.get("unique_users", 0),
            "unique_cases": store_stats.get("unique_cases", 0),
        }

        # 更新最近查询（从短期记忆获取）
        state["recent_sessions"] = [
            {
                "session_id": s.session_id,
                "user_id": s.user_id,
                "message_count": len(s.messages),
            }
            for s in self.short_term.get_recent_sessions(limit=5)
        ]

        self.save_living_state(state)

    # =========================================================================
    # 维护操作
    # =========================================================================

    def cleanup(self) -> Dict[str, int]:
        """
        清理过期记忆

        Returns:
            清理统计
        """
        # 清理短期记忆
        session_count = self.short_term.cleanup_expired()

        # 清理存储层
        store_count = self.store.cleanup_expired()

        return {
            "expired_sessions": session_count,
            "expired_entries": store_count,
        }

    def get_stats(self) -> Dict[str, Any]:
        """
        获取统计信息

        Returns:
            统计信息字典
        """
        store_stats = self.store.get_stats()
        short_term_stats = self.short_term.get_stats()
        long_term_stats = self.long_term.get_stats()

        return {
            "store": store_stats,
            "short_term": short_term_stats,
            "long_term": long_term_stats,
        }


# 全局单例
_memory_manager: Optional[MemoryManager] = None


def get_memory_manager() -> MemoryManager:
    """获取全局记忆管理器实例"""
    global _memory_manager
    if _memory_manager is None:
        _memory_manager = MemoryManager()
    return _memory_manager


# =============================================================================
# DeepResearch 记忆管理（参考 DeerFlow 长期记忆设计）
# =============================================================================

class DeepResearchMemory:
    """
    深度研究记忆管理

    参考 DeerFlow Long-Term Memory 设计：
    - 缓存高频法条的检索结果（减少重复 API 调用）
    - 记录成功的推理路径（复用于相似查询）
    - 存储用户偏好（如偏好案例引用 vs 理论分析）

    存储后端使用文件系统（JSON），与现有 MemoryStore 解耦，
    避免引入额外依赖。
    """

    DEFAULT_CACHE_DIR = Path(__file__).parent / "deepresearch_cache"
    MAX_CACHE_ENTRIES = 200     # 缓存上限（LRU 简化实现）
    CACHE_TTL_HOURS = 24        # 缓存有效期（小时）

    def __init__(self, cache_dir: Optional[Path] = None) -> None:
        """
        初始化 DeepResearch 记忆

        Args:
            cache_dir: 缓存目录路径（默认 memory/deepresearch_cache/）
        """
        self.cache_dir = Path(cache_dir) if cache_dir else self.DEFAULT_CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._result_cache_file = self.cache_dir / "result_cache.json"
        self._reasoning_path_file = self.cache_dir / "reasoning_paths.json"
        self._user_prefs_file = self.cache_dir / "user_preferences.json"

        self._lock = threading.Lock()

    # -------------------------------------------------------------------------
    # 检索结果缓存
    # -------------------------------------------------------------------------

    def cache_research_result(self, query_hash: str, result: Dict[str, Any]) -> None:
        """
        缓存查询的深度研究结果

        Args:
            query_hash: 查询的哈希值（用作缓存 key）
            result: 要缓存的研究结果字典
        """
        with self._lock:
            cache = self._load_json(self._result_cache_file)
            cache[query_hash] = {
                "result": result,
                "cached_at": datetime.now().isoformat(),
            }
            # 简单 LRU：超出上限时删除最旧的
            if len(cache) > self.MAX_CACHE_ENTRIES:
                oldest_key = min(cache, key=lambda k: cache[k].get("cached_at", ""))
                del cache[oldest_key]
            self._save_json(self._result_cache_file, cache)

    def get_cached_result(self, query_hash: str) -> Optional[Dict[str, Any]]:
        """
        获取已缓存的研究结果

        Args:
            query_hash: 查询哈希值

        Returns:
            缓存的结果，若不存在或已过期则返回 None
        """
        cache = self._load_json(self._result_cache_file)
        entry = cache.get(query_hash)
        if entry is None:
            return None

        # 检查过期
        cached_at_str = entry.get("cached_at", "")
        try:
            cached_at = datetime.fromisoformat(cached_at_str)
            if datetime.now() - cached_at > timedelta(hours=self.CACHE_TTL_HOURS):
                return None  # 已过期
        except ValueError:
            return None

        return entry.get("result")

    # -------------------------------------------------------------------------
    # 推理路径记录
    # -------------------------------------------------------------------------

    def record_reasoning_path(
        self,
        query: str,
        path: List[str],
        success: bool,
        coverage_score: float = 0.0,
    ) -> None:
        """
        记录一条推理路径及其成功/失败状态

        Args:
            query: 原始查询（截断前80字符作为标识）
            path: 推理链步骤列表
            success: 是否成功（覆盖度达标）
            coverage_score: 最终覆盖度分数
        """
        with self._lock:
            paths = self._load_json(self._reasoning_path_file)
            entry = {
                "query_prefix": query[:80],
                "path": path,
                "success": success,
                "coverage_score": coverage_score,
                "recorded_at": datetime.now().isoformat(),
            }
            paths.append(entry)
            # 只保留最近 100 条
            if len(paths) > 100:
                paths = paths[-100:]
            self._save_json(self._reasoning_path_file, paths)

    def get_successful_paths(self, limit: int = 10) -> List[Dict[str, Any]]:
        """
        获取最近成功的推理路径（可用于 few-shot 参考）

        Args:
            limit: 返回数量上限

        Returns:
            成功推理路径列表
        """
        paths: List[Dict[str, Any]] = self._load_json(self._reasoning_path_file)
        successful = [p for p in paths if p.get("success")]
        return successful[-limit:]

    # -------------------------------------------------------------------------
    # 用户偏好
    # -------------------------------------------------------------------------

    def update_user_preference(self, user_id: str, preference_key: str, value: Any) -> None:
        """
        更新用户研究偏好

        Args:
            user_id: 用户标识
            preference_key: 偏好键（如 "prefer_case_citation"）
            value: 偏好值
        """
        with self._lock:
            prefs = self._load_json(self._user_prefs_file)
            if user_id not in prefs:
                prefs[user_id] = {}
            prefs[user_id][preference_key] = value
            prefs[user_id]["updated_at"] = datetime.now().isoformat()
            self._save_json(self._user_prefs_file, prefs)

    def get_user_preferences(self, user_id: str) -> Dict[str, Any]:
        """
        获取用户研究偏好

        Args:
            user_id: 用户标识

        Returns:
            用户偏好字典
        """
        prefs = self._load_json(self._user_prefs_file)
        return prefs.get(user_id, {})

    # -------------------------------------------------------------------------
    # 工具方法
    # -------------------------------------------------------------------------

    @staticmethod
    def make_query_hash(query: str) -> str:
        """生成查询的哈希标识（用作缓存 key）"""
        import hashlib
        return hashlib.md5(query.strip().encode("utf-8")).hexdigest()

    def _load_json(self, filepath: Path) -> Any:
        """安全读取 JSON 文件"""
        if not filepath.exists():
            return {} if filepath.name != "reasoning_paths.json" else []
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return {} if filepath.name != "reasoning_paths.json" else []

    def _save_json(self, filepath: Path, data: Any) -> None:
        """安全写入 JSON 文件"""
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

