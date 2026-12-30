#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
长期记忆模块

实现持久化的长期记忆，包括：
- 用户档案（偏好、历史）
- 案件档案（案件详情、进度）
- 法律知识库

特点：
- 永久存储
- 重要性排序
- 语义搜索

作者: Anthony
日期: 2025-03
"""

import os
import json
from datetime import datetime
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field, asdict
import hashlib

from .store import MemoryStore, MemoryEntry, MemoryType


@dataclass
class UserProfile:
    """
    用户档案

    存储用户的个人信息、偏好和历史记录。
    """
    user_id: str
    name: Optional[str] = None
    preferences: Dict[str, Any] = field(default_factory=dict)
    consultation_history: List[Dict[str, Any]] = field(default_factory=list)
    case_ids: List[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_consultation(self, consultation: Dict[str, Any]):
        """添加咨询记录"""
        consultation["timestamp"] = datetime.now().isoformat()
        self.consultation_history.append(consultation)
        self.updated_at = datetime.now().isoformat()

    def set_preference(self, key: str, value: Any):
        """设置偏好"""
        self.preferences[key] = value
        self.updated_at = datetime.now().isoformat()

    def get_preference(self, key: str, default: Any = None) -> Any:
        """获取偏好"""
        return self.preferences.get(key, default)

    def add_case(self, case_id: str):
        """关联案件"""
        if case_id not in self.case_ids:
            self.case_ids.append(case_id)
            self.updated_at = datetime.now().isoformat()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "UserProfile":
        return cls(
            user_id=data.get("user_id"),
            name=data.get("name"),
            preferences=data.get("preferences", {}),
            consultation_history=data.get("consultation_history", []),
            case_ids=data.get("case_ids", []),
            created_at=data.get("created_at"),
            updated_at=data.get("updated_at"),
            metadata=data.get("metadata", {}),
        )


@dataclass
class CaseFile:
    """
    案件档案

    存储案件的完整信息，包括案情、分析、进展等。
    """
    case_id: str
    case_type: str  # 离婚、继承、合同纠纷等
    title: str = ""
    description: str = ""
    parties: Dict[str, Any] = field(default_factory=dict)  # 当事人信息
    timeline: List[Dict[str, Any]] = field(default_factory=list)  # 时间线
    legal_issues: List[str] = field(default_factory=list)  # 法律争议
    applicable_provisions: List[Dict[str, Any]] = field(default_factory=list)  # 适用法条
    documents: List[Dict[str, Any]] = field(default_factory=list)  # 相关文书
    status: str = "pending"  # pending, ongoing, closed
    analysis_reports: List[Dict[str, Any]] = field(default_factory=list)  # 分析报告
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_event(self, date: str, event: str, importance: str = "normal"):
        """添加时间线事件"""
        self.timeline.append({
            "date": date,
            "event": event,
            "importance": importance,
            "recorded_at": datetime.now().isoformat(),
        })
        self.updated_at = datetime.now().isoformat()

    def add_analysis_report(self, report: Dict[str, Any]):
        """添加分析报告"""
        report["created_at"] = datetime.now().isoformat()
        self.analysis_reports.append(report)
        self.updated_at = datetime.now().isoformat()

    def add_document(self, doc_type: str, content: str, metadata: Optional[Dict] = None):
        """添加文书"""
        self.documents.append({
            "doc_type": doc_type,
            "content": content,
            "metadata": metadata or {},
            "created_at": datetime.now().isoformat(),
        })
        self.updated_at = datetime.now().isoformat()

    def update_status(self, status: str):
        """更新状态"""
        self.status = status
        self.updated_at = datetime.now().isoformat()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CaseFile":
        return cls(
            case_id=data.get("case_id"),
            case_type=data.get("case_type", "general"),
            title=data.get("title", ""),
            description=data.get("description", ""),
            parties=data.get("parties", {}),
            timeline=data.get("timeline", []),
            legal_issues=data.get("legal_issues", []),
            applicable_provisions=data.get("applicable_provisions", []),
            documents=data.get("documents", []),
            status=data.get("status", "pending"),
            analysis_reports=data.get("analysis_reports", []),
            created_at=data.get("created_at"),
            updated_at=data.get("updated_at"),
            metadata=data.get("metadata", {}),
        )


class LongTermMemory:
    """
    长期记忆管理器

    管理持久化的长期记忆，包括：
    - 用户档案
    - 案件档案
    - 法律知识

    存储特点：
    - 永久保存
    - 重要性排序
    - 语义搜索支持
    """

    def __init__(self, store: Optional[MemoryStore] = None):
        """
        初始化长期记忆

        Args:
            store: 记忆存储实例
        """
        self.store = store or MemoryStore()

        # 内存缓存
        self._user_cache: Dict[str, UserProfile] = {}
        self._case_cache: Dict[str, CaseFile] = {}

    # =========================================================================
    # 用户档案管理
    # =========================================================================

    def create_user_profile(
        self,
        user_id: str,
        name: Optional[str] = None,
        preferences: Optional[Dict] = None,
    ) -> UserProfile:
        """
        创建用户档案

        Args:
            user_id: 用户ID
            name: 用户名
            preferences: 偏好设置

        Returns:
            用户档案对象
        """
        profile = UserProfile(
            user_id=user_id,
            name=name,
            preferences=preferences or {},
        )

        # 缓存
        self._user_cache[user_id] = profile

        # 持久化
        self._save_user_profile(profile)

        return profile

    def get_user_profile(self, user_id: str) -> Optional[UserProfile]:
        """
        获取用户档案

        Args:
            user_id: 用户ID

        Returns:
            用户档案或None
        """
        # 查缓存
        if user_id in self._user_cache:
            return self._user_cache[user_id]

        # 查存储
        entries = self.store.get_by_type(
            memory_type=MemoryType.USER_PROFILE.value,
            user_id=user_id,
            limit=1,
        )

        if entries:
            profile = UserProfile.from_dict(json.loads(entries[0].content))
            self._user_cache[user_id] = profile
            return profile

        return None

    def update_user_profile(self, profile: UserProfile):
        """
        更新用户档案

        Args:
            profile: 用户档案对象
        """
        profile.updated_at = datetime.now().isoformat()
        self._user_cache[profile.user_id] = profile
        self._save_user_profile(profile)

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
        profile = self.get_user_profile(user_id)
        if profile is None:
            profile = self.create_user_profile(user_id)

        profile.set_preference(key, value)
        self.update_user_profile(profile)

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
        profile = self.get_user_profile(user_id)
        if profile:
            return profile.get_preference(key, default)
        return default

    def record_consultation(
        self,
        user_id: str,
        consultation: Dict[str, Any],
    ):
        """
        记录咨询历史

        Args:
            user_id: 用户ID
            consultation: 咨询记录
        """
        profile = self.get_user_profile(user_id)
        if profile is None:
            profile = self.create_user_profile(user_id)

        profile.add_consultation(consultation)
        self.update_user_profile(profile)

    # =========================================================================
    # 案件档案管理
    # =========================================================================

    def create_case_file(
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
            案件档案对象
        """
        # 生成案件ID
        timestamp = datetime.now().isoformat()
        hash_input = f"{case_type}:{title}:{timestamp}"
        case_id = hashlib.md5(hash_input.encode()).hexdigest()[:12]

        case_file = CaseFile(
            case_id=case_id,
            case_type=case_type,
            title=title,
            description=description,
            parties=parties or {},
        )

        # 缓存
        self._case_cache[case_id] = case_file

        # 持久化
        self._save_case_file(case_file)

        # 关联到用户（如果用户不存在则自动创建）
        if user_id:
            profile = self.get_user_profile(user_id)
            if profile is None:
                profile = self.create_user_profile(user_id)
            profile.add_case(case_id)
            self.update_user_profile(profile)

        return case_file

    def get_case_file(self, case_id: str) -> Optional[CaseFile]:
        """
        获取案件档案

        Args:
            case_id: 案件ID

        Returns:
            案件档案或None
        """
        # 查缓存
        if case_id in self._case_cache:
            return self._case_cache[case_id]

        # 查存储
        entries = self.store.get_by_case(case_id, limit=1)

        for entry in entries:
            if entry.memory_type == MemoryType.CASE_FILE.value:
                case_file = CaseFile.from_dict(json.loads(entry.content))
                self._case_cache[case_id] = case_file
                return case_file

        return None

    def update_case_file(self, case_file: CaseFile):
        """
        更新案件档案

        Args:
            case_file: 案件档案对象
        """
        case_file.updated_at = datetime.now().isoformat()
        self._case_cache[case_file.case_id] = case_file
        self._save_case_file(case_file)

    def add_case_event(
        self,
        case_id: str,
        date: str,
        event: str,
        importance: str = "normal",
    ):
        """
        添加案件时间线事件

        Args:
            case_id: 案件ID
            date: 日期
            event: 事件描述
            importance: 重要性
        """
        case_file = self.get_case_file(case_id)
        if case_file:
            case_file.add_event(date, event, importance)
            self.update_case_file(case_file)

    def add_case_document(
        self,
        case_id: str,
        doc_type: str,
        content: str,
        metadata: Optional[Dict] = None,
    ):
        """
        添加案件文书

        Args:
            case_id: 案件ID
            doc_type: 文书类型
            content: 文书内容
            metadata: 元数据
        """
        case_file = self.get_case_file(case_id)
        if case_file:
            case_file.add_document(doc_type, content, metadata)
            self.update_case_file(case_file)

    def add_case_analysis(
        self,
        case_id: str,
        report: Dict[str, Any],
    ):
        """
        添加案件分析报告

        Args:
            case_id: 案件ID
            report: 分析报告
        """
        case_file = self.get_case_file(case_id)
        if case_file:
            case_file.add_analysis_report(report)
            self.update_case_file(case_file)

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
        profile = self.get_user_profile(user_id)
        if not profile:
            return []

        cases = []
        for case_id in profile.case_ids:
            case_file = self.get_case_file(case_id)
            if case_file:
                if status is None or case_file.status == status:
                    cases.append(case_file)

        return cases

    # =========================================================================
    # 法律知识管理
    # =========================================================================

    def add_legal_knowledge(
        self,
        topic: str,
        content: str,
        source: Optional[str] = None,
        metadata: Optional[Dict] = None,
    ):
        """
        添加法律知识

        Args:
            topic: 主题
            content: 内容
            source: 来源
            metadata: 元数据
        """
        entry = MemoryEntry(
            memory_type=MemoryType.LEGAL_KNOWLEDGE.value,
            content=content,
            metadata={
                "topic": topic,
                "source": source,
                **(metadata or {}),
            },
            importance=0.9,  # 法律知识重要性高
        )
        self.store.add(entry)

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
            匹配的知识列表
        """
        entries = self.store.search(
            query=query,
            memory_type=MemoryType.LEGAL_KNOWLEDGE.value,
            limit=limit,
        )

        return [
            {
                "content": entry.content,
                "topic": entry.metadata.get("topic"),
                "source": entry.metadata.get("source"),
                "created_at": entry.created_at,
            }
            for entry in entries
        ]

    # =========================================================================
    # 搜索和统计
    # =========================================================================

    def search(
        self,
        query: str,
        user_id: Optional[str] = None,
        memory_types: Optional[List[str]] = None,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        综合搜索

        Args:
            query: 搜索查询
            user_id: 用户ID
            memory_types: 记忆类型过滤
            limit: 最大数量

        Returns:
            搜索结果列表
        """
        results = []

        # 如果指定了类型，只搜索这些类型
        types_to_search = memory_types or [
            MemoryType.USER_PROFILE.value,
            MemoryType.CASE_FILE.value,
            MemoryType.LEGAL_KNOWLEDGE.value,
        ]

        for mem_type in types_to_search:
            entries = self.store.search(
                query=query,
                memory_type=mem_type,
                user_id=user_id,
                limit=limit,
            )

            for entry in entries:
                results.append({
                    "type": entry.memory_type,
                    "content": entry.content,
                    "metadata": entry.metadata,
                    "relevance": entry.importance,
                    "created_at": entry.created_at,
                })

        # 按重要性排序
        results.sort(key=lambda x: x["relevance"], reverse=True)

        return results[:limit]

    def get_stats(self) -> Dict[str, Any]:
        """
        获取统计信息

        Returns:
            统计信息
        """
        store_stats = self.store.get_stats()

        return {
            "cached_users": len(self._user_cache),
            "cached_cases": len(self._case_cache),
            "store_stats": store_stats,
        }

    # =========================================================================
    # 私有方法
    # =========================================================================

    def _save_user_profile(self, profile: UserProfile):
        """保存用户档案"""
        entry = MemoryEntry(
            memory_type=MemoryType.USER_PROFILE.value,
            content=json.dumps(profile.to_dict(), ensure_ascii=False),
            user_id=profile.user_id,
            importance=0.7,
        )
        self.store.add(entry)

    def _save_case_file(self, case_file: CaseFile):
        """保存案件档案"""
        entry = MemoryEntry(
            memory_type=MemoryType.CASE_FILE.value,
            content=json.dumps(case_file.to_dict(), ensure_ascii=False),
            case_id=case_file.case_id,
            importance=0.8,
        )
        self.store.add(entry)
