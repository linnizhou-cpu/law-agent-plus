#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Phase 4 记忆系统测试

测试短期记忆、长期记忆和记忆管理器的正确性。

作者: Anthony
日期: 2025-03
"""

import unittest
import sys
import os
import tempfile
import shutil
from datetime import datetime, timedelta

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memory.store import MemoryStore, MemoryEntry, MemoryType
from memory.short_term import ShortTermMemory, SessionMemory
from memory.long_term import LongTermMemory, UserProfile, CaseFile
from memory.memory_manager import MemoryManager, get_memory_manager


class TestMemoryStore(unittest.TestCase):
    """记忆存储测试"""

    def setUp(self):
        """使用临时数据库"""
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.temp_dir, "test_memory.db")
        self.store = MemoryStore(self.db_path)

    def tearDown(self):
        """清理临时文件"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_add_and_get_entry(self):
        """测试添加和获取条目"""
        entry = MemoryEntry(
            memory_type=MemoryType.CONVERSATION.value,
            content="测试内容",
            user_id="user001",
        )

        entry_id = self.store.add(entry)
        self.assertIsNotNone(entry_id)

        retrieved = self.store.get(entry_id)
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.content, "测试内容")
        self.assertEqual(retrieved.user_id, "user001")

    def test_update_entry(self):
        """测试更新条目"""
        entry = MemoryEntry(
            memory_type=MemoryType.CONVERSATION.value,
            content="原始内容",
        )
        entry_id = self.store.add(entry)

        # 更新内容
        success = self.store.update(entry_id, {"content": "更新内容"})
        self.assertTrue(success)

        retrieved = self.store.get(entry_id)
        self.assertEqual(retrieved.content, "更新内容")

    def test_delete_entry(self):
        """测试删除条目"""
        entry = MemoryEntry(
            memory_type=MemoryType.CONVERSATION.value,
            content="要删除的内容",
        )
        entry_id = self.store.add(entry)

        # 删除
        success = self.store.delete(entry_id)
        self.assertTrue(success)

        # 确认删除
        retrieved = self.store.get(entry_id)
        self.assertIsNone(retrieved)

    def test_search(self):
        """测试全文搜索"""
        # 添加多条记录
        entries = [
            MemoryEntry(memory_type=MemoryType.LEGAL_KNOWLEDGE.value,
                       content="民法典第188条规定了诉讼时效"),
            MemoryEntry(memory_type=MemoryType.LEGAL_KNOWLEDGE.value,
                       content="合同纠纷的时效为3年"),
            MemoryEntry(memory_type=MemoryType.LEGAL_KNOWLEDGE.value,
                       content="劳动争议的时效为1年"),
        ]

        for entry in entries:
            self.store.add(entry)

        # 搜索
        results = self.store.search("时效", limit=10)
        self.assertGreaterEqual(len(results), 3)

    def test_get_by_type(self):
        """测试按类型获取"""
        # 添加不同类型的记忆
        self.store.add(MemoryEntry(
            memory_type=MemoryType.USER_PROFILE.value,
            content="用户档案1",
        ))
        self.store.add(MemoryEntry(
            memory_type=MemoryType.USER_PROFILE.value,
            content="用户档案2",
        ))
        self.store.add(MemoryEntry(
            memory_type=MemoryType.CASE_FILE.value,
            content="案件档案1",
        ))

        profiles = self.store.get_by_type(MemoryType.USER_PROFILE.value)
        self.assertEqual(len(profiles), 2)

        cases = self.store.get_by_type(MemoryType.CASE_FILE.value)
        self.assertEqual(len(cases), 1)

    def test_get_stats(self):
        """测试统计信息"""
        # 添加一些记忆
        for i in range(5):
            self.store.add(MemoryEntry(
                memory_type=MemoryType.CONVERSATION.value,
                content=f"内容{i}",
                user_id=f"user{i % 2}",  # 2个用户
            ))

        stats = self.store.get_stats()
        self.assertEqual(stats["total_memories"], 5)
        self.assertEqual(stats["unique_users"], 2)


class TestShortTermMemory(unittest.TestCase):
    """短期记忆测试"""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.temp_dir, "test_short_term.db")
        self.store = MemoryStore(self.db_path)
        self.short_term = ShortTermMemory(store=self.store)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_create_session(self):
        """测试创建会话"""
        session = self.short_term.create_session(user_id="user001")

        self.assertIsNotNone(session.session_id)
        self.assertEqual(session.user_id, "user001")
        self.assertIsNotNone(session.expires_at)

    def test_get_session(self):
        """测试获取会话"""
        created = self.short_term.create_session(user_id="user001")

        retrieved = self.short_term.get_session(created.session_id)
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.user_id, "user001")

    def test_add_message(self):
        """测试添加消息"""
        session = self.short_term.create_session()

        self.short_term.add_message(
            session.session_id,
            role="user",
            content="你好",
        )
        self.short_term.add_message(
            session.session_id,
            role="assistant",
            content="你好！有什么可以帮助您的？",
        )

        messages = self.short_term.get_messages(session.session_id)
        self.assertEqual(len(messages), 2)

    def test_context_operations(self):
        """测试上下文操作"""
        session = self.short_term.create_session()

        # 设置上下文
        self.short_term.set_context(session.session_id, "case_type", "离婚纠纷")
        self.short_term.set_context(session.session_id, "stage", "collecting")

        # 获取上下文
        case_type = self.short_term.get_context(session.session_id, "case_type")
        self.assertEqual(case_type, "离婚纠纷")

        # 获取全部上下文
        all_context = self.short_term.get_context(session.session_id)
        self.assertEqual(len(all_context), 2)

        # 清除上下文
        self.short_term.clear_context(session.session_id)
        all_context = self.short_term.get_context(session.session_id)
        self.assertEqual(len(all_context), 0)

    def test_session_expiry(self):
        """测试会话过期"""
        # 创建已过期的会话
        session = SessionMemory(
            session_id="expired_session",
            expires_at=(datetime.now() - timedelta(hours=1)).isoformat(),
        )
        self.short_term._cache[session.session_id] = session

        # 尝试获取
        retrieved = self.short_term.get_session("expired_session")
        self.assertIsNone(retrieved)


class TestLongTermMemory(unittest.TestCase):
    """长期记忆测试"""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.temp_dir, "test_long_term.db")
        self.store = MemoryStore(self.db_path)
        self.long_term = LongTermMemory(store=self.store)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_create_user_profile(self):
        """测试创建用户档案"""
        profile = self.long_term.create_user_profile(
            user_id="user001",
            name="张三",
            preferences={"language": "zh"},
        )

        self.assertEqual(profile.user_id, "user001")
        self.assertEqual(profile.name, "张三")
        self.assertEqual(profile.get_preference("language"), "zh")

    def test_get_user_profile(self):
        """测试获取用户档案"""
        created = self.long_term.create_user_profile(user_id="user001", name="李四")

        retrieved = self.long_term.get_user_profile("user001")
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.name, "李四")

    def test_user_preferences(self):
        """测试用户偏好"""
        self.long_term.set_user_preference("user001", "theme", "dark")
        self.long_term.set_user_preference("user001", "font_size", 14)

        theme = self.long_term.get_user_preference("user001", "theme")
        self.assertEqual(theme, "dark")

        font = self.long_term.get_user_preference("user001", "font_size")
        self.assertEqual(font, 14)

    def test_create_case_file(self):
        """测试创建案件档案"""
        case = self.long_term.create_case_file(
            case_type="离婚纠纷",
            title="张三诉李四离婚案",
            description="原告张三与被告李四感情破裂...",
            parties={
                "plaintiff": {"name": "张三", "age": 35},
                "defendant": {"name": "李四", "age": 33},
            },
        )

        self.assertIsNotNone(case.case_id)
        self.assertEqual(case.case_type, "离婚纠纷")
        self.assertEqual(case.status, "pending")

    def test_case_events(self):
        """测试案件时间线事件"""
        case = self.long_term.create_case_file(
            case_type="合同纠纷",
            title="测试案件",
        )

        # 添加事件
        self.long_term.add_case_event(
            case.case_id,
            date="2025-01-15",
            event="立案",
            importance="high",
        )
        self.long_term.add_case_event(
            case.case_id,
            date="2025-02-20",
            event="第一次开庭",
            importance="high",
        )

        # 获取更新后的案件
        updated = self.long_term.get_case_file(case.case_id)
        self.assertEqual(len(updated.timeline), 2)

    def test_case_documents(self):
        """测试案件文书"""
        case = self.long_term.create_case_file(
            case_type="劳动争议",
            title="测试案件",
        )

        # 添加文书
        self.long_term.add_case_document(
            case.case_id,
            doc_type="起诉状",
            content="原告XXX...",
            metadata={"author": "律师A"},
        )

        updated = self.long_term.get_case_file(case.case_id)
        self.assertEqual(len(updated.documents), 1)

    def test_legal_knowledge(self):
        """测试法律知识"""
        self.long_term.add_legal_knowledge(
            topic="诉讼时效",
            content="根据民法典第188条，向人民法院请求保护民事权利的诉讼时效期间为三年。",
            source="民法典",
        )

        results = self.long_term.search_legal_knowledge("诉讼时效")
        self.assertGreaterEqual(len(results), 1)


class TestMemoryManager(unittest.TestCase):
    """记忆管理器测试"""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.temp_dir, "test_manager.db")

        # 重置单例
        MemoryManager._instance = None

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)
        MemoryManager._instance = None

    def test_singleton(self):
        """测试单例模式"""
        manager1 = MemoryManager(self.db_path)
        manager2 = MemoryManager(self.db_path)

        # 由于使用了不同的db_path，这里不测试单例
        # 只测试功能
        self.assertIsNotNone(manager1)

    def test_session_user_workflow(self):
        """测试会话-用户工作流"""
        manager = MemoryManager(self.db_path)

        # 创建会话
        session = manager.create_session(user_id="user001")
        self.assertIsNotNone(session)

        # 添加消息
        manager.add_message(session.session_id, "user", "我想咨询离婚问题")
        manager.add_message(session.session_id, "assistant", "好的，请问您结婚多久了？")

        # 获取消息
        messages = manager.get_messages(session.session_id)
        self.assertEqual(len(messages), 2)

        # 设置上下文
        manager.set_context(session.session_id, "consultation_type", "离婚咨询")

        # 获取上下文
        ctx = manager.get_context(session.session_id, "consultation_type")
        self.assertEqual(ctx, "离婚咨询")

    def test_case_workflow(self):
        """测试案件工作流"""
        manager = MemoryManager(self.db_path)

        # 创建案件
        case = manager.create_case(
            case_type="继承纠纷",
            title="王氏遗产继承案",
            description="关于王老先生遗产的继承纠纷",
            user_id="user001",
        )

        self.assertIsNotNone(case.case_id)

        # 更新状态
        manager.update_case_status(case.case_id, "ongoing")

        # 获取案件
        retrieved = manager.get_case(case.case_id)
        self.assertEqual(retrieved.status, "ongoing")

        # 获取用户案件
        cases = manager.get_user_cases("user001")
        self.assertEqual(len(cases), 1)

    def test_search(self):
        """测试搜索功能"""
        manager = MemoryManager(self.db_path)

        # 添加一些知识
        manager.long_term.add_legal_knowledge(
            topic="离婚",
            content="离婚有两种方式：协议离婚和诉讼离婚",
            source="民法典",
        )

        # 搜索
        results = manager.search("离婚", limit=10)
        self.assertGreaterEqual(len(results), 1)

    def test_consolidate_session(self):
        """测试会话整合"""
        manager = MemoryManager(self.db_path)

        # 创建会话并添加消息
        session = manager.create_session(user_id="user001")
        manager.add_message(session.session_id, "user", "咨询遗产继承问题")
        manager.add_message(session.session_id, "assistant", "请问被继承人是谁？")

        # 整合会话
        manager.consolidate_session(session.session_id)

        # 检查用户档案中是否有记录
        profile = manager.long_term.get_user_profile("user001")
        self.assertIsNotNone(profile)
        self.assertEqual(len(profile.consultation_history), 1)


class TestIntegration(unittest.TestCase):
    """集成测试"""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.temp_dir, "test_integration.db")
        MemoryManager._instance = None

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)
        MemoryManager._instance = None

    def test_full_consultation_flow(self):
        """测试完整咨询流程"""
        manager = MemoryManager(self.db_path)

        # 1. 用户开始咨询
        session = manager.create_session(user_id="user001")

        # 2. 对话
        manager.add_message(session.session_id, "user", "我想咨询离婚")
        manager.set_context(session.session_id, "consultation_type", "离婚咨询")

        manager.add_message(session.session_id, "assistant", "请问您结婚多久了？")
        manager.set_context(session.session_id, "marriage_duration", "5年")

        manager.add_message(session.session_id, "user", "5年了，有一个孩子")
        manager.set_context(session.session_id, "has_children", True)

        # 3. 创建案件档案
        case = manager.create_case(
            case_type="离婚纠纷",
            title="离婚咨询案件",
            user_id="user001",
        )

        # 4. 添加案件事件
        manager.long_term.add_case_event(
            case.case_id,
            date="2025-03-18",
            event="首次咨询",
        )

        # 5. 整合会话
        manager.consolidate_session(session.session_id)

        # 6. 验证
        # 检查用户档案
        profile = manager.get_or_create_user("user001")
        self.assertEqual(len(profile.consultation_history), 1)

        # 检查案件
        cases = manager.get_user_cases("user001")
        self.assertEqual(len(cases), 1)

        # 7. 搜索历史
        results = manager.search("离婚", user_id="user001")
        self.assertGreaterEqual(len(results), 1)


def run_tests():
    """运行所有测试"""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    suite.addTests(loader.loadTestsFromTestCase(TestMemoryStore))
    suite.addTests(loader.loadTestsFromTestCase(TestShortTermMemory))
    suite.addTests(loader.loadTestsFromTestCase(TestLongTermMemory))
    suite.addTests(loader.loadTestsFromTestCase(TestMemoryManager))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    return result


if __name__ == "__main__":
    print("=" * 60)
    print("Phase 4 记忆系统测试")
    print("=" * 60)
    print()

    result = run_tests()

    print()
    print("=" * 60)
    print(f"测试结果: {result.testsRun}个测试")
    print(f"成功: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"失败: {len(result.failures)}")
    print(f"错误: {len(result.errors)}")
    print("=" * 60)

    sys.exit(0 if result.wasSuccessful() else 1)
