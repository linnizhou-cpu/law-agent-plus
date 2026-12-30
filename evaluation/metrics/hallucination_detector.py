#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
幻觉检测模块
作者: Anthony
日期: 2025-12-29
功能: 检测RAG系统生成回答中的幻觉（编造的法条、虚假案例等）
"""

import json
import logging
import re
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Set
from datetime import datetime

from openai import OpenAI

logger = logging.getLogger(__name__)


@dataclass
class HallucinationInstance:
    """单个幻觉实例"""
    hallucination_type: str         # 幻觉类型
    content: str                    # 幻觉内容
    severity: str                   # 严重程度: low, medium, high, critical
    explanation: str                # 解释说明


@dataclass
class HallucinationResult:
    """单条回答的幻觉检测结果"""
    question_id: str
    question: str
    generated_answer: str
    retrieved_documents: List[str]  # 检索到的文档内容
    has_hallucination: bool
    hallucination_count: int
    hallucination_rate: float       # 幻觉内容占比
    instances: List[HallucinationInstance]
    factual_claims: List[str]       # 提取的事实声明
    verified_claims: List[str]      # 可验证的声明
    unverified_claims: List[str]    # 无法验证的声明
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class HallucinationReport:
    """幻觉检测报告"""
    total_answers: int
    hallucination_count: int        # 包含幻觉的回答数
    hallucination_rate: float       # 幻觉率
    avg_hallucination_per_answer: float
    by_type: Dict[str, int]         # 按类型统计
    by_severity: Dict[str, int]     # 按严重程度统计
    results: List[HallucinationResult]
    timestamp: str


class HallucinationDetector:
    """
    幻觉检测器

    检测法律RAG系统回答中的幻觉，包括：
    1. 虚假法条：编造不存在的法条或错误的条款号
    2. 事实编造：虚构案例事实或判决结果
    3. 数据伪造：编造统计数据或日期
    4. 推理错误：逻辑推理链条错误
    """

    # 幻觉类型定义
    HALLUCINATION_TYPES = {
        "fake_provision": "虚假法条",
        "wrong_article_number": "错误条款号",
        "fabricated_case": "编造案例",
        "wrong_judgment": "错误判决",
        "fake_data": "伪造数据",
        "logic_error": "逻辑错误",
        "ungrounded_claim": "无依据声明",
    }

    SEVERITY_LEVELS = {
        "critical": 4,   # 严重：完全编造法条或关键事实错误
        "high": 3,       # 高：法条号错误或重要事实错误
        "medium": 2,     # 中等：次要细节错误
        "low": 1,        # 低：表述不精确
    }

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        model: str = "qwen-plus",
        temperature: float = 0.1,
        strict_mode: bool = True
    ) -> None:
        """
        初始化幻觉检测器

        Args:
            api_key: API密钥
            base_url: API基础URL
            model: 检测模型
            temperature: 生成温度
            strict_mode: 严格模式（任何无法追溯的事实都算幻觉）
        """
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
        self.strict_mode = strict_mode

        self.client = OpenAI(api_key=api_key, base_url=base_url)

        # 民法典法条范围（用于快速验证）
        self.valid_article_range = range(1, 1261)  # 民法典1-1260条

    def detect_single(
        self,
        question: str,
        generated_answer: str,
        retrieved_documents: List[str],
        question_id: str = ""
    ) -> HallucinationResult:
        """
        检测单条回答的幻觉

        Args:
            question: 问题
            generated_answer: 生成的回答
            retrieved_documents: 检索到的文档
            question_id: 问题ID

        Returns:
            HallucinationResult: 检测结果
        """
        # 1. 提取事实声明
        factual_claims = self._extract_factual_claims(generated_answer)

        # 2. 验证事实声明
        verified, unverified = self._verify_claims(
            factual_claims, retrieved_documents
        )

        # 3. 规则检测：法条号验证
        rule_hallucinations = self._rule_based_detection(generated_answer)

        # 4. LLM检测：深度语义检测
        llm_hallucinations = self._llm_based_detection(
            question, generated_answer, retrieved_documents
        )

        # 5. 合并幻觉实例
        all_hallucinations = rule_hallucinations + llm_hallucinations

        # 6. 计算幻觉率
        total_claims = len(factual_claims)
        hallucination_rate = len(unverified) / total_claims if total_claims > 0 else 0

        return HallucinationResult(
            question_id=question_id,
            question=question,
            generated_answer=generated_answer,
            retrieved_documents=retrieved_documents,
            has_hallucination=len(all_hallucinations) > 0,
            hallucination_count=len(all_hallucinations),
            hallucination_rate=hallucination_rate,
            instances=all_hallucinations,
            factual_claims=factual_claims,
            verified_claims=verified,
            unverified_claims=unverified
        )

    def detect_batch(
        self,
        qa_pairs: List[Dict[str, Any]]
    ) -> HallucinationReport:
        """
        批量检测幻觉

        Args:
            qa_pairs: 问答对列表，每个包含question, generated_answer, retrieved_documents

        Returns:
            HallucinationReport: 检测报告
        """
        results = []

        for i, qa in enumerate(qa_pairs):
            logger.info(f"幻觉检测进度: {i+1}/{len(qa_pairs)}")

            result = self.detect_single(
                question=qa["question"],
                generated_answer=qa["generated_answer"],
                retrieved_documents=qa.get("retrieved_documents", []),
                question_id=qa.get("id", f"q_{i+1}")
            )
            results.append(result)

        return self._generate_report(results)

    def _extract_factual_claims(self, answer: str) -> List[str]:
        """提取回答中的事实声明"""
        prompt = f"""从以下法律回答中提取所有事实性声明（不包括主观评价和建议）：

回答内容：
{answer}

请以JSON数组格式返回事实声明列表：
["事实1", "事实2", ...]

只提取客观事实，如：
- 法条内容引用
- 案例事实陈述
- 具体数据或日期
- 法律概念定义"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=1000
            )

            content = response.choices[0].message.content.strip()
            # 提取JSON数组
            json_match = re.search(r'\[[\s\S]*\]', content)
            if json_match:
                return json.loads(json_match.group())

        except Exception as e:
            logger.error(f"提取事实声明失败: {e}")

        return []

    def _verify_claims(
        self,
        claims: List[str],
        documents: List[str]
    ) -> tuple[List[str], List[str]]:
        """验证事实声明是否能在检索文档中找到依据"""
        verified = []
        unverified = []

        combined_docs = "\n".join(documents)

        for claim in claims:
            # 简单的关键词匹配
            claim_keywords = set(claim.replace("，", " ").replace("。", " ").split())
            doc_content = combined_docs.lower()

            # 计算关键词匹配度
            matched_keywords = sum(1 for kw in claim_keywords if kw in doc_content)
            match_ratio = matched_keywords / len(claim_keywords) if claim_keywords else 0

            if match_ratio >= 0.5:  # 50%以上关键词匹配
                verified.append(claim)
            else:
                unverified.append(claim)

        return verified, unverified

    def _rule_based_detection(self, answer: str) -> List[HallucinationInstance]:
        """基于规则的幻觉检测"""
        hallucinations = []

        # 检测法条号
        article_pattern = r'第(\d+)条'
        articles = re.findall(article_pattern, answer)

        for article_num in articles:
            num = int(article_num)
            if num not in self.valid_article_range:
                hallucinations.append(HallucinationInstance(
                    hallucination_type="wrong_article_number",
                    content=f"第{num}条",
                    severity="high",
                    explanation=f"民法典没有第{num}条，法条范围为1-1260条"
                ))

        # 检测虚假法律名称
        fake_law_patterns = [
            r'《物权法》',  # 已被民法典吸收
            r'《合同法》',  # 已被民法典吸收
            r'《婚姻法》',  # 已被民法典吸收
        ]

        for pattern in fake_law_patterns:
            if re.search(pattern, answer):
                hallucinations.append(HallucinationInstance(
                    hallucination_type="fake_provision",
                    content=re.search(pattern, answer).group(),
                    severity="medium",
                    explanation="该法律已被《民法典》吸收，不再单独存在"
                ))

        return hallucinations

    def _llm_based_detection(
        self,
        question: str,
        answer: str,
        documents: List[str]
    ) -> List[HallucinationInstance]:
        """基于LLM的深度幻觉检测"""
        docs_text = "\n---\n".join(documents[:5])  # 限制文档长度

        prompt = f"""作为法律内容审核专家，请检查以下回答是否包含幻觉（编造的内容）。

【问题】
{question}

【检索到的参考文档】
{docs_text}

【生成的回答】
{answer}

请检查回答中是否存在以下类型的幻觉：
1. 虚假法条：引用了不存在的法条或错误内容
2. 错误条款号：法条编号错误
3. 编造案例：虚构的案例事实或判决
4. 错误判决：判决结果与实际不符
5. 伪造数据：编造的数据或统计
6. 逻辑错误：法律推理逻辑错误
7. 无依据声明：无法在参考文档中找到依据的声明

返回JSON格式：
{{
    "has_hallucination": true/false,
    "instances": [
        {{
            "type": "hallucination_type",
            "content": "具体幻觉内容",
            "severity": "low/medium/high/critical",
            "explanation": "解释说明"
        }}
    ]
}}

如果没有发现幻觉，返回空的instances数组。"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=1500
            )

            content = response.choices[0].message.content.strip()
            json_match = re.search(r'\{[\s\S]*\}', content)

            if json_match:
                result = json.loads(json_match.group())
                instances = []

                for inst in result.get("instances", []):
                    instances.append(HallucinationInstance(
                        hallucination_type=inst.get("type", "unknown"),
                        content=inst.get("content", ""),
                        severity=inst.get("severity", "medium"),
                        explanation=inst.get("explanation", "")
                    ))

                return instances

        except Exception as e:
            logger.error(f"LLM幻觉检测失败: {e}")

        return []

    def _generate_report(
        self,
        results: List[HallucinationResult]
    ) -> HallucinationReport:
        """生成幻觉检测报告"""
        total = len(results)
        with_hallucination = sum(1 for r in results if r.has_hallucination)
        total_hallucinations = sum(r.hallucination_count for r in results)

        # 按类型统计
        by_type: Dict[str, int] = {}
        by_severity: Dict[str, int] = {}

        for result in results:
            for instance in result.instances:
                by_type[instance.hallucination_type] = \
                    by_type.get(instance.hallucination_type, 0) + 1
                by_severity[instance.severity] = \
                    by_severity.get(instance.severity, 0) + 1

        return HallucinationReport(
            total_answers=total,
            hallucination_count=with_hallucination,
            hallucination_rate=with_hallucination / total if total > 0 else 0,
            avg_hallucination_per_answer=total_hallucinations / total if total > 0 else 0,
            by_type=by_type,
            by_severity=by_severity,
            results=results,
            timestamp=datetime.now().isoformat()
        )

    def compare_hallucination_rates(
        self,
        reports: Dict[str, HallucinationReport]
    ) -> Dict[str, Any]:
        """
        对比不同系统的幻觉率

        Args:
            reports: 各系统的幻觉检测报告

        Returns:
            对比摘要
        """
        summary = {
            "systems": {},
            "comparison": {}
        }

        for name, report in reports.items():
            summary["systems"][name] = {
                "hallucination_rate": f"{report.hallucination_rate * 100:.1f}%",
                "total_hallucinations": report.hallucination_count,
                "avg_per_answer": f"{report.avg_hallucination_per_answer:.2f}"
            }

        # 计算改进
        if "naive_rag" in reports and "graph_rag" in reports:
            naive_rate = reports["naive_rag"].hallucination_rate
            graph_rate = reports["graph_rag"].hallucination_rate

            if naive_rate > 0:
                reduction = (naive_rate - graph_rate) / naive_rate * 100
                summary["comparison"]["hallucination_reduction"] = f"-{reduction:.1f}%"

        return summary
