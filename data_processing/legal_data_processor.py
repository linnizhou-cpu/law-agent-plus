#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
法律案例数据预处理模块
作者: Anthony
日期: 2025-12-29
功能: 清洗、标准化法律案例JSON数据，为RAG和知识图谱构建做准备
"""

import json
import os
import re
import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field, asdict
from pathlib import Path

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class LegalProvision:
    """法条数据结构"""
    law_name: str  # 法律名称
    article: str  # 条款号
    paragraph: Optional[str] = None  # 款号
    item: Optional[str] = None  # 项号
    full_text: str = ""  # 完整引用文本


@dataclass
class ProcessedCase:
    """处理后的案例数据结构"""
    # 基本信息
    case_id: str
    title: str
    case_no: str  # 案号
    entry_no: str  # 入库编号
    case_type: str  # 指导性案例/参考案例/特色案事例

    # 分类信息
    case_category: str  # 案由分类(民事/刑事/行政等)
    case_cause: str  # 具体案由(继承纠纷/合同纠纷等)
    keywords: List[str] = field(default_factory=list)

    # 法院信息
    court_name: str = ""
    court_province: str = ""
    court_level: str = ""  # 法院级别
    trial_procedure: str = ""  # 审理程序(一审/二审等)
    judgment_date: str = ""

    # 核心内容(已清洗)
    case_facts: str = ""  # 基本案情
    judgment_reasoning: str = ""  # 裁判理由
    judgment_summary: str = ""  # 裁判要旨
    judgment_result: str = ""  # 裁判结果
    related_index: str = ""  # 关联索引

    # 提取的实体
    legal_provisions: List[Dict[str, Any]] = field(default_factory=list)  # 引用的法条
    parties: List[str] = field(default_factory=list)  # 当事人
    judges: List[str] = field(default_factory=list)  # 审判人员

    # 用于RAG的完整文档
    full_document: str = ""

    # 元数据
    source_file: str = ""
    process_time: str = ""


class LegalDataProcessor:
    """法律案例数据处理器"""

    # HTML标签清理模式
    HTML_PATTERNS = [
        (r'<br\s*/?>', '\n'),
        (r'<p[^>]*>', ''),
        (r'</p>', '\n'),
        (r'<em>', ''),
        (r'</em>', ''),
        (r'&nbsp;', ' '),
        (r'&lt;', '<'),
        (r'&gt;', '>'),
        (r'&amp;', '&'),
        (r'<[^>]+>', ''),  # 移除其他所有HTML标签
    ]

    # 法条提取正则模式
    PROVISION_PATTERNS = [
        # 《法律名称》第X条第X款第X项
        r'《([^》]+)》第([一二三四五六七八九十百千零\d]+)条(?:第([一二三四五六七八九十\d]+)款)?(?:第([一二三四五六七八九十\d]+)项)?',
        # 《法律名称》第X条
        r'《([^》]+)》[（(]([^）)]+)[）)]?第([一二三四五六七八九十百千零\d]+)条',
    ]

    # 案由分类映射
    CASE_CATEGORY_MAP = {
        "02": "民事",
        "01": "刑事",
        "03": "行政",
        "04": "国家赔偿",
        "05": "执行",
    }

    def __init__(self, input_dir: str, output_dir: str) -> None:
        """
        初始化处理器

        Args:
            input_dir: 原始JSON文件目录
            output_dir: 处理后文件输出目录
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 统计信息
        self.stats = {
            "total_files": 0,
            "processed_files": 0,
            "failed_files": 0,
            "total_provisions": 0,
            "total_parties": 0,
        }

    def clean_html(self, text: str) -> str:
        """
        清理HTML标签和特殊字符

        Args:
            text: 包含HTML的原始文本

        Returns:
            清洗后的纯文本
        """
        if not text:
            return ""

        result = text
        for pattern, replacement in self.HTML_PATTERNS:
            result = re.sub(pattern, replacement, result)

        # 清理多余空白
        result = re.sub(r'\n\s*\n', '\n\n', result)
        result = re.sub(r'[ \t]+', ' ', result)
        result = result.strip()

        # 清理中文全角空格
        result = result.replace('\u3000', ' ')
        result = re.sub(r'^\s+', '', result, flags=re.MULTILINE)

        return result

    def extract_legal_provisions(self, text: str) -> List[LegalProvision]:
        """
        从文本中提取法条引用

        Args:
            text: 包含法条引用的文本

        Returns:
            提取的法条列表
        """
        provisions = []
        seen = set()

        for pattern in self.PROVISION_PATTERNS:
            matches = re.finditer(pattern, text)
            for match in matches:
                groups = match.groups()
                law_name = groups[0] if groups[0] else ""
                article = groups[1] if len(groups) > 1 and groups[1] else ""
                paragraph = groups[2] if len(groups) > 2 and groups[2] else None
                item = groups[3] if len(groups) > 3 and groups[3] else None

                # 去重
                key = f"{law_name}_{article}_{paragraph}_{item}"
                if key not in seen:
                    seen.add(key)
                    provisions.append(LegalProvision(
                        law_name=law_name,
                        article=article,
                        paragraph=paragraph,
                        item=item,
                        full_text=match.group(0)
                    ))

        return provisions

    def extract_parties(self, title: str, case_facts: str) -> List[str]:
        """
        从案例标题和案情中提取当事人

        Args:
            title: 案例标题
            case_facts: 基本案情

        Returns:
            当事人列表
        """
        parties = []

        # 从标题提取: "某某诉某某...纠纷案"
        title_pattern = r'([^诉]+)诉([^、]+(?:、[^、]+)*?)(?:纠纷|案)'
        match = re.search(title_pattern, title)
        if match:
            plaintiff = match.group(1).strip()
            defendants = match.group(2).strip()

            parties.append(plaintiff)
            for d in defendants.split('、'):
                parties.append(d.strip())

        # 从案情中提取原告/被告
        fact_patterns = [
            r'原告[：:]?\s*([^\s，。,]+)',
            r'被告[：:]?\s*([^\s，。,]+)',
            r'上诉人[：:]?\s*([^\s，。,]+)',
            r'被上诉人[：:]?\s*([^\s，。,]+)',
            r'申请人[：:]?\s*([^\s，。,]+)',
            r'被申请人[：:]?\s*([^\s，。,]+)',
        ]

        for pattern in fact_patterns:
            matches = re.findall(pattern, case_facts)
            parties.extend(matches)

        # 去重并过滤
        unique_parties = list(dict.fromkeys(parties))
        # 过滤过短或无效的
        unique_parties = [p for p in unique_parties if len(p) >= 2 and not p.startswith('（')]

        return unique_parties

    def parse_case_info(self, infos: str) -> Dict[str, str]:
        """
        解析案例信息字符串

        Args:
            infos: 如 "2024-07-2-476-003 / 民事 / 继承纠纷 / 内蒙古自治区乌海市中级人民法院 / 2023.11.20 / （2023）内03民终1037号 / 二审"

        Returns:
            解析后的字典
        """
        result = {
            "entry_no": "",
            "case_category": "",
            "case_cause": "",
            "court_name": "",
            "judgment_date": "",
            "case_no": "",
            "trial_procedure": "",
        }

        if not infos:
            return result

        parts = [p.strip() for p in infos.split('/')]

        if len(parts) >= 1:
            result["entry_no"] = parts[0]
        if len(parts) >= 2:
            result["case_category"] = parts[1]
        if len(parts) >= 3:
            result["case_cause"] = parts[2]
        if len(parts) >= 4:
            result["court_name"] = parts[3]
        if len(parts) >= 5:
            result["judgment_date"] = parts[4]
        if len(parts) >= 6:
            result["case_no"] = parts[5]
        if len(parts) >= 7:
            result["trial_procedure"] = parts[6]

        return result

    def build_full_document(self, case: ProcessedCase) -> str:
        """
        构建用于RAG检索的完整文档

        Args:
            case: 处理后的案例对象

        Returns:
            格式化的完整文档
        """
        sections = []

        # 标题和基本信息
        sections.append(f"# {case.title}")
        sections.append("")
        sections.append(f"**案号**: {case.case_no}")
        sections.append(f"**入库编号**: {case.entry_no}")
        sections.append(f"**案例类型**: {case.case_type}")
        sections.append(f"**案由**: {case.case_category} - {case.case_cause}")
        sections.append(f"**审理法院**: {case.court_name}")
        sections.append(f"**裁判日期**: {case.judgment_date}")
        sections.append(f"**审理程序**: {case.trial_procedure}")

        if case.keywords:
            sections.append(f"**关键词**: {', '.join(case.keywords)}")

        sections.append("")

        # 裁判要旨
        if case.judgment_summary:
            sections.append("## 裁判要旨")
            sections.append(case.judgment_summary)
            sections.append("")

        # 基本案情
        if case.case_facts:
            sections.append("## 基本案情")
            sections.append(case.case_facts)
            sections.append("")

        # 裁判理由
        if case.judgment_reasoning:
            sections.append("## 裁判理由")
            sections.append(case.judgment_reasoning)
            sections.append("")

        # 裁判结果
        if case.judgment_result:
            sections.append("## 裁判结果")
            sections.append(case.judgment_result)
            sections.append("")

        # 关联法条
        if case.legal_provisions:
            sections.append("## 引用法条")
            for prov in case.legal_provisions:
                if isinstance(prov, dict):
                    sections.append(f"- {prov.get('full_text', '')}")
                else:
                    sections.append(f"- {prov.full_text}")
            sections.append("")

        return '\n'.join(sections)

    def process_single_file(self, file_path: Path) -> Optional[ProcessedCase]:
        """
        处理单个JSON文件

        Args:
            file_path: JSON文件路径

        Returns:
            处理后的案例对象，失败返回None
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            basic_info = data.get('basic_info', {})
            content = data.get('content', {})

            # 解析基本信息
            parsed_info = self.parse_case_info(basic_info.get('infos', ''))

            # 清洗内容字段
            case_facts = self.clean_html(content.get('cpws_al_jbaq', ''))
            judgment_reasoning = self.clean_html(content.get('cpws_al_cply', ''))
            judgment_summary = self.clean_html(content.get('cpws_al_cpyz', ''))
            judgment_result = self.clean_html(content.get('cpws_al_cpjg', ''))
            related_index = self.clean_html(content.get('cpws_al_glsy', ''))

            # 提取法条
            all_text = f"{judgment_reasoning} {judgment_summary} {related_index}"
            provisions = self.extract_legal_provisions(all_text)

            # 提取当事人
            parties = self.extract_parties(
                basic_info.get('title', ''),
                case_facts
            )

            # 构建处理后的案例
            processed = ProcessedCase(
                case_id=content.get('cpws_al_id', ''),
                title=basic_info.get('title', ''),
                case_no=content.get('cpws_al_ajzh', '') or parsed_info.get('case_no', ''),
                entry_no=content.get('cpws_al_no', '') or parsed_info.get('entry_no', ''),
                case_type=basic_info.get('case_type', ''),
                case_category=parsed_info.get('case_category', ''),
                case_cause=parsed_info.get('case_cause', ''),
                keywords=content.get('cpws_al_keyword', []),
                court_name=parsed_info.get('court_name', ''),
                court_province=content.get('cpws_al_slfy_sf_name', ''),
                court_level=content.get('cpws_al_fyjb_name', ''),
                trial_procedure=parsed_info.get('trial_procedure', ''),
                judgment_date=content.get('cpws_al_zs_date', '') or parsed_info.get('judgment_date', ''),
                case_facts=case_facts,
                judgment_reasoning=judgment_reasoning,
                judgment_summary=judgment_summary,
                judgment_result=judgment_result,
                related_index=related_index,
                legal_provisions=[asdict(p) for p in provisions],
                parties=parties,
                source_file=file_path.name,
            )

            # 构建完整文档
            processed.full_document = self.build_full_document(processed)

            # 更新统计
            self.stats["total_provisions"] += len(provisions)
            self.stats["total_parties"] += len(parties)

            return processed

        except json.JSONDecodeError as e:
            logger.error(f"JSON解析失败 {file_path}: {e}")
            return None
        except KeyError as e:
            logger.error(f"缺少必要字段 {file_path}: {e}")
            return None
        except Exception as e:
            logger.error(f"处理文件失败 {file_path}: {e}")
            return None

    def process_all(self) -> List[ProcessedCase]:
        """
        处理所有JSON文件

        Returns:
            处理后的案例列表
        """
        json_files = list(self.input_dir.glob('*.json'))
        self.stats["total_files"] = len(json_files)

        logger.info(f"发现 {len(json_files)} 个JSON文件待处理")

        processed_cases = []

        for file_path in json_files:
            # 跳过说明文件
            if file_path.name == '字段说明.txt':
                continue

            logger.info(f"处理: {file_path.name}")
            result = self.process_single_file(file_path)

            if result:
                processed_cases.append(result)
                self.stats["processed_files"] += 1
            else:
                self.stats["failed_files"] += 1

        logger.info(f"处理完成: 成功 {self.stats['processed_files']}, "
                    f"失败 {self.stats['failed_files']}")

        return processed_cases

    def save_processed_data(self, cases: List[ProcessedCase]) -> Tuple[str, str]:
        """
        保存处理后的数据

        Args:
            cases: 处理后的案例列表

        Returns:
            (JSON文件路径, Markdown文档目录路径)
        """
        # 保存为JSON(用于图谱构建)
        json_output = self.output_dir / "processed_cases.json"
        cases_dict = [asdict(c) for c in cases]

        with open(json_output, 'w', encoding='utf-8') as f:
            json.dump(cases_dict, f, ensure_ascii=False, indent=2)

        logger.info(f"已保存处理后的JSON: {json_output}")

        # 保存为单独的Markdown文件(用于RAG)
        md_dir = self.output_dir / "markdown_docs"
        md_dir.mkdir(exist_ok=True)

        for case in cases:
            # 使用安全的文件名
            safe_name = re.sub(r'[<>:"/\\|?*]', '_', case.title)[:50]
            md_file = md_dir / f"{safe_name}.md"

            with open(md_file, 'w', encoding='utf-8') as f:
                f.write(case.full_document)

        logger.info(f"已保存 {len(cases)} 个Markdown文档到: {md_dir}")

        # 保存统计信息
        stats_file = self.output_dir / "processing_stats.json"
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(self.stats, f, ensure_ascii=False, indent=2)

        return str(json_output), str(md_dir)

    def generate_graph_data(self, cases: List[ProcessedCase]) -> Dict[str, Any]:
        """
        生成用于知识图谱的结构化数据

        Args:
            cases: 处理后的案例列表

        Returns:
            图谱数据字典，包含节点和关系
        """
        nodes = {
            "cases": [],
            "provisions": [],
            "courts": [],
            "case_types": [],
        }
        relationships = []

        # 用于去重
        seen_provisions = {}
        seen_courts = set()
        seen_case_types = set()

        for case in cases:
            # 案例节点
            case_node = {
                "id": case.case_id or case.entry_no,
                "title": case.title,
                "case_no": case.case_no,
                "entry_no": case.entry_no,
                "case_type": case.case_type,
                "case_category": case.case_category,
                "case_cause": case.case_cause,
                "keywords": case.keywords,
                "judgment_date": case.judgment_date,
                "summary": case.judgment_summary[:500] if case.judgment_summary else "",
            }
            nodes["cases"].append(case_node)

            # 法院节点
            if case.court_name and case.court_name not in seen_courts:
                seen_courts.add(case.court_name)
                nodes["courts"].append({
                    "name": case.court_name,
                    "province": case.court_province,
                    "level": case.court_level,
                })

            # 案例-法院关系
            if case.court_name:
                relationships.append({
                    "source": case.case_id or case.entry_no,
                    "target": case.court_name,
                    "type": "HEARD_BY",
                    "properties": {"procedure": case.trial_procedure}
                })

            # 案由节点
            case_type_key = f"{case.case_category}_{case.case_cause}"
            if case_type_key not in seen_case_types:
                seen_case_types.add(case_type_key)
                nodes["case_types"].append({
                    "category": case.case_category,
                    "cause": case.case_cause,
                })

            # 案例-案由关系
            relationships.append({
                "source": case.case_id or case.entry_no,
                "target": case_type_key,
                "type": "BELONGS_TO_CAUSE",
            })

            # 法条节点和关系
            for prov in case.legal_provisions:
                prov_key = f"{prov['law_name']}_{prov['article']}"
                if prov_key not in seen_provisions:
                    seen_provisions[prov_key] = {
                        "law_name": prov['law_name'],
                        "article": prov['article'],
                        "paragraph": prov.get('paragraph'),
                        "item": prov.get('item'),
                    }
                    nodes["provisions"].append(seen_provisions[prov_key])

                relationships.append({
                    "source": case.case_id or case.entry_no,
                    "target": prov_key,
                    "type": "CITES_PROVISION",
                })

        graph_data = {
            "nodes": nodes,
            "relationships": relationships,
            "stats": {
                "total_cases": len(nodes["cases"]),
                "total_provisions": len(nodes["provisions"]),
                "total_courts": len(nodes["courts"]),
                "total_case_types": len(nodes["case_types"]),
                "total_relationships": len(relationships),
            }
        }

        # 保存图谱数据
        graph_file = self.output_dir / "graph_data.json"
        with open(graph_file, 'w', encoding='utf-8') as f:
            json.dump(graph_data, f, ensure_ascii=False, indent=2)

        logger.info(f"已生成图谱数据: {graph_file}")
        logger.info(f"统计: {graph_data['stats']}")

        return graph_data


def main() -> None:
    """主函数"""
    # 配置路径
    input_dir = "/Users/anthony/Desktop/my/Cook_RAG/legal-data/court_cases"
    output_dir = "/Users/anthony/Desktop/my/Cook_RAG/legal-rag-project/data/processed"

    # 创建处理器
    processor = LegalDataProcessor(input_dir, output_dir)

    # 处理所有文件
    cases = processor.process_all()

    if cases:
        # 保存处理后的数据
        json_path, md_path = processor.save_processed_data(cases)

        # 生成图谱数据
        graph_data = processor.generate_graph_data(cases)

        print("\n" + "=" * 50)
        print("数据处理完成！")
        print("=" * 50)
        print(f"处理后的JSON: {json_path}")
        print(f"Markdown文档: {md_path}")
        print(f"图谱数据: {processor.output_dir / 'graph_data.json'}")
        print(f"\n统计信息:")
        print(f"  - 处理案例数: {processor.stats['processed_files']}")
        print(f"  - 提取法条数: {processor.stats['total_provisions']}")
        print(f"  - 提取当事人: {processor.stats['total_parties']}")
    else:
        print("没有成功处理的案例")


if __name__ == "__main__":
    main()
