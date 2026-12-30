#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
民法典DOCX转Markdown转换器
作者: Anthony
日期: 2025-12-29
功能: 将民法典docx文件转换为结构化的Markdown文件
"""

import re
import json
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, asdict

from docx import Document

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class Article:
    """法条数据结构"""
    number: int  # 条款号
    content: str  # 条款内容
    book: str = ""  # 所属编
    chapter: str = ""  # 所属章
    section: str = ""  # 所属节
    sub_book: str = ""  # 所属分编


class CivilCodeConverter:
    """民法典DOCX到Markdown转换器"""
    
    # 结构识别正则模式
    PATTERNS = {
        'book': re.compile(r'^第([一二三四五六七])编\s*(.+)$'),  # 第X编
        'sub_book': re.compile(r'^第([一二三四五])分编\s*(.+)$'),  # 第X分编
        'chapter': re.compile(r'^第([一二三四五六七八九十百]+)章\s*(.+)$'),  # 第X章
        'section': re.compile(r'^第([一二三四五六七八九十]+)节\s*(.+)$'),  # 第X节
        'article': re.compile(r'^第([一二三四五六七八九十百千零]+)条\s*(.*)$'),  # 第X条
        'appendix': re.compile(r'^附\s*则$'),  # 附则
    }
    
    # 中文数字转阿拉伯数字映射
    CN_NUM_MAP = {
        '零': 0, '一': 1, '二': 2, '三': 3, '四': 4,
        '五': 5, '六': 6, '七': 7, '八': 8, '九': 9,
        '十': 10, '百': 100, '千': 1000
    }
    
    def __init__(self, docx_path: str, output_dir: str) -> None:
        """
        初始化转换器
        
        Args:
            docx_path: 民法典docx文件路径
            output_dir: 输出目录
        """
        self.docx_path = Path(docx_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 解析状态
        self.current_book = ""
        self.current_sub_book = ""
        self.current_chapter = ""
        self.current_section = ""
        
        # 存储结果
        self.articles: List[Article] = []
        self.structure: Dict = {
            'title': '中华人民共和国民法典',
            'date': '2020年5月28日',
            'books': []
        }
    
    def cn_to_arabic(self, cn_num: str) -> int:
        """
        中文数字转阿拉伯数字
        
        Args:
            cn_num: 中文数字字符串
            
        Returns:
            阿拉伯数字
        """
        if not cn_num:
            return 0
            
        result = 0
        temp = 0
        
        for char in cn_num:
            if char in self.CN_NUM_MAP:
                num = self.CN_NUM_MAP[char]
                if num == 10:
                    if temp == 0:
                        temp = 1
                    result += temp * 10
                    temp = 0
                elif num == 100:
                    result += temp * 100
                    temp = 0
                elif num == 1000:
                    result += temp * 1000
                    temp = 0
                else:
                    temp = num
        
        result += temp
        return result if result > 0 else 0
    
    def parse_document(self) -> None:
        """解析docx文档"""
        logger.info(f"开始解析文档: {self.docx_path}")
        
        doc = Document(self.docx_path)
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        
        # 跳过目录，找到正文开始位置
        content_start = 0
        for i, text in enumerate(paragraphs):
            if text == '第一编　总　　则' or text == '第一编　总则':
                # 继续找到第一个条款
                for j in range(i, len(paragraphs)):
                    if self.PATTERNS['article'].match(paragraphs[j].replace('　', ' ').strip()):
                        content_start = i
                        break
                break
        
        logger.info(f"正文开始位置: {content_start}")
        
        # 解析正文
        current_article_text = ""
        
        for i, text in enumerate(paragraphs[content_start:]):
            # 清理全角空格
            text = text.replace('　', ' ').strip()
            
            if not text:
                continue
            
            # 检查是否是编
            match = self.PATTERNS['book'].match(text)
            if match:
                self.current_book = f"第{match.group(1)}编 {match.group(2).strip()}"
                self.current_sub_book = ""
                self.current_chapter = ""
                self.current_section = ""
                continue
            
            # 检查是否是附则
            if self.PATTERNS['appendix'].match(text):
                self.current_book = "附则"
                self.current_sub_book = ""
                self.current_chapter = ""
                self.current_section = ""
                continue
            
            # 检查是否是分编
            match = self.PATTERNS['sub_book'].match(text)
            if match:
                self.current_sub_book = f"第{match.group(1)}分编 {match.group(2).strip()}"
                self.current_chapter = ""
                self.current_section = ""
                continue
            
            # 检查是否是章
            match = self.PATTERNS['chapter'].match(text)
            if match:
                self.current_chapter = f"第{match.group(1)}章 {match.group(2).strip()}"
                self.current_section = ""
                continue
            
            # 检查是否是节
            match = self.PATTERNS['section'].match(text)
            if match:
                self.current_section = f"第{match.group(1)}节 {match.group(2).strip()}"
                continue
            
            # 检查是否是条款
            match = self.PATTERNS['article'].match(text)
            if match:
                # 保存前一条款
                if current_article_text:
                    self._save_article(current_article_text)
                
                cn_num = match.group(1)
                content = match.group(2).strip()
                article_num = self.cn_to_arabic(cn_num)
                current_article_text = f"第{article_num}条 {content}"
            else:
                # 继续追加内容到当前条款
                if current_article_text:
                    current_article_text += " " + text
        
        # 保存最后一条
        if current_article_text:
            self._save_article(current_article_text)
        
        logger.info(f"共解析 {len(self.articles)} 条法条")
    
    def _save_article(self, text: str) -> None:
        """保存一条法条"""
        match = re.match(r'^第(\d+)条\s+(.+)$', text)
        if match:
            article = Article(
                number=int(match.group(1)),
                content=match.group(2).strip(),
                book=self.current_book,
                sub_book=self.current_sub_book,
                chapter=self.current_chapter,
                section=self.current_section
            )
            self.articles.append(article)
    
    def generate_full_markdown(self) -> str:
        """生成完整的Markdown文档"""
        lines = []
        lines.append("# 中华人民共和国民法典")
        lines.append("")
        lines.append("（2020年5月28日第十三届全国人民代表大会第三次会议通过）")
        lines.append("")
        lines.append("---")
        lines.append("")
        
        current_book = ""
        current_sub_book = ""
        current_chapter = ""
        current_section = ""
        
        for article in self.articles:
            # 添加编标题
            if article.book != current_book:
                current_book = article.book
                lines.append(f"## {current_book}")
                lines.append("")
                current_sub_book = ""
                current_chapter = ""
                current_section = ""
            
            # 添加分编标题
            if article.sub_book and article.sub_book != current_sub_book:
                current_sub_book = article.sub_book
                lines.append(f"### {current_sub_book}")
                lines.append("")
                current_chapter = ""
                current_section = ""
            
            # 添加章标题
            if article.chapter != current_chapter:
                current_chapter = article.chapter
                if current_sub_book:
                    lines.append(f"#### {current_chapter}")
                else:
                    lines.append(f"### {current_chapter}")
                lines.append("")
                current_section = ""
            
            # 添加节标题
            if article.section and article.section != current_section:
                current_section = article.section
                if current_sub_book:
                    lines.append(f"##### {current_section}")
                else:
                    lines.append(f"#### {current_section}")
                lines.append("")
            
            # 添加条款内容
            lines.append(f"**第{article.number}条** {article.content}")
            lines.append("")
        
        return '\n'.join(lines)
    
    def generate_articles_by_book(self) -> Dict[str, str]:
        """按编生成分割的Markdown文件"""
        books = {}
        
        for article in self.articles:
            book_name = article.book or "附则"
            if book_name not in books:
                books[book_name] = []
            books[book_name].append(article)
        
        result = {}
        for book_name, articles in books.items():
            lines = []
            lines.append(f"# 中华人民共和国民法典 - {book_name}")
            lines.append("")
            
            current_sub_book = ""
            current_chapter = ""
            current_section = ""
            
            for article in articles:
                # 添加分编标题
                if article.sub_book and article.sub_book != current_sub_book:
                    current_sub_book = article.sub_book
                    lines.append(f"## {current_sub_book}")
                    lines.append("")
                    current_chapter = ""
                    current_section = ""
                
                # 添加章标题
                if article.chapter != current_chapter:
                    current_chapter = article.chapter
                    if current_sub_book:
                        lines.append(f"### {current_chapter}")
                    else:
                        lines.append(f"## {current_chapter}")
                    lines.append("")
                    current_section = ""
                
                # 添加节标题
                if article.section and article.section != current_section:
                    current_section = article.section
                    if current_sub_book:
                        lines.append(f"#### {current_section}")
                    else:
                        lines.append(f"### {current_section}")
                    lines.append("")
                
                # 添加条款
                lines.append(f"**第{article.number}条** {article.content}")
                lines.append("")
            
            result[book_name] = '\n'.join(lines)
        
        return result
    
    def generate_articles_json(self) -> List[Dict]:
        """生成JSON格式的法条数据"""
        return [asdict(article) for article in self.articles]
    
    def save_all(self) -> Tuple[str, str, str]:
        """
        保存所有输出文件
        
        Returns:
            (完整md路径, 分编目录路径, json路径)
        """
        # 1. 保存完整Markdown
        full_md_path = self.output_dir / "民法典_完整版.md"
        full_md = self.generate_full_markdown()
        with open(full_md_path, 'w', encoding='utf-8') as f:
            f.write(full_md)
        logger.info(f"已保存完整Markdown: {full_md_path}")
        
        # 2. 保存分编Markdown
        books_dir = self.output_dir / "民法典_分编"
        books_dir.mkdir(exist_ok=True)
        books_md = self.generate_articles_by_book()
        for book_name, content in books_md.items():
            # 清理文件名
            safe_name = book_name.replace(' ', '_').replace('　', '_')
            book_path = books_dir / f"{safe_name}.md"
            with open(book_path, 'w', encoding='utf-8') as f:
                f.write(content)
        logger.info(f"已保存 {len(books_md)} 个分编Markdown到: {books_dir}")
        
        # 3. 保存JSON（用于RAG和图谱）
        json_path = self.output_dir / "民法典_法条.json"
        articles_json = self.generate_articles_json()
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump({
                'title': '中华人民共和国民法典',
                'date': '2020年5月28日',
                'total_articles': len(articles_json),
                'articles': articles_json
            }, f, ensure_ascii=False, indent=2)
        logger.info(f"已保存JSON: {json_path}")
        
        # 4. 保存统计信息
        stats = {
            'total_articles': len(self.articles),
            'books': {}
        }
        for article in self.articles:
            book = article.book or "附则"
            if book not in stats['books']:
                stats['books'][book] = {'count': 0, 'start': article.number, 'end': article.number}
            stats['books'][book]['count'] += 1
            stats['books'][book]['end'] = article.number
        
        stats_path = self.output_dir / "民法典_统计.json"
        with open(stats_path, 'w', encoding='utf-8') as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        
        return str(full_md_path), str(books_dir), str(json_path)


def main() -> None:
    """主函数"""
    docx_path = "/Users/anthony/Desktop/my/Cook_RAG/legal-data/中华人民共和国民法典_20200528.docx"
    output_dir = "/Users/anthony/Desktop/my/Cook_RAG/legal-rag-project/data/laws"
    
    converter = CivilCodeConverter(docx_path, output_dir)
    converter.parse_document()
    
    full_md, books_dir, json_path = converter.save_all()
    
    print("\n" + "=" * 60)
    print("民法典转换完成！")
    print("=" * 60)
    print(f"完整版Markdown: {full_md}")
    print(f"分编Markdown目录: {books_dir}")
    print(f"法条JSON: {json_path}")
    print(f"\n共转换 {len(converter.articles)} 条法条")
    
    # 输出各编统计
    print("\n各编统计:")
    print("-" * 40)
    books_count = {}
    for article in converter.articles:
        book = article.book or "附则"
        if book not in books_count:
            books_count[book] = 0
        books_count[book] += 1
    
    for book, count in books_count.items():
        print(f"  {book}: {count}条")


if __name__ == "__main__":
    main()
