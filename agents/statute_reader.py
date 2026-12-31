"""Load user-supplied UTF-8 acts, split by headings, retain paragraph locations."""
import json
from functools import lru_cache
from dataclasses import replace
from datetime import date
from pathlib import Path
import re

from agents.statute_catalog import CATALOG, Provision


def article_number(raw):
    if re.fullmatch(r"[1-9][0-9]{0,5}", raw):
        return int(raw)
    return chinese_labels().get(raw)


@lru_cache(maxsize=1)
def chinese_labels():
    labels = {}
    digits = "零一二三四五六七八九"
    units = ("千", "百", "十", "")
    for number in range(1, 10000):
        # Canonical Chinese article numbering, excluding suffixes such as 条之一.
        parts = ""
        for d, unit in zip(f"{number:04}", units):
            if d != "0":
                parts += digits[int(d)] + unit
            elif parts and not parts.endswith("零"):
                parts += "零"
        label = parts.rstrip("零")
        if label.startswith("一十"):
            label = label[1:]
        labels[label] = number
    return labels


def read_act(text, law, start, end, url):
    if not url.startswith("https://") or not law.strip():
        raise ValueError("请提供法名和 HTTPS 来源")
    if date.fromisoformat(start) >= date.fromisoformat(end or "9999-12-31"):
        raise ValueError("效力区间无效")
    path, items, current = {}, [], None
    for raw in text.splitlines():
        line = raw.strip().lstrip("#").strip()
        if not line:
            continue
        m = re.match(r"^第([零一二三四五六七八九十百千0-9]+)(编|章|节|条)(.*)", line)
        if m and m[2] != "条":
            level = "编章节".index(m[2])
            path = {k: v for k, v in path.items() if k < level}
            path[level] = line
            current = None
        elif m:
            n = article_number(m[1])
            if not n or m[3].lstrip().startswith("之"):
                raise ValueError("暂不支持附加条号或非标准条号，请核对文本")
            current = (n, tuple(path.values()), [])
            items.append(current)
            if m[3].strip():
                current[2].append(m[3].strip())
        elif current:
            current[2].append(line)
    if not items or any(not paragraphs for _, _, paragraphs in items):
        raise ValueError("缺少条文正文，请去掉目录并核对换行")
    return [Provision(law, n, start, end, url, "\n".join(paragraphs),
                      kind="original", headings=headings)
            for n, headings, paragraphs in items]


def load_catalog(manifest):
    if not manifest:
        return CATALOG
    path = Path(manifest)
    acts = json.loads(path.read_text(encoding="utf-8-sig"))
    custom = []
    for act in acts:
        text = (path.parent / act["file"]).read_text(encoding="utf-8-sig")
        custom.extend(read_act(text, act["law"], act["start"], act.get("end", ""), act["url"]))
    links = {p.title: p.related for p in CATALOG}
    titles = {p.title for p in custom}
    return [p for p in CATALOG if p.title not in titles] + [
        replace(p, related=links.get(p.title, ())) for p in custom]
