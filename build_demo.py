"""Rebuild a standalone, read-only replay from the three built-in fixtures."""
import json
import os
import re

from law_workbench import PAGE, CaseInput, analyze


def build():
    if any(os.getenv("LAW_" + k) for k in ("STATUTES", "LOCAL_MODEL", "ENCODER", "RERANKER")):
        raise RuntimeError("公开回放只允许使用内置目录与规则模式")
    html = PAGE.read_text(encoding="utf-8")
    raw = html.split("const samples = ", 1)[1].split("];", 1)[0] + "]"
    samples = json.loads(re.sub(r"([,{])([a-z_]+):", r'\1"\2":', raw))
    rows = []
    for i, sample in enumerate(samples):
        sample.pop("label")
        row = list(analyze(CaseInput(**sample)))[-1]["result"]
        row["case_id"] = f"example-{i+1}"
        rows.append(row)
    content = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    html = html.replace("const replay = null;", "const replay = " + content + ";")
    (PAGE.parents[1] / "demo.html").write_text(html, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    build()