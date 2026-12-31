"""Local-only case workbench. No case storage on the server."""
import json
import os
import re
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from starlette.middleware.trustedhost import TrustedHostMiddleware

from agents.hearing import hearing
from agents.hybrid_statutes import HybridStatutes, load_local_models
from agents.statute_reader import load_catalog
from workflows.agentic_case_graph import AgenticCaseGraph

app = FastAPI(title="Law Agent Plus", version="2.0")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
PAGE = Path(__file__).parent / "frontend" / "workbench.html"
STAGES = {"case_builder": "整理案情", "case_planner": "规划任务", "tool_executor": "检索与分析",
          "citation_verifier": "核验引用", "case_verifier": "评估风险"}
MODELS = lru_cache(maxsize=1)(load_local_models)
Short = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]


class Reference(BaseModel):
    title: Short
    quote: str = Field(default="", max_length=600)


class CaseInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_description: Annotated[str, StringConstraints(strip_whitespace=True, min_length=4, max_length=5000)]
    case_type: Literal["合同纠纷", "劳动争议", "工伤", "其他"]
    as_of: date
    evidence: list[Short] = Field(default_factory=list, max_length=30)
    references: list[Reference] = Field(default_factory=list, max_length=10)


def clean(s):
    s = re.sub(r"(?<!\d)(?:\d{17}[\dxX]|1[3-9]\d{9})(?!\d)|[\w.+-]+@[\w.-]+\.\w+", "〔已隐藏〕", s)
    return " ".join(s.split())


def grade(state):
    report = state["citation_report"]
    gaps = state["evidence_gaps"]["gaps"]
    reasons = []
    if not state["claims"]:
        reasons.append("未命中请求权模板，需人工梳理诉求")
    if report["unverified_citations"] or report["unsupported_claims"]:
        reasons.append("存在未匹配的依据或引文")
    if state["legal_research_summary"]["history"]:
        reasons.append("存在历史版本线索，需核对过渡规则")
    if any(g["severity"] == "high" for g in gaps):
        reasons.append("部分要件缺少事实或证据线索")
    priority = "优先复核" if reasons else "常规复核"
    if state["case_verification"]["missing_tasks"]:
        reasons.append("计算条件不足，已暂停相应任务")
    if any(r["verified"] and not r["quote_checked"] for r in report["items"]):
        reasons.append("条号匹配仍需核对条文和适用条件")
    return {"priority": priority, "reasons": reasons or ["请逐项核对事实与依据"], "status": "待复核"}


def draft(result):
    lines = ["# " + result["input"]["case_type"] + " · 案件研判草稿", "",
             "内部教学推演，待人工复核。仅记录当事人陈述和材料名称，未审阅证据原件。",
             "", "## 一、案情陈述", *["- " + s for s in result["facts"]],
             "", "## 二、请求与举证"]
    for c in result["claims"]:
        lines.append("### " + c["claim_type"])
        for el in c["elements"]:
            materials = "、".join(el["materials"])
            lines.append("- " + el["name"] + (" ｜材料线索 " + materials if materials else " ｜待补证"))
    if not result["claims"]:
        lines.append("本次未识别请求权，请人工梳理。")
    lines.extend(["", "## 三、引用核查", "筛选日期 " + result["input"]["as_of"]])
    for r in result["citations"]["items"]:
        lines.append("- " + r["citation"] + " ｜" + r["message"])
    for row in result["research"]["history"]:
        lines.append("- 历史线索 " + row["related"] + "，须另核过渡规则。")
    for doc in result["research"]["documents"]:
        if doc["metadata"]["title"] in result["research"]["requested"]:
            lines.append("- " + doc["metadata"]["title"] + " " + doc["metadata"]["source"])
    lines.extend(["", "## 四、待核事项", *["- " + q for q in result["review"]["reasons"] + result["questions"]]])
    return "\n".join(lines)


def analyze(data):
    payload = data.model_dump(mode="json")
    payload["case_description"] = clean(data.case_description)
    payload["evidence"] = list(dict.fromkeys(clean(s) for s in data.evidence))
    payload["references"] = [{"title": clean(r.title), "quote": clean(r.quote)} for r in data.references]
    facts = [clean(s) for s in re.split(r"[。！？；\n]+", data.case_description) if s.strip()]
    yield {"stage": "规范输入", "count": len(facts)}
    encoder, reranker = MODELS(os.getenv("LAW_ENCODER", ""), os.getenv("LAW_RERANKER", ""))
    service = HybridStatutes(payload["as_of"], load_catalog(os.getenv("LAW_STATUTES")), encoder, reranker)
    graph = AgenticCaseGraph(legal_research_agent=service)
    state = {**payload, "query": payload["case_description"], "case_id": uuid4().hex,
             "case_elements": {"key_events": facts, "evidence": payload["evidence"]},
             "agent_outputs": [], "completed_tasks": [], "task_results": {}}
    for chunk in graph.app.stream(state, stream_mode="updates"):
        for node, update in chunk.items():
            state.update(update)
            yield {"stage": STAGES[node], "node": node}
    review = grade(state)
    exhibits = state["case_file"]["evidence_items"]
    lookup = {e["evidence_id"]: e["name"] for e in exhibits}
    claims = [{"claim_type": c["claim_type"], "elements": [
        {"name": el["name"], "materials": [lookup[i] for i in el["supporting_evidence"] if i in lookup],
         "need": el["missing_evidence"], "status": el["status"]} for el in c["elements"]]}
              for c in state["claims"]]
    turns = []
    for turn in hearing(state["claims"], exhibits):
        turns.append(turn)
        yield {"stage": "模拟庭辩", "turn": turn}
    result = {"schema": 1, "case_id": state["case_id"], "input": payload, "facts": facts,
              "claims": claims, "gaps": state["evidence_gaps"]["gaps"], "tasks": state["case_plan"],
              "citations": state["citation_report"], "research": state["legal_research_summary"],
              "review": review, "questions": state["clarification_questions"], "turns": turns}
    result["draft"] = draft(result)
    yield {"stage": "人工复核", "result": result}


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE.read_text(encoding="utf-8")


@app.post("/api/analyze")
def stream(data: CaseInput):
    def events():
        try:
            for event in analyze(data):
                yield "data: " + json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n\n"
        except Exception:
            # Don't echo exception strings, local file paths or submitted case text.
            yield 'data: {"error":"研判失败，请检查本地模型、法规版本区间与文件格式。"}\n\n'
    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
