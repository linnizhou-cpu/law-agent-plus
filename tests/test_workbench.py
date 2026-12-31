import json
import pytest
from fastapi.testclient import TestClient

from agents.citation_verifier_agent import CitationVerifierAgent, citation_key, in_force
from agents.hearing import role_view
from agents.hybrid_statutes import HybridStatutes
from agents.statute_reader import read_act
from agents.statute_catalog import Provision
from law_workbench import app, CaseInput, analyze
from workflows.agentic_case_graph import AgenticCaseGraph


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    for k in ("LAW_LOCAL_MODEL", "LAW_STATUTES", "LAW_ENCODER", "LAW_RERANKER"):
        monkeypatch.delenv(k, raising=False)


def run_case(**updates):
    inputs = {"case_description": "公司装修逾期停工，已付8万元，希望解除合同并赔偿损失。",
              "case_type": "合同纠纷", "as_of": "2025-01-01", "evidence": ["转账记录", "装修合同"]}
    return list(analyze(CaseInput(**{**inputs, **updates})))[-1]["result"]


def verify(docs, title="民法典第577条", quote=""):
    state = {"legal_research_summary": {"mode": "retrieval", "documents": docs, "legal_basis": [title]},
             "references": [{"title": title, "quote": quote}], "as_of": "2025-02-01"}
    return CitationVerifierAgent().run(state)["citation_report"]["items"][0]


def provision(**meta):
    d = Provision("民法典", 577, "2021-01-01", "", "https://example.org", "测试引文").document()
    d["metadata"].update(meta)
    return d


def test_no_self_verification_or_number_only():
    assert not verify([])["verified"]
    assert not verify([provision()], "其他法第577条")["verified"]
    assert not verify([{**provision(), "doc_type": "case"}])["verified"]
    assert not verify([provision(source="claim_template")])["verified"]
    assert not verify([provision(law="其他法")])["verified"]


def test_canonical_names_and_strict_scope():
    assert citation_key("《中华人民共和国民法典》第五百七十七条") == ("民法典", 577)
    assert citation_key("民法典第５７７条") == ("民法典", 577)
    for raw in ["第577条", "民法典第577条之一", "民法典第577条第二款", "《民法典第577条"]:
        assert citation_key(raw) is None


def test_quote_requires_original_and_match():
    assert verify([provision()])["verified"]
    assert not verify([provision()], quote="测试引文")["verified"]
    assert not verify([provision(kind="original")], quote="虚构")["verified"]
    assert verify([provision(kind="original")], quote="测试 引文")["quote_checked"]


def test_date_and_ambiguous_sources():
    assert not verify([provision(effective_from="")])["verified"]
    assert not verify([provision(effective_to="2025-02-01")])["verified"]
    assert in_force({"effective_from": "2025-02-01"}, "2025-02-01")
    assert not verify([provision(), {**provision(), "text": "其他版本"}])["verified"]
    with pytest.raises(ValueError):
        AgenticCaseGraph(legal_research_agent=HybridStatutes("2024-01-01")).analyze("咨询", as_of="2020-01-01")


def test_historical_leads_are_not_verifications():
    r = run_case(as_of="2020-12-31")
    assert len(r["research"]["history"]) == 5
    assert r["citations"]["verified_citations"] == 0
    assert {d["metadata"]["law"] for d in r["research"]["documents"]} == {"合同法"}
    assert run_case(as_of="2021-01-01")["citations"]["verified_citations"] == 5


def test_contract_evidence_and_calculation():
    r = run_case()
    assert {c["claim_type"] for c in r["claims"]} == {"违约损害赔偿", "解除合同"}
    assert any("损失" in g["element_name"] for g in r["gaps"])
    assert any("起算日" in q for q in r["questions"])
    assert any("已付款" in q for q in r["questions"])
    assert all(t["status"] == "pending" for t in r["tasks"] if "Calculator" in t["tool_name"])
    assert "已阅" not in r["draft"]
    assert "解除通知或催告基础" not in [g["element_name"] for g in run_case(evidence=["催告函"])["gaps"]]


def test_labor_retries_and_role_sequence():
    r = run_case(case_type="劳动争议", case_description="未签劳动合同，遭辞退并拖欠工资，要求赔偿。", evidence=[])
    assert len(r["claims"]) == 3
    assert r["citations"]["verified_citations"] == 8
    assert len(r["research"]["retries"]) >= 2
    assert [t["role"] for t in r["turns"]] == ["主张方", "答辩方", "审理方"] * 3
    assert r["review"]["status"] == "待复核"


def test_unknown_case_and_empty_index():
    r = run_case(case_type="其他", case_description="情况尚不明确", evidence=[], as_of="1900-01-01")
    assert not r["claims"] and not r["turns"] and not r["research"]["documents"]
    assert r["review"]["priority"] == "优先复核"


def test_role_context():
    view = role_view("答辩方", {"claim_type": "赔偿", "elements": [{"name": "损失", "supporting_evidence": ["a"]}]},
                     {"a": "内部名称", "b": "无关材料"}, [{"text": "内部名称" + "长" * 400}] * 3)
    assert len(view["summary"]) == 2 and len(view["summary"][0]) <= 80
    assert "内部名称" not in str(view) and "无关材料" not in str(view)


def test_hierarchical_import_and_original(tmp_path, monkeypatch):
    text = "# 第一编 示例\n第二章 约定\n第一节 样例\n第五百七十七条 测试引文\n段落二"
    rows = read_act(text, "民法典", "2021-01-01", "", "https://example.org")
    m = rows[0].document()["metadata"]
    assert len(m["headings"]) == 3 and m["paragraphs"][1] == "段落二"
    (tmp_path / "a.txt").write_text(text, encoding="utf8")
    path = tmp_path / "laws.json"
    path.write_text(json.dumps([{"file": "a.txt", "law": "民法典",
                                "start": "2021-01-01", "url": "https://example.org"}]), encoding="utf8")
    monkeypatch.setenv("LAW_STATUTES", str(path))
    r = run_case(references=[{"title": "民法典第五百七十七条", "quote": "测试引文"}])
    assert r["citations"]["items"][-1]["quote_checked"]


def test_rerank_and_graph_paths():
    class Encoder:
        def encode(self, texts):
            return [[1, len(s)] for s in texts]

    class Reranker:
        def predict(self, pairs):
            return [int("第584条" in d) for q, d in pairs]

    service = HybridStatutes("2025-01-01", encoder=Encoder(), reranker=Reranker())
    first = service.search_hybrid("民法典第577条")[0]
    assert first["metadata"]["article_number"] == 584
    assert "民法典第577条" in first["trace"]["via"]
    assert first["trace"]["rerank"] == 1


def test_http_stream():
    with TestClient(app) as client:
        assert "案件研判工作台" in client.get("/").text
        assert client.post("/api/analyze", json={}).status_code == 422
        response = client.post("/api/analyze", json={"case_type": "合同纠纷", "case_description":
                               "申请解除合同，电话13900000000", "as_of": "2024-05-10"})
        assert "text/event-stream" in response.headers["content-type"]
        events = [json.loads(s[6:]) for s in response.text.splitlines() if s]
        assert len([e for e in events if "node" in e]) == 5
        assert events[-1]["result"]["turns"] and "13900000000" not in response.text