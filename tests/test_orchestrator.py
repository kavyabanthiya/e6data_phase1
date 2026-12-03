import json

from agent.llm_client import ModelCall
from agent.orchestrator import analyse_query


def _call(decision="NO_CHANGE", candidates=None):
    return ModelCall(
        function_name="submit_diagnosis",
        arguments={
            "decision": decision,
            "diagnosis": "The plan indicates a sequential scan over the sample orders table.",
            "evidence": ["The retrieved plan contains a scan node."],
            "candidates": candidates or [],
            "uncertainties": [],
        },
        model="gemini-3.8-flash",
        model_version="gemini-3.8-flash",
        response_id="mock-response",
        token_usage={"input": 100, "output": 50, "total": 150},
        attempts=[{"attempt": 1, "duration_ms": 12.0, "status": "OK"}],
    )


class FakeAdapter:
    def __init__(self, call):
        self.call = call
        self.received = None

    def diagnose(self, contents):
        self.received = contents
        return self.call


def test_retrieves_evidence_before_model_and_writes_complete_trace(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "mock-key")
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    call_order = []

    def metadata(tables):
        call_order.append("metadata")
        return {"tables": tables, "columns": [], "indexes": [], "statistics": [], "constraints": []}

    def plan(sql):
        call_order.append("plan")
        return {"status": "OK", "plan": {"Plan": {"Node Type": "Seq Scan", "Relation Name": "orders"}}, "nodes": {"Node Type": "Seq Scan"}}

    def db_info():
        call_order.append("db_info")
        return {"postgres_version": "16", "dataset_version": "synthetic-test"}

    monkeypatch.setattr("agent.orchestrator.get_schema_metadata", metadata)
    monkeypatch.setattr("agent.orchestrator.get_query_plan", plan)
    monkeypatch.setattr("agent.orchestrator.get_database_info", db_info)
    adapter = FakeAdapter(_call())
    result = analyse_query("SELECT order_id FROM orders", llm_adapter=adapter)

    assert result["report"]["status"] == "NO_CHANGE"
    assert call_order == ["metadata", "plan", "db_info"]
    assert "Seq Scan" in adapter.received
    trace = json.loads((tmp_path / "runs.jsonl").read_text(encoding="utf-8"))
    assert trace["input"] == "SELECT order_id FROM orders"
    assert trace["token_usage"]["total"] == 150
    assert trace["postgres_version"] == "16"
    assert trace["original_sql"] == "SELECT order_id FROM orders"
    assert trace["retrieved_metadata"]["tables"] == ["orders"]
    assert trace["original_execution_plan"]["status"] == "OK"
    assert trace["llm_diagnosis"]["diagnosis"].startswith("The plan indicates")
    assert any(event["name"] == "get_query_plan" for event in trace["events"])


def test_candidate_recommendation_requires_equivalence_and_benchmark(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "mock-key")
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    candidate = "SELECT order_id FROM orders WHERE order_id >= 10"
    proposal = _call("PROPOSE", [{"sql": candidate, "pattern": "filter_predicate", "expected_effect": "Use a range filter."}])
    monkeypatch.setattr("agent.orchestrator.get_schema_metadata", lambda tables: {"tables": tables})
    monkeypatch.setattr("agent.orchestrator.get_query_plan", lambda sql: {"status": "OK", "nodes": {}, "plan": {}})
    monkeypatch.setattr("agent.orchestrator.get_database_info", lambda: {"postgres_version": "16", "dataset_version": "synthetic-test"})
    monkeypatch.setattr("agent.orchestrator.compare_query_results", lambda *_args: {"status": "EQUIVALENT", "reason": "match", "diff": {}})
    monkeypatch.setattr("agent.orchestrator.benchmark_queries", lambda *_args, **_kwargs: {"status": "IMPROVED", "median_improvement_fraction": 0.2})

    result = analyse_query("SELECT order_id FROM orders", query_id="QTEST", llm_adapter=FakeAdapter(proposal))
    assert result["report"]["status"] == "RECOMMENDED"
    assert result["report"]["recommended_candidate"] == candidate
    trace = json.loads((tmp_path / "runs.jsonl").read_text(encoding="utf-8"))
    candidate_trace = trace["candidate_evaluations"][0]
    assert trace["query_id"] == "QTEST"
    assert candidate_trace["candidate_sql"] == candidate
    assert candidate_trace["safety_validation"]["status"] == "PASSED"
    assert candidate_trace["candidate_execution_plan"]["status"] == "OK"
    assert candidate_trace["correctness"]["status"] == "EQUIVALENT"
    assert candidate_trace["benchmark"]["status"] == "IMPROVED"


def test_unsupported_input_is_traced_without_model_call(monkeypatch, tmp_path):
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    result = analyse_query("DELETE FROM orders")
    assert result["report"]["status"] == "UNSUPPORTED"
    trace = json.loads((tmp_path / "runs.jsonl").read_text(encoding="utf-8"))
    assert trace["events"][0]["name"] == "RECEIVED"
    assert trace["token_usage"] is None
