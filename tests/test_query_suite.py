import json

from fastapi.testclient import TestClient

from api.main import app
from database.query_suite import QuerySuiteError, load_query_suite


client = TestClient(app)


def test_query_suite_loads_unique_supported_queries_across_requested_categories():
    queries = load_query_suite()
    ids = [query["id"] for query in queries]
    categories = {query["category"] for query in queries}
    assert len(ids) == len(set(ids))
    assert len(queries) == 25
    assert {"filters", "joins", "aggregations", "sorting", "subqueries", "date_predicates"} <= categories
    assert {query["difficulty"] for query in queries} <= {"easy", "intermediate", "hard"}
    assert all("expected_ms" not in query and "expected_speedup" not in query for query in queries)


def test_query_suite_loader_rejects_unsafe_queries(tmp_path):
    path = tmp_path / "suite.json"
    path.write_text(json.dumps({"queries": [{
        "id": "BAD", "category": "filters", "difficulty": "easy",
        "description": "Unsafe", "sql": "DELETE FROM orders",
    }]}), encoding="utf-8")
    try:
        load_query_suite(path)
    except QuerySuiteError as error:
        assert "read-only SELECT" in str(error)
    else:
        raise AssertionError("unsafe suite SQL should be rejected")


def test_query_suite_execute_endpoint_logs_run_without_logging_rows(monkeypatch, tmp_path):
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    monkeypatch.setattr("api.main.get_schema_metadata", lambda tables: {"tables": tables})
    monkeypatch.setattr("api.main.get_query_plan", lambda _sql: {"status": "OK", "plan": [], "nodes": {"Node Type": "Seq Scan"}})
    monkeypatch.setattr("api.main.get_database_info", lambda: {"postgres_version": "16", "dataset_version": "suite-test"})
    monkeypatch.setattr("api.main.run_readonly_query", lambda *_args, **_kwargs: {
        "status": "OK", "columns": ["order_id"], "column_types": [23], "rows": [[1], [2]], "row_count": 2, "truncated": False,
    })

    response = client.post("/query-suite/Q001/execute")
    assert response.status_code == 200
    assert response.json()["result"]["rows"] == [[1], [2]]
    trace = json.loads((tmp_path / "runs.jsonl").read_text(encoding="utf-8"))
    assert trace["query_id"] == "Q001"
    assert trace["final_status"] == "EXECUTED"
    assert trace["original_sql"]
    assert trace["retrieved_metadata"]["tables"] == ["orders"]
    assert trace["original_execution_plan"]["status"] == "OK"
    serialized = json.dumps(trace)
    assert '"rows"' not in serialized


def test_query_suite_lists_entries_and_rejects_unknown_id():
    listing = client.get("/query-suite")
    assert listing.status_code == 200
    assert listing.json()["count"] == 25

    missing = client.post("/query-suite/NOPE/execute")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "UNKNOWN_QUERY_ID"
