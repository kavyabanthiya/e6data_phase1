from fastapi.testclient import TestClient

from api.main import app
from tools.database import ToolError


client = TestClient(app)


def test_analyse_reports_request_validation_errors():
    response = client.post("/analyse", json={"sql": "   "})
    assert response.status_code == 422
    assert response.json()["status"] == "INVALID_REQUEST"


def test_analyse_rejects_unsupported_sql_before_model_configuration(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    response = client.post("/analyse", json={"sql": "DROP TABLE orders"})
    assert response.status_code == 422
    assert response.json()["report"]["error"]["code"] == "UNSUPPORTED_SQL"


def test_analyse_reports_missing_model_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    response = client.post("/analyse", json={"sql": "SELECT order_id FROM orders"})
    assert response.status_code == 503
    assert response.json()["report"]["error"]["code"] == "CONFIGURATION_ERROR"


def test_analyse_enforces_sql_length_limit():
    response = client.post("/analyse", json={"sql": "SELECT " + "x" * 20_000})
    assert response.status_code == 422
    assert response.json()["status"] == "INVALID_REQUEST"


def test_timeout_and_busy_errors_have_structured_http_responses(monkeypatch):
    monkeypatch.setattr("api.main.analyse_query", lambda _sql: (_ for _ in ()).throw(ToolError("TIMEOUT", "timed out")))
    timeout = client.post("/analyse", json={"sql": "SELECT 1"})
    assert timeout.status_code == 504
    assert timeout.json()["error"]["code"] == "TIMEOUT"

    monkeypatch.setattr("api.main.analyse_query", lambda _sql: (_ for _ in ()).throw(ToolError("BUSY", "busy")))
    busy = client.post("/analyse", json={"sql": "SELECT 1"})
    assert busy.status_code == 503
    assert busy.json()["error"]["code"] == "BUSY"


def test_busy_limit_returns_structured_response(monkeypatch):
    monkeypatch.setattr("api.main._try_acquire_slot", lambda: False)
    response = client.post("/analyse", json={"sql": "SELECT 1"})
    assert response.status_code == 503
    assert response.json()["report"]["error"]["code"] == "BUSY"
    assert response.json()["run_id"]


def test_successful_orchestrator_report_is_wrapped_with_run_id(monkeypatch):
    monkeypatch.setattr(
        "api.main.analyse_query",
        lambda _sql: {"run_id": "run-test", "report": {"status": "NO_CHANGE"}},
    )
    response = client.post("/analyse", json={"sql": "SELECT 1"})
    assert response.status_code == 200
    assert response.json() == {"run_id": "run-test", "report": {"status": "NO_CHANGE"}}
