import json

from agent.state import RunTrace
from evaluation.event_log import append_event


def test_events_have_unique_ids_monotonic_sequence_and_secret_redaction(tmp_path):
    first, errors = append_event(
        log_dir=tmp_path,
        evaluation_id="eval-test",
        run_id="run-test",
        query_id="Q001",
        event_type="QUERY_STARTED",
        stage="evaluation",
        status="STARTED",
        details={"api_key": "never-log-this", "contents": "Authorization: Bearer abc.def.ghi"},
    )
    trace = RunTrace("SELECT 1", "test-model", query_id="Q001", evaluation_id="eval-test", run_id="run-test", log_dir=tmp_path)
    trace.transition("RECEIVED")
    second, second_errors = append_event(
        log_dir=tmp_path,
        evaluation_id="eval-test",
        run_id="run-test",
        query_id="Q001",
        event_type="QUERY_COMPLETED",
        stage="evaluation",
        status="NO_CHANGE",
        details={"completed": True},
    )

    assert not errors and not second_errors
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [event["sequence"] for event in events] == [1, 2, 3]
    assert len({event["event_id"] for event in events}) == 3
    assert all(event["run_id"] == "run-test" and event["query_id"] == "Q001" for event in events)
    serialized = json.dumps(events)
    assert "never-log-this" not in serialized
    assert "abc.def.ghi" not in serialized
    assert "[REDACTED]" in serialized
    per_evaluation = [json.loads(line) for line in (tmp_path / "evaluations" / "eval-test" / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [item["event_id"] for item in per_evaluation] == [item["event_id"] for item in events]


def test_event_logging_failure_does_not_change_run_failure_status(monkeypatch, tmp_path):
    def fail_write(**_kwargs):
        raise OSError("disk unavailable")

    monkeypatch.setattr("agent.state.append_event", fail_write)
    monkeypatch.setattr("agent.state.append_jsonl", lambda *_args, **_kwargs: "run log unavailable")
    trace = RunTrace("SELECT 1", "test-model", log_dir=tmp_path)
    trace.transition("RECEIVED")
    trace.finish({"status": "FAILED", "error": {"code": "TEST_FAILURE", "message": "original failure"}}, None)

    assert trace.record["final_status"] == "FAILED"
    assert trace.record["errors"] == [{"code": "TEST_FAILURE", "message": "original failure"}]
    assert trace.record["logging_errors"]
