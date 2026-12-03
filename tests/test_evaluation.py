import json
from pathlib import Path
import uuid

from agent.state import RunTrace
from evaluation.analyse_logs import analyze_records, read_jsonl
from evaluation.report_generator import build_evaluation_summary, generate_report
from evaluation.run_evaluation import run_evaluation


FIXTURES = Path(__file__).parent / "fixtures"


def _small_suite(path: Path):
    suite = {
        "version": "test-suite-v1",
        "queries": [
            {"id": "Q1", "category": "filters", "difficulty": "easy", "description": "One", "sql": "SELECT 1"},
            {"id": "Q2", "category": "filters", "difficulty": "easy", "description": "Two", "sql": "SELECT 2"},
            {"id": "Q3", "category": "filters", "difficulty": "easy", "description": "Three", "sql": "SELECT 3"},
        ],
    }
    path.write_text(json.dumps(suite, indent=2), encoding="utf-8")
    return path.read_bytes()


def _fake_agent(log_dir: Path, seen: list, *, fail_ids=None):
    fail_ids = fail_ids or set()

    def analyze(sql, **kwargs):
        query_id = kwargs["query_id"]
        seen.append((query_id, kwargs["benchmark_repetitions"]))
        if query_id in fail_ids:
            raise RuntimeError("fixture failure")
        trace = RunTrace(
            sql, "fixture-model", "fixture-provider", query_id=query_id,
            evaluation_id=kwargs["evaluation_id"], run_id=kwargs["run_id"], log_dir=log_dir,
        )
        trace.transition("RECEIVED")
        report = {"status": "NO_CHANGE", "original_query": sql, "recommendation": "No change"}
        trace.transition("COMPLETED")
        trace.finish(report, None)
        return {"run_id": trace.run_id, "report": report}

    return analyze


def test_runner_is_sequential_unique_and_isolates_query_failure(tmp_path):
    suite_path = tmp_path / "suite.json"
    exact_snapshot = _small_suite(suite_path)
    log_dir = tmp_path / "logs"
    seen = []
    summary = run_evaluation(
        suite_path=suite_path,
        log_dir=log_dir,
        report_root=tmp_path / "reports" / "evaluation_report.md",
        query_limit=3,
        analyzer=_fake_agent(log_dir, seen, fail_ids={"Q2"}),
    )

    evaluation_id = summary["evaluation_id"]
    evaluation_dir = log_dir / "evaluations" / evaluation_id
    metadata = json.loads((evaluation_dir / "evaluation_metadata.json").read_text(encoding="utf-8"))
    events, errors = read_jsonl(evaluation_dir / "events.jsonl")
    runs, run_errors = read_jsonl(evaluation_dir / "runs.jsonl")
    starts = [event for event in events if event["event_type"] == "QUERY_STARTED"]
    completed = [event for event in events if event["event_type"] == "QUERY_COMPLETED"]

    assert seen == [("Q1", 5), ("Q2", 5), ("Q3", 5)]
    assert len({event["run_id"] for event in starts}) == 3
    assert [event["query_id"] for event in starts] == ["Q1", "Q2", "Q3"]
    assert [event["query_id"] for event in completed] == ["Q1", "Q2", "Q3"]
    assert {run["run_id"] for run in runs}.issubset({event["run_id"] for event in events if event.get("run_id")})
    assert {run["query_id"] for run in runs}.issubset({event["query_id"] for event in events if event.get("run_id")})
    assert all(not error for error in errors + run_errors)
    assert summary["queries_attempted"] == 3
    assert summary["queries_completed"] == 2
    assert summary["status_counts"]["other"]["FAILED"] == 1
    assert metadata["config"]["maximum_candidate_rewrites"] == 2
    assert (evaluation_dir / "query_suite_snapshot.json").read_bytes() == exact_snapshot
    assert summary["evaluation_id"] == evaluation_id
    assert uuid.UUID(evaluation_id)


def test_runner_resume_skips_completed_ids_and_records_resume(tmp_path):
    suite_path = tmp_path / "suite.json"
    _small_suite(suite_path)
    log_dir = tmp_path / "logs"
    report_path = tmp_path / "reports" / "evaluation_report.md"
    first_calls = []
    first = run_evaluation(suite_path=suite_path, log_dir=log_dir, report_root=report_path, query_limit=1, analyzer=_fake_agent(log_dir, first_calls))
    second_calls = []
    second = run_evaluation(
        suite_path=suite_path,
        log_dir=log_dir,
        report_root=report_path,
        evaluation_id=first["evaluation_id"],
        resume=True,
        query_limit=2,
        analyzer=_fake_agent(log_dir, second_calls),
    )
    evaluation_dir = log_dir / "evaluations" / first["evaluation_id"]
    metadata = json.loads((evaluation_dir / "evaluation_metadata.json").read_text(encoding="utf-8"))
    events, _ = read_jsonl(evaluation_dir / "events.jsonl")

    assert first_calls == [("Q1", 5)]
    assert second_calls == [("Q2", 5)]
    assert metadata["resumed"] is True
    assert metadata["resume_count"] == 1
    assert any(event["event_type"] == "QUERY_SKIPPED" and event["query_id"] == "Q1" for event in events)
    assert second["queries_completed"] == 2


def test_runner_resume_retries_failed_ids_but_skips_successful_ids(tmp_path):
    suite_path = tmp_path / "suite.json"
    _small_suite(suite_path)
    log_dir = tmp_path / "logs"
    report_path = tmp_path / "reports" / "evaluation_report.md"
    calls = []
    failed_once = {"Q2"}

    def flaky(sql, **kwargs):
        query_id = kwargs["query_id"]
        calls.append(query_id)
        if query_id in failed_once:
            failed_once.remove(query_id)
            raise RuntimeError("temporary fixture failure")
        return _fake_agent(log_dir, [], fail_ids=set())(sql, **kwargs)

    first = run_evaluation(suite_path=suite_path, log_dir=log_dir, report_root=report_path, query_limit=3, analyzer=flaky)
    second = run_evaluation(suite_path=suite_path, log_dir=log_dir, report_root=report_path, evaluation_id=first["evaluation_id"], resume=True, query_limit=3, analyzer=flaky)
    assert calls == ["Q1", "Q2", "Q3", "Q2"]
    assert second["status"] == "COMPLETED"


def test_report_aggregates_latest_unique_query_outcomes(tmp_path):
    runs = [
        {"query_id": "Q1", "run_id": "old", "timestamp": "2026-01-01T00:00:00+00:00", "final_status": "FAILED", "candidate_evaluations": []},
        {"query_id": "Q1", "run_id": "new", "timestamp": "2026-01-01T00:01:00+00:00", "final_status": "NO_CHANGE", "candidate_evaluations": []},
        {"query_id": "Q2", "run_id": "only", "timestamp": "2026-01-01T00:00:00+00:00", "final_status": "RATE_LIMIT_ERROR", "candidate_evaluations": [], "provider_metadata": [{"attempts": [{"deferred": False}]}]},
    ]
    events = [{"event_type": "QUERY_STARTED", "query_id": "Q1", "run_id": "old"}, {"event_type": "QUERY_STARTED", "query_id": "Q1", "run_id": "new"}, {"event_type": "QUERY_STARTED", "query_id": "Q2", "run_id": "only"}]
    summary = build_evaluation_summary({"evaluation_id": "eval", "query_ids": ["Q1", "Q2", "Q3"], "query_suite_count": 3}, runs, events, {"findings": []})
    assert summary["queries_attempted"] == 2
    assert summary["queries_completed"] == 1
    assert summary["queries_failed"] == 0
    assert summary["queries_deferred"] == 1
    assert summary["queries_pending"] == 1
    assert summary["run_count"] == 3
    assert summary["latest_status_counts"]["NO_CHANGE"] == 1
    assert summary["latest_status_counts"]["RATE_LIMIT_ERROR"] == 1
    assert {item["run_id"] for item in summary["query_results"]} == {"new", "only"}


def test_explicit_query_skip_is_supported(tmp_path):
    suite_path = tmp_path / "suite.json"
    _small_suite(suite_path)
    log_dir = tmp_path / "logs"
    seen = []
    summary = run_evaluation(
        suite_path=suite_path,
        log_dir=log_dir,
        report_root=tmp_path / "reports" / "evaluation_report.md",
        query_limit=3,
        skip_query_ids={"Q2"},
        analyzer=_fake_agent(log_dir, seen),
    )
    evaluation_dir = log_dir / "evaluations" / summary["evaluation_id"]
    events, _ = read_jsonl(evaluation_dir / "events.jsonl")
    assert [query_id for query_id, _repetitions in seen] == ["Q1", "Q3"]
    assert any(event["event_type"] == "QUERY_SKIPPED" and event["query_id"] == "Q2" for event in events)
    assert summary["status"] == "COMPLETED"


def test_diagnostics_detect_known_fixture_failures_deterministically():
    runs, run_errors = read_jsonl(FIXTURES / "diagnostic_runs.jsonl")
    events, event_errors = read_jsonl(FIXTURES / "diagnostic_events.jsonl")
    first = analyze_records(runs, events, evaluation_id="fixture-eval", log_errors=run_errors + event_errors)
    second = analyze_records(runs, events, evaluation_id="fixture-eval", log_errors=run_errors + event_errors)
    descriptions = [finding["description"] for finding in first["findings"]]

    assert first == second
    assert any("non-equivalent results" in text for text in descriptions)
    assert any("without a passing equivalence" in text for text in descriptions)
    assert any("slower median" in text for text in descriptions)
    assert any("measured repetitions" in text for text in descriptions)
    assert any("missing required fields or events" in text for text in descriptions)
    assert any(finding["category"] == "candidate_execution" and finding["classification"] == "CONFIRMED" for finding in first["findings"])
    assert any(finding["category"] == "candidate_schema" and finding["classification"] == "CONFIRMED" for finding in first["findings"])
    assert all(finding["finding_id"].startswith("F-") for finding in first["findings"])
    assert all("suggested_investigation" in finding and "event_refs" in finding for finding in first["findings"])


def test_report_generation_archives_the_previous_baseline(tmp_path):
    runs, _ = read_jsonl(FIXTURES / "diagnostic_runs.jsonl")
    events, _ = read_jsonl(FIXTURES / "diagnostic_events.jsonl")
    diagnostics = analyze_records(runs, events, evaluation_id="fixture-eval")
    metadata = {"evaluation_id": "fixture-eval", "query_suite_version": 2, "query_suite_count": 25, "snapshot_sha256": "fixture-hash"}
    summary = build_evaluation_summary(metadata, runs, events, diagnostics)
    report_root = tmp_path / "reports" / "evaluation_report.md"
    eval_dir = tmp_path / "logs" / "evaluations" / "fixture-eval"
    generate_report(eval_dir, summary, report_root=report_root)
    baseline = report_root.read_text(encoding="utf-8")

    next_summary = dict(summary, evaluation_id="fixture-eval-2")
    generate_report(tmp_path / "logs" / "evaluations" / "fixture-eval-2", next_summary, report_root=report_root)

    archived = tmp_path / "reports" / "evaluations" / "fixture-eval" / "evaluation_report.md"
    assert archived.read_text(encoding="utf-8") == baseline
    latest = report_root.read_text(encoding="utf-8")
    assert "fixture-eval-2" in latest
    assert "Candidate Safety" in latest or "Candidate Schema" in latest
    assert "RECOMMENDED" in latest and "NO_CHANGE" in latest
    assert (eval_dir / "evaluation_report.md").exists()


def test_existing_index_advice_is_suspicious_not_confirmed():
    run = {
        "run_id": "index-run", "evaluation_id": "index-eval", "query_id": "QIDX",
        "timestamp": "2026-12-03T08:00:00+00:00", "original_sql": "SELECT order_id FROM orders",
        "model": "fixture", "final_status": "NO_CHANGE",
        "retrieved_metadata": {
            "tables": ["orders"],
            "columns": [{"table": "orders", "name": "order_id"}],
            "indexes": [{"table": "orders", "name": "idx_orders_order_date", "definition": "CREATE INDEX idx_orders_order_date ON orders(order_date)"}],
        },
        "llm_diagnosis": {"decision": "PROPOSE", "diagnosis": "Recommend creating index idx_orders_order_date.", "evidence": ["Plan scan"], "uncertainties": []},
        "candidate_evaluations": [{
            "candidate_sql": "SELECT order_id FROM orders WHERE order_id > 10",
            "expected_effect": "Create index idx_orders_order_date for this predicate",
            "safety_validation": {"status": "PASSED", "tables": ["orders"], "columns": ["order_id"], "aliases": {}},
            "candidate_execution_plan": {"status": "OK"},
            "correctness": {"status": "INCONCLUSIVE"},
            "benchmark": {"status": "INCONCLUSIVE"},
        }],
    }
    events = [
        {"run_id": "index-run", "evaluation_id": "index-eval", "query_id": "QIDX", "event_id": "idx-1", "sequence": 1, "event_type": "QUERY_RECEIVED", "status": "OK", "details": {}},
        {"run_id": "index-run", "evaluation_id": "index-eval", "query_id": "QIDX", "event_id": "idx-2", "sequence": 2, "event_type": "FINAL_DECISION", "status": "OK", "details": {"output": {"status": "NO_CHANGE"}}},
    ]
    findings = analyze_records([run], events, evaluation_id="index-eval")["findings"]
    redundant = [finding for finding in findings if finding["finding_id"] and finding["category"] == "metadata"]
    index_finding = next(finding for finding in redundant if "index" in finding["description"].lower())
    assert index_finding["classification"] == "SUSPICIOUS"
