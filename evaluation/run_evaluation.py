"""Run a sequential, versioned evaluation using the production agent pipeline.

This module never runs on API startup. Invoke explicitly with ``python -m evaluation.run_evaluation``.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import uuid

from agent.llm_client import configured_model, configured_provider
from agent.orchestrator import MAX_CANDIDATES, analyse_query
from agent.state import RunTrace
from database.query_suite import QuerySuiteError, load_query_suite
from evaluation.analyse_logs import analyze_records, read_jsonl
from evaluation.event_log import append_event
from evaluation.report_generator import build_evaluation_summary, generate_report, write_summary

DEFAULT_QUERY_LIMIT = 25
EVALUATION_BENCHMARK_REPETITIONS = 5
DEFAULT_BATCH_SIZE = 3
DEFAULT_LLM_PACING_SECONDS = 25.0
DEFAULT_BATCH_PAUSE_SECONDS = 60.0


def run_evaluation(
    *,
    suite_path: Path = Path("data/query_suite.json"),
    log_dir: Path = Path("logs"),
    report_root: Path = Path("reports/evaluation_report.md"),
    evaluation_id: str | None = None,
    resume: bool = False,
    query_limit: int = DEFAULT_QUERY_LIMIT,
    skip_query_ids: set[str] | None = None,
    analyzer=None,
    llm_pacing_seconds: float = 0.0,
    batch_size: int = DEFAULT_BATCH_SIZE,
    batch_pause_seconds: float = 0.0,
    selected_query_ids: set[str] | None = None,
) -> dict:
    if not 1 <= query_limit <= 100:
        raise ValueError("query_limit must be between 1 and 100.")
    if llm_pacing_seconds < 0:
        raise ValueError("llm_pacing_seconds must be non-negative.")
    if batch_size < 1 or batch_pause_seconds < 0:
        raise ValueError("batch_size must be positive and batch_pause_seconds must be non-negative.")
    if resume and not evaluation_id:
        raise ValueError("--resume requires an existing --evaluation-id.")
    if evaluation_id and (not evaluation_id[0].isalnum() or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for char in evaluation_id) or ".." in evaluation_id):
        raise ValueError("evaluation_id may contain only letters, digits, dots, underscores, and hyphens.")
    analyzer = analyzer or analyse_query
    log_dir = Path(log_dir)
    evaluation_id = evaluation_id or str(uuid.uuid4())
    evaluation_dir = log_dir / "evaluations" / evaluation_id
    metadata_path = evaluation_dir / "evaluation_metadata.json"
    snapshot_path = evaluation_dir / "query_suite_snapshot.json"

    if evaluation_dir.exists() and not resume:
        raise FileExistsError("Evaluation directory already exists; use --resume to continue it.")
    if resume:
        if not metadata_path.exists() or not snapshot_path.exists():
            raise FileNotFoundError("Cannot resume: evaluation metadata or suite snapshot is missing.")
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        suite_document = json.loads(snapshot_path.read_text(encoding="utf-8"))
        queries = load_query_suite(snapshot_path)
        existing["resumed"] = True
        existing["resume_count"] = int(existing.get("resume_count", 0)) + 1
        existing.setdefault("resume_history", []).append(datetime.now(timezone.utc).isoformat())
        metadata = existing
        metadata["status"] = "RUNNING"
        metadata.setdefault("config", {})["query_limit"] = max(int(metadata["config"].get("query_limit", 0)), query_limit)
        metadata.setdefault("config", {})["llm_pacing_seconds"] = llm_pacing_seconds
        metadata.setdefault("config", {})["batch_size"] = batch_size
        metadata.setdefault("config", {})["batch_pause_seconds"] = batch_pause_seconds
        _write_json(metadata_path, metadata)
        _append_lifecycle(log_dir, evaluation_id, "EVALUATION_RESUMED", "OK", {"resume_count": metadata["resume_count"]})
    else:
        source_bytes = Path(suite_path).read_bytes()
        suite_document = json.loads(source_bytes)
        queries = load_query_suite(Path(suite_path))
        if not isinstance(suite_document, dict) or not isinstance(suite_document.get("version"), (int, str)):
            raise QuerySuiteError("The query catalog must include a version.")
        evaluation_dir.mkdir(parents=True, exist_ok=True)
        snapshot_path.write_bytes(source_bytes)
        metadata = {
            "evaluation_id": evaluation_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": None,
            "status": "RUNNING",
            "resumed": False,
            "resume_count": 0,
            "query_suite_version": suite_document["version"],
            "query_suite_count": len(queries),
            "query_ids": [query["id"] for query in queries],
            "snapshot_path": str(snapshot_path),
            "snapshot_sha256": hashlib.sha256(source_bytes).hexdigest(),
            "config": {
                "query_limit": query_limit,
                "execution_order": "sequential",
                "agent_analyses_per_query": 1,
                "maximum_candidate_rewrites": MAX_CANDIDATES,
                "requested_candidate_rewrite_limit": 3,
                "candidate_limit_note": "The existing agent schema supports at most two candidate rewrites.",
                "warmups_per_query_version": 1,
                "measured_benchmark_repetitions_per_query_version": EVALUATION_BENCHMARK_REPETITIONS,
                "llm_pacing_seconds": llm_pacing_seconds,
                "batch_size": batch_size,
                "batch_pause_seconds": batch_pause_seconds,
            },
        }
        _write_json(metadata_path, metadata)
        _append_lifecycle(log_dir, evaluation_id, "EVALUATION_STARTED", "OK", {"query_suite_version": metadata["query_suite_version"], "query_count": len(queries)})

    selected_ids = selected_query_ids or {query["id"] for query in queries}
    unknown_selected = selected_ids - {query["id"] for query in queries}
    if unknown_selected:
        raise ValueError(f"Unknown query ID(s) in selection: {', '.join(sorted(unknown_selected))}.")
    selected = [query for query in queries if query["id"] in selected_ids][:query_limit]
    unknown_skips = (skip_query_ids or set()) - {query["id"] for query in selected}
    if unknown_skips:
        raise ValueError(f"Unknown query ID(s) in skip list: {', '.join(sorted(unknown_skips))}.")
    completed_ids = _completed_query_ids(evaluation_dir / "events.jsonl") if resume else set()
    explicit_skips = skip_query_ids or set()
    for query in selected:
        query_id = query["id"]
        if query_id in completed_ids or query_id in explicit_skips:
            _append_lifecycle(
                log_dir,
                evaluation_id,
                "QUERY_SKIPPED",
                "SKIPPED",
                {"query_id": query_id, "reason": "already completed" if query_id in completed_ids else "explicitly skipped"},
                query_id=query_id,
            )
            continue

        run_id = str(uuid.uuid4())
        started_at = datetime.now(timezone.utc).isoformat()
        _append_lifecycle(
            log_dir,
            evaluation_id,
            "QUERY_STARTED",
            "STARTED",
            {"started_at": started_at, "category": query["category"], "difficulty": query["difficulty"]},
            query_id=query_id,
            run_id=run_id,
        )
        try:
            result = analyzer(
                query["sql"],
                query_id=query_id,
                evaluation_id=evaluation_id,
                run_id=run_id,
                benchmark_repetitions=EVALUATION_BENCHMARK_REPETITIONS,
                log_dir=str(log_dir),
            )
            if result.get("run_id") != run_id:
                raise RuntimeError("Agent pipeline returned a missing or mismatched run ID.")
            report = result.get("report") or {}
            if not isinstance(report, dict) or not report.get("status"):
                raise RuntimeError("Agent pipeline returned an incomplete report.")
            status = report.get("status", "FAILED")
        except Exception as exc:
            status = "FAILED"
            report = {"status": status, "original_query": query["sql"], "error": {"code": "EVALUATION_RUN_ERROR", "message": f"Query analysis failed ({type(exc).__name__})."}}
            trace = RunTrace(
                query["sql"], configured_model(), configured_provider(), query_id=query_id,
                evaluation_id=evaluation_id, run_id=run_id, log_dir=log_dir,
            )
            trace.transition("RECEIVED")
            trace.event("evaluation_error", "query_analysis", error=report["error"], status="ERROR")
            trace.finish(report, None)
        completed_at = datetime.now(timezone.utc).isoformat()
        _append_lifecycle(
            log_dir,
            evaluation_id,
            "QUERY_COMPLETED",
            status,
            {"started_at": started_at, "completed_at": completed_at, "completed": status in {"RECOMMENDED", "NO_CHANGE", "REJECTED", "INCONCLUSIVE"}, "run_status": status},
            query_id=query_id,
            run_id=run_id,
            error=report.get("error"),
        )
        if status in {"RECOMMENDED", "NO_CHANGE", "REJECTED", "INCONCLUSIVE"}:
            completed_ids.add(query_id)
        metadata["updated_at"] = completed_at
        _write_json(metadata_path, metadata)
        if llm_pacing_seconds:
            time.sleep(llm_pacing_seconds)
        processed = selected.index(query) + 1
        if processed % batch_size == 0 and processed < len(selected) and batch_pause_seconds:
            time.sleep(batch_pause_seconds)

    runs, run_errors = read_jsonl(evaluation_dir / "runs.jsonl")
    events, event_errors = read_jsonl(evaluation_dir / "events.jsonl")
    diagnostic_result = analyze_records(
        runs,
        events,
        evaluation_id=evaluation_id,
        minimum_benchmark_repetitions=EVALUATION_BENCHMARK_REPETITIONS,
        log_errors=run_errors + event_errors,
    )
    attempted_for_limit = {query["id"] for query in selected}
    finished_for_limit = completed_ids | explicit_skips
    metadata["status"] = "COMPLETED" if attempted_for_limit.issubset(finished_for_limit) else "PARTIAL"
    metadata["updated_at"] = datetime.now(timezone.utc).isoformat()
    _write_json(metadata_path, metadata)
    _append_lifecycle(log_dir, evaluation_id, "EVALUATION_COMPLETED", metadata["status"], {"query_count": len(selected), "completed_query_ids": sorted(completed_ids)})
    events, event_errors = read_jsonl(evaluation_dir / "events.jsonl")
    diagnostic_result = analyze_records(
        runs,
        events,
        evaluation_id=evaluation_id,
        minimum_benchmark_repetitions=EVALUATION_BENCHMARK_REPETITIONS,
        log_errors=run_errors + event_errors,
    )
    summary = build_evaluation_summary(metadata, runs, events, diagnostic_result)
    summary["status"] = metadata["status"]
    write_summary(evaluation_dir, summary)
    generate_report(evaluation_dir, summary, report_root=Path(report_root))
    return summary


def _append_lifecycle(log_dir, evaluation_id, event_type, status, details, *, query_id=None, run_id=None, error=None):
    return append_event(
        log_dir=log_dir,
        evaluation_id=evaluation_id,
        run_id=run_id,
        query_id=query_id,
        event_type=event_type,
        stage="evaluation",
        status=status,
        details=details,
        error=error,
    )[0]


def _completed_query_ids(path: Path) -> set[str]:
    events, _ = read_jsonl(path)
    return {
        event.get("query_id")
        for event in events
        if event.get("event_type") == "QUERY_COMPLETED" and event.get("details", {}).get("completed") is True and event.get("status") in {"RECOMMENDED", "NO_CHANGE", "REJECTED", "INCONCLUSIVE"} and event.get("query_id")
    }


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=Path("data/query_suite.json"))
    parser.add_argument("--log-dir", type=Path, default=Path(os.environ.get("LOG_DIR", "logs")))
    parser.add_argument("--report", type=Path, default=Path("reports/evaluation_report.md"))
    parser.add_argument("--evaluation-id")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=DEFAULT_QUERY_LIMIT)
    parser.add_argument("--skip-query-id", action="append", default=[], help="Skip this query ID; may be repeated.")
    parser.add_argument("--llm-pacing-seconds", type=float, default=DEFAULT_LLM_PACING_SECONDS, help="Minimum pause between sequential LLM requests.")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--batch-pause-seconds", type=float, default=DEFAULT_BATCH_PAUSE_SECONDS)
    parser.add_argument("--query-id", action="append", default=[], help="Run only this query ID; may be repeated.")
    args = parser.parse_args(argv)
    try:
        summary = run_evaluation(
            suite_path=args.suite,
            log_dir=args.log_dir,
            report_root=args.report,
            evaluation_id=args.evaluation_id,
            resume=args.resume,
            query_limit=args.limit,
            skip_query_ids=set(args.skip_query_id),
            llm_pacing_seconds=args.llm_pacing_seconds,
            batch_size=args.batch_size,
            batch_pause_seconds=args.batch_pause_seconds,
            selected_query_ids=set(args.query_id) if args.query_id else None,
        )
    except (ValueError, FileExistsError, FileNotFoundError, QuerySuiteError) as exc:
        print(f"Evaluation was not started: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"evaluation_id": summary["evaluation_id"], "status": summary["status"], "queries_attempted": summary["queries_attempted"], "queries_completed": summary["queries_completed"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
