"""Deterministic diagnostics over correlated run and event JSONL traces."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

from sqlglot import exp, parse_one


def read_jsonl(path: Path) -> tuple[list[dict], list[str]]:
    records: list[dict] = []
    errors: list[str] = []
    if not path.exists():
        return records, [f"Missing log file: {path.name}"]
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                errors.append(f"Invalid JSON at {path.name}:{line_number}.")
                continue
            if isinstance(item, dict):
                records.append(item)
            else:
                errors.append(f"Non-object JSON record at {path.name}:{line_number}.")
    return records, errors


def analyze_records(
    runs: list[dict],
    events: list[dict],
    *,
    evaluation_id: str | None = None,
    minimum_benchmark_repetitions: int = 5,
    log_errors: list[str] | None = None,
) -> dict:
    """Analyze evidence without an LLM; findings describe potential issues only."""
    findings: list[dict] = []
    event_index: dict[str, list[dict]] = {}
    for event in events:
        run_id = event.get("run_id")
        if run_id:
            event_index.setdefault(run_id, []).append(event)

    def add(run: dict | None, code: str, severity: str, category: str, classification: str, description: str, evidence, refs=None, investigation=None):
        run = run or {}
        run_id = run.get("run_id")
        query_id = run.get("query_id")
        id_source = f"{evaluation_id}|{run_id}|{query_id}|{code}|{description}"
        finding_id = "F-" + hashlib.sha256(id_source.encode("utf-8")).hexdigest()[:12]
        findings.append({
            "finding_id": finding_id,
            "evaluation_id": run.get("evaluation_id") or evaluation_id,
            "run_id": run_id,
            "query_id": query_id,
            "severity": severity,
            "category": category,
            "classification": classification,
            "description": description,
            "evidence": evidence if isinstance(evidence, list) else [evidence],
            "event_refs": [event.get("event_id") for event in (refs or []) if event.get("event_id")],
            "suggested_investigation": investigation or "Review the correlated run and event traces.",
        })

    if log_errors:
        for error in log_errors:
            add(None, "INVALID_OR_MISSING_LOG", "ERROR", "trace_integrity", "INCONCLUSIVE", error, error)

    seen_runs: set[str] = set()
    for run in runs:
        run_id = run.get("run_id")
        if not run_id:
            add(run, "MISSING_RUN_ID", "ERROR", "trace_integrity", "CONFIRMED", "Run record has no run ID.", "run_id is missing")
            continue
        if run_id in seen_runs:
            add(run, "DUPLICATE_RUN_ID", "ERROR", "trace_integrity", "CONFIRMED", "Run ID appears more than once in the run log.", run_id)
        seen_runs.add(run_id)
        run_events = event_index.get(run_id, [])
        final_status = run.get("final_status") or (run.get("final_output") or {}).get("status")
        is_analysis = final_status != "EXECUTED" and bool(run.get("llm_diagnosis") or run.get("provider_metadata") or run.get("model"))

        missing = [field for field in ("timestamp", "original_sql") if not run.get(field)]
        if not final_status:
            missing.append("final_status")
        event_types = {event.get("event_type") for event in run_events}
        if "QUERY_RECEIVED" not in event_types:
            missing.append("QUERY_RECEIVED event")
        if "FINAL_DECISION" not in event_types:
            missing.append("FINAL_DECISION event")
        if missing:
            add(run, "INCOMPLETE_RUN_TRACE", "ERROR", "trace_integrity", "CONFIRMED", "Run trace is missing required fields or events.", missing, run_events, "Inspect the runner and event writer for this run.")

        sequences = [event.get("sequence") for event in run_events]
        if sequences and (any(not isinstance(value, int) for value in sequences) or sequences != sorted(sequences) or len(sequences) != len(set(sequences))):
            add(run, "EVENT_SEQUENCE_INVALID", "ERROR", "trace_integrity", "CONFIRMED", "Event sequence numbers are missing, duplicated, or out of order.", sequences, run_events)
        for event in run_events:
            if event.get("evaluation_id") != (run.get("evaluation_id") or evaluation_id):
                add(run, "EVENT_CORRELATION_MISMATCH", "ERROR", "trace_integrity", "CONFIRMED", "Event evaluation ID does not match its run record.", event, [event])
            if event.get("query_id") != run.get("query_id"):
                add(run, "EVENT_QUERY_ID_MISMATCH", "WARNING", "trace_integrity", "SUSPICIOUS", "Event query ID does not match its run record.", event, [event])
        decision_events = [event for event in run_events if event.get("event_type") == "FINAL_DECISION"]
        if decision_events and decision_events[-1].get("details", {}).get("output", {}).get("status") not in {None, final_status}:
            add(run, "FINAL_STATUS_MISMATCH", "ERROR", "orchestration", "CONFIRMED", "Final-decision event disagrees with the run-level final status.", {"run_status": final_status, "event_status": decision_events[-1].get("details", {}).get("output", {}).get("status")}, decision_events)

        error_events = [event for event in run_events if event.get("status") in {"ERROR", "FAILED"}]
        if error_events and final_status in {"RECOMMENDED", "NO_CHANGE"}:
            add(run, "FAILED_TOOL_NOT_REFLECTED", "WARNING", "orchestration", "SUSPICIOUS", "A run contains failed operations but ends with a successful decision status.", [event.get("event_type") for event in error_events], error_events, "Confirm whether the failed operation affected the selected candidate or final decision.")

        for event_type in ("METADATA_FETCH", "EXPLAIN_EXECUTED", "LLM_REQUEST", "LLM_RESPONSE"):
            count = sum(event.get("event_type") == event_type for event in run_events)
            if is_analysis and count == 0 and event_type in {"METADATA_FETCH", "EXPLAIN_EXECUTED", "LLM_RESPONSE"} and final_status not in {"UNSUPPORTED", "FAILED"}:
                add(run, f"MISSING_{event_type}", "WARNING", "orchestration", "INCONCLUSIVE", f"Expected {event_type} event is absent.", event_type, run_events)
        metadata = run.get("retrieved_metadata") or {}
        parsed = _run_tool_output(run, "inspect_query") or {}
        expected_tables = set(parsed.get("tables") or [])
        metadata_tables = set(metadata.get("tables") or [])
        if expected_tables - metadata_tables and final_status not in {"UNSUPPORTED", "FAILED"}:
            add(run, "MISSING_TABLE_METADATA", "WARNING", "metadata", "INCONCLUSIVE", "Metadata does not cover every table referenced by the original query.", sorted(expected_tables - metadata_tables), run_events)
        if expected_tables and not metadata.get("indexes") and not metadata.get("columns") and final_status not in {"UNSUPPORTED", "FAILED"}:
            add(run, "MISSING_RELEVANT_METADATA", "WARNING", "metadata", "INCONCLUSIVE", "No columns or indexes were recorded for a query that references tables.", sorted(expected_tables), run_events)

        diagnosis = run.get("llm_diagnosis") or {}
        if is_analysis and final_status not in {"UNSUPPORTED", "FAILED", "BUSY", "TIMEOUT", "RATE_LIMITED", "RATE_LIMIT_ERROR"}:
            required = {"decision", "diagnosis", "evidence", "uncertainties"}
            if not required.issubset(diagnosis):
                add(run, "LLM_RESPONSE_MALFORMED", "ERROR", "llm", "CONFIRMED", "Parsed LLM diagnosis is missing required fields.", sorted(required - set(diagnosis)), run_events)
        if final_status == "FAILED" and any(error.get("code") == "MODEL_PROTOCOL_ERROR" for error in run.get("errors", []) if isinstance(error, dict)):
            add(run, "LLM_RESPONSE_MALFORMED", "ERROR", "llm", "CONFIRMED", "The LLM response failed protocol/schema validation.", run.get("errors"), run_events)

        calls = run.get("provider_metadata") or []
        attempts = []
        for call in calls:
            if not isinstance(call, dict):
                continue
            if isinstance(call.get("attempts"), list):
                attempts.extend(call["attempts"])
            elif "attempt" in call:
                attempts.append(call)
        if len(attempts) > 2 or any(attempt.get("attempt", 0) > 2 for attempt in attempts):
            add(run, "UNEXPECTED_RETRY_PATTERN", "WARNING", "reliability", "SUSPICIOUS", "LLM retry attempts exceed the configured bounded retry policy.", attempts, run_events)
        if len(attempts) >= 2 and all(attempt.get("status") == "ERROR" for attempt in attempts):
            add(run, "LLM_RETRIES_EXHAUSTED", "ERROR", "llm", "CONFIRMED", "All recorded LLM attempts failed.", attempts, run_events)

        candidates = run.get("candidate_evaluations") or []
        if candidates and final_status not in {"RECOMMENDED", "NO_CHANGE", "REJECTED", "INCONCLUSIVE", "FAILED", "BUSY", "TIMEOUT", "RATE_LIMITED", "RATE_LIMIT_ERROR"}:
            add(run, "UNEXPECTED_FINAL_STATUS", "WARNING", "orchestration", "INCONCLUSIVE", "Candidate evaluations are present with an unrecognized final status.", final_status, run_events)
        recommended_sql = (run.get("final_output") or {}).get("recommended_candidate")
        for index, candidate in enumerate(candidates, 1):
            sql = candidate.get("candidate_sql")
            safety = candidate.get("safety_validation") or {}
            correctness = candidate.get("correctness") or {}
            benchmark = candidate.get("benchmark") or {}
            candidate_events = [event for event in run_events if _event_mentions_sql(event, sql)]
            if safety.get("status") == "REJECTED":
                add(run, "CANDIDATE_SAFETY_FAILED", "ERROR", "candidate_safety", "CONFIRMED", f"Candidate {index} failed deterministic safety validation.", safety, candidate_events)
            plan_failed = any(event.get("event_type") == "EXPLAIN_EXECUTED" and event.get("status") == "ERROR" and "candidate" in str(event.get("stage", "")) for event in run_events)
            compare_failed = any(
                event.get("event_type") == "EQUIVALENCE_CHECK"
                and event.get("status") == "ERROR"
                and _event_mentions_sql(event, sql)
                for event in run_events
            )
            if safety.get("status") == "PASSED" and (plan_failed or compare_failed or (candidate.get("candidate_execution_plan") is None and correctness.get("status") == "INCONCLUSIVE")):
                add(run, "CANDIDATE_EXECUTION_FAILED", "ERROR", "candidate_execution", "CONFIRMED" if plan_failed or compare_failed else "INCONCLUSIVE", f"Candidate {index} failed or is missing execution validation.", candidate.get("candidate_execution_plan") or "candidate plan/result execution failed or missing", candidate_events)
            if correctness.get("status") == "NOT_EQUIVALENT":
                add(run, "CANDIDATE_NOT_EQUIVALENT", "ERROR", "equivalence", "CONFIRMED", f"Candidate {index} returned non-equivalent results.", correctness, candidate_events)
            if correctness.get("status") not in {"EQUIVALENT", "NOT_EQUIVALENT", "INCONCLUSIVE"}:
                add(run, "EQUIVALENCE_OUTCOME_MISSING", "WARNING", "equivalence", "INCONCLUSIVE", f"Candidate {index} has no recognized equivalence outcome.", correctness, candidate_events)
            medians = benchmark.get("median_execution_ms") or {}
            original_ms, candidate_ms = medians.get("original"), medians.get("candidate")
            if correctness.get("status") == "EQUIVALENT" and isinstance(original_ms, (int, float)) and isinstance(candidate_ms, (int, float)) and candidate_ms > original_ms:
                add(run, "CANDIDATE_SLOWER", "WARNING", "performance", "CONFIRMED", f"Equivalent candidate {index} has a slower median execution time than the original.", {"original_median_ms": original_ms, "candidate_median_ms": candidate_ms}, candidate_events)
            if correctness.get("status") == "EQUIVALENT" and isinstance(benchmark, dict):
                repetitions = benchmark.get("repetitions", 0)
                if repetitions < minimum_benchmark_repetitions:
                    add(run, "BENCHMARK_MEASUREMENTS_INSUFFICIENT", "WARNING", "benchmark", "INCONCLUSIVE", f"Candidate {index} has {repetitions} measured repetitions; {minimum_benchmark_repetitions} are configured.", {"repetitions": repetitions, "required": minimum_benchmark_repetitions}, candidate_events)
            if recommended_sql and recommended_sql == sql:
                if correctness.get("status") != "EQUIVALENT":
                    add(run, "RECOMMENDED_WITHOUT_EQUIVALENCE", "ERROR", "recommendation", "CONFIRMED", "A candidate was recommended without a passing equivalence check.", correctness, candidate_events)
                if benchmark.get("status") != "IMPROVED" or benchmark.get("repetitions", 0) < minimum_benchmark_repetitions:
                    add(run, "RECOMMENDED_WITHOUT_BENCHMARK", "ERROR", "recommendation", "CONFIRMED", "A candidate was recommended without sufficient successful benchmark evidence.", benchmark, candidate_events)
            _check_candidate_references(run, candidate, metadata, add, candidate_events)
            _check_redundant_index_advice(run, candidate, diagnosis, metadata, add, candidate_events)

        if final_status == "RECOMMENDED" and recommended_sql and not any(item.get("candidate_sql") == recommended_sql for item in candidates):
            add(run, "RECOMMENDED_CANDIDATE_NOT_RECORDED", "ERROR", "recommendation", "CONFIRMED", "Recommended SQL is absent from candidate evaluations.", recommended_sql, run_events)

        counts: dict[str, int] = {}
        operation_counts: dict[str, int] = {}
        for event in run_events:
            event_type = event.get("event_type")
            counts[event_type] = counts.get(event_type, 0) + 1
            op = (event.get("details") or {}).get("name")
            if op:
                operation_counts[op] = operation_counts.get(op, 0) + 1
        allowed_calls = {
            "get_schema_metadata": 1,
            "get_query_plan": 1,
            "get_database_info": 1,
            "inspect_candidate": len(candidates),
            "get_candidate_execution_plan": len(candidates),
            "compare_query_results": len(candidates),
            "benchmark_queries": len(candidates),
        }
        for op, allowed in allowed_calls.items():
            if operation_counts.get(op, 0) > allowed:
                add(run, "DUPLICATE_TOOL_CALL", "WARNING", "orchestration", "SUSPICIOUS", f"Tool {op} was called more times than the run's candidate count allows.", {"actual": operation_counts[op], "allowed": allowed}, run_events)
        if counts.get("LLM_REQUEST", 0) > 1 or counts.get("LLM_RESPONSE", 0) > 1:
            add(run, "EXCESSIVE_LLM_CALLS", "WARNING", "orchestration", "SUSPICIOUS", "More than one LLM request/response was recorded for a single run.", {"requests": counts.get("LLM_REQUEST", 0), "responses": counts.get("LLM_RESPONSE", 0)}, run_events)

    return {
        "evaluation_id": evaluation_id,
        "finding_count": len(findings),
        "findings": findings,
        "classification_counts": _count_by(findings, "classification"),
        "severity_counts": _count_by(findings, "severity"),
        "category_counts": _count_by(findings, "category"),
    }


def analyze_evaluation(evaluation_dir: Path, *, minimum_benchmark_repetitions: int = 5) -> dict:
    evaluation_dir = Path(evaluation_dir)
    metadata = _read_json(evaluation_dir / "evaluation_metadata.json") or {}
    runs, run_errors = read_jsonl(evaluation_dir / "runs.jsonl")
    events, event_errors = read_jsonl(evaluation_dir / "events.jsonl")
    evaluation_id = metadata.get("evaluation_id") or evaluation_dir.name
    return analyze_records(
        runs,
        events,
        evaluation_id=evaluation_id,
        minimum_benchmark_repetitions=minimum_benchmark_repetitions,
        log_errors=run_errors + event_errors,
    )


def _check_candidate_references(run, candidate, metadata, add, refs):
    safety = candidate.get("safety_validation") or {}
    columns_meta = metadata.get("columns") or []
    tables = {item.get("table", "").lower() for item in columns_meta}
    columns_by_table: dict[str, set[str]] = {}
    for item in columns_meta:
        columns_by_table.setdefault(item.get("table", "").lower(), set()).add(item.get("name", "").lower())
    aliases = {str(alias).lower(): str(table).lower() for alias, table in (safety.get("aliases") or {}).items()}
    unavailable = []
    for reference in safety.get("columns") or []:
        parts = reference.split(".")
        column = parts[-1].strip('"').lower()
        if column == "*" or not column:
            continue
        if len(parts) > 1:
            qualifier = parts[-2].strip('"').lower()
            table = aliases.get(qualifier, qualifier)
            if table not in tables or column not in columns_by_table.get(table, set()):
                unavailable.append(reference)
        elif not any(column in values for values in columns_by_table.values()):
            try:
                tree = parse_one(candidate.get("candidate_sql", ""), read="postgres")
                projection_aliases = {node.alias.lower() for node in tree.find_all(exp.Alias) if node.alias}
            except Exception:
                projection_aliases = set()
            if column not in projection_aliases:
                unavailable.append(reference)
    unknown_tables = set(table.lower() for table in safety.get("tables") or []) - tables
    if unknown_tables:
        unavailable.extend(sorted(unknown_tables))
    if unavailable:
        metadata_complete = bool(columns_meta) and not (set(safety.get("tables") or []) - tables)
        plan_succeeded = (candidate.get("candidate_execution_plan") or {}).get("status") == "OK"
        if plan_succeeded:
            add(run, "CANDIDATE_SCHEMA_METADATA_CONFLICT", "WARNING", "candidate_schema", "SUSPICIOUS", "Candidate references are absent from captured metadata even though PostgreSQL accepted its execution plan.", sorted(set(unavailable)), refs, "Refresh the metadata snapshot and compare it with the candidate plan before drawing a conclusion.")
        else:
            add(run, "CANDIDATE_REFERENCES_UNAVAILABLE_SCHEMA", "ERROR" if metadata_complete else "WARNING", "candidate_schema", "CONFIRMED" if metadata_complete else "INCONCLUSIVE", "Candidate references a table or column absent from retrieved PostgreSQL metadata.", sorted(set(unavailable)), refs, "Compare candidate references with the live schema and its EXPLAIN error.")


def _check_redundant_index_advice(run, candidate, diagnosis, metadata, add, refs):
    text = " ".join(str(value) for value in (diagnosis.get("diagnosis", ""), candidate.get("expected_effect", ""), candidate.get("candidate_sql", ""))).lower()
    if not re.search(r"\b(create|add|build|recommend|create a)\b.{0,50}\bindex\b|\bindex\b.{0,50}\b(create|add|build|recommend)\b", text):
        return
    indexes = metadata.get("indexes") or []
    present = [index.get("name") for index in indexes if index.get("name", "").lower() in text]
    if present:
        add(run, "INDEX_ADVICE_MAY_BE_REDUNDANT", "WARNING", "metadata", "SUSPICIOUS", "The diagnosis appears to recommend an index already present in retrieved metadata.", present, refs, "Check whether the existing index matches the suggested columns, order, and predicate.")


def _run_tool_output(run: dict, name: str):
    for event in run.get("events", []):
        if event.get("name") == name:
            return event.get("output") or {}
    return {}


def _event_mentions_sql(event: dict, sql: str | None) -> bool:
    if not sql:
        return False
    details = event.get("details") or {}
    input_data = details.get("input") or {}
    return input_data.get("sql") == sql or input_data.get("candidate_sql") == sql or (event.get("run_id") is not None and sql in json.dumps(details, default=str))


def _count_by(findings: list[dict], key: str) -> dict[str, int]:
    result: dict[str, int] = {}
    for finding in findings:
        value = finding.get(key, "UNKNOWN")
        result[value] = result.get(value, 0) + 1
    return result


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-id", required=True)
    parser.add_argument("--log-dir", type=Path, default=Path("logs"))
    parser.add_argument("--minimum-benchmark-repetitions", type=int, default=5)
    args = parser.parse_args(argv)
    directory = args.log_dir / "evaluations" / args.evaluation_id
    result = analyze_evaluation(directory, minimum_benchmark_repetitions=args.minimum_benchmark_repetitions)
    (directory / "diagnostic_findings.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("evaluation_id", "finding_count", "severity_counts", "category_counts")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
