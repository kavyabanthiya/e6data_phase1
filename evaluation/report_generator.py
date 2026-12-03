"""Machine-readable summaries and reviewer-friendly Markdown reports."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re


def build_evaluation_summary(metadata: dict, runs: list[dict], events: list[dict], diagnostics: dict) -> dict:
    def run_status(run):
        return run.get("final_status") or (run.get("final_output") or {}).get("status") or "UNKNOWN"

    latest_by_query = {}
    for run in runs:
        query_id = run.get("query_id")
        if not query_id:
            continue
        previous = latest_by_query.get(query_id)
        if previous is None or str(run.get("timestamp", "")) >= str(previous.get("timestamp", "")):
            latest_by_query[query_id] = run
    latest_runs = list(latest_by_query.values())
    latest_statuses = [run_status(run) for run in latest_runs]
    historical_statuses = [run_status(run) for run in runs if run.get("query_id")]
    candidates = [candidate for run in latest_runs for candidate in (run.get("candidate_evaluations") or [])]
    historical_candidates = [candidate for run in runs for candidate in (run.get("candidate_evaluations") or [])]
    candidate_failures = sum(
        1 for candidate in candidates
        if candidate.get("candidate_execution_plan") is None and (candidate.get("safety_validation") or {}).get("status") == "PASSED"
    )
    equivalence_failures = sum(1 for candidate in candidates if (candidate.get("correctness") or {}).get("status") == "NOT_EQUIVALENT")
    regressions = sum(1 for finding in diagnostics.get("findings", []) if finding.get("category") == "performance" and finding.get("classification") == "CONFIRMED")
    improvements = sum(
        1 for candidate in candidates
        if (candidate.get("correctness") or {}).get("status") == "EQUIVALENT"
        and (candidate.get("benchmark") or {}).get("status") == "IMPROVED"
    )
    timeouts = sum(1 for run in runs if (run.get("final_status") or "") == "TIMEOUT" or any(error.get("code") == "TIMEOUT" for error in run.get("errors", []) if isinstance(error, dict)))
    errors = sum(1 for run in runs if (run.get("final_status") or "") in {"FAILED", "BUSY", "RATE_LIMITED", "RATE_LIMIT_ERROR", "TIMEOUT"})
    attempted_ids = {
        event.get("query_id")
        for event in events
        if event.get("event_type") == "QUERY_STARTED"
    }
    by_status = {status: latest_statuses.count(status) for status in sorted(set(latest_statuses))}
    historical_by_status = {status: historical_statuses.count(status) for status in sorted(set(historical_statuses))}
    suite_ids = set(metadata.get("query_ids") or [])
    successful = {"RECOMMENDED", "NO_CHANGE", "REJECTED", "INCONCLUSIVE"}
    failed = {"FAILED", "BUSY", "TIMEOUT", "MODEL_ERROR", "MODEL_PROTOCOL_ERROR", "RATE_LIMITED", "RATE_LIMIT_ERROR"}
    deferred = {
        run.get("query_id") for run in latest_runs
        if run_status(run) in {"RATE_LIMIT_ERROR", "RATE_LIMITED", "DEFERRED"}
        or any(isinstance(attempt, dict) and attempt.get("deferred") for item in (run.get("provider_metadata") or []) for attempt in (item.get("attempts") or []))
    }
    latest_ids = set(latest_by_query)
    pending = suite_ids - latest_ids if suite_ids else set()
    manual = sorted({finding.get("query_id") for finding in diagnostics.get("findings", []) if finding.get("query_id")})
    return {
        "evaluation_id": metadata.get("evaluation_id"),
        "created_at": metadata.get("created_at"),
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "resumed": bool(metadata.get("resumed")),
        "resume_count": metadata.get("resume_count", 0),
        "query_suite": {
            "version": metadata.get("query_suite_version"),
            "snapshot_path": metadata.get("snapshot_path"),
            "snapshot_sha256": metadata.get("snapshot_sha256"),
            "catalog_count": metadata.get("query_suite_count", 0),
        },
        "queries_attempted": len(attempted_ids),
        "queries_completed": sum(status in successful for status in latest_statuses),
        "queries_failed": sum(status in failed for status in latest_statuses if status not in {"RATE_LIMIT_ERROR", "RATE_LIMITED"}),
        "queries_deferred": len(deferred),
        "queries_pending": len(pending),
        "run_count": len(runs),
        "historical_run_count": len(runs),
        "status_counts": {
            "RECOMMENDED": by_status.get("RECOMMENDED", 0),
            "NO_CHANGE": by_status.get("NO_CHANGE", 0),
            "REJECTED": by_status.get("REJECTED", 0),
            "INCONCLUSIVE": by_status.get("INCONCLUSIVE", 0),
            "other": {key: value for key, value in by_status.items() if key not in {"RECOMMENDED", "NO_CHANGE", "REJECTED", "INCONCLUSIVE"}},
        },
        "latest_status_counts": by_status,
        "historical_status_counts": historical_by_status,
        "historical_candidate_count": len(historical_candidates),
        "candidate_count": len(candidates),
        "candidate_execution_failures": candidate_failures,
        "equivalence_failures": equivalence_failures,
        "performance_regressions": regressions,
        "successful_measured_improvements": improvements,
        "timeouts": timeouts,
        "other_errors": errors - timeouts,
        "diagnostics": diagnostics,
        "queries_requiring_manual_investigation": manual,
        "query_results": [
            {"query_id": run.get("query_id"), "run_id": run.get("run_id"), "status": run_status(run)}
            for run in sorted(latest_runs, key=lambda item: str(item.get("query_id", "")))
        ],
    }


def write_summary(evaluation_dir: Path, summary: dict) -> Path:
    path = Path(evaluation_dir) / "evaluation_summary.json"
    _atomic_write(path, json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n")
    return path


def render_markdown(summary: dict) -> str:
    suite = summary.get("query_suite", {})
    statuses = summary.get("status_counts", {})
    diagnostics = summary.get("diagnostics", {})
    lines = [
        "# SQL Optimisation Evaluation Report",
        "",
        f"- **Evaluation ID:** `{summary.get('evaluation_id')}`",
        f"- **Completed:** {summary.get('completed_at') or 'in progress'}",
        f"- **Query suite version:** `{suite.get('version')}` ({suite.get('catalog_count', 0)} queries)",
        f"- **Suite snapshot SHA-256:** `{suite.get('snapshot_sha256')}`",
        f"- **Resumed evaluation:** {'yes' if summary.get('resumed') else 'no'} (resume count: {summary.get('resume_count', 0)})",
        "",
        "## Evaluation totals",
        "",
        f"- Queries attempted: **{summary.get('queries_attempted', 0)}**",
        f"- Queries completed: **{summary.get('queries_completed', 0)}**",
        f"- Queries failed: **{summary.get('queries_failed', 0)}**",
        f"- Queries deferred: **{summary.get('queries_deferred', 0)}**",
        f"- Queries pending: **{summary.get('queries_pending', 0)}**",
        f"- Historical run records: **{summary.get('historical_run_count', summary.get('run_count', 0))}**",
        f"- Candidate rewrites evaluated: **{summary.get('candidate_count', 0)}**",
        "",
        "| Outcome | Count |",
        "|---|---:|",
        f"| RECOMMENDED | {statuses.get('RECOMMENDED', 0)} |",
        f"| NO_CHANGE | {statuses.get('NO_CHANGE', 0)} |",
        f"| REJECTED | {statuses.get('REJECTED', 0)} |",
        f"| INCONCLUSIVE | {statuses.get('INCONCLUSIVE', 0)} |",
        f"| Other outcomes | {sum((statuses.get('other') or {}).values())} |",
        "",
        "## Candidate validation and performance",
        "",
        f"- Candidate execution failures: **{summary.get('candidate_execution_failures', 0)}**",
        f"- Equivalence failures: **{summary.get('equivalence_failures', 0)}**",
        f"- Performance regressions: **{summary.get('performance_regressions', 0)}**",
        f"- Successful measured improvements: **{summary.get('successful_measured_improvements', 0)}**",
        f"- Timeouts: **{summary.get('timeouts', 0)}**",
        f"- Other errors: **{summary.get('other_errors', 0)}**",
        "",
        "## Potential diagnostic findings",
        "",
        f"Total potential findings: **{diagnostics.get('finding_count', 0)}**",
    ]
    findings = diagnostics.get("findings", [])
    if findings:
        for severity in ("ERROR", "WARNING", "INFO"):
            severity_findings = [finding for finding in findings if finding.get("severity") == severity]
            if not severity_findings:
                continue
            lines.extend(["", f"### {severity}"])
            for category in sorted({finding.get("category", "other") for finding in severity_findings}):
                lines.extend(["", f"#### {category.replace('_', ' ').title()}"])
                for finding in (item for item in severity_findings if item.get("category") == category):
                    evidence = "; ".join(str(item) for item in (finding.get("evidence") or [])[:2]).replace("\n", " ")
                    run_reference = finding.get("run_id") or "no run ID"
                    lines.append(f"- **{finding.get('finding_id')}** — query `{finding.get('query_id') or 'no query ID'}`, run `{run_reference}` ({finding.get('classification')}): {finding.get('description')}")
                    if evidence:
                        lines.append(f"  Evidence: {evidence}")
                    event_refs = (finding.get("event_refs") or [])[:3]
                    if event_refs:
                        lines.append(f"  Event IDs: {', '.join(event_refs)}")
                    if finding.get("suggested_investigation"):
                        lines.append(f"  Investigate: {finding['suggested_investigation']}")
    else:
        lines.append("No potential diagnostic findings were detected from the available traces.")
    lines.extend(["", "### Finding counts", ""])
    for title, key in (("Severity", "severity_counts"), ("Category", "category_counts")):
        lines.append(f"**{title}:**")
        counts = diagnostics.get(key, {}) or {}
        if counts:
            lines.extend(f"- {name}: {count}" for name, count in sorted(counts.items()))
        else:
            lines.append("- None")
        lines.append("")
    manual = summary.get("queries_requiring_manual_investigation", [])
    lines.append("## Queries requiring manual investigation")
    lines.append("")
    if manual:
        lines.extend(f"- `{query_id}`" for query_id in manual)
    else:
        lines.append("None identified by deterministic checks.")
    lines.extend([
        "",
        "> Findings are evidence-based signals, not automatic declarations of agent correctness or confirmed bugs. Confirm suspicious or inconclusive cases by inspecting the linked run and event traces.",
        "",
    ])
    return "\n".join(lines)


def generate_report(evaluation_dir: Path, summary: dict, report_root: Path = Path("reports/evaluation_report.md")) -> tuple[Path, Path]:
    evaluation_dir = Path(evaluation_dir)
    root_report = Path(report_root)
    report_text = render_markdown(summary)
    eval_report = evaluation_dir / "evaluation_report.md"
    _atomic_write(eval_report, report_text)
    versioned_report = root_report.parent / "evaluations" / str(summary.get("evaluation_id")) / "evaluation_report.md"
    _atomic_write(versioned_report, report_text)
    if root_report.exists():
        previous = root_report.read_text(encoding="utf-8")
        match = re.search(r"\*\*Evaluation ID:\*\* `([^`]+)`", previous)
        previous_id = match.group(1) if match else None
        archive_dir = root_report.parent / "evaluations" / (previous_id or ("archived-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")))
        archive_path = archive_dir / "evaluation_report.md"
        if not archive_path.exists():
            _atomic_write(archive_path, previous)
    _atomic_write(root_report, report_text)
    return eval_report, root_report


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)
