"""Failure-safe JSONL event writing shared by runs and evaluations."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import threading
import uuid

_lock = threading.Lock()
_sequences: dict[tuple[str, str], int] = {}
_logger = logging.getLogger(__name__)
MAX_EVENT_TEXT = 32_000

_SECRET_TEXT = re.compile(r"(?i)(\b(?:api[_-]?key|password|passwd|secret|authorization|access[_-]?token)\b\s*(?:[:=]\s*)?)(?:'[^']*'|\"[^\"]*\"|[^\s,;]+)")
_BEARER = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*")
_PROVIDER_KEY = re.compile(r"\b(?:gsk_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{30,})\b")


def sanitize(value, *, key: str = ""):
    """Redact credential-shaped fields and bound potentially large payloads."""
    key_lower = key.lower()
    if any(marker in key_lower for marker in ("api_key", "password", "passwd", "secret", "authorization", "credential")) or key_lower in {"access_token", "refresh_token", "auth_token"}:
        return "[REDACTED]" if value else value
    if isinstance(value, dict):
        return {str(k): sanitize(v, key=str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value[:200]]
    if isinstance(value, str):
        value = _BEARER.sub("Bearer [REDACTED]", value)
        value = _SECRET_TEXT.sub(r"\1[REDACTED]", value)
        value = _PROVIDER_KEY.sub("[REDACTED_API_KEY]", value)
        if len(value) > MAX_EVENT_TEXT:
            return value[:MAX_EVENT_TEXT] + "...[TRUNCATED]"
        return value
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if hasattr(value, "model_dump"):
        return sanitize(value.model_dump(mode="json"))
    return sanitize(str(value))


def canonical_event_type(event_type: str, name: str, status: str) -> tuple[str, str]:
    """Return a stable event name and stage for legacy RunTrace events."""
    normalized = name.upper()
    if event_type == "state_transition":
        mapping = {
            "RECEIVED": ("QUERY_RECEIVED", "input"),
            "PARSED": ("SQL_PARSED", "parse"),
            "CANDIDATE_GENERATED": ("STATE_TRANSITION", "candidate"),
            "COMPLETED": ("STATE_TRANSITION", "final"),
        }
        return mapping.get(normalized, ("STATE_TRANSITION", normalized.lower()))
    if event_type == "llm_request":
        return "LLM_REQUEST", "llm"
    if event_type == "llm_response":
        return "LLM_RESPONSE", "llm"
    if event_type == "tool_call":
        mapping = {
            "INSPECT_QUERY": ("SAFETY_CHECK", "safety"),
            "GET_SCHEMA_METADATA": ("METADATA_FETCH", "metadata"),
            "GET_QUERY_PLAN": ("EXPLAIN_EXECUTED", "explain"),
            "GET_CANDIDATE_EXECUTION_PLAN": ("EXPLAIN_EXECUTED", "candidate_explain"),
            "INSPECT_CANDIDATE": ("CANDIDATE_SAFETY_CHECK", "candidate_safety"),
            "COMPARE_QUERY_RESULTS": ("EQUIVALENCE_CHECK", "equivalence"),
            "BENCHMARK_QUERIES": ("BENCHMARK_EXECUTION", "benchmark"),
            "RUN_READONLY_QUERY": ("QUERY_EXECUTED", "execution"),
        }
        return mapping.get(normalized, ("TOOL_CALL", name))
    if event_type == "candidate_rejected":
        return "CANDIDATE_SAFETY_CHECK", "candidate_safety"
    return event_type.upper(), name


def append_event(
    *,
    log_dir: str | Path,
    evaluation_id: str | None,
    run_id: str | None,
    query_id: str | None,
    event_type: str,
    stage: str,
    status: str,
    details=None,
    error=None,
    duration_ms: float | None = None,
    event_id: str | None = None,
) -> tuple[dict, list[str]]:
    """Append one correlated event globally and, when applicable, per evaluation.

    File failures are returned to the caller and logged; they never change analysis status.
    """
    root = Path(log_dir)
    key = (str(root.resolve()), run_id or f"evaluation:{evaluation_id or 'none'}")
    errors: list[str] = []
    with _lock:
        sequence = _sequences.get(key)
        if sequence is None:
            sequence = _last_sequence(root / "events.jsonl", run_id, evaluation_id)
        sequence += 1
        _sequences[key] = sequence
        record = {
            "evaluation_id": evaluation_id,
            "run_id": run_id,
            "query_id": query_id,
            "event_id": event_id or str(uuid.uuid4()),
            "sequence": sequence,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "stage": stage,
            "event_type": event_type,
            "status": status,
            "duration_ms": duration_ms,
            "details": sanitize(details or {}),
            "error": sanitize(error) if error else None,
        }
        targets = [root / "events.jsonl"]
        if evaluation_id:
            targets.append(root / "evaluations" / evaluation_id / "events.jsonl")
        try:
            line = json.dumps(record, ensure_ascii=False, separators=(",", ":"), default=str) + "\n"
        except Exception as exc:
            message = f"Could not serialize event record: {type(exc).__name__}."
            errors.append(message)
            _logger.error("%s run_id=%s", message, run_id)
            record["details"] = {"logging_error": message}
            record["error"] = sanitize(error) if error else message
            line = json.dumps(record, ensure_ascii=False, separators=(",", ":"), default=str) + "\n"
        for target in targets:
            try:
                _append_line(target, line)
            except Exception as exc:
                message = f"Could not append event log {target.name}: {type(exc).__name__}."
                errors.append(message)
                _logger.error("%s run_id=%s", message, run_id)
    return record, errors


def append_jsonl(path: str | Path, record: dict) -> str | None:
    """Append a structured record; return a safe error string rather than raising."""
    try:
        line = json.dumps(sanitize(record), ensure_ascii=False, separators=(",", ":"), default=str) + "\n"
        with _lock:
            _append_line(Path(path), line)
    except Exception as exc:
        message = f"Could not append JSONL record {Path(path).name}: {type(exc).__name__}."
        _logger.error(message)
        return message
    return None


def _append_line(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
    try:
        os.write(descriptor, line.encode("utf-8"))
    finally:
        os.close(descriptor)


def _last_sequence(path: Path, run_id: str | None, evaluation_id: str | None) -> int:
    if not path.exists():
        return 0
    last = 0
    try:
        with path.open(encoding="utf-8") as file:
            for line in file:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                try:
                    record_sequence = int(record.get("sequence", 0))
                except (TypeError, ValueError):
                    continue
                if run_id and record.get("run_id") == run_id:
                    last = max(last, record_sequence)
                elif not run_id and record.get("evaluation_id") == evaluation_id and record.get("run_id") is None:
                    last = max(last, record_sequence)
    except OSError:
        return 0
    return last
