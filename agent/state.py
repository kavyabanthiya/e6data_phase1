"""Per-run state and append-safe JSONL trace writing."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import time
import uuid

from evaluation.event_log import append_event, append_jsonl, canonical_event_type
from tools.database import ToolError

class RunTrace:
    def __init__(
        self,
        sql: str,
        model: str,
        provider: str = "groq",
        query_id: str | None = None,
        *,
        evaluation_id: str | None = None,
        run_id: str | None = None,
        log_dir: str | Path | None = None,
    ):
        self.started = time.perf_counter()
        self.run_id = run_id or str(uuid.uuid4())
        self.evaluation_id = evaluation_id
        self.log_dir = Path(log_dir or os.environ.get("LOG_DIR", "logs"))
        self.record = {
            "run_id": self.run_id,
            "evaluation_id": evaluation_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "input": sql,
            "query_id": query_id,
            "original_sql": sql,
            "retrieved_metadata": None,
            "original_execution_plan": None,
            "llm_diagnosis": None,
            "candidate_evaluations": [],
            "final_status": None,
            "recommendation": None,
            "errors": [],
            "logging_errors": [],
            "plan": ["parse and safety-check SQL", "retrieve schema and baseline EXPLAIN", f"diagnose with {provider}", "validate candidate results", "benchmark equivalent candidates"],
            "events": [],
            "final_output": None,
            "total_duration_ms": None,
            "token_usage": None,
            "model": model,
            "provider": "Groq API" if provider == "groq" else "Gemini Developer API",
            "provider_metadata": [],
            "postgres_version": None,
            "dataset_version": None,
        }

    def event(self, event_type: str, name: str, *, input_data=None, output=None, error=None, duration_ms=None, status="OK", metadata=None):
        canonical_type, stage = canonical_event_type(event_type, name, status)
        details = {"name": name, "input": input_data, "output": output, "metadata": metadata}
        try:
            event_record, logging_errors = append_event(
                log_dir=self.log_dir,
                evaluation_id=self.evaluation_id,
                run_id=self.run_id,
                query_id=self.record["query_id"],
                event_type=canonical_type,
                stage=stage,
                status=status,
                details=details,
                error=error,
                duration_ms=duration_ms,
            )
        except Exception as exc:  # logging must not change the result of the SQL analysis
            event_record = {"sequence": len(self.record["events"]) + 1, "event_id": str(uuid.uuid4()), "timestamp": datetime.now(timezone.utc).isoformat()}
            logging_errors = [f"Event logging failed ({type(exc).__name__})."]
        item = {
            "sequence": event_record["sequence"],
            "event_id": event_record["event_id"],
            "timestamp": event_record["timestamp"],
            "event_type": event_type,
            "name": name,
            "input": input_data,
            "output": output,
            "error": error,
            "duration_ms": duration_ms,
            "status": status,
        }
        if metadata:
            item["metadata"] = metadata
        self.record["events"].append(item)
        self.record["logging_errors"].extend(logging_errors)
        if status == "ERROR":
            try:
                _, errors = append_event(
                    log_dir=self.log_dir,
                    evaluation_id=self.evaluation_id,
                    run_id=self.run_id,
                    query_id=self.record["query_id"],
                    event_type="ERROR",
                    stage=stage,
                    status=status,
                    details={"operation_event_id": item["event_id"], "operation": name},
                    error=error,
                    duration_ms=duration_ms,
                )
                self.record["logging_errors"].extend(errors)
            except Exception as exc:
                self.record["logging_errors"].append(f"Error event logging failed ({type(exc).__name__}).")

    def transition(self, state: str):
        self.event("state_transition", state, input_data={"state": state})

    def tool(self, name: str, inputs: dict, function, *, output_summary=None):
        started = time.perf_counter()
        try:
            output = function()
        except ToolError as exc:
            self.event(
                "tool_call", name, input_data=inputs, error=exc.as_dict(),
                duration_ms=round((time.perf_counter() - started) * 1000, 3), status="ERROR",
            )
            raise
        except Exception as exc:
            error = {"code": "TOOL_FAILED", "message": f"Tool failed ({type(exc).__name__})."}
            self.event(
                "tool_call", name, input_data=inputs, error=error,
                duration_ms=round((time.perf_counter() - started) * 1000, 3), status="ERROR",
            )
            raise ToolError(error["code"], error["message"]) from exc
        safe_output = output_summary(output) if output_summary else output
        self.event(
            "tool_call", name, input_data=inputs, output=safe_output,
            duration_ms=round((time.perf_counter() - started) * 1000, 3), status="OK",
        )
        return output

    def finish(self, final_output: dict, token_usage: dict | None, *, model_calls: list[dict] | None = None):
        self.record["final_output"] = final_output
        self.record["final_status"] = final_output.get("status")
        self.record["recommendation"] = final_output.get("recommendation")
        error = final_output.get("error")
        if error:
            self.record["errors"].append(error)
        candidates = final_output.get("candidates") or []
        if candidates:
            self.record["candidate_evaluations"] = candidates
        if "diagnosis" in final_output:
            self.record["llm_diagnosis"] = {
                "decision": final_output.get("decision"),
                "diagnosis": final_output.get("diagnosis"),
                "evidence": final_output.get("evidence", []),
                "uncertainties": final_output.get("uncertainties", []),
            }
        retrieved = final_output.get("retrieved_evidence")
        if retrieved is not None:
            self.record["retrieved_metadata"] = retrieved.get("schema")
            self.record["original_execution_plan"] = retrieved.get("baseline_plan")
        for event in self.record["events"]:
            if event.get("error") and event["error"] not in self.record["errors"]:
                self.record["errors"].append(event["error"])
        self.event(
            "final_decision",
            "final_decision",
            output={"status": self.record["final_status"], "recommendation": self.record["recommendation"]},
            error=error,
            status="ERROR" if error else "OK",
        )
        self.record["total_duration_ms"] = round((time.perf_counter() - self.started) * 1000, 3)
        self.record["token_usage"] = token_usage
        self.record["provider_metadata"] = model_calls or []
        error_message = append_jsonl(self.log_dir / "runs.jsonl", self.record)
        if error_message:
            self.record["logging_errors"].append(error_message)
        if self.evaluation_id:
            error_message = append_jsonl(self.log_dir / "evaluations" / self.evaluation_id / "runs.jsonl", self.record)
            if error_message:
                self.record["logging_errors"].append(error_message)
