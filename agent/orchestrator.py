"""Evidence-first SQL analysis and deterministic candidate acceptance."""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from agent.llm_client import DIAGNOSIS_SCHEMA, configured_adapter, configured_model, configured_provider, LLMError, ModelCall
from agent.prompts import PROMPT_TEMPLATE_VERSION, SYSTEM_INSTRUCTION, build_diagnosis_input
from agent.state import RunTrace
from tools.benchmark import DEFAULT_REPETITIONS, benchmark_queries
from tools.database import ToolError, get_database_info
from tools.explain import get_query_plan
from tools.metadata import get_schema_metadata
from tools.parser import inspect_query, parse_readonly_select
from tools.safe_execute import compare_query_results

MAX_CANDIDATES = 2


class CandidateProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sql: str = Field(min_length=1, max_length=20_000)
    pattern: Literal["filter_predicate", "join"]
    expected_effect: str = Field(min_length=1, max_length=1_000)


class DiagnosisProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["PROPOSE", "NO_CHANGE", "INCONCLUSIVE"]
    diagnosis: str = Field(min_length=1, max_length=2_000)
    evidence: list[str] = Field(min_length=1, max_length=6)
    candidates: list[CandidateProposal] = Field(max_length=MAX_CANDIDATES)
    uncertainties: list[str] = Field(max_length=6)

    @model_validator(mode="after")
    def decision_matches_candidates(self):
        if self.decision == "PROPOSE" and not self.candidates:
            raise ValueError("PROPOSE requires at least one candidate.")
        if self.decision != "PROPOSE" and self.candidates:
            raise ValueError("Only PROPOSE may include candidates.")
        return self


def validate_diagnosis_call(function_name: str, arguments: dict) -> DiagnosisProposal:
    if function_name != "submit_diagnosis" or not isinstance(arguments, dict):
        raise ToolError("MODEL_PROTOCOL_ERROR", "The model returned an unknown or malformed diagnosis call.")
    try:
        return DiagnosisProposal.model_validate(arguments)
    except ValidationError as exc:
        raise ToolError("MODEL_PROTOCOL_ERROR", "The model returned a diagnosis outside the required schema.") from exc


def analyse_query(
    sql: str,
    *,
    query_id: str | None = None,
    evaluation_id: str | None = None,
    run_id: str | None = None,
    benchmark_repetitions: int = DEFAULT_REPETITIONS,
    log_dir: str | None = None,
    llm_adapter=None,
) -> dict:
    provider = configured_provider()
    model = configured_model()
    trace = RunTrace(sql, model, provider, query_id=query_id, evaluation_id=evaluation_id, run_id=run_id, log_dir=log_dir)
    report: dict
    token_usage = None
    model_calls: list[dict] = []

    try:
        trace.transition("RECEIVED")
        inspection = trace.tool("inspect_query", {"sql": sql}, lambda: inspect_query(sql))
        if inspection["status"] != "SUPPORTED":
            report = {"status": "UNSUPPORTED", "original_query": sql, "error": {"code": "UNSUPPORTED_SQL", "message": inspection["error"]}}
            trace.transition("UNSUPPORTED")
            return _finish(trace, report, token_usage, model_calls)
        trace.transition("PARSED")

        if llm_adapter is None and not os.environ.get("GROQ_API_KEY" if provider == "groq" else "GEMINI_API_KEY"):
            raise ToolError("CONFIGURATION_ERROR", f"{'GROQ_API_KEY' if provider == 'groq' else 'GEMINI_API_KEY'} is required for query analysis.")

        tables = inspection["tables"]
        schema = trace.tool(
            "get_schema_metadata",
            {"tables": tables},
            lambda: get_schema_metadata(tables) if tables else {"tables": [], "columns": [], "constraints": [], "indexes": [], "statistics": []},
        )
        trace.transition("METADATA_LOADED")
        plan = trace.tool("get_query_plan", {"sql": sql}, lambda: get_query_plan(sql))
        database = trace.tool("get_database_info", {}, get_database_info)
        trace.record["retrieved_metadata"] = schema
        trace.record["original_execution_plan"] = plan
        trace.record["postgres_version"] = database.get("postgres_version")
        trace.record["dataset_version"] = database.get("dataset_version")
        trace.transition("BASELINE_ANALYSED")

        prompt = build_diagnosis_input(sql, inspection, schema, plan, database)
        adapter = llm_adapter or configured_adapter(model)
        trace.event(
            "llm_request", model,
            input_data={
                "provider": provider,
                "model": model,
                "prompt_template_version": PROMPT_TEMPLATE_VERSION,
                "system_instruction": SYSTEM_INSTRUCTION,
                "contents": prompt,
                "tool_schema": DIAGNOSIS_SCHEMA,
            },
            status="REQUESTED",
        )
        try:
            call: ModelCall = adapter.diagnose(prompt)
        except LLMError as exc:
            model_calls.extend(exc.attempts)
            trace.event(
                "llm_response", model,
                input_data={"provider": provider, "model": model, "prompt_template_version": PROMPT_TEMPLATE_VERSION},
                error={"code": exc.code, "message": exc.message},
                duration_ms=sum(item.get("duration_ms", 0) for item in exc.attempts),
                status="ERROR",
                metadata={"attempts": exc.attempts},
            )
            raise ToolError(exc.code, exc.message) from exc
        finally:
            if llm_adapter is None:
                adapter.close()

        model_calls.append({
            "response_id": call.response_id,
            "model_version": call.model_version,
            "token_usage": call.token_usage,
            "attempts": call.attempts,
            "diagnostics": call.diagnostics,
        })
        token_usage = call.token_usage
        trace.event(
            "llm_response", call.model,
            input_data={"provider": provider, "model": call.model, "prompt_template_version": PROMPT_TEMPLATE_VERSION},
            output={
                "raw_response": call.raw_response,
                "parsed_response": {"function_name": call.function_name, "arguments": call.arguments},
            },
            duration_ms=sum(item.get("duration_ms", 0) for item in call.attempts),
            status="OK",
            metadata={
                "model_version": call.model_version,
                "response_id": call.response_id,
                "token_usage": call.token_usage,
                "attempts": call.attempts,
                "diagnostics": call.diagnostics,
            },
        )
        proposal = validate_diagnosis_call(call.function_name, call.arguments)
        trace.record["llm_diagnosis"] = {
            "decision": proposal.decision,
            "diagnosis": proposal.diagnosis,
            "evidence": proposal.evidence,
            "uncertainties": proposal.uncertainties,
        }
        trace.transition("DIAGNOSED")

        if proposal.decision == "NO_CHANGE":
            report = _base_report(sql, proposal, schema, plan)
            report.update(status="NO_CHANGE", recommendation="No evidence-backed rewrite is justified.", candidates=[])
            trace.transition("COMPLETED")
            return _finish(trace, report, token_usage, model_calls)
        if proposal.decision == "INCONCLUSIVE":
            report = _base_report(sql, proposal, schema, plan)
            report.update(status="INCONCLUSIVE", recommendation="The retrieved evidence is insufficient to recommend a rewrite.", candidates=[])
            trace.transition("COMPLETED")
            return _finish(trace, report, token_usage, model_calls)

        trace.event(
            "candidate_generated",
            "candidate_generated",
            output={"candidates": [candidate.model_dump(mode="json") for candidate in proposal.candidates]},
        )
        trace.transition("CANDIDATE_GENERATED")
        candidate_results = []
        for candidate in proposal.candidates:
            result = _validate_candidate(sql, candidate, inspection["tables"], trace, benchmark_repetitions)
            candidate_results.append(result)
        validated_improvements = [
            item for item in candidate_results
            if item.get("correctness", {}).get("status") == "EQUIVALENT"
            and item.get("benchmark", {}).get("status") == "IMPROVED"
        ]
        if validated_improvements:
            selected = max(validated_improvements, key=lambda item: item["benchmark"].get("median_improvement_fraction", 0))
            report = _base_report(sql, proposal, schema, plan)
            report.update(
                status="RECOMMENDED",
                recommendation="Review the validated candidate before use.",
                recommended_candidate=selected["candidate_sql"],
                candidates=candidate_results,
            )
        elif any(
            item.get("correctness", {}).get("status") == "INCONCLUSIVE"
            or (
                item.get("correctness", {}).get("status") == "EQUIVALENT"
                and item.get("benchmark", {}).get("status") == "INCONCLUSIVE"
            )
            for item in candidate_results
        ):
            report = _base_report(sql, proposal, schema, plan)
            report.update(status="INCONCLUSIVE", recommendation="No candidate could be fully validated and benchmarked.", candidates=candidate_results)
        elif any(item.get("correctness", {}).get("status") == "EQUIVALENT" for item in candidate_results) and all(
            item.get("benchmark", {}).get("status") == "NO_CHANGE"
            for item in candidate_results
            if item.get("correctness", {}).get("status") == "EQUIVALENT"
        ):
            report = _base_report(sql, proposal, schema, plan)
            report.update(status="NO_CHANGE", recommendation="Candidates were equivalent, but measured improvement was not reliable.", candidates=candidate_results)
        else:
            report = _base_report(sql, proposal, schema, plan)
            report.update(status="REJECTED", recommendation="No candidate passed correctness validation.", candidates=candidate_results)
        trace.transition("COMPLETED")
        return _finish(trace, report, token_usage, model_calls)

    except ToolError as exc:
        if exc.code in {"RATE_LIMIT_ERROR", "RATE_LIMITED", "TIMEOUT", "BUSY"}:
            status = exc.code
        elif exc.code in {"CONFIGURATION_ERROR", "MODEL_ERROR", "MODEL_PROTOCOL_ERROR", "DATABASE_CONFIGURATION_ERROR", "DATABASE_UNAVAILABLE", "DATABASE_QUERY_FAILED"}:
            status = "FAILED"
        else:
            status = "INCONCLUSIVE"
        report = {"status": status, "original_query": sql, "error": exc.as_dict(), "recommendation": "No candidate is recommended."}
        trace.transition(status)
        return _finish(trace, report, token_usage, model_calls)
    except Exception as exc:
        report = {
            "status": "FAILED",
            "original_query": sql,
            "error": {"code": "INTERNAL_ERROR", "message": f"Analysis failed ({type(exc).__name__})."},
            "recommendation": "No candidate is recommended.",
        }
        trace.transition("FAILED")
        return _finish(trace, report, token_usage, model_calls)


def _validate_candidate(
    original_sql: str,
    candidate: CandidateProposal,
    original_tables: list[str],
    trace: RunTrace,
    benchmark_repetitions: int,
) -> dict:
    result = {
        "candidate_sql": candidate.sql,
        "pattern": candidate.pattern,
        "expected_effect": candidate.expected_effect,
        "safety_validation": {"status": "PENDING"},
        "candidate_execution_plan": None,
        "correctness": {"status": "INCONCLUSIVE", "reason": "Candidate has not been checked."},
        "benchmark": {"status": "INCONCLUSIVE", "reason": "Candidate has not been benchmarked."},
    }
    trace.record["candidate_evaluations"].append(result)
    inspection = trace.tool("inspect_candidate", {"sql": candidate.sql}, lambda: inspect_query(candidate.sql))
    if inspection["status"] != "SUPPORTED":
        result["safety_validation"] = {"status": "REJECTED", "reason": inspection.get("error", "Candidate SQL is unsupported.")}
        result["correctness"] = {"status": "NOT_EQUIVALENT", "reason": inspection.get("error", "Candidate SQL is unsupported.")}
        trace.event("candidate_rejected", "inspect_candidate", input_data={"sql": candidate.sql}, error=result["correctness"], status="REJECTED")
        return result
    extra_tables = sorted(set(inspection["tables"]) - set(original_tables))
    if extra_tables:
        result["safety_validation"] = {"status": "REJECTED", "reason": "Candidate introduces tables absent from the original query.", "extra_tables": extra_tables}
        result["correctness"] = {"status": "NOT_EQUIVALENT", "reason": "Candidate introduces tables absent from the original query.", "extra_tables": extra_tables}
        trace.event("candidate_rejected", "inspect_candidate", input_data={"sql": candidate.sql}, error=result["correctness"], status="REJECTED")
        return result

    result["safety_validation"] = {
        "status": "PASSED",
        "statement_type": inspection["statement_type"],
        "tables": inspection["tables"],
        "columns": inspection["columns"],
        "aliases": inspection["aliases"],
    }
    candidate_plan = trace.tool(
        "get_candidate_execution_plan",
        {"sql": candidate.sql},
        lambda: get_query_plan(candidate.sql),
    )
    result["candidate_execution_plan"] = candidate_plan

    correctness = trace.tool(
        "compare_query_results",
        {"original_sql": original_sql, "candidate_sql": candidate.sql},
        lambda: compare_query_results(original_sql, candidate.sql),
    )
    result["correctness"] = correctness
    trace.transition("VALIDATED")
    if correctness["status"] != "EQUIVALENT":
        trace.event("candidate_rejected", "compare_query_results", input_data={"candidate_sql": candidate.sql}, error=correctness, status="REJECTED")
        return result
    benchmark = trace.tool(
        "benchmark_queries",
        {"queries": [original_sql, candidate.sql], "repetitions": benchmark_repetitions},
        lambda: benchmark_queries([original_sql, candidate.sql], repetitions=benchmark_repetitions),
    )
    result["benchmark"] = benchmark
    trace.transition("BENCHMARKED")
    return result


def _base_report(sql: str, proposal: DiagnosisProposal, schema: dict, plan: dict) -> dict:
    return {
        "decision": proposal.decision,
        "original_query": sql,
        "diagnosis": proposal.diagnosis,
        "evidence": proposal.evidence,
        "uncertainties": proposal.uncertainties,
        "retrieved_evidence": {"schema": schema, "baseline_plan": plan},
    }


def _finish(trace: RunTrace, report: dict, token_usage: dict | None, model_calls: list[dict]) -> dict:
    trace.finish(report, token_usage, model_calls=model_calls)
    return {"run_id": trace.run_id, "report": report}
