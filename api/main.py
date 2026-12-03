from contextlib import asynccontextmanager
import time
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from threading import BoundedSemaphore

from agent.orchestrator import analyse_query
from agent.llm_client import configured_model, configured_provider
from agent.state import RunTrace
from database.query_suite import QuerySuiteError, get_suite_query, load_query_suite
from tools.database import ToolError, close_pool, get_database_info, pooled_connection
from tools.explain import get_query_plan
from tools.metadata import get_schema_metadata
from tools.parser import inspect_query
from tools.safe_execute import run_readonly_query

MAX_IN_FLIGHT = 2
_analysis_slots = BoundedSemaphore(MAX_IN_FLIGHT)


@asynccontextmanager
async def lifespan(_app):
    yield
    close_pool()


app = FastAPI(title="SQL Query Optimisation Agent", version="0.1.0", lifespan=lifespan)


class AnalyseRequest(BaseModel):
    sql: str = Field(min_length=1, max_length=20_000)

    @field_validator("sql")
    @classmethod
    def sql_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("SQL must not be blank.")
        return value


@app.get("/query-suite")
def query_suite() -> JSONResponse:
    try:
        queries = load_query_suite()
    except QuerySuiteError as exc:
        return JSONResponse(status_code=500, content={"status": "QUERY_SUITE_ERROR", "error": str(exc)})
    return JSONResponse({"version": 1, "count": len(queries), "queries": queries})


@app.post("/query-suite/{query_id}/execute")
def execute_query_suite_entry(query_id: str) -> JSONResponse:
    try:
        query = get_suite_query(query_id)
    except KeyError:
        return JSONResponse(status_code=404, content={"status": "NOT_FOUND", "error": {"code": "UNKNOWN_QUERY_ID", "message": "No query with that ID exists in the query suite."}})
    except QuerySuiteError as exc:
        return JSONResponse(status_code=500, content={"status": "QUERY_SUITE_ERROR", "error": {"code": "QUERY_SUITE_ERROR", "message": str(exc)}})

    trace = RunTrace(query["sql"], configured_model(), configured_provider(), query_id=query_id)
    trace.transition("RECEIVED")
    try:
        inspection = trace.tool("inspect_query", {"sql": query["sql"]}, lambda: inspect_query(query["sql"]))
        schema = trace.tool("get_schema_metadata", {"tables": inspection["tables"]}, lambda: get_schema_metadata(inspection["tables"]))
        plan = trace.tool("get_query_plan", {"sql": query["sql"]}, lambda: get_query_plan(query["sql"]))
        database = trace.tool("get_database_info", {}, get_database_info)
        trace.record["retrieved_metadata"] = schema
        trace.record["original_execution_plan"] = plan
        trace.record["postgres_version"] = database.get("postgres_version")
        trace.record["dataset_version"] = database.get("dataset_version")
        trace.transition("BASELINE_ANALYSED")
        started = time.perf_counter()
        result = trace.tool(
            "run_readonly_query",
            {"query_id": query_id, "max_rows": 100},
            lambda: run_readonly_query(query["sql"], max_rows=100),
            output_summary=lambda output: {key: output[key] for key in ("status", "columns", "column_types", "row_count", "truncated")},
        )
        duration_ms = round((time.perf_counter() - started) * 1000, 3)
        report = {
            "status": "EXECUTED",
            "query_id": query_id,
            "original_query": query["sql"],
            "execution": {"columns": result["columns"], "column_types": result["column_types"], "row_count": result["row_count"], "truncated": result["truncated"], "duration_ms": duration_ms},
        }
        trace.transition("COMPLETED")
        trace.finish(report, None)
        return JSONResponse(jsonable_encoder({"run_id": trace.run_id, "query": {key: query[key] for key in ("id", "category", "difficulty", "description")}, "result": result}))
    except ToolError as exc:
        report = {"status": "FAILED", "query_id": query_id, "original_query": query["sql"], "error": exc.as_dict()}
        trace.transition("FAILED")
        trace.finish(report, None)
        status_code = 503 if exc.code in {"BUSY", "DATABASE_UNAVAILABLE", "TIMEOUT"} else 500
        return JSONResponse(status_code=status_code, content=jsonable_encoder({"run_id": trace.run_id, "report": report}))


@app.post("/query-suite/{query_id}/analyse")
def analyse_query_suite_entry(query_id: str) -> JSONResponse:
    try:
        query = get_suite_query(query_id)
    except KeyError:
        return JSONResponse(status_code=404, content={"status": "NOT_FOUND", "error": {"code": "UNKNOWN_QUERY_ID", "message": "No query with that ID exists in the query suite."}})
    except QuerySuiteError as exc:
        return JSONResponse(status_code=500, content={"status": "QUERY_SUITE_ERROR", "error": {"code": "QUERY_SUITE_ERROR", "message": str(exc)}})
    if not _try_acquire_slot():
        trace = RunTrace(query["sql"], configured_model(), configured_provider(), query_id=query_id)
        trace.transition("RECEIVED")
        report = {"status": "BUSY", "query_id": query_id, "original_query": query["sql"], "error": {"code": "BUSY", "message": "The analysis service is at capacity. Retry shortly."}}
        trace.transition("BUSY")
        trace.finish(report, None)
        return JSONResponse(status_code=503, content={"run_id": trace.run_id, "report": report})
    try:
        result = analyse_query(query["sql"], query_id=query_id)
    finally:
        _analysis_slots.release()
    error_code = result["report"].get("error", {}).get("code")
    status_code = {"BUSY": 503, "RATE_LIMITED": 429, "TIMEOUT": 504, "DATABASE_UNAVAILABLE": 503, "CONFIGURATION_ERROR": 503, "MODEL_ERROR": 502, "MODEL_PROTOCOL_ERROR": 502}.get(error_code, 200)
    return JSONResponse(status_code=status_code, content=jsonable_encoder(result))


@app.exception_handler(RequestValidationError)
async def request_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    details = [{"field": ".".join(str(part) for part in error["loc"]), "message": error["msg"]} for error in exc.errors()]
    return JSONResponse(
        status_code=422,
        content={"status": "INVALID_REQUEST", "error": {"code": "INVALID_REQUEST", "message": "The request body is invalid.", "details": details}},
    )


@app.exception_handler(ToolError)
async def tool_error_response(_: Request, exc: ToolError) -> JSONResponse:
    status_code = {
        "INVALID_ARGUMENT": 422,
        "INVALID_LIMIT": 422,
        "UNSUPPORTED_SQL": 422,
        "BUSY": 503,
        "DATABASE_CONFIGURATION_ERROR": 503,
        "CONFIGURATION_ERROR": 503,
        "DATABASE_UNAVAILABLE": 503,
        "RATE_LIMITED": 429,
        "MODEL_ERROR": 502,
        "MODEL_PROTOCOL_ERROR": 502,
        "TIMEOUT": 504,
    }.get(exc.code, 500)
    return JSONResponse(
        status_code=status_code,
        content={"status": exc.code, "error": exc.as_dict()},
    )


@app.get("/health")
def health() -> JSONResponse:
    try:
        with pooled_connection(timeout=2) as conn:
            conn.execute("SELECT 1").fetchone()
        return JSONResponse({"status": "ready", "database": "ready"})
    except Exception:
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "database": "unavailable"},
        )


@app.post("/analyse")
def analyse(request: AnalyseRequest) -> JSONResponse:
    if not _try_acquire_slot():
        trace = RunTrace(request.sql, configured_model(), configured_provider())
        trace.transition("RECEIVED")
        report = {
            "status": "BUSY",
            "original_query": request.sql,
            "error": {"code": "BUSY", "message": "The analysis service is at capacity. Retry shortly."},
            "recommendation": "No candidate is recommended.",
        }
        trace.transition("BUSY")
        trace.finish(report, None, model_calls=[])
        return JSONResponse(status_code=503, content=jsonable_encoder({"run_id": trace.run_id, "report": report}))
    try:
        result = analyse_query(request.sql)
    finally:
        _analysis_slots.release()

    report = result["report"]
    error_code = report.get("error", {}).get("code")
    status_code = 422 if report["status"] == "UNSUPPORTED" else {
        "CONFIGURATION_ERROR": 503,
        "BUSY": 503,
        "DATABASE_UNAVAILABLE": 503,
        "RATE_LIMITED": 429,
        "TIMEOUT": 504,
        "MODEL_ERROR": 502,
        "MODEL_PROTOCOL_ERROR": 502,
    }.get(error_code, 200)
    return JSONResponse(status_code=status_code, content=jsonable_encoder(result))


def _try_acquire_slot() -> bool:
    return _analysis_slots.acquire(blocking=False)
