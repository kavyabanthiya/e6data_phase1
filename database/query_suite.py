"""Load and execute the curated read-only query suite."""

from __future__ import annotations

import json
from pathlib import Path
import argparse
import sys

from tools.parser import parse_readonly_select

SUITE_PATH = Path(__file__).resolve().parents[1] / "data" / "query_suite.json"
VALID_CATEGORIES = {"filters", "joins", "aggregations", "sorting", "subqueries", "date_predicates"}
VALID_DIFFICULTIES = {"easy", "intermediate", "hard"}
VALID_EXPECTED_BEHAVIOUR = {"potential_range_rewrite", "potential_filter_rewrite", "potential_join_optimisation", "no_change_expected"}


class QuerySuiteError(ValueError):
    pass


def load_query_suite(path: Path | None = None) -> list[dict]:
    """Read and validate suite entries without connecting to the database."""
    suite_path = path or SUITE_PATH
    try:
        document = json.loads(suite_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise QuerySuiteError("The query suite could not be loaded.") from exc
    if not isinstance(document, dict) or not isinstance(document.get("queries"), list):
        raise QuerySuiteError("The query suite must contain a queries array.")

    entries = document["queries"]
    seen: set[str] = set()
    required = {"id", "category", "difficulty", "description", "sql"}
    for entry in entries:
        if not isinstance(entry, dict) or not required.issubset(entry):
            raise QuerySuiteError("Every query needs id, category, difficulty, description, and sql fields.")
        query_id = entry["id"]
        if not isinstance(query_id, str) or not query_id.strip() or query_id in seen:
            raise QuerySuiteError("Query IDs must be non-empty and unique.")
        if entry["category"] not in VALID_CATEGORIES:
            raise QuerySuiteError(f"Query {query_id} has an unsupported category.")
        if entry["difficulty"] not in VALID_DIFFICULTIES:
            raise QuerySuiteError(f"Query {query_id} has an unsupported difficulty.")
        if "expected_behavior" in entry and entry["expected_behavior"] not in VALID_EXPECTED_BEHAVIOUR:
            raise QuerySuiteError(f"Query {query_id} has an unsupported expected-behaviour label.")
        if not isinstance(entry["description"], str) or not isinstance(entry["sql"], str):
            raise QuerySuiteError(f"Query {query_id} has invalid text fields.")
        try:
            parse_readonly_select(entry["sql"])
        except ValueError as exc:
            raise QuerySuiteError(f"Query {query_id} is not a supported read-only SELECT: {exc}") from exc
        seen.add(query_id)
    return entries


def get_suite_query(query_id: str) -> dict:
    for query in load_query_suite():
        if query["id"] == query_id:
            return query
    raise KeyError(query_id)


def execute_suite_query(query_id: str, *, max_rows: int = 100) -> dict:
    """Execute one suite query through the normal bounded, read-only executor."""
    query = get_suite_query(query_id)
    from tools.safe_execute import run_readonly_query

    return run_readonly_query(query["sql"], max_rows=max_rows)


def validate_query_suite_schema(queries: list[dict] | None = None) -> dict:
    """Resolve each catalog query against live PostgreSQL metadata and EXPLAIN.

    EXPLAIN plans without executing query result scans; this is a schema/readiness check,
    not an evaluation or benchmark.
    """
    from tools.database import ToolError
    from tools.explain import get_query_plan
    from tools.metadata import get_schema_metadata

    entries = queries if queries is not None else load_query_suite()
    outcomes = []
    for entry in entries:
        try:
            parsed = parse_readonly_select(entry["sql"])
            metadata = get_schema_metadata(parsed.inspection["tables"]) if parsed.inspection["tables"] else {"tables": [], "columns": []}
            known_tables = set(metadata.get("tables", []))
            missing = sorted(set(parsed.inspection["tables"]) - known_tables)
            if missing:
                raise QuerySuiteError(f"Tables absent from metadata: {', '.join(missing)}")
            plan = get_query_plan(entry["sql"])
            outcomes.append({"query_id": entry["id"], "status": "SUPPORTED", "tables": parsed.inspection["tables"], "plan_status": plan.get("status")})
        except (ValueError, QuerySuiteError, ToolError) as exc:
            outcomes.append({"query_id": entry.get("id"), "status": "UNSUPPORTED", "error": str(exc)})
    return {"count": len(outcomes), "supported": sum(item["status"] == "SUPPORTED" for item in outcomes), "unsupported": [item for item in outcomes if item["status"] != "SUPPORTED"], "queries": outcomes}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-schema", action="store_true", help="Run metadata retrieval and EXPLAIN against every suite query; do not execute the queries.")
    parser.add_argument("--suite", type=Path, default=SUITE_PATH)
    args = parser.parse_args(argv)
    try:
        entries = load_query_suite(args.suite)
        if args.validate_schema:
            result = validate_query_suite_schema(entries)
        else:
            result = {"count": len(entries), "queries": [{key: item[key] for key in ("id", "category", "difficulty", "description", "expected_behavior", "sql") if key in item} for item in entries]}
    except QuerySuiteError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 1 if args.validate_schema and result["unsupported"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
