"""Bounded, read-only query execution and result comparison."""

from __future__ import annotations

from collections import Counter
from datetime import date, datetime
from decimal import Decimal
import uuid

from tools.database import ToolError, begin_readonly, pooled_connection, structured_tool_errors
from tools.parser import ParsedQuery, parse_readonly_select

DEFAULT_TIMEOUT_MS = 5_000
DEFAULT_MAX_ROWS = 1_000
MAX_ROWS_LIMIT = 10_000


def _parsed(sql: str) -> ParsedQuery:
    try:
        return parse_readonly_select(sql)
    except ValueError as exc:
        raise ToolError("UNSUPPORTED_SQL", str(exc)) from exc


@structured_tool_errors
def run_readonly_query(sql: str, timeout_ms: int = DEFAULT_TIMEOUT_MS, max_rows: int = DEFAULT_MAX_ROWS) -> dict:
    parsed = _parsed(sql)
    if not 1 <= max_rows <= MAX_ROWS_LIMIT:
        raise ToolError("INVALID_LIMIT", f"max_rows must be between 1 and {MAX_ROWS_LIMIT}.")
    with pooled_connection() as conn:
        with conn.transaction():
            begin_readonly(conn, timeout_ms)
            with conn.cursor(name=f"read_{uuid.uuid4().hex}") as cur:
                cur.execute(parsed.sql)
                columns = [column.name for column in cur.description]
                column_types = [column.type_code for column in cur.description]
                fetched = cur.fetchmany(max_rows + 1)
                truncated = len(fetched) > max_rows
                rows = [list(row) for row in fetched[:max_rows]]
    return {
        "status": "OK",
        "columns": columns,
        "column_types": column_types,
        "rows": rows,
        "row_count": len(rows),
        "truncated": truncated,
    }


@structured_tool_errors
def compare_query_results(
    original_sql: str,
    candidate_sql: str,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
    max_rows: int = MAX_ROWS_LIMIT,
) -> dict:
    try:
        original = _parsed(original_sql)
        candidate = _parsed(candidate_sql)
    except ToolError as exc:
        return {"status": "INCONCLUSIVE", "reason": exc.message, "diff": None}
    if not 1 <= max_rows <= MAX_ROWS_LIMIT:
        raise ToolError("INVALID_LIMIT", f"max_rows must be between 1 and {MAX_ROWS_LIMIT}.")

    with pooled_connection() as conn:
        with conn.transaction():
            begin_readonly(conn, timeout_ms, repeatable_read=True)
            left_columns, left_types, left_rows, left_truncated = _fetch_all(conn, original, max_rows)
            right_columns, right_types, right_rows, right_truncated = _fetch_all(conn, candidate, max_rows)

    if left_truncated or right_truncated:
        return {
            "status": "INCONCLUSIVE",
            "reason": "Result cap reached; complete results were not compared.",
            "row_counts": {"original_at_least": len(left_rows), "candidate_at_least": len(right_rows)},
            "diff": None,
        }
    if left_columns != right_columns or left_types != right_types:
        return {
            "status": "NOT_EQUIVALENT",
            "reason": "Column names, order, or PostgreSQL types differ.",
            "row_counts": {"original": len(left_rows), "candidate": len(right_rows)},
            "diff": {"column_mismatch": left_columns != right_columns, "type_mismatch": left_types != right_types},
        }
    ordered = original.inspection["has_explicit_order"] or candidate.inspection["has_explicit_order"]
    equal = _rows_equal(left_rows, right_rows, ordered=ordered)
    strategy = "ordered_rows" if ordered else "row_multiset"
    if equal:
        return {
            "status": "EQUIVALENT",
            "reason": "Column metadata and complete results match.",
            "row_counts": {"original": len(left_rows), "candidate": len(right_rows)},
            "diff": {"strategy": strategy},
        }
    return {
        "status": "NOT_EQUIVALENT",
        "reason": "Query results differ.",
        "row_counts": {"original": len(left_rows), "candidate": len(right_rows)},
        "diff": {"strategy": strategy, "original_row_count": len(left_rows), "candidate_row_count": len(right_rows)},
    }


def _fetch_all(conn, parsed: ParsedQuery, max_rows: int):
    with conn.cursor(name=f"compare_{uuid.uuid4().hex}") as cur:
        cur.execute(parsed.sql)
        columns = [column.name for column in cur.description]
        column_types = [column.type_code for column in cur.description]
        rows = cur.fetchmany(max_rows + 1)
        return columns, column_types, rows[:max_rows], len(rows) > max_rows


def _typed_rows(rows):
    return [tuple(_typed_value(value) for value in row) for row in rows]


def _rows_equal(left_rows, right_rows, *, ordered: bool) -> bool:
    left = _typed_rows(left_rows)
    right = _typed_rows(right_rows)
    return left == right if ordered else Counter(left) == Counter(right)


def _typed_value(value):
    if value is None:
        return ("null", None)
    if isinstance(value, Decimal):
        return ("decimal", value.normalize())
    if isinstance(value, (datetime, date)):
        return (type(value).__name__, value.isoformat())
    if isinstance(value, dict):
        return ("dict", tuple(sorted((key, _typed_value(item)) for key, item in value.items())))
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(_typed_value(item) for item in value))
    return (type(value).__name__, value)
