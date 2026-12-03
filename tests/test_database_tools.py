import os

import pytest
import psycopg

from tools.benchmark import benchmark_queries
from tools.metadata import get_schema_metadata
from tools.explain import get_query_plan
from tools.database import ToolError
from tools.safe_execute import compare_query_results, run_readonly_query


pytestmark = pytest.mark.skipif(not os.environ.get("DATABASE_HOST"), reason="requires the Compose sample database")


def test_metadata_and_plan_use_postgresql():
    metadata = get_schema_metadata(["orders"])
    assert any(column["name"] == "order_date" for column in metadata["columns"])
    assert any(index["name"] == "idx_orders_order_date" for index in metadata["indexes"])
    plan = get_query_plan("SELECT order_id FROM orders WHERE order_date >= DATE '2026-01-01'")
    assert plan["status"] == "OK"
    assert plan["nodes"]["Node Type"]


def test_all_catalog_queries_resolve_against_live_schema_without_execution():
    from database.query_suite import validate_query_suite_schema

    result = validate_query_suite_schema()
    assert result["count"] == 25
    assert result["supported"] == 25
    assert result["unsupported"] == []


def test_readonly_query_enforces_fetch_cap():
    result = run_readonly_query("SELECT order_id FROM orders ORDER BY order_id", max_rows=3)
    assert result["status"] == "OK"
    assert len(result["rows"]) == 3
    assert result["truncated"] is True


def test_postgres_transaction_is_read_only():
    from tools.database import begin_readonly, connect

    with connect() as conn:
        with conn.transaction():
            begin_readonly(conn, timeout_ms=2_000)
            with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
                conn.execute("UPDATE orders SET status = status WHERE order_id = 1")


def test_statement_timeout_is_enforced_and_structured():
    recursive_query = (
        "WITH RECURSIVE numbers(n) AS (SELECT 1 UNION ALL "
        "SELECT n + 1 FROM numbers WHERE n < 1000000000) SELECT max(n) FROM numbers"
    )
    with pytest.raises(ToolError) as error:
        run_readonly_query(recursive_query, timeout_ms=100)
    assert error.value.code == "TIMEOUT"


def test_postgres_comparison_preserves_duplicates_and_nulls():
    original = "SELECT NULL::integer AS v UNION ALL SELECT NULL::integer UNION ALL SELECT 1"
    equivalent = "SELECT 1 AS v UNION ALL SELECT NULL::integer UNION ALL SELECT NULL::integer"
    mismatch = "SELECT 1 AS v UNION ALL SELECT NULL::integer"
    assert compare_query_results(original, equivalent)["status"] == "EQUIVALENT"
    assert compare_query_results(original, mismatch)["status"] == "NOT_EQUIVALENT"


def test_postgres_comparison_detects_column_type_changes():
    result = compare_query_results("SELECT 1::integer AS v", "SELECT 1::bigint AS v")
    assert result["status"] == "NOT_EQUIVALENT"
    assert result["diff"]["type_mismatch"] is True


def test_benchmark_reports_repeated_medians_after_equivalence():
    query = "SELECT count(*) FROM orders WHERE status = 'paid'"
    candidate = "SELECT count(*) FROM orders WHERE status = 'paid' AND TRUE"
    result = benchmark_queries([query, candidate], repetitions=2, minimum_improvement=0.99)
    assert result["status"] == "NO_CHANGE"
    assert result["equivalence"]["status"] == "EQUIVALENT"
    assert len(result["samples"]["original_execution_ms"]) == 2
    assert result["median_execution_ms"]["original"] >= 0
    assert result["median_planning_ms"]["candidate"] >= 0
