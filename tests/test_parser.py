from tools.parser import inspect_query, parse_readonly_select


def test_inspects_select_shape_and_aliases():
    result = inspect_query(
        "SELECT o.status, count(*) FROM orders AS o "
        "JOIN customers c ON c.customer_id = o.customer_id "
        "WHERE o.status = 'paid' GROUP BY o.status ORDER BY o.status LIMIT 10"
    )
    assert result["status"] == "SUPPORTED"
    assert result["tables"] == ["customers", "orders"]
    assert result["aliases"] == {"o": "orders", "c": "customers"}
    assert result["joins"][0]["on"] == "c.customer_id = o.customer_id"
    assert result["has_limit"] is True


def test_rejects_multiple_statements_and_writes():
    assert inspect_query("SELECT 1; SELECT 2")["status"] == "UNSUPPORTED"
    assert inspect_query("DELETE FROM orders")["status"] == "UNSUPPORTED"
    assert inspect_query("WITH changed AS (DELETE FROM orders RETURNING *) SELECT * FROM changed")["status"] == "UNSUPPORTED"


def test_rejects_unknown_or_volatile_function():
    result = inspect_query("SELECT pg_sleep(1)")
    assert result["status"] == "UNSUPPORTED"
    assert "function" in result["error"].lower()
    assert inspect_query("SELECT generate_series(1, 100)")["status"] == "UNSUPPORTED"
    assert inspect_query("SELECT current_timestamp")["status"] == "UNSUPPORTED"


def test_accepts_normal_boolean_and_arithmetic_operators():
    result = inspect_query("SELECT order_id + 1 FROM orders WHERE status = 'paid' AND order_id > 10")
    assert result["status"] == "SUPPORTED"


def test_accepts_cte_and_normalizes_hash():
    parsed = parse_readonly_select("WITH recent AS (SELECT order_id FROM orders) SELECT order_id FROM recent")
    assert parsed.inspection["has_cte"] is True
    assert parsed.inspection["tables"] == ["orders"]
    assert len(parsed.inspection["query_hash"]) == 64
