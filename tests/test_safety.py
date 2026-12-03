import pytest

from tools.database import ToolError
from tools.safe_execute import run_readonly_query


def test_rejects_write_without_opening_database(monkeypatch):
    def fail_if_connected():
        raise AssertionError("database must not be reached for rejected SQL")

    monkeypatch.setattr("tools.safe_execute.pooled_connection", fail_if_connected)
    with pytest.raises(ToolError, match="Only SELECT"):
        run_readonly_query("UPDATE orders SET status = 'paid'")


def test_enforces_max_rows_before_opening_database(monkeypatch):
    def fail_if_connected():
        raise AssertionError("database must not be reached for invalid limits")

    monkeypatch.setattr("tools.safe_execute.pooled_connection", fail_if_connected)
    with pytest.raises(ToolError, match="max_rows"):
        run_readonly_query("SELECT 1", max_rows=10_001)
