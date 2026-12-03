"""Read-only EXPLAIN plan retrieval."""

import json

from tools.database import begin_readonly, pooled_connection, structured_tool_errors
from tools.safe_execute import _parsed


@structured_tool_errors
def get_query_plan(sql: str, timeout_ms: int = 5_000) -> dict:
    parsed = _parsed(sql)
    with pooled_connection() as conn:
        with conn.transaction():
            begin_readonly(conn, timeout_ms)
            plan = conn.execute("EXPLAIN (FORMAT JSON) " + parsed.sql).fetchone()[0]
    if isinstance(plan, str):
        plan = json.loads(plan)
    root = plan[0]["Plan"] if isinstance(plan, list) else plan.get("Plan", plan)
    return {"status": "OK", "plan": plan, "nodes": _summarize_node(root)}


def _summarize_node(node: dict) -> dict:
    fields = ("Node Type", "Relation Name", "Alias", "Plan Rows", "Plan Width", "Startup Cost", "Total Cost", "Join Type", "Index Name", "Sort Key", "Group Key")
    result = {key: node[key] for key in fields if key in node}
    result["children"] = [_summarize_node(child) for child in node.get("Plans", [])]
    return result
