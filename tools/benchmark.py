"""Repeated, bounded EXPLAIN ANALYZE comparison."""

from __future__ import annotations

from math import ceil
from statistics import median
import random
import json

from tools.database import ToolError, begin_readonly, pooled_connection, structured_tool_errors
from tools.parser import parse_readonly_select
from tools.safe_execute import compare_query_results

MAX_REPETITIONS = 5
DEFAULT_REPETITIONS = 3
MINIMUM_IMPROVEMENT = 0.05


@structured_tool_errors
def benchmark_queries(
    queries: list[str],
    repetitions: int = DEFAULT_REPETITIONS,
    *,
    timeout_ms: int = 5_000,
    minimum_improvement: float = MINIMUM_IMPROVEMENT,
) -> dict:
    if len(queries) != 2:
        raise ToolError("INVALID_ARGUMENT", "Exactly two queries (original and candidate) are required.")
    if not 2 <= repetitions <= MAX_REPETITIONS:
        raise ToolError("INVALID_LIMIT", f"repetitions must be between 2 and {MAX_REPETITIONS}.")
    if not 0 <= minimum_improvement < 1:
        raise ToolError("INVALID_LIMIT", "minimum_improvement must be from 0 up to (but not including) 1.")
    equivalence = compare_query_results(queries[0], queries[1], timeout_ms=timeout_ms)
    if equivalence["status"] != "EQUIVALENT":
        return {
            "status": "INCONCLUSIVE",
            "reason": "Benchmarking requires a successful equivalence result.",
            "equivalence": equivalence,
            "samples": [],
        }
    try:
        parsed = [parse_readonly_select(query) for query in queries]
    except ValueError as exc:
        raise ToolError("UNSUPPORTED_SQL", str(exc)) from exc
    if parsed[0].inspection["normalized_sql"] == parsed[1].inspection["normalized_sql"]:
        return {
            "status": "NO_CHANGE",
            "reason": "Original and candidate normalize to the same SQL; benchmarking them cannot establish an optimization.",
            "repetitions": 0,
            "warmup": [],
            "samples": {"original_execution_ms": [], "candidate_execution_ms": [], "original_planning_ms": [], "candidate_planning_ms": []},
            "median_execution_ms": None,
            "median_planning_ms": None,
        }

    warmup = [_run_explain_analyze(query.sql, timeout_ms) for query in parsed]
    samples = {
        "original_execution_ms": [],
        "candidate_execution_ms": [],
        "original_planning_ms": [],
        "candidate_planning_ms": [],
    }
    pair_improvements = []
    rng = random.Random(0)
    for _ in range(repetitions):
        order = [0, 1]
        rng.shuffle(order)
        pair = {}
        for index in order:
            pair[index] = _run_explain_analyze(parsed[index].sql, timeout_ms)
            side = "original" if index == 0 else "candidate"
            samples[f"{side}_execution_ms"].append(pair[index]["execution_ms"])
            samples[f"{side}_planning_ms"].append(pair[index]["planning_ms"])
        original_ms = pair[0]["execution_ms"]
        candidate_ms = pair[1]["execution_ms"]
        pair_improvements.append((original_ms - candidate_ms) / original_ms if original_ms > 0 else 0.0)

    original_median = median(samples["original_execution_ms"])
    candidate_median = median(samples["candidate_execution_ms"])
    improvement = (original_median - candidate_median) / original_median if original_median > 0 else 0.0
    consistent = sum(value > 0 for value in pair_improvements) >= ceil(repetitions * 0.75)
    status = "IMPROVED" if improvement >= minimum_improvement and consistent else "NO_CHANGE"
    return {
        "status": status,
        "reason": "Candidate median meets the improvement threshold with consistent paired results." if status == "IMPROVED" else "Measured difference did not meet the threshold consistently.",
        "repetitions": repetitions,
        "warmup": warmup,
        "samples": samples,
        "median_execution_ms": {"original": original_median, "candidate": candidate_median},
        "median_planning_ms": {
            "original": median(samples["original_planning_ms"]),
            "candidate": median(samples["candidate_planning_ms"]),
        },
        "median_improvement_fraction": improvement,
        "pair_improvements": pair_improvements,
        "environment": {"database": "local synthetic PostgreSQL", "method": "EXPLAIN ANALYZE", "cache_state": "shared and order-balanced; not controlled"},
        "equivalence": equivalence,
    }


def _run_explain_analyze(sql: str, timeout_ms: int) -> dict:
    with pooled_connection() as conn:
        with conn.transaction():
            begin_readonly(conn, timeout_ms)
            plan = conn.execute("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + sql).fetchone()[0]
    if isinstance(plan, str):
        plan = json.loads(plan)
    document = plan[0]
    return {
        "planning_ms": float(document.get("Planning Time", 0.0)),
        "execution_ms": float(document["Execution Time"]),
        "shared_hit_blocks": document.get("Plan", {}).get("Shared Hit Blocks"),
        "shared_read_blocks": document.get("Plan", {}).get("Shared Read Blocks"),
    }
