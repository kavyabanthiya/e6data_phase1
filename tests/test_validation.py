from tools.safe_execute import _rows_equal, compare_query_results


def test_unordered_comparison_preserves_duplicates_and_nulls():
    original = [(1, None), (1, None), (2, "x")]
    same_multiset = [(2, "x"), (1, None), (1, None)]
    missing_duplicate = [(2, "x"), (1, None)]
    assert _rows_equal(original, same_multiset, ordered=False)
    assert not _rows_equal(original, missing_duplicate, ordered=False)


def test_ordered_comparison_preserves_order():
    assert not _rows_equal([(1,), (2,)], [(2,), (1,)], ordered=True)


def test_unsupported_query_comparison_is_inconclusive_without_database():
    result = compare_query_results("DELETE FROM orders", "SELECT * FROM orders")
    assert result["status"] == "INCONCLUSIVE"


def test_benchmark_requires_equivalence_before_execution(monkeypatch):
    from tools.benchmark import benchmark_queries

    def fail_if_run(*_args, **_kwargs):
        raise AssertionError("queries must not be benchmarked before equivalence passes")

    monkeypatch.setattr("tools.benchmark._run_explain_analyze", fail_if_run)
    monkeypatch.setattr("tools.benchmark.compare_query_results", lambda *_args, **_kwargs: {"status": "INCONCLUSIVE"})
    result = benchmark_queries(["SELECT 1", "SELECT 1"])
    assert result["status"] == "INCONCLUSIVE"


def test_identical_queries_are_not_reported_as_optimization(monkeypatch):
    from tools.benchmark import benchmark_queries

    monkeypatch.setattr("tools.benchmark.compare_query_results", lambda *_args, **_kwargs: {"status": "EQUIVALENT"})
    monkeypatch.setattr("tools.benchmark._run_explain_analyze", lambda *_args, **_kwargs: 1.0)
    result = benchmark_queries(["SELECT 1", " select 1 "])
    assert result["status"] == "NO_CHANGE"
    assert result["median_execution_ms"] is None


def test_benchmark_reports_repeated_execution_and_planning_medians(monkeypatch):
    from tools.benchmark import benchmark_queries

    monkeypatch.setattr("tools.benchmark.compare_query_results", lambda *_args, **_kwargs: {"status": "EQUIVALENT"})
    monkeypatch.setattr(
        "tools.benchmark._run_explain_analyze",
        lambda sql, _timeout: {"planning_ms": 1.0, "execution_ms": 10.0 if sql == "SELECT 1" else 8.0},
    )
    result = benchmark_queries(["SELECT 1", "SELECT 1 + 0"], repetitions=3)
    assert result["status"] == "IMPROVED"
    assert result["median_execution_ms"] == {"original": 10.0, "candidate": 8.0}
    assert result["median_planning_ms"] == {"original": 1.0, "candidate": 1.0}
