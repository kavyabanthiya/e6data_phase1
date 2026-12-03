"""Conservative PostgreSQL SELECT parsing and query-shape inspection."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError


MAX_SQL_LENGTH = 20_000
MAX_AST_NODES = 5_000
SAFE_FUNCTIONS = {
    "ABS", "AVG", "CAST", "COALESCE", "COUNT", "DATE", "DATE_TRUNC",
    "EXTRACT", "GREATEST", "LEAST", "LOWER", "MAX", "MIN", "NULLIF",
    "ROUND", "SUM", "UPPER",
}
VOLATILE_FUNCTIONS = {
    "CLOCK_TIMESTAMP", "CURRENT_DATE", "CURRENT_TIME", "CURRENT_TIMESTAMP",
    "GEN_RANDOM_UUID", "NOW", "RANDOM", "RAND", "STATEMENT_TIMESTAMP",
    "TIMEOFDAY", "TRANSACTION_TIMESTAMP",
}


@dataclass(frozen=True)
class ParsedQuery:
    sql: str
    tree: exp.Expression
    inspection: dict


def parse_readonly_select(sql: str) -> ParsedQuery:
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("SQL must be a non-empty string.")
    if len(sql) > MAX_SQL_LENGTH:
        raise ValueError(f"SQL exceeds the {MAX_SQL_LENGTH}-character limit.")

    try:
        statements = [tree for tree in sqlglot.parse(sql, read="postgres", max_nodes=MAX_AST_NODES) if tree is not None]
    except ParseError as exc:
        raise ValueError("SQL could not be parsed as PostgreSQL.") from exc
    if len(statements) != 1:
        raise ValueError("Exactly one SQL statement is required.")

    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.SetOperation)):
        raise ValueError("Only SELECT statements are supported.")
    forbidden = (exp.Insert, exp.Update, exp.Delete, exp.Merge, exp.Create, exp.Drop, exp.Alter, exp.Command)
    if any(tree.find(kind) is not None for kind in forbidden):
        raise ValueError("Data-changing or administrative SQL is not supported.")
    selects = list(tree.find_all(exp.Select))
    if not selects and isinstance(tree, exp.Select):
        selects = [tree]
    if any(select.args.get("into") is not None or select.args.get("locks") for select in selects):
        raise ValueError("SELECT INTO and locking queries are not supported.")

    unknown_functions = sorted(
        {
            _function_name(function)
            for function in tree.find_all(exp.Func)
            if not isinstance(function, (exp.Binary, exp.Unary, exp.Predicate, exp.Connector))
            and _function_name(function) not in SAFE_FUNCTIONS
        }
    )
    if unknown_functions:
        raise ValueError(f"Unsupported or potentially volatile function: {unknown_functions[0]}.")

    inspection = _inspect_tree(tree, sql)
    return ParsedQuery(sql=sql.strip().rstrip(";"), tree=tree, inspection=inspection)


def _function_name(function: exp.Func) -> str:
    if isinstance(function, exp.Anonymous):
        return function.name.upper()
    return function.sql_name().upper()


def inspect_query(sql: str) -> dict:
    try:
        parsed = parse_readonly_select(sql)
        return {"status": "SUPPORTED", **parsed.inspection}
    except ValueError as exc:
        return {
            "status": "UNSUPPORTED",
            "statement_type": "UNKNOWN",
            "tables": [],
            "columns": [],
            "aliases": {},
            "joins": [],
            "filters": [],
            "group_by": [],
            "order_by": [],
            "has_limit": False,
            "has_subquery": False,
            "has_cte": False,
            "error": str(exc),
        }


def _inspect_tree(tree: exp.Expression, original_sql: str) -> dict:
    selects = list(tree.find_all(exp.Select))
    if not selects and isinstance(tree, exp.Select):
        selects = [tree]
    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    table_nodes = [table for table in tree.find_all(exp.Table) if table.name.lower() not in cte_names]
    tables = sorted({table.name for table in table_nodes})
    aliases = {table.alias: table.name for table in table_nodes if table.alias}
    columns = sorted(
        {
            ".".join(part for part in (column.table, column.name) if part)
            for column in tree.find_all(exp.Column)
        }
    )
    joins = [
        {
            "kind": (join.args.get("kind") or "INNER").upper(),
            "on": join.args["on"].sql(dialect="postgres") if join.args.get("on") else None,
            "using": [item.name for item in join.args.get("using") or []],
        }
        for join in tree.find_all(exp.Join)
    ]
    filters = [item.sql(dialect="postgres") for select in selects for item in (select.args.get("where"), select.args.get("having")) if item]
    groups = [item.sql(dialect="postgres") for select in selects if select.args.get("group") for item in select.args["group"].expressions]
    order = tree.args.get("order")
    limit = tree.args.get("limit")
    normalized = tree.sql(dialect="postgres", normalize=True)
    return {
        "statement_type": "SELECT",
        "tables": tables,
        "columns": columns,
        "aliases": aliases,
        "joins": joins,
        "filters": filters,
        "group_by": groups,
        "order_by": [item.sql(dialect="postgres") for item in order.expressions] if order else [],
        "has_limit": limit is not None,
        "has_subquery": any(isinstance(node, exp.Subquery) for node in tree.walk()),
        "has_cte": bool(tree.args.get("with") or tree.args.get("with_") or any(select.args.get("with") or select.args.get("with_") for select in selects)),
        "normalized_sql": normalized,
        "query_hash": hashlib.sha256(normalized.encode("utf-8")).hexdigest(),
        "has_explicit_order": order is not None,
        "parsed_sql": original_sql.strip(),
    }
