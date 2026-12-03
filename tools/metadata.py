"""Schema, index, constraint, and table-statistic retrieval."""

from tools.database import ToolError, begin_readonly, pooled_connection, structured_tool_errors


@structured_tool_errors
def get_schema_metadata(tables: list[str], timeout_ms: int = 5_000) -> dict:
    if not tables:
        raise ToolError("INVALID_ARGUMENT", "At least one table name is required.")
    if any(not isinstance(table, str) or not table for table in tables):
        raise ToolError("INVALID_ARGUMENT", "Table names must be non-empty strings.")

    with pooled_connection() as conn:
        with conn.transaction():
            begin_readonly(conn, timeout_ms)
            columns = conn.execute(
                """SELECT table_name, column_name, data_type, is_nullable, column_default
                   FROM information_schema.columns
                   WHERE table_schema = 'public' AND table_name = ANY(%s)
                   ORDER BY table_name, ordinal_position""",
                (tables,),
            ).fetchall()
            constraints = conn.execute(
                """SELECT tc.table_name, tc.constraint_name, tc.constraint_type,
                          kcu.column_name, ccu.table_name AS foreign_table_name,
                          ccu.column_name AS foreign_column_name
                   FROM information_schema.table_constraints tc
                   LEFT JOIN information_schema.key_column_usage kcu
                     ON tc.constraint_name = kcu.constraint_name AND tc.table_schema = kcu.table_schema
                   LEFT JOIN information_schema.constraint_column_usage ccu
                     ON tc.constraint_name = ccu.constraint_name AND tc.table_schema = ccu.table_schema
                   WHERE tc.table_schema = 'public' AND tc.table_name = ANY(%s)
                   ORDER BY tc.table_name, tc.constraint_name, kcu.ordinal_position""",
                (tables,),
            ).fetchall()
            indexes = conn.execute(
                """SELECT tablename, indexname, indexdef FROM pg_indexes
                   WHERE schemaname = 'public' AND tablename = ANY(%s)
                   ORDER BY tablename, indexname""",
                (tables,),
            ).fetchall()
            stats = conn.execute(
                """SELECT relname, n_live_tup::bigint, last_analyze, last_autoanalyze
                   FROM pg_stat_user_tables WHERE schemaname = 'public' AND relname = ANY(%s)
                   ORDER BY relname""",
                (tables,),
            ).fetchall()

    known = {row[0] for row in columns}
    unknown = sorted(set(tables) - known)
    if unknown:
        raise ToolError("UNKNOWN_TABLE", f"Unknown table(s) in the sample schema: {', '.join(unknown)}.")
    return {
        "tables": tables,
        "columns": [dict(zip(("table", "name", "type", "nullable", "default"), row)) for row in columns],
        "constraints": [dict(zip(("table", "name", "type", "column", "references_table", "references_column"), row)) for row in constraints],
        "indexes": [dict(zip(("table", "name", "definition"), row)) for row in indexes],
        "statistics": [dict(zip(("table", "approx_rows", "last_analyze", "last_autoanalyze"), row)) for row in stats],
    }
