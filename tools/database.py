"""Shared connections to the configured local sample database."""

import os
from functools import wraps
from contextlib import contextmanager
from threading import Lock
from typing import Iterator

import psycopg
from psycopg.conninfo import make_conninfo
from psycopg_pool import ConnectionPool, PoolTimeout


class ToolError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message

    def as_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message}


_pool: ConnectionPool | None = None
_pool_lock = Lock()


def structured_tool_errors(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except ToolError:
            raise
        except psycopg.errors.QueryCanceled as exc:
            raise ToolError("TIMEOUT", "The database statement exceeded its time limit.") from exc
        except psycopg.OperationalError as exc:
            raise ToolError("DATABASE_UNAVAILABLE", "The sample database is unavailable.") from exc
        except psycopg.Error as exc:
            raise ToolError("DATABASE_QUERY_FAILED", "The database could not complete the requested operation.") from exc

    return wrapped


def connect(*, timeout: int = 3) -> psycopg.Connection:
    conninfo = _conninfo(timeout)
    try:
        return psycopg.connect(conninfo)
    except psycopg.OperationalError as exc:
        raise ToolError("DATABASE_UNAVAILABLE", "The sample database is unavailable.") from exc


def _conninfo(timeout: int = 3) -> str:
    required = ("DATABASE_HOST", "DATABASE_NAME", "DATABASE_USER", "DATABASE_PASSWORD")
    missing = [key for key in required if not os.environ.get(key)]
    if missing:
        raise ToolError("DATABASE_CONFIGURATION_ERROR", "Database connection is not configured.")
    return make_conninfo(
        host=os.environ["DATABASE_HOST"],
        dbname=os.environ["DATABASE_NAME"],
        user=os.environ["DATABASE_USER"],
        password=os.environ["DATABASE_PASSWORD"],
        connect_timeout=timeout,
        application_name="sql-optimisation-agent",
    )


@contextmanager
def pooled_connection(*, timeout: int = 3) -> Iterator[psycopg.Connection]:
    global _pool
    if _pool is None:
        with _pool_lock:
            if _pool is None:
                _pool = ConnectionPool(_conninfo(timeout), min_size=1, max_size=4, timeout=timeout, open=True)
    try:
        with _pool.connection(timeout=timeout) as conn:
            yield conn
    except PoolTimeout as exc:
        raise ToolError("BUSY", "All database connections are currently in use.") from exc


def close_pool() -> None:
    global _pool
    with _pool_lock:
        if _pool is not None:
            _pool.close()
            _pool = None


@structured_tool_errors
def get_database_info() -> dict:
    with pooled_connection() as conn:
        version = conn.execute("SELECT current_setting('server_version')").fetchone()[0]
        row = conn.execute("SELECT dataset_version FROM dataset_metadata ORDER BY seeded_at DESC LIMIT 1").fetchone()
    return {"postgres_version": version, "dataset_version": row[0] if row else None}


def begin_readonly(conn: psycopg.Connection, timeout_ms: int, *, repeatable_read: bool = False) -> None:
    if not 1 <= timeout_ms <= 30_000:
        raise ToolError("INVALID_LIMIT", "timeout_ms must be between 1 and 30000.")
    conn.execute("SET TRANSACTION READ ONLY")
    if repeatable_read:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
    conn.execute("SELECT set_config('statement_timeout', %s, true)", (str(timeout_ms),))
