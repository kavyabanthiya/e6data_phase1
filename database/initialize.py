"""Initialize schema/data and provision the least-privilege API role."""

import os
from pathlib import Path

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo

from database.seed import seed_database


def initialize() -> None:
    owner_url = make_conninfo(
        host=os.environ["OWNER_DB_HOST"],
        dbname=os.environ["OWNER_DB_NAME"],
        user=os.environ["OWNER_DB_USER"],
        password=os.environ["OWNER_DB_PASSWORD"],
    )
    reader_password = os.environ["DATABASE_PASSWORD"]
    schema_path = Path(__file__).with_name("schema.sql")

    with psycopg.connect(owner_url, connect_timeout=5, autocommit=True) as conn:
        for statement in schema_path.read_text(encoding="utf-8").split(";"):
            if statement.strip():
                conn.execute(statement)
        seed_database(conn)
        role_exists = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = 'sql_agent_reader'").fetchone()
        role_command = "ALTER ROLE" if role_exists else "CREATE ROLE"
        conn.execute(
            sql.SQL("{} sql_agent_reader LOGIN PASSWORD {}").format(
                sql.SQL(role_command), sql.Literal(reader_password)
            )
        )
        conn.execute(
            sql.SQL("GRANT CONNECT ON DATABASE {} TO sql_agent_reader").format(
                sql.Identifier(os.environ["OWNER_DB_NAME"])
            )
        )
        conn.execute("REVOKE CREATE ON SCHEMA public FROM PUBLIC")
        conn.execute("GRANT USAGE ON SCHEMA public TO sql_agent_reader")
        conn.execute("GRANT SELECT ON ALL TABLES IN SCHEMA public TO sql_agent_reader")


if __name__ == "__main__":
    initialize()
