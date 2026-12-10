import os
import sqlite3
from pathlib import Path

from mcp.server.fastmcp import FastMCP

DB_PATH = Path(os.environ.get("DB_PATH", Path(__file__).with_name("demo.db")))

# 首次运行时建一个演示库，避免空库无表可查
if not DB_PATH.exists():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "CREATE TABLE students(id INTEGER PRIMARY KEY, name TEXT, score INTEGER)"
        )
        conn.executemany(
            "INSERT INTO students(name, score) VALUES(?, ?)",
            [("小明", 92), ("小红", 88), ("小刚", 75)],
        )

mcp = FastMCP("sqlite-demo")


@mcp.tool()
def list_tables() -> str:
    """列出数据库中的所有表名"""
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()
    return ", ".join(r[0] for r in rows)


@mcp.tool()
def run_query(sql: str) -> str:
    """执行一条只读 SQL 查询，返回结果表"""
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(sql)
        cols = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchall()
    lines = [", ".join(cols)] + [", ".join(str(c) for c in r) for r in rows]
    return "\n".join(lines)


if __name__ == "__main__":
    mcp.run()
