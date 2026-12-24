"""SQLite storage for users, projects, papers, results, chats and files."""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Iterable

from core.config import DB_PATH

_lock = threading.RLock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS projects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    topic TEXT NOT NULL,
    objectives TEXT DEFAULT '',
    domain TEXT DEFAULT '',
    year_from INTEGER,
    year_to INTEGER,
    deep_papers INTEGER DEFAULT 10,
    stage TEXT DEFAULT 'new',
    plan_json TEXT DEFAULT '{}',
    chosen_gap_id INTEGER,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS papers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    authors TEXT DEFAULT '',
    year INTEGER,
    venue TEXT DEFAULT '',
    doi TEXT DEFAULT '',
    url TEXT DEFAULT '',
    pdf_url TEXT DEFAULT '',
    abstract TEXT DEFAULT '',
    citations INTEGER DEFAULT 0,
    source TEXT DEFAULT '',
    is_open_access INTEGER DEFAULT 0,
    score REAL DEFAULT 0,
    score_parts TEXT DEFAULT '{}',
    selected INTEGER DEFAULT 0,
    needs_upload INTEGER DEFAULT 0,
    pdf_path TEXT DEFAULT '',
    read_status TEXT DEFAULT 'not_read',
    pages INTEGER DEFAULT 0,
    uploaded INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL,
    paper_id INTEGER NOT NULL,
    data_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS comparisons (
    project_id INTEGER PRIMARY KEY,
    data_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS gaps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    description TEXT DEFAULT '',
    gap_type TEXT DEFAULT '',
    evidence_json TEXT DEFAULT '[]',
    feasibility_json TEXT DEFAULT '{}',
    validation_json TEXT DEFAULT '{}',
    solution_json TEXT DEFAULT '{}',
    rank INTEGER DEFAULT 0,
    recommended INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS chats (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL,
    title TEXT DEFAULT 'New chat',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    meta_json TEXT DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL,
    kind TEXT NOT NULL,
    label TEXT NOT NULL,
    path TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reading_list (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    url TEXT DEFAULT '',
    reason TEXT DEFAULT '',
    pages TEXT DEFAULT ''
);
CREATE TABLE IF NOT EXISTS activity (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL,
    agent TEXT NOT NULL,
    message TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS llm_cache (
    key TEXT PRIMARY KEY,
    response TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL,
    profile TEXT NOT NULL,
    status TEXT DEFAULT 'planned',
    run_dir TEXT DEFAULT '',
    plan_json TEXT DEFAULT '{}',
    pid INTEGER DEFAULT 0,
    created_at TEXT NOT NULL,
    finished_at TEXT DEFAULT ''
);
CREATE TABLE IF NOT EXISTS llm_usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    day TEXT NOT NULL,
    provider TEXT NOT NULL,
    calls INTEGER DEFAULT 0,
    tokens INTEGER DEFAULT 0
);
"""


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


MIGRATIONS = [
    "ALTER TABLE projects ADD COLUMN prisma_json TEXT DEFAULT '{}'",
    "ALTER TABLE papers ADD COLUMN screen_status TEXT DEFAULT ''",
    "ALTER TABLE papers ADD COLUMN screen_reason TEXT DEFAULT ''",
]

_conn = _connect()
with _lock:
    _conn.executescript(SCHEMA)
    for _m in MIGRATIONS:
        try:
            _conn.execute(_m)
        except sqlite3.OperationalError:
            pass  # column already exists
    _conn.commit()


@contextmanager
def tx():
    with _lock:
        try:
            yield _conn
            _conn.commit()
        except Exception:
            _conn.rollback()
            raise


def execute(sql: str, params: Iterable[Any] = ()) -> int:
    with tx() as c:
        cur = c.execute(sql, tuple(params))
        return cur.lastrowid


def query(sql: str, params: Iterable[Any] = ()) -> list[dict]:
    with _lock:
        return [dict(r) for r in _conn.execute(sql, tuple(params)).fetchall()]


def query_one(sql: str, params: Iterable[Any] = ()) -> dict | None:
    rows = query(sql, params)
    return rows[0] if rows else None


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def loads(text: str | None, default: Any = None) -> Any:
    if not text:
        return default
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return default


# --- small helpers used across agents -----------------------------------

def log_activity(project_id: int, agent: str, message: str) -> None:
    execute(
        "INSERT INTO activity (project_id, agent, message, created_at) VALUES (?,?,?,?)",
        (project_id, agent, message, now()),
    )


def get_project(project_id: int) -> dict | None:
    p = query_one("SELECT * FROM projects WHERE id=?", (project_id,))
    if p:
        p["plan"] = loads(p.get("plan_json"), {})
    return p


def prisma(project_id: int) -> dict:
    row = query_one("SELECT prisma_json FROM projects WHERE id=?", (project_id,))
    return loads(row["prisma_json"], {}) if row else {}


def update_prisma(project_id: int, **values) -> dict:
    data = prisma(project_id)
    data.update(values)
    execute("UPDATE projects SET prisma_json=? WHERE id=?", (dumps(data), project_id))
    return data


def set_stage(project_id: int, stage: str) -> None:
    execute("UPDATE projects SET stage=?, updated_at=? WHERE id=?", (stage, now(), project_id))


def add_file(project_id: int, kind: str, label: str, path: str) -> None:
    execute(
        "INSERT INTO files (project_id, kind, label, path, created_at) VALUES (?,?,?,?,?)",
        (project_id, kind, label, path, now()),
    )


def papers(project_id: int, where: str = "", params: Iterable[Any] = ()) -> list[dict]:
    sql = "SELECT * FROM papers WHERE project_id=?"
    if where:
        sql += " AND " + where
    sql += " ORDER BY score DESC"
    return query(sql, (project_id, *params))
