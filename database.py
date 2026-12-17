"""SQLite persistence: interaction logs and the FAQ knowledge base."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import config

_SCHEMA = """
CREATE TABLE IF NOT EXISTS interactions (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id       TEXT NOT NULL,
    user_message     TEXT NOT NULL,
    bot_response     TEXT NOT NULL,
    matched_intent   TEXT,
    confidence_score REAL,
    timestamp        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_interactions_session
    ON interactions (session_id, id);

CREATE TABLE IF NOT EXISTS faqs (
    intent    TEXT PRIMARY KEY,
    topic     TEXT NOT NULL,
    questions TEXT NOT NULL,   -- JSON list of example questions
    answer    TEXT NOT NULL
);
"""


@contextmanager
def get_connection(db_path: Path = config.DB_PATH) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection that commits on success and rolls back on error."""
    conn = sqlite3.connect(str(db_path), timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = config.DB_PATH) -> None:
    """Create tables and indexes if they do not exist."""
    with get_connection(db_path) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.executescript(_SCHEMA)


def log_interaction(
    session_id: str,
    user_message: str,
    bot_response: str,
    matched_intent: Optional[str],
    confidence_score: float,
    db_path: Path = config.DB_PATH,
) -> int:
    """Insert one chat turn and return its row id."""
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO interactions "
            "(session_id, user_message, bot_response, matched_intent, "
            "confidence_score, timestamp) VALUES (?, ?, ?, ?, ?, ?)",
            (session_id, user_message, bot_response, matched_intent,
             float(confidence_score), ts),
        )
        return int(cur.lastrowid)


def get_logs(
    session_id: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
    db_path: Path = config.DB_PATH,
) -> Tuple[int, List[Dict[str, Any]]]:
    """Return (total_count, rows) newest first, optionally filtered by session."""
    where, params = "", []  # type: str, List[Any]
    if session_id:
        where, params = "WHERE session_id = ?", [session_id]
    with get_connection(db_path) as conn:
        total = conn.execute(
            f"SELECT COUNT(*) FROM interactions {where}", params
        ).fetchone()[0]
        rows = conn.execute(
            f"SELECT * FROM interactions {where} ORDER BY id DESC LIMIT ? OFFSET ?",
            params + [limit, offset],
        ).fetchall()
    return int(total), [dict(r) for r in rows]


def get_recent_turns(
    session_id: str, n: int, db_path: Path = config.DB_PATH
) -> List[Dict[str, Any]]:
    """Return the last ``n`` turns of a session, oldest first."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT user_message, matched_intent FROM interactions "
            "WHERE session_id = ? ORDER BY id DESC LIMIT ?",
            (session_id, n),
        ).fetchall()
    return [dict(r) for r in reversed(rows)]


def upsert_faqs(faqs: List[Dict[str, Any]], db_path: Path = config.DB_PATH) -> int:
    """Insert or replace FAQ entries; returns number written."""
    with get_connection(db_path) as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO faqs (intent, topic, questions, answer) "
            "VALUES (?, ?, ?, ?)",
            [(f["intent"], f["topic"], json.dumps(f["questions"]), f["answer"])
             for f in faqs],
        )
    return len(faqs)


def count_faqs(db_path: Path = config.DB_PATH) -> int:
    """Return the number of stored FAQ entries."""
    with get_connection(db_path) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM faqs").fetchone()[0])


def load_faqs(db_path: Path = config.DB_PATH) -> List[Dict[str, Any]]:
    """Load all FAQ entries as dicts with ``questions`` parsed into a list."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT intent, topic, questions, answer FROM faqs ORDER BY rowid"
        ).fetchall()
    return [
        {"intent": r["intent"], "topic": r["topic"],
         "questions": json.loads(r["questions"]), "answer": r["answer"]}
        for r in rows
    ]
