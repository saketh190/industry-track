"""
memory.py
---------
SQLite persistence layer for the Academic Research Detective.

Schema:
    papers   → one row per processed PDF
    concepts → one row per concept, linked to a paper via paper_id

All timestamps are stored as ISO-8601 strings (UTC).
"""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = "research_memory.db"


# ── connection ────────────────────────────────────────────────────────────────

def _get_connection() -> sqlite3.Connection:
    """Open a connection with foreign-key enforcement enabled."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.row_factory = sqlite3.Row  # rows behave like dicts
    return conn


# ── schema ────────────────────────────────────────────────────────────────────

def init_db() -> None:
    """Create tables if they don't already exist."""
    conn = _get_connection()
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS papers (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            filename   TEXT    NOT NULL,
            summary    TEXT    NOT NULL,
            created_at TEXT    NOT NULL
        );

        CREATE TABLE IF NOT EXISTS concepts (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            paper_id    INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
            name        TEXT    NOT NULL,
            explanation TEXT    NOT NULL
        );
        """
    )
    conn.commit()
    conn.close()


# ── write ─────────────────────────────────────────────────────────────────────

def save_paper(filename: str, summary: str) -> int:
    """
    Insert a paper record and return its new ID.

    Args:
        filename: Name of the PDF file.
        summary:  LLM-generated summary.

    Returns:
        The auto-assigned paper ID.
    """
    timestamp = datetime.now(timezone.utc).isoformat()
    conn = _get_connection()
    cursor = conn.execute(
        "INSERT INTO papers (filename, summary, created_at) VALUES (?, ?, ?)",
        (filename, summary, timestamp),
    )
    paper_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return paper_id


def save_concepts(paper_id: int, concepts: dict[str, str]) -> None:
    """
    Insert concept records for a given paper.

    Args:
        paper_id: ID of the parent paper.
        concepts: Dict mapping concept name → plain-English explanation.
    """
    conn = _get_connection()
    conn.executemany(
        "INSERT INTO concepts (paper_id, name, explanation) VALUES (?, ?, ?)",
        [(paper_id, name, explanation) for name, explanation in concepts.items()],
    )
    conn.commit()
    conn.close()


# ── read ──────────────────────────────────────────────────────────────────────

def get_all_papers() -> list[dict]:
    """Return all papers ordered by most-recent first."""
    conn = _get_connection()
    rows = conn.execute(
        "SELECT id, filename, summary, created_at FROM papers ORDER BY id DESC"
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_concepts(paper_id: int) -> list[dict]:
    """Return all concepts for a given paper."""
    conn = _get_connection()
    rows = conn.execute(
        "SELECT name, explanation FROM concepts WHERE paper_id = ?",
        (paper_id,),
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def delete_paper(paper_id: int) -> None:
    """Delete a paper and all its concepts (cascade)."""
    conn = _get_connection()
    conn.execute("DELETE FROM papers WHERE id = ?", (paper_id,))
    conn.commit()
    conn.close()
