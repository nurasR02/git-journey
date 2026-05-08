"""
database/attendance_db.py
─────────────────────────
SQLite-backed attendance store.

Schema
──────
persons
  id            INTEGER PK   — auto-increment row id
  date          TEXT         — YYYY-MM-DD (resets each day)
  track_id      INTEGER      — tracker-assigned ID for this session
  reid_key      TEXT         — ReID feature hash (helps re-link across sessions)
  first_seen    TEXT         — ISO datetime, first detection today
  last_seen     TEXT         — ISO datetime, most recent detection
  exits         INTEGER      — how many times person left the room today
  returns       INTEGER      — how many times person returned today
  is_present    INTEGER      — 1 = currently in room, 0 = absent
"""

import sqlite3
import json
from datetime import date, datetime
from pathlib import Path


DB_PATH = Path(__file__).parent.parent / "data" / "attendance.db"


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create tables if they don't exist yet."""
    with _connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS persons (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                date        TEXT    NOT NULL,
                track_id    INTEGER NOT NULL,
                reid_key    TEXT    DEFAULT '',
                first_seen  TEXT    NOT NULL,
                last_seen   TEXT    NOT NULL,
                exits       INTEGER DEFAULT 0,
                returns     INTEGER DEFAULT 0,
                is_present  INTEGER DEFAULT 1
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS events (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                date        TEXT    NOT NULL,
                track_id    INTEGER NOT NULL,
                event_type  TEXT    NOT NULL,   -- 'enter' | 'exit' | 'return'
                timestamp   TEXT    NOT NULL
            )
        """)
        conn.commit()


# ── Write helpers ──────────────────────────────────────────────────────────────

def register_person(track_id: int, reid_key: str = "") -> None:
    """Insert a brand-new attendee for today."""
    today = date.today().isoformat()
    now   = datetime.now().isoformat(timespec="seconds")
    with _connect() as conn:
        conn.execute("""
            INSERT INTO persons (date, track_id, reid_key, first_seen, last_seen, is_present)
            VALUES (?, ?, ?, ?, ?, 1)
        """, (today, track_id, reid_key, now, now))
        conn.execute("""
            INSERT INTO events (date, track_id, event_type, timestamp)
            VALUES (?, ?, 'enter', ?)
        """, (today, track_id, now))
        conn.commit()


def update_last_seen(track_id: int) -> None:
    """Bump last_seen timestamp for an existing record today."""
    today = date.today().isoformat()
    now   = datetime.now().isoformat(timespec="seconds")
    with _connect() as conn:
        conn.execute("""
            UPDATE persons SET last_seen = ?, is_present = 1
            WHERE date = ? AND track_id = ?
        """, (now, today, track_id))
        conn.commit()


def record_exit(track_id: int) -> None:
    """Mark a person as no longer in the room."""
    today = date.today().isoformat()
    now   = datetime.now().isoformat(timespec="seconds")
    with _connect() as conn:
        conn.execute("""
            UPDATE persons SET is_present = 0, exits = exits + 1, last_seen = ?
            WHERE date = ? AND track_id = ?
        """, (now, today, track_id))
        conn.execute("""
            INSERT INTO events (date, track_id, event_type, timestamp)
            VALUES (?, ?, 'exit', ?)
        """, (today, track_id, now))
        conn.commit()


def record_return(track_id: int) -> None:
    """Mark a previously-seen person as back in the room (not a new attendee)."""
    today = date.today().isoformat()
    now   = datetime.now().isoformat(timespec="seconds")
    with _connect() as conn:
        conn.execute("""
            UPDATE persons SET is_present = 1, returns = returns + 1, last_seen = ?
            WHERE date = ? AND track_id = ?
        """, (now, today, track_id))
        conn.execute("""
            INSERT INTO events (date, track_id, event_type, timestamp)
            VALUES (?, ?, 'return', ?)
        """, (today, track_id, now))
        conn.commit()


# ── Read helpers ───────────────────────────────────────────────────────────────

def get_today_summary() -> dict:
    """Return aggregated attendance numbers for today."""
    today = date.today().isoformat()
    with _connect() as conn:
        row = conn.execute("""
            SELECT
                COUNT(*)                        AS total_unique,
                SUM(is_present)                 AS currently_present,
                SUM(exits)                      AS total_exits,
                SUM(returns)                    AS total_returns
            FROM persons
            WHERE date = ?
        """, (today,)).fetchone()
    return dict(row) if row else {
        "total_unique": 0, "currently_present": 0,
        "total_exits": 0,  "total_returns": 0
    }


def get_today_records() -> list[dict]:
    """Return all person records for today."""
    today = date.today().isoformat()
    with _connect() as conn:
        rows = conn.execute("""
            SELECT * FROM persons WHERE date = ? ORDER BY first_seen
        """, (today,)).fetchall()
    return [dict(r) for r in rows]


def is_known_today(track_id: int) -> bool:
    """True if this track_id was already registered today."""
    today = date.today().isoformat()
    with _connect() as conn:
        row = conn.execute("""
            SELECT 1 FROM persons WHERE date = ? AND track_id = ? LIMIT 1
        """, (today, track_id)).fetchone()
    return row is not None


def is_present(track_id: int) -> bool:
    """True if person is currently marked as present."""
    today = date.today().isoformat()
    with _connect() as conn:
        row = conn.execute("""
            SELECT is_present FROM persons WHERE date = ? AND track_id = ?
        """, (today, track_id)).fetchone()
    return bool(row["is_present"]) if row else False


def export_today_csv(path: str | None = None) -> str:
    """Export today's attendance to a CSV file. Returns file path."""
    import csv
    today   = date.today().isoformat()
    records = get_today_records()
    out     = path or str(Path(__file__).parent.parent / "data" / f"attendance_{today}.csv")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "id", "date", "track_id", "reid_key",
            "first_seen", "last_seen", "exits", "returns", "is_present"
        ])
        writer.writeheader()
        writer.writerows(records)
    return out
