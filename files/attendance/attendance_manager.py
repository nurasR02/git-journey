"""
attendance/attendance_manager.py
─────────────────────────────────
Stateful attendance engine.

State machine per person
─────────────────────────
  UNKNOWN  ──seen──►  PRESENT  ──gone N frames──►  ABSENT
                          ▲                            │
                          └────────seen again──────────┘
                               (counted as RETURN,
                                NOT as new attendee)

Key design decisions
────────────────────
* A person is "gone" only after being missing for `exit_grace_frames`
  consecutive frames.  This prevents false exits from brief occlusion.
* Returning people are matched by their canonical (ReID-stable) track_id.
* Attendance resets automatically when the date changes.
* All state changes are written to the SQLite database in real time.
"""

from __future__ import annotations
from enum import Enum, auto
from datetime import date
from dataclasses import dataclass, field
from database.attendance_db import (
    init_db,
    register_person,
    update_last_seen,
    record_exit,
    record_return,
    is_known_today,
    is_present,
    get_today_summary,
)


class PersonState(Enum):
    PRESENT = auto()
    ABSENT  = auto()


@dataclass
class PersonRecord:
    canonical_id:   int
    state:          PersonState = PersonState.PRESENT
    frames_missing: int         = 0   # consecutive frames not seen
    total_frames:   int         = 0   # total frames seen today


class AttendanceManager:
    def __init__(self, exit_grace_frames: int = 45):
        """
        Args:
            exit_grace_frames: How many consecutive frames a person must be
                               absent before we record an exit event.
                               At 30 fps → 45 frames ≈ 1.5 seconds grace.
                               Increase for higher cameras / slower movement.
        """
        self.exit_grace = exit_grace_frames

        # In-memory state: canonical_id → PersonRecord
        self._records: dict[int, PersonRecord] = {}

        self._today = date.today().isoformat()
        init_db()

    # ── Public API ─────────────────────────────────────────────────────────────

    def update(self, active_tracks: list[dict]) -> dict:
        """
        Called every frame with the list of currently visible tracks.

        active_tracks items:
            { "track_id": int (canonical), "bbox": [...], "conf": float, ... }

        Returns a summary dict suitable for the UI overlay.
        """
        self._check_date_reset()

        seen_ids = {t["track_id"] for t in active_tracks}

        # ── Process currently visible people ──────────────────────────────────
        for track in active_tracks:
            cid = track["track_id"]

            if cid not in self._records:
                # First time we see this ID today
                self._records[cid] = PersonRecord(canonical_id=cid)
                if not is_known_today(cid):
                    register_person(cid)          # new unique attendee
                else:
                    # Known from DB but not in memory (e.g. app restarted)
                    if not is_present(cid):
                        record_return(cid)
                    self._records[cid].state = PersonState.PRESENT
            else:
                rec = self._records[cid]
                if rec.state == PersonState.ABSENT:
                    # Person came back
                    rec.state          = PersonState.PRESENT
                    rec.frames_missing = 0
                    record_return(cid)
                else:
                    rec.frames_missing = 0

            self._records[cid].total_frames += 1
            update_last_seen(cid)

        # ── Process people not seen this frame ────────────────────────────────
        for cid, rec in self._records.items():
            if cid not in seen_ids and rec.state == PersonState.PRESENT:
                rec.frames_missing += 1
                if rec.frames_missing >= self.exit_grace:
                    rec.state = PersonState.ABSENT
                    record_exit(cid)

        return self._build_summary(seen_ids)

    def get_present_ids(self) -> set[int]:
        return {
            cid for cid, rec in self._records.items()
            if rec.state == PersonState.PRESENT
        }

    # ── Internal ───────────────────────────────────────────────────────────────

    def _build_summary(self, seen_ids: set[int]) -> dict:
        db = get_today_summary()
        return {
            "currently_in_room": len(seen_ids),
            "total_unique_today": db["total_unique"] or 0,
            "total_exits":        db["total_exits"]  or 0,
            "total_returns":      db["total_returns"] or 0,
            "present_ids":        list(seen_ids),
        }

    def _check_date_reset(self) -> None:
        """If the calendar day changed, wipe in-memory state (DB keeps history)."""
        today = date.today().isoformat()
        if today != self._today:
            self._records.clear()
            self._today = today
