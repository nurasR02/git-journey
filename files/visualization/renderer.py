"""
visualization/renderer.py
──────────────────────────
Clean, production-style frame renderer.

Draws
─────
* Bounding boxes with track ID labels
* Top-left HUD panel: attendance stats + FPS
* Per-person status badge (PRESENT / RETURNED)
* No line visuals whatsoever
"""

from __future__ import annotations
import cv2
import numpy as np
import time
from collections import deque


# ── Colour palette (BGR) ──────────────────────────────────────────────────────
COL_BOX_PRESENT  = (50,  205,  50)    # lime green
COL_BOX_RETURNED = (255, 165,   0)    # orange
COL_BOX_NEW      = (0,   200, 255)    # cyan flash for newly registered
COL_LABEL_BG     = (20,   20,  20)    # near-black background for text
COL_HUD_BG       = (15,   15,  15)
COL_WHITE        = (240, 240, 240)
COL_ACCENT       = (0,   200, 255)
COL_WARN         = (0,    80, 255)    # red-ish for exits


class FrameRenderer:
    def __init__(self, fps_smoothing: int = 30):
        self._frame_times: deque[float] = deque(maxlen=fps_smoothing)
        self._last_tick = time.perf_counter()

    # ── Public API ─────────────────────────────────────────────────────────────

    def render(
        self,
        frame:    np.ndarray,
        tracks:   list[dict],
        summary:  dict,
        new_ids:  set[int],
        reid_ids: set[int],
    ) -> np.ndarray:
        """
        Draw all overlays onto the frame (in-place) and return it.

        Args:
            frame:    BGR frame from camera.
            tracks:   List of active track dicts from ClassroomTracker.
            summary:  Attendance summary dict from AttendanceManager.
            new_ids:  Set of canonical IDs registered this frame (flash cyan).
            reid_ids: Set of canonical IDs re-linked via ReID (flash orange).
        """
        fps = self._tick_fps()
        self._draw_boxes(frame, tracks, new_ids, reid_ids)
        self._draw_hud(frame, summary, fps)
        return frame

    # ── Drawing helpers ────────────────────────────────────────────────────────

    def _draw_boxes(
        self,
        frame:    np.ndarray,
        tracks:   list[dict],
        new_ids:  set[int],
        reid_ids: set[int],
    ) -> None:
        for t in tracks:
            cid  = t["track_id"]
            x1, y1, x2, y2 = t["bbox"]
            conf = t["conf"]

            # Pick colour
            if cid in new_ids:
                colour = COL_BOX_NEW
            elif cid in reid_ids:
                colour = COL_BOX_RETURNED
            else:
                colour = COL_BOX_PRESENT

            # Bounding box (slightly thicker for visibility)
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)

            # Corner accents (makes box look cleaner)
            self._draw_corner_accents(frame, x1, y1, x2, y2, colour)

            # Label: "ID 7  93%"
            label      = f"ID {cid}  {conf*100:.0f}%"
            status_tag = "NEW" if cid in new_ids else ("RETURN" if cid in reid_ids else "")

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.45, 1)
            lx, ly = x1, max(y1 - 4, th + 6)

            # Label background pill
            cv2.rectangle(frame, (lx, ly - th - 4), (lx + tw + 8, ly + 2),
                          COL_LABEL_BG, -1)
            cv2.putText(frame, label, (lx + 4, ly - 2),
                        cv2.FONT_HERSHEY_DUPLEX, 0.45, colour, 1, cv2.LINE_AA)

            # Status badge
            if status_tag:
                badge_col = COL_BOX_NEW if status_tag == "NEW" else COL_BOX_RETURNED
                (bw, bh), _ = cv2.getTextSize(status_tag, cv2.FONT_HERSHEY_DUPLEX, 0.38, 1)
                bx, by = x2 - bw - 10, y1 + bh + 6
                cv2.rectangle(frame, (bx - 2, by - bh - 2), (bx + bw + 4, by + 2),
                              badge_col, -1)
                cv2.putText(frame, status_tag, (bx, by - 1),
                            cv2.FONT_HERSHEY_DUPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)

    def _draw_corner_accents(
        self, frame: np.ndarray,
        x1: int, y1: int, x2: int, y2: int,
        colour: tuple, length: int = 12, thickness: int = 2,
    ) -> None:
        """Draw small corner brackets instead of full rectangle (cleaner look)."""
        for px, py, sx, sy in [
            (x1, y1, +1, +1), (x2, y1, -1, +1),
            (x1, y2, +1, -1), (x2, y2, -1, -1),
        ]:
            cv2.line(frame, (px, py), (px + sx * length, py), colour, thickness)
            cv2.line(frame, (px, py), (px, py + sy * length), colour, thickness)

    def _draw_hud(
        self,
        frame:   np.ndarray,
        summary: dict,
        fps:     float,
    ) -> None:
        """Semi-transparent HUD panel in the top-left corner."""
        fh, fw = frame.shape[:2]
        panel_w, panel_h = 240, 160
        margin = 12

        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay,
                      (margin, margin),
                      (margin + panel_w, margin + panel_h),
                      COL_HUD_BG, -1)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

        # Panel border
        cv2.rectangle(frame,
                      (margin, margin),
                      (margin + panel_w, margin + panel_h),
                      COL_ACCENT, 1)

        # Title bar
        cv2.rectangle(frame,
                      (margin, margin),
                      (margin + panel_w, margin + 22),
                      COL_ACCENT, -1)
        cv2.putText(frame, "CLASSROOM MONITOR",
                    (margin + 6, margin + 15),
                    cv2.FONT_HERSHEY_DUPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)

        # Stats rows
        rows = [
            ("In Room Now",    str(summary.get("currently_in_room",  0)), COL_WHITE),
            ("Unique Today",   str(summary.get("total_unique_today", 0)), COL_ACCENT),
            ("Total Exits",    str(summary.get("total_exits",        0)), COL_WARN),
            ("Returns",        str(summary.get("total_returns",      0)), COL_BOX_RETURNED),
            ("FPS",            f"{fps:.1f}",                             COL_WHITE),
        ]

        y = margin + 38
        for label, value, col in rows:
            cv2.putText(frame, label,
                        (margin + 8, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1, cv2.LINE_AA)
            cv2.putText(frame, value,
                        (margin + panel_w - 40, y),
                        cv2.FONT_HERSHEY_DUPLEX, 0.48, col, 1, cv2.LINE_AA)
            # Subtle divider
            cv2.line(frame,
                     (margin + 4, y + 5),
                     (margin + panel_w - 4, y + 5),
                     (40, 40, 40), 1)
            y += 22

    # ── FPS counter ────────────────────────────────────────────────────────────

    def _tick_fps(self) -> float:
        now = time.perf_counter()
        self._frame_times.append(now - self._last_tick)
        self._last_tick = now
        if len(self._frame_times) < 2:
            return 0.0
        avg = sum(self._frame_times) / len(self._frame_times)
        return 1.0 / avg if avg > 0 else 0.0
