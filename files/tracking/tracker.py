"""
tracking/tracker.py
───────────────────
Uses YOLO's built-in .track() method (ByteTrack internally) which is
fully compatible with all modern ultralytics versions — no manual
BYTETracker instantiation needed.

Also maintains a lightweight colour-histogram ReID layer on top to
re-link returning people to their original canonical ID.
"""

from __future__ import annotations
import numpy as np
import cv2
from collections import deque
from dataclasses import dataclass, field
from typing import Optional
from ultralytics import YOLO


# ── Configuration ──────────────────────────────────────────────────────────────

@dataclass
class TrackerConfig:
    reid_cosine_threshold: float = 0.25   # lower = stricter ReID matching
    reid_history_len:      int   = 5      # appearance descriptors kept per track
    lost_pool_max:         int   = 50     # max lost tracks kept for ReID


# ── Appearance descriptor (lightweight ReID) ───────────────────────────────────

def _colour_histogram(crop: np.ndarray, bins: int = 32) -> np.ndarray:
    """L2-normalised HSV colour histogram — fast and good enough for ReID."""
    if crop is None or crop.size == 0:
        return np.zeros(bins * 3, dtype=np.float32)
    hsv  = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = [
        cv2.calcHist([hsv], [ch], None, [bins], [0, 256]).flatten()
        for ch in range(3)
    ]
    descriptor = np.concatenate(hist).astype(np.float32)
    norm = np.linalg.norm(descriptor)
    return descriptor / norm if norm > 0 else descriptor


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(1.0 - np.dot(a, b))


# ── Per-track appearance memory ────────────────────────────────────────────────

@dataclass
class TrackMemory:
    track_id:    int
    descriptors: deque = field(default_factory=lambda: deque(maxlen=5))

    def add(self, desc: np.ndarray):
        self.descriptors.append(desc)

    def mean_descriptor(self) -> Optional[np.ndarray]:
        if not self.descriptors:
            return None
        m    = np.stack(self.descriptors).mean(axis=0)
        norm = np.linalg.norm(m)
        return m / norm if norm > 0 else m


# ── Main tracker ───────────────────────────────────────────────────────────────

class ClassroomTracker:
    """
    Wraps YOLO's built-in .track() for ByteTrack tracking and adds a
    ReID layer that re-links returning people to their original ID.
    """

    def __init__(self, model: YOLO, config: TrackerConfig | None = None):
        """
        Args:
            model:  The same YOLO instance used in main.py.
            config: Optional ReID configuration.
        """
        self.model  = model
        self.cfg    = config or TrackerConfig()

        self._memory:    dict[int, TrackMemory] = {}
        self._lost_pool: dict[int, TrackMemory] = {}
        self._id_remap:  dict[int, int]         = {}

        self.frame_h = 0
        self.frame_w = 0

    # ── Public API ─────────────────────────────────────────────────────────────

    def update(self, frame: np.ndarray) -> list[dict]:
        """
        Run YOLO tracking on one frame.

        Returns list of dicts:
            { "track_id", "raw_id", "bbox", "conf", "reid_match" }
        """
        self.frame_h, self.frame_w = frame.shape[:2]

        results = self.model.track(
            frame,
            persist=True,
            classes=[0],
            conf=0.45,
            iou=0.45,
            tracker="bytetrack.yaml",
            verbose=False,
        )

        active_raw_ids = set()
        output         = []

        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                if box.id is None:
                    continue

                raw_id          = int(box.id[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf            = float(box.conf[0])

                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(self.frame_w, x2), min(self.frame_h, y2)

                active_raw_ids.add(raw_id)

                crop = frame[y1:y2, x1:x2]
                desc = _colour_histogram(crop)

                reid_match = False
                if raw_id not in self._memory:
                    canonical_id, reid_match = self._try_reid(raw_id, desc)
                    self._id_remap[raw_id]   = canonical_id
                    self._memory[raw_id]     = TrackMemory(track_id=raw_id)

                self._memory[raw_id].add(desc)
                canonical_id = self._id_remap.get(raw_id, raw_id)

                output.append({
                    "track_id":   canonical_id,
                    "raw_id":     raw_id,
                    "bbox":       [x1, y1, x2, y2],
                    "conf":       conf,
                    "reid_match": reid_match,
                })

        self._handle_lost(active_raw_ids)
        return output

    # ── Internal ───────────────────────────────────────────────────────────────

    def _try_reid(self, new_raw_id: int, desc: np.ndarray) -> tuple[int, bool]:
        if not self._lost_pool:
            return new_raw_id, False

        best_id, best_dist = None, float("inf")
        for lost_id, mem in self._lost_pool.items():
            mean = mem.mean_descriptor()
            if mean is None:
                continue
            d = _cosine_distance(desc, mean)
            if d < best_dist:
                best_dist, best_id = d, lost_id

        if best_dist < self.cfg.reid_cosine_threshold and best_id is not None:
            canonical = self._id_remap.get(best_id, best_id)
            del self._lost_pool[best_id]
            return canonical, True

        return new_raw_id, False

    def _handle_lost(self, active_raw_ids: set[int]) -> None:
        for raw_id in list(self._memory):
            if raw_id not in active_raw_ids:
                self._lost_pool[raw_id] = self._memory.pop(raw_id)

        if len(self._lost_pool) > self.cfg.lost_pool_max:
            excess = len(self._lost_pool) - self.cfg.lost_pool_max
            for k in list(self._lost_pool)[:excess]:
                del self._lost_pool[k]