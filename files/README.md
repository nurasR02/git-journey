# Classroom Monitoring System

Real-time AI-powered classroom attendance tracker using YOLOv8 + ByteTrack.

---

## Project Structure

```
classroom_monitor/
├── main.py                          ← Entry point
├── requirements.txt
├── data/                            ← Auto-created: DB + CSV exports
│   ├── attendance.db
│   └── attendance_YYYY-MM-DD.csv
│
├── detection/
│   └── detector.py                  ← YOLOv8 person detector wrapper
│
├── tracking/
│   └── tracker.py                   ← ByteTrack + lightweight ReID
│
├── attendance/
│   └── attendance_manager.py        ← State machine (PRESENT/ABSENT)
│
├── visualization/
│   └── renderer.py                  ← HUD, bounding boxes, badges
│
├── database/
│   └── attendance_db.py             ← SQLite read/write helpers
│
└── utils/
    └── camera.py                    ← Camera open + index scanner
```

---

## Installation

### 1. Python 3.10+ required

```bash
python --version   # must be 3.10 or higher
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> **GPU users (NVIDIA):** Install the CUDA version of PyTorch first:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
> pip install -r requirements.txt
> ```

### 3. Run

```bash
python main.py                              # default webcam (index 0)
python main.py --source 1                   # webcam index 1
python main.py --source http://IP:8080/video  # IP Webcam app
python main.py --device cuda                # use NVIDIA GPU
python main.py --scan-cameras               # find available camera indices
```

---

## Key Controls (while running)

| Key | Action |
|-----|--------|
| `Q` | Quit and save final CSV |
| `E` | Export attendance CSV now |
| `R` | Print today's summary to console |

---

## Architecture Overview

```
Camera Frame
     │
     ▼
┌─────────────────┐
│  PersonDetector  │  YOLOv8 → list of {bbox, conf}
│  (detection/)    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ ClassroomTracker │  ByteTrack assigns persistent IDs
│  (tracking/)     │  ReID re-links returning people
└────────┬────────┘
         │  list of {track_id (canonical), bbox, conf, reid_match}
         ▼
┌──────────────────────┐
│  AttendanceManager    │  State machine per person:
│  (attendance/)        │  PRESENT ↔ ABSENT
│                       │  Writes to SQLite on state change
└──────────┬────────────┘
           │  summary dict
           ▼
┌──────────────────┐
│  FrameRenderer    │  Draws boxes, HUD panel, badges
│  (visualization/) │
└──────────────────┘
```

---

## Attendance Logic

### How a person is counted

1. YOLOv8 detects a bounding box → ByteTrack assigns `track_id = 7`
2. `AttendanceManager` sees ID 7 for the first time today → calls `register_person(7)` → **1 unique attendee**
3. Person leaves frame → ID 7 missing for 45 frames → `record_exit(7)` → state = ABSENT
4. Person returns → ByteTrack gives new `raw_id = 23`, but ReID matches descriptor → `canonical_id` stays 7 → `record_return(7)` → **NOT a new attendee**

### Why duplicates don't occur

- The `is_known_today(track_id)` check in `AttendanceManager` queries SQLite before registering
- ReID colour histogram matching re-links the same physical person to their original canonical ID
- The `exit_grace_frames` buffer prevents false exits from brief occlusions

### Daily reset

`AttendanceManager._check_date_reset()` runs every frame. When `date.today()` changes, the in-memory dict is wiped. The SQLite DB keeps full historical data for all past days.

---

## Database Schema

### `persons` table

| Column | Type | Description |
|--------|------|-------------|
| id | INTEGER PK | Auto-increment |
| date | TEXT | YYYY-MM-DD |
| track_id | INTEGER | Canonical ID |
| reid_key | TEXT | Feature hash |
| first_seen | TEXT | ISO datetime |
| last_seen | TEXT | ISO datetime |
| exits | INTEGER | Times left room |
| returns | INTEGER | Times returned |
| is_present | INTEGER | 1=in room, 0=away |

### `events` table

| Column | Type | Description |
|--------|------|-------------|
| event_type | TEXT | `enter` / `exit` / `return` |
| timestamp | TEXT | ISO datetime |

---

## Model Size Guide

| Model | Size | Speed (CPU) | Speed (GPU) | Best for |
|-------|------|-------------|-------------|----------|
| yolov8n.pt | 3 MB | ~15 fps | ~120 fps | Raspberry Pi, slow machines |
| **yolov8s.pt** | **22 MB** | **~10 fps** | **~80 fps** | **Recommended default** |
| yolov8m.pt | 52 MB | ~6 fps | ~50 fps | Accurate, needs GPU |
| yolov8l.pt | 87 MB | ~3 fps | ~30 fps | High accuracy |

---

## Tuning Guide

### Confidence threshold (`--conf`)
- `0.35` — more detections, more false positives (crowded, dim rooms)
- `0.45` — balanced default
- `0.60` — cleaner but misses partially visible people

### Exit grace frames (`--exit-grace`)
- `20` — fast exit detection (may false-trigger on occlusion)
- `45` — default (~1.5 s at 30 fps)
- `90` — slow exit detection (good for crowded rooms)

### ReID threshold (`reid_cosine_threshold` in `TrackerConfig`)
- `0.15` — very strict, rarely re-links (fewer false re-IDs)
- `0.25` — default balanced
- `0.40` — aggressive re-linking (may merge different people in similar clothing)

### ByteTrack buffer (`lost_track_buffer`)
- `30`  — 1 s grace for lost tracks
- `60`  — 2 s (default)
- `120` — 4 s (good for temporary occlusion behind furniture)

---

## Performance Optimisation Tips

1. **Use GPU**: `--device cuda` gives 5–10x speedup
2. **Lower input size**: `--input-size 320` halves compute cost
3. **Frame skip**: For very slow hardware, process every 2nd or 3rd frame
4. **Reduce resolution**: `--width 640 --height 480`
5. **Use yolov8n**: Fastest model, acceptable accuracy for clear classrooms

---

## ReID Improvement Ideas

1. **Upgrade descriptor**: Replace colour histogram with a deep feature extractor
   (e.g. `torchreid` or `fast-reid`) for much stronger appearance matching
2. **Spatial constraint**: Only attempt ReID matches within a reasonable pixel
   distance from where the person was last seen
3. **Temporal constraint**: Discard lost tracks from pool after N seconds
4. **Clothing colour zones**: Weight the torso crop more than head/feet
5. **Multiple descriptors**: Keep a sliding window of 10–20 descriptors and
   use the median, not the mean, for outlier robustness
