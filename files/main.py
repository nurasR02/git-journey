"""
main.py
───────
Classroom Monitoring System — main entry point.

Usage
─────
  python main.py                                    # default webcam
  python main.py --source 1                         # camera index 1
  python main.py --source http://IP:8080/video      # IP Webcam
  python main.py --source http://IP:4747/video      # DroidCam
  python main.py --model yolov8s.pt                 # model size
  python main.py --device cuda                      # GPU
  python main.py --scan-cameras                     # find camera indices
  python main.py --export-csv                       # export CSV and quit

Keys while running
──────────────────
  Q  quit          E  export CSV          R  print summary
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import cv2
from datetime import date
from ultralytics import YOLO

from tracking.tracker              import ClassroomTracker, TrackerConfig
from attendance.attendance_manager import AttendanceManager
from visualization.renderer        import FrameRenderer
from database.attendance_db        import export_today_csv, get_today_summary
from utils.camera                  import open_camera, scan_cameras


def parse_args():
    p = argparse.ArgumentParser(description="Classroom Monitoring System")
    p.add_argument("--source",      default=0,            help="Camera index or URL")
    p.add_argument("--model",       default="yolov8s.pt", help="YOLO weights file")
    p.add_argument("--device",      default="cpu",        help="cpu | cuda | mps")
    p.add_argument("--width",       default=1280, type=int)
    p.add_argument("--height",      default=720,  type=int)
    p.add_argument("--exit-grace",  default=45,   type=int,
                   help="Frames before recording an exit (~1.5 s at 30 fps)")
    p.add_argument("--scan-cameras", action="store_true")
    p.add_argument("--export-csv",   action="store_true")
    return p.parse_args()


def main():
    args = parse_args()

    if args.scan_cameras:
        print("Scanning for cameras...")
        scan_cameras()
        return

    if args.export_csv:
        path = export_today_csv()
        print(f"Exported: {path}")
        return

    # Parse source — integer index or string URL
    source = args.source
    try:
        source = int(source)
    except (ValueError, TypeError):
        pass

    # ── Load model (shared between detector + tracker) ─────────────────────────
    print("[Init] Loading YOLO model...")
    model = YOLO(args.model)
    if args.device != "cpu":
        model.to(args.device)

    # ── Build components ───────────────────────────────────────────────────────
    tracker    = ClassroomTracker(model=model, config=TrackerConfig())
    attendance = AttendanceManager(exit_grace_frames=args.exit_grace)
    renderer   = FrameRenderer()

    print("[Init] Opening camera...")
    cap = open_camera(source, width=args.width, height=args.height)

    print("[Init] System ready.  Q=quit  E=export CSV  R=summary")
    print(f"[Init] Today: {date.today().isoformat()}")

    # Flash badge state: show NEW / RETURN label for ~45 frames
    registered_session: set[int] = set()
    new_flash:  dict[int, int]   = {}
    reid_flash: dict[int, int]   = {}
    FLASH = 45

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame read failed — retrying...")
            continue

        # ── Track (detect + assign IDs) ────────────────────────────────────────
        tracks = tracker.update(frame)

        # ── Flash badge bookkeeping ────────────────────────────────────────────
        for t in tracks:
            cid = t["track_id"]
            if cid not in registered_session:
                registered_session.add(cid)
                new_flash[cid] = FLASH
            if t["reid_match"] and cid not in new_flash:
                reid_flash[cid] = FLASH

        for d in [new_flash, reid_flash]:
            for cid in list(d):
                d[cid] -= 1
                if d[cid] <= 0:
                    del d[cid]

        # ── Attendance state machine ───────────────────────────────────────────
        summary = attendance.update(tracks)

        # ── Render ─────────────────────────────────────────────────────────────
        frame = renderer.render(
            frame, tracks, summary,
            new_ids  = set(new_flash.keys()),
            reid_ids = set(reid_flash.keys()),
        )

        cv2.imshow("Classroom Monitor", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("e"):
            path = export_today_csv()
            print(f"[Export] {path}")
        elif key == ord("r"):
            s = get_today_summary()
            print("\n── Summary ──────────────────────────")
            for k, v in s.items():
                print(f"  {k:<22} {v}")
            print("─────────────────────────────────────\n")

    cap.release()
    cv2.destroyAllWindows()

    path = export_today_csv()
    print(f"\n[Done] Attendance saved: {path}")
    s = get_today_summary()
    print("── Final Summary ────────────────────")
    for k, v in s.items():
        print(f"  {k:<22} {v}")


if __name__ == "__main__":
    main()