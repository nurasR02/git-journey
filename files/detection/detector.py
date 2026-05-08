"""
detection/detector.py
─────────────────────
YOLOv8 person-only detector wrapper.

Model size recommendations
──────────────────────────
  yolov8n.pt  — nano   (~3 MB)   fastest, OK for well-lit classrooms
  yolov8s.pt  — small  (~22 MB)  good balance ← recommended default
  yolov8m.pt  — medium (~52 MB)  better accuracy, needs GPU
  yolov8l.pt  — large  (~87 MB)  high accuracy, requires decent GPU
  yolov8x.pt  — xlarge           research/offline use only

GPU acceleration
────────────────
  If a CUDA GPU is available, set device="cuda" and the model will
  automatically use it. On CPU-only machines use device="cpu".
  For Raspberry Pi use "cpu" and yolov8n.pt.
"""

from ultralytics import YOLO
import numpy as np


PERSON_CLASS_ID = 0   # COCO dataset: 0 = person


class PersonDetector:
    def __init__(
        self,
        model_path: str = "yolov8s.pt",
        confidence: float = 0.45,
        iou_threshold: float = 0.45,
        device: str = "cpu",
        input_size: int = 640,
    ):
        """
        Args:
            model_path:    YOLO weights file (.pt).  Downloaded on first run.
            confidence:    Minimum detection confidence (0–1).
                           Lower → more detections but more false positives.
                           Raise to 0.55–0.65 in clear environments.
            iou_threshold: NMS IoU threshold.  Lower → fewer overlapping boxes.
            device:        'cpu' | 'cuda' | 'cuda:0' | 'mps' (Apple Silicon)
            input_size:    Inference resolution.  320 = fast, 640 = default, 1280 = accurate.
        """
        self.model      = YOLO(model_path)
        self.conf       = confidence
        self.iou        = iou_threshold
        self.device     = device
        self.input_size = input_size

    # ── Public API ─────────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> list[dict]:
        """
        Run inference on one BGR frame.

        Returns a list of dicts:
            {
              "bbox":  [x1, y1, x2, y2],   # pixel coords
              "conf":  float,               # confidence score
              "area":  int,                 # bounding-box area in pixels
            }
        """
        results = self.model(
            frame,
            classes=[PERSON_CLASS_ID],
            conf=self.conf,
            iou=self.iou,
            imgsz=self.input_size,
            device=self.device,
            verbose=False,
        )

        detections = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf            = float(box.conf[0])
                detections.append({
                    "bbox": [x1, y1, x2, y2],
                    "conf": conf,
                    "area": (x2 - x1) * (y2 - y1),
                })
        return detections

    def detect_raw(self, frame: np.ndarray):
        """
        Return raw ultralytics Results objects (needed by ByteTrack integration).
        """
        return self.model(
            frame,
            classes=[PERSON_CLASS_ID],
            conf=self.conf,
            iou=self.iou,
            imgsz=self.input_size,
            device=self.device,
            verbose=False,
        )
