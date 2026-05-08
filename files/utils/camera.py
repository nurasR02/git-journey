"""
utils/camera.py
───────────────
Camera initialisation helpers with auto-detection and graceful fallback.
"""

import cv2
import sys


def open_camera(
    source: int | str = 0,
    width:  int = 1280,
    height: int = 720,
    fps:    int = 30,
) -> cv2.VideoCapture:
    """
    Open a camera by index or URL and apply preferred settings.

    Args:
        source: Integer index (0 = default webcam) or string URL
                e.g. "http://192.168.1.5:8080/video"  (IP Webcam)
                     "http://192.168.1.5:4747/video"  (DroidCam)
                     "/dev/video0"                     (Linux V4L2)
        width, height: Requested resolution (camera may override).
        fps: Requested frame rate.
    """
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"[ERROR] Could not open camera source: {source}")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS,          fps)

    # Reduce internal buffer to minimise latency
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # Verify
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_f = cap.get(cv2.CAP_PROP_FPS)
    print(f"[Camera] Opened: {actual_w}x{actual_h} @ {actual_f:.0f} fps  source={source}")

    return cap


def scan_cameras(max_index: int = 8) -> list[int]:
    """Return list of working camera indices (useful for debugging)."""
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                found.append(i)
                print(f"  index {i} → WORKS")
            else:
                print(f"  index {i} → opens but no frame")
        cap.release()
    return found
