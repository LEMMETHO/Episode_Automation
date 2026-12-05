"""Live visual calibration helper for normalized object coordinates."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from . import config
from .vision import MarkerlessTracker, draw_overlay


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("object_name", help="Text label to detect, such as 'red cup'")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--image", type=Path, help="Optional still image for one-shot calibration")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument("--stop", type=float, default=config.Y2_PICK_STOP, help="Draw the Y2 stop line")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    tracker = MarkerlessTracker()
    tracker.set_targets([args.object_name])

    if args.image is not None:
        frame = cv2.imread(str(args.image))
        if frame is None:
            raise SystemExit(f"Could not read image: {args.image}")
        detection = tracker.detect(frame, args.object_name, args.conf)
        annotated = draw_overlay(frame, detection, config.U_GOAL, args.stop, "Image calibration")
        if detection is None:
            print("No detection")
        else:
            print(f"u_norm={detection.u_norm:.4f} y2_norm={detection.y2_norm:.4f}")
        cv2.imshow("Vision calibration", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise SystemExit(f"Could not open webcam index {args.camera}")
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Camera frame unavailable")
                break
            detection = tracker.detect(frame, args.object_name, args.conf)
            if detection is None:
                status = f"Searching for {args.object_name}"
                print("u_norm=-- y2_norm=--")
            else:
                status = f"{args.object_name}: u={detection.u_norm:.3f} y2={detection.y2_norm:.3f}"
                print(f"u_norm={detection.u_norm:.4f} y2_norm={detection.y2_norm:.4f}")
            annotated = draw_overlay(frame, detection, config.U_GOAL, args.stop, status)
            cv2.imshow("Vision calibration", annotated)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
