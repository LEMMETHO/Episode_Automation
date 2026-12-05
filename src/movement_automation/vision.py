"""Markerless object tracking and image-based base velocity commands."""

from __future__ import annotations

import cv2
import numpy as np

from . import config
from .schemas import DetectionResult

# Flip these during hardware commissioning if an axis is wired in reverse.
SIGN_Y: float = 1.0
SIGN_OMEGA: float = -1.0

EMA_ALPHA: float = 0.35
ARRIVAL_FRAMES: int = 5


class MarkerlessTracker:
    """YOLOE text-prompt tracker with smoothed normalized image coordinates."""

    def __init__(self, model_path: str = "yoloe-11s-seg.pt") -> None:
        from ultralytics import YOLOE

        self.model = YOLOE(model_path)
        self.device, self.half = self._select_device()
        self._target_labels: list[str] = []
        self.miss_frames: int = 0
        self._ema_u: float | None = None
        self._ema_y2: float | None = None

    @staticmethod
    def _select_device() -> tuple[str, bool]:
        """Prefer CUDA/FP16, then Apple MPS, and finally CPU."""
        import torch

        if torch.cuda.is_available():
            return "cuda:0", True
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps", False
        return "cpu", False

    def set_targets(self, labels: list[str]) -> None:
        """Update YOLOE text embeddings only when the requested labels change."""
        normalized_labels = list(dict.fromkeys(label.strip() for label in labels if label.strip()))
        if normalized_labels == self._target_labels:
            return
        self._target_labels = normalized_labels
        if normalized_labels:
            text_embeddings = self.model.get_text_pe(normalized_labels)
            self.model.set_classes(normalized_labels, text_embeddings)
        self._ema_u = None
        self._ema_y2 = None
        self.miss_frames = 0

    def reset_tracking(self) -> None:
        self._ema_u = self._ema_y2 = None
        self.miss_frames = 0

    def detect(self, frame_bgr: np.ndarray, target_label: str, conf: float = 0.25) -> DetectionResult | None:
        """Return the highest-confidence matching box and smooth its center/bottom."""
        if target_label not in self._target_labels:
            self.set_targets([*self._target_labels, target_label])

        predictions = self.model.predict(
            source=frame_bgr,
            conf=conf,
            device=self.device,
            half=self.half,
            verbose=False,
        )
        if not predictions:
            self.miss_frames += 1
            return None

        result = predictions[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            self.miss_frames += 1
            return None

        names: dict[int, str] = result.names
        target = target_label.casefold()
        candidates: list[tuple[float, list[int]]] = []
        for box in boxes:
            class_id = int(box.cls[0].item())
            if names.get(class_id, "").casefold() != target:
                continue
            coords = box.xyxy[0].detach().cpu().numpy()
            confidence = float(box.conf[0].item())
            candidates.append((confidence, [int(round(value)) for value in coords]))

        if not candidates:
            self.miss_frames += 1
            return None

        confidence, bbox = max(candidates, key=lambda item: item[0])
        height, width = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        raw_u = float(np.clip(((x1 + x2) / 2.0) / max(width, 1), 0.0, 1.0))
        raw_y2 = float(np.clip(y2 / max(height, 1), 0.0, 1.0))
        if self._ema_u is None or self._ema_y2 is None:
            self._ema_u, self._ema_y2 = raw_u, raw_y2
        else:
            self._ema_u = EMA_ALPHA * raw_u + (1.0 - EMA_ALPHA) * self._ema_u
            self._ema_y2 = EMA_ALPHA * raw_y2 + (1.0 - EMA_ALPHA) * self._ema_y2
        self.miss_frames = 0
        return DetectionResult(
            label=target_label,
            u_norm=self._ema_u,
            y2_norm=self._ema_y2,
            bbox=bbox,
            conf=confidence,
        )

    @staticmethod
    def draw_overlay(
        frame_bgr: np.ndarray,
        det: DetectionResult | None,
        u_goal: float,
        y2_stop: float,
        status_text: str,
    ) -> np.ndarray:
        """Render tracking guidance; also exposed as a module-level helper."""
        return draw_overlay(frame_bgr, det, u_goal, y2_stop, status_text)


def draw_overlay(
    frame_bgr: np.ndarray,
    det: DetectionResult | None,
    u_goal: float,
    y2_stop: float,
    status_text: str,
) -> np.ndarray:
    """Draw a readable detection, aim crosshair, stop line, and status text."""
    overlay = frame_bgr.copy()
    height, width = overlay.shape[:2]
    goal_x = int(np.clip(u_goal, 0.0, 1.0) * width)
    stop_y = int(np.clip(y2_stop, 0.0, 1.0) * height)
    cv2.line(overlay, (goal_x, 0), (goal_x, height - 1), (255, 200, 0), 1, cv2.LINE_AA)
    cv2.drawMarker(overlay, (goal_x, height // 2), (255, 200, 0), cv2.MARKER_CROSS, 18, 2)
    cv2.line(overlay, (0, stop_y), (width - 1, stop_y), (0, 200, 255), 2, cv2.LINE_AA)

    if det is not None:
        x1, y1, x2, y2 = det.bbox
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (70, 230, 90), 2)
        cv2.circle(overlay, (int(det.u_norm * width), int(det.y2_norm * height)), 5, (0, 0, 255), -1)
        label = f"{det.label} {det.conf:.2f}  u={det.u_norm:.3f} y2={det.y2_norm:.3f}"
        cv2.putText(overlay, label, (max(x1, 4), max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (70, 230, 90), 2, cv2.LINE_AA)

    cv2.rectangle(overlay, (0, 0), (width, 34), (20, 20, 20), -1)
    cv2.putText(overlay, status_text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 245, 245), 1, cv2.LINE_AA)
    return overlay


_arrival_count: int = 0


def reset_ibvs() -> None:
    global _arrival_count
    _arrival_count = 0


def compute_ibvs_cmd(
    det: DetectionResult | None,
    miss_frames: int,
    u_goal: float,
    y2_stop: float,
) -> tuple[float, float, float, bool]:
    """Compute capped (vx, vy, yaw-rate) commands and a debounced arrival flag."""
    global _arrival_count

    if det is None:
        _arrival_count = 0
        if miss_frames <= 10:
            return 0.0, 0.0, 0.0, False
        return 0.0, 0.0, SIGN_OMEGA * 20.0, False

    horizontal_error = u_goal - det.u_norm
    vertical_error = y2_stop - det.y2_norm
    aligned = abs(horizontal_error) < 0.06 and det.y2_norm >= y2_stop - 0.03
    _arrival_count = _arrival_count + 1 if aligned else 0
    arrived = _arrival_count >= ARRIVAL_FRAMES

    vx = 0.0 if abs(horizontal_error) > 0.25 or det.y2_norm >= y2_stop else 0.8 * vertical_error
    # Turn toward the image target and add a gentle lateral correction close in.
    omega = SIGN_OMEGA * float(np.clip(horizontal_error * 60.0, -config.MAX_OMEGA, config.MAX_OMEGA))
    vy = 0.0
    if det.y2_norm > 0.65:
        vy = SIGN_Y * float(np.clip(horizontal_error * 0.12, -config.MAX_VY, config.MAX_VY))

    vx = float(np.clip(vx, -config.MAX_VX, config.MAX_VX))
    vy = float(np.clip(vy, -config.MAX_VY, config.MAX_VY))
    omega = float(np.clip(omega, -config.MAX_OMEGA, config.MAX_OMEGA))
    if arrived:
        vx = vy = omega = 0.0
    return vx, vy, omega, arrived
