"""Markerless object tracking and image-based base velocity commands."""

from __future__ import annotations

import logging
import time
from contextlib import nullcontext

import cv2
import numpy as np

from . import config
from .schemas import DetectionResult

# Flip these during hardware commissioning if an axis is wired in reverse.
SIGN_Y: float = 1.0
SIGN_OMEGA: float = 1.0  # Positive yaw turns left (counter-clockwise).

EMA_ALPHA: float = 0.35
ARRIVAL_FRAMES: int = 5
log = logging.getLogger(__name__)


class MarkerlessTracker:
    """YOLOE text-prompt tracker with smoothed normalized image coordinates."""

    def __init__(self, model_path: str = "yoloe-11s-seg.pt") -> None:
        from ultralytics import YOLOE

        self.model = YOLOE(model_path)
        self.device, self.half = self._select_device()
        self._target_labels: list[str] = []
        self._embedding_cache = None
        self._next_miss_log = 0.0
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
        """Start a fresh predictor, reusing the text embeddings for repeated episodes."""
        import torch

        normalized_labels = list(dict.fromkeys(label.strip() for label in labels if label.strip()))
        key = tuple(normalized_labels)
        if normalized_labels:
            if self._embedding_cache is not None and self._embedding_cache[0] == key:
                text_embeddings = self._embedding_cache[1]
                self.model.to(device=self.device, dtype=torch.float32)
            else:
                self.model.to(device="cpu", dtype=torch.float32)
                try:
                    text_embeddings = self.model.get_text_pe(normalized_labels).float()
                finally:
                    self.model.to(device=self.device, dtype=torch.float32)
                text_embeddings = text_embeddings.detach().to(self.device)
                self._embedding_cache = (key, text_embeddings)
        self.model.predictor = None
        if normalized_labels:
            self.model.set_classes(normalized_labels, text_embeddings)
        self._target_labels = normalized_labels
        self.reset_tracking()

    def reset_tracking(self) -> None:
        self._ema_u = self._ema_y2 = None
        self.miss_frames = 0
        self._next_miss_log = 0.0

    def detect(self, frame_bgr: np.ndarray, target_label: str, conf: float = 0.25, *,
               camera_key: str = config.BASE_CAM_KEY) -> DetectionResult | None:
        """Return the highest-confidence matching box and smooth its center/bottom."""
        if target_label not in self._target_labels:
            self.set_targets([*self._target_labels, target_label])

        sample = time.monotonic() >= self._next_miss_log
        scores = None

        def capture_scores(head, inputs, output):
            nonlocal scores
            # Native YOLOE heads return pre-NMS class logits alongside decoded boxes.
            if isinstance(output, tuple) and isinstance(output[-1], dict):
                raw = output[-1]
                scores = raw.get("one2one", raw).get("scores")

        hook = self.model.model.model[-1].register_forward_hook(capture_scores) if sample else nullcontext()
        with hook:
            predictions = self.model.predict(
                source=frame_bgr, conf=conf, device=self.device,
                quantize=16 if self.half else None, verbose=False,
            )
        result = predictions[0] if predictions else None
        boxes = result.boxes if result is not None and result.boxes is not None else ()
        target = target_label.casefold()
        candidates: list[tuple[float, list[int]]] = []
        for box in boxes:
            class_id = int(box.cls[0].item())
            if result.names.get(class_id, "").casefold() != target:
                continue
            coords = box.xyxy[0].detach().cpu().numpy()
            confidence = float(box.conf[0].item())
            candidates.append((confidence, [int(round(value)) for value in coords]))

        if sample:
            self._next_miss_log = time.monotonic() + 5.0
        if not candidates:
            self.miss_frames += 1
            if sample:
                top = f"{scores.max().sigmoid().item():.4f}" if scores is not None and scores.numel() else "unavailable"
                log.warning("No target on camera=%s target=%r labels=%s device=%s top_raw_conf=%s threshold=%.2f",
                            camera_key, target_label, self._target_labels, self.device, top, conf)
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
    *,
    pickup: bool = False,
    aim_y: float | None = None,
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
        if pickup:
            aim_y = pickup_aim_y(det, height)
        tracked_y = det.y2_norm if aim_y is None else aim_y
        cv2.circle(overlay, (int(det.u_norm * width), int(tracked_y * height)), 5, (0, 0, 255), -1)
        label = f"{det.label} {det.conf:.2f}  u={det.u_norm:.3f} {'aim' if aim_y is not None else 'y2'}={tracked_y:.3f}"
        cv2.putText(overlay, label, (max(x1, 4), max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (70, 230, 90), 2, cv2.LINE_AA)

    cv2.rectangle(overlay, (0, 0), (width, 34), (20, 20, 20), -1)
    cv2.putText(overlay, status_text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 245, 245), 1, cv2.LINE_AA)
    return overlay


_arrival_count: int = 0


def pickup_aim_y(det: DetectionResult, height: int) -> float:
    _, top, _, bottom = det.bbox
    return (top + config.PICK_AIM_FRACTION * (bottom - top)) / height


def needs_pickup_creep(det: DetectionResult, height: int) -> bool:
    return det.bbox[3] / height >= config.PICK_CLIP_Y and pickup_aim_y(det, height) < config.PICK_AIM_STOP


def box_aim_y(det: DetectionResult, height: int) -> float:
    _, top, _, bottom = det.bbox
    return (top + 0.5 * (bottom - top)) / height


def needs_box_creep(det: DetectionResult, height: int, u_goal: float) -> bool:
    return (abs(u_goal - det.u_norm) < config.BOX_CREEP_X_TOLERANCE
            and det.bbox[3] / height >= config.BOX_CREEP_Y_MAX)


def reset_ibvs() -> None:
    global _arrival_count
    _arrival_count = 0


def compute_ibvs_cmd(
    det: DetectionResult | None,
    miss_frames: int,
    u_goal: float,
    y2_stop: float,
    *,
    pickup_frame_shape: tuple[int, int] | None = None,
    box_frame_shape: tuple[int, int] | None = None,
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
    close = det.y2_norm >= y2_stop - 0.03
    shape = box_frame_shape or pickup_frame_shape
    if shape is not None:
        height, width = shape
        x1, y1, x2, y2 = det.bbox
        area = (x2 - x1) * (y2 - y1) / (width * height)
        if box_frame_shape is not None:
            if needs_box_creep(det, height, u_goal):
                _arrival_count = 0
                return config.BOX_CREEP_VX, 0.0, 0.0, False
            aim_error = config.BOX_ARRIVAL_Y - box_aim_y(det, height)
            area_stop = config.BOX_ARRIVAL_AREA
            clip_y = config.BOX_CREEP_Y_MAX
        else:
            if needs_pickup_creep(det, height):
                _arrival_count = 0
                return config.PICK_CREEP_VX, 0.0, 0.0, False
            aim_error = config.PICK_AIM_STOP - pickup_aim_y(det, height)
            area_stop = config.PICK_AREA_STOP
            clip_y = config.PICK_CLIP_Y
        close = aim_error <= 0 and area >= area_stop
        # Maintain a slow approach while only the area requirement is outstanding.
        vertical_error = max(aim_error, 0.05 * (1 - area / area_stop))
        if y2 / height >= clip_y:
            vertical_error = 0.0
    aligned = abs(horizontal_error) < 0.06 and close
    _arrival_count = _arrival_count + 1 if aligned else 0
    arrived = _arrival_count >= ARRIVAL_FRAMES

    vx = 0.0 if abs(horizontal_error) > 0.25 else 0.8 * max(0.0, vertical_error)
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
