"""FastAPI server for the 90/10 hybrid data-collection dashboard.

Run from the repo root:
    uv run uvicorn movement_automation.server:app --host 0.0.0.0 --port 8000
or:
    uv run python -m movement_automation.server

Then open http://localhost:8000

Environment knobs (all optional):
    OPENAI_API_KEY   enables live plan compiling (otherwise offline demo plan)
    DEMO_MODE=1      always use the offline demo plan (no network at all)
    BASE_CAM=0       OpenCV index or URL of the base camera   ("" or "sim" = simulated)
    GRIPPER_CAM=1    OpenCV index or URL of the gripper camera ("" or "sim" = simulated)
    SIM_SPEED=1.0    >1 makes simulated AUTO steps faster
    ENABLE_YOLO=1    run the YOLOE tracker on real camera frames for overlays
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import compiler, config
from .schemas import CompiledTaskPlan, DetectionResult, SkillNode

log = logging.getLogger("movement_automation.server")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

PKG_DIR = Path(__file__).parent
STATIC_DIR = PKG_DIR / "static"

MANIFESTS: dict[str, dict[str, str]] = {
    "lekiwi": {"file": "manifest_lekiwi.json", "label": "LeKiwi + SO-101 Live"},
    "so101_stationary": {"file": "manifest_so101_stationary.json", "label": "Stationary SO-101 Dry-Run"},
}

SIM_SPEED = max(0.1, float(os.getenv("SIM_SPEED", "1.0")))
# Simulated duration (seconds) of each AUTO primitive. Tuned to feel real on stage.
SIM_DURATIONS = {
    "move_arm_preset": 2.0,
    "drive_to_object": 7.0,
    "drive_to_box": 7.0,
    "drop_and_backup": 3.5,
}


def _manifest_path(key: str) -> Path:
    if key in MANIFESTS:
        return PKG_DIR / MANIFESTS[key]["file"]
    path = PKG_DIR / Path(key).name  # also accept a bare filename, never a path outside the package
    if path.suffix == ".json" and path.exists():
        return path
    raise HTTPException(400, f"Unknown manifest {key!r}. Use one of {list(MANIFESTS)}")


# ---------------------------------------------------------------------------
# Optional hardware / Alloy hooks.
# robot_bridge.py and logger.py are still empty in the repo. When they gain
# these functions the server uses them automatically; until then it simulates.
#   robot_bridge.execute_step(step: SkillNode, stop_event: threading.Event) -> None   (blocking)
#   robot_bridge.emergency_stop() -> None
#   logger.upload_episode(meta: dict) -> dict | None   (sync or async)
# ---------------------------------------------------------------------------

def _optional(module: str, name: str):
    try:
        mod = __import__(f"{__package__}.{module}", fromlist=[name])
        return getattr(mod, name, None)
    except Exception as exc:  # missing deps on a laptop must not break the demo
        log.info("Hook %s.%s unavailable (%s)", module, name, exc)
        return None


HW_EXECUTE = _optional("robot_bridge", "execute_step")
HW_ESTOP = _optional("robot_bridge", "emergency_stop")
ALLOY_UPLOAD = _optional("logger", "upload_episode")


# ---------------------------------------------------------------------------
# Cameras: real OpenCV capture with a simulated fallback
# ---------------------------------------------------------------------------

class Camera:
    """Background reader for one camera. Falls back to simulation if it can't open or dies."""

    def __init__(self, name: str, source: str) -> None:
        self.name = name
        self.source = source.strip()
        self.frame: np.ndarray | None = None
        self.live = False
        self._stop = threading.Event()
        self._lock = threading.Lock()
        if self.source and self.source.lower() != "sim":
            threading.Thread(target=self._run, daemon=True, name=f"cam-{name}").start()

    def _run(self) -> None:
        src: Any = int(self.source) if self.source.isdigit() else self.source
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            log.warning("Camera %s (%s) not available: using simulated feed", self.name, self.source)
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
        failures = 0
        while not self._stop.is_set():
            ok, frame = cap.read()
            if ok and frame is not None:
                failures = 0
                with self._lock:
                    self.frame = frame
                    self.live = True
            else:
                failures += 1
                if failures > 30:
                    log.warning("Camera %s stopped delivering frames: switching to simulated feed", self.name)
                    with self._lock:
                        self.live = False
                        self.frame = None
                    break
                time.sleep(0.05)
        cap.release()

    def read(self) -> np.ndarray | None:
        with self._lock:
            return None if self.frame is None else self.frame.copy()

    def close(self) -> None:
        self._stop.set()


def _sim_frame(cam: str, engine: "Engine", w: int = 960, h: int = 540) -> tuple[np.ndarray, DetectionResult | None]:
    """Draw a plausible synthetic camera view plus a fake detection that tracks step progress."""
    t = time.time()
    img = np.zeros((h, w, 3), np.uint8)
    # Floor gradient + perspective grid
    for y in range(h):
        v = int(18 + 30 * y / h)
        img[y, :] = (v + 6, v + 2, v)
    horizon = int(h * 0.28)
    for i in range(-10, 11):
        cv2.line(img, (w // 2 + i * 30, horizon), (w // 2 + i * 160, h), (55, 55, 60), 1, cv2.LINE_AA)
    offset = (t * 40 * (1 if engine.mode == "AUTO" else 0)) % 60
    for k in range(10):
        yy = int(horizon + (h - horizon) * ((k * 60 + offset) / 600) ** 1.6)
        if horizon < yy < h:
            cv2.line(img, (0, yy), (w, yy), (50, 50, 55), 1)

    step = engine.current_step
    det = None
    label = (step.target_label if step and step.target_label else None)
    p = engine.step_progress
    if step and label and step.primitive in ("drive_to_object", "drive_to_box"):
        y_stop = config.Y2_PICK_STOP if step.primitive == "drive_to_object" else config.Y2_BOX_STOP
        u = 0.80 - (0.80 - config.U_GOAL) * min(1.0, p * 1.4) + 0.01 * np.sin(t * 3)
        y2 = 0.42 + (y_stop - 0.42) * p
        size = 50 + 260 * p
        det = _box_det(label, u, y2, size, w, h, 0.62 + 0.3 * p)
    elif step and (step.mode == "HUMAN_RECORD" or (cam == "gripper" and label)):
        # Close-up of the object in the gripper camera; wobble while the human works.
        wob = 8 * np.sin(t * 2.2) if step.mode == "HUMAN_RECORD" else 0
        det = _box_det(label or "object", 0.5 + wob / w, 0.86, 330, w, h, 0.91)
    if det is not None:
        x1, y1, x2, y2 = det.bbox
        color = (40, 140, 230) if "box" in det.label else (200, 160, 60)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), tuple(min(255, c + 60) for c in color), 2)
    if cam == "gripper":
        # Gripper jaws silhouette
        cv2.rectangle(img, (0, h - 60), (int(w * 0.30), h), (70, 70, 75), -1)
        cv2.rectangle(img, (int(w * 0.70), h - 60), (w, h), (70, 70, 75), -1)
    cv2.putText(img, f"SIMULATED {cam.upper()} CAMERA", (w - 360, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (150, 150, 150), 1, cv2.LINE_AA)
    return img, det


def _box_det(label: str, u: float, y2: float, size: float, w: int, h: int, conf: float) -> DetectionResult:
    cx, by = int(u * w), int(y2 * h)
    half = int(size / 2)
    bbox = [max(0, cx - half), max(0, by - int(size * 0.9)), min(w - 1, cx + half), min(h - 1, by)]
    return DetectionResult(label=label, u_norm=float(u), y2_norm=float(y2), bbox=bbox, conf=float(conf))


def _overlay(frame: np.ndarray, det: DetectionResult | None, engine: "Engine", cam: str, live: bool) -> np.ndarray:
    """Aim line, stop line, detection box and status bar (same look as vision.draw_overlay)."""
    out = frame
    h, w = out.shape[:2]
    step = engine.current_step
    if step and step.primitive in ("drive_to_object", "drive_to_box"):
        y_stop = config.Y2_PICK_STOP if step.primitive == "drive_to_object" else config.Y2_BOX_STOP
        gx, sy = int(config.U_GOAL * w), int(y_stop * h)
        cv2.line(out, (gx, 34), (gx, h - 1), (255, 200, 0), 1, cv2.LINE_AA)
        cv2.drawMarker(out, (gx, h // 2), (255, 200, 0), cv2.MARKER_CROSS, 22, 2)
        cv2.line(out, (0, sy), (w - 1, sy), (0, 200, 255), 2, cv2.LINE_AA)
        cv2.putText(out, "STOP", (8, sy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA)
    if det is not None:
        x1, y1, x2, y2 = det.bbox
        cv2.rectangle(out, (x1, y1), (x2, y2), (70, 230, 90), 3)
        cv2.circle(out, (int(det.u_norm * w), int(det.y2_norm * h)), 6, (0, 0, 255), -1)
        txt = f"{det.label} {det.conf:.2f}  u={det.u_norm:.2f} y2={det.y2_norm:.2f}"
        cv2.putText(out, txt, (max(x1, 6), max(y1 - 10, 52)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (70, 230, 90), 2, cv2.LINE_AA)

    bar = (20, 20, 20) if engine.mode != "HUMAN_RECORD" else (0, 90, 160)
    cv2.rectangle(out, (0, 0), (w, 36), bar, -1)
    if step:
        status = f"{engine.mode} | step {step.step_id}: {step.primitive}"
        if step.preset:
            status += f" [{step.preset}]"
        if step.target_label:
            status += f" -> {step.target_label}"
    else:
        status = f"{engine.mode} | waiting for plan"
    cv2.putText(out, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 245, 245), 1, cv2.LINE_AA)
    tag = f"{cam.upper()} CAM {'LIVE' if live else 'SIM'}"
    cv2.putText(out, tag, (w - 220, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 230, 255), 1, cv2.LINE_AA)
    if engine.mode == "HUMAN_RECORD" and int(time.time() * 2) % 2 == 0:
        cv2.circle(out, (24, 60), 10, (0, 0, 255), -1)
        cv2.putText(out, "REC", (42, 67), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------------------
# Engine: runs the skill graph in a loop and tracks KPIs
# ---------------------------------------------------------------------------

class Engine:
    def __init__(self) -> None:
        self.plan: CompiledTaskPlan | None = None
        self.plan_source = "none"
        self.plan_error: str | None = None
        self.manifest_key = "lekiwi"
        self.manifest: dict = {}
        self.mode = "IDLE"  # IDLE | AUTO | HUMAN_RECORD
        self.running = False
        self.step_index = -1
        self.step_progress = 0.0
        self.step_started = 0.0
        self.status_text = "Compile a task to begin"
        self.episodes = 0
        self.retries = 0
        self.human_seconds = 0.0
        self.total_seconds = 0.0
        self._human_since: float | None = None
        self._run_since: float | None = None
        self.alloy: dict[str, Any] = {"state": "IDLE", "message": "No uploads yet", "last_episode": None,
                                      "uploaded": 0, "simulated": ALLOY_UPLOAD is None}
        self._task: asyncio.Task | None = None
        self._human_done = asyncio.Event()
        self._human_retry = asyncio.Event()
        self._hw_stop = threading.Event()

    # ----- derived values -----
    @property
    def current_step(self) -> SkillNode | None:
        if self.plan and 0 <= self.step_index < len(self.plan.steps):
            return self.plan.steps[self.step_index]
        return None

    def human_elapsed(self) -> float:
        extra = time.monotonic() - self._human_since if self._human_since else 0.0
        return self.human_seconds + extra

    def total_elapsed(self) -> float:
        extra = time.monotonic() - self._run_since if self._run_since else 0.0
        return self.total_seconds + extra

    def active_camera(self) -> str:
        step = self.current_step
        if self.mode == "HUMAN_RECORD":
            return "gripper"
        if step is not None:
            return step.camera_source
        return "gripper" if not compiler._has_base_camera(self.manifest or {"cameras": ["base_rgb"]}) else "base"

    def snapshot(self) -> dict:
        human, total = self.human_elapsed(), self.total_elapsed()
        step = self.current_step
        return {
            "type": "state",
            "ts": time.time(),
            "plan": self.plan.model_dump() if self.plan else None,
            "plan_source": self.plan_source,
            "plan_error": self.plan_error,
            "manifest": self.manifest_key,
            "dry_run": bool(self.manifest.get("dry_run_only", False)),
            "hardware": HW_EXECUTE is not None and not self.manifest.get("dry_run_only", False),
            "running": self.running,
            "mode": self.mode,
            "step_id": step.step_id if step else None,
            "step_progress": round(self.step_progress, 3),
            "step_elapsed_s": round(time.monotonic() - self.step_started, 1) if step else 0.0,
            "status_text": self.status_text,
            "active_camera": self.active_camera(),
            "human_seconds": round(human, 1),
            "auto_seconds": round(max(0.0, total - human), 1),
            "total_seconds": round(total, 1),
            "throughput_multiplier": round(total / human, 1) if human > 0.5 else None,
            "episodes": self.episodes,
            "retries": self.retries,
            "alloy": self.alloy,
        }

    # ----- plan / control -----
    def set_plan(self, plan: CompiledTaskPlan, source: str, manifest_key: str, error: str | None = None) -> None:
        self.plan, self.plan_source, self.plan_error = plan, source, error
        self.manifest_key = manifest_key
        self.manifest = compiler.load_manifest(_manifest_path(manifest_key))
        self.step_index = -1
        self.reset_stats()
        self.status_text = f"Plan ready ({len(plan.steps)} steps). Press Start Loop."

    def reset_stats(self) -> None:
        self.episodes = self.retries = 0
        self.human_seconds = self.total_seconds = 0.0
        self._human_since = None
        self._run_since = time.monotonic() if self.running else None
        self.alloy.update(state="IDLE", message="No uploads yet", last_episode=None, uploaded=0)

    def start(self) -> None:
        if self.running:
            return
        if self.plan is None:
            raise HTTPException(400, "No plan compiled")
        self.running = True
        self._hw_stop.clear()
        self._run_since = time.monotonic()
        self._task = asyncio.create_task(self._loop())

    async def stop(self, reason: str = "Stopped") -> None:
        self._hw_stop.set()
        if HW_ESTOP is not None and not self.manifest.get("dry_run_only", False):
            try:
                await asyncio.to_thread(HW_ESTOP)
            except Exception as exc:
                log.error("emergency_stop hook failed: %s", exc)
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
        self._task = None
        self._close_human_timer()
        if self._run_since is not None:
            self.total_seconds += time.monotonic() - self._run_since
            self._run_since = None
        self.running = False
        self.mode = "IDLE"
        self.step_index = -1
        self.step_progress = 0.0
        self.status_text = reason

    def human_done(self) -> bool:
        if self.mode != "HUMAN_RECORD":
            return False
        self._human_done.set()
        return True

    def human_retry(self) -> bool:
        if self.mode != "HUMAN_RECORD":
            return False
        self._human_retry.set()
        return True

    def _close_human_timer(self) -> None:
        if self._human_since is not None:
            self.human_seconds += time.monotonic() - self._human_since
            self._human_since = None

    # ----- the loop -----
    async def _loop(self) -> None:
        try:
            while self.running:
                assert self.plan is not None
                for idx, step in enumerate(self.plan.steps):
                    self.step_index = idx
                    self.step_progress = 0.0
                    self.step_started = time.monotonic()
                    if step.mode == "HUMAN_RECORD":
                        await self._run_human(step)
                    else:
                        await self._run_auto(step)
                self.episodes += 1
                asyncio.create_task(self._upload(self.episodes))
                self.mode = "AUTO"
                self.status_text = f"Episode {self.episodes} complete. Resetting..."
                self.step_index = -1
                await asyncio.sleep(1.0)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.exception("Loop crashed")
            self._close_human_timer()
            if self._run_since is not None:
                self.total_seconds += time.monotonic() - self._run_since
                self._run_since = None
            self.running, self.mode, self.step_index = False, "IDLE", -1
            self.status_text = f"Stopped on error: {exc}"

    async def _run_auto(self, step: SkillNode) -> None:
        self.mode = "AUTO"
        what = step.primitive + (f" {step.preset}" if step.preset else "") + (f" -> {step.target_label}" if step.target_label else "")
        self.status_text = f"AUTO: {what}"
        if HW_EXECUTE is not None and not self.manifest.get("dry_run_only", False):
            task = asyncio.create_task(asyncio.to_thread(HW_EXECUTE, step, self._hw_stop))
            while not task.done():
                self.step_progress = min(0.95, self.step_progress + 0.01)
                await asyncio.sleep(0.1)
            await task  # re-raise hardware errors
            self.step_progress = 1.0
            return
        duration = SIM_DURATIONS.get(step.primitive, 2.0) / SIM_SPEED
        start = time.monotonic()
        while (elapsed := time.monotonic() - start) < duration:
            self.step_progress = elapsed / duration
            await asyncio.sleep(0.05)
        self.step_progress = 1.0

    async def _run_human(self, step: SkillNode) -> None:
        self.mode = "HUMAN_RECORD"
        self._human_done.clear()
        self._human_retry.clear()
        self._human_since = time.monotonic()
        try:
            while True:
                self.status_text = f"HUMAN: {step.skill_name or 'demo'} ({step.target_label or ''}) - recording"
                done = asyncio.create_task(self._human_done.wait())
                retry = asyncio.create_task(self._human_retry.wait())
                finished, pending = await asyncio.wait({done, retry}, return_when=asyncio.FIRST_COMPLETED)
                for t in pending:
                    t.cancel()
                if self._human_done.is_set():
                    break
                # Retry: throw away this attempt and record the same skill again.
                self._human_retry.clear()
                self.retries += 1
                self.step_started = time.monotonic()
                self.status_text = "HUMAN: retry - attempt discarded"
        finally:
            self._close_human_timer()
        self.step_progress = 1.0

    async def _upload(self, episode: int) -> None:
        step_names = [s.skill_name for s in (self.plan.steps if self.plan else []) if s.mode == "HUMAN_RECORD"]
        meta = {"episode": episode, "dataset": f"{config.ALLOY_PREFIX}-{self.manifest.get('name', self.manifest_key)}",
                "skills": step_names, "task": self.plan.task_summary if self.plan else ""}
        self.alloy.update(state="UPLOADING", message=f"Uploading episode {episode}...", last_episode=episode)
        try:
            if ALLOY_UPLOAD is not None:
                result = ALLOY_UPLOAD(meta)
                if inspect.isawaitable(result):
                    await result
            else:
                await asyncio.sleep(1.2)  # simulated upload
            self.alloy["uploaded"] = self.alloy.get("uploaded", 0) + 1
            self.alloy.update(state="SYNCED", message=f"Episode {episode} synced")
        except Exception as exc:
            log.error("Alloy upload failed: %s", exc)
            self.alloy.update(state="ERROR", message=f"Upload failed: {str(exc)[:80]}")


engine = Engine()


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

cameras: dict[str, Camera] = {}
_tracker = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    cameras["base"] = Camera("base", os.getenv("BASE_CAM", "0"))
    cameras["gripper"] = Camera("gripper", os.getenv("GRIPPER_CAM", "1"))
    global _tracker
    if os.getenv("ENABLE_YOLO", "").strip() in ("1", "true", "yes"):
        try:
            from .vision import MarkerlessTracker
            _tracker = await asyncio.to_thread(MarkerlessTracker)
            log.info("YOLOE tracker loaded")
        except Exception as exc:
            log.warning("YOLOE tracker unavailable (%s): overlays without detections on live cams", exc)
    # Preload the offline plan so "Start Loop" works even before anyone compiles.
    engine.set_plan(compiler.demo_plan(compiler.load_manifest(_manifest_path("lekiwi"))), "offline-demo", "lekiwi")
    engine.status_text = "Demo plan loaded. Type a task and Compile, or Start Loop."
    yield
    await engine.stop("Server shutting down")
    for cam in cameras.values():
        cam.close()


app = FastAPI(title="LeKiwi 90/10 Data Engine", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class CompileRequest(BaseModel):
    prompt: str
    manifest: str = "lekiwi"


class StartRequest(BaseModel):
    plan: CompiledTaskPlan | None = None
    manifest: str | None = None


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/manifests")
async def manifests() -> list[dict]:
    return [{"key": k, "label": v["label"], "file": v["file"]} for k, v in MANIFESTS.items()]


@app.get("/api/state")
async def state() -> dict:
    return engine.snapshot()


@app.post("/api/compile", response_model=CompiledTaskPlan)
async def compile_endpoint(req: CompileRequest, request: Request):
    if not req.prompt.strip():
        raise HTTPException(400, "Prompt is empty")
    path = _manifest_path(req.manifest)
    if engine.running:
        await engine.stop("Stopped to load a new plan")
    engine.status_text = "Compiling task..."
    plan = await asyncio.to_thread(compiler.compile_task, req.prompt, str(path))
    engine.set_plan(plan, compiler.last_plan_source, req.manifest, compiler.last_error)
    return plan


@app.post("/api/start")
async def start(req: StartRequest | None = None) -> dict:
    if req and req.plan is not None:
        manifest = req.manifest or engine.manifest_key
        plan = compiler._sanitize(req.plan, compiler.load_manifest(_manifest_path(manifest)))
        engine.set_plan(plan, "client", manifest)
    elif req and req.manifest and req.manifest != engine.manifest_key and not engine.running:
        engine.set_plan(compiler.demo_plan(compiler.load_manifest(_manifest_path(req.manifest))), "offline-demo", req.manifest)
    engine.start()
    return {"ok": True, "running": engine.running}


@app.post("/api/stop")
async def stop() -> dict:
    await engine.stop("EMERGENCY STOP")
    return {"ok": True}


@app.post("/api/human_done")
async def human_done() -> dict:
    return {"ok": engine.human_done(), "mode": engine.mode}


@app.post("/api/human_retry")
async def human_retry() -> dict:
    return {"ok": engine.human_retry(), "mode": engine.mode}


@app.post("/api/reset_stats")
async def reset_stats() -> dict:
    engine.reset_stats()
    return {"ok": True}


async def _next_frame() -> bytes:
    cam_name = engine.active_camera()
    cam = cameras.get(cam_name)
    frame = cam.read() if cam else None
    live = frame is not None
    det = None
    if live:
        frame = cv2.resize(frame, (960, 540)) if frame.shape[1] != 960 else frame
        step = engine.current_step
        if _tracker is not None and step is not None and step.target_label and engine.mode == "AUTO":
            try:
                det = await asyncio.to_thread(_tracker.detect, frame, step.target_label)
            except Exception as exc:
                log.debug("detect failed: %s", exc)
    else:
        frame, det = _sim_frame(cam_name, engine)
    frame = _overlay(frame, det, engine, cam_name, live)
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return jpg.tobytes() if ok else b""


@app.get("/video_feed")
async def video_feed(request: Request) -> StreamingResponse:
    async def gen():
        while True:
            if await request.is_disconnected():
                break
            jpg = await _next_frame()
            if jpg:
                yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n"
            await asyncio.sleep(1 / 15)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


@app.websocket("/ws")
async def ws(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        while True:
            await websocket.send_text(json.dumps(engine.snapshot()))
            await asyncio.sleep(0.1)  # 10 Hz
    except (WebSocketDisconnect, RuntimeError):
        pass


def main() -> None:
    import uvicorn

    uvicorn.run(app, host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", "8000")))


if __name__ == "__main__":
    main()
