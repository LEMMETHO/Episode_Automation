"""Full-episode MCAP recording and human-only grasp training slices."""

import json
import logging
import shutil
import threading
import time
from pathlib import Path

import cv2
from mcap.writer import Writer

from . import config
from .schemas import CompiledTaskPlan, DetectionResult, RobotTelemetry

_log = logging.getLogger(__name__)
_CHANNEL_FIELDS = {
    "/robot/state": ("timestamp", "arm_state", "active_camera"),
    "/robot/action": ("timestamp", "base_cmd", "arm_cmd"),
    "/pipeline/phase": ("timestamp", "phase", "step_id", "primitive", "retry_count", "manipulation"),
}


def _register_channels(writer):
    properties = RobotTelemetry.model_json_schema()["properties"]
    schemas = {}
    for topic, fields in _CHANNEL_FIELDS.items():
        props = {field: properties[field] for field in fields}
        if topic == "/pipeline/phase":
            props["event"] = {"enum": ["tick", "retry_count"]}
        schemas[topic] = {"type": "object", "properties": props, "required": list(props)}
    schemas["/vision/detection"] = DetectionResult.model_json_schema()
    channels = {}
    for topic, schema in schemas.items():
        schema_id = writer.register_schema(topic, "jsonschema", json.dumps(schema).encode())
        channels[topic] = writer.register_channel(topic, "json", schema_id)
    return channels


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _upload(folder, episode_id):
    try:
        from alloy import storage

        with storage.connect() as store:
            store.upload_folder(folder, path=f"{config.ALLOY_PREFIX}/{episode_id}")
    except Exception:
        _log.exception("Alloy upload failed for episode %s. Files retained at %s", episode_id, folder)


class EpisodeLogger:
    """Call log_tick once per 30 Hz control tick, with BGR camera frames."""

    def __init__(self, runs_dir="runs", *, upload=True):
        self._upload_enabled = upload
        self._runs = Path(runs_dir).absolute()
        self._lock = threading.Lock()
        self._writer = None

    def start_episode(self, episode_id: str, plan: CompiledTaskPlan):
        """Open a new run. Episode IDs must be unique single directory names."""
        if Path(episode_id).name != episode_id or episode_id in ("", ".", "..") or "\\" in episode_id:
            raise ValueError("episode_id must be a single directory name")
        with self._lock:
            if self._writer is not None:
                raise RuntimeError("An episode is already recording")
            run = self._runs / episode_id
            run.mkdir(parents=True, exist_ok=False)
            stream = None
            try:
                (run / "upload").mkdir()
                (run / "human_slice").mkdir()
                self._plan = plan.model_dump(mode="json")
                _write_json(run / "plan.json", self._plan)
                stream = (run / "upload" / "episode.mcap").open("wb")
                writer = Writer(stream)
                writer.start()
                self._channels = _register_channels(writer)
            except Exception:
                if stream is not None:
                    stream.close()
                shutil.rmtree(run)
                raise
            self._run = run
            self._stream = stream
            self._writer = writer
            self._started = self._phase_since = time.monotonic()
            self._phase = None
            self._elapsed = {"AUTO": 0.0, "HUMAN_RECORD": 0.0}
            self._retries = 0
            self._last_phase_msg = None
            self._last_grasp_msg = None
            self._slice_dir = None
            self._slice_number = 0

    def _require_episode(self):
        if self._writer is None:
            raise RuntimeError("No episode is recording")

    def _message(self, topic, stamp_ns, payload):
        self._writer.add_message(
            self._channels[topic], stamp_ns, json.dumps(payload, allow_nan=False).encode(), stamp_ns
        )

    def _end_phase(self, now):
        if self._phase in self._elapsed:
            self._elapsed[self._phase] += now - self._phase_since
        self._phase_since = now

    def log_tick(self, telemetry: RobotTelemetry, detection: DetectionResult | None,
                 base_frame=None, gripper_frame=None):
        with self._lock:
            self._require_episode()
            tick = telemetry.model_dump(mode="json")
            stamp_ns = round(telemetry.timestamp * 1_000_000_000)
            self._retries = max(self._retries, telemetry.retry_count)
            tick["retry_count"] = self._retries
            new_slice = (self._phase != "HUMAN_RECORD" or self._slice_dir is None
                         or self._last_phase_msg["step_id"] != telemetry.step_id)
            if self._phase != telemetry.phase:
                self._end_phase(time.monotonic())
                self._phase = telemetry.phase
            for topic, fields in _CHANNEL_FIELDS.items():
                payload = {field: tick[field] for field in fields}
                if topic == "/pipeline/phase":
                    payload["event"] = "tick"
                    self._last_phase_msg = payload
                self._message(topic, stamp_ns, payload)
            if detection is not None:
                self._message("/vision/detection", stamp_ns, detection.model_dump(mode="json"))
            if telemetry.phase == "HUMAN_RECORD":
                self._last_grasp_msg = self._last_phase_msg
                if new_slice:
                    self._slice_number += 1
                    kind = telemetry.manipulation or "grasp"
                    self._slice_dir = self._run / "human_slice" / f"{kind}_{self._slice_number:04d}"
                    self._slice_dir.mkdir()
                    self._next_frame_us = {}
                tick["frames"] = self._save_frames(telemetry.timestamp, base_frame, gripper_frame)
                with (self._slice_dir / "ticks.jsonl").open("a", encoding="utf-8") as out:
                    out.write(json.dumps(tick, allow_nan=False) + "\n")

    def _save_frames(self, timestamp, base_frame, gripper_frame):
        # Microseconds avoid sub-microsecond float jitter at 30 Hz boundaries.
        now_us = round(timestamp * 1_000_000)
        frames = {}
        for name, frame in (("base", base_frame), ("gripper", gripper_frame)):
            due = self._next_frame_us.get(name, now_us)
            if frame is None or now_us < due:
                continue
            filename = f"{name}_{now_us}.jpg"
            if not cv2.imwrite(str(self._slice_dir / filename), frame):
                raise OSError(f"Could not write {filename}")
            frames[name] = filename
            self._next_frame_us[name] = due + ((now_us - due) // 100_000 + 1) * 100_000
        return frames

    def discard_current_human_slice(self):
        """Discard the latest grasp and mark the retry at the last control tick."""
        with self._lock:
            self._require_episode()
            if self._slice_dir is None:
                return
            shutil.rmtree(self._slice_dir)
            self._slice_dir = None
            self._retries += 1
            event = dict(self._last_grasp_msg, event="retry_count", retry_count=self._retries)
            event["timestamp"] = self._last_phase_msg["timestamp"]
            self._message("/pipeline/phase", round(event["timestamp"] * 1_000_000_000), event)

    def finish_and_upload(self, summary_metrics: dict) -> None:
        """Durations are seconds. The default multiplier is total time / human time."""
        with self._lock:
            self._require_episode()
            now = time.monotonic()
            self._end_phase(now)
            metrics = {
                "total_time": now - self._started,
                "auto_time": self._elapsed["AUTO"],
                "human_time": self._elapsed["HUMAN_RECORD"],
                **summary_metrics,
            }
            human_time = metrics["human_time"]
            metrics.setdefault("multiplier", metrics["total_time"] / human_time if human_time else None)
            metrics["retries"] = max(self._retries, metrics.get("retries", 0))
            folder = self._run / "upload"
            _write_json(self._run / "metrics.json", metrics)
            _write_json(folder / "run_metadata.json", {"plan": self._plan, "metrics": metrics})
            try:
                self._writer.finish()
            finally:
                self._stream.close()
                self._writer = None
            if self._upload_enabled:
                threading.Thread(target=_upload, args=(folder, self._run.name), daemon=True).start()

    def abort_episode(self):
        """Finalize the local recording without uploading an interrupted run."""
        with self._lock:
            if self._writer is not None:
                try:
                    self._writer.finish()
                finally:
                    self._stream.close()
                    self._writer = None
