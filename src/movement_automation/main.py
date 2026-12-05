"""Run the dashboard and the robot control loop in one process."""

from __future__ import annotations

import argparse
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import cv2

from . import config, vision
from .logger import EpisodeLogger
from .robot_bridge import RobotBridge
from .schemas import CompiledTaskPlan, DetectionResult, RobotTelemetry

log = logging.getLogger(__name__)
ZERO = (0.0, 0.0, 0.0)
CAMERAS = {"base": config.BASE_CAM_KEY, "gripper": config.GRIPPER_CAM_KEY}
DRIVE_STOPS = {"drive_to_object": config.Y2_PICK_STOP, "drive_to_box": config.Y2_BOX_STOP}


class MockTracker:
    """Provide a repeatable approach for exercising IBVS with synthetic frames."""

    miss_frames = 0

    def set_targets(self, labels):
        self.labels = labels

    def reset_tracking(self):
        self.frames = 0

    def detect(self, frame, target_label):
        self.frames += 1
        progress = min(1.0, self.frames / config.CONTROL_HZ)
        u = 0.68 - 0.18 * progress
        y2 = 0.50 + 0.34 * progress
        height, width = frame.shape[:2]
        x, y = int(u * width), int(y2 * height)
        return DetectionResult(label=target_label, u_norm=u, y2_norm=y2,
                               bbox=[x - 40, y - 80, x + 40, y], conf=1.0)


class InferenceWorker:
    """Run one detector job at a time without queueing camera frames."""

    def __init__(self, tracker, executor):
        self.tracker = tracker
        self.executor = executor
        self.pending = None

    def idle(self):
        return self.pending is None or self.pending.done()

    def set_targets(self, labels):
        self.pending = self.executor.submit(self.tracker.set_targets, labels)
        return self.pending

    def submit(self, frame, label, captured_at, reset):
        self.pending = self.executor.submit(self.detect, frame.copy(), label, captured_at, reset)

    def detect(self, frame, label, captured_at, reset):
        if reset:
            self.tracker.reset_tracking()
        detection = self.tracker.detect(frame, label)
        return captured_at, detection, self.tracker.miss_frames

    def take_result(self):
        if self.pending is None or not self.pending.done():
            return None
        pending, self.pending = self.pending, None
        return pending.result()


class Controller:
    def __init__(self, mock: bool):
        self.mock = mock
        self.plan: CompiledTaskPlan | None = None
        self.manifest = "lekiwi"
        self.plan_source = "none"
        self.plan_error = None
        self.loop_enabled = True
        self.lock = threading.RLock()
        self.shutdown = threading.Event()
        self.stopped = threading.Event()
        self.worker = threading.Thread(target=self.run, name="robot-control")
        self.robot = None
        self.recording = False
        self.running = False
        self.status = "Connecting to robot"
        self.jpeg = b""
        self.last_tick = None
        self.human_event = None
        self.accept_human = False
        self.reset_stats()

    def reset_stats(self):
        with self.lock:
            self.episodes = self.retries = 0
            self.total_seconds = self.human_seconds = 0.0
            self.alloy = {"state": "IDLE", "message": "No completed runs"}

    def set_plan(self, plan, source, manifest, error=None):
        with self.lock:
            if self.running:
                raise RuntimeError("Stop the current run before changing the plan")
            self.plan, self.plan_source, self.manifest, self.plan_error = plan, source, manifest, error
            self.status = f"Plan ready ({len(plan.steps)} steps)"

    def start(self, loop_enabled=True):
        with self.lock:
            if self.running:
                return
            if self.recording:
                raise RuntimeError("The interrupted recording is still closing")
            if self.robot is None or self.shutdown.is_set():
                raise RuntimeError("Robot is unavailable")
            if self.plan is None or not self.plan.steps:
                raise ValueError("No plan compiled")
            if self.manifest in ("so101_stationary", "manifest_so101_stationary.json") and not self.mock:
                raise ValueError("The stationary dry-run manifest requires --mock")
            if any(s.primitive in DRIVE_STOPS and not (s.target_label or "").strip()
                   or s.primitive == "move_arm_preset" and s.preset is None for s in self.plan.steps):
                raise ValueError("Driving steps require targets and arm moves require presets")
            self.loop_enabled = loop_enabled
            self.stopped.clear()
            self.robot.enable_motion()
            if self.shutdown.is_set():
                self.robot.emergency_stop()
                raise RuntimeError("Server is shutting down")
            self.running = True
            self.status = "Starting episode"

    def stop(self, reason="EMERGENCY STOP"):
        with self.lock:
            self.stopped.set()
            self.running = self.accept_human = False
            self.human_event = self.last_tick = None
            self.status = reason
            if self.robot is not None:
                self.robot.emergency_stop()

    def signal_human(self, event):
        with self.lock:
            if not self.accept_human or self.human_event is not None:
                return False
            self.human_event = event
            return True

    def snapshot(self):
        with self.lock:
            tick = self.last_tick or {}
            human, total = self.human_seconds, self.total_seconds
            return {
                **tick, "type": "state", "ts": time.time(),
                "plan": self.plan.model_dump() if self.plan else None,
                "plan_source": self.plan_source, "plan_error": self.plan_error,
                "manifest": self.manifest, "dry_run": self.mock, "hardware": not self.mock,
                "running": self.running, "loop_enabled": self.loop_enabled,
                "mode": tick.get("phase", "IDLE"), "status_text": self.status,
                "active_camera": tick.get("active_camera", config.BASE_CAM_KEY),
                "human_seconds": round(human, 1), "total_seconds": round(total, 1),
                "auto_seconds": round(max(0.0, total - human), 1),
                "throughput_multiplier": round(total / human, 1) if human > 0.5 else None,
                "episodes": self.episodes, "retries": self.retries, "alloy": self.alloy,
            }

    def run(self):
        try:
            tracker = MockTracker() if self.mock else vision.MarkerlessTracker()
            logger = EpisodeLogger(upload=not self.mock)
            with (ThreadPoolExecutor(max_workers=1, thread_name_prefix="robot-vision") as executor,
                  RobotBridge(mock_mode=self.mock) as robot):
                with self.lock:
                    self.robot = robot
                    self.status = "Ready"
                try:
                    self.control_loop(robot, InferenceWorker(tracker, executor), logger)
                finally:
                    with self.lock:
                        try:
                            robot.emergency_stop()
                        finally:
                            self.robot = None
                    logger.abort_episode()
        except Exception as exc:
            log.exception("Robot control thread stopped")
            self.stop(f"Stopped on error: {exc}")

    def control_loop(self, robot, inference, logger):
        period = 1 / config.CONTROL_HZ
        deadline = time.monotonic()
        episode = None
        while not self.shutdown.is_set():
            with self.lock:
                running = self.running
                begin_episode = running and episode is None and inference.idle()
                if begin_episode:
                    self.recording = True
                    plan = self.plan
            try:
                if running:
                    if begin_episode:
                        episode = Episode(plan, robot, inference, logger)
                    complete = episode is not None and episode.tick(self)
                    if complete:
                        with self.lock:
                            if not self.stopped.is_set():
                                self.episodes += 1
                                self.alloy = {
                                    "state": "IDLE",
                                    "message": "Mock run saved locally" if self.mock else "Upload requested",
                                    "last_episode": episode.id,
                                }
                                self.running = self.loop_enabled
                                self.status = "Episode complete"
                                self.last_tick = None
                            self.recording = False
                        episode = None
                else:
                    if episode is not None:
                        logger.abort_episode()
                        episode = None
                        with self.lock:
                            self.recording = False
                    _, frames = robot.get_observation()
                    self.publish_frame(frames[config.BASE_CAM_KEY], None, config.Y2_PICK_STOP, self.status)
            except Exception as exc:
                log.exception("Control tick failed")
                self.stop(f"Stopped on error: {exc}")
                logger.abort_episode()
                episode = None
                with self.lock:
                    self.recording = False
            now = time.monotonic()
            deadline += period
            if deadline < now:
                deadline = now
            self.shutdown.wait(max(0.0, deadline - now))

    def publish_frame(self, frame, detection, threshold, status):
        annotated = vision.draw_overlay(frame, detection, config.U_GOAL, threshold, status)
        ok, jpg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            self.jpeg = jpg.tobytes()


class Episode:
    def __init__(self, plan, robot, inference, logger):
        self.plan, self.robot, self.inference, self.logger = plan, robot, inference, logger
        self.id = uuid4().hex
        self.index = 0
        self.retries = 0
        self.entered = False
        self.locked_gripper = None
        self.last_tick = time.monotonic()
        self.target_setup = self.inference.set_targets(list(dict.fromkeys(
            s.target_label.strip() for s in plan.steps if s.target_label and s.target_label.strip()
        )))

    def move(self, preset, keep_gripper=False):
        if self.motion is None:
            self.motion = self.robot.move_arm_smooth(
                preset, keep_gripper=keep_gripper, incremental=True,
                gripper_position=self.locked_gripper if keep_gripper else None,
            )
        complete = next(self.motion, False)
        if complete:
            self.motion = None
        return complete

    def tick(self, controller):
        if self.target_setup is not None:
            if not self.target_setup.done():
                return False
            self.inference.take_result()
            self.logger.start_episode(self.id, self.plan)
            self.target_setup = None
            self.last_tick = time.monotonic()
        now = time.monotonic()
        elapsed = now - self.last_tick
        self.last_tick = now
        step = self.plan.steps[self.index]
        arm, frames = self.robot.get_observation()
        captured_at = time.monotonic()
        human = step.primitive == "human_teleop_record"
        if not self.entered:
            self.entered = True
            self.started = now
            self.stage = None
            self.motion = None
            self.held_arm = arm.copy()
            if self.locked_gripper is not None:
                self.held_arm["arm_gripper.pos"] = self.locked_gripper
            if step.primitive in DRIVE_STOPS:
                self.reset_tracking = True
                self.drive_result = None
                self.drive_velocity = ZERO
                vision.reset_ibvs()

        camera = config.GRIPPER_CAM_KEY if human else CAMERAS[step.camera_source]
        detection = None
        threshold = DRIVE_STOPS.get(step.primitive, config.Y2_PICK_STOP)
        frame = frames[camera]
        done = False
        phase = "AUTO"
        status = step.primitive.replace("_", " ")
        progress = min(0.99, (now - self.started) / 1.2)

        event = None
        if step.primitive == "move_arm_preset":
            done = self.move(step.preset, keep_gripper=step.preset == "CARRY")
            if done and step.preset != "CARRY":
                self.locked_gripper = None
        elif step.primitive in DRIVE_STOPS:
            detection, done = self.drive(frame, step.target_label.strip(), threshold, captured_at)
            progress = min(0.99, detection.y2_norm / threshold) if detection else 0.0
            if self.drive_result is None:
                status = "Waiting for fresh detection"
        elif human:
            with controller.lock:
                event = controller.human_event
                controller.human_event = None
                if event is not None:
                    controller.accept_human = False
            if event == "retry":
                self.logger.discard_current_human_slice()
                self.robot.open_gripper(arm)
                self.retries += 1
                self.stage = "retry"
                self.locked_gripper = None
            if self.stage == "retry":
                status = "Resetting to PRE_GRASP"
                if self.move("PRE_GRASP"):
                    self.stage = None
            else:
                phase = "HUMAN_RECORD"
                status = "Space to save, Backspace to retry"
                if event == "done":
                    self.locked_gripper = arm["arm_gripper.pos"]
                    self.robot.send_command(arm, *ZERO)
                    done = True
                else:
                    self.robot.step_human_teleop(blend_alpha=1.0)
        else:
            done = self.drop(now)
            if done:
                self.locked_gripper = None
            progress = min(0.99, (now - self.started) / 4.7)

        if controller.stopped.is_set():
            return False

        command = self.robot.last_command
        tick = RobotTelemetry(
            timestamp=time.time(), phase=phase, step_id=step.step_id, primitive=step.primitive,
            base_cmd={key: command[key] for key in ("x.vel", "y.vel", "theta.vel")},
            arm_cmd={key: command[key] for key in arm}, arm_state=arm,
            active_camera=camera, retry_count=self.retries,
        )
        self.logger.log_tick(tick, detection, frames[config.BASE_CAM_KEY], frames[config.GRIPPER_CAM_KEY])
        controller.publish_frame(frame, detection, threshold, f"{phase} | {step.step_id} {status}")
        with controller.lock:
            if controller.stopped.is_set():
                return False
            controller.accept_human = phase == "HUMAN_RECORD" and not done
            controller.status = status
            controller.last_tick = {
                **tick.model_dump(), "step_progress": 1.0 if done else progress,
                "step_elapsed_s": round(now - self.started, 1),
                "detection": detection.model_dump() if detection else None,
            }
            controller.retries += int(event == "retry")
            controller.total_seconds += elapsed
            if phase == "HUMAN_RECORD":
                controller.human_seconds += elapsed

        if not done:
            return False
        self.index += 1
        self.entered = False
        if self.index < len(self.plan.steps):
            return False
        self.robot.stop_all()
        if controller.stopped.is_set():
            return False
        self.logger.finish_and_upload({"retries": self.retries})
        return True

    def drive(self, frame, label, threshold, captured_at):
        result = self.inference.take_result()
        now = time.monotonic()
        done = False
        if self.drive_result and now - self.drive_result[0] > config.MAX_DETECTION_AGE_S:
            self.drive_result = None
            self.drive_velocity = ZERO
            vision.reset_ibvs()
        if result and now - result[0] <= config.MAX_DETECTION_AGE_S:
            self.drive_result = result
            _, detection, misses = result
            vx, vy, omega, done = vision.compute_ibvs_cmd(detection, misses, config.U_GOAL, threshold)
            self.drive_velocity = ZERO if done else (vx, vy, omega)
        self.robot.send_command(self.held_arm, *self.drive_velocity)
        if not done and self.inference.pending is None:
            self.inference.submit(frame, label, captured_at, self.reset_tracking)
            self.reset_tracking = False
        return (self.drive_result[1] if self.drive_result else None), done

    def drop(self, now):
        if self.stage is None:
            if self.move("DROP"):
                self.held_arm = {key: self.robot.last_command[key] for key in self.held_arm}
                self.stage = "settle"
                self.stage_since = time.monotonic()
        elif self.stage == "settle" and now - self.stage_since >= 0.8:
            self.robot.send_command(self.held_arm, -0.12, 0, 0)
            self.stage = "backup"
            self.stage_since = time.monotonic()
        elif self.stage == "backup":
            if now - self.stage_since < 1.5:
                self.robot.send_command(self.held_arm, -0.12, 0, 0)
            else:
                self.robot.stop_all()
                self.stage = "travel"
        elif self.stage == "travel":
            return self.move("TRAVEL")
        return False


def main():
    import uvicorn

    from .server import create_app

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mock", action="store_true", help="Run with simulated hardware and local recordings")
    parser.add_argument("--host", default=os.getenv("HOST", "127.0.0.1"))
    parser.add_argument("--port", default=os.getenv("PORT", "8000"), type=int)
    args = parser.parse_args()
    controller = Controller(mock=args.mock)

    class RobotServer(uvicorn.Server):
        def handle_exit(self, sig, frame):
            try:
                controller.stop("Server shutting down")
            finally:
                controller.shutdown.set()
                super().handle_exit(sig, frame)

    server = RobotServer(uvicorn.Config(create_app(controller), host=args.host, port=args.port))
    server.run()


if __name__ == "__main__":
    main()
