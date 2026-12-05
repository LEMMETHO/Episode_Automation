"""Synchronous control of one LeKiwi and its calibrated SO-101 leader."""

from __future__ import annotations

import json
import math
import time
from threading import RLock
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np

from . import config

ARM_KEYS = tuple(f"arm_{name}.pos" for name in (
    "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"
))
PRESETS = ("TRAVEL", "PRE_GRASP", "CARRY", "DROP")
PRESETS_PATH = Path("arm_presets.json")


def _finite(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Joint and control values must be finite")
    return value


def read_joints(sample, *, leader=False):
    """Extract a full calibrated pose in LeKiwi action coordinates."""
    return {k: _finite(sample[k.removeprefix("arm_") if leader else k]) for k in ARM_KEYS}


@contextmanager
def connected_leader(port, leader_id):
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

    leader = SO101Leader(SO101LeaderConfig(port=port, id=leader_id))
    try:
        leader.connect()
        yield leader
    finally:
        if leader.is_connected:
            leader.disconnect()


@contextmanager
def connected_follower(remote_ip):
    from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig

    cfg = LeKiwiClientConfig(remote_ip=remote_ip)
    # The client only decodes registered names. Accept deployment names as
    # well as the stock host's front/wrist streams.
    cfg.cameras.setdefault(config.BASE_CAM_KEY, cfg.cameras["front"])
    cfg.cameras.setdefault(config.GRIPPER_CAM_KEY, cfg.cameras["wrist"])
    client = LeKiwiClient(cfg)
    try:
        client.connect()
        yield client
    finally:
        if client.is_connected:
            client.disconnect()
        elif client.zmq_context is not None:
            # connect() allocates both sockets before polling for a host.
            client.zmq_context.destroy(linger=0)


def _mix(start, end, weight):
    return {k: (1 - weight) * start[k] + weight * end[k] for k in ARM_KEYS}


class RobotBridge:
    """Use from a single control loop, preferably as a context manager.

    Set host_camera_rgb=False for a host configured for BGR capture. The
    stock RGB host JPEG-encodes the camera array directly, so the decoded
    array still has the host's channel order.
    """

    def __init__(self, mock_mode=False, *, presets_path=PRESETS_PATH,
                 remote_ip=config.LEKIWI_IP, leader_port=config.LEADER_PORT,
                 leader_id="so101_leader", host_camera_rgb=True):
        self.mock_mode = mock_mode
        self.presets_path = Path(presets_path)
        self.host_camera_rgb = host_camera_rgb
        self._resources = ExitStack()
        self._closed = False
        self._command_lock = RLock()
        self._stopped = False
        self._takeover_start = None
        self._client = self._leader = None
        if mock_mode:
            self._hold = dict.fromkeys(ARM_KEYS, 0.0)
            self.mock_leader_joints = self._hold.copy()
            self.last_command = {**self._hold, "x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
        else:
            with ExitStack() as stack:
                self._leader = stack.enter_context(connected_leader(leader_port, leader_id))
                self._client = stack.enter_context(connected_follower(remote_ip))
                self._hold = self._current_joints()
                self.stop_all()
                self._resources = stack.pop_all()

    def _check_open(self):
        if self._closed:
            raise RuntimeError("RobotBridge is closed")

    def _current_joints(self):
        self._check_open()
        if self.mock_mode:
            return self._hold.copy()
        return read_joints(self._client.get_observation())

    def get_observation(self):
        """Return (arm_joints, frames) from one sample, with HWC uint8 BGR images."""
        self._check_open()
        if self.mock_mode:
            return self._current_joints(), {
                config.BASE_CAM_KEY: np.zeros((480, 640, 3), dtype=np.uint8),
                config.GRIPPER_CAM_KEY: np.zeros((640, 480, 3), dtype=np.uint8),
            }
        obs = self._client.get_observation()
        frames = {}
        for key, default in ((config.BASE_CAM_KEY, "front"), (config.GRIPPER_CAM_KEY, "wrist")):
            frame = obs.get(key, obs.get(default))
            if frame is None:
                raise RuntimeError(f"Missing camera frame for {key!r} (host stream {default!r})")
            frames[key] = frame[:, :, ::-1].copy() if self.host_camera_rgb else frame
        return read_joints(obs), frames

    def send_command(self, arm_joints: dict, vx: float, vy: float, omega: float):
        """Send a full pose with body velocity in m/s, m/s and degrees/s."""
        self._check_open()
        pose = read_joints(arm_joints)
        action = {**pose, "x.vel": _finite(vx), "y.vel": _finite(vy), "theta.vel": _finite(omega)}
        with self._command_lock:
            if not self._stopped:
                self._send_action(action, pose)

    def _send_action(self, action, pose):
        if not self.mock_mode:
            self._client.send_action(action)
        self.last_command = action
        self._hold = pose
        self._takeover_start = None

    def enable_motion(self):
        with self._command_lock:
            self._stopped = False

    def emergency_stop(self):
        with self._command_lock:
            self._stopped = True
            self.stop_all()

    def move_arm_smooth(self, target_preset: str, keep_gripper: bool = False,
                        duration_s: float = 1.2, *, incremental: bool = False,
                        gripper_position: float | None = None):
        """Move to a preset, or return an iterator to advance on control ticks."""
        motion = self._arm_motion(target_preset, keep_gripper, duration_s, gripper_position)
        if incremental:
            return motion
        for complete in motion:
            if not complete:
                time.sleep(1 / config.CONTROL_HZ)

    def _arm_motion(self, target_preset, keep_gripper, duration_s, gripper_position):
        start = self._current_joints()
        duration = _finite(duration_s)
        if duration <= 0:
            raise ValueError("duration_s must be positive")
        if target_preset not in PRESETS:
            raise ValueError(f"Unknown preset {target_preset!r}")
        if self.mock_mode and not self.presets_path.is_file():
            target = start.copy()
            target["arm_gripper.pos"] = 100.0 if target_preset in ("DROP", "PRE_GRASP") else 0.0
        else:
            target = read_joints(json.loads(self.presets_path.read_text())[target_preset])
        if keep_gripper:
            if gripper_position is not None:
                start["arm_gripper.pos"] = _finite(gripper_position)
            target["arm_gripper.pos"] = start["arm_gripper.pos"]
        begin = time.monotonic()
        while not self._stopped:
            weight = min(1.0, (time.monotonic() - begin) / duration)
            self.send_command(_mix(start, target, weight), 0, 0, 0)
            yield weight == 1.0
            if weight == 1.0:
                return

    def open_gripper(self, pose):
        opening = (100.0 if self.mock_mode else
                   json.loads(self.presets_path.read_text())["DROP"]["arm_gripper.pos"])
        self.send_command({**pose, "arm_gripper.pos": opening}, 0, 0, 0)

    def step_human_teleop(self, blend_alpha: float):
        """Call each control tick. Alpha in [0,1] caps the one-second takeover ramp.

        A stop or any non-teleop command starts a new takeover on the next tick.
        """
        self._check_open()
        alpha = _finite(blend_alpha)
        if not 0 <= alpha <= 1:
            raise ValueError("blend_alpha must be between 0 and 1")
        takeover = self._takeover_start
        if takeover is None:
            origin = self._current_joints()
            self.send_command(origin, 0, 0, 0)
        leader = (read_joints(self.mock_leader_joints) if self.mock_mode
                  else read_joints(self._leader.get_action(), leader=True))
        now = time.monotonic()
        if takeover is None:
            takeover = (now, origin)
        started, origin = takeover
        pose = _mix(origin, leader, min(alpha, now - started))
        self.send_command(pose, 0, 0, 0)
        self._takeover_start = takeover
        return pose

    def stop_all(self):
        """Zero base velocity immediately, retaining the last arm setpoint."""
        with self._command_lock:
            self._check_open()
            self._send_action({**self._hold, "x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0},
                              self._hold)

    def close(self):
        if self._closed:
            return
        try:
            self.stop_all()
        finally:
            self._closed = True
            self._resources.close()

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *_exc):
        self.close()
