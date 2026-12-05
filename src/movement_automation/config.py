"""Shared configuration for the LeKiwi and SO-101 data collection system.

Hardware identifiers are kept in one place so deployments can adapt them to
their network and device enumeration without changing control logic.
"""

# Network and device identifiers. Replace these deployment defaults with the
# addresses and camera keys reported by the target robot/station.
LEKIWI_IP: str = "10.231.204.23"
LEADER_PORT: str = "/dev/tty.usbmodem5B140308721"
BASE_CAM_KEY: str = "base"
GRIPPER_CAM_KEY: str = "gripper"

# The control loop runs at 30 Hz. Base caps are expressed in m/s for linear
# motion and degrees/s for yaw, matching the robot bridge command convention.
CONTROL_HZ: int = 30
MAX_DETECTION_AGE_S: float = 0.35
MAX_VX: float = 0.16
MAX_VY: float = 0.08
MAX_OMEGA: float = 25.0

# Arm preset timing in seconds and setpoints per second.
FOLLOWER_MOVE_DURATION: float = 2.5
LEADER_SYNC_DURATION: float = 3.0
ARM_INTERP_HZ: int = 40

# Raw STS3215 position-mode profile registers used during powered leader moves.
LEADER_GOAL_SPEED: int = 600
LEADER_ACCELERATION: int = 10

# Normalized image coordinates used by visual servoing.
U_GOAL: float = 0.50
PICK_AIM_FRACTION: float = 0.35
PICK_AIM_STOP: float = 0.86
Y2_PICK_STOP: float = PICK_AIM_STOP  # Legacy calibration overlay default.
PICK_AREA_STOP: float = 0.0155 * 1.35
PICK_CLIP_Y: float = 0.97
PICK_CREEP_VX: float = 0.08
PICK_CREEP_DURATION: float = 0.3

# Drop-off uses the box midpoint and the fraction of the full base-camera frame.
BOX_ARRIVAL_AREA: float = 0.029295
BOX_ARRIVAL_Y: float = 0.86
BOX_CREEP_X_TOLERANCE: float = 0.12
BOX_CREEP_Y_MAX: float = 0.95
BOX_LOST_Y_MAX: float = 0.85
BOX_CREEP_VX: float = 0.09
BOX_CREEP_DURATION: float = 0.5
Y2_BOX_STOP: float = 0.78  # Legacy bottom-edge callers.

# Prefix applied to Alloy dataset and task identifiers.
ALLOY_PREFIX: str = "lekiwi-90-10"
