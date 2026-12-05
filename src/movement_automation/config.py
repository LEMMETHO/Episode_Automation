"""Shared configuration for the LeKiwi and SO-101 data collection system.

Hardware identifiers are kept in one place so deployments can adapt them to
their network and device enumeration without changing control logic.
"""

# Network and device identifiers. Replace these deployment defaults with the
# addresses and camera keys reported by the target robot/station.
LEKIWI_IP: str = "172.20.86.226"
LEADER_PORT: str = "/dev/ttyACM0"
BASE_CAM_KEY: str = "base"
GRIPPER_CAM_KEY: str = "gripper"

# The control loop runs at 30 Hz. Base caps are expressed in m/s for linear
# motion and degrees/s for yaw, matching the robot bridge command convention.
CONTROL_HZ: int = 30
MAX_DETECTION_AGE_S: float = 0.35
MAX_VX: float = 0.16
MAX_VY: float = 0.08
MAX_OMEGA: float = 25.0

# Normalized image coordinates used by visual servoing.
U_GOAL: float = 0.50
Y2_PICK_STOP: float = 0.82
Y2_BOX_STOP: float = 0.78

# Prefix applied to Alloy dataset and task identifiers.
ALLOY_PREFIX: str = "lekiwi-90-10"
