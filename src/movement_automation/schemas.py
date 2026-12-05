"""Typed data contracts shared by planning, control, and logging components."""

from typing import Literal

from pydantic import BaseModel


class SkillNode(BaseModel):
    """One autonomous or human-recorded step in a compiled task plan."""

    step_id: int
    mode: Literal["AUTO", "HUMAN_RECORD"]
    primitive: Literal[
        "drive_to_object",
        "move_arm_preset",
        "human_teleop_record",
        "drive_to_box",
        "drop_and_backup",
    ]
    target_label: str | None = None
    camera_source: Literal["base", "gripper"] = "base"
    preset: Literal["TRAVEL", "PRE_GRASP", "CARRY", "DROP"] | None = None
    skill_name: str | None = None
    reason: str


class CompiledTaskPlan(BaseModel):
    """A task summary and its ordered execution steps."""

    task_summary: str
    estimated_auto_pct: int
    steps: list[SkillNode]


class DetectionResult(BaseModel):
    """Object detection in normalized image coordinates."""

    label: str
    u_norm: float
    y2_norm: float
    bbox: list[int]
    conf: float


class RobotTelemetry(BaseModel):
    """Timestamped snapshot of robot commands and observed state."""

    timestamp: float
    phase: str
    step_id: int
    primitive: str
    base_cmd: dict
    arm_cmd: dict
    arm_state: dict
    active_camera: str
    retry_count: int
    manipulation: Literal["grasp", "place"] | None = None
