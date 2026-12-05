"""Natural-language task -> 90/10 hybrid skill graph.

compile_task() asks OpenAI (Responses API, structured output) to turn a prompt
into a CompiledTaskPlan that only uses the primitives in a robot manifest.
If OpenAI is unreachable (no key, Wi-Fi drop on stage, timeout, bad output),
it falls back to a hardcoded demo plan so the pitch never stalls.

Force the offline plan at any time with:  DEMO_MODE=1
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path

from .schemas import CompiledTaskPlan, SkillNode

log = logging.getLogger(__name__)

PRIMARY_MODEL = os.getenv("OPENAI_MODEL", "gpt-5-mini")
FALLBACK_MODEL = os.getenv("OPENAI_FALLBACK_MODEL", "gpt-4.1")
OPENAI_TIMEOUT_S = float(os.getenv("OPENAI_TIMEOUT_S", "25"))

# Set by every compile_task() call so the server/UI can show where a plan came from:
# "gpt-5-mini", "gpt-4.1" or "offline-demo".
last_plan_source: str = "none"
last_error: str | None = None


SYSTEM_PROMPT = """\
You are the task compiler for a 90/10 hybrid robot data-collection engine.
The robot does the boring 90% autonomously; a human operator with a leader arm
records only the hard 10% (contact-rich manipulation). Those human demos are the
training data we are collecting.

Decompose the user's natural-language mobile-manipulation task into an ordered
list of steps, using ONLY the primitives listed in the ROBOT MANIFEST below.
Never invent a primitive. If the manifest is dry_run_only or has no base
driving primitives, do not use any driving primitive.

Primitive meanings:
- move_arm_preset: move the follower arm to a named preset. Set preset to one of
  TRAVEL (tucked, safe for driving), PRE_GRASP (hovering, ready for the human),
  CARRY (holding an object while driving), DROP (over a container).
- drive_to_object: visually servo the base until the target object is in reach.
- drive_to_box: visually servo the base to a container/drop location.
- drop_and_backup: record a human placing the object from DROP, then tuck and back away.
- human_teleop_record: the operator takes over with the leader arm while we record.

Rules:
1. AUTO for driving, alignment, arm presets and carrying.
2. Use HUMAN_RECORD for grasping and for every placement. Follow drive_to_box
   immediately with drop_and_backup. It includes both the manual release and
   autonomous retreat. For stationary placement use human_teleop_record with preset DROP.
3. target_label must be a short, clean visual noun phrase an open-vocabulary
   detector can find, 1-3 words, no articles: "water bottle", "cardboard box",
   "red cup". Never a sentence.
4. Use the base camera for drive_to_object and drive_to_box. Switch back to base
   immediately after grasping, including the CARRY preset. Use the gripper camera
   for HUMAN_RECORD and drop_and_backup. A stationary robot uses its gripper camera.
5. For HUMAN_RECORD steps set skill_name to a snake_case dataset name like
   "grasp_water_bottle". For AUTO steps skill_name can be null.
6. Before any driving step make sure the arm is in TRAVEL or CARRY. Before a
   HUMAN_RECORD grasp, put the arm in PRE_GRASP. After a grasp, go to CARRY.
7. reason: ONE short line (under 12 words) explaining why the step is AUTO or HUMAN.
8. step_id starts at 1 and increases by 1.
9. estimated_auto_pct: your estimate of the share of wall-clock time the robot
   runs autonomously (typically 85-95).
10. task_summary: one short sentence.
"""


# ---------------------------------------------------------------------------
# Manifest helpers
# ---------------------------------------------------------------------------

def load_manifest(manifest_path: str | Path) -> dict:
    path = Path(manifest_path)
    if not path.is_absolute() and not path.exists():
        path = Path(__file__).parent / path
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _allowed_primitives(manifest: dict) -> set[str]:
    return set(manifest.get("autonomous_primitives", [])) | set(manifest.get("human_skills", []))


def _has_base_camera(manifest: dict) -> bool:
    return any(cam.startswith("base") for cam in manifest.get("cameras", []))


# ---------------------------------------------------------------------------
# Offline demo plan (used when Wi-Fi / OpenAI fails during the pitch)
# ---------------------------------------------------------------------------

_FRAGILE_WORDS = ("fragile", "carefully", "gently", "delicate", "precise", "precisely", "don't break", "do not break")


def _clean_noun(text: str | None, default: str) -> str:
    if not text:
        return default
    words = re.sub(r"[^a-zA-Z\s-]", " ", text).lower().split()
    stop = {"the", "a", "an", "it", "this", "that", "my", "some", "of", "up", "please"}
    words = [w for w in words if w not in stop][:3]
    return " ".join(words) or default


def _guess_targets(prompt: str) -> tuple[str, str]:
    """Pull 'object' and 'container' nouns from a typical pick-and-place prompt."""
    p = prompt.lower()
    obj, box = None, None
    m = re.search(r"(?:pick up|grab|fetch|get|take|collect|pick)\s+(?:up\s+)?(.+?)(?:\s+(?:and|then|,|to|into|in|from)\b|$)", p)
    if m:
        obj = m.group(1)
    m = re.search(r"\b(?:into|inside|onto|in|on)\s+(?:the\s+|a\s+)?(.+?)(?:[.,!]|$)", p)
    if m:
        box = m.group(1)
    return _clean_noun(obj, "water bottle"), _clean_noun(box, "cardboard box")


def demo_plan(manifest: dict | None = None, user_prompt: str = "") -> CompiledTaskPlan:
    """Hardcoded, always-valid plan. Adapts nouns to the prompt when it can."""
    manifest = manifest or {"autonomous_primitives": ["drive_to_object", "move_arm_preset", "drive_to_box"],
                            "human_skills": ["human_teleop_record", "drop_and_backup"], "cameras": ["base_rgb", "gripper_rgb"]}
    obj, box = _guess_targets(user_prompt) if user_prompt else ("water bottle", "cardboard box")
    fragile = any(w in user_prompt.lower() for w in _FRAGILE_WORDS)
    obj_slug = obj.replace(" ", "_")
    mobile = "drive_to_object" in manifest.get("autonomous_primitives", []) and not manifest.get("dry_run_only", False)

    S = SkillNode
    if mobile:
        steps = [
            S(step_id=0, mode="AUTO", primitive="move_arm_preset", preset="TRAVEL", camera_source="base",
              reason="Tuck arm so the base can drive safely."),
            S(step_id=0, mode="AUTO", primitive="drive_to_object", target_label=obj, camera_source="base",
              reason="Driving and visual alignment are routine."),
            S(step_id=0, mode="AUTO", primitive="move_arm_preset", preset="PRE_GRASP", camera_source="gripper",
              reason="Hover over the object for the operator."),
            S(step_id=0, mode="HUMAN_RECORD", primitive="human_teleop_record", target_label=obj,
              camera_source="gripper", skill_name=f"grasp_{obj_slug}",
              reason="Contact-rich grasp: this is the data we want."),
            S(step_id=0, mode="AUTO", primitive="move_arm_preset", preset="CARRY", camera_source="base",
              reason="Lift into a stable carry pose."),
            S(step_id=0, mode="AUTO", primitive="drive_to_box", target_label=box, camera_source="base",
              reason="Navigate to the container with the forward camera."),
            S(step_id=0, mode="HUMAN_RECORD", primitive="drop_and_backup", target_label=box, preset="DROP",
              camera_source="gripper", skill_name=f"place_{obj_slug}", reason="Record the operator placing the object."),
        ]
        summary = f"Fetch the {obj} and {'carefully place' if fragile else 'drop'} it in the {box}."
        auto_pct = 85 if fragile else 90
    else:
        steps = [
            S(step_id=0, mode="AUTO", primitive="move_arm_preset", preset="PRE_GRASP", camera_source="gripper",
              reason="Hover over the object for the operator."),
            S(step_id=0, mode="HUMAN_RECORD", primitive="human_teleop_record", target_label=obj,
              camera_source="gripper", skill_name=f"grasp_{obj_slug}",
              reason="Contact-rich grasp: this is the data we want."),
            S(step_id=0, mode="AUTO", primitive="move_arm_preset", preset="CARRY", camera_source="gripper",
              reason="Lift into a stable carry pose."),
        ]
        steps.append(S(step_id=0, mode="HUMAN_RECORD", primitive="human_teleop_record", target_label=box,
                       preset="DROP", camera_source="gripper", skill_name=f"place_{obj_slug}",
                       reason="Record the operator placing the object."))
        steps.append(S(step_id=0, mode="AUTO", primitive="move_arm_preset", preset="TRAVEL", camera_source="gripper",
                       reason="Reset arm for the next episode."))
        summary = f"Stationary dry-run: grasp the {obj} and {'place' if fragile else 'drop'} it."
        auto_pct = 80 if fragile else 88

    return _sanitize(CompiledTaskPlan(task_summary=summary, estimated_auto_pct=auto_pct, steps=steps), manifest)


# ---------------------------------------------------------------------------
# Post-processing: enforce the rules even if the model drifts
# ---------------------------------------------------------------------------

def step_cameras(steps: list[SkillNode]) -> list[str]:
    """Resolve navigation and manipulation cameras, including plans saved before this rule."""
    cameras = []
    preparing_for_box = False
    for step in reversed(steps):
        if step.primitive != "move_arm_preset":
            preparing_for_box = step.primitive == "drive_to_box"
        if preparing_for_box or step.primitive == "drive_to_object":
            camera = "base"
        elif step.primitive in ("human_teleop_record", "drop_and_backup"):
            camera = "gripper"
        else:
            camera = step.camera_source
        cameras.append(camera)
    return cameras[::-1]


def _sanitize(plan: CompiledTaskPlan, manifest: dict) -> CompiledTaskPlan:
    allowed = _allowed_primitives(manifest)
    base_cam = _has_base_camera(manifest)
    human_prims = set(manifest.get("human_skills", ["human_teleop_record"]))

    steps: list[SkillNode] = []
    for s in plan.steps:
        if s.primitive not in allowed:
            log.warning("Dropping step with primitive %r not in manifest", s.primitive)
            continue
        if not base_cam and s.primitive in ("drive_to_object", "drive_to_box"):
            continue
        s = s.model_copy()
        if not base_cam and s.primitive == "move_arm_preset" and s.preset == "DROP" and "human_teleop_record" in allowed:
            s.primitive = "human_teleop_record"
            s.skill_name = "place"
            s.reason = "Record the operator placing the object."
        # Mode must agree with the primitive.
        if s.primitive == "drop_and_backup":
            s.preset = "DROP"
            s.skill_name = s.skill_name or "place"
            s.reason = "Record placement, then tuck the arm and back away."
        s.mode = "HUMAN_RECORD" if s.primitive in human_prims or s.primitive == "drop_and_backup" else "AUTO"
        if s.mode == "HUMAN_RECORD" or not base_cam:
            s.camera_source = "gripper"
        if s.target_label:
            s.target_label = _clean_noun(s.target_label, s.target_label)
        if s.primitive == "move_arm_preset" and s.preset is None:
            s.preset = "TRAVEL"
        if s.mode == "HUMAN_RECORD" and not s.skill_name:
            s.skill_name = "human_" + (s.target_label or "skill").replace(" ", "_")
        s.reason = (s.reason or "").strip().splitlines()[0][:120] if s.reason else ("Human demo" if s.mode == "HUMAN_RECORD" else "Routine")
        steps.append(s)

    if "drop_and_backup" in allowed:
        # Older plans may put a DROP preset, a separate human placement or a
        # TRAVEL step after the drive. The composite step now owns all three.
        normalized = []
        i = 0
        while i < len(steps):
            step = steps[i]
            normalized.append(step)
            i += 1
            if step.primitive != "drive_to_box":
                continue
            drop = SkillNode(step_id=0, mode="HUMAN_RECORD", primitive="drop_and_backup", preset="DROP",
                             camera_source="gripper", target_label=step.target_label, skill_name="place",
                             reason="Record placement, then tuck the arm and back away.")
            if i < len(steps) and steps[i].primitive == "move_arm_preset" and steps[i].preset == "DROP":
                i += 1
            if i < len(steps) and steps[i].primitive == "human_teleop_record":
                drop.skill_name = steps[i].skill_name or "place"
                i += 1
            if i < len(steps) and steps[i].primitive == "drop_and_backup":
                drop = steps[i]
                i += 1
            if i < len(steps) and steps[i].primitive == "move_arm_preset" and steps[i].preset == "TRAVEL":
                i += 1
            normalized.append(drop)
        steps = normalized

    for i, (s, camera) in enumerate(zip(steps, step_cameras(steps)), start=1):
        s.step_id = i
        s.camera_source = camera

    if not steps:
        raise ValueError("Plan has no valid steps for this manifest")
    pct = max(0, min(100, int(plan.estimated_auto_pct)))
    return CompiledTaskPlan(task_summary=plan.task_summary.strip(), estimated_auto_pct=pct, steps=steps)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def _call_openai(model: str, user_prompt: str, manifest: dict) -> CompiledTaskPlan:
    from openai import OpenAI

    client = OpenAI(timeout=OPENAI_TIMEOUT_S, max_retries=1)
    response = client.responses.parse(
        model=model,
        instructions=SYSTEM_PROMPT + "\nROBOT MANIFEST:\n" + json.dumps(manifest, indent=2),
        input=[{"role": "user", "content": user_prompt}],
        text_format=CompiledTaskPlan,
    )
    plan = response.output_parsed
    if plan is None:
        raise ValueError("Model returned no parsed plan")
    return plan


def compile_task(user_prompt: str, manifest_path: str, allow_fallback: bool = True) -> CompiledTaskPlan:
    """Compile a natural-language task into a 90/10 hybrid CompiledTaskPlan.

    Tries gpt-5-mini, then gpt-4.1, then (if allow_fallback) the offline demo plan.
    """
    global last_plan_source, last_error
    manifest = load_manifest(manifest_path)
    last_error = None

    if os.getenv("DEMO_MODE", "").strip() in ("1", "true", "yes"):
        last_plan_source = "offline-demo"
        return demo_plan(manifest, user_prompt)

    if not os.getenv("OPENAI_API_KEY"):
        last_error = "OPENAI_API_KEY not set"
    else:
        for model in (PRIMARY_MODEL, FALLBACK_MODEL):
            try:
                plan = _sanitize(_call_openai(model, user_prompt, manifest), manifest)
                last_plan_source = model
                return plan
            except Exception as exc:  # network, auth, model, validation: try next
                last_error = f"{model}: {type(exc).__name__}: {exc}"[:300]
                log.warning("Compile with %s failed: %s", model, last_error)

    if not allow_fallback:
        raise RuntimeError(last_error or "compile failed")
    log.warning("Using offline demo plan (%s)", last_error)
    last_plan_source = "offline-demo"
    return demo_plan(manifest, user_prompt)


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)
    prompt = sys.argv[1] if len(sys.argv) > 1 else "Pick up the water bottle and put it in the cardboard box"
    manifest = sys.argv[2] if len(sys.argv) > 2 else "manifest_lekiwi.json"
    result = compile_task(prompt, manifest)
    print(f"# source: {last_plan_source}  error: {last_error}")
    print(result.model_dump_json(indent=2))
