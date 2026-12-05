# LeKiwi 90/10 Hybrid Data Engine

The robot handles driving, alignment, carrying, and retreat. A human uses the
SO-101 leader to record the grasp and placement.

## Run the dashboard

```bash
uv sync
uv run movement-automation --mock
# Open http://127.0.0.1:8000
```

Mock mode simulates the robot and detections, saves episodes under `runs/`, and
skips Alloy uploads. For hardware, set the device and camera identifiers in
`src/movement_automation/config.py`, record `arm_presets.json` with
`python -m movement_automation.record_presets`, and run without `--mock`. The
`--host` and `--port` flags set the dashboard address.

Set `OPENAI_API_KEY` to enable task compilation through OpenAI. The compiler
falls back to an offline demo plan if compilation is unavailable. Set
`DEMO_MODE=1` to use the offline compiler directly.

When the dashboard shows the leader holding PRE-GRASP, support the leader arm
and press **Space** to release torque and start recording. Press **Space** again
to secure the grasp and continue, or **Backspace** to discard the attempt and
return to PRE-GRASP. At the drop zone, support the leader at DROP and press
**Space** to place the object manually. Press **Space** again to save the placement,
tuck the arm and back away, or **Backspace** to retry from DROP. **Esc** stops
the robot. **Ctrl+C** also shuts down the server. The
dashboard starts continuous runs. Send `{"loop_enabled": false}` to
`POST /api/start` to execute one episode.
