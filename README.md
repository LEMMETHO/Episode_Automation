# LeKiwi 90/10 Hybrid Data Engine

The robot does the routine 90% (driving, aligning, carrying, dropping) on its own.
A human with the leader arm only records the contact-rich 10% (grasping).

## Run the dashboard

```bash
uv sync
cp .env.example .env            # add OPENAI_API_KEY (optional, see below)
export $(grep -v '^#' .env | xargs)
uv run python -m movement_automation.server
# open http://localhost:8000
```

Keys: `SPACE` = human demo done, `BACKSPACE` = retry, `ESC` = emergency stop.

## Pitch-safe fallbacks

- No `OPENAI_API_KEY`, no Wi-Fi, or OpenAI errors: Compile returns a built-in demo
  plan (badge says OFFLINE DEMO PLAN). Force it with `DEMO_MODE=1`.
- No camera: the video panel shows a simulated camera with overlays.
  Pick cameras with `BASE_CAM=0 GRIPPER_CAM=1` (OpenCV index or URL, `sim` = simulated).
- `robot_bridge.execute_step(step, stop_event)` and `logger.upload_episode(meta)` are
  picked up automatically once they exist. Until then AUTO steps and Alloy uploads are simulated.
- `SIM_SPEED=2` makes simulated AUTO steps run 2x faster. `ENABLE_YOLO=1` runs YOLOE on live cameras.

## Files

- `compiler.py` – prompt + manifest -> `CompiledTaskPlan` (OpenAI Responses API, gpt-5-mini -> gpt-4.1 -> offline plan)
- `server.py` – FastAPI: `/api/compile`, `/api/start`, `/api/stop`, `/api/human_done`, `/api/human_retry`, `/video_feed`, `/ws`
- `static/index.html` – the dashboard
