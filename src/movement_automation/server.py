"""FastAPI dashboard and HTTP/WebSocket interface to the robot controller."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from . import compiler
from .schemas import CompiledTaskPlan

PKG_DIR = Path(__file__).parent
MANIFESTS = {
    "lekiwi": ("manifest_lekiwi.json", "LeKiwi + SO-101 Live"),
    "so101_stationary": ("manifest_so101_stationary.json", "Stationary SO-101 Dry-Run"),
}


def manifest_path(key: str) -> Path:
    if key in MANIFESTS:
        return PKG_DIR / MANIFESTS[key][0]
    path = PKG_DIR / Path(key).name
    if path.suffix == ".json" and path.is_file():
        return path
    raise HTTPException(400, f"Unknown manifest {key!r}")


class CompileRequest(BaseModel):
    prompt: str
    manifest: str = "lekiwi"


class StartRequest(BaseModel):
    plan: CompiledTaskPlan | None = None
    manifest: str | None = None
    loop_enabled: bool = True


def create_app(controller):
    @asynccontextmanager
    async def lifespan(app):
        plan = compiler.demo_plan(compiler.load_manifest(manifest_path("lekiwi")))
        controller.set_plan(plan, "offline-demo", "lekiwi")
        controller.worker.start()
        try:
            yield
        finally:
            try:
                controller.stop("Server shutting down")
            finally:
                controller.shutdown.set()
                await asyncio.to_thread(controller.worker.join)

    app = FastAPI(title="LeKiwi 90/10 Data Engine", lifespan=lifespan)
    compile_lock = asyncio.Lock()

    @app.get("/")
    async def index():
        return FileResponse(PKG_DIR / "static" / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/manifests")
    async def manifests():
        return [{"key": key, "label": label, "file": file} for key, (file, label) in MANIFESTS.items()]

    @app.get("/api/state")
    async def state():
        return controller.snapshot()

    @app.post("/api/compile", response_model=CompiledTaskPlan)
    async def compile_endpoint(req: CompileRequest):
        if not req.prompt.strip():
            raise HTTPException(400, "Prompt is empty")
        path = manifest_path(req.manifest)
        async with compile_lock:
            if controller.running:
                controller.stop("Stopped to load a new plan")
            plan = await asyncio.to_thread(compiler.compile_task, req.prompt, str(path))
            try:
                controller.set_plan(plan, compiler.last_plan_source, req.manifest, compiler.last_error)
            except RuntimeError as exc:
                raise HTTPException(409, str(exc)) from exc
        return plan

    @app.post("/api/start")
    async def start(req: StartRequest | None = None):
        req = req or StartRequest()
        try:
            manifest = req.manifest or controller.manifest
            if req.plan is not None or manifest != controller.manifest:
                spec = compiler.load_manifest(manifest_path(manifest))
                plan = compiler._sanitize(req.plan, spec) if req.plan else compiler.demo_plan(spec)
                controller.set_plan(plan, "client" if req.plan else "offline-demo", manifest)
            controller.start(req.loop_enabled)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"ok": True, "running": controller.running}

    @app.post("/api/stop")
    async def stop():
        controller.stop()
        return {"ok": True}

    @app.post("/api/human_start")
    async def human_start():
        return {"ok": controller.signal_human("start"), "mode": controller.snapshot()["mode"]}

    @app.post("/api/human_done")
    async def human_done():
        return {"ok": controller.signal_human("done"), "mode": controller.snapshot()["mode"]}

    @app.post("/api/human_retry")
    async def human_retry():
        return {"ok": controller.signal_human("retry"), "mode": controller.snapshot()["mode"]}

    @app.post("/api/reset_stats")
    async def reset_stats():
        controller.reset_stats()
        return {"ok": True}

    @app.get("/video_feed")
    async def video_feed(request: Request):
        async def stream():
            while not await request.is_disconnected():
                jpg = controller.jpeg
                if jpg:
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                           + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                await asyncio.sleep(1 / 15)

        return StreamingResponse(stream(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Cache-Control": "no-store"})

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        await websocket.accept()
        try:
            while True:
                await websocket.send_json(controller.snapshot())
                try:
                    message = await asyncio.wait_for(websocket.receive(), timeout=0.1)
                except TimeoutError:
                    continue
                if message["type"] == "websocket.disconnect":
                    break
        except WebSocketDisconnect:
            pass

    return app


if __name__ == "__main__":
    from .main import main

    main()
