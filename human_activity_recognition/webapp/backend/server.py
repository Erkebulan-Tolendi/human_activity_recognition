"""HTTP and WebSocket API, plus the built website, on a single port.

Start it with start.sh / start.bat (they call webapp/launch.py).
"""
import asyncio
import hmac
import html
import json
import os
import secrets
import struct
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import iterate_in_threadpool

from webapp.backend.engine import MAX_VIDEO_SECONDS, WINDOW_SECONDS, Engine, VideoError
from webapp.backend.info import model_info
from webapp.backend.live import LiveSession, decode

DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"
EXTENSIONS = {".mp4", ".mov", ".avi", ".webm", ".m4v", ".mkv"}
MAX_UPLOAD_MB = int(os.environ.get("HAR_MAX_UPLOAD_MB", 300))
MAX_LIVE = int(os.environ.get("HAR_MAX_LIVE", 4))
MAX_ANALYSES = 2
ACCESS_CODE = os.environ.get("HAR_ACCESS_CODE", "")
COOKIE = "har_access"

state: dict = {"engine": None, "error": None, "live": 0, "analyses": 0, "started": time.time()}
analysis_slots = threading.BoundedSemaphore(MAX_ANALYSES)


def load_engine() -> None:
    try:
        state["engine"] = Engine()
        print(f"Model ready: {state['engine'].name} on {state['engine'].device}", flush=True)
    except BaseException as e:                      # SystemExit is raised when no checkpoint exists
        state["error"] = str(e) or type(e).__name__
        print(f"MODEL FAILED TO LOAD: {state['error']}", flush=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=load_engine, daemon=True).start()     # the page can already say "loading"
    with tempfile.TemporaryDirectory(prefix="har_uploads_") as folder:    # emptied on shutdown
        state["uploads"] = Path(folder)
        yield


app = FastAPI(title="HUMAN AI", description="Human Activity Recognition System", lifespan=lifespan)


# ------------------------------------------------------------------------------------ access control
TOKEN = secrets.token_hex(32)          # random, so the cookie cannot be derived from a short code
wrong_code = asyncio.Lock()


def _allowed(cookies) -> bool:
    return not ACCESS_CODE or hmac.compare_digest(cookies.get(COOKIE, "").encode(), TOKEN.encode())


@app.middleware("http")
async def guard(request: Request, call_next):
    """With HAR_ACCESS_CODE set, every page and API call needs the code once per browser."""
    if not _allowed(request.cookies) and request.url.path != "/api/health":
        given = request.query_params.get("code")
        if given is not None:
            if hmac.compare_digest(given.strip().encode(), ACCESS_CODE.encode()):
                r = RedirectResponse("/", 303)
                r.set_cookie(COOKIE, TOKEN, httponly=True, samesite="lax", max_age=12 * 3600,
                             secure=request.url.scheme == "https")
                return r
            async with wrong_code:                  # one wrong code per second in total, also with parallel requests
                await asyncio.sleep(1)
        if request.url.path.startswith("/api/"):
            return JSONResponse({"detail": "Access code required. Open the start page first."}, 401)
        note = html.escape("Wrong code, please try again." if given else "Enter the access code shown by the presenter.")
        return HTMLResponse(LOGIN.replace("{note}", note), 401)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "same-origin"
    return response


LOGIN = """<!doctype html><html lang="en"><meta name="viewport" content="width=device-width"><title>HUMAN AI</title>
<style>body{background:#0b0f14;color:#e8edf2;font:16px system-ui;display:grid;place-items:center;height:100vh;margin:0}
form{background:#131920;padding:32px;border-radius:14px;width:280px}input,button{width:100%;box-sizing:border-box;padding:12px;
border-radius:8px;border:1px solid #2a333d;background:#0b0f14;color:inherit;font:inherit;margin-top:12px}
button{background:#338ced;border:0;font-weight:600;color:#04101d}p{color:#94a1ae;margin:6px 0 0}</style>
<form><b>HUMAN AI</b><p>{note}</p><input name="code" aria-label="Access code" autofocus autocomplete="off">
<button>Open</button></form></html>"""


def engine() -> Engine:
    if state["error"]:
        raise HTTPException(503, f"The model could not be loaded: {state['error']}")
    if state["engine"] is None:
        raise HTTPException(503, "The model is still loading. Please try again in a few seconds.")
    return state["engine"]


# ----------------------------------------------------------------------------------------------- API
@app.get("/api/health")
def health():
    e = state["engine"]
    return {"status": "error" if state["error"] else "ready" if e else "loading", "error": state["error"],
            "model": e and e.name, "architecture": e and e.spec["model"], "device": e and str(e.device),
            "warm_inference_ms": e and e.warm_ms, "live_sessions": state["live"], "running_analyses": state["analyses"],
            "limits": {"upload_mb": MAX_UPLOAD_MB, "video_seconds": MAX_VIDEO_SECONDS, "live_sessions": MAX_LIVE,
                       "window_seconds": WINDOW_SECONDS, "extensions": sorted(EXTENSIONS)}}


@app.get("/api/model/info")
def info():
    return model_info(engine())


def _analyse(path: Path):
    """Events of one analysis. Holds a slot while it runs and always deletes the upload."""
    if not analysis_slots.acquire(blocking=False):
        path.unlink(missing_ok=True)
        yield {"type": "error", "status": 503, "message": "The server is analyzing other videos. Please try again shortly."}
        return
    state["analyses"] += 1
    try:
        yield from state["engine"].analyse_video(path)
    except VideoError as e:
        yield {"type": "error", "status": 422, "message": str(e)}
    except Exception as e:                                     # noqa: BLE001 - must reach the user as a message
        print(f"analysis failed: {e!r}", flush=True)
        yield {"type": "error", "status": 500, "message": "The analysis failed unexpectedly. Please try another video."}
    finally:
        state["analyses"] -= 1
        analysis_slots.release()
        path.unlink(missing_ok=True)


def _finish(events) -> None:
    """Close an analysis whose visitor may have left. Runs in its own thread, because awaiting is not
    possible in a cancelled request, and the current segment has to end first."""
    while True:
        try:
            events.close()
            return
        except ValueError:                                     # "generator already executing"
            time.sleep(.05)


@app.post("/api/predict/video")
async def predict_video(request: Request, file: UploadFile = File(...)):
    """Analyse an uploaded video. With 'Accept: application/x-ndjson' progress is streamed line by line."""
    engine()
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in EXTENSIONS:
        raise HTTPException(415, f"'{suffix or 'This file type'}' is not supported. Please use MP4, MOV, AVI or WebM.")
    handle, name = tempfile.mkstemp(suffix=suffix, dir=state["uploads"])
    path = Path(name)
    try:
        size = 0
        with os.fdopen(handle, "wb") as out:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                out.write(chunk)
        if not size:
            raise HTTPException(422, "The file is empty.")
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    if "application/x-ndjson" in request.headers.get("accept", ""):
        async def lines():
            events = _analyse(path)
            try:
                async for event in iterate_in_threadpool(events):
                    if await request.is_disconnected():        # cancelled: skip the remaining segments
                        break
                    yield json.dumps(event) + "\n"
            finally:
                threading.Thread(target=_finish, args=(events,), daemon=True).start()
        return StreamingResponse(lines(), media_type="application/x-ndjson", headers={"Cache-Control": "no-store"})
    last = await asyncio.to_thread(lambda: list(_analyse(path))[-1])
    if last["type"] == "error":
        raise HTTPException(last["status"], last["message"])
    return last


@app.middleware("http")
async def limit_upload(request: Request, call_next):
    """Refuse oversized bodies before they are written to disk."""
    if request.method == "POST":
        length = request.headers.get("content-length", "")
        if not length.isdigit():
            return JSONResponse({"detail": "Content-Length is required."}, 411)
        if int(length) > MAX_UPLOAD_MB * 1024 * 1024 + 100_000:
            return JSONResponse({"detail": f"The file is larger than {MAX_UPLOAD_MB} MB. Please trim the video."}, 413)
    return await call_next(request)


@app.post("/api/predict/frame-sequence")
async def predict_frame_sequence(frames: list[UploadFile] = File(...), seconds: float = Form(...)):
    """Classify 16 to 90 evenly spaced JPEG/PNG frames that together cover ``seconds``."""
    e = engine()
    if not 16 <= len(frames) <= 90 or not 0.5 <= seconds <= 10:
        raise HTTPException(422, "Send 16 to 90 frames that cover 0.5 to 10 seconds.")
    data = [await f.read() for f in frames]
    try:
        images = await asyncio.to_thread(lambda: [decode(d) for d in data])
    except (ValueError, cv2.error):
        raise HTTPException(422, "One of the frames is not a valid image (maximum side 1280 px).") from None
    return await asyncio.to_thread(e.predict_frames, images, np.linspace(0, seconds, len(images)))


@app.websocket("/ws/live-recognition")
async def live(ws: WebSocket):
    origin = urlsplit(ws.headers.get("origin", ""))
    same_site = not origin.netloc or origin.netloc == ws.headers.get("host")
    dev_site = os.environ.get("HAR_DEV") == "1" and origin.hostname in ("localhost", "127.0.0.1")
    if not (same_site or dev_site) or not _allowed(ws.cookies):
        await ws.close(1008)
        return
    await ws.accept()
    problem = (state["error"] and f"The model could not be loaded: {state['error']}"
               or state["engine"] is None and "The model is still loading. Please try again in a few seconds."
               or state["live"] >= MAX_LIVE and "Too many live sessions are open. Please try again later.")
    if problem:
        await ws.send_json({"type": "error", "message": problem})
        await ws.close(1013)
        return
    state["live"] += 1
    try:
        await LiveSession(ws, state["engine"]).run()
    except (ValueError, struct.error, cv2.error) as e:
        try:
            await ws.send_json({"type": "error", "message": f"Live recognition stopped: {e}"})
            await ws.close(1003)
        except RuntimeError:
            pass                                               # the browser has already gone
    finally:
        state["live"] -= 1


@app.api_route("/api/{rest:path}", methods=["GET", "POST"], include_in_schema=False)
def unknown(rest: str):
    raise HTTPException(404, "Unknown API address.")


if DIST.exists():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="site")
