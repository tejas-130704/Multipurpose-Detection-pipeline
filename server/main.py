"""FastAPI app. Run from the project root:  uvicorn server.main:app --host 0.0.0.0 --port 8000"""
import asyncio, base64, os, re, secrets, time, uuid
from contextlib import asynccontextmanager
from typing import Any, List, Literal
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pipelines.desk.state import local_day
from . import gpu
from .coco import CLASSES
from .desk_store import get_store, source_key
from .history import HIST, History, dumps
from .render import jpeg
from .session import BadRequest, Busy, Hub, Manager
from .sources import HAS_GST, UPLOADS, list_cameras, open_capture, upload_path

TOKEN, MAX_MB = os.environ.get("UI_TOKEN", ""), int(os.environ.get("MAX_UPLOAD_MB", 500))
EXT = {"video": (".mp4", ".avi", ".mkv", ".mov", ".webm"), "images": (".jpg", ".jpeg", ".png", ".bmp", ".webp")}
hub, hist = Hub(), History()
mgr = Manager(hub, hist)
os.makedirs(UPLOADS, exist_ok=True)


@asynccontextmanager
async def lifespan(_):
    hub.loop = asyncio.get_running_loop()
    gpu.start_warmup()                               # build/load the TensorRT engine in the GPU thread
    yield
    mgr.stop()


app = FastAPI(title="PPE / Bottle / Custom vision UI", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def authed(tok): return not TOKEN or secrets.compare_digest(tok or "", TOKEN)


@app.middleware("http")
async def auth(req, call_next):
    if req.url.path.startswith(("/api", "/media")) and not authed(req.headers.get("x-token") or req.query_params.get("token")):
        return JSONResponse({"detail": "unauthorized"}, 401)
    return await call_next(req)


class StartReq(BaseModel):
    pipeline: Literal["ppe", "bottle", "custom", "pharma", "metal", "desk"]
    source: Literal["camera", "rtsp", "video", "images"]
    value: Any                                        # camera index | rtsp url | uploaded filename | [filenames]
    view_fps: Literal[1, 10] = 10
    config: dict = {}


@app.get("/api/health")
def health():
    return {"engine_ready": gpu.ready.is_set(), "engine_error": gpu.error, "gstreamer": HAS_GST,
            "llm_key": bool(os.environ.get("LLM_API_KEY")),
            "qwen_key": bool(os.environ.get("QWEN_API_KEY") or os.environ.get("LLM_API_KEY"))}


@app.get("/api/classes")
def classes(): return CLASSES


@app.get("/api/cameras")
def cameras(): return list_cameras()


class RtspReq(BaseModel):
    url: str


@app.post("/api/rtsp/test")
def rtsp_test(r: RtspReq):
    if not r.url.lower().startswith(("rtsp://", "rtsps://")): raise HTTPException(400, "url must start with rtsp://")
    cap = open_capture("rtsp", r.url)
    ok, f = cap.read() if cap.isOpened() else (False, None)
    cap.release()
    if not ok: raise HTTPException(502, "cannot read a frame from this stream")
    return {"w": f.shape[1], "h": f.shape[0], "preview": "data:image/jpeg;base64," + base64.b64encode(jpeg(f, 70, 480)).decode()}


@app.post("/api/upload/{kind}")
def upload(kind: Literal["video", "images"], files: List[UploadFile] = File(...)):
    names = []
    for f in files:
        base = re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(f.filename or "x"))
        if not base.lower().endswith(EXT[kind]): raise HTTPException(400, f"{base}: unsupported file type")
        name, size = f"{uuid.uuid4().hex[:8]}_{base}", 0
        with open(f"{UPLOADS}/{name}", "wb") as out:
            while chunk := f.file.read(1 << 20):
                size += len(chunk)
                if size > MAX_MB << 20:
                    out.close(); os.remove(f"{UPLOADS}/{name}"); raise HTTPException(413, f"max {MAX_MB} MB")
                out.write(chunk)
        names.append(name)
    return {"files": names}


@app.post("/api/session/start")
def start(r: StartReq):
    try: mgr.start(r.pipeline, r.source, r.value, r.config, r.view_fps)
    except Busy as e: raise HTTPException(409, str(e))
    except BadRequest as e: raise HTTPException(400, str(e))
    return mgr.status()


@app.post("/api/session/stop")
def stop():
    mgr.stop(); return mgr.status()


@app.get("/api/session")
def session(): return mgr.status()


class ViewReq(BaseModel):
    view: Literal[1, 10]


@app.patch("/api/session/view")
def view(r: ViewReq):
    mgr.set_view(r.view); return mgr.status()


@app.get("/api/history")
def history(pipeline: str = None, before: int = None, limit: int = 50): return hist.list(pipeline, before, limit)


@app.get("/api/history/{i}")
def history_one(i: int):
    r = hist.get(i)
    if not r: raise HTTPException(404)
    return r


@app.delete("/api/history/{i}")
def history_del(i: int):
    hist.delete(i); return {"ok": True}


@app.delete("/api/history")
def history_clear():
    hist.delete(); return {"ok": True}


class DeskSnapReq(BaseModel):
    source: Literal["camera", "rtsp", "video"]
    value: Any


class DeskLayoutReq(BaseModel):
    key: str
    areas: list = []
    settings: dict = {}


@app.post("/api/desk/snapshot")
def desk_snapshot(r: DeskSnapReq):
    if r.source == "rtsp":
        val = str(r.value).strip()
        if not val.lower().startswith(("rtsp://", "rtsps://")):
            raise HTTPException(400, "url must start with rtsp://")
    elif r.source == "video":
        val = upload_path(str(r.value))
        if not os.path.isfile(val):
            raise HTTPException(400, "uploaded video not found")
    else:
        val = int(r.value)
    cap = open_capture(r.source, val)
    try:
        ok, f = cap.read() if cap.isOpened() else (False, None)
    finally:
        cap.release()
    if not ok or f is None:
        raise HTTPException(502, "cannot read a frame from this source")
    return {"w": f.shape[1], "h": f.shape[0], "key": source_key(r.source, r.value),
            "preview": "data:image/jpeg;base64," + base64.b64encode(jpeg(f, 80, f.shape[1])).decode()}


@app.get("/api/desk/layout")
def desk_get_layout(key: str):
    return get_store().get_layout(key)


@app.put("/api/desk/layout")
def desk_put_layout(r: DeskLayoutReq):
    try:
        saved = get_store().save_layout(r.key, r.areas, r.settings)
    except ValueError as e:
        raise HTTPException(400, str(e))
    ad = mgr.ad
    if ad and getattr(ad, "name", "") == "desk":
        ad.update_layout(saved["areas"], saved["settings"])
    return saved


def _desk_day_data(day: str):
    ad = mgr.ad
    if ad and getattr(ad, "name", "") == "desk" and (ad.state.day or local_day(time.time())) == day:
        return ad.stats()
    return get_store().get_day(day)


@app.get("/api/desk/analytics")
def desk_analytics(day: str = None):
    return _desk_day_data(day or local_day(time.time()))


@app.delete("/api/desk/analytics")
def desk_analytics_reset(day: str = None):
    d = day or local_day(time.time())
    get_store().reset_day(d)
    ad = mgr.ad
    if ad and getattr(ad, "name", "") == "desk" and (ad.state.day or local_day(time.time())) == d:
        with ad.lock:
            ad.state.reset_day_counters()
    return {"ok": True, "day": d}


@app.get("/api/desk/analytics/export")
def desk_analytics_export(day: str = None):
    d = day or local_day(time.time())
    csv_body = get_store().export_csv(d, data=_desk_day_data(d))
    return Response(content=csv_body, media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="employee_{d}.csv"'})


@app.websocket("/ws/stream")
async def ws(w: WebSocket):
    if not authed(w.query_params.get("token")):
        await w.close(4401); return
    await w.accept()
    q = asyncio.Queue(64); hub.clients.add(q)
    try:
        await w.send_text(dumps(mgr.status()))
        while True:
            try: m = await asyncio.wait_for(q.get(), 15)
            except asyncio.TimeoutError: m = dumps(mgr.status())          # keep-alive, detects dead clients
            await (w.send_text(m) if isinstance(m, str) else w.send_bytes(m))
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        hub.clients.discard(q)


app.mount("/media", StaticFiles(directory=HIST), name="media")
if os.path.isdir("webui/dist"):
    app.mount("/", StaticFiles(directory="webui/dist", html=True), name="ui")
