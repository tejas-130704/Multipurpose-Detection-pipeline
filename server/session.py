"""Session manager: one active session (single GPU). Source -> 10 fps tick -> adapter -> WS hub + history.
Stop = stop the loop, release the source, discard in-flight VLM jobs; history stays browsable."""
import asyncio, os, struct, threading, time
import cv2
from . import adapters, gpu
from .history import dumps
from .render import draw_boxes, jpeg
from .sources import Source, mask_url, upload_path

TICK = 0.1                                        # 10 fps


class Busy(Exception): pass
class BadRequest(Exception): pass


class Hub:
    """Thread-safe fan-out to websocket queues. Frames are droppable (slow client never lags), events are not."""
    def __init__(s): s.clients, s.loop = set(), None

    def _put(s, q, msg, droppable):
        if droppable and q.qsize() >= 3:
            return
        try: q.put_nowait(msg)
        except asyncio.QueueFull: pass

    def publish(s, msg, droppable=False):
        if s.loop:
            for q in list(s.clients): s.loop.call_soon_threadsafe(s._put, q, msg, droppable)

    def event(s, **kw): s.publish(dumps(kw))

    def frame(s, jpg, hdr):
        h = dumps(hdr).encode()
        s.publish(struct.pack(">I", len(h)) + h + jpg, True)


class Manager:
    def __init__(s, hub, hist):
        s.hub, s.hist, s.lock, s.t, s.stop_ev, s.ad = hub, hist, threading.Lock(), None, threading.Event(), None
        s.st = s._blank()

    @staticmethod
    def _blank(**kw):
        return {"state": "idle", "pipeline": None, "source": None, "view": 10, "fps": 0.0, "latency": None,
                "error": "", "progress": None, "count": 0, **kw}

    def status(s): return {"type": "status", **s.st}

    def _set(s, **kw):
        s.st.update(kw); s.hub.event(**s.status())

    # ---- control -------------------------------------------------------------------------------------------
    def start(s, pipeline, stype, value, cfg, view):
        with s.lock:
            if s.st["state"] in ("starting", "running"):
                raise Busy("a session is already running; stop it first")
            s.st = s._blank(state="starting", pipeline=pipeline, view=view)
        try:
            if stype == "rtsp":
                if not str(value).lower().startswith(("rtsp://", "rtsps://")): raise BadRequest("RTSP url must start with rtsp://")
                label = mask_url(value)
            elif stype == "camera": label = f"camera {value}"
            elif stype == "video":
                value = upload_path(value)
                if not os.path.isfile(value): raise BadRequest("uploaded video not found")
                label = os.path.basename(value)
            else:
                if pipeline == "desk": raise BadRequest("Employee mode does not support image batches")
                value = [upload_path(v) for v in value]
                if not value or not all(os.path.isfile(v) for v in value): raise BadRequest("uploaded image(s) not found")
                label = f"{len(value)} image(s)"
            ad = adapters.build(pipeline, cfg)
            if hasattr(ad, "bind_source"): ad.bind_source(stype, value)
            ad.prepare()                                          # e.g. missing LLM_API_KEY -> SystemExit
        except (Exception, SystemExit) as e:
            s._set(state="idle", error=str(e)[:200])        # failed start: back to idle, message goes to the 400 reply
            raise e if isinstance(e, (BadRequest,)) else BadRequest(str(e))
        s.stop_ev, s.ad = threading.Event(), ad
        if stype == "images":
            s.t = threading.Thread(target=s._images, args=(value, ad, s.stop_ev), daemon=True)
        else:
            s.t = threading.Thread(target=s._loop, args=(Source(stype, value).start(), ad, s.stop_ev), daemon=True)
        s.st = s._blank(state="running", pipeline=pipeline, source=label, view=view)
        s.t.start(); s.hub.event(**s.status())

    def stop(s):
        s.stop_ev.set()
        if s.t: s.t.join(timeout=8)
        if s.st["state"] in ("starting", "running"): s._set(state="stopped")

    def set_view(s, v): s._set(view=v)

    # ---- workers -------------------------------------------------------------------------------------------
    def _emit(s, k):
        row = s.hist.add(s.st["pipeline"], s.st["source"], k["summary"], k["image"], k["result"])
        s.st["count"] += 1
        if k.get("latency") is not None: s.st["latency"] = round(k["latency"], 2)
        s.hub.event(type="keyframe", row=row, result=k["result"])

    def _finish(s, src, ad):
        if src: src.close()
        ad.close()
        s.ad = None
        if s.st["state"] != "error": s._set(state="stopped")

    def _loop(s, src, ad, stop):
        seq, nxt, n, t_fps = -1, time.time(), 0, time.time()
        tick, client_draw = getattr(ad, "tick", TICK), getattr(ad, "client_draw", False)
        try:
            while not stop.is_set():
                now = time.time()
                if now < nxt:
                    time.sleep(min(0.005, nxt - now)); continue
                nxt = nxt + tick if nxt > now - 1 else now
                if src.ended: break                              # video finished / source gave up
                got = src.read()
                if got is None or got[0] == seq:
                    if src.error != s.st["error"]: s._set(error=src.error)
                    continue
                seq, frame = got
                st = gpu.run(ad.detect, frame).result()
                kfs = ad.poll(frame, st, time.time())
                for k in kfs: s._emit(k)
                if client_draw:
                    s.hub.frame(jpeg(frame), {"mode": "desk", "meta": st.get("meta")})
                elif s.st["view"] == 10: s.hub.frame(jpeg(draw_boxes(frame, st["boxes"])), {"mode": 10})
                elif kfs: s.hub.frame(jpeg(kfs[-1]["image"]), {"mode": 1})      # 1 fps view: only analysed frames
                n += 1
                if time.time() - t_fps >= 1:
                    s._set(fps=round(n / (time.time() - t_fps), 1), progress=src.progress,
                           error=src.error or getattr(ad, "error", ""))
                    if hasattr(ad, "stats"): s.hub.event(**ad.stats())
                    n, t_fps = 0, time.time()
        except Exception as e:
            s.st["state"] = "error"; s._set(error=str(e)[:200])
        finally:
            s._finish(src, ad)

    def _images(s, paths, ad, stop):
        try:
            for i, p in enumerate(paths, 1):
                if stop.is_set(): break
                img = cv2.imread(p)
                k = ad.once(img) if img is not None else None
                if k:
                    s._emit(k); s.hub.frame(jpeg(k["image"]), {"mode": 1})
                s._set(progress=round(i / len(paths), 3))
        except Exception as e:
            s.st["state"] = "error"; s._set(error=str(e)[:200])
        finally:
            s._finish(None, ad)
