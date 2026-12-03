"""Pipeline adapters. One contract for PPE / Bottle / Custom (existing pipeline code is reused, never modified):
  detect(frame) -> state      GPU thread, every 100 ms tick; state["boxes"] = [{bbox,label}] for the live overlay
  poll(frame, state, now)     -> [keyframe]; launches the ~1 fps VLM job (network pool) and collects finished ones
  once(img) -> keyframe|None  single image (blocking)
keyframe = {image (annotated ndarray), result (JSON-able), summary, latency}"""
import concurrent.futures as cf, os, threading, time
from argparse import Namespace
from . import gpu
from .coco import NAMES
from .render import draw_boxes, thumb_url


def _kf(image, result, summary, latency=None):
    return {"image": image, "result": result, "summary": summary, "latency": latency}


class Base:
    interval = 1.0                                   # VLM keyframe period (s)

    def __init__(s):
        s.pool = cf.ThreadPoolExecutor(1)
        s.fut = s.sent = None
        s.t_sent = s.next = 0.0
        s.fails, s.error = 0, ""

    def prepare(s): pass

    def _submit(s, now, fn, frame, *a):
        s.sent, s.t_sent, s.next = frame, now, now + s.interval
        s.fut = s.pool.submit(fn, frame, *a)

    def _done(s, now):
        """Finished job result or None. Failures (429/timeout/bad JSON) back off like ppe_stream.py."""
        if not s.fut or not s.fut.done():
            return None
        f, s.fut = s.fut, None
        try:
            r = f.result(); s.fails, s.error = 0, ""
            return r
        except Exception as e:
            s.fails += 1
            w = getattr(e, "retry_after", None) or min(120, 5 * 2 ** (s.fails - 1))
            s.next, s.error = now + w, f"{str(e)[:80]} | retry {w:.0f}s"
            return None

    def close(s): s.pool.shutdown(wait=False, cancel_futures=True)


class PPE(Base):
    name = "ppe"

    def __init__(s, cfg):
        super().__init__()
        from backend import LLMBackend
        s.pad, s.mode = cfg.get("crop_pad", 0.15), cfg.get("person_mode", "crop")
        s.det = gpu.ClassDet([1], cfg.get("det_conf", 0.45))
        s.vlm = LLMBackend(model=cfg.get("model") or None, max_side=768)

    def prepare(s): s.vlm.prepare()

    def detect(s, frame):
        from person_stage import pick_largest
        big = pick_largest(s.det.detect(frame))
        return {"big": big, "boxes": [{"bbox": list(big.bbox), "label": f"person {big.confidence:.2f}"}] if big else []}

    def _run(s, frame, big):
        from backend import GROUPS
        from person_stage import crop_person
        from pipelines.ppe import status
        r = s.vlm.infer(crop_person(frame, big.bbox, pad=s.pad)[0] if s.mode == "crop" else frame)
        r["bbox"], r["person_conf"] = [int(v) for v in big.bbox], float(big.confidence)
        r["groups"] = [{"label": l, "items": [{"key": k, "score": r["scores"][k], "status": status(r["scores"][k])}
                                              for k in ks]} for l, ks in GROUPS]
        return r

    def _make(s, frame, r, lat):
        from pipelines.ppe import annotate
        items = [i for g in r["groups"] for i in g["items"]]
        return _kf(annotate(frame, r, f"latency {lat:.1f}s"), r,
                   f"worn {sum(i['status'] == 'worn' for i in items)}/{len(items)}", lat)

    def poll(s, frame, st, now):
        out, r = [], s._done(now)
        if r is not None and r.get("person_found"):
            out.append(s._make(s.sent, r, time.time() - s.t_sent))
        if s.fut is None and now >= s.next and st["big"] is not None:        # no person -> VLM call skipped
            s._submit(now, s._run, frame.copy(), st["big"])
        return out

    def once(s, img):
        big = gpu.run(s.detect, img).result()["big"]
        if big is None:
            return None
        r = s._run(img, big)
        return s._make(img, r, 0.0) if r.get("person_found") else None


class Custom(Base):
    name = "custom"

    def __init__(s, cfg):
        super().__init__()
        from backend import LLMBackend
        s.use_det, s.ids = cfg.get("use_rfdetr", True), cfg.get("classes") or [1]
        s.pad, s.max = cfg.get("crop_pad", 0.10), int(cfg.get("max_crops", 4))
        s.det = gpu.ClassDet(s.ids, cfg.get("det_conf", 0.45))
        s.sub = cf.ThreadPoolExecutor(4)
        s.vlm = LLMBackend(model=cfg.get("model") or os.environ.get("QWEN_MODEL") or None,
                           base_url=os.environ.get("QWEN_BASE_URL") or None,
                           api_key=os.environ.get("QWEN_API_KEY") or None,
                           prompt=(cfg.get("prompt") or "").strip() or "Describe this object.",
                           parse_fn=lambda t: (t or "").strip(), json_mode=False,        # raw text, shown as-is
                           max_tokens=int(cfg.get("max_tokens", 800)))

    def prepare(s): s.vlm.prepare()

    def detect(s, frame):
        dets = s.det.detect(frame) if s.use_det else []
        return {"dets": dets[:s.max], "boxes": [{"bbox": list(d.bbox), "label": f"{NAMES.get(d.class_id, d.class_id)} {d.confidence:.2f}"}
                                                for d in dets]}

    def _run(s, frame, dets):
        from person_stage import crop_person
        h, w = frame.shape[:2]
        tg = [(i, NAMES.get(d.class_id, str(d.class_id)), d.confidence, list(d.bbox), crop_person(frame, d.bbox, pad=s.pad)[0])
              for i, d in enumerate(dets, 1)] or [(1, "frame", 1.0, [0, 0, w, h], frame)]

        def one(t):
            n, cls, conf, bb, crop = t; t0 = time.time()
            try:
                txt, err = s.vlm.infer(crop), None
            except Exception as e:
                txt, err = f"[error] {str(e)[:120]}", e
            return {"n": n, "class": cls, "conf": round(conf, 3), "bbox": bb, "text": txt, "latency": round(time.time() - t0, 2),
                    "crop": thumb_url(crop)}, err
        res = list(s.sub.map(one, tg))
        if all(e for _, e in res):
            raise res[0][1]                                        # everything failed -> back off (keeps retry_after)
        return {"items": [r for r, _ in res]}

    def _make(s, frame, r, lat):
        img = draw_boxes(frame, [{"bbox": i["bbox"], "label": f"#{i['n']} {i['class']}"} for i in r["items"]])
        return _kf(img, r, f"{len(r['items'])} result(s)", lat)

    def poll(s, frame, st, now):
        out, r = [], s._done(now)
        if r is not None:
            out.append(s._make(s.sent, r, time.time() - s.t_sent))
        if s.fut is None and now >= s.next and (st["dets"] or not s.use_det):
            s._submit(now, s._run, frame.copy(), st["dets"])
        return out

    def once(s, img):
        dets = gpu.run(s.detect, img).result()["dets"]
        if s.use_det and not dets:
            return None
        return s._make(img, s._run(img, dets), 0.0)

    def close(s):
        super().close(); s.sub.shutdown(wait=False, cancel_futures=True)


class Bottle:
    """BottlePipeline already runs detect+tracking each call and the VLM/OCR in its own pool -> call it every tick."""
    name = "bottle"

    def __init__(s, cfg):
        from backend import DEFAULT_MODEL
        from pipelines.bottle import BOTTLE_CLASS_ID, BottlePipeline
        s.error = ""
        s.pipe = BottlePipeline(Namespace(model=cfg.get("model") or os.environ.get("LLM_MODEL", DEFAULT_MODEL), max_side=768,
                                          det_conf=cfg.get("det_conf", 0.45), crop_pad=0.10, min_track_frames=3,
                                          no_ocr=not cfg.get("ocr", False), ocr_tier="small", ocr_drop_score=0.5))
        s.pipe.det = gpu.ClassDet([BOTTLE_CLASS_ID], cfg.get("det_conf", 0.45))   # share the one TensorRT engine

    def prepare(s):
        s.pipe.vlm.prepare(); s.pipe.ocr.prepare()

    def detect(s, frame):
        res = s.pipe.infer(frame)
        return {"res": res, "boxes": [{"bbox": b["bbox"], "label": f"#{b['id']} {b['state']}"} for b in res["bottles"]]}

    def poll(s, frame, st, now):
        res = st["res"]
        if not s.pipe.log_records(res):
            return []
        done = [b for b in res["bottles"] if b["inspection"]]            # pending/error bottles have inspection=None
        bad = sum(bool(b["inspection"]["issues"]) for b in done)
        summary = f"{len(res['bottles'])} bottle(s), {bad} with issues"
        return [_kf(s.pipe.annotate(frame, res), res, summary)]
        
    def once(s, img):
        res = gpu.run(s.pipe.infer_image, img).result()
        return _kf(s.pipe.annotate(img, res), res, s.pipe.summary(res)) if res["bottles"] else None

    def close(s): s.pipe.pool.shutdown(wait=False, cancel_futures=True)


class Inspect(Base):
    """Pharma / Metal: no detector. The whole frame goes to the VLM once per second (same loop as PPE); boxes come from the VLM."""
    pid = 0

    def __init__(s, cfg):
        super().__init__()
        from pipelines import get_pipeline
        s.pipe = get_pipeline(s.pid)(Namespace(model=cfg.get("model") or None, max_side=int(cfg.get("max_side", 1024))))

    def prepare(s): s.pipe.prepare()

    def detect(s, frame): return {"boxes": []}                 # nothing live to draw: VLM boxes are per keyframe

    def _make(s, frame, r, lat):
        return _kf(s.pipe.annotate(frame, r, f"latency {lat:.1f}s"), r, s.pipe.summary(r), lat)

    def poll(s, frame, st, now):
        out, r = [], s._done(now)
        if r is not None and s.pipe.log_records(r):             # nothing found -> no keyframe
            out.append(s._make(s.sent, r, time.time() - s.t_sent))
        if s.fut is None and now >= s.next:
            s._submit(now, s.pipe.infer, frame.copy())
        return out

    def once(s, img):
        r = s.pipe.infer(img)
        return s._make(img, r, 0.0) if s.pipe.log_records(r) else None


class Pharma(Inspect): name, pid = "pharma", 3


class Metal(Inspect): name, pid = "metal", 4


class Desk(Base):
    """Employee desk activity monitoring: live person tracking + polygon areas + async per-area VLM checks."""
    name = "desk"
    client_draw = True

    def __init__(s, cfg):
        super().__init__()
        from backend import LLMBackend
        from pipelines.bottle.tracker import IoUTracker
        from pipelines.desk.prompt import PROMPT, parse
        from pipelines.desk.state import DeskState
        from pipelines.desk.zones import MaskCache, validate_areas
        from .desk_store import get_store

        fps = max(1, min(30, int(cfg.get("fps", 10))))
        s.fps = fps
        s.tick = 1.0 / fps
        s.lock = threading.Lock()
        s.store = get_store()
        s.key = ""
        s.persist_video = bool(cfg.get("persist_video", False))
        s.persist = True
        s.det = gpu.ClassDet([1], float(cfg.get("det_conf", 0.45)))
        s.tracker = IoUTracker(iou_min=0.3, max_missed=max(3, fps))
        s.vlm = LLMBackend(model=cfg.get("model") or None, max_side=448, prompt=PROMPT,
                           parse_fn=parse, json_mode=True, max_tokens=20)
        s.vlm_pool = cf.ThreadPoolExecutor(4)
        s.areas = validate_areas(cfg.get("areas") or [])
        s.state = DeskState(s.areas)
        s.masks = MaskCache()
        s.inflight = {}                                    # area_id -> (future, epoch)
        s.vlm_fails, s.vlm_backoff_until, s._last_flush = 0, 0.0, 0.0
        s._apply_cfg(cfg)

    def _apply_cfg(s, cfg):
        ov = float(cfg.get("overlap_thr", 90))
        s.overlap_thr = ov / 100.0 if ov > 1.0 else ov
        s.engage_s = max(0.0, float(cfg.get("engage_s", 2.0)))
        s.check_s = max(0.5, float(cfg.get("check_s", 2.0)))
        s.leave_s = max(0.5, float(cfg.get("leave_s", 3.0)))
        s.crop_pad = float(cfg.get("crop_pad", 0.15))
        s.det.conf = float(cfg.get("det_conf", s.det.conf))
        if "persist_video" in cfg:
            s.persist_video = bool(cfg["persist_video"])

    def bind_source(s, stype, value):
        from .desk_store import source_key
        s.key = source_key(stype, value)
        s.persist = (stype != "video") or s.persist_video
        if not s.areas:
            saved = s.store.get_layout(s.key)["areas"]
            if saved:
                with s.lock:
                    s.areas = saved
                    s.state.sync_areas(saved)

    def prepare(s): s.vlm.prepare()

    def detect(s, frame):
        return {"dets": s.det.detect(frame)}

    def update_layout(s, areas=None, settings=None):
        from pipelines.desk.zones import validate_areas
        with s.lock:
            if areas is not None:
                s.areas = validate_areas(areas)
                s.state.sync_areas(s.areas)
            if settings:
                s._apply_cfg(settings)
                if s.key.startswith("video:"):
                    s.persist = s.persist_video

    def _collect_vlm(s, now):
        for aid, (fut, epoch) in list(s.inflight.items()):
            if not fut.done():
                continue
            del s.inflight[aid]
            try:
                ans = fut.result()
                s.vlm_fails, s.error = 0, ""
                s.state.apply_vlm(aid, epoch, ans, now)
            except Exception as e:
                s.vlm_fails += 1
                w = getattr(e, "retry_after", None) or min(120, 5 * 2 ** (s.vlm_fails - 1))
                s.vlm_backoff_until = now + w
                s.error = f"{str(e)[:80]} | retry {w:.0f}s"
                s.state.apply_vlm(aid, epoch, None, now)

    def poll(s, frame, st, now):
        from person_stage import crop_person
        h, w = frame.shape[:2]
        tracks = s.tracker.update(st["dets"])
        norm_tracks = [{"id": t.id, "conf": t.conf, "px_bbox": t.bbox,
                        "bbox": [t.bbox[0] / w, t.bbox[1] / h, t.bbox[2] / w, t.bbox[3] / h]} for t in tracks]
        with s.lock:
            s._collect_vlm(now)
            masks, _ = s.masks.get(h, w, s.areas)
            from pipelines.desk.zones import assign
            assignments = assign(norm_tracks, s.areas, masks, overlap_thr=s.overlap_thr)
            flushed, checks = s.state.step(now, assignments, engage_s=s.engage_s, leave_s=s.leave_s, check_s=s.check_s)
            if flushed and s.persist:
                s.store.upsert_delta(*flushed)
            if now >= s.vlm_backoff_until:
                for aid, epoch, cand in checks:
                    if aid in s.inflight:
                        continue
                    crop = crop_person(frame, cand["px_bbox"], pad=s.crop_pad)[0]
                    s.state.mark_check_sent(aid, now)
                    s.inflight[aid] = (s.vlm_pool.submit(s.vlm.infer, crop), epoch)
            if s.persist and (now - s._last_flush >= 5.0):
                d = s.state.take_delta()
                if d:
                    s.store.upsert_delta(*d)
                    s._last_flush = now
            st["meta"] = s.state.build_meta(norm_tracks, assignments)
        return []

    def stats(s):
        from pipelines.desk.state import local_day
        with s.lock:
            day = s.state.day or local_day(time.time())
            delta = s.state.peek_delta()
            base = s.store.get_day(day) if s.persist else {"day": day, "observed_s": 0.0, "zones": []}
            obs = float(base["observed_s"]) + (float(delta[1]) if delta and delta[0] == day else 0.0)
            by_id = {z["id"]: dict(z) for z in base["zones"]}
            d_map = {z["id"]: z for z in (delta[2] if delta and delta[0] == day else [])}
            zones = []
            for aid, z_state in s.state.zones.items():
                b = by_id.pop(aid, {"id": aid, "name": z_state.name, "present_s": 0.0, "working_s": 0.0,
                                     "idle_s": 0.0, "unverified_s": 0.0, "vacant_s": 0.0, "entries": 0,
                                     "idle_episodes": 0, "longest_idle_s": 0.0, "first_seen": None, "last_seen": None})
                d = d_map.get(aid)
                if d:
                    for k in ("present_s", "working_s", "idle_s", "unverified_s", "vacant_s", "entries", "idle_episodes"):
                        b[k] = round(b[k] + d[k], 2) if isinstance(b[k], float) or isinstance(d[k], float) else b[k] + d[k]
                    b["longest_idle_s"] = round(max(b["longest_idle_s"], d["longest_idle_s"]), 2)
                    b["first_seen"] = min(x for x in (b["first_seen"], d["first_seen"]) if x is not None) if (b["first_seen"] is not None or d["first_seen"] is not None) else None
                    b["last_seen"] = max(x for x in (b["last_seen"], d["last_seen"]) if x is not None) if (b["last_seen"] is not None or d["last_seen"] is not None) else None
                b["name"] = z_state.name
                b["state"] = "engaged" if z_state.status == "ENGAGED" else "vacant"
                zones.append(b)
            for rem in by_id.values():
                rem["state"] = "vacant"
                zones.append(rem)
            return {"type": "desk", "day": day, "observed_s": round(obs, 2), "zones": zones}

    def flush(s):
        with s.lock:
            if s.persist:
                d = s.state.take_delta()
                if d:
                    s.store.upsert_delta(*d)

    def close(s):
        s.flush()
        super().close()
        s.vlm_pool.shutdown(wait=False, cancel_futures=True)


ADAPTERS = {"ppe": PPE, "bottle": Bottle, "custom": Custom, "pharma": Pharma, "metal": Metal, "desk": Desk}


def build(name, cfg):
    return ADAPTERS[name](cfg or {})
