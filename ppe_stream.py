"""Camera -> (1 fps) PPE backend -> annotated frames.
python ppe_stream.py --src 0            # webcam | rtsp://... | video.mp4
Keys: q = quit.  Output: <out>/<timestamp>/  frame_00001.jpg (annotated, one per model call), annotated.mp4 (every frame), results.jsonl"""
import argparse, concurrent.futures as cf, json, time
from pathlib import Path
import cv2
from pipelines import select_pipeline

from pipelines.ppe import annotate, status  # noqa: F401 (re-exported)


def fit(img, size):
    """Resize / pad a frame to the video size (the bottle sheet can change size with the results)."""
    w, h = size
    if img.shape[1] == w and img.shape[0] == h:
        return img
    k = min(w / img.shape[1], h / img.shape[0])
    r = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    return cv2.copyMakeBorder(r, 0, h - r.shape[0], 0, w - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))


def main():
    pipe_cls = select_pipeline()
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", type=int, default=1, help="pipeline id: 1 = PPE, 2 = bottle inspection")
    ap.add_argument("--src", default="0", help="camera index, RTSP url or video file")
    ap.add_argument("--fps", type=float, default=pipe_cls.default_fps, help="model calls per second")
    ap.add_argument("--out", default=f"output/{pipe_cls.name}_stream")
    pipe_cls.add_args(ap)
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--no-video", action="store_true", help="do not write annotated.mp4")
    a = ap.parse_args()

    pipe = pipe_cls(a)
    pipe.prepare()
    cap = cv2.VideoCapture(int(a.src) if a.src.isdigit() else a.src)
    out = Path(a.out) / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    log, pool = open(out / "results.jsonl", "a"), cf.ThreadPoolExecutor(max_workers=1)

    fut = sent = vw = None
    t_next, t_sent, last, info, n, fails = 0.0, 0.0, None, "", 0, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = time.time()
            if fut is not None and fut.done():             # a result came back
                try:
                    last, n, fails = fut.result(), n + 1, 0
                    info = f"latency {time.time() - t_sent:.1f}s"
                    recs, name = pipe.log_records(last), f"frame_{n:05d}.jpg"
                    if recs:
                        cv2.imwrite(str(out / name), pipe.annotate(sent, last, info))
                        for r in recs:
                            log.write(json.dumps({"t": round(t_sent, 2), "frame": name, **r}) + "\n")
                        log.flush()
                except Exception as e:                     # 429 / timeout / bad JSON: keep last result, back off
                    fails += 1
                    wait = getattr(e, "retry_after", None) or min(120, 5 * 2 ** (fails - 1))
                    info, t_next = f"{str(e)[:80]} | retry {wait:.0f}s", now + wait
                    print(f"[error] {e} | retry in {wait:.0f}s")
                fut = None
            if fut is None and now >= t_next:              # drop frames while a call is running
                fut, sent, t_sent, t_next = pool.submit(pipe.infer, frame.copy()), frame.copy(), now, now + 1 / a.fps
            if not (a.no_show and a.no_video):
                shown = pipe.annotate(frame, last, info)
                if not a.no_video:                         # every frame, latest result overlaid
                    if vw is None:
                        vsize = (shown.shape[1], shown.shape[0])
                        vw = cv2.VideoWriter(str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                             cap.get(cv2.CAP_PROP_FPS) or 30, vsize)
                    vw.write(fit(shown, vsize))
                if not a.no_show:
                    cv2.imshow(pipe.name, shown)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release(); vw and vw.release(); cv2.destroyAllWindows(); pool.shutdown(wait=False); log.close()
        print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
