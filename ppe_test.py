"""Batch test: detect + annotate every image in a folder.
python ppe_test.py <images_folder> [--out DIR] [--model M] [--delay S] [--redo]
Output: <out>/<folder_name>/annotated/<same filenames>  +  results.json  (resumable)"""
import argparse, json, re, time
from pathlib import Path
import cv2
from pipelines import select_pipeline

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def natural(p):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]


def infer_retry(backend, img, retries):
    for i in range(retries + 1):
        try:
            return backend.infer_image(img)
        except Exception as e:
            if i == retries:
                raise
            wait = getattr(e, "retry_after", None) or min(120, 5 * 2 ** i)
            print(f"   {str(e)[:90]} -> retry in {wait:.0f}s")
            time.sleep(wait)


def main():
    pipe_cls = select_pipeline()
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", type=int, default=1, help="pipeline id: 1 = PPE, 2 = bottle inspection")
    ap.add_argument("folder", help="folder with images")
    ap.add_argument("--out", default=f"output/{pipe_cls.name}_test")
    pipe_cls.add_args(ap)
    ap.add_argument("--delay", type=float, default=3.5, help="min seconds between calls (free tier: 20/min)")
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--redo", action="store_true", help="ignore previous results.json and redo everything")
    a = ap.parse_args()

    src = Path(a.folder)
    files = sorted((f for f in src.iterdir() if f.suffix.lower() in EXTS), key=natural)
    if not files:
        raise SystemExit(f"No images in {src}")
    out = Path(a.out) / src.resolve().name
    (out / "annotated").mkdir(parents=True, exist_ok=True)
    rj = out / "results.json"
    results = {} if a.redo or not rj.exists() else \
        {r["image"]: r for r in json.loads(rj.read_text()).get("images", [])}

    backend = pipe_cls(a)
    backend.prepare()
    tag = {"person_mode": a.person_mode} if hasattr(a, "person_mode") else {}
    for n, f in enumerate(files, 1):
        if f.name in results and "error" not in results[f.name]:
            print(f"[{n}/{len(files)}] {f.name}: done before, skipped")
            continue
        t0 = time.time()
        img = cv2.imread(str(f))
        if img is None:
            results[f.name] = {"image": f.name, **tag, "error": "unreadable image"}
            print(f"[{n}/{len(files)}] {f.name}: ERROR unreadable image")
        else:
            try:
                res = infer_retry(backend, img, a.retries)
                cv2.imwrite(str(out / "annotated" / f.name), backend.annotate(img, res))
                results[f.name] = {"image": f.name, **tag, **backend.batch_record(res)}
                print(f"[{n}/{len(files)}] {f.name}: {backend.summary(res)}")
            except Exception as e:
                results[f.name] = {"image": f.name, **tag, "error": str(e)[:300]}
                print(f"[{n}/{len(files)}] {f.name}: ERROR {str(e)[:120]}")
        rj.write_text(json.dumps({"model": a.model, "pipeline": backend.name, **tag, "images": list(results.values())}, indent=2))
        time.sleep(max(0.0, a.delay - (time.time() - t0)))

    bad = sum("error" in r for r in results.values())
    print(f"Done: {len(results) - bad} ok, {bad} failed -> {out}")


if __name__ == "__main__":
    main()
