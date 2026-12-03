"""Pipeline 1: PPE detection. Thin adapter over backend.py / person_stage.py (logic unchanged)."""
import cv2
from backend import GROUPS, add_backend_args, build_backend

WORN, MISSING = 0.7, 0.3                       # > 0.7 worn | < 0.3 not worn | else unsure
GREEN, RED, AMBER, WHITE = (0, 200, 0), (0, 0, 255), (0, 190, 255), (255, 255, 255)


def status(s):
    return "worn" if s > WORN else "missing" if s < MISSING else "unsure"


def annotate(frame, res, info=""):
    img, (H, W) = frame.copy(), frame.shape[:2]
    if res and res.get("bbox"):
        bx1, by1, bx2, by2 = [int(v) for v in res["bbox"]]
        conf = res.get("person_conf")
        label = f"person {conf:.2f}" if conf is not None else "person"
        cv2.rectangle(img, (bx1, by1), (bx2, by2), GREEN, 2)
        cv2.putText(img, label, (bx1, max(15, by1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREEN, 1, cv2.LINE_AA)

    if res is None:
        rows = [("waiting for first result...", AMBER)]
    elif not res["person_found"]:
        rows = [("no person in view", AMBER)]
    else:
        rows, worn, total = [], 0, 0
        for label, keys in GROUPS:
            sc = [res["scores"][k] for k in keys]
            st = [status(s) for s in sc]
            n = st.count("worn"); worn += n; total += len(keys)
            color = RED if "missing" in st else GREEN if n == len(keys) else AMBER
            detail = f"{sc[0]:.2f}" if len(keys) == 1 else \
                " ".join(f"{k.rsplit('_', 1)[1][0].upper()}{s:.2f}" for k, s in zip(keys, sc))
            rows.append((f"{label}: {n}/{len(keys)}  {detail}", color))
        rows.insert(0, (f"PPE worn {worn}/{total}  (closest person)", WHITE))
    if info:
        rows.append((info, (170, 170, 170)))
    fs, th = max(0.5, H / 900), max(1, H // 500)
    lh = int(34 * fs)
    w = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, fs, th)[0][0] for t, _ in rows) + 16
    ov = img.copy()
    cv2.rectangle(ov, (0, 0), (min(w, W), lh * len(rows) + 10), (25, 25, 25), -1)
    img = cv2.addWeighted(ov, 0.65, img, 0.35, 0)
    for i, (t, c) in enumerate(rows):
        cv2.putText(img, t, (8, lh * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, fs, c, th, cv2.LINE_AA)
    return img


class PPEPipeline:
    name, default_fps = "ppe", 1.0
    add_args = staticmethod(add_backend_args)

    def __init__(self, args):
        self.backend = build_backend(args)

    def prepare(self):
        self.backend.prepare()

    def infer(self, frame):
        return self.backend.infer(frame)

    infer_image = infer

    def annotate(self, frame, res, info=""):
        return annotate(frame, res, info)

    def log_records(self, res):
        return [res]

    def batch_record(self, res):
        return {**res, "status": {k: status(v) for k, v in res["scores"].items()}}

    def summary(self, res):
        if not res["person_found"]:
            return "no person"
        st = self.batch_record(res)["status"]
        return f"worn {list(st.values()).count('worn')}/{len(st)}"
