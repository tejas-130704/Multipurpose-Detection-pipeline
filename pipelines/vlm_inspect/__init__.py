"""Pipelines 3 (pharma) and 4 (metal): VLM-only inspection. Strips and metal parts are not COCO classes, so there is no
RF-DETR: the whole frame goes to the VLM (same 1 fps flow as PPE) and the VLM also returns the bounding boxes.
A domain module supplies PROMPT + parse(); parse returns {"items": [item]} with
item = {id, bbox, label, status OK|UNSURE|DEFECT, issues[], detail{}, marks[{kind, type, bbox, rc?}]}.
Boxes: the VLM answers 0..1000 (or 0..1) relative to the image; infer() converts them to frame pixels."""
import json, re
from backend import LLMBackend, add_llm_args
from .annotate import annotate

LOW, HIGH, MAX_ITEMS = 0.3, 0.7, 8      # score scale: > 0.7 good | <= 0.3 defect | between = unsure (same as bottle)


def num(v):
    try:
        return min(1.0, max(0.0, float(v)))
    except (TypeError, ValueError):
        return None


def count(v):
    try:
        n = int(float(v))
        return n if 0 <= n <= 500 else None
    except (TypeError, ValueError):
        return None


def enum(v, ok, default):
    v = str(v).upper().replace(" ", "_")
    return v if v in ok else default


def dicts(v):
    return [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []


def box(v):
    """VLM box -> [x1, y1, x2, y2] as 0..1 fractions, or None if missing / degenerate."""
    try:
        x1, y1, x2, y2 = (float(t) for t in v)
    except (TypeError, ValueError):
        return None
    k = 1.0 if max(x1, y1, x2, y2) <= 1.0 else 1000.0
    x1, x2, y1, y2 = (*sorted((x1 / k, x2 / k)), *sorted((y1 / k, y2 / k)))
    x1, y1, x2, y2 = (round(min(1.0, max(0.0, t)), 4) for t in (x1, y1, x2, y2))
    return [x1, y1, x2, y2] if x2 - x1 >= 0.003 and y2 - y1 >= 0.003 else None


def parse_json(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError(f"no JSON in reply: {(text or '')[:150]!r}")
    return json.loads(m.group(0))


def verdict(issues, score, known=True):
    """Listed issues win. A low score without a stated reason is still a defect (never hidden).
    OK needs a high score AND a fully assessable item (known); otherwise UNSURE."""
    if not issues and score is not None and score <= LOW:
        issues.append("low quality score")
    return "DEFECT" if issues else "OK" if known and score is not None and score > HIGH else "UNSURE"


def _px(it, w, h):
    f = lambda b: b and [round(b[0] * w), round(b[1] * h), round(b[2] * w), round(b[3] * h)]
    it["bbox"] = f(it["bbox"])
    for m in it["marks"]:
        m["bbox"] = f(m["bbox"])


class Inspector:
    """Pipeline interface (see pipelines/__init__.py). Subclasses set name, noun, prompt and parse."""
    name = noun = prompt = ""
    default_fps = 1.0
    parse = staticmethod(lambda text: {"items": []})

    @staticmethod
    def add_args(ap):
        add_llm_args(ap)
        ap.set_defaults(max_side=1024)            # pores / scratches / pills need more pixels than the 768 PPE default
        return ap

    def __init__(self, a):
        self.vlm = LLMBackend(model=a.model, max_side=a.max_side, prompt=self.prompt, parse_fn=self.parse, max_tokens=1500)

    def prepare(self):
        self.vlm.prepare()

    def infer(self, frame):
        res = self.vlm.infer(frame)
        h, w = frame.shape[:2]
        for it in res["items"]:
            _px(it, w, h)
        return res

    infer_image = infer

    def annotate(self, frame, res, info=""):
        return annotate(frame, res, info, self.noun)

    def log_records(self, res):
        return [res] if res and res["items"] else []

    def batch_record(self, res):
        return res

    def summary(self, res):
        bad = sum(i["status"] == "DEFECT" for i in res["items"])
        return f"{len(res['items'])} {self.noun}(s), {bad} with issues"
