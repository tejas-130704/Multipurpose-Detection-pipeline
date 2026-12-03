"""One long-lived GPU thread. pycuda.autoinit binds the CUDA context to the first thread that imports it,
so every TensorRT call (load + detect) must run here, never in per-session threads."""
import concurrent.futures as cf, threading

_pool = cf.ThreadPoolExecutor(1, thread_name_prefix="gpu")
_det, ready, error = None, threading.Event(), ""


def run(fn, *a, **k):
    return _pool.submit(fn, *a, **k)


def _ensure_detect_classes(cls):
    """Works even if existing_changes.patch was not applied (or another person_detector copy is imported)."""
    if hasattr(cls, "detect_classes"):
        return
    from collections import namedtuple
    from person_detector.processing import as_bgr, decode_persons, preprocess
    Det = namedtuple("Detection", "bbox confidence class_id mask", defaults=(None,))

    def detect_classes(self, frame, class_ids, threshold=None):
        bgr = as_bgr(frame); h, w = bgr.shape[:2]
        out = self._runtime.infer(preprocess(bgr, *self._runtime.input_hw))
        thr = self.cfg.confidence if threshold is None else threshold
        res = [Det(d.bbox, d.confidence, c, getattr(d, "mask", None)) for c in class_ids for d in decode_persons(out, w, h, c, thr)]
        return sorted(res, key=lambda d: -d.confidence)
    cls.detect_classes = detect_classes


def shared():
    """Shared RF-DETR (GPU thread only). Loaded once; each caller decodes its own classes/threshold."""
    global _det
    if _det is None:
        from person_detector import Config, PersonDetector
        _ensure_detect_classes(PersonDetector)
        _det = PersonDetector(Config(confidence=0.3, workspace_gb=1)).load()
    return _det


def warm():
    global error
    try:
        shared(); ready.set()
    except Exception as e:                      # surfaced by /api/health
        error = str(e)[:200]


def start_warmup():
    run(warm)


class ClassDet:
    """Drop-in for PersonDetector inside existing pipelines (prepare/load/detect), backed by the shared engine."""
    def __init__(self, ids, conf):
        self.ids, self.conf = set(ids), conf

    def prepare(self): pass

    def load(self): shared()

    def detect(self, frame):
        return shared().detect_classes(frame, self.ids, self.conf)