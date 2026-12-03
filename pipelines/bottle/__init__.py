"""Pipeline 2: bottle quality inspection. RF-DETR (COCO 'bottle') -> IoU tracking -> the VLM (Gemma) once per track
-> PP-OCRv6 label OCR when the VLM sees a readable label (segmentation crop if RF-DETR segments, else bbox crop).
Detection + tracking run on every call; the VLM and OCR run in a side pool so they never stall tracking."""
import concurrent.futures as cf, time
from backend import LLMBackend, add_llm_args
from person_detector import Config, PersonDetector
from person_stage import crop_person
from .annotate import annotate
from .inspection import issues, parse_inspection
from .prompt import PROMPT
from .readers import BarcodeReader, OCRReader
from .tracker import IoUTracker

BOTTLE_CLASS_ID = 44        # COCO id of "bottle"
RETRY_S = 10                # wait before re-sending a failed (429 / timeout) track


def _clipped(b, w, h, m=2):
    return b[0] <= m or b[1] <= m or b[2] >= w - m or b[3] >= h - m


class BottlePipeline:
    name, default_fps = "bottle", 10.0

    @staticmethod
    def add_args(ap):
        add_llm_args(ap)
        ap.add_argument("--det-conf", type=float, default=0.45, help="bottle detector threshold")
        ap.add_argument("--crop-pad", type=float, default=0.10, help="padding around the bottle crop")
        ap.add_argument("--min-track-frames", type=int, default=3, help="frames a bottle must be tracked before inspection")
        ap.add_argument("--no-ocr", action="store_true", help="skip label OCR (needs OCR/ models + engines otherwise)")
        ap.add_argument("--ocr-tier", default="small", choices=["tiny", "small", "medium"], help="PP-OCRv6 model size")
        ap.add_argument("--ocr-drop-score", type=float, default=0.5, help="min OCR recognition confidence")
        return ap

    def __init__(self, a):
        self.vlm = LLMBackend(model=a.model, max_side=a.max_side, prompt=PROMPT, parse_fn=parse_inspection)
        self.det = PersonDetector(Config(confidence=a.det_conf, workspace_gb=1, person_class_id=BOTTLE_CLASS_ID))
        self.pad, self.min_hits = a.crop_pad, a.min_track_frames
        self.ocr = OCRReader(enabled=not getattr(a, "no_ocr", False), tier=getattr(a, "ocr_tier", "small"),
                             drop_score=getattr(a, "ocr_drop_score", 0.5))
        self.barcode = BarcodeReader()                               # bypassed for now
        self.pool = cf.ThreadPoolExecutor(max_workers=2)
        self.tracker, self.jobs, self.retry, self.logged, self._loaded = IoUTracker(), {}, {}, set(), False

    def prepare(self):
        self.det.prepare()
        self.ocr.prepare()

    def _load(self):                       # bind the CUDA context to the calling (worker) thread
        if not self._loaded:
            self.det.load()
            self._loaded = True

    def _inspect(self, frame, bbox, mask=None):
        crop, _ = crop_person(frame, bbox, pad=self.pad)
        ins = self.vlm.infer(crop)
        ins["issues"] = issues(ins)
        ins["ocr"] = self.ocr.run(frame, bbox, mask, self.pad) if ins["label"]["ocr_required"] else None
        ins["barcode"] = self.barcode.run(crop)
        return ins

    def infer(self, frame):
        self._load()
        h, w = frame.shape[:2]
        now, bottles = time.time(), []
        for t in self.tracker.update(self.det.detect(frame)):
            f = self.jobs.get(t.id)
            if t.hits >= self.min_hits and not _clipped(t.bbox, w, h) and \
                    (f is None or (f.done() and f.exception() and now >= self.retry[t.id])):
                f = self.jobs[t.id] = self.pool.submit(self._inspect, frame, t.bbox, t.mask)
                self.retry[t.id] = now + RETRY_S
            b = {"id": t.id, "bbox": list(t.bbox), "conf": round(t.conf, 3), "state": "pending", "inspection": None}
            if f and f.done():
                if f.exception():
                    b.update(state="error", error=str(f.exception())[:80])
                else:
                    b.update(state="done", inspection=f.result())
            bottles.append(b)
        return {"bottles": bottles}

    def infer_image(self, img):
        """Single independent image: inspect every detected bottle synchronously (no tracking)."""
        self._load()
        return {"bottles": [{"id": i, "bbox": list(d.bbox), "conf": round(d.confidence, 3), "state": "done",
                             "inspection": self._inspect(img, d.bbox, d.mask)}
                            for i, d in enumerate(self.det.detect(img), 1)]}

    def log_records(self, res):
        recs = [{"id": b["id"], "bbox": b["bbox"], **b["inspection"]}
                for b in res["bottles"] if b["inspection"] and b["id"] not in self.logged]
        self.logged.update(r["id"] for r in recs)
        return recs

    def batch_record(self, res):
        return res

    def summary(self, res):
        bad = sum(bool(b["inspection"]["issues"]) for b in res["bottles"])
        return f"{len(res['bottles'])} bottle(s), {bad} with issues"

    def annotate(self, frame, res, info=""):
        return annotate(frame, res, info)
