"""OCR and barcode stages of the bottle pipeline.

OCR flow: RF-DETR finds the bottle -> crop for the label reader -> PP-OCRv6 (TensorRT, OCR/3_ocr_pipeline.py).
  * RF-DETR produced a usable segmentation mask   -> segmentation crop (everything outside the bottle blanked)
  * otherwise (detection-only model / empty mask) -> plain bounding-box crop
The result says which one was used ("crop": "segmentation" | "bbox").

Barcode stays BYPASSED: implement BarcodeReader._read() and set enabled = True."""
import importlib.util, logging, os, threading
from pathlib import Path
import cv2
import numpy as np
from person_stage import crop_person

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
MIN_MASK_FILL = 0.05    # a mask covering < 5 % of its box counts as "RF-DETR did not segment this one"
MASK_GROW = 0.03        # RF-DETR masks are coarse: grow by 3 % of the box so label text at the edge is not clipped
BG_FILL = 255           # colour behind the masked bottle
_OCR_MOD = None


def _ocr_module():
    """OCR/3_ocr_pipeline.py cannot be imported by name (starts with a digit), so load it by path."""
    global _OCR_MOD
    if _OCR_MOD is None:
        spec = importlib.util.spec_from_file_location("ocr_pipeline", ROOT / "OCR" / "3_ocr_pipeline.py")
        _OCR_MOD = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_OCR_MOD)
    return _OCR_MOD


def ocr_crop(frame, bbox, mask=None, pad=0.10):
    """Crop that goes to OCR -> (image, "segmentation" | "bbox").
    mask: RF-DETR mask of the bbox region (uint8, (y2 - y1, x2 - x1)) or None if the model has no segmentation head."""
    crop, (cx1, cy1, _, _) = crop_person(frame, bbox, pad=pad)
    if mask is None:
        return crop, "bbox"
    x1, y1, x2, y2 = (int(v) for v in bbox)
    mh, mw = mask.shape[:2]
    ox, oy = x1 - cx1, y1 - cy1                                  # where the bbox sits inside the padded crop
    if (mh, mw) != (y2 - y1, x2 - x1) or ox < 0 or oy < 0 or oy + mh > crop.shape[0] or ox + mw > crop.shape[1] \
            or mask.mean() < MIN_MASK_FILL:
        return crop, "bbox"
    k = max(3, int(MASK_GROW * max(mh, mw)) | 1)
    keep = np.zeros(crop.shape[:2], bool)
    keep[oy:oy + mh, ox:ox + mw] = cv2.dilate(mask, np.ones((k, k), np.uint8)) > 0
    out = np.full_like(crop, BG_FILL)
    out[keep] = crop[keep]
    return out, "segmentation"


class Reader:
    enabled = False

    def run(self, crop):
        return self._read(crop) if self.enabled else {"status": "BYPASSED"}

    def _read(self, crop):
        raise NotImplementedError


class OCRReader(Reader):
    """Label text with PP-OCRv6 det + rec on TensorRT. Needs the engines from OCR/1_download_models.sh and
    OCR/2_build_engines.py (models/<tier>/{det,rec}/...; override the folder with $OCR_MODELS_DIR).
    Engines load on first use, on the calling thread; calls are serialised by a lock."""

    def __init__(self, enabled=True, models_dir=None, tier="small", drop_score=0.5):
        self.enabled, self.tier, self.drop_score = enabled, tier, drop_score
        self.models_dir = Path(models_dir or os.environ.get("OCR_MODELS_DIR") or ROOT / "models")
        self._pipe, self._lock = None, threading.Lock()

    def prepare(self):
        """Fail fast (no CUDA touched) if the models were not built."""
        if not self.enabled:
            return
        base = self.models_dir / self.tier
        need = [base / "det" / "det.engine", base / "rec" / "rec.engine", base / "rec" / "inference.yml"]
        miss = [str(p) for p in need if not p.is_file()]
        if miss:
            raise SystemExit("OCR models missing:\n  " + "\n  ".join(miss) +
                             f"\nBuild them from the repo root:\n  bash OCR/1_download_models.sh {self.tier}"
                             f"\n  python3 OCR/2_build_engines.py {self.tier}\n(or run with --no-ocr)")

    def run(self, frame, bbox, mask=None, pad=0.10):
        """Unlike Reader.run this takes the frame + detection: the crop (segmentation or bbox) is chosen here.
        Never raises: an OCR failure must not throw away the VLM inspection that was already done."""
        if not self.enabled:
            return {"status": "BYPASSED"}
        try:
            crop, source = ocr_crop(frame, bbox, mask, pad)
            res = self._read(crop)
            ox, oy = crop_person(frame, bbox, pad=pad)[1][:2]            # crop origin inside the frame
            for ln in res.get("lines", []):                              # text boxes: crop coords -> frame coords
                ln["box"] = [[round(x + ox), round(y + oy)] for x, y in ln["box"]]
            return {**res, "crop": source}
        except Exception as e:
            log.warning("OCR failed: %s", e)
            return {"status": "ERROR", "error": str(e)[:80]}

    def _read(self, crop):
        with self._lock:
            if self._pipe is None:
                self._pipe = _ocr_module().OCRPipeline(str(self.models_dir), self.tier, drop_score=self.drop_score,
                                       debug_dir=os.environ.get("OCR_DEBUG_DIR") or "output/ocr_debug")
            lines, t = self._pipe(crop), dict(self._pipe.timing)
        scores = [ln["score"] for ln in lines]
        return {"status": "OK" if lines else "NO_TEXT",
                "text": "\n".join(ln["text"] for ln in lines),
                "lines": [{"text": ln["text"], "score": ln["score"], "box": ln["box"]} for ln in lines],
                "avg_score": round(sum(scores) / len(scores), 4) if scores else None,
                "ms": round(t.get("det_ms", 0.0) + t.get("rec_ms", 0.0), 1)}


class BarcodeReader(Reader):
    """Future: decode the barcode on the bottle."""
