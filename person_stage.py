"""Person stage: crops or gates frames based on RF-DETR detections before VLM PPE inference."""

from typing import List, Optional, Sequence, Tuple
import numpy as np

from backend import COMPONENTS, PPEBackend


def crop_person(
    frame: np.ndarray,
    bbox: Sequence[int],
    pad: float = 0.15,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Crop person from frame with fractional padding (pad * w/h) clamped to frame boundaries.

    Pure function: does not mutate input frame.
    Returns:
        (crop_image, (clamped_x1, clamped_y1, clamped_x2, clamped_y2))
    """
    x1, y1, x2, y2 = bbox
    bw = max(0, x2 - x1)
    bh = max(0, y2 - y1)
    pad_w = int(round(bw * pad))
    pad_h = int(round(bh * pad))

    h, w = frame.shape[:2]
    cx1 = max(0, min(w, int(round(x1 - pad_w))))
    cy1 = max(0, min(h, int(round(y1 - pad_h))))
    cx2 = max(0, min(w, int(round(x2 + pad_w))))
    cy2 = max(0, min(h, int(round(y2 + pad_h))))

    # Guarantee at least 1 pixel if frame has dimensions
    if cx2 <= cx1:
        cx1 = max(0, min(w - 1, cx1))
        cx2 = min(w, cx1 + 1)
    if cy2 <= cy1:
        cy1 = max(0, min(h - 1, cy1))
        cy2 = min(h, cy1 + 1)

    crop = frame[cy1:cy2, cx1:cx2].copy()
    return crop, (cx1, cy1, cx2, cy2)


def pick_largest(detections: Optional[Sequence]) -> Optional[object]:
    """Pick the detection with the largest bounding box area, or None if detections is empty."""
    if not detections:
        return None
    return max(
        detections,
        key=lambda d: max(0, d.bbox[2] - d.bbox[0]) * max(0, d.bbox[3] - d.bbox[1]),
    )


class PersonCropBackend(PPEBackend):
    """Wraps an inner PPE backend with RF-DETR person detection (crop, gate, or pass-through)."""

    def __init__(self, inner: PPEBackend, detector, mode: str = "crop", pad: float = 0.15):
        if mode not in {"crop", "gate"}:
            raise ValueError(f"Unknown person_mode '{mode}'; expected 'crop' or 'gate'")
        self.inner = inner
        self.detector = detector
        self.mode = mode
        self.pad = pad
        self._loaded = False

    def prepare(self) -> None:
        """Run engine/model prepare without initializing CUDA context in this thread."""
        if hasattr(self.detector, "prepare"):
            self.detector.prepare()
        if hasattr(self.inner, "prepare"):
            self.inner.prepare()

    def infer(self, frame: np.ndarray) -> dict:
        """Execute inference. Lazy load detector in the calling thread (binds pycuda context)."""
        if not self._loaded:
            if hasattr(self.detector, "load"):
                self.detector.load()
            self._loaded = True

        detections = self.detector.detect(frame)
        largest = pick_largest(detections)
        if largest is None:
            return {
                "person_found": False,
                "scores": {k: 0.0 for k in COMPONENTS},
            }

        if self.mode == "crop":
            crop, _ = crop_person(frame, largest.bbox, pad=self.pad)
            res = self.inner.infer(crop)
        elif self.mode == "gate":
            res = self.inner.infer(frame)
        else:
            raise ValueError(f"Unsupported mode: {self.mode}")

        out = dict(res)
        out["bbox"] = [int(v) for v in largest.bbox]
        out["person_conf"] = float(largest.confidence)
        return out

