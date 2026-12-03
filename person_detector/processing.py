"""Stage 4b: frame pre-processing and output decoding (pure numpy / OpenCV, no GPU)."""

from typing import Dict, List, NamedTuple, Optional, Tuple

import cv2
import numpy as np

# RF-DETR's ONNX export has no built-in normalization; ImageNet stats must be applied.
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class PersonDetection(NamedTuple):
    """bbox is (x1, y1, x2, y2) in integer pixels of the input frame (top-left origin).
    mask is only set when the model has a segmentation head: uint8 (y2 - y1, x2 - x1), 1 = object pixel."""
    bbox: Tuple[int, int, int, int]
    confidence: float
    mask: Optional[np.ndarray] = None


def as_bgr(frame: np.ndarray) -> np.ndarray:
    """Validate a frame and return it as HxWx3 uint8 BGR (accepts gray and BGRA)."""
    if not isinstance(frame, np.ndarray) or frame.size == 0 or frame.dtype != np.uint8:
        raise ValueError("Frame must be a non-empty uint8 numpy array.")
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.ndim == 3 and frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    if frame.ndim == 3 and frame.shape[2] == 3:
        return frame
    raise ValueError(f"Unsupported frame shape {frame.shape}; expected HxW, HxWx3 or HxWx4.")


def preprocess(bgr: np.ndarray, height: int, width: int) -> np.ndarray:
    """BGR frame -> (1, 3, H, W) float32: plain resize (no letterbox), RGB, /255, ImageNet norm."""
    if bgr.shape[:2] != (height, width):
        bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.ascontiguousarray(((rgb - _MEAN) / _STD).transpose(2, 0, 1)[None])


def _box_mask(logits: np.ndarray, x1: int, y1: int, x2: int, y2: int, frame_w: int, frame_h: int) -> np.ndarray:
    """Mask logits (Hm, Wm) cover the whole frame (plain resize, like the image). Sample them straight onto the
    box region (bilinear, pixel-centre aligned) and threshold at 0 (= sigmoid 0.5)."""
    mh, mw = logits.shape
    sx, sy = mw / frame_w, mh / frame_h
    inv = np.array([[sx, 0, (x1 + 0.5) * sx - 0.5], [0, sy, (y1 + 0.5) * sy - 0.5]], np.float32)  # box px -> mask px
    region = cv2.warpAffine(logits.astype(np.float32), inv, (x2 - x1, y2 - y1),
                            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    return (region > 0).astype(np.uint8)


def decode_persons(outputs: Dict[str, np.ndarray], frame_w: int, frame_h: int,
                   class_id: int, threshold: float) -> List[PersonDetection]:
    """
    Turn raw model outputs into person boxes, sorted by confidence (highest first).
      "dets"   (1, Q, 4)  normalized [cx, cy, w, h]
      "labels" (1, Q, C)  class logits, independent sigmoid per class
      "masks"  (1, Q, Hm, Wm) optional, segmentation models only -> PersonDetection.mask (None without it)
    """
    if "dets" in outputs and "labels" in outputs:
        boxes, logits = outputs["dets"], outputs["labels"]
    elif len(outputs) == 2:  # fall back to matching by shape
        a, b = outputs.values()
        boxes, logits = (a, b) if a.shape[-1] == 4 else (b, a)
    else:
        raise RuntimeError(f"Unexpected model outputs {list(outputs)}; expected 'dets' and 'labels'.")

    boxes, logits = boxes[0].astype(np.float32), logits[0].astype(np.float32)
    if class_id >= logits.shape[-1]:
        raise RuntimeError(f"class_id={class_id} but the model has {logits.shape[-1]} classes.")

    masks = outputs.get("masks")
    if masks is None:  # unnamed export: a 4-D output with one map per query is the mask head
        masks = next((v for v in outputs.values() if v.ndim == 4 and v.shape[1] == boxes.shape[0]), None)

    scores = 1.0 / (1.0 + np.exp(-np.clip(logits[:, class_id], -50.0, 50.0)))
    keep = np.flatnonzero(scores >= threshold)

    results = []
    for q in keep[np.argsort(-scores[keep])]:
        cx, cy, w, h = boxes[q]
        x1 = int(round(max(0.0, (cx - w / 2) * frame_w)))
        y1 = int(round(max(0.0, (cy - h / 2) * frame_h)))
        x2 = int(round(min(float(frame_w), (cx + w / 2) * frame_w)))
        y2 = int(round(min(float(frame_h), (cy + h / 2) * frame_h)))
        if x2 > x1 and y2 > y1:  # drop degenerate / off-frame boxes
            mask = None if masks is None else _box_mask(masks[0, q], x1, y1, x2, y2, frame_w, frame_h)
            results.append(PersonDetection((x1, y1, x2, y2), float(scores[q]), mask))
    return results
