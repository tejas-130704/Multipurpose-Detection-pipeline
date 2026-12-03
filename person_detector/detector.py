"""Public component: prepares the model on demand and detects people in BGR frames."""

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from ._util import is_ready
from .config import Config
from .engine_builder import build_engine
from .onnx_export import ensure_onnx
from .processing import PersonDetection, as_bgr, decode_persons, preprocess
from .runtime import TRTRuntime
from .weights import ensure_weights

logger = logging.getLogger(__name__)


class PersonDetector:
    """
        with PersonDetector() as det:
            for p in det.detect(bgr_frame):
                x1, y1, x2, y2 = p.bbox
    """

    def __init__(self, config: Optional[Config] = None):
        self.cfg = config or Config()
        self._runtime: Optional[TRTRuntime] = None

    def prepare(self) -> Path:
        """Make sure weights -> ONNX -> engine exist, building only what is missing."""
        if not is_ready(self.cfg.engine_path):
            onnx = ensure_onnx(self.cfg, ensure_weights(self.cfg))
            build_engine(self.cfg, onnx)
        return self.cfg.engine_path

    def load(self) -> "PersonDetector":
        if self._runtime is not None:
            return self
        engine = self.prepare()
        try:
            self._runtime = TRTRuntime(engine)
        except RuntimeError as e:
            # Engines are tied to the TensorRT version + GPU (e.g. after a JetPack upgrade).
            logger.warning(f"Cached engine unusable ({e}); rebuilding from ONNX.")
            engine.unlink(missing_ok=True)
            self._runtime = TRTRuntime(self.prepare())
        for _ in range(self.cfg.warmup):
            self.detect(np.zeros((480, 640, 3), np.uint8))
        logger.info("PersonDetector ready.")
        return self

    def detect(self, frame: np.ndarray) -> List[PersonDetection]:
        """Detect people in one BGR uint8 frame; returns [] if none."""
        if self._runtime is None:
            raise RuntimeError("Detector not loaded. Call load() or use it as a context manager.")
        bgr = as_bgr(frame)
        height, width = bgr.shape[:2]
        outputs = self._runtime.infer(preprocess(bgr, *self._runtime.input_hw))
        return decode_persons(outputs, width, height, self.cfg.person_class_id, self.cfg.confidence)

    def close(self) -> None:
        if self._runtime is not None:
            self._runtime.close()
            self._runtime = None

    def __enter__(self) -> "PersonDetector":
        return self.load()

    def __exit__(self, *exc) -> None:
        self.close()


_shared: Optional[PersonDetector] = None


def detect_person_bboxes(frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """One-liner: [(x1, y1, x2, y2), ...] using a lazily created shared detector."""
    global _shared
    if _shared is None:
        _shared = PersonDetector().load()
    return [d.bbox for d in _shared.detect(frame)]
