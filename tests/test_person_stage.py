"""Tests for person_stage and backend wiring (pure CPU / faked components)."""

import concurrent.futures as cf
import subprocess
import sys
import threading
from typing import NamedTuple, Tuple

import numpy as np
import pytest

from backend import COMPONENTS, PPEBackend, add_backend_args, build_backend
from person_stage import PersonCropBackend, crop_person, pick_largest


class SimpleDetection(NamedTuple):
    bbox: Tuple[int, int, int, int]
    confidence: float


class FakeInnerBackend(PPEBackend):
    def __init__(self, response=None):
        self.infer_calls = []
        self.prepare_called = False
        self.response = response or {
            "person_found": True,
            "scores": {k: 0.85 for k in COMPONENTS},
        }

    def prepare(self):
        self.prepare_called = True

    def infer(self, frame):
        self.infer_calls.append(frame)
        return dict(self.response)


class FakeDetector:
    def __init__(self, detections=None):
        self.detections = list(detections) if detections is not None else []
        self.load_threads = []
        self.load_count = 0
        self.prepare_count = 0
        self.detect_calls = []

    def prepare(self):
        self.prepare_count += 1

    def load(self):
        self.load_count += 1
        self.load_threads.append(threading.get_ident())
        return self

    def detect(self, frame):
        self.detect_calls.append(frame)
        return self.detections


def test_crop_person_and_pick_largest():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    # 1. Interior padding
    # Box: 20x20 -> pad=0.15 -> pad_w = round(3.0) = 3, pad_h = 3
    # Result: (17, 17, 43, 43)
    crop, clamped = crop_person(frame, (20, 20, 40, 40), pad=0.15)
    assert clamped == (17, 17, 43, 43)
    assert crop.shape == (26, 26, 3)

    # 2. Clamping at frame boundaries (top-left)
    crop, clamped = crop_person(frame, (2, 2, 20, 20), pad=0.2)
    # bw = 18, pad_w = round(3.6) = 4 -> x1 - 4 = -2 -> clamped to 0
    assert clamped[0] == 0
    assert clamped[1] == 0
    assert crop.shape[0] == clamped[3] - clamped[1]
    assert crop.shape[1] == clamped[2] - clamped[0]

    # 3. Clamping at frame boundaries (bottom-right)
    crop, clamped = crop_person(frame, (85, 85, 99, 99), pad=0.2)
    assert clamped[2] == 100
    assert clamped[3] == 100

    # 4. pick_largest chooses by area
    d_small = SimpleDetection(bbox=(10, 10, 20, 20), confidence=0.99)  # area 100
    d_large = SimpleDetection(bbox=(0, 0, 50, 50), confidence=0.40)    # area 2500
    d_mid = SimpleDetection(bbox=(10, 10, 30, 40), confidence=0.80)    # area 600

    assert pick_largest([d_small, d_large, d_mid]) == d_large
    assert pick_largest([]) is None
    assert pick_largest(None) is None


def test_no_person_found():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    inner = FakeInnerBackend()
    detector = FakeDetector(detections=[])

    backend = PersonCropBackend(inner=inner, detector=detector, mode="crop")
    res = backend.infer(frame)

    # Inner backend must NOT be called when nobody is found
    assert len(inner.infer_calls) == 0
    assert res["person_found"] is False
    assert res["scores"] == {k: 0.0 for k in COMPONENTS}


def test_crop_mode_and_gate_mode():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    detection = SimpleDetection(bbox=(20, 20, 40, 40), confidence=0.92)

    # Mode: crop
    inner_crop = FakeInnerBackend()
    detector_crop = FakeDetector(detections=[detection])
    backend_crop = PersonCropBackend(inner=inner_crop, detector=detector_crop, mode="crop", pad=0.15)

    res_crop = backend_crop.infer(frame)
    assert len(inner_crop.infer_calls) == 1
    # Crop size is 26x26
    assert inner_crop.infer_calls[0].shape == (26, 26, 3)
    assert res_crop["bbox"] == [20, 20, 40, 40]
    assert res_crop["person_conf"] == pytest.approx(0.92)
    assert res_crop["person_found"] is True

    # Mode: gate
    inner_gate = FakeInnerBackend()
    detector_gate = FakeDetector(detections=[detection])
    backend_gate = PersonCropBackend(inner=inner_gate, detector=detector_gate, mode="gate")

    res_gate = backend_gate.infer(frame)
    assert len(inner_gate.infer_calls) == 1
    # Full frame sent
    assert inner_gate.infer_calls[0].shape == (100, 100, 3)
    assert res_gate["bbox"] == [20, 20, 40, 40]
    assert res_gate["person_conf"] == pytest.approx(0.92)


def test_lazy_load_in_calling_thread():
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    detector = FakeDetector(detections=[SimpleDetection(bbox=(5, 5, 20, 20), confidence=0.9)])
    inner = FakeInnerBackend()
    backend = PersonCropBackend(inner=inner, detector=detector, mode="crop")

    assert detector.load_count == 0

    worker_thread_id = None

    def worker():
        nonlocal worker_thread_id
        worker_thread_id = threading.get_ident()
        # First call loads detector
        backend.infer(frame)
        # Second call does not reload
        backend.infer(frame)

    with cf.ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(worker)
        fut.result()

    assert detector.load_count == 1
    assert len(detector.load_threads) == 1
    assert detector.load_threads[0] == worker_thread_id


def test_backend_prepare_delegates():
    inner = FakeInnerBackend()
    detector = FakeDetector()
    backend = PersonCropBackend(inner=inner, detector=detector, mode="crop")

    backend.prepare()
    assert detector.prepare_count == 1
    assert inner.prepare_called is True


def test_annotate_with_and_without_bbox():
    from ppe_stream import annotate
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    # With bbox
    res_with_bbox = {
        "person_found": True,
        "bbox": [10, 10, 40, 40],
        "person_conf": 0.88,
        "scores": {k: 0.8 for k in COMPONENTS},
    }
    annotated = annotate(frame, res_with_bbox)
    assert annotated.shape == (100, 100, 3)

    # Without bbox
    res_no_bbox = {
        "person_found": True,
        "scores": {k: 0.8 for k in COMPONENTS},
    }
    annotated_no_bbox = annotate(frame, res_no_bbox)
    assert annotated_no_bbox.shape == (100, 100, 3)

    # Person not found
    res_none = {
        "person_found": False,
        "scores": {k: 0.0 for k in COMPONENTS},
    }
    annotated_none = annotate(frame, res_none)
    assert annotated_none.shape == (100, 100, 3)


def test_mode_off_does_not_import_person_detector():
    code = (
        "import sys, argparse\n"
        "from backend import add_backend_args, build_backend\n"
        "ap = argparse.ArgumentParser()\n"
        "add_backend_args(ap)\n"
        "args = ap.parse_args(['--person-mode', 'off'])\n"
        "backend = build_backend(args)\n"
        "assert 'person_detector' not in sys.modules, 'person_detector imported'\n"
        "assert 'pycuda' not in sys.modules, 'pycuda imported'\n"
        "assert 'tensorrt' not in sys.modules, 'tensorrt imported'\n"
        "print('SUCCESS')\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "SUCCESS" in result.stdout
