"""Bottle OCR flow: RF-DETR mask decoding -> segmentation/bbox crop choice -> OCRReader -> pipeline wiring.
All offline: the TensorRT OCR engines are replaced by a fake pipeline."""
import ctypes
import sys
import types
from types import SimpleNamespace as D
from unittest.mock import MagicMock

import numpy as np
import pytest

from person_detector.processing import PersonDetection, decode_persons
from pipelines.bottle import BottlePipeline
from pipelines.bottle import readers
from pipelines.bottle.annotate import annotate, rows_for
from pipelines.bottle.inspection import parse_inspection
from pipelines.bottle.readers import BG_FILL, OCRReader, ocr_crop
from pipelines.bottle.tracker import IoUTracker
from tests.conftest import make_outputs

BOTTLE = 44
LABEL_OK = {"cap": {"present": True, "score": .9}, "bottle_type": "TRANSPARENT",
            "label": {"confidence": .9, "condition_score": .9}, "deformation": {"score": .9}, "scratches": {"score": .9}}


# ------------------------------------------------------------------ RF-DETR mask decoding
def seg_outputs(mask_logits):
    out = make_outputs(others=[(0.5, 0.5, 0.5, 0.5, 0.9, BOTTLE)])         # box (100,100)-(300,300) on 400x400
    out["masks"] = np.full((1, 300, 100, 100), -8.0, np.float32)
    out["masks"][0, 0] = mask_logits
    return out


def test_decode_without_mask_head_gives_no_mask():
    res = decode_persons(make_outputs(others=[(0.5, 0.5, 0.5, 0.5, 0.9, BOTTLE)]), 400, 400, BOTTLE, 0.45)
    assert len(res) == 1 and res[0].mask is None


def test_decode_mask_is_box_sized_and_aligned():
    logits = np.full((100, 100), -8.0, np.float32)
    logits[25:75, 40:60] = 8.0                       # mask px -> frame px x4: x 160..240, y 100..300
    (d,) = decode_persons(seg_outputs(logits), 400, 400, BOTTLE, 0.45)
    assert d.bbox == (100, 100, 300, 300) and d.mask.shape == (200, 200) and d.mask.dtype == np.uint8
    ys, xs = np.nonzero(d.mask)
    assert abs(xs.min() + 100 - 160) <= 2 and abs(xs.max() + 100 - 239) <= 2    # alignment within ~half a mask cell
    assert ys.min() == 0 and ys.max() == 199                                    # spans the full box height
    assert d.mask[100, 100] == 1 and d.mask[100, 5] == 0


def test_decode_finds_unnamed_mask_output():
    out = seg_outputs(np.full((100, 100), 5.0, np.float32))
    out = {"a": out["dets"], "b": out["labels"], "c": out["masks"]}
    out["dets"], out["labels"] = out.pop("a"), out.pop("b")                     # names for boxes/labels, mask unnamed
    out["seg"] = out.pop("c")
    assert decode_persons(out, 400, 400, BOTTLE, 0.45)[0].mask.all()


# ------------------------------------------------------------------ crop choice (segmentation vs bbox)
def frame_and_mask():
    frame = np.full((400, 400, 3), 50, np.uint8)
    mask = np.zeros((200, 200), np.uint8)
    mask[:, 50:150] = 1                               # bottle = middle half of the box
    return frame, mask


def test_ocr_crop_uses_segmentation_and_blanks_background():
    frame, mask = frame_and_mask()
    crop, src = ocr_crop(frame, (100, 100, 300, 300), mask, pad=0.1)
    assert src == "segmentation" and crop.shape == (240, 240, 3)
    assert (crop[120, 120] == 50).all()                                  # inside the bottle: original pixels
    assert (crop[120, 25] == BG_FILL).all() and (crop[2, 2] == BG_FILL).all()   # outside: blanked, incl. the padding
    assert frame[150, 120].tolist() == [50, 50, 50]                      # input frame untouched


def test_ocr_crop_falls_back_to_bbox():
    frame, mask = frame_and_mask()
    plain, _ = ocr_crop(frame, (100, 100, 300, 300), None, pad=0.1)
    for bad in (None, np.zeros((200, 200), np.uint8), np.ones((10, 10), np.uint8)):   # no seg / empty / wrong size
        crop, src = ocr_crop(frame, (100, 100, 300, 300), bad, pad=0.1)
        assert src == "bbox" and np.array_equal(crop, plain)
    tiny = np.zeros((200, 200), np.uint8); tiny[:5, :5] = 1                   # < 5 % of the box
    assert ocr_crop(frame, (100, 100, 300, 300), tiny)[1] == "bbox"


def test_ocr_crop_box_touching_frame_edge():
    frame, mask = frame_and_mask()
    crop, src = ocr_crop(frame, (0, 0, 200, 200), mask, pad=0.1)              # padding is clamped at the frame edge
    assert src == "segmentation" and crop.shape == (220, 220, 3)


# ------------------------------------------------------------------ OCRReader
class FakeOCRPipeline:
    instances, seen = [], []

    def __init__(self, models_dir, tier, drop_score=0.5):
        self.args, self.timing = (models_dir, tier, drop_score), {"det_ms": 3.0, "rec_ms": 4.5, "boxes": 2}
        self.lines = [{"box": [[0, 0]] * 4, "text": "ACME", "score": 0.9}, {"box": [[0, 9]] * 4, "text": "500 ml", "score": 0.7}]
        FakeOCRPipeline.instances.append(self)

    def __call__(self, img):
        FakeOCRPipeline.seen.append(img)
        return self.lines


@pytest.fixture
def fake_ocr(monkeypatch):
    FakeOCRPipeline.instances, FakeOCRPipeline.seen = [], []
    monkeypatch.setattr(readers, "_ocr_module", lambda: types.SimpleNamespace(OCRPipeline=FakeOCRPipeline))
    return FakeOCRPipeline


def test_reader_returns_text_and_crop_source(fake_ocr, tmp_path):
    frame, mask = frame_and_mask()
    r = OCRReader(models_dir=tmp_path, tier="tiny", drop_score=0.4)
    seg = r.run(frame, (100, 100, 300, 300), mask)
    assert seg["status"] == "OK" and seg["crop"] == "segmentation" and seg["text"] == "ACME\n500 ml"
    assert seg["lines"][1]["text"] == "500 ml" and seg["lines"][1]["score"] == 0.7 and len(seg["lines"][1]["box"]) == 4 
    assert r.run(frame, (100, 100, 300, 300))["crop"] == "bbox"                # detection-only model
    assert len(fake_ocr.instances) == 1                                         # engines loaded once, lazily
    assert fake_ocr.instances[0].args == (str(tmp_path), "tiny", 0.4)
    assert (fake_ocr.seen[0][120, 25] == BG_FILL).all()                         # OCR really got the segmentation crop


def test_reader_no_text_and_errors_never_raise(fake_ocr, monkeypatch):
    frame, _ = frame_and_mask()
    r = OCRReader()
    r._pipe = FakeOCRPipeline("m", "small"); r._pipe.lines = []
    out = r.run(frame, (100, 100, 300, 300))
    assert out["status"] == "NO_TEXT" and out["text"] == "" and out["avg_score"] is None
    monkeypatch.setattr(r._pipe, "lines", None)                                  # makes the fake raise inside _read
    assert r.run(frame, (100, 100, 300, 300))["status"] == "ERROR"


def test_reader_disabled_is_bypassed_and_prepare_is_noop():
    r = OCRReader(enabled=False)
    assert r.run(np.zeros((9, 9, 3), np.uint8), (0, 0, 9, 9)) == {"status": "BYPASSED"}
    r.prepare()


def test_prepare_checks_models(tmp_path):
    r = OCRReader(models_dir=tmp_path, tier="small")
    with pytest.raises(SystemExit, match="1_download_models.sh small"):
        r.prepare()
    for rel in ("det/det.engine", "rec/rec.engine", "rec/inference.yml"):
        (tmp_path / "small" / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "small" / rel).write_bytes(b"x")
    r.prepare()


def test_real_ocr_module_loads_by_path(monkeypatch):
    """OCR/3_ocr_pipeline.py starts with a digit; check the by-path loader finds it (CUDA / TensorRT stubbed)."""
    monkeypatch.setattr(ctypes, "CDLL", lambda *a, **k: MagicMock())
    monkeypatch.setitem(sys.modules, "tensorrt", types.ModuleType("tensorrt"))
    monkeypatch.setattr(readers, "_OCR_MOD", None)
    mod = readers._ocr_module()
    assert hasattr(mod, "OCRPipeline") and readers._ocr_module() is mod


# ------------------------------------------------------------------ pipeline wiring
def make_pipe(monkeypatch, **flags):
    a = D(model="m", max_side=768, det_conf=0.45, crop_pad=0.1, min_track_frames=1, no_ocr=False, ocr_tier="small",
          ocr_drop_score=0.5, **flags)
    p = BottlePipeline(a)
    monkeypatch.setattr(p.vlm, "infer", lambda crop: parse_inspection(__import__("json").dumps(LABEL_OK)))
    return p


def test_inspect_hands_mask_to_ocr(monkeypatch, fake_ocr):
    frame, mask = frame_and_mask()
    p = make_pipe(monkeypatch)
    ins = p._inspect(frame, (100, 100, 300, 300), mask)
    assert ins["ocr"]["crop"] == "segmentation" and ins["ocr"]["text"] == "ACME\n500 ml"
    assert p._inspect(frame, (100, 100, 300, 300))["ocr"]["crop"] == "bbox"


def test_inspect_skips_ocr_when_label_not_visible_or_disabled(monkeypatch, fake_ocr):
    frame, mask = frame_and_mask()
    p = make_pipe(monkeypatch)
    hidden = dict(LABEL_OK, label={"confidence": .5, "condition_score": .5})
    monkeypatch.setattr(p.vlm, "infer", lambda crop: parse_inspection(__import__("json").dumps(hidden)))
    assert p._inspect(frame, (100, 100, 300, 300), mask)["ocr"] is None
    off = BottlePipeline(D(model="m", max_side=768, det_conf=.45, crop_pad=.1, min_track_frames=1, no_ocr=True))
    monkeypatch.setattr(off.vlm, "infer", lambda crop: parse_inspection(__import__("json").dumps(LABEL_OK)))
    assert off._inspect(frame, (100, 100, 300, 300), mask)["ocr"] == {"status": "BYPASSED"}


def test_infer_image_passes_detector_mask(monkeypatch, fake_ocr):
    frame, mask = frame_and_mask()
    p = make_pipe(monkeypatch)
    monkeypatch.setattr(p, "_load", lambda: None)
    monkeypatch.setattr(p.det, "detect", lambda img: [PersonDetection((100, 100, 300, 300), 0.9, mask)])
    (b,) = p.infer_image(frame)["bottles"]
    assert b["inspection"]["ocr"]["crop"] == "segmentation"


def test_tracker_carries_latest_mask():
    m1, m2 = np.ones((10, 10), np.uint8), np.zeros((10, 10), np.uint8)
    tr = IoUTracker()
    (t,) = tr.update([D(bbox=(0, 0, 10, 10), confidence=.9, mask=m1)])
    assert t.mask is m1
    (t,) = tr.update([D(bbox=(1, 0, 11, 10), confidence=.9, mask=m2)])
    assert t.mask is m2
    (t,) = tr.update([D(bbox=(1, 0, 11, 10), confidence=.9)])                    # detection without a mask field
    assert t.mask is None


def test_overlay_shows_ocr_row(monkeypatch, fake_ocr):
    frame, mask = frame_and_mask()
    ins = make_pipe(monkeypatch)._inspect(frame, (100, 100, 300, 300), mask)
    rows = [x for x, _ in rows_for(ins)]
    assert rows[-3:] == ["OCR:", "  ACME", "  500 ml"]                          # one row per OCR line, under its bottle
    ins["ocr"] = {"status": "OK", "lines": [{"text": "x" * 70}] * 5, "text": ""}
    long = [x for x, _ in rows_for(ins)]
    assert all(len(x) <= 30 for x in long) and long[-1] == "  ..."              # wrapped, capped at OCR_ROWS
    ins["ocr"] = {"status": "NO_TEXT", "text": ""}
    assert ("OCR: no text found", (0, 130, 255)) in rows_for(ins)
    ins["ocr"] = {"status": "OK", "lines": [{"text": "ACME"}], "text": "ACME"}
    ins["ocr"] = {"status": "BYPASSED"}
    assert not any(t.startswith("OCR") for t, _ in rows_for(ins))
    ins["ocr"] = {"status": "OK", "lines": [{"text": "日本語 ÄÖ"}], "text": "日本語 ÄÖ"}
    assert "OCR:" in [x for x, _ in rows_for(ins)]                  # non-ASCII must not crash cv2.putText
    res = {"bottles": [{"id": 1, "bbox": [100, 100, 300, 300], "conf": .9, "state": "done", "inspection": ins}]}
    assert annotate(frame, res).shape[0] >= 400
