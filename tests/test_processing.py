import numpy as np
import pytest

from person_detector.processing import _MEAN, _STD, as_bgr, decode_persons, preprocess
from tests.conftest import make_outputs


def test_decode_filters_scales_sorts_and_clips():
    out = make_outputs(
        people=[(0.5, 0.5, 0.25, 0.5, 0.90, 1), (0.1, 0.5, 0.1, 0.2, 0.30, 1), (0.9, 0.5, 0.2, 0.4, 0.70, 1)],
        others=[(0.5, 0.5, 0.3, 0.3, 0.99, 44), (0.3, 0.3, 0.1, 0.1, 0.95, 3)],  # bottle, car
    )
    res = decode_persons(out, 640, 480, class_id=1, threshold=0.45)
    assert [r.bbox for r in res] == [(240, 120, 400, 360), (512, 144, 640, 336)]
    assert res[0].confidence == pytest.approx(0.90, abs=1e-4) and res[0].confidence > res[1].confidence
    assert all(isinstance(v, int) for v in res[0].bbox)


def test_decode_drops_degenerate_and_offframe_boxes():
    out = make_outputs([(0.5, 0.5, 0.0, 0.3, 0.9, 1), (1.5, 0.5, 0.1, 0.1, 0.9, 1), (0.5, 0.5, 0.2, 0.2, 0.9, 1)])
    assert len(decode_persons(out, 640, 480, 1, 0.45)) == 1
    assert decode_persons(make_outputs(), 640, 480, 1, 0.45) == []


def test_decode_matches_outputs_by_shape_when_names_differ():
    labels = np.full((1, 300, 91), -10.0, np.float32); labels[0, 0, 1] = 5
    dets = np.zeros((1, 300, 4), np.float32); dets[0, 0] = (0.5, 0.5, 0.5, 0.5)
    assert decode_persons({"a": labels, "b": dets}, 100, 100, 1, 0.45)[0].bbox == (25, 25, 75, 75)


def test_decode_rejects_bad_outputs():
    with pytest.raises(RuntimeError):
        decode_persons({"x": np.zeros((1, 1, 4))}, 10, 10, 1, 0.5)
    with pytest.raises(RuntimeError):
        decode_persons(make_outputs(), 10, 10, class_id=500, threshold=0.5)


def test_preprocess_applies_rgb_and_imagenet_norm():
    gray = preprocess(np.full((480, 640, 3), 127, np.uint8), 384, 384)
    assert gray.shape == (1, 3, 384, 384) and gray.dtype == np.float32
    np.testing.assert_allclose(gray[0, :, 5, 5], (127 / 255 - _MEAN) / _STD, atol=1e-5)
    blue_bgr = np.zeros((10, 10, 3), np.uint8); blue_bgr[..., 0] = 255
    np.testing.assert_allclose(preprocess(blue_bgr, 10, 10)[0, :, 0, 0], (np.array([0, 0, 1]) - _MEAN) / _STD, atol=1e-5)


def test_as_bgr_accepts_gray_and_bgra_rejects_garbage():
    assert as_bgr(np.zeros((5, 6), np.uint8)).shape == (5, 6, 3)
    assert as_bgr(np.zeros((5, 6, 4), np.uint8)).shape == (5, 6, 3)
    for bad in (None, np.zeros((0, 0, 3), np.uint8), np.zeros((5, 5, 3), np.float32), np.zeros((5, 5, 2), np.uint8)):
        with pytest.raises(ValueError):
            as_bgr(bad)
