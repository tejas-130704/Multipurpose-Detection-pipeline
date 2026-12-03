import numpy as np
import pytest

import person_detector.onnx_export as onnx_export
from person_detector import Config, PersonDetector
from person_detector.engine_builder import build_engine
from person_detector.onnx_export import ensure_onnx
from tests.conftest import make_outputs

FRAME = np.full((480, 640, 3), 127, np.uint8)


@pytest.fixture
def cfg(tmp_path):
    c = Config(models_dir=tmp_path, warmup=0)
    c.weights_path.parent.mkdir(parents=True)
    c.weights_path.write_bytes(b"w")
    return c


def test_config_paths_and_validation(tmp_path):
    assert Config(models_dir=tmp_path).engine_path.name == "rf-detr-nano-384-fp16.engine"
    assert Config(models_dir=tmp_path, resolution=640, fp16=False).engine_path.name == "rf-detr-nano-640-fp32.engine"
    for bad in ({"resolution": 400}, {"confidence": 1.5}):
        with pytest.raises(ValueError):
            Config(**bad)


def test_onnx_export_settings_patch_and_cleanup(gpu, cfg):
    path = ensure_onnx(cfg, cfg.weights_path)
    assert path.read_bytes() == b"onnx" and not (path.parent / "_export_tmp").exists()
    assert gpu.export_calls[0] == ("init", str(cfg.weights_path), 384)
    assert gpu.export_calls[1][1:3] == ((384, 384), 17)
    assert gpu.export_calls[1][3] == ("bicubic", False)          # antialias disabled during export
    assert gpu.F.interpolate(None, mode="bicubic", antialias=True) == ("bicubic", True)  # restored
    gpu.export_calls.clear(); ensure_onnx(cfg, cfg.weights_path)
    assert gpu.export_calls == []                                 # cached


def test_onnx_export_retries_with_trust_checkpoint_only_for_load_errors(gpu, cfg):
    seen = []
    class Strict(gpu.RFDETRNano):
        def __init__(self, pretrain_weights=None, resolution=None, trust_checkpoint=False):
            seen.append(trust_checkpoint)
            if not trust_checkpoint: raise RuntimeError("weights_only load failed")
    import rfdetr; rfdetr.RFDETRNano = Strict
    ensure_onnx(cfg, cfg.weights_path)
    assert seen == [False, True]

    class Broken(gpu.RFDETRNano):
        def __init__(self, **k): raise RuntimeError("CUDA out of memory")
    rfdetr.RFDETRNano = Broken
    cfg.onnx_path.unlink()
    with pytest.raises(RuntimeError, match="out of memory"):
        ensure_onnx(cfg, cfg.weights_path)


def test_numpy2_guard():
    with pytest.raises(RuntimeError, match="numpy<2.0"):
        onnx_export._check_numpy("2.1.0")
    onnx_export._check_numpy("1.26.4")


def test_engine_build_atomic_cached_and_parse_errors(gpu, cfg):
    onnx = ensure_onnx(cfg, cfg.weights_path)
    build_engine(cfg, onnx); build_engine(cfg, onnx)
    assert gpu.builds == 1 and cfg.engine_path.read_bytes() == b"ENGINE"
    assert not list(cfg.engine_path.parent.glob("*.part"))
    cfg.engine_path.unlink(); gpu.parse_ok = False
    with pytest.raises(RuntimeError, match="boom"):
        build_engine(cfg, onnx)
    assert not cfg.engine_path.exists()


def test_end_to_end_prepare_load_detect_close(gpu, cfg):
    gpu.outputs = make_outputs(people=[(0.5, 0.5, 0.25, 0.5, 0.9, 1)], others=[(0.5, 0.5, 0.3, 0.3, 0.99, 44)])
    with PersonDetector(cfg) as det:
        res = det.detect(FRAME)
        assert [r.bbox for r in res] == [(240, 120, 400, 360)]
        assert gpu.last_input.size == 3 * 384 * 384                      # engine input size used
    assert gpu.Device.freed == 3                                         # buffers released
    with pytest.raises(RuntimeError, match="not loaded"):
        det.detect(FRAME)

    builds = gpu.builds
    with PersonDetector(cfg):                                            # warm start: nothing rebuilt
        pass
    assert gpu.builds == builds


def test_unusable_cached_engine_is_rebuilt_once(gpu, cfg):
    PersonDetector(cfg).prepare()
    gpu.builds = 0; gpu.deserialize_fail_once = True
    with PersonDetector(cfg) as det:
        assert det._runtime is not None and gpu.builds == 1


def test_missing_weights_are_downloaded_by_prepare(gpu, tmp_path, monkeypatch):
    cfg = Config(models_dir=tmp_path, warmup=0)
    import person_detector.weights as w
    monkeypatch.setattr(w, "_download", lambda url, dest: (dest.parent.mkdir(parents=True, exist_ok=True), dest.write_bytes(b"w")))
    PersonDetector(cfg).prepare()
    assert cfg.weights_path.exists() and cfg.onnx_path.exists() and cfg.engine_path.exists()
