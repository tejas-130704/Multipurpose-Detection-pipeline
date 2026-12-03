"""Stage 2: export the checkpoint to a static-shape ONNX file via the rfdetr API."""

import contextlib
import logging
import os
import shutil
from pathlib import Path

import numpy as np

from ._util import is_ready, staging
from .config import Config

logger = logging.getLogger(__name__)


@contextlib.contextmanager
def _bicubic_antialias_disabled():
    """aten::_upsample_bicubic2d_aa has no ONNX symbolic at opset <= 17, so downgrade
    interpolate(mode='bicubic', antialias=True) to antialias=False during export only."""
    import torch.nn.functional as F

    original = F.interpolate

    def patched(input, size=None, scale_factor=None, mode="nearest", align_corners=None,
                recompute_scale_factor=None, antialias=False):
        if mode == "bicubic" and antialias:
            antialias = False
        return original(input, size=size, scale_factor=scale_factor, mode=mode,
                        align_corners=align_corners,
                        recompute_scale_factor=recompute_scale_factor, antialias=antialias)

    F.interpolate = patched
    try:
        yield
    finally:
        F.interpolate = original


def _load_model(weights: Path, resolution: int):
    try:
        from rfdetr import RFDETRNano
    except ImportError as e:
        raise RuntimeError(f"rfdetr is not installed ({e}). Fix: pip install 'rfdetr[onnx]' onnx") from e

    try:
        return RFDETRNano(pretrain_weights=str(weights), resolution=resolution)
    except Exception as e:
        # Newer rfdetr loads local checkpoints with safe unpickling and may reject the
        # official file; it comes from Roboflow's own hosting, so trusting it is fine.
        if not any(k in str(e).lower() for k in ("weights_only", "pickle", "trust_checkpoint")):
            raise
        logger.warning(f"Safe checkpoint load failed ({e}); retrying with trust_checkpoint=True.")
        return RFDETRNano(pretrain_weights=str(weights), resolution=resolution, trust_checkpoint=True)


def _check_numpy(version: str = np.__version__) -> None:
    if int(version.split(".")[0]) >= 2:
        raise RuntimeError(
            f"NumPy {version} is incompatible with Jetson's torch. "
            "Fix: pip install 'numpy<2.0' --force-reinstall"
        )


def ensure_onnx(cfg: Config, weights: Path, opset: int = 17) -> Path:
    onnx_path = cfg.onnx_path
    if is_ready(onnx_path):
        return onnx_path

    _check_numpy()
    logger.info(f"Exporting ONNX at {cfg.resolution}x{cfg.resolution} (~2-4 min on Orin Nano)...")
    tmp_dir = onnx_path.parent / "_export_tmp"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True)
    try:
        model = _load_model(weights, cfg.resolution)
        with _bicubic_antialias_disabled():
            model.export(output_dir=str(tmp_dir), shape=(cfg.resolution, cfg.resolution),
                         batch_size=1, opset_version=opset, verbose=False)

        found = [tmp_dir / "inference_model.onnx"] + sorted(tmp_dir.glob("*.onnx"))
        exported = next((p for p in found if p.exists() and "backbone" not in p.name), None)
        if exported is None:
            raise RuntimeError(f"rfdetr export() produced no .onnx in {tmp_dir}")

        shutil.move(str(exported), staging(onnx_path))
        os.replace(staging(onnx_path), onnx_path)
        logger.info(f"ONNX saved: {onnx_path}")
        return onnx_path
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
