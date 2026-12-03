"""Stage 3: build a TensorRT engine from ONNX with the TensorRT Python API."""

import logging
import os
from pathlib import Path

from ._util import is_ready, staging
from .config import Config

logger = logging.getLogger(__name__)


def build_engine(cfg: Config, onnx_path: Path) -> Path:
    if is_ready(cfg.engine_path):
        return cfg.engine_path

    try:
        import tensorrt as trt
    except ImportError as e:
        raise RuntimeError(
            f"TensorRT Python bindings not found ({e}). JetPack provides them system-wide "
            "(/usr/lib/python3/dist-packages/tensorrt); do not pip install tensorrt."
        ) from e

    logger.warning("Building TensorRT engine - ~5-10 min on first run. Do NOT interrupt.")
    log = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(log)
    explicit = getattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH", None)  # default in TRT 10
    network = builder.create_network(0 if explicit is None else 1 << int(explicit))
    parser = trt.OnnxParser(network, log)
    if not parser.parse_from_file(str(onnx_path)):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"ONNX parse errors:\n{errors}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, cfg.workspace_gb * 1024 ** 3)
    if cfg.fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    else:
        logger.warning("Building an FP32 engine (FP16 disabled or unsupported).")

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(
            "TensorRT build failed - usually low GPU memory (~3 GB free needed). "
            "Close other GPU apps or lower Config.workspace_gb."
        )

    cfg.engine_path.parent.mkdir(parents=True, exist_ok=True)
    staging(cfg.engine_path).write_bytes(serialized)
    os.replace(staging(cfg.engine_path), cfg.engine_path)
    logger.info(f"TensorRT engine saved: {cfg.engine_path}")
    return cfg.engine_path
