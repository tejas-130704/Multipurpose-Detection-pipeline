"""Stage 4a: TensorRT engine runtime (static shapes, pycuda buffers)."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


@dataclass
class _Buffer:
    host: np.ndarray
    device: object
    shape: Tuple[int, ...]


class TRTRuntime:
    """Deserializes an engine and runs it. Use from the thread that created it (CUDA context)."""

    def __init__(self, engine_path: Path):
        import pycuda.autoinit  # noqa: F401  (creates the CUDA context)
        import pycuda.driver as cuda
        import tensorrt as trt

        self._cuda = cuda
        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self._engine = runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
        if self._engine is None:
            raise RuntimeError("Failed to deserialize TensorRT engine.")
        self._context = self._engine.create_execution_context()
        self._stream = cuda.Stream()
        self._input: _Buffer
        self._outputs: Dict[str, _Buffer] = {}

        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            shape = tuple(self._engine.get_tensor_shape(name))
            if min(shape) < 0:
                raise RuntimeError(f"Tensor '{name}' has dynamic shape {shape}; static shapes required.")
            dtype = np.dtype(trt.nptype(self._engine.get_tensor_dtype(name)))
            host = cuda.pagelocked_empty(int(np.prod(shape)), dtype)
            buf = _Buffer(host, cuda.mem_alloc(host.nbytes), shape)
            self._context.set_tensor_address(name, int(buf.device))
            if self._engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self._input = buf
            else:
                self._outputs[name] = buf

        if len(self._input.shape) != 4:
            raise RuntimeError(f"Unexpected input shape {self._input.shape}; expected (1, 3, H, W).")
        self.input_hw = (int(self._input.shape[2]), int(self._input.shape[3]))

    def infer(self, tensor: np.ndarray) -> Dict[str, np.ndarray]:
        cuda = self._cuda
        np.copyto(self._input.host, tensor.ravel(), casting="same_kind")
        cuda.memcpy_htod_async(self._input.device, self._input.host, self._stream)
        self._context.execute_async_v3(stream_handle=self._stream.handle)
        for buf in self._outputs.values():
            cuda.memcpy_dtoh_async(buf.host, buf.device, self._stream)
        self._stream.synchronize()
        return {name: buf.host.reshape(buf.shape) for name, buf in self._outputs.items()}

    def close(self) -> None:
        for buf in (self._input, *self._outputs.values()):
            buf.device.free()
        self._outputs = {}
        self._context = self._engine = None
