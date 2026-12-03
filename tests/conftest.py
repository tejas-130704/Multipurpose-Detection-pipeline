"""Fakes for torch / rfdetr / tensorrt / pycuda so the pipeline can be tested without a Jetson."""

import sys
import types
from pathlib import Path

import numpy as np
import pytest


class FakeGPU:
    """Mutable knobs + call log shared with the fake modules."""
    def __init__(self):
        self.outputs = None            # {"dets": ..., "labels": ...} returned by inference
        self.last_input = None         # last tensor copied to the "device"
        self.builds = 0
        self.parse_ok = True
        self.deserialize_fail_once = False
        self.export_calls = []


def make_outputs(people=(), others=()):
    """Build (dets, labels) with given (cx, cy, w, h, score, class_id) tuples."""
    dets = np.zeros((1, 300, 4), np.float32)
    labels = np.full((1, 300, 91), -10.0, np.float32)
    for i, (cx, cy, w, h, score, cls) in enumerate([*people, *others]):
        dets[0, i] = (cx, cy, w, h)
        labels[0, i, cls] = np.log(score / (1 - score))
    return {"dets": dets, "labels": labels}


@pytest.fixture
def gpu(monkeypatch):
    g = FakeGPU()
    g.outputs = make_outputs()

    # ── torch + rfdetr ──
    F = types.ModuleType("torch.nn.functional")
    F.interpolate = lambda input, size=None, scale_factor=None, mode="nearest", align_corners=None, \
        recompute_scale_factor=None, antialias=False: (mode, antialias)
    nn = types.ModuleType("torch.nn"); nn.functional = F
    torch = types.ModuleType("torch"); torch.nn = nn
    g.F = F

    class RFDETRNano:
        def __init__(self, pretrain_weights=None, resolution=None):
            g.export_calls.append(("init", pretrain_weights, resolution))
        def export(self, output_dir, shape, batch_size, opset_version, verbose):
            g.export_calls.append(("export", shape, opset_version, F.interpolate(None, mode="bicubic", antialias=True)))
            Path(output_dir, "inference_model.onnx").write_bytes(b"onnx")
    rfdetr = types.ModuleType("rfdetr"); rfdetr.RFDETRNano = RFDETRNano
    g.RFDETRNano = RFDETRNano

    # ── tensorrt ──
    class Engine:
        names = ["input", "dets", "labels"]
        shapes = {"input": (1, 3, 384, 384), "dets": (1, 300, 4), "labels": (1, 300, 91)}
        num_io_tensors = 3
        get_tensor_name = lambda s, i: s.names[i]
        get_tensor_shape = lambda s, n: s.shapes[n]
        get_tensor_dtype = lambda s, n: None
        get_tensor_mode = lambda s, n: "in" if n == "input" else "out"
        def create_execution_context(s):
            return types.SimpleNamespace(set_tensor_address=lambda n, p: None,
                                         execute_async_v3=lambda stream_handle: None)

    class Parser:
        num_errors = 1
        def __init__(s, *a): pass
        def parse_from_file(s, p): return g.parse_ok
        def get_error(s, i): return "boom"

    class Builder:
        platform_has_fast_fp16 = True
        def __init__(s, *a): pass
        def create_network(s, flags): return object()
        def create_builder_config(s):
            return types.SimpleNamespace(set_memory_pool_limit=lambda k, v: None, set_flag=lambda f: None)
        def build_serialized_network(s, n, c): g.builds += 1; return b"ENGINE"

    class Runtime:
        def __init__(s, log): pass
        def deserialize_cuda_engine(s, data):
            if g.deserialize_fail_once:
                g.deserialize_fail_once = False
                return None
            return Engine()

    trt = types.ModuleType("tensorrt")
    trt.Logger = type("Logger", (), {"WARNING": 1, "__init__": lambda s, *a: None})
    trt.Builder, trt.OnnxParser, trt.Runtime = Builder, Parser, Runtime
    trt.NetworkDefinitionCreationFlag = type("F", (), {"EXPLICIT_BATCH": 0})
    trt.MemoryPoolType = type("M", (), {"WORKSPACE": 0})
    trt.BuilderFlag = type("B", (), {"FP16": 1})
    trt.TensorIOMode = type("T", (), {"INPUT": "in", "OUTPUT": "out"})
    trt.nptype = lambda d: np.float32

    # ── pycuda ──
    class Device:
        freed = 0
        def __int__(s): return id(s)
        def free(s): Device.freed += 1
    cuda = types.ModuleType("pycuda.driver")
    cuda.Stream = lambda: types.SimpleNamespace(handle=0, synchronize=lambda: None)
    cuda.pagelocked_empty = lambda n, dt: np.zeros(n, dt)
    cuda.mem_alloc = lambda nbytes: Device()
    def htod(dev, host, stream): g.last_input = host.copy()
    def dtoh(host, dev, stream):
        key = "dets" if host.size == 300 * 4 else "labels"
        host[:] = g.outputs[key].ravel()
    cuda.memcpy_htod_async, cuda.memcpy_dtoh_async = htod, dtoh
    g.Device = Device
    pycuda = types.ModuleType("pycuda"); autoinit = types.ModuleType("pycuda.autoinit")
    pycuda.driver, pycuda.autoinit = cuda, autoinit

    for name, mod in {"torch": torch, "torch.nn": nn, "torch.nn.functional": F, "rfdetr": rfdetr,
                      "tensorrt": trt, "pycuda": pycuda, "pycuda.driver": cuda,
                      "pycuda.autoinit": autoinit}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr("person_detector.onnx_export._check_numpy", lambda *a: None)  # dev box may have numpy 2
    return g
