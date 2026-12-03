#!/usr/bin/env python3
"""ONNX -> TensorRT FP16 engines (run ON the Jetson; engines are device/TensorRT-version specific).

Usage: python 2_build_engines.py [tiny|small|medium]
Needs: pip install onnx   (trtexec ships with JetPack)
Reads each ONNX's real input name/dims, so nothing is hard-coded about the export.
"""
import subprocess, sys
import onnx

TRTEXEC = "/usr/src/tensorrt/bin/trtexec"  # JetPack default location
tier = sys.argv[1] if len(sys.argv) > 1 else "small"


def input_info(path):
    g = onnx.load(path).graph
    init = {i.name for i in g.initializer}
    inp = [i for i in g.input if i.name not in init][0]
    dims = [d.dim_value if d.dim_value > 0 else None for d in inp.type.tensor_type.shape.dim]
    return inp.name, dims


def shp(dims, b, h, w):
    """Use the ONNX's fixed dims where they exist, else the given value."""
    return f"{dims[0] or b}x3x{dims[2] or h}x{dims[3] or w}"


def build(part, mn, op, mx):
    onnx_path = f"models/{tier}/{part}/inference.onnx"
    engine = f"models/{tier}/{part}/{part}.engine"
    name, dims = input_info(onnx_path)
    print(f"\n=== {part}: input '{name}' dims {dims}")
    cmd = [TRTEXEC, f"--onnx={onnx_path}", f"--saveEngine={engine}", "--fp16",
           f"--minShapes={name}:{shp(dims, *mn)}",
           f"--optShapes={name}:{shp(dims, *op)}",
           f"--maxShapes={name}:{shp(dims, *mx)}",
           "--memPoolSize=workspace:1024"]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"saved {engine}")


# (batch, H, W): detector sides must be multiples of 32
build("det", (1, 32, 32), (1, 640, 640), (1, 960, 960))
# recognizer: fixed height (48 if the ONNX leaves it dynamic), dynamic width/batch
build("rec", (1, 48, 16), (8, 48, 320), (16, 48, 1280))
