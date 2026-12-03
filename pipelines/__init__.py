"""Pipeline registry. Add a pipeline: create pipelines/<name>, implement the Pipeline interface, add one line below.

Interface (duck-typed): name, default_fps, add_args(ap) [static], __init__(args), prepare(), infer(frame),
infer_image(img), annotate(frame, res, info), log_records(res), batch_record(res), summary(res)."""
import argparse, importlib

PIPELINES = {1: "pipelines.ppe:PPEPipeline", 2: "pipelines.bottle:BottlePipeline",
             3: "pipelines.vlm_inspect.pharma:PharmaPipeline", 4: "pipelines.vlm_inspect.metal:MetalPipeline"}


def get_pipeline(pid):
    if pid not in PIPELINES:
        raise SystemExit(f"Unknown pipeline id {pid}; valid ids: {sorted(PIPELINES)}")
    mod, cls = PIPELINES[pid].split(":")
    return getattr(importlib.import_module(mod), cls)


def select_pipeline(argv=None):
    """Read only --id from the command line and return that pipeline's class."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--id", type=int, default=1)
    return get_pipeline(pre.parse_known_args(argv)[0].id)
