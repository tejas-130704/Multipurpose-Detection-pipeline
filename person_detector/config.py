"""Settings, constants and cache locations for the person detector."""

import os
from dataclasses import dataclass
from pathlib import Path

WEIGHTS_URL = "https://storage.googleapis.com/rfdetr/nano_coco/checkpoint_best_regular.pth"
NATIVE_RESOLUTION = 640   # resolution RF-DETR Nano is trained / benchmarked at
RESOLUTION_STEP = 32      # patch_size 16 x num_windows 2
PERSON_CLASS_ID = 1       # COCO id of "person" (the model emits 91 logits)

DEFAULT_MODELS_DIR = Path(
    os.environ.get("RFDETR_MODELS_DIR", Path(__file__).resolve().parent / "models")
)


@dataclass(frozen=True)
class Config:
    models_dir: Path = DEFAULT_MODELS_DIR
    resolution: int = NATIVE_RESOLUTION
    confidence: float = 0.45
    fp16: bool = True
    workspace_gb: int = 2
    weights_url: str = WEIGHTS_URL
    person_class_id: int = PERSON_CLASS_ID
    warmup: int = 3

    def __post_init__(self):
        if self.resolution % RESOLUTION_STEP:
            raise ValueError(f"resolution must be a multiple of {RESOLUTION_STEP}, got {self.resolution}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")
        object.__setattr__(self, "models_dir", Path(self.models_dir))

    @property
    def weights_path(self) -> Path:
        return self.models_dir / "weights" / "rf-detr-nano.pth"

    @property
    def onnx_path(self) -> Path:
        return self.models_dir / "onnx" / f"rf-detr-nano-{self.resolution}.onnx"

    @property
    def engine_path(self) -> Path:
        # Resolution + precision in the name: a settings change never reuses a stale engine.
        precision = "fp16" if self.fp16 else "fp32"
        return self.models_dir / "engine" / f"rf-detr-nano-{self.resolution}-{precision}.engine"
