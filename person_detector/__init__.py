"""RF-DETR Nano person detector for Jetson Orin Nano (TensorRT FP16)."""

from .config import Config
from .detector import PersonDetector, detect_person_bboxes
from .processing import PersonDetection

__all__ = ["Config", "PersonDetector", "PersonDetection", "detect_person_bboxes"]
