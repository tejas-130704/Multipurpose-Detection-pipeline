"""Connectivity check for the VLM endpoint (key, URL, model, image input, JSON reply):  python3 scripts/check_llm.py"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend import LLMBackend

llm = LLMBackend(prompt='Look at the image. Return only JSON: {"ok": true, "colour": "<main colour you see>"}', parse_fn=lambda t: t)
print("endpoint:", llm.url, "| model:", llm.model)
print("reply:   ", llm.infer(np.full((64, 64, 3), (0, 0, 255), np.uint8)))      # a solid red image
