"""Stage 1: download the official RF-DETR Nano COCO checkpoint."""

import http.client
import logging
import os
import shutil
import time
import urllib.request
from pathlib import Path

from ._util import is_ready, staging
from .config import Config

logger = logging.getLogger(__name__)


def ensure_weights(cfg: Config) -> Path:
    if not is_ready(cfg.weights_path):
        logger.info("Weights not found - downloading RF-DETR Nano checkpoint.")
        _download(cfg.weights_url, cfg.weights_path)
    return cfg.weights_path


def _download(url: str, dest: Path, retries: int = 3, timeout: int = 60) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = staging(dest)
    error = None
    for attempt in range(1, retries + 1):
        try:
            logger.info(f"Downloading {url} (attempt {attempt}/{retries})")
            with urllib.request.urlopen(url, timeout=timeout) as resp, open(tmp, "wb") as f:
                expected = int(resp.headers.get("Content-Length") or 0)
                shutil.copyfileobj(resp, f, 1 << 20)
            size = tmp.stat().st_size
            if size == 0 or (expected and size != expected):
                raise OSError(f"incomplete download ({size}/{expected} bytes)")
            os.replace(tmp, dest)
            logger.info(f"Weights saved: {dest}")
            return
        except (OSError, http.client.HTTPException) as e:  # URLError/timeouts are OSErrors
            error = e
            logger.warning(f"Download failed: {e}")
            tmp.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(2 * attempt)
    raise RuntimeError(
        f"Could not download weights from {url}: {error}\n"
        f"Download the file manually and place it at {dest}"
    )
