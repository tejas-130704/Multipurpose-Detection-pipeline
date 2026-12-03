"""Tiny file helpers shared by the build stages."""

from pathlib import Path


def is_ready(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def staging(path: Path) -> Path:
    """Temp name to write to; os.replace() it into place so partial files never look valid."""
    return path.with_name(path.name + ".part")
