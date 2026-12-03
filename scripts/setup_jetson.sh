#!/usr/bin/env bash
# scripts/setup_jetson.sh
# Sets up Jetson Orin Nano 8GB environment for RF-DETR PPE pipeline (JetPack 6.x)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

echo "=== 1. System packages ==="
if [ "$(id -u)" -eq 0 ]; then
    apt update && apt install -y python3-opencv python3-venv python3-pip
else
    sudo apt update && sudo apt install -y python3-opencv python3-venv python3-pip
fi

echo "=== 2. Python Virtual Environment ==="
VENV_DIR="${VENV_DIR:-.venv}"
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment with --system-site-packages at $VENV_DIR..."
    python3 -m venv --system-site-packages "$VENV_DIR"
else
    echo "Virtual environment already exists at $VENV_DIR."
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

echo "=== 3. CUDA Environment ==="
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
echo "CUDA_HOME: $CUDA_HOME"

echo "=== 4. Python Dependencies ==="
pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-export.txt

echo "=== 5. Environment Verification ==="
if [ -f /etc/nv_tegra_release ]; then
    echo "JetPack release:"
    head -n 1 /etc/nv_tegra_release
elif command -v dpkg-query >/dev/null 2>&1; then
    dpkg-query -W -f='${Version}\n' nvidia-jetpack 2>/dev/null || true
fi

python3 -c "
import sys
print('Python version:', sys.version.split()[0])

try:
    import cv2
    print('OpenCV version:', cv2.__version__)
except ImportError as e:
    print('ERROR: cv2 import failed:', e, file=sys.stderr)
    sys.exit(1)

try:
    import numpy as np
    print('NumPy version:', np.__version__)
except ImportError as e:
    print('ERROR: numpy import failed:', e, file=sys.stderr)
    sys.exit(1)

try:
    import tensorrt as trt
    print('TensorRT version:', trt.__version__)
except ImportError as e:
    print('ERROR: tensorrt import failed. Ensure system TensorRT packages are installed and --system-site-packages was used:', e, file=sys.stderr)
    sys.exit(1)

try:
    import pycuda
    print('PyCUDA version:', pycuda.VERSION_TEXT)
except ImportError as e:
    print('ERROR: pycuda import failed:', e, file=sys.stderr)
    sys.exit(1)
"

echo "Environment check successful."

echo ""
echo "=== Tips for Jetson Orin Nano (8GB) ==="
echo "  1. Max performance:  sudo nvpmodel -m 0 && sudo jetson_clocks"
echo "  2. Free RAM for TRT engine build (run build headless without GUI):"
echo "       sudo systemctl set-default multi-user.target"
echo "       sudo reboot"
echo "     (To re-enable desktop GUI later: sudo systemctl set-default graphical.target)"
echo "  3. Add swap space if exporting / building on device (at least 4-8 GB swap)."

