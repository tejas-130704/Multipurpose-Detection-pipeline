# PPE Kit Detection Pipeline with RF-DETR Person Detector

RF-DETR Nano person detector for Jetson Orin Nano (TensorRT FP16) integrated into the PPE inspection pipeline. Frame in, person boxes out, with automatic crop/gate staging before the vision-language model backend.

If the model is missing it is downloaded, exported and compiled automatically, then cached.

```python
from person_detector import PersonDetector

with PersonDetector() as det:                 # prepares the model if needed, then loads it
    for p in det.detect(bgr_frame):           # bgr_frame: HxWx3 uint8 (cv2 / RealSense)
        x1, y1, x2, y2 = p.bbox               # integer pixels, top-left origin
        print(p.bbox, p.confidence)
```

## First Run on Jetson Orin Nano

```bash
# 1. System setup & dependencies (idempotent)
bash scripts/setup_jetson.sh

# 2. Build TensorRT engine (once, headless, nothing else running)
python3 -m person_detector --prepare-only

# 3. Test detection on a sample image
python3 -m person_detector --image sample.jpg --save out.jpg
```

Cache location: `person_detector/models/` (override with `$RFDETR_MODELS_DIR`).
Already have `rf-detr-nano.pth`? Put it in `<cache>/weights/` and the download is skipped.

## Running the PPE Pipeline

Both stream and batch test scripts support `--person-mode {crop,gate,off}` (default: `crop`):
- `crop`: detects persons, picks the largest, pads bounding box (~15%), crops frame before VLM inference. Saves VLM tokens and focuses on relevant person. If no person found, VLM call is skipped.
- `gate`: runs detector; only sends the full frame to VLM if a person is present.
- `off`: disables person detector entirely (zero GPU detector load, behaves without detector dependencies).

```bash
# Live camera / video stream
python3 ppe_stream.py --src 0 --person-mode crop

# Batch testing on image folder
python3 ppe_test.py data/sample_images/ --person-mode crop
```

## On-Device Verification Checklist

1. **Engine creation**: Run `python3 -m person_detector --prepare-only`. Verify engine file exists in `person_detector/models/engine/rf-detr-nano-384-fp16.engine`.
2. **Known photo detection**: Run `python3 -m person_detector --image sample.jpg --save out.jpg`. Verify output prints a sensible `bbox` and visual inspection of `out.jpg` outlines the person.
3. **Accuracy & crop comparison**: Run `python3 ppe_test.py <folder> --person-mode crop` and `python3 ppe_test.py <folder> --person-mode off --redo`, then compare output scores and bounding boxes in `results.json`.
4. **Stream stability & memory leak check**: Run `python3 ppe_stream.py --src 0 --no-show` for 5 minutes while monitoring `tegrastats`:
   - No CUDA context or pycuda errors.
   - RAM and VRAM remain stable with no growth over time.

## Layout
| File | Role |
|---|---|
| `person_stage.py` | `crop_person`, `pick_largest`, and `PersonCropBackend` wrapper |
| `backend.py` | Backend interface, OpenAI-compatible (Simplismart) VLM backend, argument parser, and backend factory |
| `ppe_stream.py` | Real-time video/camera stream with worker thread inference & overlay |
| `ppe_test.py` | Batch directory processing & JSON evaluation logging |
| `person_detector/` | RF-DETR Nano TRT detector package |
| `scripts/setup_jetson.sh` | JetPack 6.x reproducible setup script |

## Tests
Run offline tests on any machine (GPU stack is mocked):
```bash
pytest
```
# Multipurpose-Detection-pipeline
