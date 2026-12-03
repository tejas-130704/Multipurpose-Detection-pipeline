Without `--delay`, `ppe_test.py` still waits 3.5 s between images, which was set for the free tier. Pass `--delay 0` to turn the wait off. `ppe_stream.py` has no delay option, only `--fps`.

Run everything from the project root with the venv active:

```bash
cd ~/Industry_CV/PPE_Kit_Detection_Pipeline
source .venv/bin/activate
python3 scripts/check_llm.py        # one-time connection check
```

## Pipeline 1: PPE detection

```bash
# Image folder, with person crop
python3 ppe_test.py testing/ --id 1 --person-mode crop --delay 0 --out output/ppe_crop

# Image folder, without crop (full frame to the VLM)
python3 ppe_test.py testing/ --id 1 --person-mode off --delay 0 --out output/ppe_nocrop

# Image folder, gate mode (VLM only when a person is detected)
python3 ppe_test.py testing/ --id 1 --person-mode gate --delay 0 --out output/ppe_gate

# Live camera / video / RTSP
python3 ppe_stream.py --id 1 --src 0 --person-mode crop --fps 1 --no-show
python3 ppe_stream.py --id 1 --src video.mp4 --person-mode crop --fps 1
python3 ppe_stream.py --id 1 --src rtsp://user:pass@ip:554/stream --person-mode crop --fps 1 --no-show
```

## Pipeline 2: bottle inspection

```bash
# Image folder (each image independent)
python3 ppe_test.py bottle_images/ --id 2 --delay 0 --out output/bottle_test

# Live camera / video / RTSP (tracking on)
python3 ppe_stream.py --id 2 --src 0 --fps 10
python3 ppe_stream.py --id 2 --src bottles.mp4 --fps 10 --no-show
python3 ppe_stream.py --id 2 --src rtsp://user:pass@ip:554/stream --fps 10 --no-show
```

## Main arguments

| Flag | Meaning | Default |
|---|---|---|
| `--id` | Pipeline: 1 PPE, 2 bottle | 1 |
| `--src` | Camera index, video file or RTSP URL (stream only) | 0 |
| `--fps` | Detections per second in the stream | 1.0 for PPE, 10 for bottle |
| `--delay` | Minimum seconds between images (`ppe_test.py` only) | 3.5; use `0` |
| `--retries` | Retries on errors such as rate limits | 4 |
| `--redo` | Ignore saved `results.json` and redo everything | off |
| `--out` | Output folder | `output/<pipeline>_test` or `_stream` |
| `--no-show` | No live window (use on a headless Jetson) | window shown |
| `--no-video` | Skip writing `annotated.mp4` | video written |
| `--max-side` | Resize the long side before sending to the VLM | 768 |
| `--det-conf` | Detector confidence threshold | 0.45 |
| `--crop-pad` | Padding around the crop | 0.15 (PPE), 0.10 (bottle) |
| `--min-track-frames` | Frames a bottle must be tracked before inspection (bottle only) | 3 |
| `--person-mode` | `crop`, `gate` or `off` (PPE only) | crop |

## Tips

- **Stream `--fps`:** in PPE mode it is also how often the VLM is called. In bottle mode it only sets the detection and tracking rate, because each bottle is sent to the VLM once.
- **Small details:** if cap or label defects are still missed, add `--max-side 1024`.
- **Stopping:** press `q` in the window or `Ctrl+C`. Results are saved as they come, and `ppe_test.py` resumes where it stopped unless you pass `--redo`.



------------------------------------

## One-time setup

Keep your `.env` with the three `LLM_*` lines. It is passed in when the container starts and is never copied into the image.

```bash
cd ~/Industry_CV/PPE_Kit_Detection_Pipeline
docker compose build
```

The build installs the system packages, `pycuda`, `rfdetr` and the export tools. It also runs a check that TensorRT, torch and `rfdetr` import correctly. Expect 10-20 minutes the first time, because `pycuda` compiles on the device, and several GB of disk for the image.

## Run

```bash
# PPE on an image folder
docker compose run --rm app python3 ppe_test.py testing/ --id 1 --person-mode crop --delay 0

# Bottle inspection on an image folder (put images in ./data/)
docker compose run --rm app python3 ppe_test.py data/ --id 2 --delay 0

# Bottle inspection on a USB camera
docker compose run --rm cam python3 ppe_stream.py --id 2 --src 0 --no-show

# Video file or RTSP
docker compose run --rm app python3 ppe_stream.py --id 2 --src data/bottles.mp4 --no-show

# Connection check
docker compose run --rm app python3 scripts/check_llm.py
```

Use `app` for images, video files and RTSP, and `cam` when you need the camera device (`/dev/video0`).

## What happens automatically

- **First run:** the entrypoint downloads the weights, exports the ONNX and builds the TensorRT engine for your Jetson. This takes several minutes.
- **Later runs:** the files are cached in `person_detector/models/` on your host, so it starts straight away. Reusing your existing `models/` folder works too if the file names match.
- **Results:** they appear in `./output/` on the host.

## Things that may need adjusting

- **Base image:** it uses `dustynv/l4t-pytorch:r36.4.0` (JetPack 6.x), which I confirmed exists but have not built. If the build stops with the "TensorRT / PyTorch not found" message, try `docker compose build --build-arg BASE_IMAGE=<another JetPack 6 image>`.
- **Different JetPack:** check yours with `head -1 /etc/nv_tegra_release` and pick a base image that matches it.
- **GPU access:** it needs the NVIDIA container runtime, which JetPack normally sets up. If you see "unknown runtime nvidia", run `sudo apt install nvidia-container-toolkit` and restart Docker.
- **No live window:** use `--no-show` in the container. A window needs X11 forwarding, which I left out to keep this simple.
- **Camera device:** if your camera isn't `/dev/video0`, edit the `cam` service.
- **Skipping the auto-prepare:** add `-e SKIP_PREPARE=1` to a run if you only want a quick command such as `--help`.