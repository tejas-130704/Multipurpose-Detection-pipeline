"""Frame sources. A reader thread keeps only the LATEST frame (old ones are dropped), reconnects live sources."""
import glob, os, re, threading, time
import cv2

UPLOADS = os.environ.get("UI_DATA_DIR", "data") + "/uploads"
HAS_GST = "GStreamer:                   YES" in cv2.getBuildInformation()
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000|timeout;5000000")


def mask_url(u):
    return re.sub(r"//[^@/]+@", "//***@", u)


def upload_path(name):
    return os.path.join(UPLOADS, os.path.basename(name))        # basename only: no path traversal


def list_cameras():
    out = []
    for dev in sorted(glob.glob("/dev/video*")):
        n = dev[len("/dev/video"):]
        try:
            if open(f"/sys/class/video4linux/video{n}/index").read().strip() != "0":
                continue                                          # skip metadata nodes
            name = open(f"/sys/class/video4linux/video{n}/name").read().strip()
        except OSError:
            name = dev
        out.append({"index": int(n), "name": f"{name} ({dev})"})
    return out


def open_capture(kind, value):
    if kind == "camera":
        return cv2.VideoCapture(int(value), cv2.CAP_V4L2)
    if kind == "rtsp" and HAS_GST and os.environ.get("RTSP_BACKEND", "auto") == "auto":   # Orin NVDEC (H.264)
        g = (f'rtspsrc location="{value}" latency=100 protocols=tcp ! rtph264depay ! h264parse ! nvv4l2decoder ! '
             'nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false')
        cap = cv2.VideoCapture(g, cv2.CAP_GSTREAMER)
        if cap.isOpened() and cap.read()[0]:
            return cap
        cap.release()                                             # e.g. H.265 stream -> FFmpeg fallback
    return cv2.VideoCapture(value, cv2.CAP_FFMPEG) if kind == "rtsp" else cv2.VideoCapture(value)


class Source:
    def __init__(self, kind, value):
        self.kind, self.value = kind, value
        self.live = kind in ("camera", "rtsp")
        self._f, self._seq, self._lock, self._stop = None, 0, threading.Lock(), threading.Event()
        self.ended, self.progress, self.error = False, None, ""
        self._t = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._t.start()
        return self

    def read(self):
        """-> (seq, frame) of the newest frame, or None."""
        with self._lock:
            return (self._seq, self._f) if self._f is not None else None

    def _run(self):
        fails = 0
        while not self._stop.is_set():
            cap = open_capture(self.kind, self.value)
            if not cap.isOpened():
                fails += 1; self.error = "cannot open source"
                if not self.live:
                    break
                self._stop.wait(min(30, 2 * fails)); continue
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            total = cap.get(cv2.CAP_PROP_FRAME_COUNT) if not self.live else 0
            n, t0 = 0, time.time()
            while not self._stop.is_set():
                ok, f = cap.read()
                if not ok:
                    break
                fails, self.error, n = 0, "", n + 1
                with self._lock:
                    self._f, self._seq = f, self._seq + 1
                if not self.live:                                  # video file: play in real time
                    self.progress = round(n / total, 3) if total > 0 else None
                    self._stop.wait(max(0, t0 + n / fps - time.time()))
            cap.release()
            if not self.live:
                break
            self.error = "stream lost, reconnecting"; fails += 1
            self._stop.wait(min(30, 2 * fails))
        self.ended = True

    def close(self):
        self._stop.set()
        self._t.join(timeout=3)
