#!/usr/bin/env python3
"""PP-OCRv6 (det + rec) on TensorRT 10 -- image in, text out. Run ON the Jetson.

Usage (from PPE_Kit_Detection_Pipeline/, where models/ lives):
    python OCR/3_ocr_pipeline.py photo.jpg
    python OCR/3_ocr_pipeline.py img1.jpg img2.png some_folder/ --tier small --out ocr_out

As a module:
    from ocr_pipeline import OCRPipeline      # (rename file or use importlib; name starts with a digit)
    pipe = OCRPipeline("models", "small")
    results = pipe(cv2.imread("photo.jpg"))   # [{"box": [[x,y]*4], "text": str, "score": float}, ...]

Needs: tensorrt (JetPack), numpy, opencv-python, pyyaml.  No pycuda needed (uses libcudart via ctypes).
"""
import argparse, ctypes, json, math, os, sys, time
import cv2
import numpy as np
import yaml
import tensorrt as trt

REC_H = 48            # recognizer input height (engine built with fixed H=48)
REC_MAX_W = 1280      # engine max width
REC_BATCH = 8         # engine opt batch (max is 16)
DET_MAX = 960         # engine max side
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


# --------------------------------------------------------------------------- CUDA via ctypes
def _load_cudart():
    for name in ("libcudart.so", "libcudart.so.12", "libcudart.so.11.0",
                 "/usr/local/cuda/lib64/libcudart.so"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            pass
    raise RuntimeError("libcudart not found; is CUDA on LD_LIBRARY_PATH? (/usr/local/cuda/lib64)")


_cudart = _load_cudart()
_cudart.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
_cudart.cudaFree.argtypes = [ctypes.c_void_p]
_cudart.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
_H2D, _D2H = 1, 2


def _chk(err, what):
    if err != 0:
        raise RuntimeError(f"CUDA error {err} in {what}")


class _DevBuf:
    """Grow-only device buffer."""
    def __init__(self):
        self.ptr, self.size = ctypes.c_void_p(), 0

    def ensure(self, nbytes):
        if nbytes > self.size:
            if self.ptr.value:
                _cudart.cudaFree(self.ptr)
            self.ptr = ctypes.c_void_p()
            _chk(_cudart.cudaMalloc(ctypes.byref(self.ptr), nbytes), "cudaMalloc")
            self.size = nbytes
        return self.ptr


class TRTEngine:
    """Single-input / single-output dynamic-shape engine (TensorRT 10 named-tensor API)."""
    def __init__(self, path):
        logger = trt.Logger(trt.Logger.WARNING)
        with open(path, "rb") as f:
            self.engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"failed to load {path} (built with a different TensorRT version?)")
        self.ctx = self.engine.create_execution_context()
        self.in_name = self.out_name = None
        for i in range(self.engine.num_io_tensors):
            n = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT:
                self.in_name = n
            else:
                self.out_name = n
        self.d_in, self.d_out = _DevBuf(), _DevBuf()

    def infer(self, arr):
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if not self.ctx.set_input_shape(self.in_name, tuple(arr.shape)):
            raise RuntimeError(f"shape {arr.shape} is outside the engine's min/max profile")
        out_shape = tuple(self.ctx.get_tensor_shape(self.out_name))
        out = np.empty(out_shape, dtype=np.float32)
        p_in = self.d_in.ensure(arr.nbytes)
        p_out = self.d_out.ensure(out.nbytes)
        self.ctx.set_tensor_address(self.in_name, p_in.value)
        self.ctx.set_tensor_address(self.out_name, p_out.value)
        _chk(_cudart.cudaMemcpy(p_in, arr.ctypes.data, arr.nbytes, _H2D), "H2D")
        if not self.ctx.execute_async_v3(0):          # stream 0 = default stream
            raise RuntimeError("execute_async_v3 failed")
        _chk(_cudart.cudaMemcpy(ctypes.c_void_p(out.ctypes.data), p_out, out.nbytes, _D2H), "D2H")  # syncs
        return out


# --------------------------------------------------------------------------- detection
DET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
DET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def det_preprocess(img, max_side=DET_MAX):
    h, w = img.shape[:2]
    scale = 1.0
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
    elif min(h, w) < 64:
        scale = 64 / min(h, w)
    nh = int(min(max_side, max(32, round(h * scale / 32) * 32)))
    nw = int(min(max_side, max(32, round(w * scale / 32) * 32)))
    x = cv2.resize(img, (nw, nh)).astype(np.float32) / 255.0
    x = (x - DET_MEAN) / DET_STD          # PaddleOCR applies this directly to the BGR array
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def _order_pts(p):
    p = np.asarray(p, np.float32)
    s, d = p.sum(1), p[:, 1] - p[:, 0]
    return np.array([p[s.argmin()], p[d.argmin()], p[s.argmax()], p[d.argmax()]], np.float32)  # tl,tr,br,bl


def _box_score(pred, pts):
    h, w = pred.shape
    xmin = int(np.clip(np.floor(pts[:, 0].min()), 0, w - 1)); xmax = int(np.clip(np.ceil(pts[:, 0].max()), 0, w - 1))
    ymin = int(np.clip(np.floor(pts[:, 1].min()), 0, h - 1)); ymax = int(np.clip(np.ceil(pts[:, 1].max()), 0, h - 1))
    mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), np.uint8)
    cv2.fillPoly(mask, [(pts - [xmin, ymin]).astype(np.int32)], 1)
    return float(cv2.mean(pred[ymin:ymax + 1, xmin:xmax + 1], mask)[0])


def det_postprocess(prob_map, ori_h, ori_w, thresh=0.3, box_thresh=0.6, unclip_ratio=1.5,
                    min_size=3, max_cand=1000):
    """DB post-processing: threshold -> contours -> min-area rect -> score filter -> unclip."""
    pred = prob_map[0, 0].astype(np.float32)
    H, W = pred.shape
    bitmap = (pred > thresh).astype(np.uint8) * 255
    contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours[:max_cand]:
        rect = cv2.minAreaRect(c)
        if min(rect[1]) < min_size:
            continue
        pts = _order_pts(cv2.boxPoints(rect))
        if _box_score(pred, pts) < box_thresh:
            continue
        (cx, cy), (bw, bh), ang = rect                       # unclip: grow rect by d on every side
        d = (bw * bh) * unclip_ratio / (2 * (bw + bh))
        rect2 = ((cx, cy), (bw + 2 * d, bh + 2 * d), ang)
        if min(rect2[1]) < min_size + 2:
            continue
        pts = _order_pts(cv2.boxPoints(rect2))
        pts[:, 0] = np.clip(pts[:, 0] / W * ori_w, 0, ori_w - 1)
        pts[:, 1] = np.clip(pts[:, 1] / H * ori_h, 0, ori_h - 1)
        boxes.append(pts)
    # reading order: top-to-bottom, then left-to-right (rows grouped within 10 px)
    boxes.sort(key=lambda b: (round(b[0][1] / 10), b[0][0]))
    return boxes


# --------------------------------------------------------------------------- recognition
def crop_box(img, pts):
    tl, tr, br, bl = pts
    w = int(max(np.linalg.norm(tl - tr), np.linalg.norm(bl - br)))
    h = int(max(np.linalg.norm(tl - bl), np.linalg.norm(tr - br)))
    w, h = max(w, 1), max(h, 1)
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    M = cv2.getPerspectiveTransform(pts.astype(np.float32), dst)
    out = cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if h / w >= 1.5:                       # vertical text -> rotate to horizontal
        out = np.rot90(out)
    return np.ascontiguousarray(out)


def rec_resize(crop):
    h, w = crop.shape[:2]
    nw = min(REC_MAX_W, max(16, int(math.ceil(REC_H * w / h))))
    x = cv2.resize(crop, (nw, REC_H)).astype(np.float32) / 255.0
    x = (x - 0.5) / 0.5
    return x.transpose(2, 0, 1)            # CHW


def load_charset(yml_path, num_classes):
    """CTC charset: index 0 = blank, then the dictionary (+ optional trailing space)."""
    with open(yml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    def find(o):
        if isinstance(o, dict):
            if "character_dict" in o:
                return o["character_dict"]
            for v in o.values():
                r = find(v)
                if r is not None:
                    return r
        return None

    chars = [str(c) for c in (find(cfg) or [])]
    if not chars:
        raise RuntimeError(f"no character_dict in {yml_path}")
    if 1 + len(chars) == num_classes:
        pass
    elif 2 + len(chars) == num_classes:
        chars.append(" ")
    else:
        print(f"[warn] dict size {len(chars)} doesn't match model classes {num_classes}; "
              f"text may be wrong (check inference.yml)", file=sys.stderr)
    return ["<blank>"] + chars


def ctc_decode(logits, charset):
    """logits: [B, T, C] -> list of (text, score)."""
    idx = logits.argmax(-1)
    mx = logits.max(-1)
    if not np.allclose(logits[0, 0].sum(), 1.0, atol=1e-2):     # raw logits -> convert max to a probability
        e = np.exp(logits - mx[..., None])
        mx = 1.0 / e.sum(-1)
    res = []
    for b in range(idx.shape[0]):
        keep = (idx[b] != 0) & np.concatenate([[True], idx[b][1:] != idx[b][:-1]])
        text = "".join(charset[i] if i < len(charset) else "" for i in idx[b][keep])
        res.append((text, float(mx[b][keep].mean()) if keep.any() else 0.0))
    return res


# --------------------------------------------------------------------------- pipeline
class OCRPipeline:
    def __init__(self, models_dir="models", tier="small", det_max=DET_MAX, drop_score=0.4,
                 tile=False, tile_long=2400, det_thresh=0.2, box_thresh=0.4, unclip=1.8, debug_dir=None):
        base = os.path.join(models_dir, tier)
        self.det = TRTEngine(os.path.join(base, "det", "det.engine"))
        self.rec = TRTEngine(os.path.join(base, "rec", "rec.engine"))
        self.det_max, self.drop_score = det_max, drop_score
        self.tile, self.tile_long = tile, tile_long
        self.det_thresh, self.box_thresh, self.unclip = det_thresh, box_thresh, unclip
        # one dummy rec pass to learn the class count, then load the matching charset
        n_cls = self.rec.infer(np.zeros((1, 3, REC_H, 64), np.float32)).shape[-1]
        self.charset = load_charset(os.path.join(base, "rec", "inference.yml"), n_cls)
        self.timing = {}
        self.debug_dir, self._n = debug_dir, 0
        if debug_dir:
            os.makedirs(debug_dir, exist_ok=True)

    def _det_once(self, img):
        h, w = img.shape[:2]
        x = det_preprocess(img, self.det_max)
        prob = self.det.infer(x)
        print("This issssss debug_dir",self.debug_dir)
        if self.debug_dir:                      # exactly what the det engine received + what it predicted
            print("This issssss debug_dir",self.debug_dir)
            fed = ((x[0].transpose(1, 2, 0) * DET_STD + DET_MEAN) * 255).clip(0, 255).astype(np.uint8)
            tag = f"{self.debug_dir}/det_{self._n:05d}_{fed.shape[1]}x{fed.shape[0]}"
            cv2.imwrite(tag + "_input.png", fed)
            cv2.imwrite(tag + "_prob.png", (prob[0, 0] * 255).clip(0, 255).astype(np.uint8))
            self._n += 1
        return det_postprocess(prob, h, w, self.det_thresh, self.box_thresh, self.unclip)

    def _detect(self, img):
        """Plain single-pass detection, or overlapping-tile detection for big/high-res photos."""
        h, w = img.shape[:2]
        if not self.tile:
            return self._det_once(img)
        s = min(1.0, self.tile_long / max(h, w))
        work = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
        wh, ww = work.shape[:2]
        T = self.det_max
        step = T - 160                                   # 160 px overlap between tiles

        def starts(n):
            return [0] if n <= T else sorted(set(list(range(0, n - T, step)) + [n - T]))

        boxes = []
        for y0 in starts(wh):
            for x0 in starts(ww):
                for b in self._det_once(work[y0:y0 + T, x0:x0 + T]):
                    boxes.append((b + np.array([x0, y0], np.float32)) / s)

        def bb(b):
            return b[:, 0].min(), b[:, 1].min(), b[:, 0].max(), b[:, 1].max()

        def iou(a, c):
            iw = max(0, min(a[2], c[2]) - max(a[0], c[0])); ih = max(0, min(a[3], c[3]) - max(a[1], c[1]))
            inter = iw * ih
            ua = (a[2] - a[0]) * (a[3] - a[1]) + (c[2] - c[0]) * (c[3] - c[1]) - inter
            return inter / ua if ua > 0 else 0

        boxes.sort(key=lambda b: -(bb(b)[2] - bb(b)[0]) * (bb(b)[3] - bb(b)[1]))
        kept = []
        for b in boxes:                                  # drop duplicates seen in two overlapping tiles
            if all(iou(bb(b), bb(k)) < 0.4 for k in kept):
                kept.append(b)
        for b in kept:
            b[:, 0] = np.clip(b[:, 0], 0, w - 1); b[:, 1] = np.clip(b[:, 1], 0, h - 1)
        kept.sort(key=lambda b: (round(b[0][1] / 10), b[0][0]))
        return kept

    def __call__(self, img_bgr):
        t0 = time.perf_counter()
        h, w = img_bgr.shape[:2]
        boxes = self._detect(img_bgr)
        t1 = time.perf_counter()

        crops = [rec_resize(crop_box(img_bgr, b)) for b in boxes]
        order = sorted(range(len(crops)), key=lambda i: crops[i].shape[2])   # group similar widths
        texts = [None] * len(crops)
        for s in range(0, len(order), REC_BATCH):
            ids = order[s:s + REC_BATCH]
            mw = max(crops[i].shape[2] for i in ids)
            batch = np.zeros((len(ids), 3, REC_H, mw), np.float32)
            for k, i in enumerate(ids):
                batch[k, :, :, :crops[i].shape[2]] = crops[i]
            for i, r in zip(ids, ctc_decode(self.rec.infer(batch), self.charset)):
                texts[i] = r
        t2 = time.perf_counter()
        self.timing = {"det_ms": (t1 - t0) * 1e3, "rec_ms": (t2 - t1) * 1e3, "boxes": len(boxes)}

        return [{"box": b.round(1).tolist(), "text": t, "score": round(s, 4)}
                for b, (t, s) in zip(boxes, texts) if s >= self.drop_score and t.strip()]


def draw(img, results):
    vis = img.copy()
    for i, r in enumerate(results):
        pts = np.array(r["box"], np.int32)
        cv2.polylines(vis, [pts], True, (0, 255, 0), 2)
        cv2.putText(vis, str(i), tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return vis


def collect(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            out += sorted(os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith(IMG_EXT))
        else:
            out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser(description="PP-OCRv6 TensorRT OCR")
    ap.add_argument("images", nargs="+", help="image files and/or folders")
    ap.add_argument("--tier", default="small", choices=["tiny", "small", "medium"])
    ap.add_argument("--models", default="models")
    ap.add_argument("--out", default="ocr_out", help="folder for annotated image + json")
    ap.add_argument("--drop-score", type=float, default=0.5, help="min recognition confidence")
    ap.add_argument("--tile", action="store_true", help="tiled detection for large / small-text photos")
    ap.add_argument("--tile-long", type=int, default=2400, help="longest side before tiling (try 3000)")
    ap.add_argument("--det-thresh", type=float, default=0.3, help="DB pixel threshold (lower = more text)")
    ap.add_argument("--box-thresh", type=float, default=0.6, help="box score filter (lower = more boxes)")
    ap.add_argument("--unclip", type=float, default=1.5, help="box growth (raise for tight boxes)")
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()

    pipe = OCRPipeline(a.models, a.tier, drop_score=a.drop_score, tile=a.tile, tile_long=a.tile_long,
                       det_thresh=a.det_thresh, box_thresh=a.box_thresh, unclip=a.unclip)
    if not a.no_save:
        os.makedirs(a.out, exist_ok=True)

    for path in collect(a.images):
        img = cv2.imread(path)
        if img is None:
            print(f"[skip] cannot read {path}")
            continue
        res = pipe(img)
        t = pipe.timing
        print(f"\n=== {path}  ({img.shape[1]}x{img.shape[0]})  det {t['det_ms']:.0f} ms | "
              f"rec {t['rec_ms']:.0f} ms | {t['boxes']} boxes -> {len(res)} kept")
        for i, r in enumerate(res):
            print(f"  [{i}] {r['score']:.2f}  {r['text']}")
        if not a.no_save:
            stem = os.path.splitext(os.path.basename(path))[0]
            cv2.imwrite(os.path.join(a.out, f"{stem}_ocr.jpg"), draw(img, res))
            with open(os.path.join(a.out, f"{stem}.json"), "w", encoding="utf-8") as f:
                json.dump({"image": path, "results": res}, f, ensure_ascii=False, indent=2)
    if not a.no_save:
        print(f"\nsaved annotated images + json to {a.out}/")


if __name__ == "__main__":
    main()