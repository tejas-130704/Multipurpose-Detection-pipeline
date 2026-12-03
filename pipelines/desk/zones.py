"""Pure polygon validation, ¼-resolution mask caching, overlap math, and greedy person-to-area assignment."""
import math
import cv2
import numpy as np


def _ccw(a, b, c):
    return (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0])


def _segments_intersect(a, b, c, d):
    d1, d2 = _ccw(c, d, a), _ccw(c, d, b)
    d3, d4 = _ccw(a, b, c), _ccw(a, b, d)
    return ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0))


def _self_intersects(pts):
    n = len(pts)
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if _segments_intersect(a, b, pts[j], pts[(j + 1) % n]):
                return True
    return False


def polygon_area(pts):
    """Shoelace area of a 2D polygon."""
    n = len(pts)
    if n < 3:
        return 0.0
    return 0.5 * abs(sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n)))


def order_polygon(points):
    """Clamp normalised [x, y] points to [0, 1]; auto-order by centroid angle if edges cross (bow-tie)."""
    pts = [[round(min(1.0, max(0.0, float(p[0]))), 5), round(min(1.0, max(0.0, float(p[1]))), 5)] for p in points]
    if len(pts) < 4:
        raise ValueError("polygon needs at least 4 points")
    if _self_intersects(pts):
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        pts = sorted(pts, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    if polygon_area(pts) <= 1e-6:
        raise ValueError("polygon area must be > 0")
    return pts


def validate_areas(areas):
    """Validate and normalise a list of area dicts: [{id, name, points}]."""
    out, seen = [], set()
    for idx, a in enumerate(areas or [], 1):
        if not isinstance(a, dict) or not isinstance(a.get("points"), (list, tuple)):
            continue
        pts = order_polygon(a["points"])
        aid = str(a.get("id") or f"area_{idx}")
        while aid in seen:
            aid = f"{aid}_{idx}"
        seen.add(aid)
        name = str(a.get("name") or f"Area {idx}").strip()[:40] or f"Area {idx}"
        out.append({"id": aid, "name": name, "points": pts})
    return out


class MaskCache:
    """Builds and caches ¼-resolution binary masks per area, rebuilding only when frame size or areas change."""

    def __init__(self):
        self._key = None
        self._size = (0, 0)
        self._masks = {}

    def get(self, frame_h, frame_w, areas):
        mh, mw = max(1, int(frame_h) // 4), max(1, int(frame_w) // 4)
        sig = (mh, mw, tuple((a["id"], tuple(tuple(p) for p in a["points"])) for a in areas))
        if sig == self._key:
            return self._masks, (mh, mw)
        masks = {}
        for a in areas:
            m = np.zeros((mh, mw), dtype=np.uint8)
            pts = np.array([[int(round(x * (mw - 1))), int(round(y * (mh - 1)))] for x, y in a["points"]], dtype=np.int32)
            cv2.fillPoly(m, [pts], 1)
            masks[a["id"]] = m
        self._key, self._size, self._masks = sig, (mh, mw), masks
        return self._masks, (mh, mw)


def box_overlap(bbox_norm, mask):
    """Fraction of normalised [x1, y1, x2, y2] person box inside the binary ¼-res area mask."""
    mh, mw = mask.shape[:2]
    x1, y1, x2, y2 = (min(1.0, max(0.0, float(v))) for v in bbox_norm)
    ix1, ix2 = int(round(x1 * mw)), int(round(x2 * mw))
    iy1, iy2 = int(round(y1 * mh)), int(round(y2 * mh))
    ix1, ix2 = max(0, min(mw, ix1)), max(0, min(mw, ix2))
    iy1, iy2 = max(0, min(mh, iy1)), max(0, min(mh, iy2))
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    area = (ix2 - ix1) * (iy2 - iy1)
    return float(mask[iy1:iy2, ix1:ix2].sum()) / area


def assign(tracks, areas, masks, overlap_thr=0.90):
    """Greedy 1-to-1 assignment (one owner per area, one area per person) by highest overlap then confidence.
    tracks: list of objects/dicts with .id, .bbox (normalised 0..1), .conf (or .confidence).
    Returns {area_id: track}."""
    pairs = []
    for t in tracks:
        tid = t["id"] if isinstance(t, dict) else t.id
        bb = t["bbox"] if isinstance(t, dict) else t.bbox
        conf = float(t.get("conf", t.get("confidence", 0.0)) if isinstance(t, dict) else getattr(t, "conf", getattr(t, "confidence", 0.0)))
        for a in areas:
            aid = a["id"]
            m = masks.get(aid)
            if m is None:
                continue
            ov = box_overlap(bb, m)
            if ov >= overlap_thr:
                pairs.append((ov, conf, tid, aid, t))
    pairs.sort(key=lambda x: (x[0], x[1]), reverse=True)
    used_areas, used_tracks, out = set(), set(), {}
    for _, _, tid, aid, t in pairs:
        if aid in used_areas or tid in used_tracks:
            continue
        used_areas.add(aid)
        used_tracks.add(tid)
        out[aid] = t
    return out
