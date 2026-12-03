"""Minimal greedy IoU tracker (numpy/pure python, no dependencies)."""
from dataclasses import dataclass, field


@dataclass
class Track:
    id: int
    bbox: tuple
    conf: float
    hits: int = 1
    missed: int = 0
    mask: object = field(default=None, compare=False, repr=False)   # RF-DETR mask of the latest detection (None = no seg)


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0, w) * max(0, h)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class IoUTracker:
    def __init__(self, iou_min=0.3, max_missed=5):
        self.iou_min, self.max_missed, self.tracks, self.next_id = iou_min, max_missed, [], 1

    def update(self, dets):
        """dets: objects with .bbox and .confidence. Returns the tracks seen in this frame."""
        pairs = sorted(((iou(t.bbox, d.bbox), i, j) for i, t in enumerate(self.tracks)
                        for j, d in enumerate(dets)), reverse=True)
        used_t, used_d, seen = set(), set(), []
        for s, i, j in pairs:
            if s < self.iou_min:
                break
            if i in used_t or j in used_d:
                continue
            used_t.add(i), used_d.add(j)
            t = self.tracks[i]
            t.bbox, t.conf, t.hits, t.missed = tuple(dets[j].bbox), dets[j].confidence, t.hits + 1, 0
            t.mask = getattr(dets[j], "mask", None)
            seen.append(t)
        for i, t in enumerate(self.tracks):
            if i not in used_t:
                t.missed += 1
        for j, d in enumerate(dets):
            if j not in used_d:
                t = Track(self.next_id, tuple(d.bbox), d.confidence, mask=getattr(d, "mask", None))
                self.next_id += 1
                self.tracks.append(t), seen.append(t)
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        return seen
