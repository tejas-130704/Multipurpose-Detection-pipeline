"""Overlay shared by the VLM-only pipelines: item box (green OK / amber unsure / red defect), a red box + name on every
located problem, and a left-hand plain white result sheet. ASCII only."""
import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
COL = {"OK": (0, 200, 0), "UNSURE": (0, 190, 255), "DEFECT": (0, 0, 255)}
SHEET_COL = {"OK": (0, 150, 0), "UNSURE": (0, 130, 255), "DEFECT": (0, 0, 220)}
GREY, WHITE, BLACK = (130, 130, 130), (255, 255, 255), (0, 0, 0)
LEGEND = [("OK", SHEET_COL["OK"]), ("unsure", SHEET_COL["UNSURE"]), ("defect", SHEET_COL["DEFECT"]), ("n/a", GREY)]


def _overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _chip(img, text, bx1, by1, bx2, by2, col, fs, th, placed=None):
    """Draw a compact label chip near box (bx1, by1, bx2, by2), avoiding overlap with already placed chips."""
    H, W = img.shape[:2]
    (cw, ch), _ = cv2.getTextSize(text, FONT, fs, th)
    rw, rh = cw + 8, ch + 8
    x = max(0, min(bx1, W - rw))
    step = rh + 2
    # Try just above, just below, inside top, and nearby vertical nudges to stay close without colliding
    cands = [by1 - rh, by2 + 2, by1 + 2]
    cands += [by1 - rh - step * k for k in (1, 2)] + [by2 + 2 + step * k for k in (1, 2)]
    cands = [max(0, min(cy, H - rh)) for cy in cands]
    best = min(cands, key=lambda cy: sum(_overlap((x, cy, x + rw, cy + rh), p) for p in (placed or ())))
    rect = (x, best, x + rw, best + rh)
    if placed is not None:
        placed.append(rect)
    cv2.rectangle(img, (rect[0], rect[1]), (rect[2], rect[3]), col, -1)
    cv2.putText(img, text, (rect[0] + 4, rect[3] - 4), FONT, fs, WHITE, th, cv2.LINE_AA)


def _draw_items(frame, its, fs, th, full_chip=True):
    img, H, placed = frame.copy(), frame.shape[0], []
    for it in its:
        col = COL[it["status"]]
        if it["bbox"]:
            x1, y1, x2, y2 = it["bbox"]
            cv2.rectangle(img, (x1, y1), (x2, y2), col, max(2, H // 300))
            txt = f"#{it['id']} {it['label']} {it['status']}".replace("  ", " ") if full_chip else f"#{it['id']}"
            _chip(img, txt, x1, y1, x2, y2, col, fs * (0.8 if full_chip else 0.9), th, placed)
        for m in it["marks"]:
            if m["bbox"]:
                x1, y1, x2, y2 = m["bbox"]
                cv2.rectangle(img, (x1, y1), (x2, y2), COL["DEFECT"], th + 1)
                lbl = m.get("label") or m["type"].lower().replace("_", " ")
                _chip(img, lbl, x1, y1, x2, y2, COL["DEFECT"], max(0.45, fs * 0.72), th, placed)
    return img


def annotate(frame, res, info="", noun="item"):
    H, W = frame.shape[:2]
    its = (res or {}).get("items", [])
    fs, th = max(0.5, H / 900), max(1, H // 500)
    img = _draw_items(frame, its, fs, th, full_chip=True)

    if res is None:
        rows = [("waiting for first result...", COL["UNSURE"])]
    elif not its:
        rows = [(f"no {noun} in view", COL["UNSURE"])]
    else:
        n = lambda s: sum(i["status"] == s for i in its)
        rows = [(f"{noun}s {len(its)}  OK {n('OK')}  DEFECT {n('DEFECT')}  UNSURE {n('UNSURE')}", WHITE)]
        rows += [(f"#{i['id']} {i['label']}: " + (", ".join(i["issues"]) or "no issues"), COL[i["status"]]) for i in its]
    if info:
        rows.append((info, (170, 170, 170)))
    rows = [(t[:70], c) for t, c in rows]
    lh = int(34 * fs)
    w = max(cv2.getTextSize(t, FONT, fs, th)[0][0] for t, _ in rows) + 16
    ov = img.copy()
    cv2.rectangle(ov, (0, 0), (min(w, W), lh * len(rows) + 10), (25, 25, 25), -1)
    img = cv2.addWeighted(ov, 0.65, img, 0.35, 0)
    for i, (t, c) in enumerate(rows):
        cv2.putText(img, t, (8, lh * (i + 1)), FONT, fs, c, th, cv2.LINE_AA)
    return img


def annotate_sheet(frame, res, rows_fn, info="", noun="item", widest=()):
    """White result sheet on the left (labels) + clean annotated image on the right (boxes + ids)."""
    H, W = frame.shape[:2]
    its = (res or {}).get("items", [])
    fs, th = max(0.5, H / 900), max(1, H // 500)
    lh, m = int(34 * fs), int(12 * fs)
    tw = lambda t, f=fs: cv2.getTextSize(t, FONT, f, th)[0][0]
    img = _draw_items(frame, its, fs, th, full_chip=False)

    if res is None:
        top = [("waiting for first result...", SHEET_COL["UNSURE"])]
    elif not its:
        top = [(f"no {noun} in view", SHEET_COL["UNSURE"])]
    else:
        n = lambda s: sum(i["status"] == s for i in its)
        top = [(f"{noun.capitalize()}s {len(its)}  OK {n('OK')}  DEFECT {n('DEFECT')}  UNSURE {n('UNSURE')}", BLACK)]
    if info:
        top.append((info, GREY))

    blocks = []
    for it in its:
        col = SHEET_COL[it["status"]]
        blk = [(f"#{it['id']} {it['label']} {it['status']}".replace("  ", " "), col)]
        blocks.append(blk + [("  " + t, c) for t, c in rows_fn(it)])

    seeds = list(widest) + [t for t, _ in top] + [t for b in blocks for t, _ in b]
    colw = max((tw(t) for t in seeds), default=240) + 2 * m
    limit = H - (len(top) + 2) * lh - 2 * m
    cols, cur, y = [], [], 0
    for blk in blocks:
        bh = len(blk) * lh + lh // 2
        if cur and y + bh > limit:
            cols.append(cur)
            cur, y = [], 0
        cur.append(blk)
        y += bh
    if cur:
        cols.append(cur)
    body = max((sum(len(b) * lh + lh // 2 for b in c) for c in cols), default=0)
    CH, PW = max(H, 2 * m + (len(top) + 1) * lh + body + lh), max(1, len(cols)) * colw

    sheet = np.full((CH, PW + W, 3), 255, np.uint8)            # white sheet left, clean image right
    sheet[:H, PW:] = img
    cv2.line(sheet, (PW - 1, 0), (PW - 1, CH), (200, 200, 200), 1)
    for i, (t, c) in enumerate(top):
        cv2.putText(sheet, t, (m, m + lh * (i + 1)), FONT, fs, c, th, cv2.LINE_AA)
    for ci, col_blocks in enumerate(cols):
        y = m + lh * len(top) + lh // 2
        for blk in col_blocks:
            for t, c in blk:
                y += lh
                cv2.putText(sheet, t, (ci * colw + m, y), FONT, fs, c, th, cv2.LINE_AA)
            y += lh // 2
    x, sq = m, int(14 * fs)
    for t, c in LEGEND:
        cv2.rectangle(sheet, (x, CH - m - sq), (x + sq, CH - m), c, -1)
        cv2.putText(sheet, t, (x + sq + 6, CH - m), FONT, fs * 0.7, BLACK, th, cv2.LINE_AA)
        x += sq + 6 + tw(t, fs * 0.7) + 16
    return sheet
