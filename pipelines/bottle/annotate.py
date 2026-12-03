"""Bottle overlay: white result sheet on the left (labels), annotated image on the right (boxes + ids).
Nothing is drawn over the image except boxes and id chips, so labels can never hide the bottles."""
import textwrap
import cv2
import numpy as np

GREEN, RED, AMBER, GREY, BLACK = (0, 150, 0), (0, 0, 220), (0, 130, 255), (130, 130, 130), (0, 0, 0)   # readable on white
FONT = cv2.FONT_HERSHEY_SIMPLEX
# longest texts the sheet can show: fixes the column width so the window size does not jitter
WIDEST = ["Label: visible, damage unsure", "Liquid: 100% (<80%)", "#99 TRANSPARENT error (retrying)",
          "Bottles 99  OK 99  DEFECT 99  pending 99"]
OCR_COLS, OCR_ROWS = 28, 8          # OCR text wraps to this many characters / is cut after this many rows per bottle
LEGEND = [("OK", GREEN), ("unsure", AMBER), ("defect", RED), ("n/a", GREY)]


def verdict(b):
    if b["state"] == "pending":
        return "inspecting...", GREY
    if b["state"] == "error":
        return "error (retrying)", AMBER
    return ("DEFECT", RED) if b["inspection"]["issues"] else ("OK", GREEN)


def _c(v):
    return "" if v is None else f" {v:.2f}"


def rows_for(ins):
    """One (text, colour) row per inspection parameter: green ok, red defect, amber unsure, grey n/a."""
    cap, liq, lab, dfm, scr = ins["cap"], ins["liquid"], ins["label"], ins["deformation"], ins["scratches"]
    if cap["present"] is None:
        r = [("Cap: unsure", AMBER)]
    elif not cap["present"]:
        r = [("Cap: MISSING", RED)]
    else:
        bad = [n for n, f in (("damaged", cap["damaged"] == "DAMAGED"), ("loose", cap["loose"] == "LOOSE")) if f]
        r = [(f"Cap: {' & '.join(bad)}", RED)] if bad else \
            [("Cap: present, unsure", AMBER)] if "UNCERTAIN" in (cap["damaged"], cap["loose"]) else \
            [(f"Cap: OK{_c(cap['confidence'])}", GREEN)]
    lvl = liq["level_percentage"]
    r.append(("Liquid: n/a (opaque)", GREY) if ins["bottle_type"] == "OPAQUE" else
             ("Liquid: not visible", AMBER) if lvl is None else
             (f"Liquid: {lvl:.0f}%", GREEN) if lvl >= 80 else (f"Liquid: {lvl:.0f}% (<80%)", RED))
    st = lab["status"]
    r.append(("Label: unsure", AMBER) if st is None else
             ("Label: MISSING", RED) if st == "NOT_PRESENT" else
             ("Label: DAMAGED", RED) if lab["damaged"] == "DAMAGED" else
             ("Label: not clearly visible", AMBER) if st == "PRESENT_BUT_NOT_CLEARLY_VISIBLE" else
             ("Label: visible, damage unsure", AMBER) if lab["damaged"] == "UNCERTAIN" else
             (f"Label: OK{_c(lab['confidence'])}", GREEN))
    r.append(("Shape: unsure", AMBER) if dfm["detected"] is None else
             (f"Deformed{_c(dfm['confidence'])}", RED) if dfm["detected"] else ("Shape: OK", GREEN))
    r.append(("Scratches: unsure", AMBER) if scr["detected"] is None else
             (f"Scratches{_c(scr['confidence'])}", RED) if scr["detected"] else ("Scratches: none", GREEN))
    o = ins.get("ocr")                                         # None / BYPASSED -> no rows; ASCII only (Hershey font)
    if o and o["status"] != "BYPASSED":
        if o["status"] == "OK":
            r.append(("OCR:", GREEN))
            rows = [w for ln in o.get("lines") or [{"text": o.get("text", "")}]
                    for w in textwrap.wrap(ln["text"].encode("ascii", "replace").decode(), OCR_COLS) or [""]]
            r += [("  " + w, GREEN) for w in rows[:OCR_ROWS]]
            if len(rows) > OCR_ROWS:
                r.append(("  ...", GREEN))
        else:
            r.append(("OCR: no text found", AMBER) if o["status"] == "NO_TEXT" else ("OCR: error", AMBER))
    return r


def annotate(frame, res, info=""):
    img, (H, W) = frame.copy(), frame.shape[:2]
    bottles = (res or {}).get("bottles", [])
    fs, th = max(0.5, H / 900), max(1, H // 500)
    lh, m = int(34 * fs), int(12 * fs)
    tw = lambda t, f=fs: cv2.getTextSize(t, FONT, f, th)[0][0]

    for b in bottles:                                          # image side: box + id chip only
        _, col = verdict(b)
        x1, y1, x2, y2 = b["bbox"]
        cv2.rectangle(img, (x1, y1), (x2, y2), col, max(2, H // 300))
        for ln in ((b["inspection"] or {}).get("ocr") or {}).get("lines", []):        # OCR text boxes
            if ln.get("box"):
                cv2.polylines(img, [np.array(ln["box"], np.int32)], True, (255, 120, 0), max(1, H // 500))
        t, f = f"#{b['id']}", fs * 0.9
        (cw, ch), _ = cv2.getTextSize(t, FONT, f, th)
        cy = y1 - 2 if y1 - ch - 8 >= 0 else y1 + ch + 8      # chip above the box, or inside if no room
        cv2.rectangle(img, (x1, cy - ch - 6), (x1 + cw + 8, cy + 2), col, -1)
        cv2.putText(img, t, (x1 + 4, cy - 2), FONT, f, (255, 255, 255), th, cv2.LINE_AA)

    if res is None:
        top = [("waiting for first result...", AMBER)]
    elif not bottles:
        top = [("no bottle in view", AMBER)]
    else:
        v = [verdict(b)[0] for b in bottles]
        top = [(f"Bottles {len(bottles)}  OK {v.count('OK')}  DEFECT {v.count('DEFECT')}  "
                f"pending {len(v) - v.count('OK') - v.count('DEFECT')}", BLACK)]
    if info:
        top.append((info, GREY))
    blocks = []
    for b in bottles:
        txt, col = verdict(b)
        ins = b["inspection"]
        blk = [(f"#{b['id']} {(ins or {}).get('bottle_type') or ''} {txt}".replace("  ", " "), col)]
        blocks.append(blk + ([("  " + t, c) for t, c in rows_for(ins)] if ins else []))

    colw = max(tw(t) for t in WIDEST) + 2 * m                  # sheet grows with the results: more bottles -> more columns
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

    sheet = np.full((CH, PW + W, 3), 255, np.uint8)            # white sheet: labels left, image right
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
    x, sq = m, int(14 * fs)                                    # colour legend at the bottom of the sheet
    for t, c in LEGEND:
        cv2.rectangle(sheet, (x, CH - m - sq), (x + sq, CH - m), c, -1)
        cv2.putText(sheet, t, (x + sq + 6, CH - m), FONT, fs * 0.7, BLACK, th, cv2.LINE_AA)
        x += sq + 6 + tw(t, fs * 0.7) + 16
    return sheet
