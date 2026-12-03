"""Pipeline 3: pharmaceutical strip inspection (blister / sachet). Wrapper opacity, conditional pill count,
missing pills, damaged pills, damaged strip.
Prompt wording lives here only; counts are reconciled in parse() so the numbers can never hide a missing pill."""
from . import MAX_ITEMS, Inspector, box, count, dicts, enum, num, parse_json, verdict
from .annotate import BLACK, GREY, SHEET_COL, annotate_sheet

PILL_BAD = {"CRACKED", "BROKEN", "CHIPPED", "DISCOLOURED", "DEFORMED", "WRONG_TYPE"}
STRIP_BAD = {"TORN", "PUNCTURED", "CRUSHED", "BENT", "PEELED", "STAINED", "SCRATCHED", "CUT_EDGE", "OPEN_BLISTER"}
OPACITY_OPAQUE, OPACITY_TRANSPARENT = 0.4, 0.6
GREEN, RED, AMBER = SHEET_COL["OK"], SHEET_COL["DEFECT"], SHEET_COL["UNSURE"]
WIDEST = ["Wrapper: TRANSPARENT (0.95)", "Strips 99  OK 99  DEFECT 99  UNSURE 99",
          "Strip: open blister, punctured", "Pills: n/a (opaque)"]

PROMPT = """You are a pharmaceutical packaging quality inspector. The image shows medicine strips (blister packs or sachets).
Inspect EVERY strip that is fully or mostly visible.

Score scale (0.00 to 1.00, HIGH = good): above 0.70 clearly perfect, below 0.30 clearly defective, 0.30 to 0.70 uncertain
(blurry, glare, partly hidden). Give above 0.70 only when you can clearly SEE the strip in good condition.

Wrapper opacity_score scale (0.00 to 1.00):
* 0.00 to 0.40: Opaque (solid foil/cardboard wrapper; pills inside cannot be seen).
* 0.40 to 0.60: Uncertain (semi-translucent, glare, or partially obscured wrapper).
* 0.60 to 1.00: Transparent (clear blister/window where pills/piles inside are visible).

For each strip return:
1. box: tight box [x1,y1,x2,y2] around the whole strip, integers 0-1000 relative to the image (0,0 top-left, 1000,1000 bottom-right).
2. pack: BLISTER, SACHET or OTHER. pill: CAPSULE, TABLET or OTHER.
3. opacity_score: float 0.00-1.00 indicating how opaque (0.0) or transparent (1.0) the wrapper is.
4. ONLY when opacity_score > 0.40 (Transparent or Uncertain), provide the pill/pile counts:
   - rows, cols: the blister grid. total: number of pill slots on the strip (only what is visible, never guess hidden slots).
   - present: how many pills/piles are present.
   - missing: every slot with NO pill/pile (empty pocket, or opened foil with the pill gone): {"r":row,"c":col,"box":[..]}
     (row and col are 1-based, counted from the top-left of the image; box of that slot).
   When opacity_score <= 0.40 (Opaque), set rows, cols, total, present to null and missing to [].
5. bad_pills: pills that are present (visible) and defective: {"r","c","issue","box"}.
   issue = CRACKED, BROKEN, CHIPPED, DISCOLOURED, DEFORMED, or WRONG_TYPE (shape, colour or size differs from the rest).
6. damage: damage of the strip itself: {"issue","box"}.
   issue = TORN, PUNCTURED, CRUSHED (dented blister), BENT (folded or creased), PEELED (lifted foil), STAINED,
   SCRATCHED, CUT_EDGE (ragged or badly cut edge), OPEN_BLISTER (foil broken, pocket open).
7. print_ok: true if batch / expiry / brand print is present and readable, false if clearly absent or smudged, null if you cannot tell.
8. score: overall condition of the strip.

Rules
* Report only what you can see. Never invent slots, pills or damage. Use null when unsure.
* Ignore reflections, glare, the strip's coloured artwork, fingers and the background.
* Use [] for a list with nothing in it. If no strip is visible return {"strips":[]}.
* Reply with compact valid JSON only: no Markdown, no explanation.

Format (replace every placeholder with your own value, never copy it):
{"strips":[{"box":[x1,y1,x2,y2],"pack":"BLISTER","pill":"CAPSULE","opacity_score":0.90,"rows":0,"cols":0,"total":0,"present":0,
"missing":[{"r":0,"c":0,"box":[x1,y1,x2,y2]}],"bad_pills":[{"r":0,"c":0,"issue":"CRACKED","box":[x1,y1,x2,y2]}],
"damage":[{"issue":"TORN","box":[x1,y1,x2,y2]}],"print_ok":true,"score":0.00}]}"""


def _opacity_class(score):
    """Map 0..1 wrapper opacity score to OPAQUE (0.0-0.4), UNCERTAIN (0.4-0.6), or TRANSPARENT (0.6-1.0)."""
    if score is None:
        return "UNCERTAIN"
    if score <= OPACITY_OPAQUE:
        return "OPAQUE"
    if score <= OPACITY_TRANSPARENT:
        return "UNCERTAIN"
    return "TRANSPARENT"


def _strip(i, s):
    sc = num(s.get("score"))
    op_sc = num(s.get("opacity_score"))
    op_cls = _opacity_class(op_sc)

    if op_cls == "OPAQUE":
        rows = cols = total = present = n_miss = None
        miss = []
    else:
        rows, cols = count(s.get("rows")), count(s.get("cols"))
        total = count(s.get("total")) or (rows * cols if rows and cols else None)
        miss, present = dicts(s.get("missing")), count(s.get("present"))
        n_miss = len(miss)
        if total is not None:                                # reconcile: never report fewer missing than the evidence shows
            if present is not None:
                n_miss = max(n_miss, total - present)
            n_miss = min(n_miss, total)
            present = total - n_miss
        else:
            n_miss = len(miss)

    bad, dmg = dicts(s.get("bad_pills")), dicts(s.get("damage"))
    marks = [{"kind": "missing", "type": "MISSING", "rc": [count(m.get("r")), count(m.get("c"))], "bbox": box(m.get("box"))} for m in miss]
    marks += [{"kind": "pill", "type": enum(b.get("issue"), PILL_BAD, "DAMAGED"),
               "rc": [count(b.get("r")), count(b.get("c"))], "bbox": box(b.get("box"))} for b in bad]
    marks += [{"kind": "strip", "type": enum(d.get("issue"), STRIP_BAD, "DAMAGED"), "bbox": box(d.get("box"))} for d in dmg]
    types = sorted({m["type"] for m in marks if m["kind"] == "strip"})
    iss = ([f"{n_miss} missing"] if n_miss else []) + ([f"{len(bad)} damaged pill(s)"] if bad else []) \
        + [f"pack {t.lower().replace('_', ' ')}" for t in types] + (["print unreadable"] if s.get("print_ok") is False else [])
    label = f"{present}/{total}" if total is not None else ("opaque" if op_cls == "OPAQUE" else "strip")
    known = (op_cls == "OPAQUE") or (total is not None)
    return {"id": i, "bbox": box(s.get("box")), "label": label,
            "status": verdict(iss, sc, known=known), "issues": iss,
            "detail": {"wrapper": op_cls, "opacity_score": round(op_sc, 2) if op_sc is not None else None,
                       "pack": enum(s.get("pack"), {"BLISTER", "SACHET", "OTHER"}, None),
                       "pill": enum(s.get("pill"), {"CAPSULE", "TABLET", "OTHER"}, None),
                       "grid": f"{rows}x{cols}" if rows and cols else None, "total": total, "present": present,
                       "missing": n_miss, "damaged_pills": len(bad),
                       "strip_damage": types, "print_legible": s.get("print_ok") if isinstance(s.get("print_ok"), bool) else None,
                       "score": sc},
            "marks": marks}


def _rows_for(it):
    """Build (text, BGR) rows for the left-side white prediction sheet."""
    d = it["detail"]
    op, osc = d.get("wrapper") or "UNCERTAIN", d.get("opacity_score")
    op_col = GREEN if op == "TRANSPARENT" else GREY if op == "OPAQUE" else AMBER
    r = [(f"Wrapper: {op}" + (f" ({osc:.2f})" if osc is not None else ""), op_col)]
    if op == "OPAQUE":
        r.append(("Pills: n/a (opaque)", GREY))
    else:
        present, missing, total = d.get("present"), d.get("missing"), d.get("total")
        if present is None:
            r.append(("Present: unsure", AMBER))
        else:
            p_txt = f"Present: {present}/{total}" if total is not None else f"Present: {present}"
            r.append((p_txt, GREEN if missing == 0 else BLACK))
        r.append(("Missing: unsure", AMBER) if missing is None else
                 (f"Missing: {missing}", RED if missing > 0 else GREEN))
    bad = d.get("damaged_pills", 0)
    r.append((f"Bad pills: {bad}", RED if bad else GREEN))
    dmg = d.get("strip_damage") or []
    r.append((f"Strip: {', '.join(t.lower().replace('_', ' ') for t in dmg)}", RED) if dmg else ("Strip: OK", GREEN))
    po = d.get("print_legible")
    r.append(("Print: OK", GREEN) if po is True else ("Print: unreadable", RED) if po is False else ("Print: unsure", AMBER))
    sc = d.get("score")
    r.append((f"Score: {sc:.2f}", GREEN if sc > 0.7 else RED if sc <= 0.3 else AMBER) if sc is not None else ("Score: unsure", AMBER))
    return r


def parse(text):
    d = parse_json(text)
    return {"items": [_strip(i, s) for i, s in enumerate(dicts(d.get("strips"))[:MAX_ITEMS], 1)]}


class PharmaPipeline(Inspector):
    name, noun, prompt, parse = "pharma", "strip", PROMPT, staticmethod(parse)

    def annotate(self, frame, res, info=""):
        return annotate_sheet(frame, res, _rows_for, info=info, noun=self.noun, widest=WIDEST)
