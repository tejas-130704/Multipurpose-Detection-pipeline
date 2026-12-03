"""Pipeline 4: metal part inspection: cavities (air pores / voids), scratches, unintended bending (+ crack, corrosion, ...).
Prompt wording lives here only. Surface camera only: it sees surface-breaking pores, not internal porosity (that needs X-ray / CT)."""
from collections import Counter
from . import MAX_ITEMS, Inspector, box, dicts, enum, num, parse_json, verdict, LOW, HIGH
from .annotate import BLACK, GREY, SHEET_COL, annotate_sheet

KINDS = {"cavity": ({"GAS_PORE", "SHRINKAGE", "BLOWHOLE", "PINHOLE"}, "CAVITY", "Air Hole", "Air holes"),
         "scratch": ({"LINE", "SCUFF", "GOUGE"}, "SCRATCH", "Scratch", "Scratches"),
         "bend": ({"BENT", "WARPED", "TWISTED", "DENTED"}, "BENT", "Bent", "Bending")}
OTHER = {"CRACK", "CORROSION", "CHIP", "BURR", "DISCOLOUR"}
FINISH = {"CAST", "MACHINED", "ROLLED", "POLISHED", "PAINTED", "OTHER"}

SIMPLE_LABELS = {
    "LINE": "Straight Scratch",
    "SCUFF": "Surface Rub",
    "GOUGE": "Deep Scratch",
    "CORROSION": "Rust",
    "DISCOLOUR": "Colour Change",
    "CHIP": "Broken Edge",
    "BURR": "Sharp Metal Edge",
    "CRACK": "Crack",
    "GAS_PORE": "Small Air Hole",
    "SHRINKAGE": "Shrinkage Hole",
    "BLOWHOLE": "Large Air Hole",
    "PINHOLE": "Tiny Holes",
    "BENT": "Bent",
    "WARPED": "Warped",
    "TWISTED": "Twisted",
    "DENTED": "Dent",
    "CAVITY": "Air Hole",
    "SCRATCH": "Scratch",
    "DEFECT": "Defect",
}

GREEN, RED, AMBER = SHEET_COL["OK"], SHEET_COL["DEFECT"], SHEET_COL["UNSURE"]
WIDEST = ["Parts 99  OK 99  DEFECT 99  UNSURE 99", "Sharp Metal Edge x99",
          "Air holes: Uncertain (0.50)", "Scratches: Uncertain (0.50)"]

PROMPT = """You are an industrial metal-part quality inspector (castings, machined, stamped and rolled parts).
Inspect EVERY metal part that is fully or mostly visible for cavities, scratches and unintended bending.

Score scale (0.00 to 1.00, HIGH = good): above 0.70 clearly perfect, below 0.30 clearly defective, 0.30 to 0.70 uncertain
(blurry, glare, too small to judge). Give above 0.70 only when you can clearly SEE that aspect in good condition.

For each part return:
1. box: tight box [x1,y1,x2,y2] around the whole part, integers 0-1000 relative to the image (0,0 top-left, 1000,1000 bottom-right).
2. finish: CAST, MACHINED, ROLLED, POLISHED, PAINTED or OTHER.
3. cavity: voids / air pores in the metal. items {"type","box"}:
   GAS_PORE (round or oval, smooth-walled dark hole, often several together), SHRINKAGE (irregular, rough or jagged hollow,
   sponge-like or sunken, usually at thick sections or junctions), BLOWHOLE (single large gas void open at the surface),
   PINHOLE (tiny dots in a group). NOT cavities: designed holes, slots, threads, engraved text, dirt, oil, shadows, reflections.
4. scratch: items {"type","box"}: LINE (thin line cutting across the finish), SCUFF (abraded patch), GOUGE (deep groove).
   NOT scratches: regular machining or brushed lines, casting parting lines, reflections, engraved marks, label edges.
5. bend: the part is bent out of its intended shape. items {"type","box"} (box = the bent region): BENT, WARPED (not flat, bowed),
   TWISTED, DENTED. Judge from edges that should be straight, symmetric features and distorted reflections.
   Camera perspective is NOT bending. With no reference to judge from, keep score between 0.30 and 0.70 and items [].
6. other: any other visible defect {"type","box"}: CRACK, CORROSION, CHIP, BURR, DISCOLOUR.
7. Each of cavity / scratch / bend has a "score" (above 0.70 none found, below 0.30 clearly present). part score: overall condition.

Rules
* Report only what you can see. Never invent defects. Use [] for a list with nothing in it.
* If no metal part is visible return {"parts":[]}.
* Reply with compact valid JSON only: no Markdown, no explanation.

Format (replace every placeholder with your own value, never copy it):
{"parts":[{"box":[x1,y1,x2,y2],"finish":"CAST","cavity":{"score":0.00,"items":[{"type":"GAS_PORE","box":[x1,y1,x2,y2]}]},
"scratch":{"score":0.00,"items":[]},"bend":{"score":0.00,"items":[]},"other":[],"score":0.00}]}"""


def _label(t):
    return SIMPLE_LABELS.get(t, t.replace("_", " ").title())


def _separate_issues(cat_marks):
    """Count each defect subtype separately (e.g. 'Straight Scratch x3', 'Surface Rub x1')."""
    return [f"{_label(t)} x{n}" for t, n in Counter(m["type"] for m in cat_marks).items()]


def _part(i, p):
    marks, det, iss = [], {}, []
    for k, (types, default, fallback, _) in KINDS.items():
        b = p.get(k) if isinstance(p.get(k), dict) else {}
        sc, its = num(b.get("score")), dicts(b.get("items"))
        found = True if its or (sc is not None and sc <= LOW) else False if sc is not None and sc > HIGH else None
        cat_marks = [{"kind": k, "type": enum(x.get("type"), types, default), "bbox": box(x.get("box"))} for x in its]
        for m in cat_marks:
            m["label"] = _label(m["type"])
        marks += cat_marks
        det[k] = {"detected": found, "score": sc, "count": len(its), "types": sorted({m["type"] for m in cat_marks})}
        if cat_marks:
            iss += _separate_issues(cat_marks)
        elif found:
            iss.append(fallback)
    oth = dicts(p.get("other"))
    oth_marks = [{"kind": "other", "type": enum(x.get("type"), OTHER, "DEFECT"), "bbox": box(x.get("box"))} for x in oth]
    for m in oth_marks:
        m["label"] = _label(m["type"])
    marks += oth_marks
    det["other"] = sorted({m["type"] for m in oth_marks})
    iss += _separate_issues(oth_marks)
    sc = num(p.get("score"))
    fin = enum(p.get("finish"), FINISH, None)
    return {"id": i, "bbox": box(p.get("box")), "label": (fin or "part").title(),
            "status": verdict(iss, sc), "issues": iss,
            "detail": {"finish": fin, **det, "score": sc}, "marks": marks}


def _rows_for(it):
    """Build plain-English (text, BGR) rows for the left-side white prediction sheet."""
    d, r = it["detail"], []
    if it["issues"]:
        r += [(t, RED) for t in it["issues"]]
    elif it["status"] == "OK":
        r.append(("No defects found", GREEN))
    else:
        r.append(("Check unclear", AMBER))

    for k, (_, _, _, heading) in KINDS.items():
        c = d.get(k) or {}
        det, sc = c.get("detected"), c.get("score")
        sc_txt = f" ({sc:.2f})" if sc is not None else ""
        if det is True:
            r.append((f"{heading}: Found{sc_txt}", RED))
        elif det is False:
            r.append((f"{heading}: None{sc_txt}", GREEN))
        else:
            r.append((f"{heading}: Uncertain{sc_txt}", AMBER))

    sc = d.get("score")
    r.append((f"Score: {sc:.2f}", GREEN if sc > HIGH else RED if sc <= LOW else AMBER) if sc is not None
             else ("Score: Uncertain", AMBER))
    return r


def parse(text):
    d = parse_json(text)
    return {"items": [_part(i, p) for i, p in enumerate(dicts(d.get("parts"))[:MAX_ITEMS], 1)]}


class MetalPipeline(Inspector):
    name, noun, prompt, parse = "metal", "part", PROMPT, staticmethod(parse)

    def annotate(self, frame, res, info=""):
        return annotate_sheet(frame, res, _rows_for, info=info, noun=self.noun, widest=WIDEST)
