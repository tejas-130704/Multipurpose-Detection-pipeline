"""Strict JSON parsing of the VLM reply and defect summary (prompt is in prompt.py).
Scores are quality scores: > 0.70 good, <= 0.30 defect / missing, in between uncertain. Verdicts are derived
from the scores here so they always follow the rules, whatever labels the model wrote."""
import json, re

LOW, HIGH = 0.3, 0.7
DAMAGE, LOOSE = {"DAMAGED", "NOT_DAMAGED"}, {"LOOSE", "TIGHT"}


def _num(v, hi=1.0):
    try:
        return min(hi, max(0.0, float(v)))
    except (TypeError, ValueError):
        return None


def _bool(v):
    return v if isinstance(v, bool) else None


def _enum(v, ok):
    v = str(v).upper()
    return v if v in ok else "UNCERTAIN"


def _band(s):
    return None if s is None else "bad" if s <= LOW else "good" if s > HIGH else "unsure"


def _defect(d):
    """Shape / scratch block -> (detected, defect confidence, quality score). Old format still accepted."""
    s = _num(d.get("score"))
    if s is None:
        return _bool(d.get("detected")), _num(d.get("confidence")), None
    det = {"bad": True, "good": False}.get(_band(s))
    return (True if d.get("detected") is True else det), round(1 - s, 2), s


def _cap(cap):
    cp, s = _bool(cap.get("present")), _num(cap.get("score", cap.get("confidence")))
    dmg = _enum(cap.get("damaged"), DAMAGE) if cp else None
    lse = _enum(cap.get("loose"), LOOSE) if cp else None
    if cp and _band(s) == "unsure":                       # unclear view: never claim intact / tight
        dmg, lse = dmg if dmg == "DAMAGED" else "UNCERTAIN", lse if lse == "LOOSE" else "UNCERTAIN"
    elif cp and _band(s) == "bad" and dmg != "DAMAGED" and lse != "LOOSE":
        dmg = "DAMAGED"                                   # low score but no reason given: do not hide it
    return {"present": cp, "confidence": s, "damaged": dmg, "loose": lse}


def _label(lab):
    lc = _num(lab.get("confidence"))
    status = None if lc is None else "NOT_PRESENT" if lc <= LOW else \
        "PRESENT_BUT_NOT_CLEARLY_VISIBLE" if lc <= HIGH else "PRESENT_AND_VISIBLE"
    cs, dmg = None, None
    if lc is not None and lc > LOW:
        cs = _num(lab.get("condition_score"))
        dmg = {"bad": "DAMAGED", "good": "NOT_DAMAGED", "unsure": "UNCERTAIN"}.get(_band(cs)) \
            or _enum(lab.get("damaged"), DAMAGE)
        if str(lab.get("damaged")).upper() == "DAMAGED":
            dmg = "DAMAGED"                               # honour an explicit defect flag
        elif status != "PRESENT_AND_VISIBLE" and dmg == "NOT_DAMAGED":
            dmg = "UNCERTAIN"                             # partly visible label cannot be confirmed intact
    return {"confidence": lc, "status": status, "condition_score": cs, "damaged": dmg,
            "ocr_required": status == "PRESENT_AND_VISIBLE"}


def parse_inspection(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError(f"no JSON in reply: {(text or '')[:150]!r}")
    d = json.loads(m.group(0))
    g = lambda k: d[k] if isinstance(d.get(k), dict) else {}
    liq = g("liquid")
    bt = str(d.get("bottle_type")).upper()
    bt = bt if bt in {"TRANSPARENT", "OPAQUE"} else None
    lvl = _num(liq.get("level_percentage"), 100) if bt == "TRANSPARENT" else None
    (dd, dc, ds), (sd, sc, ss) = _defect(g("deformation")), _defect(g("scratches"))
    return {"cap": _cap(g("cap")), "bottle_type": bt,
            "liquid": {"level_percentage": lvl, "above_80_percent": None if lvl is None else lvl >= 80},
            "label": _label(g("label")),
            "deformation": {"detected": dd, "confidence": dc, "score": ds},
            "scratches": {"detected": sd, "confidence": sc, "score": ss}}


def issues(ins):
    """Short list of detected problems (for overlay / quick filtering)."""
    out = []
    if ins["cap"]["present"] is False: out.append("no cap")
    if ins["cap"]["damaged"] == "DAMAGED": out.append("cap damaged")
    if ins["cap"]["loose"] == "LOOSE": out.append("cap loose")
    if ins["liquid"]["above_80_percent"] is False: out.append("low liquid")
    if ins["label"]["status"] == "NOT_PRESENT": out.append("no label")
    if ins["label"]["status"] == "PRESENT_BUT_NOT_CLEARLY_VISIBLE": out.append("label unclear")
    if ins["label"]["damaged"] == "DAMAGED": out.append("label damaged")
    if ins["deformation"]["detected"]: out.append("deformed")
    if ins["scratches"]["detected"]: out.append("scratched")
    return out
