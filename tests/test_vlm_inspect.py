import json
from argparse import Namespace
import numpy as np
import pytest
from pipelines import get_pipeline
from pipelines.vlm_inspect import box
from pipelines.vlm_inspect.metal import parse as parse_metal
from pipelines.vlm_inspect.pharma import parse as parse_pharma


def test_box_accepts_fractions_and_thousands_and_rejects_junk():
    assert box([0.1, 0.2, 0.5, 0.6]) == [0.1, 0.2, 0.5, 0.6]
    assert box([500, 100, 100, 900]) == [0.1, 0.1, 0.5, 0.9]            # 0..1000, swapped corners fixed
    assert box([0, 0, 0, 0]) is None and box("x") is None and box(None) is None and box([1, 2, 3]) is None


def test_pharma_reconciles_counts_and_flags_issues():
    raw = {"strips": [{"box": [100, 100, 900, 500], "pack": "blister", "pill": "capsule", "rows": 2, "cols": 5,
                       "total": 10, "present": 8, "missing": [{"r": 1, "c": 3, "box": [300, 100, 400, 250]}],
                       "bad_pills": [{"r": 2, "c": 1, "issue": "cracked", "box": [100, 300, 200, 450]}],
                       "damage": [{"issue": "torn", "box": [800, 100, 900, 500]}], "print_ok": False, "score": 0.2}]}
    it = parse_pharma("```json\n" + json.dumps(raw) + "\n```")["items"][0]
    d = it["detail"]
    assert (d["total"], d["present"], d["missing"]) == (10, 8, 2)        # present=8 beats the single listed slot
    assert it["status"] == "DEFECT" and it["label"] == "8/10"
    assert it["issues"] == ["2 missing", "1 damaged pill(s)", "pack torn", "print unreadable"]
    assert [m["type"] for m in it["marks"]] == ["MISSING", "CRACKED", "TORN"]


def test_pharma_clean_unknown_and_empty():
    ok = {"strips": [{"box": [0, 0, 1000, 500], "opacity_score": 0.9, "rows": 2, "cols": 5, "present": 10, "score": 0.9}]}
    assert parse_pharma(json.dumps(ok))["items"][0]["status"] == "OK"          # total from rows*cols
    blind = {"strips": [{"box": [0, 0, 1000, 500], "opacity_score": 0.5, "score": 0.9}]}
    assert parse_pharma(json.dumps(blind))["items"][0]["status"] == "UNSURE"   # uncertain wrapper + no count -> never "OK"
    assert parse_pharma('{"strips": []}')["items"] == []
    with pytest.raises(ValueError):
        parse_pharma("nope")


def test_pharma_opacity_classification_and_conditional_counts():
    # 0.0-0.4: Opaque -> pill counts ignored even if VLM emits them; clean opaque strip can be OK
    op = {"strips": [{"box": [0, 0, 1000, 500], "opacity_score": 0.25, "rows": 2, "cols": 5, "present": 4,
                      "missing": [{"r": 1, "c": 1, "box": [10, 10, 50, 50]}], "print_ok": True, "score": 0.9}]}
    it_op = parse_pharma(json.dumps(op))["items"][0]
    assert it_op["detail"]["wrapper"] == "OPAQUE" and it_op["detail"]["opacity_score"] == 0.25
    assert it_op["detail"]["present"] is None and it_op["detail"]["missing"] is None and it_op["detail"]["total"] is None
    assert it_op["issues"] == [] and it_op["status"] == "OK" and it_op["label"] == "opaque"

    # 0.4-0.6: Uncertain -> pill counts & missing pills ARE reported
    unc = {"strips": [{"box": [0, 0, 1000, 500], "opacity_score": 0.5, "rows": 2, "cols": 5, "total": 10, "present": 9,
                       "missing": [{"r": 1, "c": 2, "box": [100, 100, 200, 200]}], "score": 0.8}]}
    it_unc = parse_pharma(json.dumps(unc))["items"][0]
    assert it_unc["detail"]["wrapper"] == "UNCERTAIN"
    assert (it_unc["detail"]["present"], it_unc["detail"]["missing"]) == (9, 1)
    assert it_unc["status"] == "DEFECT" and it_unc["issues"] == ["1 missing"]

    # 0.6-1.0: Transparent -> pill counts & missing pills ARE reported; boundary checks
    tr = {"strips": [{"box": [0, 0, 1000, 500], "opacity_score": 0.85, "rows": 1, "cols": 4, "present": 4, "score": 0.95}]}
    it_tr = parse_pharma(json.dumps(tr))["items"][0]
    assert it_tr["detail"]["wrapper"] == "TRANSPARENT" and (it_tr["detail"]["present"], it_tr["detail"]["missing"]) == (4, 0)
    assert it_tr["status"] == "OK"

    assert parse_pharma(json.dumps({"strips": [{"box": [0, 0, 1000, 500], "opacity_score": 0.4}]}))["items"][0]["detail"]["wrapper"] == "OPAQUE"
    assert parse_pharma(json.dumps({"strips": [{"box": [0, 0, 1000, 500], "opacity_score": 0.6}]}))["items"][0]["detail"]["wrapper"] == "UNCERTAIN"
    assert parse_pharma(json.dumps({"strips": [{"box": [0, 0, 1000, 500], "opacity_score": 0.61}]}))["items"][0]["detail"]["wrapper"] == "TRANSPARENT"


def test_metal_detects_and_never_hides_low_score():
    raw = {"parts": [{"box": [10, 10, 990, 990], "finish": "cast",
                      "cavity": {"score": 0.1, "items": [{"type": "gas pore", "box": [100, 100, 150, 150]}] * 2},
                      "scratch": {"score": 0.9, "items": []}, "bend": {"score": 0.5, "items": []},
                      "other": [{"type": "crack", "box": [1, 1, 50, 50]}], "score": 0.25}]}
    it = parse_metal(json.dumps(raw))["items"][0]
    assert it["status"] == "DEFECT" and it["issues"] == ["Small Air Hole x2", "Crack x1"]
    d = it["detail"]
    assert d["cavity"]["detected"] and d["scratch"]["detected"] is False and d["bend"]["detected"] is None
    assert d["cavity"]["types"] == ["GAS_PORE"] and d["other"] == ["CRACK"]
    low = {"parts": [{"box": [0, 0, 500, 500], "cavity": {"score": 0.9}, "score": 0.1}]}
    assert parse_metal(json.dumps(low))["items"][0]["issues"] == ["low quality score"]


def test_metal_simple_labels_and_separate_counts():
    raw = {"parts": [{"box": [10, 10, 990, 990], "finish": "machined",
                      "cavity": {"score": 0.2, "items": [
                          {"type": "GAS_PORE", "box": [10, 10, 30, 30]},
                          {"type": "SHRINKAGE", "box": [40, 10, 60, 30]},
                          {"type": "BLOWHOLE", "box": [70, 10, 90, 30]},
                          {"type": "PINHOLE", "box": [100, 10, 120, 30]},
                      ]},
                      "scratch": {"score": 0.1, "items": [
                          {"type": "LINE", "box": [10, 50, 100, 60]},
                          {"type": "LINE", "box": [10, 70, 100, 80]},
                          {"type": "LINE", "box": [10, 90, 100, 100]},
                          {"type": "SCUFF", "box": [120, 50, 200, 100]},
                          {"type": "GOUGE", "box": [220, 50, 300, 100]},
                      ]},
                      "bend": {"score": 0.2, "items": [
                          {"type": "BENT", "box": [10, 120, 50, 150]},
                          {"type": "WARPED", "box": [60, 120, 100, 150]},
                          {"type": "TWISTED", "box": [110, 120, 150, 150]},
                          {"type": "DENTED", "box": [160, 120, 200, 150]},
                      ]},
                      "other": [
                          {"type": "CORROSION", "box": [10, 200, 50, 240]},
                          {"type": "DISCOLOUR", "box": [60, 200, 100, 240]},
                          {"type": "CHIP", "box": [110, 200, 150, 240]},
                          {"type": "BURR", "box": [160, 200, 200, 240]},
                      ], "score": 0.15}]}
    it = parse_metal(json.dumps(raw))["items"][0]
    assert it["issues"] == [
        "Small Air Hole x1", "Shrinkage Hole x1", "Large Air Hole x1", "Tiny Holes x1",
        "Straight Scratch x3", "Surface Rub x1", "Deep Scratch x1",
        "Bent x1", "Warped x1", "Twisted x1", "Dent x1",
        "Rust x1", "Colour Change x1", "Broken Edge x1", "Sharp Metal Edge x1",
    ]
    assert [m["label"] for m in it["marks"]] == [
        "Small Air Hole", "Shrinkage Hole", "Large Air Hole", "Tiny Holes",
        "Straight Scratch", "Straight Scratch", "Straight Scratch", "Surface Rub", "Deep Scratch",
        "Bent", "Warped", "Twisted", "Dent",
        "Rust", "Colour Change", "Broken Edge", "Sharp Metal Edge",
    ]


def test_pipeline_infer_draws_pixel_boxes(monkeypatch):
    P = get_pipeline(3)
    p = P(Namespace(model="m", max_side=768))
    raw = {"strips": [{"box": [100, 200, 600, 800], "rows": 1, "cols": 2, "total": 2, "present": 1,
                       "missing": [{"r": 1, "c": 2, "box": [500, 200, 600, 800]}], "score": 0.9}]}
    monkeypatch.setattr(p.vlm, "_post", lambda img, json_mode: type("R", (), {"ok": True, "status_code": 200,
                        "json": lambda s: {"choices": [{"message": {"content": json.dumps(raw)}}]}})())
    frame = np.full((400, 800, 3), 90, np.uint8)
    res = p.infer(frame)
    it = res["items"][0]
    assert it["bbox"] == [80, 80, 480, 320] and it["marks"][0]["bbox"] == [400, 80, 480, 320]
    out = p.annotate(frame, res, "latency 1.0s")
    assert out.shape[0] >= frame.shape[0] and out.shape[1] > frame.shape[1]
    assert (out[0, 0] == 255).all()                                           # plain white prediction sheet on the left
    pw = out.shape[1] - frame.shape[1]
    assert (out[0, pw] == 90).all()                                           # no dark top-left overlay over the camera image
    out_none = p.annotate(frame, None)
    assert out_none.shape[0] >= frame.shape[0] and out_none.shape[1] > frame.shape[1]
    assert p.log_records(res) and p.summary(res) == "1 strip(s), 1 with issues"


def test_metal_annotate_and_routing():
    assert get_pipeline(3).name == "pharma" and get_pipeline(4).name == "metal" and get_pipeline(1).name == "ppe"
    p = get_pipeline(4)(Namespace(model=None, max_side=1024))
    frame = np.full((300, 300, 3), 80, np.uint8)
    res = {"items": parse_metal(json.dumps({"parts": [{"box": [100, 100, 900, 900], "score": 0.9,
           "scratch": {"score": 0.1, "items": [{"type": "line", "box": [200, 200, 400, 240]}]}}]}))["items"]}
    for it in res["items"]:
        it["bbox"] = [30, 30, 270, 270]
        for m in it["marks"]:
            m["bbox"] = [60, 60, 120, 72]
    out = p.annotate(frame, res, "latency 1.0s")
    assert out.shape[0] >= frame.shape[0] and out.shape[1] > frame.shape[1]
    assert (out[0, 0] == 255).all()                                           # plain white prediction sheet on the left
    pw = out.shape[1] - frame.shape[1]
    assert (out[0, pw] == 80).all()                                           # no dark top-left overlay over the camera image
    assert p.annotate(frame, None).shape[1] > frame.shape[1]
