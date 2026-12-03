import json
from types import SimpleNamespace as D
import pytest
from pipelines import get_pipeline, select_pipeline
from pipelines.bottle.inspection import issues, parse_inspection
from pipelines.bottle.tracker import IoUTracker


def test_tracker_keeps_id_and_splits_new():
    tr = IoUTracker()
    a = tr.update([D(bbox=(0, 0, 10, 10), confidence=.9)])[0]
    b = tr.update([D(bbox=(1, 0, 11, 10), confidence=.9), D(bbox=(50, 50, 60, 60), confidence=.8)])
    assert b[0].id == a.id and b[0].hits == 2 and b[1].id != a.id


def test_parse_enforces_rules():
    raw = json.dumps({"cap": {"present": False, "confidence": 2}, "bottle_type": "opaque",
                      "liquid": {"level_percentage": 90}, "label": {"confidence": 0.5, "damaged": "DAMAGED"},
                      "deformation": {"detected": False, "confidence": .1}, "scratches": {"detected": True, "confidence": .8}})
    r = parse_inspection("```json\n" + raw + "\n```")
    assert r["cap"]["confidence"] == 1.0 and r["liquid"]["level_percentage"] is None
    assert r["label"]["status"] == "PRESENT_BUT_NOT_CLEARLY_VISIBLE" and not r["label"]["ocr_required"]
    assert issues(r) == ["no cap", "label unclear", "label damaged", "scratched"]
    with pytest.raises(ValueError):
        parse_inspection("nope")


def test_routing():
    assert select_pipeline(["--id", "1"]).name == "ppe" and get_pipeline(2).name == "bottle"
    with pytest.raises(SystemExit):
        get_pipeline(9)
