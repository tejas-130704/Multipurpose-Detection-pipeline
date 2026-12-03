"""Offline tests for Employee (desk) zones, state machine, prompt parser, store, and FastAPI/WebSocket flow."""
import json
import os
import tempfile
import time
from types import SimpleNamespace as D

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from pipelines.desk.prompt import parse as parse_desk
from pipelines.desk.state import DeskState, local_day
from pipelines.desk.zones import MaskCache, assign, order_polygon, validate_areas
from server.desk_store import DeskStore, source_key


def test_zones_overlap_concave_bowtie_and_assignment():
    # Bow-tie 4 clicks (crossed edges) -> auto-ordered to a valid square
    bow = order_polygon([[0.1, 0.1], [0.5, 0.5], [0.5, 0.1], [0.1, 0.5]])
    assert len(bow) == 4
    with pytest.raises(ValueError):
        order_polygon([[0.1, 0.1], [0.5, 0.1], [0.5, 0.5]])
    with pytest.raises(ValueError):
        order_polygon([[0.1, 0.1], [0.1, 0.1], [0.1, 0.1], [0.1, 0.1]])

    # L-shaped concave polygon occupying left half + bottom-right quadrant
    l_shape = [[0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [1.0, 0.5], [1.0, 1.0], [0.0, 1.0]]
    areas = validate_areas([
        {"id": "a1", "name": "Desk 1", "points": [[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]]},
        {"id": "a2", "name": "L-Zone", "points": l_shape},
    ])
    mc = MaskCache()
    masks, _ = mc.get(400, 400, areas)

    # Fully inside a1 -> overlap ~ 1.0; half inside a1 -> ~ 0.5
    from pipelines.desk.zones import box_overlap
    assert box_overlap([0.1, 0.1, 0.4, 0.9], masks["a1"]) == pytest.approx(1.0, abs=0.02)
    assert box_overlap([0.25, 0.25, 0.75, 0.75], masks["a1"]) == pytest.approx(0.5, abs=0.03)
    # Top-right cutout of L-shape is outside; bottom-right is inside
    assert box_overlap([0.6, 0.1, 0.9, 0.4], masks["a2"]) == pytest.approx(0.0, abs=0.02)
    assert box_overlap([0.6, 0.6, 0.9, 0.9], masks["a2"]) == pytest.approx(1.0, abs=0.02)

    # Greedy 1-to-1 assignment + tie-break by confidence
    one_area = validate_areas([{"id": "d1", "name": "D1", "points": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]}])
    m1, _ = MaskCache().get(400, 400, one_area)
    t_low = {"id": 1, "bbox": [0.1, 0.1, 0.4, 0.4], "conf": 0.6}
    t_high = {"id": 2, "bbox": [0.1, 0.1, 0.4, 0.4], "conf": 0.9}
    got = assign([t_low, t_high], one_area, m1, overlap_thr=0.9)
    assert got["d1"]["id"] == 2

    # One person cannot own two overlapping areas simultaneously
    two_areas = validate_areas([
        {"id": "z1", "name": "Z1", "points": [[0.0, 0.0], [0.6, 0.0], [0.6, 1.0], [0.0, 1.0]]},
        {"id": "z2", "name": "Z2", "points": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]},
    ])
    m2, _ = MaskCache().get(400, 400, two_areas)
    p1 = {"id": 10, "bbox": [0.1, 0.1, 0.5, 0.9], "conf": 0.9}
    got2 = assign([p1], two_areas, m2, overlap_thr=0.9)
    assert len(got2) == 1


def test_state_engage_flicker_leave_id_switch_vlm_and_accounting():
    areas = [{"id": "a1", "name": "Desk 1", "points": [[0, 0], [1, 0], [1, 1], [0, 1]]}]
    st = DeskState(areas, tz_name="UTC")
    p1 = {"id": 1, "bbox": [0.1, 0.1, 0.5, 0.5]}
    p1_new_id = {"id": 2, "bbox": [0.1, 0.1, 0.5, 0.5]}
    t0 = 1_700_000_000.0  # 2023-11-14 22:13:20 UTC

    # Candidate appears, flickers out for 0.3s (< 0.5s tolerance) -> engage countdown continues
    st.step(t0, {"a1": p1}, engage_s=2.0, leave_s=3.0, check_s=2.0)
    st.step(t0 + 0.4, {"a1": p1})
    st.step(t0 + 0.7, {})                      # 0.3s dropout
    st.step(t0 + 1.0, {"a1": p1})
    assert st.zones["a1"].status == "VACANT"
    _, checks = st.step(t0 + 2.0, {"a1": p1}, engage_s=2.0, leave_s=3.0, check_s=2.0)
    z = st.zones["a1"]
    assert z.status == "ENGAGED" and z.entries == 1 and z.work_state == "checking"
    assert len(checks) == 1 and checks[0][0] == "a1"

    # VLM -> False (idle) -> timer starts; null leaves red/idle sticky; track ID switch inside leave_s keeps state
    epoch = z.owner_epoch
    st.apply_vlm("a1", epoch, False, t0 + 2.1)
    assert z.work_state == "idle" and z.idle_episodes == 1
    st.step(t0 + 2.5, {})                      # brief absence (< leave_s)
    st.step(t0 + 2.9, {"a1": p1_new_id})       # tracker re-issued id=2
    assert z.status == "ENGAGED" and z.owner_track_id == 2 and z.work_state == "idle"
    st.apply_vlm("a1", epoch, None, t0 + 4.1)  # null -> sticky!
    assert z.work_state == "idle"
    st.step(t0 + 4.5, {"a1": p1_new_id})
    assert z.current_idle_s == pytest.approx(2.4, abs=0.05)

    # VLM -> True (working) -> resets idle timer
    st.apply_vlm("a1", epoch, True, t0 + 4.6)
    assert z.work_state == "working" and z.current_idle_s == 0.0

    # Safety timeout: no valid answer for max(10, 4*2) = 10s -> unverified
    t = t0 + 5.0
    while t <= t0 + 15.0:
        st.step(t, {"a1": p1_new_id}, engage_s=2.0, leave_s=3.0, check_s=2.0)
        t += 0.4
    assert z.work_state == "unverified"

    # Gap rule: dt > 0.5s adds nothing
    before_obs = st.observed_s
    st.step(t + 2.0, {"a1": p1_new_id})
    assert st.observed_s == pytest.approx(before_obs)

    # Time accounting invariant: present == working + idle + unverified
    assert z.present_s == pytest.approx(z.working_s + z.idle_s + z.unverified_s, abs=1e-6)

    # Leave grace >= 3.0s -> VACANT
    st.step(t + 2.4, {})
    st.step(t + 5.5, {})
    assert z.status == "VACANT"

    # Midnight split flushes previous day and resets counters while continuing live tracking
    t_pre = 1_700_006_399.8  # 23:59:59.8 UTC
    t_post = 1_700_006_400.2 # 00:00:00.2 UTC next day
    st2 = DeskState(areas, tz_name="UTC")
    st2.step(t_pre - 1.2, {"a1": p1}, engage_s=0.4)
    st2.step(t_pre - 0.8, {"a1": p1}, engage_s=0.4)
    st2.apply_vlm("a1", st2.zones["a1"].owner_epoch, True, t_pre - 0.7)
    st2.step(t_pre - 0.4, {"a1": p1}, engage_s=0.4)
    st2.step(t_pre, {"a1": p1}, engage_s=0.4)
    assert st2.zones["a1"].working_s == pytest.approx(0.8, abs=1e-6)
    flushed, _ = st2.step(t_post, {"a1": p1}, engage_s=0.4)
    assert flushed is not None and flushed[0] == "2023-11-14"
    assert st2.day == "2023-11-15"
    assert st2.zones["a1"].status == "ENGAGED" and st2.zones["a1"].working_s == pytest.approx(0.4, abs=1e-6)


def test_prompt_parser():
    assert parse_desk('{"working": true}') is True
    assert parse_desk('```json\n{"working": false}\n```') is False
    assert parse_desk('{"working": null}') is None
    for bad in ("not json", "{}", '{"working": "yes"}', '{"working": 1}'):
        with pytest.raises(ValueError):
            parse_desk(bad)


def test_store_layout_additive_upsert_and_csv(tmp_path):
    store = DeskStore(data_dir=str(tmp_path))
    k = source_key("rtsp", "rtsp://admin:secret@192.168.1.5:554/stream")
    assert "secret" not in k
    saved = store.save_layout(k, [{"id": "a1", "name": "Bench A", "points": [[0, 0], [1, 0], [1, 1], [0, 1]]}], {"fps": 15})
    assert len(saved["areas"]) == 1 and store.get_layout(k)["settings"]["fps"] == 15

    day = "2026-12-03"
    store.upsert_delta(day, 10.0, [{"id": "a1", "name": "Bench A", "present_s": 8.0, "working_s": 6.0,
                                     "idle_s": 2.0, "unverified_s": 0.0, "vacant_s": 2.0, "entries": 1,
                                     "idle_episodes": 1, "longest_idle_s": 2.0, "first_seen": 100.0, "last_seen": 110.0}])
    # Simulate server restart & second session additive upsert
    store2 = DeskStore(data_dir=str(tmp_path))
    store2.upsert_delta(day, 5.0, [{"id": "a1", "name": "Bench A", "present_s": 5.0, "working_s": 5.0,
                                    "idle_s": 0.0, "unverified_s": 0.0, "vacant_s": 0.0, "entries": 1,
                                    "idle_episodes": 0, "longest_idle_s": 1.5, "first_seen": 200.0, "last_seen": 205.0}])
    d = store2.get_day(day)
    z = d["zones"][0]
    assert d["observed_s"] == 15.0 and z["present_s"] == 13.0 and z["working_s"] == 11.0
    assert z["entries"] == 2 and z["longest_idle_s"] == 2.0 and z["first_seen"] == 100.0 and z["last_seen"] == 205.0

    csv_text = store2.export_csv(day)
    assert "Bench A" in csv_text and "73.3" in csv_text
    store2.reset_day(day)
    assert store2.get_day(day)["zones"] == []


def test_desk_api_and_ws_zero_history(monkeypatch, tmp_path):
    os.environ["UI_DATA_DIR"] = str(tmp_path)
    from server import adapters, gpu, main as srv_main
    from server.adapters import Desk

    # Stub detector returns one person box inside the left half of frame; stub VLM says working=False then True
    monkeypatch.setattr(gpu, "start_warmup", lambda: None)
    monkeypatch.setattr(gpu.ClassDet, "detect", lambda self, f: [D(bbox=(20, 20, 100, 140), confidence=0.92, class_id=1)])
    answers = iter([False, True, True])
    orig_build = adapters.build

    def fake_build(name, cfg):
        ad = orig_build(name, cfg)
        if isinstance(ad, Desk):
            ad.vlm.prepare = lambda: None
            ad.vlm.infer = lambda img: next(answers, True)
        return ad

    monkeypatch.setattr(adapters, "build", fake_build)

    # Synthetic 160x160 video
    vpath = os.path.join(tempfile.mkdtemp(), "desk.mp4")
    vw = cv2.VideoWriter(vpath, cv2.VideoWriter_fourcc(*"mp4v"), 20, (160, 160))
    for i in range(40):
        vw.write(np.full((160, 160, 3), (i * 5) % 255, np.uint8))
    vw.release()

    with TestClient(srv_main.app) as c:
        up = c.post("/api/upload/video", files=[("files", ("desk.mp4", open(vpath, "rb"), "video/mp4"))]).json()["files"][0]
        snap = c.post("/api/desk/snapshot", json={"source": "video", "value": up}).json()
        assert snap["w"] == 160 and snap["h"] == 160 and snap["preview"].startswith("data:image/jpeg;base64,")

        areas = [{"id": "d1", "name": "Station 1", "points": [[0.0, 0.0], [0.8, 0.0], [0.8, 0.95], [0.0, 0.95]]}]
        assert c.put("/api/desk/layout", json={"key": snap["key"], "areas": areas, "settings": {"fps": 20}}).status_code == 200
        assert len(c.get(f"/api/desk/layout?key={snap['key']}").json()["areas"]) == 1

        with c.websocket_connect("/ws/stream") as ws:
            assert ws.receive_json()["state"] == "idle"
            r = c.post("/api/session/start", json={
                "pipeline": "desk", "source": "video", "value": up,
                "config": {"areas": areas, "fps": 20, "engage_s": 0.1, "check_s": 0.5, "overlap_thr": 80, "persist_video": True},
            })
            assert r.status_code == 200
            hdrs, desk_ev = [], []
            for _ in range(30):
                m = ws.receive()
                if m.get("bytes"):
                    n = int.from_bytes(m["bytes"][:4], "big")
                    hdrs.append(json.loads(m["bytes"][4:4 + n]))
                else:
                    ev = json.loads(m["text"])
                    if ev.get("type") == "desk":
                        desk_ev.append(ev)
                if len(hdrs) >= 5 and desk_ev:
                    break
            assert any(h.get("mode") == "desk" and "meta" in h for h in hdrs)
            assert any(len(h["meta"]["persons"]) == 1 for h in hdrs if h.get("meta"))
            assert c.post("/api/session/stop").json()["state"] == "stopped"

        assert c.get("/api/history").json() == []       # zero history rows written
        day = local_day(time.time())
        an = c.get(f"/api/desk/analytics?day={day}").json()
        assert an["observed_s"] > 0 and len(an["zones"]) == 1
        csv_resp = c.get(f"/api/desk/analytics/export?day={day}")
        assert csv_resp.status_code == 200 and "Station 1" in csv_resp.text
        assert c.delete(f"/api/desk/analytics?day={day}").json()["ok"] is True
        assert c.get(f"/api/desk/analytics?day={day}").json()["zones"] == []
