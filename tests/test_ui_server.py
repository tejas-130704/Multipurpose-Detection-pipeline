"""Offline API test (no GPU / VLM): stub adapter, synthetic video, REST + WebSocket + history."""
import os, tempfile, time
os.environ["UI_DATA_DIR"] = tempfile.mkdtemp()
import cv2, numpy as np
from fastapi.testclient import TestClient
from server import adapters, gpu
from server.main import app


class Stub:
    name, error = "ppe", ""
    def __init__(s, cfg): s.n = 0
    def prepare(s): pass
    def detect(s, f): return {"boxes": [{"bbox": [5, 5, 50, 50], "label": "stub"}]}
    def poll(s, f, st, now):
        s.n += 1
        return [{"image": f, "result": {"n": s.n}, "summary": "stub", "latency": 0.1}] if s.n % 5 == 0 else []
    def once(s, img): return {"image": img, "result": {}, "summary": "img", "latency": 0}
    def close(s): pass


def _video(path, n=60):
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (160, 120))
    for i in range(n): w.write(np.full((120, 160, 3), i * 4 % 255, np.uint8))
    w.release()


def test_flow(monkeypatch):
    monkeypatch.setattr(adapters, "build", lambda n, c: Stub(c))
    monkeypatch.setattr(gpu, "start_warmup", lambda: None)
    with TestClient(app) as c:
        assert len(c.get("/api/classes").json()) == 80
        p = os.path.join(tempfile.mkdtemp(), "v.mp4"); _video(p, 90)
        name = c.post("/api/upload/video", files=[("files", ("v.mp4", open(p, "rb"), "video/mp4"))]).json()["files"][0]
        assert c.post("/api/session/start", json={"pipeline": "ppe", "source": "rtsp", "value": "http://x"}).status_code == 400
        with c.websocket_connect("/ws/stream") as ws:
            assert ws.receive_json()["state"] == "idle"
            assert c.post("/api/session/start", json={"pipeline": "ppe", "source": "video", "value": name}).status_code == 200
            assert c.post("/api/session/start", json={"pipeline": "ppe", "source": "video", "value": name}).status_code == 409
            got = set()
            for _ in range(40):
                m = ws.receive()
                got.add("frame" if m.get("bytes") else __import__("json").loads(m["text"]).get("type"))
                if {"frame", "keyframe"} <= got: break
            assert {"frame", "keyframe"} <= got
            c.patch("/api/session/view", json={"view": 1})
            assert c.post("/api/session/stop").json()["state"] == "stopped"
        h = c.get("/api/history").json()
        assert h and h[0]["id"] > h[-1]["id"] or len(h) == 1           # newest first
        assert c.get(f"/api/history/{h[0]['id']}").json()["result"]["n"] >= 5
        assert c.get(h[0]["thumb"]).status_code == 200
        c.delete("/api/history"); assert c.get("/api/history").json() == []
