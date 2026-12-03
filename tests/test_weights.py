import http.server
import os
import socketserver
import threading

import pytest

from person_detector import Config, weights


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setattr(weights.time, "sleep", lambda s: None)
    payload = os.urandom(2_000_000)
    (tmp_path / "w.pth").write_bytes(payload)

    class Good(http.server.SimpleHTTPRequestHandler):
        def __init__(s, *a, **k): super().__init__(*a, directory=str(tmp_path), **k)
        def log_message(s, *a): pass

    class Truncated(http.server.BaseHTTPRequestHandler):
        def do_GET(s):
            s.send_response(200); s.send_header("Content-Length", "1000"); s.end_headers(); s.wfile.write(b"x" * 10)
        def log_message(s, *a): pass

    servers = {}
    for name, handler in (("good", Good), ("truncated", Truncated)):
        httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        servers[name] = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield servers, payload


def test_download_then_cache(tmp_path, server):
    urls, payload = server
    cfg = Config(models_dir=tmp_path / "m", weights_url=urls["good"] + "/w.pth")
    assert weights.ensure_weights(cfg).read_bytes() == payload
    assert not list(cfg.weights_path.parent.glob("*.part"))
    cfg2 = Config(models_dir=tmp_path / "m", weights_url="http://127.0.0.1:1/never")
    assert weights.ensure_weights(cfg2) == cfg.weights_path   # cached: no network needed


def test_truncated_download_is_rejected_and_leaves_nothing(tmp_path, server):
    urls, _ = server
    cfg = Config(models_dir=tmp_path / "m", weights_url=urls["truncated"] + "/x")
    with pytest.raises(RuntimeError, match="Could not download"):
        weights.ensure_weights(cfg)
    assert not cfg.weights_path.exists() and not list(cfg.weights_path.parent.glob("*.part"))
