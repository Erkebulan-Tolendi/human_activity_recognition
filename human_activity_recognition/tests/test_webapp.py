"""Checks of the website's API with the real model. Skipped when no trained network is present."""
import io
import struct
import threading
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.data.dataset import load_metadata
from src.predict import available_networks, default_model, make_predictor
from src.utils.config import load_config
from webapp.backend import server
from webapp.backend.engine import VideoInfo, plan_windows

CFG = load_config()
pytestmark = pytest.mark.skipif(not available_networks(CFG), reason="no trained network")


@pytest.fixture(scope="module")
def client():
    with TestClient(server.app) as c:
        for _ in range(300):
            if c.get("/api/health").json()["status"] != "loading":
                break
            time.sleep(.2)
        assert c.get("/api/health").json()["status"] == "ready"
        yield c


@pytest.fixture(scope="module")
def clip():
    """A validation clip, so the test set stays untouched."""
    df = load_metadata(CFG)
    path = df[df["fold"] == CFG["validation"]["holdout_fold"]].path.iloc[0]
    if not cv2.VideoCapture(str(path)).isOpened():
        pytest.skip("dataset not downloaded")
    return path


def make_video(path, n, size=(160, 120)):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, size)
    rng = np.random.default_rng(0)
    background = rng.integers(0, 255, (size[1], size[0], 3), np.uint8)
    for i in range(n):
        out.write(np.roll(background, 2 * i, axis=1))
    out.release()
    return path


def upload(client, name, data, **kw):
    return client.post("/api/predict/video", files={"file": (name, data)}, **kw)


def jpegs(n):
    base = np.random.default_rng(1).integers(0, 255, (120, 160, 3), np.uint8)
    return [cv2.imencode(".jpg", np.roll(base, 2 * i, axis=1))[1].tobytes() for i in range(n)]


def test_website_gives_the_same_scores_as_the_command_line(client, clip):
    web = upload(client, "clip.avi", open(clip, "rb")).json()
    cli = make_predictor(CFG, default_model(CFG))(clip)
    assert web["scores"] == pytest.approx(cli, abs=1e-3)


def test_upload_is_deleted_and_long_video_has_segments(client, tmp_path):
    r = upload(client, "long.avi", make_video(tmp_path / "a.avi", 240).read_bytes())
    body = r.json()
    assert r.status_code == 200 and len(body["segments"]) > 2
    assert body["segments"][-1]["end"] == pytest.approx(8, abs=.05)
    assert sum(body["scores"].values()) == pytest.approx(1, abs=1e-3)
    assert not list(server.state["uploads"].iterdir())


def test_cancelled_analysis_frees_its_slot():
    def slow():
        try:
            for i in range(50):
                time.sleep(.2)
                yield i
        finally:
            closed.append(True)
    closed, events = [], slow()
    worker = threading.Thread(target=lambda: next(events))
    worker.start()
    time.sleep(.05)                                           # the visitor leaves while a segment is computed
    server._finish(events)
    worker.join()
    assert closed == [True]


@pytest.mark.parametrize("name,data,status", [("a.txt", b"x", 415), ("a.mp4", b"", 422), ("a.mp4", b"no video" * 99, 422)])
def test_bad_uploads_get_a_message(client, name, data, status):
    r = upload(client, name, data)
    assert r.status_code == status and len(r.json()["detail"]) > 10


def test_photo_like_video_is_refused(client, tmp_path):
    assert upload(client, "s.avi", make_video(tmp_path / "s.avi", 3).read_bytes()).status_code == 422


def test_oversized_upload_is_refused(client, monkeypatch):
    monkeypatch.setattr(server, "MAX_UPLOAD_MB", 0)
    assert upload(client, "a.mp4", b"0" * 200_000).status_code == 413


def test_frame_sequence(client):
    files = [("frames", (f"{i}.jpg", io.BytesIO(b))) for i, b in enumerate(jpegs(20))]
    assert client.post("/api/predict/frame-sequence", files=files, data={"seconds": "2.5"}).json()["activity"] in CFG["classes"]
    assert client.post("/api/predict/frame-sequence", files=files[:5], data={"seconds": "2.5"}).status_code == 422


def test_live_socket_buffers_then_predicts(client):
    with client.websocket_connect("/ws/live-recognition") as ws:
        assert ws.receive_json()["type"] == "ready"
        for i, b in enumerate(jpegs(30)):
            ws.send_bytes(struct.pack("<d", i * 80.0) + b)
        kinds = []
        while not kinds or kinds[-1] == "buffering":
            message = ws.receive_json()
            kinds.append(message["type"])
        assert kinds[-1] == "prediction" and message["activity"] in CFG["classes"]
        assert server.state["live"] == 1
        ws.close()
        for _ in range(100):                                  # leaving must free the place for the next visitor
            if not server.state["live"]:
                break
            time.sleep(.05)
        assert server.state["live"] == 0


def test_live_socket_refuses_other_websites(client):
    with pytest.raises(Exception):
        with client.websocket_connect("/ws/live-recognition", headers={"origin": "https://example.com"}):
            pass


def test_access_code_protects_everything(client, monkeypatch):
    monkeypatch.setattr(server, "ACCESS_CODE", "123456")
    client.cookies.clear()
    assert client.get("/api/model/info").status_code == 401
    assert client.get("/?code=000000").status_code == 401
    with pytest.raises(Exception):
        with client.websocket_connect("/ws/live-recognition"):
            pass
    assert client.get("/?code=123456").status_code == 200
    assert client.get("/api/model/info").status_code == 200
    client.cookies.clear()


def test_windows_cover_the_whole_video():
    assert plan_windows(VideoInfo(90, 30, 1, 1)) == [(0, 90)]
    for n in (136, 200, 451, 3600):
        w = plan_windows(VideoInfo(n, 30, 1, 1))
        assert w[0][0] == 0 and sum(w[-1]) == n and all(b[0] <= sum(a) for a, b in zip(w, w[1:]))
