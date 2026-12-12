"""No device, model files or network access required."""
from dataclasses import dataclass
from threading import Event
import time

from fastapi.testclient import TestClient
import pytest

from kimodo_api import FPS, MODEL
from kimodo_api.api import check_bind, create_app
from kimodo_api.jobs import Busy, JobQueue
from kimodo_api.protocol import MotionRequest


@dataclass
class FakeArtifact:
    bvh: bytes = b"HIERARCHY\nROOT Root\nMOTION\n"
    npz: bytes = b"PK\x03\x04"
    parents: tuple = (-1,)
    joints: tuple = (((0, 1, 2),),)


class Engine:
    def __init__(self):
        self.entered, self.resume = Event(), Event()
        self.calls = 0

    def initialize(self):
        pass

    def info(self):
        return {"model": MODEL, "fps": FPS, "loaded": False}

    def generate(self, req, report):
        self.calls += 1
        if req.prompt == "fail":
            raise RuntimeError("private exception content")
        report("encoding", 0)
        if req.prompt == "block":
            self.entered.set()
            self.resume.wait(3)
        for step in range(req.steps):
            report("denoising", step)
        report("finalizing", req.steps)
        return FakeArtifact()


def client(engine, token="", address="127.0.0.1"):
    return TestClient(
        create_app(engine, token=token, host="127.0.0.1"),
        base_url="http://127.0.0.1:18682", client=(address, 55555),
    )


def terminal(http, key):
    for _ in range(100):
        res = http.get(f"/v1/jobs/{key}")
        assert res.status_code == 200
        if res.json()["status"] in ("done", "failed", "cancelled"):
            return res.json()
        time.sleep(0.01)
    raise AssertionError("Job did not complete")


def test_authorization(tmp_path, monkeypatch):
    web = tmp_path / "index.html"
    web.write_text("<html>Kimodo</html>")
    monkeypatch.setattr("kimodo_api.api.WEB", web)
    with pytest.raises(ValueError):
        check_bind("0.0.0.0", "")
    with pytest.raises(ValueError):
        check_bind("::", " ")
    check_bind("::1", "")
    with client(Engine(), "sample", address="192.0.2.1") as http:
        assert http.get("/").status_code == 200
        assert http.get("/health?token=sample").status_code == 401
        assert http.get("/v1/info", headers={"Authorization": "Bearer invalid"}).status_code == 401
        headers = {"Authorization": "Bearer sample"}
        assert http.get("/health", headers=headers).json()["model"] == MODEL
        assert http.post("/v1/generate", json={"prompt": "walk"}).status_code == 401
        assert http.delete("/v1/jobs/x").status_code == 401
    with client(Engine(), address="192.0.2.1") as http:
        assert http.get("/health").status_code == 403
    with client(Engine()) as http:
        assert http.get("/health", headers={"Host": "example.org"}).status_code == 403
        assert http.get("/health", headers={"Origin": "http://example.org"}).status_code == 403
        assert http.get("/health", headers={"Origin": "http://127.0.0.1:18682"}).status_code == 200
        assert http.post("/generate", content="{}").status_code == 415
        assert http.post("/generate", json={}, headers={"Content-Length": "4194305"}).status_code == 413


def test_all_formats_and_legacy():
    payload = {"prompt": "walk", "duration": 1.5, "steps": 7, "seed": 0}
    with client(Engine()) as http:
        assert http.get("/v1/info").json()["loaded"] is False
        response = http.post("/v1/generate", json=payload)
        assert response.status_code == 202
        view = response.json()
        assert view["status"] == "queued" and view["progress"] == 0
        key = view["id"]
        status = terminal(http, key)
        assert status["status"] == "done" and status["progress"] == 1
        assert status["frames"] == 45 and status["step"] == 7 and status["seed"] == 0
        url = f"/v1/jobs/{key}"
        assert http.get(url + "/result").json()["joints"] == [[[0, 1, 2]]]
        assert http.get(url + "/result?format=npz").content.startswith(b"PK")
        assert http.get(url + "/result?format=bvh").content.startswith(b"HIERARCHY")
        assert http.get(url + "/result?format=fbx").status_code == 422
        assert http.delete(url).status_code == 204
        assert http.get(url).status_code == 404
        assert http.post("/generate?format=bvh", json=payload).content.startswith(b"HIERARCHY")
        assert http.post("/generate", json=payload).json()["seed"] == 0
        assert http.post("/generate?format=npz", json=payload).content.startswith(b"PK")


def test_cooperative_and_queued_cancel():
    engine = Engine()
    with client(engine) as http:
        def start():
            return http.post("/v1/generate", json={"prompt": "block"}).json()["id"]

        first = start()
        assert engine.entered.wait(1)
        second = start()
        assert http.get(f"/v1/jobs/{first}/result").status_code == 409
        assert http.delete(f"/v1/jobs/{second}").json()["status"] == "cancelled"
        assert http.delete(f"/v1/jobs/{first}").json()["cancel_requested"]
        engine.resume.set()
        assert terminal(http, first)["status"] == "cancelled"
        assert engine.calls == 1
        assert http.delete(f"/v1/jobs/{first}").status_code == 204


def test_failure_hidden_and_recovery():
    with client(Engine()) as http:
        key = http.post("/v1/generate", json={"prompt": "fail"}).json()["id"]
        status = terminal(http, key)
        assert status["status"] == "failed" and "private" not in status["error"]
        assert http.post("/generate", json={"prompt": "fail"}).status_code == 503
        assert http.post("/generate", json={"prompt": "walk"}).status_code == 200


def test_capacity_and_expiration():
    queue = JobQueue(Engine(), capacity=1, ttl=0.01)
    req = MotionRequest(prompt="walk")
    key = queue.submit(req)["id"]
    with pytest.raises(Busy):
        queue.submit(req)
    queue.delete(key)
    time.sleep(0.02)
    with pytest.raises(KeyError):
        queue.lookup(key)


@pytest.mark.parametrize("change", [
    {"prompt": " "}, {"steps": 1}, {"steps": 101}, {"seed": -1}, {"seed": True},
    {"seed": 4294967296}, {"duration": 0}, {"duration": 11}, {"duration": True},
    {"constraints": "not-a-path"}, {"model": "other"}, {"prompt": "w" * 801},
])
def test_validation(change):
    with client(Engine()) as http:
        response = http.post("/v1/generate", json={"prompt": "private prompt", **change})
        assert response.status_code == 422 and "private prompt" not in response.text


@pytest.mark.parametrize("n", [30, 77])
def test_fullbody(n):
    obj = {
        "type": "fullbody", "frame_indices": [0, 29],
        "root_positions": [[0, 1, 0], [0, 1, 2]], "smooth_root_2d": [[0, 0], [0, 2]],
        "local_joints_rot": [[[0, 0, 0]] * n] * 2,
    }
    MotionRequest(prompt="walk", duration=1, constraints=[obj])
    for change in (
        {"type": "unknown"}, {"frame_indices": [0, 0]}, {"frame_indices": [0, 30]},
        {"local_joints_rot": [[[0, 0, 0]] * 31] * 2}, {"root_positions": []},
        {"smooth_root_2d": [[0, 1]]}, {"root_positions": [[0, 1, 0], [0, 1, float("nan")]]},
    ):
        with pytest.raises(ValueError):
            MotionRequest(prompt="walk", duration=1, constraints=[obj | change])
    with pytest.raises(ValueError):
        MotionRequest(prompt="walk", duration=1, constraints=[obj, obj])
