"""Run real offline generation, read the T-pose BVH back and check keyframes."""
import argparse
import io
import json
from pathlib import Path
import secrets
import tempfile
import time

from fastapi.testclient import TestClient
import numpy as np
from scipy.spatial.transform import Rotation

from kimodo_api import FPS
from kimodo_api.api import create_app
from tests.check_sampling import keyframes


def angular_error_deg(actual, expected):
    relative = actual @ np.swapaxes(expected, -1, -2)
    angles = Rotation.from_matrix(relative.reshape(-1, 3, 3)).magnitude()
    return float(np.degrees(angles).max())


def verify(bvh, arrays, payload):
    from kimodo.skeleton import SOMASkeleton30
    from kimodo.skeleton.bvh import parse_bvh_motion

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "motion.bvh"
        path.write_bytes(bvh)
        rotation, root, fps = parse_bvh_motion(str(path))
    rotation, root = rotation.numpy(), root.numpy()
    frames = round(payload["duration"] * FPS)
    assert abs(fps - FPS) < 0.01 and rotation.shape == (frames, 77, 3, 3)
    assert arrays["posed_joints"].shape == (frames, 77, 3)
    assert arrays["foot_contacts"].shape == (frames, 6)
    assert all(np.isfinite(arrays[k]).all() for k in arrays.files)
    root_diff = np.linalg.norm(root - arrays["root_positions"], axis=-1).max()
    rot_diff = angular_error_deg(rotation, arrays["local_rot_mats"])
    stats = {"bvh_max_mm": float(1000 * root_diff), "bvh_max_deg": rot_diff}
    assert root_diff < 1e-4 and rot_diff < 0.05, stats
    for key in payload["constraints"]:
        frames = key["frame_indices"]
        selection = list(range(77))
        if len(key["local_joints_rot"][0]) == 30:
            skeleton = SOMASkeleton30()
            selection = skeleton.get_skel_slice(skeleton.somaskel77)
        wanted = np.array(key["local_joints_rot"]).reshape(-1, 3)
        desired = Rotation.from_rotvec(wanted).as_matrix()
        actual = rotation[frames][:, selection].reshape(-1, 3, 3)
        key_rot = angular_error_deg(actual, desired)
        key_root = np.linalg.norm(root[frames] - key["root_positions"], axis=-1).max()
        stats.update(key_max_mm=float(1000 * key_root), key_max_deg=key_rot)
        assert key_rot < 0.05 and key_root < 1e-4, stats
    return stats


def check(client, title, payload, output):
    response = client.post("/v1/generate", json=payload)
    assert response.status_code == 202, response.text
    url = "/v1/jobs/" + response.json()["id"]
    begin = time.monotonic()
    progress = 0
    while time.monotonic() - begin < 900:
        status = client.get(url).json()
        assert progress <= status["progress"] <= 1
        progress = status["progress"]
        if status["status"] == "done":
            break
        assert status["status"] in ("queued", "running"), status
        time.sleep(0.1)
    else:
        raise TimeoutError("Generation timeout")
    result = client.get(url + "/result").json()
    bvh = client.get(url + "/result?format=bvh").content
    npz = client.get(url + "/result?format=npz").content
    assert bvh.startswith(b"HIERARCHY") and len(result["parents"]) == 77
    assert result["fps"] == FPS and result["seed"] == payload["seed"]
    with np.load(io.BytesIO(npz), allow_pickle=False) as arrays:
        np.testing.assert_allclose(arrays["posed_joints"], result["joints"], atol=1e-6)
        stats = verify(bvh, arrays, payload)
    if output:
        output.mkdir(parents=True, exist_ok=True)
        (output / (title + ".bvh")).write_bytes(bvh)
        (output / (title + ".npz")).write_bytes(npz)
    assert client.delete(url).status_code == 204
    assert client.get(url).status_code == 404
    print(json.dumps({"case": title, "seconds": result["elapsed_seconds"], **stats}), flush=True)


def cases(seconds, steps):
    base = dict(prompt="A person walks.", duration=seconds, steps=steps, seed=42)
    pair = keyframes(seconds * FPS)
    # Include one extra finger joint as a regression check for the 30-to-77 expansion.
    pair[0]["local_joints_rot"][1][19][2] = 0.12
    first = [{"type": "fullbody", "frame_indices": [0], "root_positions": [[0.05, 1.01, -0.05]],
              "local_joints_rot": [[[0, 0.21, 0]] + [[0, 0, 0]] * 29]}]
    return {
        title: dict(base, constraints=keys)
        for title, keys in (("free", []), ("first30", first), ("pair77", pair))
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--seconds", type=int, default=3, choices=range(1, 11))
    cli.add_argument("--steps", type=int, default=30)
    args = cli.parse_args()
    token = secrets.token_urlsafe(24)
    client = TestClient(create_app(token=token), headers={"Authorization": "Bearer " + token})
    payloads = cases(args.seconds, args.steps)
    with client:
        for title, payload in payloads.items():
            check(client, title, payload, args.output)
        legacy = client.post("/generate?format=bvh", json=payloads["pair77"])
        assert legacy.status_code == 200 and legacy.content.startswith(b"HIERARCHY")
        info = client.get("/v1/info").json()
        assert info["loaded"] and info["weights_present"] and info["text_encoder_files_present"]
        print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
