"""Tests of local manifests, credential loading and input/output guards."""
import hashlib

import numpy as np
import pytest

from kimodo_api import MODEL, auth, weights


def test_locks_and_local_verification(tmp_path, monkeypatch):
    assert set(weights.ASSETS) == {MODEL, "encoder/base", "encoder/mntp", "encoder/supervised"}
    for asset in weights.ASSETS.values():
        assert len(bytes.fromhex(asset["revision"])) == 20
        for filename, details in asset["files"].items():
            assert ".." not in filename and not filename.startswith("/")
            assert len(bytes.fromhex(details["sha256"])) == 32
            assert details["bytes"] > 0
    fake = {
        MODEL: {"files": {"sample": {"bytes": 3, "sha256": hashlib.sha256(b"123").hexdigest()}}}
    }
    monkeypatch.setattr(weights, "ASSETS", fake)
    assert weights.availability(tmp_path)["weights_present"] is False
    file = tmp_path / MODEL / "sample"
    file.parent.mkdir()
    file.write_bytes(b"123")
    weights.prepare(tmp_path)
    assert weights.availability(tmp_path)["weights_present"]
    file.write_bytes(b"ABC")
    with pytest.raises(ValueError, match="SHA-256"):
        weights.prepare(tmp_path, download=True)
    assert file.read_bytes() == b"ABC"


def test_secret_file(tmp_path, monkeypatch):
    monkeypatch.delenv("API_TOKEN", raising=False)
    path = tmp_path / "test"
    monkeypatch.setenv("API_TOKEN_FILE", str(path))
    with pytest.raises(ValueError):
        auth.read_token()
    path.write_text("sample\n", encoding="ascii")
    assert auth.read_token() == "sample"
    monkeypatch.setenv("API_TOKEN", "env")
    with pytest.raises(ValueError):
        auth.read_token()


def test_keyframe_falloff():
    from scipy.spatial.transform import Rotation
    from kimodo_api.motion import pin_keyframes
    from kimodo_api.protocol import FullBody

    local = np.tile(np.eye(3), (30, 77, 1, 1)).astype(np.float32)
    roots = np.zeros((30, 3), np.float32)
    key = FullBody(
        type="fullbody", frame_indices=[0, 24, 29],
        root_positions=[[1, 0, 0], [0, 0, 1], [0, 0, 2]],
        local_joints_rot=[[[0, 0.4, 0]] * 77] * 3,
    )
    pin_keyframes(local, roots, [key], list(range(30)))
    np.testing.assert_array_equal(roots[key.frame_indices], key.root_positions)
    np.testing.assert_allclose(
        local[key.frame_indices, 19],
        Rotation.from_rotvec([[0, 0.4, 0]] * 3).as_matrix(), atol=1e-6,
    )
    np.testing.assert_allclose(roots[4], [0.5, 0, 0])
    np.testing.assert_allclose(roots[8:16], 0)
    np.testing.assert_allclose(np.linalg.det(local), 1, atol=1e-6)
    assert np.all(np.diff(roots[:9, 0]) < 0)
