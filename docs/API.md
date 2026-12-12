# Kimodo HTTP API · v1

The service runs one model on one device. It processes one request at a time. Use the same JSON schema for the Blender-compatible synchronous route and the asynchronous API.

## Authentication and transport

The default address is `http://127.0.0.1:18682`. Only loopback clients with a loopback Host can access a tokenless server. Set `API_TOKEN` or `API_TOKEN_FILE` before starting a non-loopback listener. With authentication enabled every route except the static page `GET /` requires `Authorization: Bearer <token>`. Use a secret file or a process environment variable. Never put credentials in the URL. Preserve Host when proxying same-origin requests. There is no CORS opt-in.

Use `Content-Type: application/json` and Content-Length on POST. The request body limit is 4 MiB. Send UTF-8 JSON numbers and arrays. Paths, uploaded model files and arbitrary Python settings are outside this protocol. Stop a job before abandoning an asynchronous request. Results live in process memory.

| Method | Path | Success |
| --- | --- | --- |
| GET | `/` | Self-contained web client |
| GET | `/health`, `/v1/info` | 200 · Model and runtime metadata |
| POST | `/v1/generate` | 202 · Job snapshot |
| GET | `/v1/jobs/{id}` | 200 · Job snapshot |
| GET | `/v1/jobs/{id}/result?format=json` | 200 · JSON, BVH or NPZ |
| DELETE | `/v1/jobs/{id}` | 202 · Cancellation requested, or 204 · removed |
| POST | `/generate?format=bvh` | 200 · Wait for a result, then release it |

## Generation

```json
{
  "prompt": "A person walks.",
  "duration": 3,
  "steps": 30,
  "seed": 42,
  "constraints": []
}
```

| Field | Type | Rules |
| --- | --- | --- |
| `prompt` | string | Required, 1–800 characters after trimming. English motion descriptions are recommended. |
| `duration` | number | 1–10 seconds, default 4. The server uses Python `round(duration * 30)` frames. |
| `steps` | integer | 2–100 DDIM steps, default 30. Low values are useful for integration tests. |
| `seed` | integer or null | 0–4294967295. Missing or null requests a random value, reported with the job. |
| `constraints` | array | Optional full-body groups. Every frame index must be unique across all groups. |

A group uses `type="fullbody"` and the following arrays in the same order. K counts the selected frames. J is 30 or 77 and must be consistent within each group.

| Field | Shape | Units and convention |
| --- | --- | --- |
| `frame_indices` | K | Zero-based. Select `[0]` for the first frame or `[0, frames - 1]` for both ends. |
| `local_joints_rot` | K × J × 3 | Local rotation vectors in radians, standard SOMA T-pose order. Each vector is its axis multiplied by the angle. |
| `root_positions` | K × 3 | Hip position in metres, Y up. |
| `smooth_root_2d` | K × 2 | Optional smoothed horizontal root path in metres, X and Z. |

Use `SOMASkeleton30().bone_order_names` or `SOMASkeleton77().bone_order_names` in `kimodo.skeleton` to obtain the order. The 30-joint set is a named subset of the full skeleton. For 77-joint input, the model conditions on this subset. MotionCorrection runs on the 30-joint rig. The service expands relaxed hands, then blends the residual rotations and hip positions over up to eight frames on each side of a key. It respects neighbouring keys and restores all specified transforms at the anchor. This can introduce foot sliding or joint strain, especially with physically inconsistent or closely spaced poses.

### Example with the Python standard library

This example sends two complete poses and saves the BVH. Delete the `constraints` field for free motion.

```python
import json
import os
from pathlib import Path
import time
from urllib.request import Request, urlopen

base = "http://127.0.0.1:18682"
headers = {"Content-Type": "application/json"}
if os.getenv("API_TOKEN"):
    headers["Authorization"] = "Bearer " + os.environ["API_TOKEN"]

def call(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    with urlopen(Request(base + path, data, headers, method=method), timeout=120) as response:
        return response.read()

payload = {
    "prompt": "A person takes a step forward.",
    "duration": 3, "steps": 30, "seed": 42,
    "constraints": [{
        "type": "fullbody", "frame_indices": [0, 89],
        "root_positions": [[0, 1, 0], [0, 1, 0.5]],
        "local_joints_rot": [[[0, 0, 0]] * 30 for _ in range(2)],
    }],
}
job = json.loads(call("POST", "/v1/generate", payload))
route = "/v1/jobs/" + job["id"]
try:
    while job["status"] in {"queued", "running"}:
        time.sleep(0.5)
        job = json.loads(call("GET", route))
    if job["status"] != "done":
        raise RuntimeError(job["error"] or job["status"])
    Path("motion.bvh").write_bytes(call("GET", route + "/result?format=bvh"))
finally:
    call("DELETE", route)
```

## Job semantics

```json
{
  "id": "7c6b38b08ae64be4aaeddfb6338708d1",
  "status": "queued",
  "phase": "queued",
  "progress": 0.0,
  "step": 0,
  "total": 30,
  "seed": 42,
  "frames": 90,
  "fps": 30,
  "cancel_requested": false,
  "elapsed_seconds": 0.0,
  "error": null
}
```

Status progresses from `queued` through `running` to `done`, `failed` or `cancelled`. Phases include `loading`, `encoding`, `denoising` and `finalizing`. Progress is an estimate from the worker's completed loop iterations. It reaches 1 only after all outputs are ready. Elapsed time excludes the wait in the queue. An initial request verifies the model files and loads the encoder and denoiser, which can take several minutes.

DELETE immediately cancels queued work. Running work stops cooperatively between stages and denoising steps. A model load, device operation or export already in progress can finish first. A second DELETE on a terminal job frees its results. Queue capacity is eight waiting requests plus one active request. The sixteen most recent terminal jobs are kept for at most 900 seconds. Restarting the process discards the queue, results and prompt cache.

The legacy synchronous route accepts the same payload and `format` parameter. It waits on the same worker and releases results automatically. Allow a generous HTTP timeout for the first run.

## Results and health

* `json` is the default. It contains `model`, `seed`, `fps`, `frames`, `elapsed_seconds`, `parents` (77 indices with a negative root parent) and `joints` (frames × 77 × XYZ in metres).
* `bvh` is UTF-8 text with a Root wrapper and SOMA-77 Hips hierarchy, centimetres, 30 fps and the standard T-pose bind convention. It does not prepend a static frame.
* `npz` is a compressed numeric NumPy archive. Read with `np.load(..., allow_pickle=False)`. Fields include `local_rot_mats`, `global_rot_mats`, `root_positions`, `posed_joints`, `posed_joints_norootpos`, `foot_contacts` and `fps`. The auxiliary `smooth_root_pos`, `global_root_heading` and foot contact labels are predictions from before the final correction.

`/health` and `/v1/info` return `version`, `model`, `loaded`, `fps`, `backend`, `device`, `encoder_device`, `weights_present`, `text_encoder_files_present`, `queue`, `formats`, `constraints` and `motion_correction`. Presence checks filenames and byte lengths. The first load verifies SHA-256. A healthy HTTP process can report missing files or an unavailable device. The model is loaded lazily.

Failures return `{"detail":"..."}`. Common codes are 401 for credentials, 403 for transport or origin policy, 404 for an expired or released job, 409 for a missing result, 411/413/415 for request framing, 422 for invalid JSON fields, 429 for a full queue and 503 for a failed synchronous job. Asynchronous failures appear in `status` and `error`.
