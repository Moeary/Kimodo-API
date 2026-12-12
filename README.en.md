# Kimodo API

[简体中文](README.md) · [Blender add-on](https://github.com/Moeary/Blender-Kimodo-NeDO) · [HTTP API](docs/API.md) · [Measurements](docs/VALIDATION.md) · [Ascend experiments](https://huggingface.co/Moear/Kimodo-Ascend)

Describe a motion in English, optionally set an initial pose or both endpoints, then preview SOMA-77 animation in your browser. Export standard T-pose BVH or NumPy data at 30 fps. The service uses NVIDIA [Kimodo-SOMA-RP-v1.2](https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2) on a single device. It prefers CUDA and also supports an isolated Ascend ARM64 environment.

![Kimodo API motion preview in a browser](docs/web.png)

## Model access

Use a Hugging Face account authorized to download all four checkpoints. Review each model's terms and request any required access before starting.

| Role | Source |
| --- | --- |
| Motion | [NVIDIA Kimodo-SOMA-RP-v1.2](https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2) |
| Language model | [Meta-Llama-3-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) |
| LLM2Vec adapters | [MNTP](https://huggingface.co/McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp) · [Supervised](https://huggingface.co/McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised) |

The repository and images ship without model weights. The [manifest](kimodo_api/assets.json) pins four revisions and SHA-256 digests for 29 files, about 17.55 GB in total. Allow additional storage for the runtime, package cache and temporary files. The downloader verifies existing files and stops on a mismatch, leaving the originals intact. Copy the entire `weights/` directory to transfer a verified set to an offline machine. Never commit model files or credentials.

```bash
git clone https://github.com/Moeary/Kimodo-API.git
cd Kimodo-API
```

## Verified images and performance

The public Ascend image ran on a 910C with Docker Compose. For 90 frames and 30 steps, the first request took **52.44 s** including weight verification and loading the 8B encoder. With the same prompt cached, the median of three loopback requests through the complete BVH download was **494.8 ms** for text, **503.2 ms** for a 30-joint initial pose and **503.4 ms** for both 77-joint endpoints. A new prompt requires encoding. [Hugging Face](https://huggingface.co/Moear/Kimodo-Ascend) hosts the raw data and requests.

The [image manifest](docs/images.json) links the builds and digests. Both images support anonymous pulls. A CPU runner tested the CUDA image's initial install and offline restart. NVIDIA hardware inference used the Pixi source environment. The [Blender integration test](https://github.com/Moeary/Blender-Kimodo-NeDO/blob/main/docs/validation.md) ran Kimodo and [NeDO-API](https://github.com/Moeary/NeDO-API) on separate Ascend cards.

To pin these builds, run `export COMPOSE_FILE=compose.yaml:compose.verified.yaml` in Bash at the repository root. The [Compose override](compose.verified.yaml) selects images by digest. Replace the `image=ghcr.io/…` line below with `image=$(docker compose --profile cuda config --images)` or `image=$(docker compose --profile ascend config --images)` for the chosen backend. Use `unset COMPOSE_FILE` to return to tags.

## NVIDIA CUDA on Linux x86-64

The recommended setup uses the NVIDIA driver, NVIDIA Container Toolkit and Docker Compose v2. Run the Bash commands below as a regular user. Use the same UID, GID and named volume at each step. The examples pull the public images. For a local build, replace the pull with `docker build -f Dockerfile.cuda -t "$image" .` and use `Dockerfile.ascend` on ARM64.

```bash
export KIMODO_UID=$(id -u) KIMODO_GID=$(id -g)
export WEIGHTS_DIR="$PWD/weights"
mkdir -p "$WEIGHTS_DIR"
image=ghcr.io/moeary/kimodo-api:cuda
docker pull "$image"
docker run --rm --user "$KIMODO_UID:$KIMODO_GID" \
  -v kimodo-cuda-runtime:/opt/kimodo/.pixi "$image" init
```

The CUDA launcher image contains the API, selected upstream files, the compiled MotionCorrection module, Pixi and the lockfile. The `init` command downloads the locked Python environment, PyTorch 2.8.0+cu128 and CUDA runtime libraries into the local Docker volume. The first run requires network access. The `weights` and `serve` commands initialize it automatically if needed. Future launches reuse the environment, checking for changes to the lock or manifest. Prepare both the volume and the model files on the target machine before going offline.

```bash
read -rsp 'Hugging Face read token: ' HF_TOKEN
export HF_TOKEN
docker run --rm --user "$KIMODO_UID:$KIMODO_GID" -e HF_TOKEN \
  -v kimodo-cuda-runtime:/opt/kimodo/.pixi \
  -v "$WEIGHTS_DIR:/weights" "$image" weights
unset HF_TOKEN
docker run --rm --network none --user "$KIMODO_UID:$KIMODO_GID" \
  -v kimodo-cuda-runtime:/opt/kimodo/.pixi \
  -v "$WEIGHTS_DIR:/weights:ro" "$image" weights --verify
```

Use `nvidia-smi` to identify an idle GPU. Pick a strong, separate API token and store it securely. Compose passes it as a secret file. The model directory is read-only for inference.

```bash
read -rsp 'Kimodo API bearer token: ' API_TOKEN
export API_TOKEN
export CUDA_DEVICE_ID=0
docker compose --profile cuda up --pull never cuda
```

Visit [the local UI](http://127.0.0.1:18682) and enter the API token. The first generation checks all files again and loads the models, which can take several minutes. Keep `kimodo-cuda-runtime` across restarts. To isolate users or incompatible versions, set `KIMODO_CUDA_VOLUME` and change the matching `-v` arguments above.

## Ascend on Linux ARM64

The Ascend image comes with a separate Pixi environment, PyTorch 2.12.0+cpu and torch-npu 2.12.0.post3. It needs an external driver and CANN installation. We tested A3 with CANN 9.2.1. The ARM64 build of MotionCorrection uses SIMDe. Map one idle physical chip alongside the required management devices. Inside the service, that chip is logical `npu:0`.

```bash
export KIMODO_UID=$(id -u) KIMODO_GID=$(id -g)
export WEIGHTS_DIR="$PWD/weights"
mkdir -p "$WEIGHTS_DIR"
image=ghcr.io/moeary/kimodo-api:ascend
docker pull "$image"
read -rsp 'Kimodo API bearer token: ' API_TOKEN
export API_TOKEN
export CANN_ROOT=/usr/local/Ascend/cann-9.2.1
```

Run the next commands only if you still need to download the models. Model preparation does not require a device.

```bash
read -rsp 'Hugging Face read token: ' HF_TOKEN
export HF_TOKEN
docker run --rm --user "$KIMODO_UID:$KIMODO_GID" -e HF_TOKEN \
  -v "$WEIGHTS_DIR:/weights" "$image" weights
unset HF_TOKEN
docker run --rm --network none --user "$KIMODO_UID:$KIMODO_GID" \
  -v "$WEIGHTS_DIR:/weights:ro" "$image" weights --verify
```

Choose one CANN source.

* For a full host installation, set `export ASCEND_CANN_PATH=/usr/local/Ascend`. The mounted tree should contain `cann-9.2.1/set_env.sh`.
* For a driver-only host, import CANN once from an authorized image already available locally. The import profile has no network access, never pulls an image and only writes an empty volume. Choose a fresh `KIMODO_CANN_VOLUME` to change versions.

```bash
export CANN_IMAGE=quay.io/ascend/vllm-ascend:v0.32.0rc1-a3
docker compose --profile cann-init run --rm cann-init
```

```bash
npu-smi info
read -rp 'Idle physical chip ID: ' ASCEND_DEVICE_ID
export ASCEND_DEVICE_ID
export ASCEND_DEVICE_GID=$(stat -c '%g' "/dev/davinci$ASCEND_DEVICE_ID")
docker compose --profile ascend up --pull never ascend
```

Run only one backend. Both profiles publish to host loopback `127.0.0.1:18682`. For remote access, use `ssh -NT -L 18682:127.0.0.1:18682 user@host` from your workstation. For public access, configure HTTPS and access controls, and preserve Host through your proxy.

## Run from source

Linux requires Git, curl, Bash, a C++ compiler and glibc 2.34 or later on AVX-capable x86-64 or ARM64. The installer checks the Pixi 0.86.0 archive before extracting it locally. The upstream checkout stays pinned to [e1c219c](https://github.com/nv-tlabs/kimodo/tree/e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954). On Ascend use an environment with the matching CANN paths initialized and exactly one chip exposed.

```bash
bash scripts/install-pixi.sh
bash scripts/upstream.sh
.tools/pixi install --locked --all
.tools/pixi run --locked -e build correction
.tools/pixi run --locked test
read -rsp 'Hugging Face read token: ' HF_TOKEN
export HF_TOKEN
.tools/pixi run --locked weights
unset HF_TOKEN
.tools/pixi run --locked weights --verify
.tools/pixi run --locked serve
```

### Windows x64 · experimental CUDA support

Use PowerShell 7.3 or later, Git and a native MinGW-w64 `g++.exe` on PATH. The extension built with w64devkit GCC 13.2.0 and passed the upstream test. Linux remains the recommended deployment path. The Windows environment pins PyTorch 2.14.1+cu126. Keep the checkout path short. To reuse models, point `$env:WEIGHTS_DIR` to a complete directory. To prepare a new directory, run `.\.tools\pixi.exe run --locked hf auth login` followed by `.\.tools\pixi.exe run --locked weights` before verification.

```powershell
pwsh -NoProfile -File scripts/install-pixi.ps1
pwsh -NoProfile -File scripts/upstream.ps1
.\.tools\pixi.exe install --locked --all
.\.tools\pixi.exe run --locked -e build correction
.\.tools\pixi.exe run --locked test
.\.tools\pixi.exe run --locked weights --verify
.\.tools\pixi.exe run --locked serve
```

## Configuration and API

| Variable | Meaning |
| --- | --- |
| `HOST`, `PORT` | The source service defaults to `127.0.0.1` and `18682`. In Compose use `KIMODO_PORT` for the host port. |
| `API_TOKEN`, `API_TOKEN_FILE` | Set one for a non-loopback listener. When enabled, every API call requires `Authorization: Bearer …`. The page itself remains public. |
| `KIMODO_DEVICE` | `auto` checks CUDA first, then a single visible Ascend chip. Explicit choices are `cuda`, `ascend` and `cpu` for diagnostics. An unavailable accelerator is reported as `unavailable`. |
| `KIMODO_ENCODER_DEVICE` | `auto` uses CPU encoding if the selected CUDA device has less than 20 GiB of free VRAM. Override with `same` or `cpu`. CPU encoding needs enough system RAM for the 8B model. |
| `KIMODO_CACHE_SIZE` | In-memory prompt cache size, default 128. Keys are digests of normalized prompts. Set 0 to disable caching. |
| `WEIGHTS_DIR` | Defaults to `weights/` containing `Kimodo-SOMA-RP-v1.2/` and `encoder/{base,mntp,supervised}/`. |

Use `GET /health` to check the model name and `loaded` flag, and `GET /v1/info` for runtime and queue status. Submit to `POST /v1/generate`, poll `GET /v1/jobs/{id}` and retrieve `GET /v1/jobs/{id}/result?format=bvh`. Cancel or release with `DELETE /v1/jobs/{id}`. One worker accepts eight pending requests and retains up to sixteen terminal jobs for 900 seconds.

The following synchronous request works on a tokenless loopback source server and matches older Blender clients. In container mode, use a client that supports bearer authentication.

```bash
curl -f 'http://127.0.0.1:18682/generate?format=bvh' \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"A person walks.","duration":3,"steps":30,"seed":42}' \
  -o walk.bvh
```

The `constraints` array accepts one or more `fullbody` groups. Provide local rotation vectors in radians for 30 or 77 joints and hip positions in metres, Y up. Both endpoints use indices 0 and frame count minus one. After MotionCorrection, remaining position and rotation offsets fade over up to eight adjacent frames. Specify 77 joints to preserve finger poses at the keys. Inconsistent targets can still cause foot sliding or unnatural motion. BVH uses centimetres, a standard T-pose bind convention and no extra rest frame. See the [full request example](docs/API.md) and [timing and accuracy checks](docs/VALIDATION.md).

This project uses the [Apache-2.0 license](LICENSE). Upstream code, checkpoints, drivers and runtime libraries retain their respective terms. See [third-party notices](THIRD_PARTY.md).
