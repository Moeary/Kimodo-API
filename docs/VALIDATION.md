# Validation · 0.1.0

These are single-request checks of the pinned model on Linux. They are sensitive to drivers, firmware, PyTorch, system load and storage. See [raw measurements](results.json) and [the Ascend model card](https://huggingface.co/Moear/Kimodo-Ascend).

## FP32 sampler

The input was “A person walks.” at 30 fps, 3 seconds, seed 42, 30 DDIM steps, batch size one, guidance [2, 2]. Both implementations start with the same CPU-generated FP32 noise and the same CPU LLM2Vec vector. We compared free motion and a full-body constraint on frames 0 and 89. [The script](../tests/check_sampling.py) defines the exact pose and timing boundaries. Measurements include copying the sampled tensor to the CPU. They exclude model loading, text encoding, inverse motion conversion, correction and output encoding.

| Linux runtime | Keys | Upstream (ms) | API graph (ms) | Mean / peak vs. upstream on this device (mm) | Mean / peak vs. CPU upstream (mm) |
| --- | --- | ---: | ---: | ---: | ---: |
| CUDA x86-64 · torch 2.8.0+cu128 | none | 480.16 | 344.62 | 4.748 / 14.729 | 0.00862 / 0.02529 |
| CUDA x86-64 | first + last | 466.55 | 388.46 | 0.410 / 1.073 | 0.00159 / 0.01051 |
| Ascend A3 ARM64 · torch 2.12.0+cpu, torch-npu 2.12.0.post3, CANN 9.2.1 | none | 709.04 | 435.08 | 4.744 / 14.712 | 0.00547 / 0.02150 |
| Ascend A3 ARM64 | first + last | 660.35 | 397.93 | 0.410 / 1.081 | 0.00168 / 0.01153 |

Timing uses the median of three measured runs after one warm-up. The separate CPU reference run is for accuracy only. Error is Euclidean position distance over all frames and 77 joints, before MotionCorrection. The CPU model uses the host corresponding to each accelerator.

The optimized graph caches time, text and heading projections. It reuses DDIM coefficients across steps. In free motion the constraint and unconditional predictions coincide, allowing two guidance branches. With constraints all three branches remain active. The service uses explicit exact GELU and keeps the NPU attention layout compatible with the pinned model. PyTorch's fused Transformer path and native NPU activation can produce different values. We prioritize proximity to the CPU reference. **The optimized output can differ visibly from the device-specific upstream output.** The figures above describe these examples only.

## Complete HTTP handler

The [integration check](../tests/check_generation.py) uses FastAPI TestClient, an ephemeral credential, the real BF16 LLM2Vec encoder on the selected device and FP32 generation. It retrieves all three formats, compares JSON coordinates against the NPZ, checks the standard T-pose BVH through the upstream parser and exercises the legacy synchronous BVH route. Inputs follow the settings above. The first case includes file verification, cold model load, first encoding and inference. Subsequent cases reuse the prompt token. These individual observations exclude HTTP transport time.

| Platform | Free, cold (s) | First, 30 joints (s) | First + last, 77 joints (s) | Peak BVH vs NPZ root difference across clips (mm) | Peak rotation difference (°) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CUDA x86-64 | 85.215 | 0.537 | 0.528 | 0.000477 | 0.0000106 |
| Ascend A3 ARM64 | 40.368 | 0.470 | 0.467 | 0.000481 | 0.0000142 |

Across these trials, constrained keyframes in the reloaded BVH matched requested hip positions within 0.000017 mm and local joint rotations within 0.00000038°. This measures the explicit keyframe correction and BVH serialization. It cannot establish natural transitions, ground contact or general motion quality.

## Published image on Ascend 910C

We also ran the [released images](images.json) through a separate deployment check with Docker Compose. The ARM64 service used CANN 9.2.1, the full text encoder on the same chip, and a cold model at the first request. Each row uses the same prompt. These loopback timings include the synchronous HTTP request, MotionCorrection and the complete BVH download. The first request also verifies all 29 weight files.

| Request in run order | Initial call (ms) | Median of next three (ms) |
| --- | ---: | ---: |
| Text, cold start | 52,435.9 | 494.8 |
| Initial pose, 30 joints | 509.4 | 503.2 |
| First and last poses, 77 joints | 508.3 | 503.4 |

[Raw requests and times](https://huggingface.co/Moear/Kimodo-Ascend/blob/main/benchmarks/ghcr.json) · [Reproduction script](https://huggingface.co/Moear/Kimodo-Ascend/blob/main/benchmark.py) · [Motion-to-cloth test](https://github.com/Moeary/Blender-Kimodo-NeDO/blob/main/docs/validation.md)

The CUDA image ran on a CPU-only CI worker for installation and offline startup checks. The CUDA inference measurements above come from a source installation.

## Reproduce

After preparing the environment, native extension and weights as in the [README](../README.en.md), select one idle accelerator. The tests make no model downloads.

```bash
.tools/pixi run --locked test
.tools/pixi run --locked python upstream/MotionCorrection/run_test.py
.tools/pixi run --locked python -m tests.check_generation --output outputs/validation
.tools/pixi run --locked python -m tests.check_sampling --repeat 3
.tools/pixi run --locked python -m tests.check_sampling --reference cpu --repeat 0
```

The sampling check can compute the CPU token directly from the local encoder. To use a previously computed token, append `--token /path/to/walk.npy` to both sampling commands. The measurements used one FP32 array of length 4096 from the same checked LLM2Vec preset. The NPY file SHA-256 was `29f060b9a4894010ccc5368e84cd2467eb3381870f19e71be5aabd55e0064a9c`. The script accepts `--device cuda`, `--device ascend` or `--device cpu`. The CPU reference loads a second copy of the motion network. Allow extra RAM and time for that run.

For ARM64 run these commands in the prepared environment with one visible chip, the driver and CANN libraries mounted. The public Docker runtime does not include tests or model files. The source measurements above used the repository's locked environments, compiled extension and local models. Windows is a separate compatibility path and is excluded from these tables.
