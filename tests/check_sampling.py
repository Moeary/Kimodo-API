"""Compare the FP32 graph with the pinned reference on exactly the same token and noise."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from kimodo_api import FPS, MODEL
from kimodo_api.engine import configure_offline, select_device
from kimodo_api.protocol import MotionRequest
from kimodo_api.weights import ASSETS, verify, weights_path


def keyframes(n):
    pose = np.zeros((2, 77, 3), dtype=np.float32)
    pose[:, 0, 1] = [0.1, 0.25]
    pose[:, 8, 2] = [-0.25, -0.15]
    return [{
        "type": "fullbody", "frame_indices": [0, n - 1],
        "root_positions": [[0, 1, 0], [0.3, 1, 0.2]], "local_joints_rot": pose.tolist(),
    }]


def compare(model, rep, token, request, reference):
    import torch
    from kimodo.constraints import load_constraints_lst
    from kimodo_api.sampling import sample

    dev = reference.device
    ref_token = token.to(dev)
    n, k = request.frames, request.steps
    initial = torch.randn((1, n, 369), generator=torch.Generator().manual_seed(request.seed))
    constraints = load_constraints_lst(
        [key.model_dump(exclude_none=True) for key in request.constraints], rep.skeleton
    )
    pad = torch.ones((1, n), dtype=torch.bool, device=dev)
    text_pad = torch.ones((1, 1), dtype=torch.bool, device=dev)
    heading = torch.zeros(1, device=dev)
    count = torch.tensor([k], device=dev)
    mask = observed = None
    if constraints:
        observed, mask = rep.create_conditions_from_constraints_batched(
            constraints, torch.tensor([n]), to_normalize=True, device="cpu"
        )
        observed, mask = observed.to(dev), mask.long().to(dev)
    expected = initial.to(dev)
    start = time.perf_counter()
    for i in reversed(range(k)):
        expected = reference.denoising_step(
            expected, pad, ref_token, text_pad, torch.tensor([i], device=dev),
            heading, mask, observed, count, [2.0, 2.0],
        )
    expected = expected.cpu()
    midpoint = time.perf_counter()
    actual = sample(model, rep, token, request, constraints, lambda *_: None)
    stop = time.perf_counter()

    def joints(motion):
        decoded = rep.inverse(motion[0], is_normalized=True, return_numpy=False)
        return rep.skeleton.output_to_SOMASkeleton77(decoded)["posed_joints"]

    error_mm = (joints(expected) - joints(actual)).norm(dim=-1) * 1000
    if not torch.isfinite(error_mm).all():
        raise AssertionError("Non-finite joint error")
    return {
        "frames": n, "steps": k, "constrained": bool(constraints),
        "reference_ms": round(1000 * (midpoint - start), 2),
        "api_ms": round(1000 * (stop - midpoint), 2),
        "mean_mm": float(error_mm.mean()), "max_mm": float(error_mm.max()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--token", type=Path, help="Local FP32 NPY token from the pinned LLM2Vec preset")
    parser.add_argument("--device", choices=["auto", "cuda", "ascend", "cpu"], default="auto")
    parser.add_argument("--seconds", type=int, choices=range(1, 11), default=3)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--reference", choices=["same", "cpu"], default="same")
    args = parser.parse_args()
    root = weights_path()
    configure_offline(root)
    import torch
    from kimodo import load_model
    from kimodo.motion_rep import KimodoMotionRep
    from kimodo.skeleton import SOMASkeleton30
    from kimodo.sanitize import sanitize_texts

    from kimodo_api.encoder import TextEncoder

    _, dev = select_device(args.device)
    for name, info in ASSETS[MODEL]["files"].items():
        verify(root / MODEL / name, info)
    prompt = "A person walks."
    if args.token:
        vector = np.load(args.token, allow_pickle=False)
        if vector.size != 4096 or vector.dtype != np.float32 or not np.isfinite(vector).all():
            raise ValueError("Expected one finite FP32 token of dimension 4096")
        token = torch.from_numpy(vector.reshape(1, 1, 4096))
    else:
        from kimodo_api.weights import prepare

        prepare(root)
        encoder = TextEncoder(root / "encoder", "cpu")
        with torch.inference_mode():
            token, _ = encoder(sanitize_texts([prompt]))
        del encoder
    model = load_model(MODEL, device=dev, text_encoder=lambda _: (token, [1]))
    reference = model if args.reference == "same" else load_model(
        MODEL, device="cpu", text_encoder=lambda _: (token, [1])
    )
    rep = KimodoMotionRep(SOMASkeleton30(), FPS, str(root / MODEL / "stats/motion"))
    print(json.dumps({"torch": torch.__version__, "device": dev, "reference": str(reference.device), "token": "npy" if args.token else "cpu"}))
    with torch.inference_mode():
        for keys in ([], keyframes(FPS * args.seconds)):
            req = MotionRequest(
                prompt=prompt, seed=42, duration=args.seconds, steps=args.steps, constraints=keys
            )
            for i in range(args.repeat + 1):
                print(json.dumps({"warmup": i == 0, **compare(model, rep, token.to(dev), req, reference)}), flush=True)


if __name__ == "__main__":
    main()
