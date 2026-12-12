"""Lazy, single-worker Kimodo runtime. All inference is local."""
import os
from pathlib import Path

from . import FPS, MODEL, VERSION
from .weights import availability, prepare, weights_path


class GenerationError(Exception):
    """Safe text that may be returned to the API client."""


def configure_offline(root):
    os.environ.update(
        CHECKPOINT_DIR=str(root), HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false", TORCH_DEVICE_BACKEND_AUTOLOAD="0",
    )


def select_device(preference):
    import torch

    if preference == "cpu":
        return "cpu", "cpu"
    if preference in ("auto", "cuda") and torch.cuda.is_available():
        torch.cuda.set_device(0)
        return "cuda", "cuda:0"
    if preference in ("auto", "ascend") and Path("/dev/davinci_manager").exists():
        import torch_npu  # noqa: F401

        if torch.npu.is_available() and torch.npu.device_count() == 1:
            torch.npu.set_device(0)
            torch.backends.mha.set_fastpath_enabled(False)
            return "ascend", "npu:0"
    raise GenerationError("Requested accelerator unavailable. Check the device, runtime and driver.")


class Engine:
    def __init__(self):
        self.root = weights_path()
        self.preference = os.getenv("KIMODO_DEVICE", "auto")
        self.encoder_device = os.getenv("KIMODO_ENCODER_DEVICE", "auto")
        self.cache_size = int(os.getenv("KIMODO_CACHE_SIZE", "128"))
        if self.preference not in ("auto", "cuda", "ascend", "cpu"):
            raise ValueError("KIMODO_DEVICE must be auto, cuda, ascend or cpu")
        if self.encoder_device not in ("auto", "same", "cpu") or not 0 <= self.cache_size <= 4096:
            raise ValueError("Use auto/same/cpu for the encoder and 0..4096 cached tokens")
        configure_offline(self.root)
        self.model = self.rep = None
        self.backend = "unavailable"
        self.device = None

    def initialize(self):
        self.backend, self.device = select_device(self.preference)
        if self.encoder_device == "auto":
            import torch

            low_vram = self.backend == "cuda" and torch.cuda.mem_get_info()[0] < 20 * (1024 ** 3)
            self.encoder_device = "cpu" if low_vram else "same"
        if self.encoder_device == "same":
            self.encoder_device = self.device

    def info(self):
        return {
            "version": VERSION, "model": MODEL, "fps": FPS, "loaded": self.model is not None,
            "backend": self.backend, "device": self.device, "encoder_device": self.encoder_device,
            **availability(self.root),
        }

    def load(self):
        if self.model is not None:
            return
        if self.device is None:
            raise GenerationError("Accelerator unavailable. Check the selected device and driver.")
        if not all(availability(self.root).values()):
            raise GenerationError("Missing or incomplete checkpoints. Run the weights command.")
        try:
            prepare(self.root)
        except (ValueError, OSError):
            raise GenerationError("Checkpoint verification failed. Run weights --verify.") from None
        import motion_correction  # noqa: F401
        from kimodo import load_model
        from kimodo.motion_rep import KimodoMotionRep
        from kimodo.skeleton import SOMASkeleton30

        from .encoder import TextEncoder

        encoder = TextEncoder(self.root / "encoder", self.encoder_device, self.cache_size)
        model = load_model(MODEL, device=self.device, text_encoder=encoder)
        if str(next(model.denoiser.parameters()).device) != self.device:
            raise GenerationError("Model did not load on the requested device")
        self.rep = KimodoMotionRep(
            skeleton=SOMASkeleton30(), fps=FPS,
            stats_path=str(self.root / MODEL / "stats/motion"),
        )
        self.model = model

    def generate(self, request, report):
        report("loading", 0)
        self.load()
        import torch
        from kimodo.constraints import load_constraints_lst
        from kimodo.sanitize import sanitize_texts

        from .motion import finalize
        from .sampling import sample

        report("encoding", 0)
        with torch.inference_mode():
            text = sanitize_texts([request.prompt])
            if not text[0].strip():
                raise GenerationError("Prompt is empty after normalization")
            token, _ = self.model.text_encoder(text)
            constraints = load_constraints_lst(
                [key.model_dump(exclude_none=True) for key in request.constraints],
                self.rep.skeleton, device="cpu",
            )
            motion = sample(self.model, self.rep, token, request, constraints, report)
            report("finalizing", request.steps)
            return finalize(self.rep, motion, constraints, request)
