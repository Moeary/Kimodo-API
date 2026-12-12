"""Offline LLM2Vec for the pinned SOMA-RP v1.2 preset."""
import hashlib

import torch


def load_encoder(root, device):
    from kimodo.model.llm2vec.llm2vec import LLM2Vec
    from kimodo.model.llm2vec.models.bidirectional_llama import LlamaBiModel
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(root / "mntp"), local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model, state = LlamaBiModel.from_pretrained(
        str(root / "base"), dtype=torch.bfloat16, local_files_only=True, output_loading_info=True
    )
    if any(state.get(key) for key in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise ValueError("Incomplete Llama model")
    # LLM2Vec selects its text template by this name, including with a local checkpoint.
    base = "meta-llama/Meta-Llama-3-8B-Instruct"
    model.config._name_or_path = base
    for name in ("mntp", "supervised"):
        path = root / name
        model = PeftModel.from_pretrained(model, str(path), local_files_only=True)
        expected = load_file(str(path / "adapter_model.safetensors"), device="cpu")
        actual = get_peft_model_state_dict(model, save_embedding_layers=False)
        if len(actual) != 448 or actual.keys() != expected.keys():
            raise ValueError(f"Unexpected adapter keys in {name}")
        if any(not torch.equal(actual[key], src) for key, src in expected.items()):
            raise ValueError(f"Adapter tensor mismatch in {name}")
        del expected, actual
        if name == "mntp":
            model = model.merge_and_unload()
    model.config._name_or_path = base
    return LLM2Vec(model=model, tokenizer=tokenizer).eval().requires_grad_(False).to(device)


class TextEncoder:
    """Cache only a digest and the FP32 token. Worker access is serialized."""

    def __init__(self, root, device, capacity=128):
        from collections import OrderedDict

        self.encoder = load_encoder(root, device)
        self.device = device
        self.capacity = capacity
        self.tokens = OrderedDict()

    def __call__(self, texts):
        if len(texts) != 1:
            raise ValueError("Only batch size one is supported")
        key = hashlib.sha256(texts[0].encode()).digest()
        if key not in self.tokens:
            token = self.encoder.encode(
                texts, batch_size=1, show_progress_bar=False, device=self.device
            ).detach().float().cpu()
            if token.shape != (1, 4096) or not torch.isfinite(token).all() or not token.norm():
                raise ValueError("Invalid LLM2Vec token")
            value = token.reshape(1, 1, 4096)
            if not self.capacity:
                return value, [1]
            self.tokens[key] = value
            if len(self.tokens) > self.capacity:
                self.tokens.popitem(last=False)
        self.tokens.move_to_end(key)
        return self.tokens[key], [1]
