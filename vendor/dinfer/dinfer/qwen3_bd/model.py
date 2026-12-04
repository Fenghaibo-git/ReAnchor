"""Dense Qwen3 adapter for dInfer using native Transformers SDPA/eager kernels.

The Hugging Face parameter layout is unchanged, including Q/K norms, explicit
head_dim, rotary embeddings and tied output embeddings. Prefix caches contain
only committed clean blocks; every denoising forward owns a temporary cache.
"""

import torch
from torch import nn
from transformers import Qwen3ForCausalLM
from transformers.cache_utils import DynamicCache

from dinfer.qwen3_bd.contract import BDContract


class Qwen3BDModel(nn.Module):
    def __init__(self, model, contract: BDContract):
        super().__init__()
        contract.validate_model(model.config)
        self.model = model
        self.config = model.config
        self.contract = contract

    @property
    def device(self):
        return self.model.device

    @classmethod
    def from_pretrained(cls, path, contract, *, dtype=torch.float32, device="cuda", attention="sdpa"):
        if attention not in {"sdpa", "eager"}:
            raise ValueError("BD masks require a validated SDPA/eager attention backend")
        model, info = Qwen3ForCausalLM.from_pretrained(
            path,
            dtype=dtype,
            attn_implementation=attention,
            local_files_only=True,
            output_loading_info=True,
        )
        if info.get("missing_keys") or info.get("unexpected_keys") or info.get("mismatched_keys"):
            raise ValueError(f"Checkpoint weight loading is incomplete: {info}")
        return cls(model.to(device).eval(), contract)

    @staticmethod
    def copy_prefix(cache):
        if cache is None:
            return None
        # DynamicCache.update concatenates tensors, so this shares immutable
        # prefix storage without reusing mutable cache/layer objects.
        return DynamicCache(ddp_cache_data=[(layer.keys, layer.values) for layer in cache.layers])

    @torch.no_grad()
    def forward(self, input_ids, *, past_key_values=None, use_cache=True, logits_to_keep=0):
        if self.model.dtype == torch.float32:
            if torch.is_autocast_enabled(self.device.type):
                raise ValueError("Disable autocast for the qualified FP32 inference path")
            if self.device.type == "cuda" and torch.backends.cuda.matmul.allow_tf32:
                raise ValueError("Disable TF32 for the qualified FP32 inference path")
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
            raise ValueError("The validated adapter requires one nonempty, unpadded sequence")
        prefix_length = 0 if past_key_values is None else past_key_values.get_seq_length()
        end = prefix_length + input_ids.shape[1]
        if end > self.config.max_position_embeddings:
            raise ValueError("Sequence exceeds max_position_embeddings; no implicit RoPE scaling")
        positions = torch.arange(prefix_length, end, device=input_ids.device)
        keys = torch.arange(end, device=input_ids.device)
        mask = self.contract.inference_mask(positions, keys, dtype=self.model.dtype)
        return self.model(
            input_ids=input_ids,
            position_ids=positions[None],
            attention_mask={"full_attention": mask},
            past_key_values=self.copy_prefix(past_key_values),
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
        )

    @torch.no_grad()
    def prefill(self, input_ids, *, chunk_size=2048):
        block = self.contract.block_size
        if input_ids.shape[1] % block:
            raise ValueError("Only complete clean blocks may be committed to the prefix")
        if chunk_size <= 0 or chunk_size % block:
            raise ValueError("Prefill chunk size must be a positive multiple of block_size")
        cache = None
        for start in range(0, input_ids.shape[1], chunk_size):
            # Prefill only needs K/V. Projecting the whole prefix into the
            # 151K-token vocabulary wastes time and memory at 16K context.
            output = self(input_ids[:, start : start + chunk_size], past_key_values=cache, logits_to_keep=1)
            cache = output.past_key_values
        return cache
