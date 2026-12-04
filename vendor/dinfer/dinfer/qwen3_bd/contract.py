"""Semantics stored in config.json and shared with the training entry point."""

from dataclasses import asdict, dataclass

import torch


@dataclass(frozen=True)
class BDContract:
    mode: str
    block_size: int
    mask_token_id: int
    eos_token_id: int
    schema: str = "qwen3-bd-v1"
    anchor_policy: str = "first_valid_token"
    view_layout: str = "noisy_then_clean"
    label_alignment: str = "same_position"
    anchor_index: int = 0

    def __post_init__(self):
        if any(type(value) is not int for value in (self.block_size, self.mask_token_id, self.eos_token_id)):
            raise ValueError("Block size and special token IDs must be integers")
        if self.schema != "qwen3-bd-v1" or self.mode not in {"bd", "reanchor"}:
            raise ValueError("Unsupported Qwen3 BD contract")
        if self.block_size <= 0 or min(self.mask_token_id, self.eos_token_id) < 0:
            raise ValueError("Block size and token IDs must be valid")
        if self.mask_token_id == self.eos_token_id:
            raise ValueError("Mask and EOS tokens must be different")
        if self.anchor_policy not in {"first_valid_token", "fixed_position"}:
            raise ValueError("Only a single sequence anchor is supported")
        if type(self.anchor_index) is not int or not 0 <= self.anchor_index < self.block_size:
            raise ValueError("The anchor must be in the first diffusion block")
        if self.anchor_policy == "first_valid_token" and self.anchor_index != 0:
            raise ValueError("first_valid_token requires anchor_index=0")
        if self.view_layout != "noisy_then_clean" or self.label_alignment != "same_position":
            raise ValueError("BD requires [noisy, clean] views and same-position labels")

    def to_dict(self):
        return asdict(self)

    def validate_model(self, config):
        if config.model_type != "qwen3":
            raise ValueError("This adapter supports dense Qwen3 checkpoints only")
        if getattr(config, "use_sliding_window", False) or "sliding_attention" in getattr(config, "layer_types", []):
            raise ValueError("Sliding-window checkpoints need a separately validated adapter")
        if max(self.mask_token_id, self.eos_token_id) >= config.vocab_size:
            raise ValueError("Special token ID exceeds the checkpoint vocabulary")
        saved = getattr(config, "qwen3_bd", None)
        if saved is not None and BDContract(**saved).to_dict() != self.to_dict():
            raise ValueError("Requested BD semantics differ from the checkpoint contract")

    @classmethod
    def from_checkpoint(cls, config, tokenizer, *, mode=None, block_size=None, anchor_index=None):
        saved = getattr(config, "qwen3_bd", None)
        if saved is not None:
            contract = cls(**saved)
            if mode is not None and mode != contract.mode:
                raise ValueError("--mode differs from the checkpoint contract")
            if block_size is not None and block_size != contract.block_size:
                raise ValueError("--block_length differs from the checkpoint contract")
            if anchor_index is not None and anchor_index != contract.anchor_index:
                raise ValueError("Anchor differs from the checkpoint contract")
        else:
            if mode is None or block_size is None:
                raise ValueError("Legacy checkpoint: explicitly provide --mode and --block_length")
            mask = tokenizer.mask_token_id
            if mask is None:
                mask = tokenizer.get_vocab().get("<|mask|>")
            if mask is None or tokenizer.eos_token_id is None:
                raise ValueError("Tokenizer must contain a mask token and EOS")
            anchor = 0 if anchor_index is None else anchor_index
            contract = cls(mode, block_size, mask, tokenizer.eos_token_id,
                           anchor_policy="first_valid_token" if anchor == 0 else "fixed_position",
                           anchor_index=anchor)
        if tokenizer.eos_token_id != contract.eos_token_id:
            raise ValueError("Tokenizer EOS differs from the checkpoint contract")
        mask = tokenizer.mask_token_id
        if mask is None:
            mask = tokenizer.get_vocab().get("<|mask|>")
        if mask != contract.mask_token_id:
            raise ValueError("Tokenizer mask token differs from the checkpoint contract")
        contract.validate_model(config)
        return contract

    def inference_mask(self, query_positions, key_positions, *, dtype=torch.float32):
        """Return an additive [1, 1, queries, keys] block-causal mask."""
        q = query_positions.reshape(-1, 1)
        k = key_positions.reshape(1, -1)
        visible = k.div(self.block_size, rounding_mode="floor") <= q.div(self.block_size, rounding_mode="floor")
        if self.mode == "reanchor":
            visible = torch.where(q == self.anchor_index, k == self.anchor_index, visible)
        mask = torch.zeros(visible.shape, device=q.device, dtype=dtype)
        return mask.masked_fill(~visible, float("-inf"))[None, None]
