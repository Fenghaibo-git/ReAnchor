"""Consume audited Qwen3 token records without decoding or truncating them."""

import torch

from .prompt_contract import validate_supervision_prefix


def transform_pretokenized(example, *, max_seq_len, vocab_size, mask_token_id, source_name=None, prompt_contract=None):
    ids = torch.tensor(example["input_ids"], dtype=torch.long)
    mask = torch.tensor(example["loss_mask"])
    if ids.ndim != 1 or mask.shape != ids.shape or not 0 < ids.numel() <= max_seq_len:
        raise ValueError("Pretokenized SFT requires matching, nonempty 1D records within max_seq_len")
    if not torch.all((mask == 0) | (mask == 1)) or not mask.any():
        raise ValueError("loss_mask must be binary with supervised positions")
    if (ids < 0).any() or (ids >= vocab_size).any() or (mask_token_id is not None and (ids == mask_token_id).any()):
        raise ValueError("Pretokenized input contains invalid or diffusion-mask tokens")
    if prompt_contract is not None:
        validate_supervision_prefix(ids, mask, prompt_contract)
    labels = ids.masked_fill(~mask.bool(), -100)
    return [{"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels}]
