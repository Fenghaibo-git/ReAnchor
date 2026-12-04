"""Qwen3 generation with dInfer's block iterator and threshold decoder."""

import torch

from .parallel_strategy import ThresholdParallelDecoder, get_transfer_index_threshold_eager
from .utils import BlockIteratorFactory, TokenArray


class Qwen3BlockDiffusionLLM:
    def __init__(self, model, *, threshold=0.95, cache=True, prefill_chunk_size=2048, vocab_size=None):
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between zero and one")
        self.model = model
        self.contract = model.contract
        self.use_cache = cache
        self.prefill_chunk_size = prefill_chunk_size
        if prefill_chunk_size <= 0 or prefill_chunk_size % self.contract.block_size:
            raise ValueError("prefill_chunk_size must be a positive multiple of the checkpoint block size")
        self.vocab_size = model.config.vocab_size if vocab_size is None else vocab_size
        if (
            not max(self.contract.mask_token_id, self.contract.eos_token_id)
            < self.vocab_size
            <= model.config.vocab_size
        ):
            raise ValueError("Generation vocabulary must contain the special tokens and fit the model")
        self.decoder = ThresholdParallelDecoder(
            temperature=0,
            threshold=threshold,
            mask_id=self.contract.mask_token_id,
            eos_id=self.contract.eos_token_id,
            transfer_index_fn=get_transfer_index_threshold_eager,
        )
        # BlockIterator slices [batch, sequence]; upstream's legacy
        # BlockDiffusionIterator slices the batch dimension instead.
        self.iterator_factory = BlockIteratorFactory(start_block_align=True)
        self.num_forwards = 0
        self.num_prefill_forwards = 0
        self.num_commit_forwards = 0
        self.stop_reason = None

    @torch.no_grad()
    def generate(self, prompt, gen_length=128, block_length=None):
        block_length = self.contract.block_size if block_length is None else block_length
        if block_length != self.contract.block_size:
            raise ValueError("Decoding block size differs from the training contract")
        if prompt.ndim != 2 or prompt.shape[0] != 1 or prompt.shape[1] == 0:
            raise ValueError("Use one nonempty, unpadded prompt per request")
        if gen_length < 0:
            raise ValueError("gen_length must be nonnegative")
        if prompt.dtype not in (torch.int32, torch.int64):
            raise ValueError("Prompt token IDs must be integers")
        self.num_forwards = 0
        self.num_prefill_forwards = 0
        self.num_commit_forwards = 0
        self.stop_reason = None
        if (prompt == self.contract.mask_token_id).any():
            raise ValueError("A prompt must not contain the diffusion mask token")
        if (prompt < 0).any() or (prompt >= self.vocab_size).any():
            raise ValueError("Prompt contains an out-of-vocabulary token")
        prompt = prompt.to(self.model.device)
        if gen_length == 0:
            self.stop_reason = "length"
            return prompt.clone()
        prompt_length = prompt.shape[1]
        requested_end = prompt_length + gen_length
        aligned_end = (requested_end + block_length - 1) // block_length * block_length
        if aligned_end > self.model.config.max_position_embeddings:
            raise ValueError("Aligned generation exceeds the model context limit")
        x = TokenArray(
            prompt,
            aligned_end - prompt_length,
            self.contract.mask_token_id,
            self.contract.eos_token_id,
            self.model.device,
        )
        prefix_end = prompt_length // block_length * block_length
        cache = (
            self.model.prefill(prompt[:, :prefix_end], chunk_size=self.prefill_chunk_size) if self.use_cache else None
        )
        if self.use_cache:
            self.num_prefill_forwards = (prefix_end + self.prefill_chunk_size - 1) // self.prefill_chunk_size
        for block_id, (location, _) in enumerate(self.iterator_factory.create(x, block_length)):
            self.decoder.block_init(x[:, location.start : location.end], block_id)
            for _ in range(block_length):
                before = (x[:, location.start : location.end] == self.contract.mask_token_id).sum().item()
                if before == 0:
                    break
                if self.use_cache:
                    output = self.model(x[:, location.start : location.end], past_key_values=cache)
                    logits = output.logits
                else:
                    output = self.model(x[:, : location.end], use_cache=False)
                    logits = output.logits[:, location.start : location.end]
                if not torch.isfinite(logits).all():
                    raise RuntimeError("Denoising produced nonfinite model logits")
                logits = logits.clone()
                logits[..., self.contract.mask_token_id] = -float("inf")
                logits[..., self.vocab_size :] = -float("inf")
                # This decoder owns an eager transfer function; it never changes
                # the process-wide compiler stance while handling a request.
                self.decoder.decode(logits, location.start, location.end, x)
                self.num_forwards += 1
                after = (x[:, location.start : location.end] == self.contract.mask_token_id).sum().item()
                if after >= before:
                    raise RuntimeError("Diffusion decoder did not make progress")
            if (x[:, location.start : location.end] == self.contract.mask_token_id).any():
                raise RuntimeError("A block remained masked after its denoising budget")
            generated = x.data[0, prompt_length : min(location.end, requested_end)]
            eos = (generated == self.contract.eos_token_id).nonzero()
            if eos.numel():
                self.stop_reason = "eos"
                return x.data[:, : prompt_length + int(eos[0, 0])].clone()
            if self.use_cache and location.end < aligned_end:
                # Recompute the completed block once: speculative masked K/V
                # must never become the context of the following block.
                cache = self.model(
                    x[:, location.start : location.end], past_key_values=cache, logits_to_keep=1
                ).past_key_values
                self.num_commit_forwards += 1
        self.stop_reason = "length"
        return x.data[:, :requested_end].clone()
