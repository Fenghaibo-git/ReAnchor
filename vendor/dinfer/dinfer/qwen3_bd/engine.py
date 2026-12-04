"""Checkpoint-aware text inference for the qualified native Qwen3 dInfer backend."""

import hashlib
import json
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer

from dinfer.decoding.qwen3_bd import Qwen3BlockDiffusionLLM

from .contract import BDContract
from .evaluation import sha256
from .model import Qwen3BDModel


def inference_manifest():
    package = Path(__file__).resolve().parents[1]
    files = list((package / "qwen3_bd").glob("*.py"))
    files += list((package / "decoding").glob("*.py"))
    files.append(package / "__init__.py")
    return {str(path): sha256(path) for path in sorted(files)}


@dataclass(frozen=True)
class GenerationResult:
    text: str
    token_ids: list[int]
    prompt_tokens: int
    generated_tokens: int
    stop_reason: str
    seconds: float
    denoising_forwards: int
    prefill_forwards: int
    commit_forwards: int

    def to_dict(self):
        return asdict(self)


def resolve_checkpoint(path):
    root = Path(path).expanduser().resolve()
    if (root / "hf_ckpt/config.json").is_file():
        root = root / "hf_ckpt"
    if not (root / "config.json").is_file():
        raise ValueError("Provide an HF export or an explicit global_step_N directory containing hf_ckpt")
    return root


def tokenizer_backend_sha256(tokenizer):
    if not hasattr(tokenizer, "backend_tokenizer"):
        raise ValueError("Prompt contracts require a fast tokenizer")
    backend = json.loads(tokenizer.backend_tokenizer.to_str())
    # Match the training-side contract; batching settings change between calls.
    backend["padding"] = None
    backend["truncation"] = None
    payload = json.dumps(backend, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def render_chat_tokens(tokenizer, config, messages, *, enable_thinking=False):
    if type(enable_thinking) is not bool:
        raise ValueError("enable_thinking must be an explicit boolean")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty list")
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in {"system", "user", "assistant"}:
            raise ValueError("Messages require system, user or assistant roles")
        if not isinstance(message.get("content"), str):
            raise ValueError("Messages require text content")
    if messages[-1]["role"] != "user":
        raise ValueError("The last message must be a user request")
    contract = getattr(config, "qwen3_bd_prompt", None)
    if not isinstance(contract, dict):
        raise ValueError("Checkpoint has no verified prompt contract; use explicitly rendered inputs")
    if contract.get("schema") != "qwen3-pretokenized-prompt-v1" or contract.get("profile") != "qwen3_step35_thinking":
        raise ValueError("Unsupported checkpoint prompt contract")
    template = tokenizer.chat_template
    if not isinstance(template, str) or hashlib.sha256(template.encode()).hexdigest() != contract.get(
        "chat_template_sha256"
    ):
        raise ValueError("Tokenizer template differs from the checkpoint prompt contract")
    if tokenizer_backend_sha256(tokenizer) != contract.get("tokenizer_backend_sha256"):
        raise ValueError("Tokenizer backend differs from the checkpoint prompt contract")
    ids = tokenizer.apply_chat_template(
        messages, tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=enable_thinking
    )
    prefix = contract.get("training_generation_prefix" if enable_thinking else "nonthinking_generation_prefix")
    if not isinstance(prefix, str) or not prefix:
        raise ValueError("Checkpoint has no prefix for the selected thinking mode")
    expected = tokenizer.encode(prefix, add_special_tokens=False)
    saved_ids = contract.get("training_prefix_ids") if enable_thinking else [contract.get("nonthinking_prefix_ids")]
    if not isinstance(saved_ids, list) or expected not in saved_ids:
        raise ValueError("Encoded generation prefix differs from the saved token IDs")
    if not expected or ids[-len(expected) :] != expected:
        raise ValueError("Rendered generation prefix differs from the declared thinking mode")
    return ids


class Qwen3BDInference:
    """Greedy, threshold-parallel BD or ReAnchor@0 inference for one request at a time.

    Requests to the same engine are serialized; each request owns its prefix
    cache. This avoids sharing mutable decoder state between conversations.
    """

    def __init__(self, model, tokenizer, *, threshold=0.95, cache=True, prefill_chunk_size=2048):
        if model.model.dtype != torch.float32:
            raise ValueError("The qualified text inference interface requires float32 weights")
        if model.device.type == "cuda" and torch.backends.cuda.matmul.allow_tf32:
            raise ValueError("Disable torch.backends.cuda.matmul.allow_tf32 for qualified FP32 inference")
        self.model = model
        self.tokenizer = tokenizer
        self.contract = model.contract
        self.decoder = Qwen3BlockDiffusionLLM(
            model,
            threshold=threshold,
            cache=cache,
            prefill_chunk_size=prefill_chunk_size,
            vocab_size=len(tokenizer),
        )
        self._lock = threading.Lock()

    @classmethod
    def from_pretrained(
        cls,
        checkpoint,
        *,
        device="cuda:0",
        mode=None,
        block_size=None,
        threshold=0.95,
        cache=True,
        prefill_chunk_size=2048,
    ):
        checkpoint = resolve_checkpoint(checkpoint)
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
        contract = BDContract.from_checkpoint(config, tokenizer, mode=mode, block_size=block_size)
        runtime = Qwen3BDModel.from_pretrained(checkpoint, contract, dtype=torch.float32, device=device)
        engine = cls(runtime, tokenizer, threshold=threshold, cache=cache, prefill_chunk_size=prefill_chunk_size)
        engine.checkpoint = checkpoint
        return engine

    def _synchronize(self):
        if self.model.device.type == "cuda":
            torch.cuda.synchronize(self.model.device)

    def generate_tokens(self, token_ids, *, max_new_tokens=128):
        if isinstance(token_ids, torch.Tensor):
            prompt = token_ids.clone()
            if prompt.ndim == 1:
                prompt = prompt.unsqueeze(0)
        else:
            if not isinstance(token_ids, (list, tuple)) or not all(type(value) is int for value in token_ids):
                raise ValueError("token_ids must be a sequence of integers")
            prompt = torch.tensor([token_ids], dtype=torch.long)
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a nonnegative integer")
        with self._lock:
            if self.model.model.dtype != torch.float32 or torch.is_autocast_enabled(self.model.device.type):
                raise ValueError("Qualified inference requires FP32 weights with autocast disabled")
            if self.model.device.type == "cuda" and torch.backends.cuda.matmul.allow_tf32:
                raise ValueError("Disable TF32 for qualified FP32 inference")
            self._synchronize()
            started = time.perf_counter()
            output = self.decoder.generate(prompt, gen_length=max_new_tokens)
            self._synchronize()
            elapsed = time.perf_counter() - started
            prompt_length = prompt.shape[-1]
            generated = output[0, prompt_length:].tolist()
            return GenerationResult(
                text=self.tokenizer.decode(generated, skip_special_tokens=True),
                token_ids=generated,
                prompt_tokens=prompt_length,
                generated_tokens=len(generated),
                stop_reason=self.decoder.stop_reason,
                seconds=elapsed,
                denoising_forwards=self.decoder.num_forwards,
                prefill_forwards=self.decoder.num_prefill_forwards,
                commit_forwards=self.decoder.num_commit_forwards,
            )

    def generate_text(self, prompt, *, max_new_tokens=128, rendered=False, enable_thinking=False):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a nonempty string")
        if rendered:
            if enable_thinking:
                raise ValueError("Rendered prompts already select their thinking mode")
            if "<role>HUMAN</role>" in prompt or "<|role_end|>" in prompt:
                raise ValueError("Rendered input uses incompatible LLaDA chat syntax")
            ids = self.tokenizer(prompt, add_special_tokens=False).input_ids
            return self.generate_tokens(ids, max_new_tokens=max_new_tokens)
        return self.chat(
            [{"role": "user", "content": prompt}], max_new_tokens=max_new_tokens, enable_thinking=enable_thinking
        )

    def chat(self, messages, *, max_new_tokens=128, enable_thinking=False):
        ids = render_chat_tokens(self.tokenizer, self.model.config, messages, enable_thinking=enable_thinking)
        return self.generate_tokens(ids, max_new_tokens=max_new_tokens)
