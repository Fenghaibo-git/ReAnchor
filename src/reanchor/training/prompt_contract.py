"""Bind pretokenized SFT conditioning to tokenizer exports and inference modes."""

import hashlib
import json


PROFILE = "qwen3_step35_thinking"
HEADER = "<|im_start|>assistant\n"
THINK = "<think>\n"
NO_THINK = "<think>\n\n</think>\n\n"


def tokenizer_backend_sha256(tokenizer):
    if not hasattr(tokenizer, "backend_tokenizer"):
        raise ValueError("Prompt contracts require a fast tokenizer")
    backend = json.loads(tokenizer.backend_tokenizer.to_str())
    # These two fields are mutable per-call batching settings, not tokenization rules.
    backend["padding"] = None
    backend["truncation"] = None
    payload = json.dumps(backend, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def configure_pretokenized_prompt(tokenizer, model_config, profile):
    if profile != PROFILE or model_config.model_type != "qwen3":
        raise ValueError("Unsupported pretokenized prompt profile or model")
    if not isinstance(tokenizer.chat_template, str) or not tokenizer.chat_template:
        raise ValueError("Pretokenized Qwen3 requires an explicit native chat template")
    messages = [{"role": "user", "content": "Prompt contract probe"}]

    def render(thinking):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
        )

    # The original Qwen3 template leaves the opener to the AR model. In this
    # pretokenized SFT source that opener is input, never a supervised target.
    if not render(False).endswith(HEADER + NO_THINK):
        raise ValueError("Source tokenizer must support Qwen3's explicit nonthinking mode")
    if render(True).endswith(HEADER):
        tokenizer.chat_template += (
            "{%- if add_generation_prompt and (enable_thinking is not defined or enable_thinking) -%}"
            "{{- '<think>\\n' -}}{%- endif -%}"
        )
    if not render(True).endswith(HEADER + THINK) or not render(False).endswith(HEADER + NO_THINK):
        raise ValueError("Generation template does not preserve the declared prompt modes")
    contract = {
        "schema": "qwen3-pretokenized-prompt-v1",
        "profile": profile,
        "training_generation_prefix": HEADER + THINK,
        "training_prefix_ids": [
            tokenizer.encode(HEADER + THINK, add_special_tokens=False),
            tokenizer.encode(HEADER + THINK + "\n", add_special_tokens=False),
        ],
        "nonthinking_generation_prefix": HEADER + NO_THINK,
        "nonthinking_prefix_ids": tokenizer.encode(HEADER + NO_THINK, add_special_tokens=False),
        "chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        "tokenizer_backend_sha256": tokenizer_backend_sha256(tokenizer),
        "note": "Thinking mode matches pretokenized training conditioning; nonthinking is an explicit inference mode.",
    }
    model_config.qwen3_bd_prompt = contract
    return contract


def validate_supervision_prefix(ids, mask, contract):
    if contract.get("schema") != "qwen3-pretokenized-prompt-v1" or contract.get("profile") != PROFILE:
        raise ValueError("Invalid pretokenized prompt contract")
    start = int(mask.bool().nonzero()[0, 0])
    if not any(
        start >= len(prefix) and ids[start - len(prefix) : start].tolist() == prefix
        for prefix in contract["training_prefix_ids"]
    ):
        raise ValueError("First supervised token is not conditioned on the declared training prefix")
