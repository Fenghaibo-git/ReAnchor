import math
import os
from dataclasses import dataclass, field
from typing import Literal, Optional

from dinfer.qwen3_bd.evaluation import is_authorized_run_path

from veomni.arguments import VeOmniArguments


@dataclass
class ReAnchorTaskConfig:
    input_format: Literal["conversation", "pretokenized"] = "conversation"
    pretokenized_prompt_profile: Optional[Literal["qwen3_step35_thinking"]] = None
    mode: Literal["ar", "bd", "reanchor"] = field(
        default="ar",
        metadata={"help": "Training objective: autoregressive, block diffusion, or ReAnchor."},
    )
    block_size: int = field(default=32, metadata={"help": "Block size for BD/ReAnchor visibility."})
    bd_training_style: Literal["concat_xt_x0", "single_view_debug"] = field(
        default="concat_xt_x0",
        metadata={"help": "BD/ReAnchor dataflow. Reviewer-facing runs should use concat_xt_x0."},
    )
    same_token_labels: bool = field(
        default=True,
        metadata={"help": "Use same-position denoising labels for BD/ReAnchor."},
    )
    view_layout: Literal["noisy_then_clean"] = field(
        default="noisy_then_clean",
        metadata={"help": "Layout of concat BD input views."},
    )
    maskable_region: Literal["answer_only"] = field(
        default="answer_only",
        metadata={"help": "Only completion/answer label positions are eligible for noising."},
    )
    anchor_policy: Literal["first_valid_token", "fixed_position", "block_start_each_block", "block_end_each_block"] = (
        field(
            default="first_valid_token",
            metadata={"help": "Anchor-row policy. Main experiments should use first_valid_token."},
        )
    )
    anchor_index: int = field(
        default=0,
        metadata={"help": "0-based valid-token index used when anchor_policy=fixed_position."},
    )
    anchor_position: Optional[Literal["block_start", "block_end"]] = field(
        default=None,
        metadata={
            "help": "Deprecated alias. block_start maps to first_valid_token; block_end maps to block_end_each_block."
        },
    )
    noise_prob_low: float = field(default=0.3, metadata={"help": "Lower bound for denoising mask probability."})
    noise_prob_high: float = field(default=0.8, metadata={"help": "Upper bound for denoising mask probability."})
    mask_token_id: Optional[int] = field(
        default=151669,
        metadata={"help": "Token used to replace noised target tokens for BD/ReAnchor."},
    )
    force_one_mask: bool = field(
        default=True,
        metadata={"help": "Force at least one noised eligible target token per example when possible."},
    )
    deterministic_noising: bool = field(
        default=True,
        metadata={"help": "Derive denoising RNG from seed and row content for BD/ReAnchor paired audits."},
    )
    noise_sampling: Literal["per_document"] = "per_document"
    noise_epoch_policy: Literal["fixed_per_document", "resample_each_epoch"] = "fixed_per_document"
    use_qwen_mask_dict: bool = field(
        default=True,
        metadata={"help": "Pass Qwen3's custom attention mask as a full/sliding attention dict."},
    )
    mask_dtype: Literal["float32", "bfloat16", "float16", "flex_block_mask"] = field(
        default="float32",
        metadata={"help": "Floating dtype used for additive attention masks."},
    )

    def __post_init__(self) -> None:
        if self.input_format == "pretokenized" and self.pretokenized_prompt_profile != "qwen3_step35_thinking":
            raise ValueError("Pretokenized SFT requires an explicit validated pretokenized_prompt_profile")
        if self.input_format != "pretokenized" and self.pretokenized_prompt_profile is not None:
            raise ValueError("A pretokenized prompt profile cannot be attached to conversation data")
        if self.anchor_position is not None:
            if self.anchor_position == "block_start":
                self.anchor_policy = "first_valid_token"
            elif self.anchor_position == "block_end":
                self.anchor_policy = "block_end_each_block"
            self.anchor_position = None
        if self.block_size <= 0:
            raise ValueError("reanchor.block_size must be positive")
        if self.mode in {"bd", "reanchor"} and self.bd_training_style != "concat_xt_x0":
            raise ValueError("Reviewer-facing BD/ReAnchor requires reanchor.bd_training_style='concat_xt_x0'.")
        if self.mode in {"bd", "reanchor"} and not self.same_token_labels:
            raise ValueError("BD/ReAnchor requires same-position denoising labels.")
        if self.anchor_index < 0:
            raise ValueError("reanchor.anchor_index must be non-negative")
        if not (0.0 <= self.noise_prob_low <= self.noise_prob_high <= 1.0):
            raise ValueError("noise probabilities must satisfy 0 <= low <= high <= 1")
        if self.mode in {"bd", "reanchor"} and self.mask_token_id is None:
            raise ValueError("reanchor.mask_token_id is required for bd/reanchor")
        if self.noise_sampling != "per_document" or self.maskable_region != "answer_only":
            raise ValueError("BD noising requires one probability per document and answer-only masking")
        if self.noise_epoch_policy not in {"fixed_per_document", "resample_each_epoch"}:
            raise ValueError("Unsupported noise_epoch_policy")


@dataclass
class AdamWExecutionConfig:
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    fused: bool = True

    def __post_init__(self) -> None:
        if any(not math.isfinite(value) or not 0 <= value < 1 for value in (self.beta1, self.beta2)):
            raise ValueError("AdamW betas must be finite and in [0, 1)")
        if not math.isfinite(self.eps) or self.eps <= 0 or not isinstance(self.fused, bool):
            raise ValueError("AdamW requires positive finite eps and a boolean fused flag")


@dataclass
class RunPolicy:
    long_run: bool = False
    use_wandb: bool = False
    wandb_entity: str = ""
    wandb_project: str = ""
    wandb_name: str = ""
    wandb_group: str = ""
    wandb_tags: list[str] = field(default_factory=list)
    wandb_run_id: str = ""
    training_contract_sha256: str = ""


@dataclass
class ReAnchorArguments(VeOmniArguments):
    reanchor: ReAnchorTaskConfig = field(default_factory=ReAnchorTaskConfig)
    adamw_execution: AdamWExecutionConfig = field(default_factory=AdamWExecutionConfig)
    run: RunPolicy = field(default_factory=RunPolicy)

    def __post_init__(self) -> None:
        super().__post_init__()
        flex_attention = self.model.ops_implementation.attn_implementation == "flex_attention"
        flex_mask = self.reanchor.mask_dtype == "flex_block_mask"
        if flex_attention != flex_mask or (flex_mask and not self.reanchor.use_qwen_mask_dict):
            raise ValueError(
                "FlexAttention requires attn_implementation=flex_attention and mask_dtype=flex_block_mask"
            )
        if flex_attention and os.environ.get("TORCHDYNAMO_DISABLE") == "1":
            raise ValueError("FlexAttention requires torch.compile; unset TORCHDYNAMO_DISABLE")
        if self.run.long_run:
            import re

            if not re.fullmatch("[0-9a-f]{64}", self.run.training_contract_sha256):
                raise ValueError("Long runs require a frozen training_contract_sha256")

            if not self.run.use_wandb or not self.train.wandb.enable:
                raise ValueError("Long runs require run.use_wandb=true and train.wandb.enable=true")
            for name in ("wandb_entity", "wandb_project", "wandb_name", "wandb_group", "wandb_run_id"):
                if not getattr(self.run, name).strip():
                    raise ValueError(f"Long runs require run.{name}")
            if not self.run.wandb_tags or any(not tag.strip() for tag in self.run.wandb_tags):
                raise ValueError("Long runs require nonempty W&B tags")
            checkpoint = self.train.checkpoint
            periodic = checkpoint.save_steps > 0 or checkpoint.save_epochs > 0
            if checkpoint.manager != "dcp" or not periodic or not checkpoint.save_hf_weights:
                raise ValueError("Long runs require periodic DCP and final HF export")
            if not is_authorized_run_path(checkpoint.output_dir):
                raise ValueError("Long runs require canonical or explicitly authorized checkpoint storage")
        if self.reanchor.mode in {"bd", "reanchor"} and self.train.dyn_bsz:
            raise ValueError("BD/ReAnchor requires train.dyn_bsz=false because masks are not pack-aware.")
        if self.reanchor.mode in {"bd", "reanchor"}:
            if self.train.optimizer.type != "adamw":
                raise ValueError("Qualified BD/ReAnchor training requires AdamW")
            if self.reanchor.noise_epoch_policy == "resample_each_epoch" and self.data.dataloader.num_workers != 0:
                raise ValueError("Epoch-aware noising requires num_workers=0 so epoch updates reach the collator")
            if not self.reanchor.deterministic_noising:
                raise ValueError("Qualified BD/ReAnchor checkpoints require deterministic_noising=true")
            if self.model.lora_config:
                raise ValueError("The integrated BD/ReAnchor runtime requires full model SFT")
            if not self.reanchor.use_qwen_mask_dict:
                raise ValueError("BD/ReAnchor requires an explicit Qwen attention mask dictionary.")
            if self.reanchor.anchor_policy not in {"first_valid_token", "fixed_position"}:
                raise ValueError("The release supports one sequence anchor only.")
            if not 0 <= self.reanchor.anchor_index < self.reanchor.block_size:
                raise ValueError("Anchor must lie in the first block.")
            if self.train.accelerator.ulysses_size != 1:
                raise ValueError("BD two-view collation is not qualified for sequence parallelism.")
