import json
import os
import time
from collections import defaultdict
from functools import partial
from pathlib import Path
from typing import Any

import torch
from transformers.modeling_outputs import ModelOutput

from veomni.data import build_chat_template, build_data_transform
from veomni.distributed.clip_grad_norm import veomni_clip_grad_norm
from veomni.models import build_tokenizer
from veomni.ops.batch_invariant_ops import set_batch_invariant_mode
from veomni.trainer.base import BaseTrainer, VeOmniIter
from veomni.utils import helper
from veomni.utils.device import synchronize
from veomni.utils.loss_utils import count_loss_token, mean_global_loss

from .checkpoint_contract import (
    BDCheckpointCallback,
    BDHuggingfaceCallback,
    audit_checkpoint,
    metric_prefix,
    training_contract,
)
from .collator import ReAnchorCollator
from .config import ReAnchorArguments
from .losses import autoregressive_next_token_loss, same_position_denoising_loss
from .observability import BDWandbCallback
from .optimizer import build_bd_optimizer, optimizer_evidence
from .pretokenized import transform_pretokenized
from .prompt_contract import configure_pretokenized_prompt
from .qwen_masking import build_qwen_flex_block_mask


logger = helper.create_logger(__name__)


class ReAnchorTrainer:
    base: BaseTrainer

    def __init__(self, args: ReAnchorArguments):
        self.args = args
        output = Path(args.train.checkpoint.output_dir)
        if args.train.checkpoint.load_path is None:
            metrics = output / "train_metrics.jsonl"
            if (metrics.exists() and metrics.stat().st_size) or any((output / "checkpoints").glob("global_step_*")):
                raise FileExistsError("Existing training evidence requires explicit resume or a new output directory")
        self.base = BaseTrainer.__new__(BaseTrainer)
        self.base.args = args

        self.base._setup()
        if args.train.enable_full_determinism:
            # warn_only=True leaves fused SDPA backward nondeterministic.
            # The qualified replay path must select deterministic kernels or fail.
            torch.use_deterministic_algorithms(True, warn_only=False)
        self.base._build_model()
        self.base._freeze_model_module()
        self._build_model_assets()
        self._build_data_transform()
        self.base._build_dataset()
        self._build_collate_fn()
        self.base._build_dataloader()
        self.base._build_parallelized_model()
        self._build_optimizer()
        self.base._build_lr_scheduler()
        self.base._build_training_context()
        self.base._init_callbacks()
        import torch.distributed as dist

        contracts = [training_contract(args, self.base.model_config) if dist.get_rank() == 0 else None]
        dist.broadcast_object_list(contracts, src=0)
        self.base.bd_training_contract = contracts[0]
        if args.run.long_run and self.base.bd_training_contract["sha256"] != args.run.training_contract_sha256:
            raise ValueError("Training contract differs from the frozen long-run preflight")
        self.base.checkpointer_callback = BDCheckpointCallback(self.base)
        if args.reanchor.mode in {"bd", "reanchor"}:
            self.base.hf_ckpt_callback = BDHuggingfaceCallback(self.base)
        if args.run.use_wandb:
            self.base.wandb_callback = BDWandbCallback(self.base)

    def _build_optimizer(self) -> None:
        if self.args.reanchor.mode == "ar":
            self.base._build_optimizer()
            return
        import torch.distributed as dist
        from dinfer.qwen3_bd.evaluation import atomic_json

        self.base.optimizer = build_bd_optimizer(self.base.model, self.args.train.optimizer, self.args.adamw_execution)
        evidence = optimizer_evidence(self.base.optimizer, self.args.train.optimizer, self.args.adamw_execution)
        if dist.get_rank() == 0:
            atomic_json(Path(self.args.train.checkpoint.output_dir) / "optimizer_resolved.json", evidence)

    def _build_model_assets(self) -> None:
        args: ReAnchorArguments = self.base.args
        model_config = self.base.model_config
        self.base.tokenizer = build_tokenizer(args.model.tokenizer_path)
        if args.reanchor.mode in {"bd", "reanchor"}:
            from dinfer.qwen3_bd.contract import BDContract

            contract = BDContract.from_checkpoint(
                model_config,
                self.base.tokenizer,
                mode=args.reanchor.mode,
                block_size=args.reanchor.block_size,
                anchor_index=args.reanchor.anchor_index,
            )
            if args.reanchor.mask_token_id != contract.mask_token_id:
                raise ValueError("Training mask_token_id does not match the tokenizer.")
            # Both DCP model assets and HF exports retain the same semantics.
            model_config.qwen3_bd = contract.to_dict()
            self.base.model.config.qwen3_bd = contract.to_dict()
        if args.reanchor.input_format == "pretokenized":
            configure_pretokenized_prompt(self.base.tokenizer, model_config, args.reanchor.pretokenized_prompt_profile)
            self.base.model.config.qwen3_bd_prompt = model_config.qwen3_bd_prompt
            # No conversation transform runs on these records. A generic
            # ChatTemplate asset would silently overwrite the actual contract.
            self.base.model_assets = [model_config, self.base.tokenizer]
            self.base.chat_template = None
        elif args.data.data_type == "plaintext":
            self.base.model_assets = [model_config, self.base.tokenizer]
            self.base.chat_template = None
        else:
            self.base.chat_template = build_chat_template(args.data.chat_template, self.base.tokenizer)
            self.base.model_assets = [model_config, self.base.chat_template]

    def _build_data_transform(self) -> None:
        args: ReAnchorArguments = self.base.args
        if args.reanchor.input_format == "pretokenized":
            self.base.data_transform = partial(
                transform_pretokenized,
                max_seq_len=args.data.max_seq_len,
                vocab_size=len(self.base.tokenizer),
                mask_token_id=args.reanchor.mask_token_id,
                prompt_contract=self.base.model_config.qwen3_bd_prompt,
            )
            return
        if args.data.data_type == "plaintext":
            self.base.data_transform = build_data_transform(
                args.data.data_type,
                tokenizer=self.base.tokenizer,
                max_seq_len=args.data.max_seq_len,
                text_keys=args.data.text_keys,
            )
        else:
            self.base.data_transform = build_data_transform(
                args.data.data_type,
                tokenizer=self.base.tokenizer,
                chat_template=self.base.chat_template,
                max_seq_len=args.data.max_seq_len,
                text_keys=args.data.text_keys,
            )

    def _build_collate_fn(self) -> None:
        args: ReAnchorArguments = self.base.args
        tokenizer = self.base.tokenizer
        pad_token_id = tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = tokenizer.eos_token_id
        if pad_token_id is None:
            raise ValueError("Tokenizer must define pad_token_id or eos_token_id.")

        self.base.collate_fn = ReAnchorCollator(
            mode=args.reanchor.mode,
            max_seq_len=args.data.max_seq_len,
            pad_token_id=pad_token_id,
            block_size=args.reanchor.block_size,
            anchor_policy=args.reanchor.anchor_policy,
            anchor_index=args.reanchor.anchor_index,
            mask_token_id=args.reanchor.mask_token_id,
            noise_prob_low=args.reanchor.noise_prob_low,
            noise_prob_high=args.reanchor.noise_prob_high,
            force_one_mask=args.reanchor.force_one_mask,
            deterministic_noising=args.reanchor.deterministic_noising,
            noise_epoch_policy=args.reanchor.noise_epoch_policy,
            use_qwen_mask_dict=args.reanchor.use_qwen_mask_dict,
            mask_dtype=args.reanchor.mask_dtype,
            seed=args.train.seed,
        )

    def on_train_begin(self) -> None:
        load_path = self.args.train.checkpoint.load_path
        if load_path is not None and self.args.reanchor.mode in {"bd", "reanchor"}:
            audit_checkpoint(load_path, self.base.bd_training_contract)
        self.base.on_train_begin()
        if load_path is not None:
            import torch.distributed as dist

            if dist.get_rank() == 0:
                # A resumed run may use a new evidence directory. Preserve the
                # exact completed metric prefix before appending new steps.
                step = self.base.state.global_step
                prefix, _ = metric_prefix(load_path, step)
                target = Path(self.args.train.checkpoint.output_dir) / "train_metrics.jsonl"
                if target.exists() and target.read_text().strip():
                    existing = [json.loads(line) for line in target.read_text().splitlines()]
                    if existing != prefix:
                        raise ValueError("Output metrics do not end exactly at the resume checkpoint.")
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in prefix))
            dist.barrier()

    def on_train_end(self) -> None:
        self.base.on_train_end()
        if self.args.run.use_wandb:
            self.base.wandb_callback.finish()

    def on_epoch_begin(self) -> None:
        self.base.collate_fn.set_epoch(self.base.state.epoch)
        self.base.on_epoch_begin()

    def on_epoch_end(self) -> None:
        self.base.on_epoch_end()

    def on_step_begin(self, micro_batches=None) -> None:
        self.step_started = time.monotonic()
        self.base.on_step_begin(micro_batches=micro_batches)

    def on_step_end(self, loss=None, loss_dict=None, grad_norm=None) -> None:
        import torch.distributed as dist

        values = torch.tensor(
            [float(loss), float(self.base.micro_batches_token_len["foundation_tokens"])],
            device=self.base.device,
            dtype=torch.float64,
        )
        dist.all_reduce(values)
        if dist.get_rank() == 0:
            record = {
                "step": self.base.state.global_step,
                "epoch": self.base.state.epoch,
                "loss": values[0].item() / dist.get_world_size(),
                "eligible_tokens": int(values[1].item()),
                "learning_rate": self.base.optimizer.param_groups[0]["lr"],
            }
            output = Path(self.args.train.checkpoint.output_dir)
            output.mkdir(parents=True, exist_ok=True)
            with (output / "train_metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            self.base.bd_step_record = record
            from dinfer.qwen3_bd.evaluation import atomic_json

            with (output / "step_timing.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(
                    json.dumps({"step": record["step"], "seconds": time.monotonic() - self.optimizer_step_started})
                    + "\n"
                )
            atomic_json(output / "heartbeat.json", {"step": record["step"], "time": time.time(), "pid": os.getpid()})
        self.base.on_step_end(loss=loss, loss_dict=loss_dict, grad_norm=grad_norm)

    def _compute_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        mode = self.args.reanchor.mode
        if mode == "ar":
            return autoregressive_next_token_loss(logits, labels)
        if mode in {"bd", "reanchor"}:
            noisy_logits = logits[:, : labels.size(1), :].contiguous()
            return same_position_denoising_loss(noisy_logits, labels)
        raise ValueError(f"Unsupported mode: {mode}")

    def forward_backward_step(self, micro_batch: dict[str, Any]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        micro_batch = self.base.preforward(micro_batch)
        labels = micro_batch.pop("labels")
        qwen_attention_mask = micro_batch.pop("qwen_attention_mask", None)
        if (
            qwen_attention_mask is None
            and self.args.reanchor.use_qwen_mask_dict
            and self.args.reanchor.mask_dtype == "flex_block_mask"
        ):
            qwen_attention_mask = build_qwen_flex_block_mask(
                mode=self.args.reanchor.mode,
                attention_mask=micro_batch["attention_mask"],
                block_size=self.args.reanchor.block_size,
                anchor_policy=self.args.reanchor.anchor_policy,
                anchor_index=self.args.reanchor.anchor_index,
            )
        if qwen_attention_mask is not None:
            micro_batch["attention_mask"] = qwen_attention_mask
        micro_batch.pop("clean_input_ids", None)
        micro_batch.pop("noisy_input_ids", None)
        micro_batch.pop("target_mask", None)
        micro_batch.pop("block_ids", None)
        if self.args.reanchor.mode in {"bd", "reanchor"}:
            # Clean-view hidden states provide context but never enter the
            # objective. Avoid projecting them into the full vocabulary.
            micro_batch["logits_to_keep"] = torch.arange(labels.size(1), device=labels.device)

        with self.base.model_fwd_context, set_batch_invariant_mode(self.args.train.enable_batch_invariant_mode):
            outputs: ModelOutput = self.base.model(**micro_batch, use_cache=False)

        loss_mean = self._compute_loss(outputs.logits, labels)
        loss_dict = mean_global_loss(
            loss_mean,
            self.base.micro_batch_token_len,
            self.base.micro_batches_token_len,
        )
        loss = torch.stack(list(loss_dict.values())).sum()

        with self.base.model_bwd_context, set_batch_invariant_mode(self.args.train.enable_batch_invariant_mode):
            loss.backward()

        del micro_batch
        return loss, loss_dict

    def train_step(self, data_iterator: Any) -> None:
        self.optimizer_step_started = time.monotonic()
        args: ReAnchorArguments = self.base.args
        self.base.state.global_step += 1
        micro_batches = next(data_iterator)
        self.on_step_begin(micro_batches=micro_batches)
        synchronize()

        total_loss = 0.0
        total_loss_dict = defaultdict(int)
        self.base.micro_batches_token_len = count_loss_token(micro_batches)
        num_micro_steps = len(micro_batches)

        for micro_step, micro_batch in enumerate(micro_batches):
            self.base.model_reshard(micro_step, num_micro_steps)
            self.base._configure_hsdp_allreduce(micro_step, num_micro_steps)
            self.base.micro_batch_token_len = count_loss_token(micro_batch)
            loss, loss_dict = self.forward_backward_step(micro_batch)
            total_loss += loss.item()
            for key, value in loss_dict.items():
                total_loss_dict[key] += value.item()

        grad_norm = veomni_clip_grad_norm(self.base.model, args.train.optimizer.max_grad_norm)
        self.base.optimizer.step()
        self.base.lr_scheduler.step()
        self.base.optimizer.zero_grad()
        self.on_step_end(loss=total_loss, loss_dict=total_loss_dict, grad_norm=grad_norm)

    def train(self) -> None:
        args: ReAnchorArguments = self.base.args
        self.on_train_begin()
        logger.info(
            f"Rank{args.train.local_rank} Start {args.reanchor.mode} training. "
            f"Start step: {self.base.start_step}. "
            f"Train steps: {args.train_steps}. "
            f"Start epoch: {self.base.start_epoch}. "
            f"Train epochs: {args.train.num_train_epochs}."
        )

        for epoch in range(self.base.start_epoch, args.train.num_train_epochs):
            if hasattr(self.base.train_dataloader, "set_epoch"):
                self.base.train_dataloader.set_epoch(epoch)
            self.base.state.epoch = epoch
            self.on_epoch_begin()
            self.base.data_iterator = VeOmniIter(
                self.base.train_dataloader,
                use_background_prefetcher=args.data.dataloader.use_background_prefetcher,
            )

            for _ in range(self.base.start_step, args.train_steps):
                try:
                    self.train_step(self.base.data_iterator)
                except StopIteration:
                    logger.info(f"epoch:{epoch} Dataloader finished with drop_last {args.data.dataloader.drop_last}")
                    break

            self.on_epoch_end()
            self.base.start_step = 0
            helper.print_device_mem_info(f"VRAM usage after epoch {epoch + 1}")
            if args.data.dataloader.use_background_prefetcher:
                self.base.data_iterator.stop()

        self.on_train_end()
        if args.data.dataloader.use_background_prefetcher:
            self.base.data_iterator.stop()
        synchronize()
        self.base.destroy_distributed()
