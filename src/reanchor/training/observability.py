"""Online W&B lifecycle for the paired BD/ReAnchor training project."""

import json
from dataclasses import asdict
from pathlib import Path

from dinfer.qwen3_bd.evaluation import atomic_json

from veomni.trainer.callbacks.base import Callback


class BDWandbCallback(Callback):
    def on_train_begin(self, state, **kwargs):
        args = self.trainer.args
        if args.train.global_rank != 0 or not args.run.use_wandb:
            return
        import wandb

        policy = args.run
        output = Path(args.train.checkpoint.output_dir)
        identity = {
            "id": policy.wandb_run_id,
            "entity": policy.wandb_entity,
            "project": policy.wandb_project,
            "group": policy.wandb_group,
        }
        resume = args.train.checkpoint.load_path
        self.recovery_attempt = 0
        if resume:
            original = Path(resume).parent.parent / "wandb_run.json"
            saved = json.loads(original.read_text())
            if any(saved[key] != value for key, value in identity.items()):
                raise ValueError("Resume must use the original W&B run identity")
            self.recovery_attempt = saved["recovery_attempt"] + 1
        run = wandb.init(
            **identity,
            name=policy.wandb_name,
            tags=policy.wandb_tags,
            resume="must" if resume else "never",
            mode="online",
            dir=str(output),
            config=asdict(args),
            settings=wandb.Settings(init_timeout=120),
        )
        if run is None or run.offline:
            raise RuntimeError("The required online W&B run was not established")
        wandb.define_metric("optimizer_step")
        wandb.define_metric("bd/*", step_metric="optimizer_step")
        atomic_json(
            output / "wandb_run.json",
            {**identity, "url": run.url, "online": True, "recovery_attempt": self.recovery_attempt},
        )

    def on_step_end(self, state, **kwargs):
        args = self.trainer.args
        if args.train.global_rank == 0 and args.run.use_wandb:
            import wandb

            record = self.trainer.bd_step_record
            payload = dict(self.trainer.step_env_metrics)
            payload.update({f"bd/{key}": value for key, value in record.items() if key != "step"})
            # SDK event steps stay monotonic across recovery; optimizer steps
            # and attempts remain explicit, including any abandoned tail.
            payload.update(optimizer_step=state.global_step, recovery_attempt=self.recovery_attempt)
            wandb.log(payload)

    def finish(self):
        args = self.trainer.args
        if args.train.global_rank == 0 and args.run.use_wandb:
            import wandb

            wandb.finish(exit_code=0)
            atomic_json(Path(args.train.checkpoint.output_dir) / "wandb_finished.json", {"id": args.run.wandb_run_id})
