"""Explicit AdamW execution settings and evidence for paired BD experiments."""

import math

from veomni.optim.optimizer import build_optimizer


def build_bd_optimizer(model, optimizer_args, execution):
    return build_optimizer(
        model,
        lr=optimizer_args.lr,
        betas=(execution.beta1, execution.beta2),
        eps=execution.eps,
        weight_decay=optimizer_args.weight_decay,
        fused=execution.fused,
        optimizer_type="adamw",
        no_decay_modules=optimizer_args.no_decay_modules,
        no_decay_params=optimizer_args.no_decay_params,
    )


def optimizer_evidence(optimizer, optimizer_args, execution):
    groups = []
    for group in optimizer.param_groups:
        for actual, expected in zip(group["betas"], (execution.beta1, execution.beta2)):
            if not math.isclose(actual, expected, rel_tol=1e-7, abs_tol=1e-9):
                raise ValueError("Actual AdamW betas differ from the training contract")
        if not math.isclose(group["eps"], execution.eps, rel_tol=1e-7, abs_tol=1e-12):
            raise ValueError("Actual AdamW epsilon differs from the training contract")
        if group["fused"] != execution.fused or group["foreach"] != (not execution.fused):
            raise ValueError("Actual AdamW update implementation differs from the training contract")
        groups.append(
            {
                "betas": list(group["betas"]),
                "eps": group["eps"],
                "fused": group["fused"],
                "foreach": group["foreach"],
                "weight_decay": group["weight_decay"],
                "parameter_tensors": len(group["params"]),
            }
        )
    return {
        "type": type(optimizer).__name__,
        "groups": groups,
        "max_grad_norm": optimizer_args.max_grad_norm,
        "configured_weight_decay": optimizer_args.weight_decay,
    }
