from types import SimpleNamespace

import pytest
import torch

from reanchor.training.collator import ReAnchorCollator
from reanchor.training.config import AdamWExecutionConfig
from reanchor.training.optimizer import build_bd_optimizer, optimizer_evidence


def feature(length, offset=0):
    ids = torch.arange(length) + 10 + offset
    labels = ids.clone()
    labels[: length // 4] = -100
    return {"input_ids": ids, "labels": labels}


def collator(mode="bd"):
    return ReAnchorCollator(
        mode=mode,
        max_seq_len=8192,
        pad_token_id=0,
        mask_token_id=99999,
        mask_dtype="flex_block_mask",
        seed=43,
        noise_epoch_policy="resample_each_epoch",
    )


def test_document_epoch_corruption_replays_and_matches_methods():
    bd, reanchor, resumed = collator(), collator("reanchor"), collator()
    short, long = feature(256), feature(384, 100)
    first = bd([short])["target_mask"]
    for instance in (bd, reanchor, resumed):
        instance.set_epoch(1)
    second = bd([short, long])["target_mask"][:, :256]
    assert not torch.equal(first[0], second[0])
    for instance in (reanchor, resumed):
        batch = instance([long, short])
        assert torch.equal(second[0], batch["target_mask"][1, :256])
        assert not batch["target_mask"][1, 256:].any()
    batch = bd([short])
    assert torch.equal(second[0], batch["target_mask"][0])
    assert torch.equal(batch["noisy_input_ids"][0, :64], short["input_ids"][:64])


def test_document_rates_vary_while_prompts_and_padding_stay_clean():
    examples = [feature(8192 - index * 4, index * 10000) for index in range(24)]
    batch = collator()(examples)
    rates = []
    for index, example in enumerate(examples):
        length = len(example["input_ids"])
        eligible = example["labels"] != -100
        mask = batch["target_mask"][index, :length]
        assert not mask[~eligible].any()
        assert not batch["target_mask"][index, length:].any()
        assert torch.equal(batch["noisy_input_ids"][index, :length][~eligible], example["input_ids"][~eligible])
        rates.append(mask.sum().item() / eligible.sum().item())
    # Token-wise independent probabilities would collapse all document rates
    # close to 0.55; one sampled probability per document retains this spread.
    assert min(rates) >= 0.27 and max(rates) <= 0.83
    assert max(rates) - min(rates) > 0.3


def test_explicit_fused_adamw_matches_reference_updates():
    model = torch.nn.Linear(3, 2)
    reference = torch.nn.Linear(3, 2)
    reference.load_state_dict(model.state_dict())
    args = SimpleNamespace(lr=1e-5, weight_decay=0.1, max_grad_norm=1.0, no_decay_modules=[], no_decay_params=[])
    execution = AdamWExecutionConfig(beta1=0.9, beta2=0.999, eps=1e-8, fused=True)
    optimizer = build_bd_optimizer(model, args, execution)
    expected = torch.optim.AdamW(reference.parameters(), lr=1e-5, betas=(0.9, 0.999), weight_decay=0.1)
    for scale in (1.0, 0.7):
        for network in (model, reference):
            network(torch.ones(2, 3)).square().sum().mul(scale).backward()
        optimizer.step()
        expected.step()
        optimizer.zero_grad()
        expected.zero_grad()
    for actual, target in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(actual, target, rtol=1e-6, atol=1e-7)
    evidence = optimizer_evidence(optimizer, args, execution)
    assert evidence["groups"][0]["fused"] is True
    assert evidence["groups"][0]["betas"] == [0.9, 0.999]
    optimizer.param_groups[0]["betas"] = (0.9, 0.95)
    with pytest.raises(ValueError, match="betas"):
        optimizer_evidence(optimizer, args, execution)
