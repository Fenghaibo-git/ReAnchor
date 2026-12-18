# Reproduction protocol and provenance

The supported example is **dense Qwen3-1.7B**, using the post-trained public
`Qwen/Qwen3-1.7B` checkpoint. It is not Qwen3-1.7B-Base and not a Router-head
training experiment. Only the model initialization, data and attention
condition described here are used by the release recipe.

## Historical evidence versus release decisions

| Item | Recorded paper information | Explicit release choice |
|---|---|---|
| Model | Qwen/Qwen3-1.7B | Revision in `assets.lock.json`; full-model SFT |
| Subset | Random 10,000, lengths at most 16K; original IDs unavailable | PCG64 seed 42 permutation of all length-eligible compiled occurrences; supervision check; archive IDs and payload hashes |
| Training | Two epochs; seed 42; GB8/MB1/DP8; 2,500 updates | Same budget and batch topology |
| AdamW | Betas 0.9/0.999, WD 0.1, clip 1, peak LR 1e-5 | Same; epsilon 1e-8 and fused updates explicit |
| Scheduler | Warmup 75 and cosine to 2500 | Same; minimum LR 1e-7 fixed from the later audited implementation |
| Corruption | Block 32, document probability 0.3–0.8, mask 151669 | Assistant-mask positions only; at least one masked target; deterministic content+epoch corruption |
| Loss reduction | Historical reduction details incomplete | Global masked-token mean across DP ranks/microbatches; same-position labels |
| Attention | BD and singleton anchor rows 0/4 | Shared two-view implementation; only the two copies of the anchor query row change |
| Kernel/environment | Screenshot inconsistent with official Qwen3 support | Tested modern runtime pinned in requirements.lock; FlexAttention training, FP32 SDPA inference |
| RULER | Eight listed tasks; seed 42; greedy threshold 0.95 | 100 questions per task, source hashes, exact generated prompts retained |
| Prompt | Original evaluated prompts unavailable | Explicit native Qwen3 nonthinking mode; training thinking prefix retained in exported metadata |
| Generation limit | Not fully archived | NIAH 160; CWE 192; QA/VT/FWE 64 new tokens |
| Checkpoints | Original table mapping incomplete | DCP at 1250/2500, evaluate final step 2500; no score-based checkpoint selection |

These are disclosed implementation choices, not recovered historical facts.
The original table reported BD 72.56, ReAnchor@0 73.41 and ReAnchor@4 73.59
for Qwen3-1.7B. Those numbers are reference values only and never substituted
for generated results. No multi-seed stability claim is made.

## Data and supervision

The upstream compiled dataset has a `compiled_dataset.pkl` manifest and 140
round-robin shards. For logical record ID $i$, its shard is $i \bmod 140$ and
its local index is $\lfloor i/140 \rfloor$. The release verifies manifest and
index structure, preserves the source tokens and binary assistant masks, and
records each selected serialized payload's SHA-256. Duplicate source
occurrences remain eligible; sampling is without replacement over occurrences.

No train/evaluation examples are selected based on quality scores. SFT data
come from Step-3.5-Flash-SFT; RULER is generated independently. The eight
longest selected training records are used only for execution/memory/timing
qualification, not checkpoint or hyperparameter selection.

The tokenizer derivative adds `<|mask|>` at ID 151669, inside the original
embedding matrix. Model weights are not resized or reinitialized. Every
selected record must match the declared assistant thinking-prefix token IDs.
The HF export retains the native tokenizer, explicit thinking/nonthinking
modes and their hashes. A tokenizer/backend/contract mismatch is an error.

## Visibility and objective

For BD, a noisy query sees its own noisy block and preceding **clean** blocks.
A clean query sees clean blocks up to its current block. Clean queries never
see noisy keys. Both views reuse the same logical position IDs.

ReAnchor at zero-indexed position $a$ replaces only rows $N_a$ and $C_a$ with
self-only visibility. All non-anchor rows are identical to BD. The release
supports $a=0$ and $a=4$, both inside the first 32-token block. Runtime inference
uses the same anchor index stored in `config.json:qwen3_bd`.

Loss is computed at the **same position** as each masked assistant target,
using only the noisy-view logits. It is not shifted AR next-token loss.
Prompt tokens, clean-view targets and padding contribute no loss. Token counts
determine the global reduction; the optimizer updates once per global batch.

## Evaluation

The task order is `niah_single_2`, `niah_multikey_1`, `niah_multiquery`,
`niah_multivalue`, `qa_1`, `vt`, `fwe`, `cwe`. The generator starts with a 16,352
token budget and regenerates a whole task with the same seed if any rendered
input plus its block-aligned generation allowance exceeds 16,384. It never
truncates, drops or cherry-picks overflowing questions.

QA scoring accepts a case-insensitive substring match to any reference.
Other tasks average reference substring hits within each example. Every
expected ID must appear exactly once and retain the original prompt. Task
scores are percentages. The final value is

$$ \mathrm{Mean\mbox{-}8} = \frac{1}{8}\sum_{t=1}^{8} s_t. $$

The sum uses unrounded task scores. The historical 13-task mean and category
merging are not used. All failures remain visible and block completion.

## Source packaging

`VENDORED_SOURCES.json` lists local integration snapshots and source file
hashes. Some integration commits are not public upstream commits; the actual
source is therefore included instead of requiring users to fetch those SHAs.
`vendor/veomni` retains the framework module layout and generated Qwen3 model
code; `vendor/dinfer` contains the needed Qwen3 decoder subset. OpenCompass
generator bodies are preserved, with registry/base-class plumbing replaced by
small local compatibility classes.

Release changes include portable storage, standalone launchers, a recorded
uniform subset, separate completion checks, dynamic task scheduling and
explicit anchor-index propagation to inference. Existing historical runs are
not rewritten. Training implementation hashes, inference implementation
hashes and orchestration files are recorded separately so documentation or
scoring repairs do not silently change the experiment definition.

## Sources

- [Qwen3-1.7B model](https://huggingface.co/Qwen/Qwen3-1.7B)
- [Step-3.5-Flash-SFT data and compiled format](https://huggingface.co/datasets/stepfun-ai/Step-3.5-Flash-SFT)
- [dFactory](https://github.com/inclusionAI/dFactory) — block-diffusion training reference, including the two-view attention layout.
- [VeOmni](https://github.com/ByteDance-Seed/VeOmni)
- [dInfer](https://github.com/inclusionAI/dInfer)
- [Transformers](https://github.com/huggingface/transformers)
- [PyTorch](https://github.com/pytorch/pytorch)
- [OpenCompass](https://github.com/open-compass/opencompass)
- [RULER](https://github.com/NVIDIA/RULER)
