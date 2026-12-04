# ReAnchor：训练与评测复现

论文：**Autoregressive-to-Block-Diffusion Transfer Needs Its Anchor**，AAAI 2027。

这个仓库以 Qwen3-1.7B 的 BD SFT 为完整示例，提供公开数据下载、固定采样、
BD / ReAnchor@0 / ReAnchor@4 训练、checkpoint 导出、RULER 八任务评测和汇总。
训练与推理所需的代码已包含在仓库中，不依赖作者机器上的其他代码目录。

论文当时没有完整归档原始样本 ID、评测提示词和 checkpoint 到表格的映射。
因此，这里提供的是**明确、可重复运行的训练和评测流程**，不能承诺直接得到
历史表格中的 72.56 / 73.41 / 73.59。已知设置与新增固定选择见
[协议说明](docs/PROTOCOL.md)，实际验证范围见[验证记录](docs/VALIDATION.md)。

## 安装与一键运行

环境：Linux、Python 3.10、支持 CUDA 12.6 的 NVIDIA 驱动，以及 C/C++ 编译器。
正式配置使用单机 8 卡。训练为 FSDP2 + BF16 + FlexAttention；评测按独立任务
分卡，使用 FP32。无需额外安装 SGLang、vLLM 或 FlashAttention。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
bash scripts/setup.sh

export REANCHOR_STORAGE=/你的资产存储目录
export WANDB_ENTITY=你的WandB实体
export WANDB_PROJECT=reanchor
wandb login

bash scripts/reproduce.sh --profile paper --run-name qwen3-paper-seed42
```

这条命令依次完成数据准备、真实权重预检、三组训练和八任务评测。
默认是 10,000 条样本、两轮、2,500 次更新，global batch 8，每卡 microbatch 1。
每组训练使用全部八卡；评测时空卡立即领取下一个条件或子任务，不等整组结束。
正式训练使用在线 W&B，并保留本地逐步指标、解析后配置、日志和可恢复 DCP。

只运行 Qwen3 → BD SFT 及其评测：

```bash
bash scripts/reproduce.sh --profile paper --conditions bd --run-name qwen3-bd-seed42
```

首次下载的 Qwen3 编译训练数据约 93 GiB。三组完整流程还需要保存模型、优化器
和导出权重，建议为全部资产预留约 400 GiB。已有数据可以直接复用：

```bash
bash scripts/reproduce.sh --profile paper \
  --model /已有模型/Qwen3-1.7B \
  --compiled-data /已有数据/Step-3.5-Flash-SFT/compiled/qwen3/general \
  --ruler-raw /已有数据/ruler \
  --run-name qwen3-paper-seed42
```

`--compiled-data` 必须指向完整的 140-shard 公开编译数据，而不是后来筛选过的
Router 训练池。脚本先按长度上限过滤，再均匀抽取 10,000 条；不额外添加长度
下限，不截断，不去重，也不删除 reasoning 内容。所有训练条件共用同一份数据。

## 先做短验证

```bash
bash scripts/reproduce.sh --dry-run
bash scripts/test.sh -q
bash scripts/reproduce.sh --profile smoke --run-name qwen3-smoke
```

`smoke` 使用真实 Qwen3-1.7B 权重，每组训练两步，检查 DCP、HF 导出、八类任务
推理、打分和汇总。它只使用 8 条不超过 512 token 的训练样本，评测每项两题，
上下文预算 2K。**短验证分数不代表论文结果。**它仍需同一套公开编译数据；
已有资产时直接复用，无需重新下载。短验证关闭 W&B。

## 单独训练、评测和恢复

```bash
bash scripts/reproduce.sh --stage prepare
bash scripts/train.sh --conditions bd --run-name qwen3-bd-seed42
bash scripts/reproduce.sh --stage evaluate --conditions bd --run-name qwen3-bd-seed42
```

各阶段需保持相同的 profile、run name 和资产路径参数。评测入口还支持直接指定
一个导出 checkpoint，命令见[英文 README](README.md#separate-stages)。训练失败
后通过 `--resume-from` 显式指定经过校验的 DCP，恢复到新 attempt，原证据保留；
具体步骤见[恢复说明](docs/RECOVERY.md)。完成的训练不会因为评测失败而重跑。

结果位于 `$REANCHOR_STORAGE/ckpts/<run-name>/`：

- `training/<condition>/attempt_*/`：配置、逐步指标、日志、DCP 和 HF 权重。
- `evaluation/<condition>/<task>/`：逐题预测及独立的推理、打分完成标记。
- `evaluation/<condition>/RESULTS.md`：逐任务结果和八项直接平均。
- `summary.json`：各条件的 Mean-8；`SUMMARY_SUCCESS.json` 绑定完成产物哈希。

训练数据与缓存存放在资产目录的 `datasets/`，原始模型和 tokenizer 派生物存放
在 `models/`，不写进代码仓库。代码使用 Apache-2.0；数据与模型沿用各自的上游
许可，见 [NOTICE](NOTICE)。
