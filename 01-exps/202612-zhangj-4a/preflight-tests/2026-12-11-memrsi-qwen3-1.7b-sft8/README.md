# 2026-12-11-memrsi-qwen3-1.7b-sft8

目标：验证现有 Qwen3-1.7B 能否在单张 A100 上完成 MemRSI warmup SFT、保存、重载并输出严格合法 transaction。
假设：短预算能够完成数值有效的 LoRA 更新；格式正确性需要独立验证，loss 下降不代表 QA 提升。

证据类别：`reduced-scale`。进程状态：`completed`。

## 来源与配置

- MemRSI：`Litong-Liu/MemRSI@c294fbe0f6236469a53ce9d9f27b3901942e189d`；Penguin RSI platform：`e7f50c2197da0d3d1581df98c36a883bcf9d551d`。
- 集成仓库基线 commit 为 `0b9d315`；本轮工作文件未提交，逐 Python 文件 SHA-256 已记录在 manifest 的 `integration_files`，不能只用基线 commit 代指新代码。
- 完整配置、软件版本、进程/GPU/CPU/RAM/磁盘快照见 [manifest.json](manifest.json)。服务器标识为 `202612-zhangj-4a`，容器 hostname 以 manifest 为准。
- 开始时间：`2026-12-11T00:50:06.014191+08:00`；结束时间：`2026-12-11T00:51:11.070770+08:00`（Asia/Shanghai）。
- 模型：本地 `Qwen/Qwen3-1.7B`。本地下载未保留可验证的 Hub revision；以 manifest 中每个模型文件的 SHA-256 固定内容，未把远端 main 当作本地 revision。
- 数据：上游 Gemini warmup `train.jsonl`，69 条中按完整 token 长度筛选出 8 条；indices 为 `0,5,15,26,29,40,51,59`。其余 61 条明确排除，prompt/completion 均不截断；本轮未做 validation/held-out QA 评价。
- 单卡 GPU2，CUDA 进程显存预算 20 GiB、额外 2 GiB 启动余量，CPU 4 threads；未使用 GPU0/1/3。基础 torch 为 `2.1.2+cu121`，Transformers `4.51.3`、PEFT `0.15.2`。
- LoRA r=8 / alpha=16 / dropout=0，q/k/v/o projections，AdamW lr=5e-5，batch=1，gradient checkpointing，BF16，SDPA，seed=0。完整 masked completion CE 由等价 tail-logits 计算，等价性已用 loss 与梯度测试验证。

## 结果

- 有效 optimizer steps：8；发生变化的 LoRA 张量：224。
- 重载最大 logits 误差：0.0；重载后的严格 transaction 有效性：`True`。
- 峰值 allocated：10.483 GiB；峰值 reserved：12.195 GiB；端到端 74.32 秒。
- API 调用/费用：0。逐步 loss 和梯度范数见 [training_steps.jsonl](training_steps.jsonl)，不同 step 使用不同样本，不能把首尾 loss 直接解释为训练收益。
- Checkpoint 包括 adapter、tokenizer 与 optimizer/RNG 状态。重载验证覆盖 adapter logits；尚未验证 optimizer state 的断点续训。
- `chat` 模式用 Qwen3 chat template，`enable_thinking=False`，训练和推理格式一致。单个合成例子的合法 JSON 只证明 smoke 通过，未证明学习后的 QA 提升。
- 下一决策：保留该低显存入口；在冻结验证协议和资源后再扩大训练样本。原始 Qwen3.5-9B SFT、SC-GRPO 和递归演化仍未执行。

## 复现命令

在仓库根目录执行；下列为本次配置。重跑必须更换 `--output`，旧目录不可覆盖。raw gate 的原始命令未显式写 prompt-format，当时默认 raw；下面显式写出以保证当前代码可复现。

```bash
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONPATH=memrsi-penguin/integration .venv/memrsi-train/bin/python -m memrsi_penguin.train --gpu 2 --steps 8 --max-length 12288 --max-gpu-gib 20 --prompt-format chat --output memrsi-penguin/artifacts/2026-12-11-memrsi-qwen3-1.7b-sft8
```

## 产物与边界

- 大产物 server path：`/gemini/code/Tele-lr/RSI/Penguin-Integration/memrsi-penguin-integration/memrsi-penguin/artifacts/2026-12-11-memrsi-qwen3-1.7b-sft8`。
- 文件大小和 SHA-256：[artifact_inventory.json](artifact_inventory.json)。本目录只保存小 manifest、过滤指标与摘要；不保存权重、原始 QA、日志、rollout 或缓存。
- 结果摘要：[summary_final.json](summary_final.json)。完整配置：[manifest.json](manifest.json)。
- API adapter 与 reduced-scale SFT 不等同于 MemRSI 论文复现。未发布 npm package、未写入远端榜单。

## 后续来源审计

见 [generation_audit.json](generation_audit.json)，保持原始 summary 不变，区分 schema 合法性与来源完整性。8 步生成将真实 D1:1 写成不存在的 D1:1:1，完整 generation gate **失败**。这不否定 optimizer/保存/重载的数值结果，但不能把该 checkpoint 当作已经可靠的 manager。下一步先验证并修复 source ID 幻觉，不直接放大训练。
