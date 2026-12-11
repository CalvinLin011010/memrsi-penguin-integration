# MemRSI × Penguin：代码与运行入口

已实现 DeepSeek API transaction memory、同题完整历史基线、Penguin toolkit 和单卡 Qwen3-1.7B warmup SFT。首轮结果见 [实验报告](../00-docs/experiments/2026-12-11-MemRSI-Penguin-DeepSeek与训练试验.md)。这不是原始 Qwen3.5-9B/SC-GRPO 论文复现。

## 目录

```text
memrsi-penguin/
  sources.lock.json                 # 三个上游仓库的精确 commit
  upstream/                        # 原始 checkout，Git 忽略，不在这里改代码
    MemRSI/
    penguin-harness/
    penguin-harness-rsi-platform/
  integration/                     # 本项目合成代码、测试、依赖锁
    memrsi_penguin/                 # API、数据、executor adapter、结果、SFT
    plugins/memrsi-rsi-toolkit/     # Penguin data-only toolkit
    scripts/summarize_run.py        # 无正文/答案的结果导出
  artifacts/                       # 原始账本、记忆库、checkpoint，仅留服务器
  tools/                           # Node 24 等本地工具，Git 忽略
```

`upstream.py` 直接加载上游 canonical `memory_manager.py`，不复制 parser/executor，也不导入整个旧版 MemEngine。保留的上游 MIT 许可见 [LICENSE.MemRSI](integration/LICENSE.MemRSI)。Penguin package 按 Apache-2.0 源码模式实现；来源版本见 [sources.lock.json](sources.lock.json)。

## 环境与数据审计

在仓库根目录使用服务器现有 Python 3.11.8（本机 `/root/miniconda3/bin/python`）：

```bash
python memrsi-penguin/integration/bootstrap.py --sources --api --train
PYTHONPATH=memrsi-penguin/integration .venv/memrsi-api/bin/python -m memrsi_penguin audit
```

环境在 `.venv/memrsi-api/` 和 `.venv/memrsi-train/`，通过 `--without-pip --system-site-packages` 建立并安装局部 overlay，避免在 JuiceFS 上依赖 ensurepip。没有升级系统 Python 包。所继承的基础包在 [environment-base.json](integration/environment-base.json)，局部精确版本在 `requirements-api.lock` / `requirements-train.lock`。这不是完全独立的跨机器容器；另一台服务器须先对齐基础 Python/torch，再验证 import/test。训练基座使用 `/gemini/code/AgenticRL/model/Qwen/Qwen3-1.7B`。

`audit` 检查上游 commit、tracked source 清洁状态、episodes checksum、15 个 training conversations、181 个 session、1,091 个 reward QA，以及 train/dev/test conversation 隔离。runtime 拒绝未记录的 prompt 环境变量 override。`run` 只使用 train-prefix；没有开放 held-out 选版入口。

## API 实验

Credential 由 `DEEPSEEK_API_KEY` / `DEEPSEEK_BASE_URL` 或 `--credentials-file` 指定文件注入；不要粘贴密钥到命令。用户的 credential 文件保持在忽略目录 `tmp/`。当日官方模型 ID 是 `deepseek-flash`，文档对应版本 `DeepSeek-V4.1-Flash-1017`。服务只回传 alias，不能假定它是不可变模型 revision。

```bash
PYTHONPATH=memrsi-penguin/integration CUDA_VISIBLE_DEVICES='' \
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  .venv/memrsi-api/bin/python -m memrsi_penguin probe \
  --credentials-file tmp/deepseek-api --model deepseek-flash \
  --output memrsi-penguin/artifacts/my-new-probe

PYTHONPATH=memrsi-penguin/integration CUDA_VISIBLE_DEVICES='' \
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  .venv/memrsi-api/bin/python -m memrsi_penguin run \
  --credentials-file tmp/deepseek-api --model deepseek-flash \
  --output memrsi-penguin/artifacts/my-new-paired-run \
  --conversations 3 --sessions 3 --max-qas 24 \
  --max-api-calls 140 --max-total-tokens 800000 \
  --manager-max-tokens 16384 --context-chars 160000 --judge
```

每次运行要求新 output directory；当前不支持自动 resume。429/5xx/transport 有有限重试，402 不重试；未知的潜在计费请求按完整请求预算预留。账本不保存密钥或请求正文，原始生成仅保留在忽略的 experiment artifacts。API 预算对两方法加 manager/judge 共用；不能把它解释为独立的等额 method cost。

输出 `manifest.json`、`selection.json`、`api_calls.jsonl`、`transactions.jsonl`、`case_scores.jsonl`、`summary_final.json`、`scoreboard.yaml`。失败保留 summary，未完成配对覆盖时不发布 scoreboard。`manager_sft_candidates.jsonl` 仅为 API 生成且严格 schema 合法的候选数据，尚未做训练采用/质量筛选。

目前是 caption-only、完整 memory bank reader；没有复现论文多模态 embedding/top-k retrieval。QA 与 gold 不进入 manager。reader 不见 gold；judge 单独得到 gold，沿用上游五档 rubric。原始 malformed transaction 的 ADD fallback 可发生，但合法率仍为 false，不掩盖失败。

## 本地 reduced-scale SFT

```bash
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  TOKENIZERS_PARALLELISM=false PYTHONPATH=memrsi-penguin/integration \
  .venv/memrsi-train/bin/python -m memrsi_penguin.train \
  --gpu 2 --steps 1 --max-length 12288 --max-gpu-gib 20 --prompt-format chat \
  --output memrsi-penguin/artifacts/my-new-sft-gate
```

先检查 gate 的参数更新、重载 logits、`generated_transaction_valid` 与 `generated_provenance_grounded`。已完成的 SFT8 虽 schema 合法但产生了虚构来源 ID；其 post-run generation audit 不通过，不能据此启动长训练。通过新的多样本 gate 后才扩大预算。默认只接受 GPU2/3，进程可见设备必须与 `--gpu` 一致；启动时检查 free memory ≥ budget + 2 GiB。不会停止其他进程。每次重新采样资源；总空闲显存不作为单卡预算。

当前采用 69 条原始 SFT train 中完整长度 ≤12,288 的 8 条；不截断 transaction。训练/推理均使用 Qwen3 chat template 并关闭 thinking。LoRA rank 8，masked completion CE，BF16、gradient checkpointing、SDPA。保存 adapter/tokenizer/optimizer/RNG；验证新模型重新加载后的 logits 一致性及独立合成输入上的格式和来源 ID 合法性。`--init-adapter` 是从 adapter 新建 optimizer 的 warm start，**不是完整断点续训**。尚无验证集 loss 或 trained-manager QA 泛化结果。

## Penguin toolkit 与验证

本机 Node 位于 `memrsi-penguin/tools/node-v24.12.0-linux-x64/bin/`。标准 Node ≥24 也可使用。

```bash
export PATH="$PWD/memrsi-penguin/tools/node-v24.12.0-linux-x64/bin:$PATH"
cd memrsi-penguin/integration/plugins/memrsi-rsi-toolkit
npm ci --ignore-scripts
npm run typecheck
npm run build
npm test
npm run format:check
npm run pack:check
node test/check-scoreboard.mjs ../../../upstream/penguin-harness-rsi-platform \
  ../../../artifacts/2026-12-11-memrsi-deepseek-paired24/scoreboard.yaml
```

package loader 使用真实 `@prismshadow/penguin-core@0.2.19` 的 `readLibraryPackage`；scoreboard 验证转译并调用固定 platform 源码的 `parseScoreboard`，原始 checkout 不修改。当前 npm registry 没有源码所声明的 workbench `0.2.1`（仅到 `0.2.0`），因此不借安装不同版本冒充同版验证。

可在上述目录执行 `npm pack --pack-destination <服务器产物目录>` 生成本地安装包；未发布 npm/marketplace，也没有启动完整 Penguin UI。toolkit 的标准 card/Skill 已通过宿主 admission；scoreboard 已通过官方 parser。当前平台无匹配 memory benchmark，所以结果保留为自定义开发实验。不能直接比较现有 Sec/GDPEVO 分数，也不能将本地 trace id 当作真实 Penguin session 链接。

Python 检查：

```bash
PYTHONPATH=memrsi-penguin/integration OMP_NUM_THREADS=4 \
  .venv/memrsi-api/bin/python -m pytest memrsi-penguin/integration/tests -q
```

原始上游完整 suite 在 API 环境中曾因旧 Transformers 缺少 `Qwen2VLForConditionalGeneration` 无法 collection；运行结果和最终可验证范围见实验报告，不能只根据局部测试宣称论文环境完全安装成功。
