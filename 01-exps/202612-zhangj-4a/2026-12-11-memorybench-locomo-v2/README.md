# Penguin Memory Benchmark：LoCoMo 完整运行（artifact rev v2）

状态：MemFactory base/GRPO 两类 held-out memory 均已完成生成；DeepSeek held-out reader 评分尚未启动，当前没有可报告的五方法 benchmark 分数。集成与 PenguinHarness 规范核对见 [建模与集成笔记](../2026-12-11-memrsi-penguin-integration-review/README.md)。

## 目标、假设与证据类别

在相同 LoCoMo conversation-held-out 问题、DeepSeek reader、评分器和 8,000 UTF-8 byte evidence cap 下，比较 raw-dialogue RAG、MemRSI、MemRL、MemFactory base 与 MemFactory GRPO。假设是记忆构建与训练机制会改变 held-out QA 的正确率、拒答、延迟和资源/API 成本；不预设任一方法胜出。

证据类别：raw RAG 为 benchmark baseline；MemRSI 为 `API-adaptation`；MemRL 为训练域 Q-value/experience 冻结迁移的 `API-adaptation`；MemFactory base 与 GRPO 为 `reduced-scale`。这不是三篇方法论文的原协议复现。

## 来源、切分与评分

- 集成仓库基线 commit：`0b9d3159a8d9d0f6ca26fc9585bf91a905e7c4ef`；本次实现和文档处于该分支的未提交工作区。上游来源及 commit 锁定在 [sources.lock.json](../../../memrsi-penguin/sources.lock.json)。
- LoCoMo：`snap-research/locomo@3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376`，`data/locomo10.json` SHA-256 `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`。
- 数据 artifact rev v2 与 rev v1 的 train/dev/test/factory 输入逐文件哈希一致；v2 扩充了 RAG context retrieval 审计字段，底层检索 context 逐行一致。协议 ID 仍为 `penguin-memory-locomo-v1`，见 `protocol-lock.json`。
- conv-26、conv-30：236 train、68 dev；conv-41/42/43/44/47/48/49/50：1,682 held-out QA，其中类别 1–4 共 1,307 道主榜题、类别 5 共 375 道 adversarial 拒答题。测试问题不进入训练、memory 写入、MemRL Q 更新或方法选择。
- 主榜使用 LoCoMo 官方 category-aware F1 与官方 EM；拒答率单独报告。统计差异按 8 个 held-out conversation 做 cluster bootstrap。
- 五臂：`rag`、`memrsi`、`memrl`、`memfactory_base`、`memfactory_grpo`。预期完整覆盖 8,410 个 QA-method 单元。

## 模型与配置

- Reader：官方 DeepSeek endpoint `/v1/chat/completions`，请求别名 `deepseek-flash`，temperature 0、thinking disabled、单次生成上限 128 tokens。别名不是不可变 checkpoint；实际 resolved model ID、usage、request ID 会保存在逐请求记录中。API key 由 `tmp/deepseek-api` 提供，未复制到产物。
- Retrieval：`intfloat/e5-base-v2` 本地内容哈希快照，CPU 检索；所有方法 evidence 上限 8,000 UTF-8 bytes。
- MemFactory：本地 `Qwen/Qwen3-1.7B` 内容哈希快照，原始 Hub revision 不可用；模型文件 digest 见 server-side `factory-grpo-256r1/manifest.json`。GRPO LoRA adapter SHA-256：`19e898c6d45f9af34fbf4fc5e6a2fec92419ca299f278d1655e19e252da3ecf3`。训练完成 16 个有效更新、27 个 rollout groups，11 个零方差组跳过；checkpoint fresh-load logits 最大差为 0。
- MemRL：236 条 training cases、701 次 Q update，`heldout_updates=0`；冻结 bank 见 server-side `memrl/frozen-bank.json`。
- MemRSI：8 个 held-out conversation、234 个 session；已保存完整 bank、事务记录和拒绝记录，具体运行状态见 server-side `memrsi/`。

## 服务器资源、API 账本与当前进度

- 服务器标识：`202612-zhangj-4a`；host `d6a3dfa0615df13c61658cd147c6624e-taskrole1-0`。训练运行于 2026-12-11；训练环境软件版本、数据和配置详见 `manifest-prepare.json`、`manifest-memrsi.json`、`manifest-memrl.json` 及模型各自 manifest。
- 本机可用 CPU affinity 112 cores、RAM 约 503 GiB（推理启动时约 432 GiB available）。MemFactory 推理设置 OMP 4 threads、单卡 GPU2。启动快照：GPU2 A100 40 GiB，35,876 MiB free；同卡已有任务占约 4.4 GiB，本 run 设每进程 24 GiB 上限并保留至少 2 GiB。GPU3 满载，未分配给本 run。未停止或重启其他进程。
- 本次训练版 memory 推理命令：

  ```bash
  CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=4 PYTHONPATH=memrsi-penguin/integration .venv/memrsi-train/bin/python3 -u -m memory_benchmark.factory infer --config memrsi-penguin/artifacts/2026-12-11-memorybench-locomo-v2/factory-trained-256r1-infer-config.json
  ```

- 推理启动快照：`2026-12-11T02:11:15Z`；screen session `membench-mf-grpo-infer-20261211`。最终状态为 1,682/1,682；输出 case ID 唯一、顺序与输入一致，输入/输出均无 answer 字段。GRPO memory SHA-256 为 `e1e83a9e4449fe1d3d6a1d5fda6e2ce67962b1f02ddf0747649801d06ee6d64a`；生成耗时 9,892 秒，peak allocated VRAM 约 5.63 GiB，365 条（21.7%）memory 达到长度上限。base memory 也已完整生成 1,682 条，耗时 6,496 秒，378 条（22.5%）达长度上限。逐批日志、资源快照、manifest 和 JSONL 位于服务器 artifact 目录，见各自 `summary.json`。
- DeepSeek 共享硬上限为 ¥45，至少留 ¥5。账本最近核验为保守计费 ¥11.429、估算 ¥5.715、无未结预留；历史共 1,296 次请求、3,785,366 prompt tokens、913,799 completion tokens。只看本次 run traces 并按 `request_id` 去重，有 824 个唯一请求：MemRSI 240、MemRL 472、MemFactory reward 112。修正 MemRL 为 held-out query-only 后的 API-free 初步核算使用 Qwen3-1.7B tokenizer 代理五臂 reader prompts，输出按每题 128 tokens 上限计，8,410 单元的 prompt+completion 预算上界代理约 ¥34.022；当时 1,074 条 GRPO memory 尚未生成，按对应 base memory 代理。加上现有账本为 ¥45.451，略高于 ¥45 硬上限；Qwen 与 DeepSeek tokenizer 不同，且实际 completion 通常低于 128 tokens，因此不是最终成本预测。推理完成后须对冻结的完整 contexts 重算，并逐请求由共享账本限制实际 usage。评测尚未启动，Held-out reader API 精确缓存命中预期为 0。

### API 账本与 GPU 开销

下表由共享 ledger `memrsi-penguin/artifacts/2026-12-11-memorybench-locomo-v1/api/calls.jsonl` 按调用用途汇总，仅读取 usage、状态和计费字段，没有读取或导出请求正文。人民币“估算”是本地计费估算；“预算占用上限”是账本为硬预算预留的保守值。DeepSeek 未返回实扣账单，实际扣费仍未知。

| 阶段/方法 | API 尝试 | 成功 | Prompt tokens | Completion tokens | 估算成本 | 预算占用上限 |
|---|---:|---:|---:|---:|---:|---:|
| MemRSI memory write | 241 | 237 | 2,718,066 | 880,713 | ¥4.5284 | ¥9.0568 |
| MemRL train/query/reward | 943 | 943 | 1,036,586 | 30,941 | ¥1.1468 | ¥2.2936 |
| MemFactory GRPO reward | 112 | 112 | 30,714 | 2,145 | ¥0.0393 | ¥0.0786 |
| 共享账本合计 | 1,296 | 1,292 | 3,785,366 | 913,799 | **¥5.7145** | **¥11.4290** |

硬预算为 ¥45，账本当前保留额余量 ¥33.571。旧版 API-free reader 预算代理约 ¥34.022，高于余量约 ¥0.451；生成该代理时 GRPO memory 未完成，使用 base memory 近似。五臂 memory 现已生成，但必须先冻结 contexts 并重新精算，不能直接按旧代理启动全量 API 评测。当前主实验没有 held-out reader API 调用。

| 本地阶段 | 设备 | 完成量/耗时 | Peak allocated | Peak reserved | 长度上限/训练情况 |
|---|---|---:|---:|---:|---|
| MemFactory GRPO training | GPU2 单卡，Qwen3-1.7B LoRA r=8 | 16 次有效更新；1,610 秒 | 6.52 GiB | 6.58 GiB | 27 组 rollout，11 组零方差跳过；reload logits max diff=0 |
| MemFactory base memory generation | GPU2，Qwen3-1.7B | 1,682 cases；6,496 秒 | 5.61 GiB | 7.55 GiB | 378/1,682（22.5%） |
| MemFactory GRPO memory generation | GPU2，Qwen3-1.7B + LoRA | 1,682 cases；9,892 秒 | 5.63 GiB | 7.80 GiB | 365/1,682（21.7%） |
| prepare / MemRSI / MemRL Python stages | CPU | 99 / 430 / 424 秒 | 不适用 | 不适用 | 未分配 GPU |

显存换算使用 1 GiB = 2³⁰ bytes，峰值取阶段 `summary.json`。逐阶段 GPU/进程快照在服务器 manifests 和 `resources_before.json`。GPU2 与 GPU3 显存没有合并计算。

## 验证、结果与下一步

- 评测前审计修正：MemRL held-out 经验仅按问题语义检索，category 留给 scorer/report；MemFactory memories 从各自 inference config 指定的输出路径加载。修正发生在任何 held-out score 或 API reader 调用之前。新评测集成测试已通过；完整测试套件待本次代码改动后复跑。
- 集成测试：此前完整一轮为 58 passed、4 warnings；运行环境需使用训练 venv 的 Transformers 4.51.3，系统 Transformers 4.40.2 曾导致 Qwen3 import failure。详细近期 contract 和 package 验证见 [preflight verification](../preflight-tests/verification.json) 与 [toolkit smoke](../preflight-tests/2026-12-11-penguin-toolkit-package/README.md)。
- 当前结果：MemFactory base/GRPO memories 均已生成，但尚未运行 `stage=evaluate`；没有五方法 leaderboard、最终指标或 per-method reader cost/runtime 汇总。GPU2/3 当前有其他高利用率进程，本次没有更改任何其他进程。
- 后续顺序：等待生成完成并核实 1,682 条唯一 case；冻结五臂 contexts；在 API 账本 ¥45 上限内完成 8,410 个单元，保留失败记录；再导出 Penguin 主榜与 adversarial 包、conversation cluster bootstrap 和最终分析。任何缺失单元均不得标成完整榜单。
- 大模型、原始数据、完整日志、API cache/账本和 generated memories 留在 server artifact directory：`/gemini/code/Tele-lr/RSI/Penguin-Integration/memrsi-penguin-integration/memrsi-penguin/artifacts/2026-12-11-memorybench-locomo-v2/`。本 run 目录只保存 README 和后续精简分析文件。

## 性能测试与阶段结果列表

这里把软件/接口检查、已完成的小样本 QA 结果、记忆生成吞吐和目标五臂 benchmark 分开列出。当前确实有可报告的性能数据，但**完整 held-out 五方法 reader benchmark 还没有分数**；不能把 memory 生成完成或 Penguin parser 通过写成 QA 性能结果。

### 已有 QA 性能结果

| 实验 | 数据与规模 | Full-history 对照 | MemRSI | 观察 | 证据边界 |
|---|---|---:|---:|---|---|
| DeepSeek paired24 | Mem-Gallery 前缀开发数据，3 conversations、9 sessions、24 paired QA | judge 0.8125；judge≥0.5 87.50%；token F1 0.536225；EM 0.416667 | judge 0.8125；judge≥0.5 87.50%；token F1 0.541676；EM 0.416667 | judge/EM 逐题 0 胜、24 平、0 负；F1 均差 +0.005452（5 胜、14 平、5 负）；MemRSI reader input 247,727 tokens，对照 143,517（+72.6%） | API-adaptation 小样本；仅 3 个 conversation，非随机抽样、非 held-out；DeepSeek judge，不是原论文 Llama-3.3 judge |

paired24 总计 105 次 API 请求、589,570 tokens，约 202 秒；按当日 DeepSeek 价目估算 USD 0.05038862（不是账单实扣）。其中 MemRSI manager 写入成本占 USD 0.03567203；含写入后总费用约为 full-history 对照的 7.49 倍。逐项结果和请求统计见[配对实验报告](../../../00-docs/experiments/2026-12-11-MemRSI-Penguin-DeepSeek与训练试验.md)。这组结果说明接口和评分链路跑通，但未显示 judge/EM 提升，也没有证明记忆压缩或成本优势。

### LoCoMo 五臂主实验状态

| 方法 | memory / QA 准备状态 | held-out QA 评分 | 主榜状态 |
|---|---|---|---|
| `rag` | raw-dialogue 检索上下文已准备 | 未运行 | 无分数 |
| `memrsi` | 8 个 held-out conversations、234 sessions 的 memory 与 transaction 已生成 | 未运行 | 无分数 |
| `memrl` | 236 条训练案例、701 次 Q update；冻结 bank；held-out 不更新 | 未运行 | 无分数 |
| `memfactory_base` | held-out 1,682/1,682 memories 已生成 | 未运行 | 无分数 |
| `memfactory_grpo` | 16 个有效训练更新；held-out 1,682/1,682 memories 已生成 | 未运行 | 无分数 |

五臂计划覆盖 1,682 QA × 5 方法 = 8,410 个 reader 单元，其中主榜 1,307 QA，adversarial abstention 分榜 375 QA。要产生可比较的主榜，仍需执行 `stage=evaluate`、完成 scorer/失败记录核验、按 8 个 held-out conversations 做 cluster bootstrap，并生成 Penguin benchmark package/scoreboard。当前 API 账本估算占用 ¥11.429，旧版全量 reader 代理预算约 ¥34.022，超过 ¥45 硬上限下的可用余量约 ¥0.451；在以冻结 contexts 重算预算、确认能保留至少 ¥5 余量前，不启动全量 reader API 评测。

### 与 MemRSI 原论文 LoCoMo 主实验对照

| 来源与方法 | LoCoMo 指标 | 样本/协议 | 与本项目的关系 |
|---|---:|---|---|
| 原论文 MemRSI-Env | Judge 68.8/100 | 论文主实验；Qwen3.5-9B answer agent、论文指定检索/证据链和 Llama-3.3 judge | 论文基线 |
| 原论文 MemRSI-Warmup | Judge 71.3/100 | 同论文主实验控制 | 论文基线 |
| 原论文 MemRSI | Judge 74.0/100 | 同论文主实验；三个主基准平均为 77.5，较最强受控基线高 8.6 点 | 论文主结果；不是本项目复现值 |
| 本项目 MemRSI API paired24 | DeepSeek judge 81.25/100；token F1 0.541676；EM 0.416667 | 24 QA、3 个开发 conversation；完整历史对照 judge 同为 81.25，EM 同为 0.416667 | 小样本 API-adaptation；**不得计算 81.25−74.0 并称为提升** |
| 本项目五臂 LoCoMo held-out | 暂无 | conversation-held-out 1,682 QA，五方法统一 DeepSeek reader/scorer 的结果尚未产生 | 这是待完成的目标 benchmark |

论文表中的 LoCoMo 是 1,174 个问题，并使用论文自己的 manager、answer agent、检索/证据恢复与 judge；本项目 paired24 使用 24 个训练前缀开发 QA、DeepSeek reader/judge，题目集合和评测协议均不同。分数虽都能写成 0–100 的 judge 点数，仍不具备直接数值可比性。参考论文完整表格和训练协议见[MemRSI 论文整理](../../../11-baselines/01-selected/2026_arXiv_MemRSI%20learning%20self-improving%20memory%20agents%20via%20recursive%20policy-harness%20evolution/2026_arXiv_%E6%96%B9%E6%B3%95_MemRSI_Learning_Self-Improving_Memory_Agents_via_Recursive_Policy-Harness_Evolution.md)。

### 训练与推理资源性能

| 阶段 | 完成量 | 用时 | 峰值显存 | 质量/执行检查 |
|---|---:|---:|---:|---|
| MemFactory GRPO 训练 | 16 有效更新；27 rollout groups（11 组零方差跳过） | 1,610 秒 | 6.52 GiB allocated / 6.58 GiB reserved | 保存、重载 logits 最大差 0；reduced-scale，不等于论文训练复现 |
| MemFactory base memory 生成 | 1,682 条 | 6,496 秒 | 5.61 / 7.55 GiB | 378 条（22.5%）触及长度上限 |
| MemFactory GRPO memory 生成 | 1,682 条 | 9,892 秒 | 5.63 / 7.80 GiB | 365 条（21.7%）触及长度上限 |
| 集成测试 | Python integration suite | 最近记录 58 passed、4 warnings | 不适用 | 验证集成逻辑，不测 QA 模型优劣 |
| Penguin toolkit/package/parser | typecheck、package test、format、pack、固定版 scoreboard parser | 已完成 | 不适用 | 离线格式契约通过；不是线上 leaderboard 或宿主 Session 性能 |

显存均为 GPU2 单卡测量，未把 GPU2/GPU3 相加。资源核算和 API ledger 明细仍以本 README 前文为准；上述 QA、运行时和一致性指标含义不同，不应合并成单一“性能分”。
