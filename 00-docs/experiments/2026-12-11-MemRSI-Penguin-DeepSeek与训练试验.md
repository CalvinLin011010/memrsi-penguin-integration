---
date: 2026-12-11
server: 202612-zhangj-4a
evidence: API-adaptation / smoke / reduced-scale
---

# MemRSI 接入 Penguin：DeepSeek 配对实验与训练可行性

## 本轮完成了什么

MemRSI 的上游 transaction parser/executor 已由独立 Python runtime 驱动；DeepSeek 完成真实记忆写入、读取问答、judge 和配对结果导出。Penguin toolkit 已构建并通过真实 package loader admission；生成的 scoreboard 由固定 platform 源码的官方 parser 读取成功。另完成 Qwen3-1.7B 的单步和 8 步 warmup SFT、adapter 保存和重载一致性。单步 chat gate 的 schema/来源检查通过；8 步模型虽然 schema 合法，后续来源审计发现虚构 ID，不能视为完整 generation gate 通过。

**这不是 MemRSI 论文复现，也没有证据证明本轮 API 记忆适配优于完整历史基线。** 24 个配对 QA 的 judge 和 exact match 逐题完全相同。MemRSI F1 仅高 0.00545，reader 输入 token 反而约为基线的 1.73 倍。

Memory Benchmark 五方法当前进度、分方法 API 用量/费用估算和训练/推理显存表见 [LoCoMo v2 run README](../../01-exps/202612-zhangj-4a/2026-12-11-memorybench-locomo-v2/README.md)；Penguin package 规范核对和整合后的资源表见 [建模与 PenguinHarness 集成笔记](../../01-exps/202612-zhangj-4a/2026-12-11-memrsi-penguin-integration-review/README.md)。

代码与操作：[运行指南](../../memrsi-penguin/README.md)；[执行计划](../share/planning/2026-12-09-MemRSI/2026-12-11-implementation-plan.md)；[主规划更新](../share/planning/2026-12-09-MemRSI/MemRSI-Penguin集成与实验规划.md)。

## 来源、环境和资源

| 对象 | 固定来源或实际配置 |
|---|---|
| MemRSI | `Litong-Liu/MemRSI@c294fbe0f6236469a53ce9d9f27b3901942e189d` |
| Penguin RSI platform | `Prism-Shadow/penguin-harness-rsi-platform@e7f50c2197da0d3d1581df98c36a883bcf9d551d` |
| PenguinHarness | `Prism-Shadow/penguin-harness@f37e28cbad4e43531edb5ec5011ade37c8dc5e41` |
| SDK | `@prismshadow/penguin-core@0.2.19`，Node 24.12.0 |
| API | `https://api.deepseek.com/v1/chat/completions`；request/response model=`deepseek-flash` |
| 官方模型描述 | 当日 `/models` 与价格文档核验；`deepseek-flash` 对应 `DeepSeek-V4.1-Flash-1017`，不提供不可变 checkpoint revision |
| Python | `.venv/memrsi-api` / `.venv/memrsi-train`，Python 3.11.8；局部 overlay，不修改全局包 |
| 训练 | torch 2.1.2+cu121，Transformers 4.51.3，PEFT 0.15.2，单张 GPU2 |
| 本地模型 | `/gemini/code/AgenticRL/model/Qwen/Qwen3-1.7B`；本地模型文件以 SHA-256 固定，下载未保留可验证 Hub revision |
| CPU/RAM | 每运行 4 CPU threads，dataloader workers=0；主机约 424 GiB available RAM |
| GPU2/3 首次快照 | 约 35.6 / 27.7 GiB free，但已存在 70% / 100% compute utilization；没有停止任何其他进程 |
| 磁盘 | `/tmp` 所在本地盘约 1.2 TiB available；JuiceFS 的 `df` 出现负用量/16E 异常，不把它当作可信容量 |

原始 checkout 保留在 `memrsi-penguin/upstream/`，没有修改 tracked source。合成代码位于 `memrsi-penguin/integration/`。每个 run 的 manifest 保存当时的 GPU、进程、CPU affinity、RAM、磁盘、软件版本和集成 Python 文件 SHA-256。集成代码当前是工作分支中的未提交改动，不能只用仓库原始 `0b9d315` 复现新代码；上游 commit 与本项目工作文件 hash 分开记录。

## 已执行运行

| Run | 证据类别 | 结果 |
|---|---|---|
| [provider probe](../../01-exps/202612-zhangj-4a/preflight-tests/2026-12-11-deepseek-probe/README.md) | smoke | 1 次真实 JSON 请求成功，43 tokens |
| [transaction smoke](../../01-exps/202612-zhangj-4a/preflight-tests/2026-12-11-memrsi-api-smoke/README.md) | API-adaptation / smoke | 1 session、1 paired QA；15 个 ADD，严格合法；5 次 API、21,802 tokens |
| [paired24](../../01-exps/202612-zhangj-4a/preflight-tests/2026-12-11-memrsi-deepseek-paired24/README.md) | API-adaptation | 3 conversations、9 sessions、24 paired QA；105 次 API、589,570 tokens |
| [raw SFT gate](../../01-exps/202612-zhangj-4a/preflight-tests/2026-12-11-memrsi-qwen3-1.7b-sft-gate/README.md) | reduced-scale / smoke | 1 optimizer step、保存/重载通过；生成格式 **失败**，原始记录保留 |
| [chat SFT gate](../../01-exps/202612-zhangj-4a/preflight-tests/2026-12-11-memrsi-qwen3-1.7b-chat-gate/README.md) | reduced-scale / smoke | 1 optimizer step、保存/重载、严格 transaction 均通过 |
| [SFT8](../../01-exps/202612-zhangj-4a/preflight-tests/2026-12-11-memrsi-qwen3-1.7b-sft8/README.md) | reduced-scale | 8 完整样本、8 optimizer steps；保存/重载与 schema 通过，来源 ID 检查失败 |

每项 run README 都包含实际命令、来源、配额、时间、偏离、下一决策。大产物目录和逐文件大小/SHA-256 在各自 `artifact_inventory.json`，没有把权重、原始日志、记忆轨迹、QA 正文或答案放进文档/Git。

## API 数据与评分协议

使用作者仓库 `episodes_train15_grpo_session.jsonl`，来源 Mem-Gallery revision `af912daba984e896e253016b7c7e334ef92c2a6f`。文件 SHA-256 为 `e6e3b8a8ae9add62e8745d63d931d7d51c583420d7584d958e6f9be5ec09d622`；审计得到 15 conversations / 181 sessions / 1,091 QA。Fashion dev 与四个 test conversations 均未进入选择。

配对运行预先固定前三个 conversation、每个前三个 session，按 conversation 轮转分配 24 个 QA，每个 conversation 内按原始顺序选取，排除含 `question_image` 的问题。选择清单在运行前写入 `selection.json`。这是方便复核的训练前缀开发实验，不是随机采样或 held-out 估计；带 caption 的视觉问题仍保留，类别为 VS 4 / MR 3 / CD 6 / TR 5 / FR 5 / KR 1。

每个 session 从其真实先前 bank 开始写入。manager 只见 observations 和已有 memories，不见 QA/gold。完整历史与 MemRSI reader 在相同 session 结束时回答相同问题，reader 不见 gold，judge 才单独接收 gold。方法调用顺序交替，避免始终同一种方法先请求。没有跨 conversation 共享 bank，也不把未来 session 交给当前 reader。

使用原始 `build_manager_prompt`、严格 parser 和 deterministic executor；非法输出按原始 ADD fallback 执行且保留非法标记。reader 使用全部 prefix 记忆，未使用论文的 Qwen3-VL/GME embedding、top-k 或像素输入。共同 reader/judge 为 `deepseek-flash`、temperature=0、thinking disabled，reader/judge 各最多 512 output tokens；manager 最多 16,384。整个 paired run 限制 140 API attempts / 800,000 tokens，context character cap 为 160,000，超限直接失败、不静默截断。

token F1 和 EM 直接调用上游 `baselines.evaluation`；F1 使用 Porter stemming multiset overlap，EM 使用未 stem 的标准化文本。judge 沿用上游 0/0.25/0.5/0.75/1 rubric，但换成 DeepSeek，区别于论文 Bedrock Llama-3.3-70B。两个方法共用同一 judge 配置。

## 配对结果与成本

| 方法 | QA | judge mean | judge ≥0.5 | token F1 | EM | reader input tokens |
|---|---:|---:|---:|---:|---:|---:|
| Full history | 24 | 0.8125 | 0.8750 | 0.536225 | 0.416667 | 143,517 |
| MemRSI API | 24 | 0.8125 | 0.8750 | 0.541676 | 0.416667 | 247,727 |

judge 与 EM 逐题 **0 胜 / 24 平 / 0 负**。F1 为 **5 胜 / 14 平 / 5 负**，平均差 +0.005452。只有 3 个 conversation，QA 彼此相关，本轮不计算把 24 道题误当独立样本的显著性结论。各 conversation 的 judge 均值，两方法分别同为 0.625 / 1.0 / 0.8125。

9/9 transaction 严格合法，177 ADD、2 UPDATE、0 DELETE、0 NOOP，最终 memory counts 为 56 / 71 / 50。每个 bank snapshot 的 records 均有 provenance，记录到的 source IDs 均出现在已观察 prefix；这证明格式与来源覆盖，不证明记忆内容全部正确。

MemRSI 平均 reader context 为 38,348.5 chars，完整历史为 24,914.2 chars。当前全量结构化 metadata 与细粒度 ADD 造成信息膨胀；reader input tokens 高 72.6%，没有实现 memory 压缩。被选 QA 都位于前两 session，第三 session 仍执行写入并计入总写入成本，因此该总成本还包含未被这 24 道题使用的最后三次写入。

| 费用部分 | 按实际 cache hit/miss/output tokens 的 USD 估算 |
|---|---:|
| MemRSI manager，9 requests | 0.03567203 |
| Full-history reader + judge | 0.00593444 |
| MemRSI reader + judge | 0.00878215 |
| paired24 总计 | **0.05038862** |

时间为北京时间 00:26:03–00:29:25，约 202.15 秒，位于官方 off-peak。价格来源是当日官方页面：cache hit/miss/output 分别 USD 0.003/0.15/0.6 每百万 tokens。**这是价格表估算，不是 provider 账单实扣。**原始账本保留 `cost_usd=null`，另以 `api_cost_estimate.json` 记录估算、来源和快照 hash，避免把未知实扣写成零。105 requests 全部成功且无重试。将写入也计入 MemRSI，当前方法总成本约为基线的 7.49 倍。

## 本地训练结果与失败归因

用户本轮优先推进 MemRSI，故选用本机已有 Qwen3-1.7B 做 MemRSI warmup 的资源适配；未扩展运行 MemFactory。原始 69 条 Gemini SFT train 中，没有任何完整样本能放进 8,192-token 上限。12,288-token 上限保留 8 条完整样本，排除其余 61 条并写出 indices；没有截断目标 JSON。validation 9 条和 held-out QA 未参与选版。

采用 BF16、SDPA、LoRA r=8 / alpha=16、q/k/v/o projections、AdamW lr=5e-5、batch=1、gradient checkpointing、seed=0。3,211,264 个参数可训练。仅计算 completion tail 的 logits 来降低大词表 logits 显存；对照测试确认它与全序列 masked completion CE 的 loss 和梯度一致。

第一次 raw prompt gate 能更新参数并重载，但生成包含说明、Markdown fences 和重复 JSON，达到 1,024-token cap，严格 parser 拒绝。没有通过清洗字符串或放宽 parser 把失败改写成成功。第二次采用 Qwen3 chat template，在训练和生成时一致设置 `enable_thinking=False`，单步 gate 的格式检查通过。此模板变化是更换基座后的明确协议偏离。

| gate / run | optimizer steps | 变化的 LoRA 张量 | reload 最大误差 | 合成 transaction | allocated / reserved GiB | 端到端秒 |
|---|---:|---:|---:|---|---:|---:|
| raw gate | 1 | 112 | 0 | 失败 | 10.483 / 11.029 | 99.33 |
| chat gate | 1 | 112 | 0 | 通过 | 10.483 / 11.029 | 42.81 |
| chat SFT8 | 8 | 224 | 0 | schema 通过，来源失败 | 10.483 / 12.195 | 74.32 |

SFT8 每步约 3.83–4.85 秒，loss 为不同样本的 0.501–0.971，不能将首尾数值当作学习曲线。adapter weight 文件约 12.87 MB；完整 hash、配置、tokenizer、optimizer/RNG 路径在运行 inventory 中。optimizer 状态已保存，但未执行断点恢复验证；已验证的是重新加载 base+adapter 的 logits 完全一致。完成后 GPU2 回到运行前约 4,552 MiB 占用。

后续源 ID 复核发现，chat gate 输出的 `source_dialogue_ids=["D1:1"]` 正确，但 SFT8 输出 `["D1:1:1"]`，该 ID 并不在合成 observation 中。原始 `summary_final.json` 的 `generated_transaction_valid=true` 仅表示 schema 合法，原始文件保持不变；独立 [generation_audit.json](../../01-exps/202612-zhangj-4a/preflight-tests/2026-12-11-memrsi-qwen3-1.7b-sft8/generation_audit.json) 记录完整 gate 失败。runtime 已新增来源 gate 与回归测试，未来不会只凭 schema 合法输出 completed。没有通过规则修补生成 ID 来掩盖模型错误。

**训练已实际发生，但 SFT8 未通过来源完整性 gate，也尚无训练增益结论。**没有 paired base-vs-trained QA、验证集 loss、9B training、SC-GRPO、credit assignment evolution 或完整论文评测。

## Penguin 交付与验证边界

toolkit 源码在 `memrsi-penguin/integration/plugins/memrsi-rsi-toolkit/`，按 AWM data-only package 模式提供 card、Skill、`ifaces.json`、README、LICENSE；Python/CUDA 不进入 npm package。真实 `readLibraryPackage` 识别了 `memrsi-rsi-toolkit`、`rsi` category、一个 Skill、`modules=false`。包构建、typecheck、格式、pack 验证均有本地命令。

官方 `parseScoreboard` 对 paired24 读出两条 evaluation，每条 24 cases，score 均为 81.25。转换明确是 `100 * judge_score`；未把 paired delta 当榜单分数。scoreboard 的 `session_id` 是本地 trace identity，尚未与真实 Penguin Session ID 建立链接。

平台 fixed commit 的 seeds 只有 Example / Sec / GDPEVO，没有匹配 memory benchmark。没有用完全不同的 Sec/GDPEVO 任务假装做横向 memory 比较。下一步需要社区 memory benchmark 或共同冻结的 memory dataset/split/reader/scorer 才能比较既有方法。

源码声明的 `@penguinharness/rsi-workbench@0.2.1` 不在当日 npm registry（最高为 0.2.0），所以 scoreboard 验证直接使用固定源代码；没有悄悄换版。完整 Penguin UI、公开 npm release、marketplace index、远端 leaderboard 均未操作。

局部验证已经覆盖 provider 错误/预算/secret、split、executor fallback、配对 denominator、runner failure artifact、SFT loss/gradient 等价和 chat boundary。原始上游完整 suite 在 API 环境 collection 因旧 Transformers 不支持 Qwen2VL 失败；在训练 overlay 又因未装 `qwen_vl_utils` 的视觉/vLLM module 失败。该未使用路径的失败记录保留，不能声称论文全栈已通过。最终实际检查命令与结果写入 [verification.json](../../01-exps/202612-zhangj-4a/preflight-tests/verification.json)。

## 下一决策

1. 保留 API runtime 和 1.7B SFT 入口，先定义共同的 memory benchmark 与 development/held-out 分工。当前 24-QA 是联调证据。
2. 对 API memory 优先加入与论文明确区分的 retrieval/context budget 配对，测量正确率、memory inflation、写入/读取成本。现配置没有证明收益，不按相同配方扩大长实验。
3. 对本地 SFT 先解决/量化 source ID 幻觉，冻结 base-vs-trained 与多样本 provenance 验证协议，再考虑扩大训练。当前 SFT8 不通过来源 gate，不按该 checkpoint 直接启动长训练。
4. Qwen3.5-9B 与 SC-GRPO 仍需独立环境/模型下载/每卡显存门槛；本轮没有将 GPU2+3 的显存合计视为单卡 60 GiB。

分析可重跑 `integration/scripts/summarize_run.py`；运行指南给出 CLI，全部原始证据保持在服务器 ignored artifacts，报告中的数字可从过滤 case metrics、API usage 和训练 steps 复核。
