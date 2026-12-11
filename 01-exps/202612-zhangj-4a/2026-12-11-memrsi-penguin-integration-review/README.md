---
date: 2026-12-11
server: 202612-zhangj-4a
evidence: implementation-review / reduced-scale / API-adaptation
---

# MemRSI 建模与 PenguinHarness 集成核对

## 当前结论

MemRSI、MemRL、MemFactory 与 RAG 已接入同一套 LoCoMo 五方法离线 benchmark runner；MemFactory base 与训练后 GRPO 两套 held-out memories 已经完整生成。Penguin 侧已完成 data-only toolkit 的本地构建、真实 package loader 检查、Benchmark package 检查和固定版官方 scoreboard parser 检查。**完整 held-out reader 评测还没有开始，五方法主榜没有分数，尚无 Penguin 导入包或真实宿主 UI/session 验收。**

这轮可确认的是 Python 集成实现和 Penguin 离线格式适配，不代表 MemRSI 原论文训练流程复现，也不代表外部 leaderboard 已经发布。

## 建模和融入方式

上游仓库与合成适配层分开放置，便于溯源和对照：

- MemRSI、MemRL、MemFactory、LoCoMo 和 Penguin 源码与锁定版本见 [`sources.lock.json`](../../../memrsi-penguin/sources.lock.json) 及 [`upstream/`](../../../memrsi-penguin/upstream/)。
- 实验 runner 位于 [`integration/memory_benchmark/`](../../../memrsi-penguin/integration/memory_benchmark/)，实现数据切分、记忆方法适配、检索、预算控制、评估和 Penguin 导出；既有 MemRSI development runtime 单独位于 [`integration/memrsi_penguin/`](../../../memrsi-penguin/integration/memrsi_penguin/)。
- Penguin data-only 插件位于 [`integration/plugins/memrsi-rsi-toolkit/`](../../../memrsi-penguin/integration/plugins/memrsi-rsi-toolkit/)。插件声明 toolkit card 和 Skill；Python/CUDA 推理环境、密钥、数据、权重和 run artifact 不进入 npm package。Skill 负责调用已安装仓库里的隔离 Python runtime，并要求区分离线 scoreboard 与真实 Penguin Session。

Memory Benchmark 固定五臂：`rag`、`memrsi`、`memrl`、`memfactory_base`、`memfactory_grpo`。LoCoMo 使用 `snap-research/locomo@3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376`；训练/开发域为 `conv-26`、`conv-30`，测试 held-out 为其余 8 个 conversation，共 1,682 QA。主榜为 1,307 道类别 1–4 问题，375 道类别 5 拒答题分榜。五臂共用 DeepSeek `deepseek-flash` reader、temperature 0、禁用 thinking、8,000 UTF-8 byte evidence cap；本地 E5 retrieval。此协议属于本项目统一定义的 benchmark 和方法适配，不等同于任一上游论文完整复现。

MemFactory Qwen3-1.7B 的 LoRA GRPO 更新了 16 次有效 step；27 个 rollout groups 中 11 个零方差组跳过，Fresh-load adapter logits 最大绝对误差为 0。该设置是 reduced-scale。生成器在训练域和 held-out domain 各自构建记忆；测试 QA/答案不输入 memory generator。Held-out MemRL 仅按 query 检索被冻结的训练经验，测试反馈不更新 Q 值。更完整的 split、模型 revision、协议和资源信息在 [Memory Benchmark run README](../2026-12-11-memorybench-locomo-v2/README.md) 与服务器 artifact manifest。

## 目前实验产物与结果边界

### 一眼可见的性能结果

| 结果类型 | 实测结果 | 结论边界 |
|---|---|---|
| MemRSI API paired24 QA | 24 题：DeepSeek judge 0.8125（Penguin 显示 81.25/100）、EM 0.416667；与 full-history 对照的 judge/EM 完全相同；token F1 0.541676 vs 0.536225（差 +0.005452） | 3 个开发 conversation 的小样本适配；没有 held-out 或统计胜出结论 |
| paired24 成本与延迟 | 105 次 API、589,570 tokens、约 202 秒；价目表估算 USD 0.05038862；MemRSI 含写入成本约为对照 7.49 倍 | 估算非实扣；reader 输入 token 多 72.6%，未证明压缩/成本优势 |
| 本地生成/训练吞吐 | MemFactory base 1,682 memories / 6,496 秒；GRPO 1,682 / 9,892 秒；训练 16 有效更新 / 1,610 秒 | GPU2 单卡，显存峰值约 5.61–6.52 GiB allocated；reduced-scale |
| 五方法 held-out 主榜 | `rag`、`memrsi`、`memrl`、`memfactory_base`、`memfactory_grpo` 当前均没有 reader QA 分数 | 五臂评测未启动；memory 已生成不等于回答性能已测 |

原论文 LoCoMo 主实验给出 MemRSI-Env 68.8、MemRSI-Warmup 71.3、MemRSI 74.0 judge points；本项目 24 题 paired run 的 81.25/100 与论文不是同协议结果，不能据此称本项目超过论文。分数、协议边界及五臂状态的完整对照见 [LoCoMo v2 性能与论文对照表](../2026-12-11-memorybench-locomo-v2/README.md#性能测试与阶段结果列表)。

MemFactory base 和 GRPO 两个 held-out memory 文件各包含 1,682 个唯一 case ID，GRPO 输出顺序与输入顺序一致，schema 含 `case_id`、`memory`、`token_usage`、完成原因和耗时字段，不含答案。GRPO 文件 SHA-256 为 `e1e83a9e4449fe1d3d6a1d5fda6e2ce67962b1f02ddf0747649801d06ee6d64a`。原始大产物留在服务器：[`memrsi-penguin/artifacts/2026-12-11-memorybench-locomo-v2/`](../../../memrsi-penguin/artifacts/2026-12-11-memorybench-locomo-v2/)。

| 已完成项 | 观察值 | 解释边界 |
|---|---:|---|
| MemFactory base held-out memory generation | 1,682/1,682；6,496 秒；peak allocated 约 5.61 GiB；长度受限 memory 378 条（22.5%） | memory 生成完成，不是 QA reader 评分 |
| MemFactory GRPO held-out memory generation | 1,682/1,682；9,892 秒；peak allocated 约 5.63 GiB；长度受限 memory 365 条（21.7%） | 训练后 adapter memory 生成完成，不是准确率指标 |
| MemFactory GRPO 训练 | 16 有效更新；27 组尝试；11 组因零方差跳过；reload 校验通过 | reduced-scale；无 paper-scale 结论 |
| API 配对开发试验 | MemRSI paired24：24 QA；F1 0.541676 vs full-history 0.536225；EM/judge 均值相等 | 训练域前缀小样本，不是 held-out；不作显著性或胜出结论 |
| Penguin 契约 smoke | package loader、benchmark archive/package 与 scoreboard parser 检查通过 | 离线兼容性，不等于部署实例 UI 或 Session 验收 |

截至本次检查，MemFactory GRPO 推理进程与小时监测 screen 均已退出，日志末尾标记生成完成；没有活跃的本项目 benchmark 推理进程。GPU2/3 当前有其他高利用率进程，本次未触碰。下一步应先基于完整冻结 contexts 重算 API 硬预算，再决定是否启动 DeepSeek evaluate；API 账本上限为 ¥45，且应保留至少 ¥5。不能把先前 proxy 预算当成已验证的成本。

早期 smoke 和失败 gate 已集中在 [preflight-tests/](../preflight-tests/README.md)，不是主榜结果。

## API 成本与本地资源

完整 ledger、逐阶段配置和显存快照见 [Memory Benchmark run README](../2026-12-11-memorybench-locomo-v2/README.md)。DeepSeek 未返回实际账单金额，估算和预算保留额分开列出。

| 工作负载 | API 用量与成本 | GPU 峰值、耗时 | 当前状态 |
|---|---|---|---|
| MemRSI memory write | 241 次尝试（237 成功）；输入 2,718,066、输出 880,713 tokens；估算 ¥4.528，预算保留 ¥9.057 | CPU，无 GPU 分配 | 8 个 held-out conversation 的 memory 已生成 |
| MemRL train/query/reward | 943 次调用；输入 1,036,586、输出 30,941 tokens；估算 ¥1.147，预算保留 ¥2.294 | CPU，无 GPU 分配 | 训练经验冻结，held-out query-only |
| MemFactory GRPO reward | 112 次调用；输入 30,714、输出 2,145 tokens；估算 ¥0.039，预算保留 ¥0.079 | GPU2；6.52/6.58 GiB allocated/reserved；训练 1,610 秒 | 16 个有效更新，11 个零方差组跳过 |
| MemFactory base memory inference | 无 API；本地 Qwen3-1.7B | GPU2；5.61/7.55 GiB；1,682 条用时 6,496 秒 | 378 条（22.5%）达到长度上限 |
| MemFactory GRPO memory inference | 无 API；本地 Qwen3-1.7B + LoRA | GPU2；5.63/7.80 GiB；1,682 条用时 9,892 秒 | 365 条（21.7%）达到长度上限 |
| 共享 API ledger 合计 | 1,296 次尝试（1,292 成功）；输入 3,785,366、输出 913,799 tokens；估算 ¥5.715、预算保留 ¥11.429 | — | ¥45 上限剩余 ¥33.571；held-out reader 未调用 |
| 8,410 单元 reader 评测预算 | 旧版 tokenizer 代理约 ¥34.022，比当前上限余量多约 ¥0.451 | — | 代理生成时 GRPO memory 未完成；需按冻结 contexts 重算 |

先前 MemRSI paired24 开发试验的 DeepSeek 价格表估算为 USD 0.05038862（不是实扣），细项见[实验报告](../../../00-docs/experiments/2026-12-11-MemRSI-Penguin-DeepSeek与训练试验.md)。Qwen3-1.7B 本地 SFT gate 的 peak allocated/reserved 为单步 10.48/11.03 GiB、SFT8 10.48/12.20 GiB；SFT8 因 provenance source ID 错误未通过完整 gate。API 费用与本地 GPU 资源分开核算。

## PenguinHarness 规范一致性

| Penguin 约定 | 当前实现/验证 | 状态 |
|---|---|---|
| 插件以 data-only library/card + Skill 提供能力，Python runtime 与密钥不打进插件 | toolkit 的 `package.json` 只打包 card、Skill、接口声明、README、LICENSE；插件源码没有在线请求或凭据 | 一致；由真实 package loader smoke 验证 |
| Benchmark package 使用稳定 id、`benchmark_config.toml`、每个 case 的 `statement/README.md` 与 evaluator-only `rubric/README.md` | `integration/memory_benchmark/penguin.py` 导出两份 benchmark ZIP：主榜和拒答榜；rubric 与 statement 分开 | 设计遵循；本轮完整评测未完成，最终 ZIP 尚未生成/验收 |
| 导入包不携带 `scoreboard.yaml`、run state、dot entries 或外部历史 | exporter 按 Penguin archive contract 输出冻结数据包，不把本地 trace 当作宿主 session | 有 exporter/parser smoke；全量导出尚未实际运行 |
| `scoreboard.yaml` 字段及分数语义需可被官方 parser 读取 | paired24 scoreboard 已通过固定 `penguin-harness-rsi-platform` 源码的 parser，输出两条 evaluation、每条 24 cases | 一致性已验证，但属于早期开发 run；不是五臂 leaderboard |
| `session_id` 必须是真实宿主 Session，不能伪造 | 离线记录显式使用本地 trace identity；文档提示不等于 Penguin Session | 边界清楚；尚无宿主 Session 链接 |
| benchmark id、状态、案例和评分维度符合 Penguin seed/榜单语义 | 本次定义独立 Memory benchmark；held-out F1 主榜与 adversarial abstention 分榜，不复用不相关 Sec/GDPEVO 榜 | 设计上对齐；需在全量报告生成后复验 |
| 在目标 Penguin deployment 安装/导入并由 UI 实际执行 | 未执行 | 未验证 |

Penguin 格式依据见 pinned [`docs/format.md`](../../../memrsi-penguin/upstream/penguin-harness-rsi-platform/docs/format.md)；源码版本、SDK 和预检命令见 [preflight toolkit package README](../preflight-tests/2026-12-11-penguin-toolkit-package/README.md) 与 [机器可读验证记录](../preflight-tests/verification.json)。因此总体判断是：**离线 package/parser 层遵循规范且已通过 smoke；全量五臂 benchmark 导出与真实宿主导入尚未达到可验收状态。**

本次复核新跑了 Python integration tests：`58 passed, 4 warnings`。必须将 `.venv/memrsi-train` 的 Transformers 4.51.3 site-packages 放在 `PYTHONPATH` 前部；直接用 `memrsi-api` 环境曾失败于 `Qwen3Config` import。Penguin toolkit 当前重新执行 `typecheck`、`test`、`format:check`、`pack:check` 和官方 scoreboard parser，全数通过；打包仍是 7 files。所有相关 Markdown 相对链接均已解析，`git diff --check` 通过。上述通过只验证集成/格式，不改变“held-out QA reader 尚未运行”的实验状态。

## 记录与复核入口

- 主实验进度、split、计费规则和后续步骤：[LoCoMo v2 run README](../2026-12-11-memorybench-locomo-v2/README.md)
- 所有实验 manifest 和过滤结果：[run folder index](../preflight-tests/README.md)
- Python 实现与测试：[memory_benchmark package](../../../memrsi-penguin/integration/memory_benchmark/)；根目录 `memrsi-penguin/integration/tests/`
- Penguin 插件和 Skill：[MemRSI RSI Toolkit](../../../memrsi-penguin/integration/plugins/memrsi-rsi-toolkit/README.md)
- LoCoMo protocol lock 与逐文件数据摘要：[protocol-lock.json](../../../memrsi-penguin/artifacts/2026-12-11-memorybench-locomo-v2/protocol-lock.json)
