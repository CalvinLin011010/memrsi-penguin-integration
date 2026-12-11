---
title: MemRSI 接入 PenguinHarness 的代码核对与实验规划
date: 2026-12-09
updated: 2026-12-11
owner: 林润
status: API 集成与 reduced-scale SFT 已执行；论文训练未复现
---

# MemRSI 接入 PenguinHarness 的代码核对与实验规划

## 任务范围

本笔记对应潘老师 TODO 的第二点 `2. RSI方法`，由林润主责 MemRSI 接入与实验规划。内容覆盖方法代码核对、Penguin 集成边界、低显存/API 路线和已有实验资产复用。

会议材料：[潘老师-RSI-TODO](../2026-12-09-note/meeting/潘老师-RSI-TODO/TODO.md)。

首轮方法与精读资料索引：[11-baselines](../../../../11-baselines/README.md)。

## 结论

### 2026-12-11 执行进展

- 已在 4a 建立原始源码 / integration / artifacts 分离目录、`.venv/memrsi-api` 与 `.venv/memrsi-train`；上游 MemRSI 与 RSI platform commit 仍与本规划一致。运行环境是本机可用的 Python 3.11 / CUDA 12.1 torch overlay，未宣称安装了论文 Python 3.12 / CUDA 12.8 全栈。
- DeepSeek `deepseek-flash`（当日官方文档映射 `DeepSeek-V4.1-Flash-1017`）已完成真实 provider probe、transaction smoke 和 3 conversations / 9 sessions / 24 paired QA 的开发实验。9/9 transaction 严格合法；MemRSI 与 full-history 的 judge 均值同为 0.8125、EM 同为 0.4167，F1 分别为 0.5417 / 0.5362，不构成明确收益证据。
- API 配对实验采用原始 canonical executor、caption-only 和全 memory bank reader，没有复现论文 embedding/top-k 检索。MemRSI reader 输入 token 为基线约 1.73 倍；本轮应优先排查记忆膨胀和检索预算，不能直接扩大相同配方。
- 用户本轮要求优先推进 MemRSI 训练，因此先用本地已有 Qwen3-1.7B 完成 MemRSI warmup 的 reduced-scale 可行性验证，而没有扩展到 MemFactory。69 条原始 SFT train 中保留完整长度 ≤12,288 的 8 条，已完成单步 gate 与 8 步短 SFT，峰值 allocated 约 10.48 GiB。raw prompt 的格式失败保留；chat template 一致化后单步保存/重载与来源 gate 通过，8 步模型 schema 通过但复核发现虚构来源 ID，未通过完整 generation gate。它不是 MemFactory，也不是原始 9B MemRSI。
- Penguin toolkit 已构建，真实 package loader admission 与官方 scoreboard parser 验证通过。平台当前没有匹配 memory benchmark，不能直接比较已有 Sec/GDPEVO 榜单；完整 Workbench UI 和公开 package 发布尚未执行。
- 每项运行的命令、费用估算、数据选择、资源快照、checkpoint hash、失败与边界见 [执行报告](../../../experiments/2026-12-11-MemRSI-Penguin-DeepSeek与训练试验.md) 和 [代码运行指南](../../../../memrsi-penguin/README.md)。以下原调研结论保留其 2026-12-09/10 时点语义。

- MemRSI 官方代码、训练数据和 9B 演化审计记录已公开。2026-12-09 检查时，GitHub `main` 仍指向提交 `c294fbe0f6236469a53ce9d9f27b3901942e189d`，本机代码核对基于该提交。官方 README 仍将 LoRA checkpoints 标记为待发布。
- Penguin 集成目标是 `Prism-Shadow/penguin-harness-rsi-platform` 中的独立 RSI toolkit，核心范围是 MemRSI runner、transaction manager 与 Mem-Gallery split adapter。社区 #90、#91、#95 的边界继续分别覆盖 benchmark、通用记忆底座和 RSI API。
- MemRSI 论文配置使用 H200。SFT 使用 1 张 H200，SC-GRPO 使用 3 张 H200，评测使用 8 张 GPU，演化 proposer 文档要求约 120 GiB 可用显存。林润提供的 `202612-zhangj-4a` 资源快照为 4 张 A100 40GB，其中约 2 张相对空闲、合计约 60GB 显存，以及约 70 核 CPU、500GB 空闲内存。不同 GPU 的显存不能直接相加为单卡显存，启动前要在服务器重新核验。
- 首轮选三项方法。MemRSI 用 DeepSeek 做 Penguin/provider 适配 smoke，MemRL 用 API 做 runtime memory RL 对照，MemFactory 的 `Qwen/Qwen3-1.7B` 是唯一优先安排的本地训练候选。API 适配不代表 MemRSI 的策略训练复现。MemFactory 作者报告的环境是单张 A800 80GB，A100 40GB 可行性仍须实测。
- MemRSI 官方 proposer 当前调用本地 vLLM。切换 DeepSeek 需要 provider adapter，并把结果标为 `API-adaptation`。Faithful SFT、SC-GRPO 与递归演化须单独做算力闸门。
- 本机对 MemRSI Python 源码执行过 `compileall`，语法编译通过。没有运行 PyTest，也没有连接 4a。执行环境为 Python 3.14.3，而论文配置固定 Python 3.12、CUDA 12.8。
- LightMem LoCoMo 论文协议结果可以直接复用。OPD-Evolver DeepSeek fixture smoke 可复用 provider 联调经验。Fine-Mem 有精读和奖励机制设计，但未找到可运行官方训练入口。资料文件夹、模型权重与优先级见 [11-baselines](../../../../11-baselines/README.md)。
- OPD-Evolver 的 DeepSeek fixture smoke 历史记录为 HTTP 200。HTTP 402 出现在 BudgetMem DeepSeek full run。两者对应不同实验，不能混为一次 API 失败。
## 1. MemRSI 官方实现核对

### 方法结构

MemRSI 把长期对话记忆拆成三层。`State` 表示当前事实，`History` 保存变化，`Records` 保存原始观察。管理器对每段对话提交一组 `ADD`、`UPDATE`、`DELETE`、`NOOP` 操作，由确定性 executor 验证并更新记忆库，记录保留来源轮次与操作链。

训练流程分为 MemRSI-Warmup SFT、State-Conditioned GRPO（SC-GRPO）和递归 policy–harness evolution。SC-GRPO 让同一 session 的多个 rollout 从同一个历史 memory state 出发，按冻结 reader 对应答问题的质量评分。演化阶段先生成诊断，再提出一项训练 harness 修改，固定训练预算后仅在验证表现提高时保留。公开的 E1–E4 主要改变 transaction 内操作的 credit assignment。

### 代码路径与复现材料

| 路径 | 核对用途 |
| --- | --- |
| `benchmark/memengine/operation/memory_manager.py` | 记忆操作 schema、解析、验证和 deterministic executor |
| `benchmark/train_memr1/train_manager_sft_qwen3_5.py` | Qwen3.5-9B LoRA SFT |
| `benchmark/train_memr1/train_manager_grpo_episodes.py` | SC-GRPO 与各 credit-assignment 模式 |
| `benchmark/train_memr1/loao_action_credit.py`、`action_counterfactuals.py`、`action_difference_rewards.py` | 演化轮次的操作级奖励与 credit 路由实现 |
| `evolution/run_proposer.py` | 读取诊断与代码证据并生成一个 JSON harness 修改提案 |
| `evolution/records/qwen35_9b/` | 提案、配置、训练诊断、实现核对和保留/拒绝记录 |
| `benchmark/train_memr1/test_*.py`、`evaluation/tests/` | executor、trainer、credit 路由和评测读路径测试 |

仓库包含 69 条 SFT train、9 条 SFT validation 和 181 条 SC-GRPO episode。Mem-Gallery 的 15 段对话用于训练，4 段留出对话含 426 道测试 QA。代码另提供 MemEyes、LoCoMo、MemLens、LongMemEval、LongMemEval-V2 和 PersonaMem 的转换入口。用户在选版过程中应避免查看留出 QA 或用其调参。

固定环境为 Python 3.12、CUDA 12.8、PyTorch 2.11、Transformers 5.8、vLLM 0.23、PEFT 0.18。基座 `Qwen/Qwen3.5-9B`、写入检索 `Qwen/Qwen3-VL-Embedding-2B`、读取检索 `Alibaba-NLP/gme-Qwen2-VL-2B-Instruct` 均在模型仓库可访问，MemRSI README 固定了各自 revision。论文的 Llama-3.3-70B judge 通过 AWS Bedrock 调用。

公开训练文件与演化审计记录齐备。README 的 Checkpoints 一节仍写为待发布，2026-12-09 检索 Hugging Face 的 `MemRSI` 命名模型没有返回 adapter。基于现有材料，可以从公开基座、SFT 数据和 SC-GRPO episodes 重跑，当前没有证据表明 E4 adapter 可直接下载。

### 本次代码核对结果

- 前一轮对下载的官方提交运行 Python `compileall`，退出码为 0。本轮复核确认 GitHub `main` 仍为该提交；当前工作区未保留源码 checkout，因此没有重复运行 compileall。
- 源码包含 27 个 test module，未执行 `pytest`。本机 Python 3.14.3 与官方 Python 3.12 配置不同，完整导入和 CUDA 运行结果仍待 Linux 服务器验证。
- `evolution/run_proposer.py` 直接使用 vLLM `LLM`，设定 262,144 token context，并按文档要求至少 120 GiB 显存。它当前没有 DeepSeek provider 接口。
- GRPO policy 通过本地 Transformers 加载并更新模型参数。Answerer 有 local、Ollama 和 vLLM OpenAI-compatible 入口，切换到 DeepSeek 仍需验证 endpoint、认证和 scorer provenance contract。
- MemRSI release 中没有提供 9B adapter。完整复现会从基础模型开始训练，耗时和显存需用服务器 smoke run 实测。

上述核对属于代码静态检查和官方文档核对，不代表本机已经完成模型训练或论文结果复现。

## 2. PenguinHarness 现状与集成位置

### 仓库职责

截至 2026-12-09，PenguinHarness 最新公开 release 为 `v0.2.21`，发布时间为 2026-12-04。Self-Evolution Workbench 以 `@penguinharness/rsi-workbench` 0.2.1 发布。RSI 算法 toolkit 源码集中于 `Prism-Shadow/penguin-harness-rsi-platform/plugins/`，当前 `main` 含 ACE、APE、AWM、Default、OpenSkill、OPRO、RRSI、SkillAdam、SkillOpt 和 TRACE 十个目录。Workbench source package 位于 `workbenches/benchmark/`，声明 `Workbench` module、宿主 `WorkbenchHost` 依赖、`WorkbenchMain` capability 和 iframe UI。它与 RSI toolkit 是不同的 package 层。

现有 toolkit 包可参考 AWM。`src/index.ts` 用 `@Component` 声明 plugin card 和 Skill，不承载训练运行时代码；`build` 生成 `ifaces.json`，发布包包含 Skill、图标、接口描述和许可文件。Penguin plugin index 是独立仓库，按已发布 ESM package 或不可变 HTTPS tarball 建立含 SHA-512 integrity 的 manifest。

当前 `penguin-harness-rsi-platform/main` 的 toolkit 目录包括 ACE、APE、AWM、Default、OpenSkill、OPRO、RRSI、SkillAdam、SkillOpt 和 TRACE。插件索引另含社区 `@kebbboy/rsiagent`。截至 2026-12-10，平台代码和 market index 未发现 MemRSI package。此前精确名称检索没有覆盖社区正在推进的通用记忆基准/底座任务，相关边界见第 3 节。

集成路径建议如下。

1. 在 `penguin-harness-rsi-platform/plugins/memrsi-rsi-toolkit/` 新增 toolkit package。
2. 按 AWM toolkit 当前模式提供 `package.json`、声明式 `src/index.ts`、plugin card 和 `skills/memrsi-rsi-toolkit/SKILL.md`。构建生成 `ifaces.json`，发布包只带必要的接口描述、Skill、图标和许可文件，Python 训练运行时留在独立环境。
3. Skill 固定上游 MemRSI commit，检查 Python/CUDA/model/data 配置，驱动独立的 Python 3.12 环境，并把命令、配置摘要、模型 revision、run directory 和偏离项写入实验记录。
4. 保留 MemRSI 原始 Python training/evaluation repo 的独立环境。不要把 PyTorch、vLLM 与 Qwen 权重塞进 npm plugin package。
5. 第一版先用 Mem-Gallery 适配器驱动上游 runner，并生成可审计的 `summary_final.json`。Workbench scoreboard 对接作为单独验收项，确保对话 session、memory write 轨迹和 held-out QA 能映射到 case 级记录。

Workbench 的现有 Benchmark 由 case statement 与私有 rubric 组成，MemRSI 数据则以多轮 session、跨轮 memory state 和私有 QA reward 组成。适配器需要定义训练 episode 与 held-out evaluation case 的转换，不能把 memory benchmark 简化成互不相关的单轮 QA。建议先不改 Penguin core 的 Benchmark contract。

### 已有记忆路线如何作对照

| Penguin 中的实现 | 可观察到的更新对象 | 与 MemRSI 实验的关系 |
| --- | --- | --- |
| AWM RSI Toolkit | 从成功轨迹诱导可复用 workflow，按 online/offline 模式累积后冻结测试 | 作为已有 memory/workflow reuse baseline |
| RSIAgent Toolkit | 通过 Curriculum、Actor、Verifier 进行 broad/deep exploration，整合已验证经验并冻结 snapshot | 作为冻结经验复用对照；公开 plugin demo 也说明不会测量实际模型能力 |
| RRSI RSI Toolkit | 给 harness edit 预算、leakage critic、pruner 和噪声修正选版 | 作为 harness selection 机制对照 |
| ACE、SkillOpt、SkillAdam、TRACE、OpenSkill 等 | 更新 playbook、skill、workflow memory 或可组合 skill bank | 作为 artifact-level RSI 对照 |

MemRSI 的插件贡献适合描述为跨 session 的 transaction memory、可训练 manager、SC-GRPO 与 credit-assignment evolution 的组合。AWM 和 RSIAgent 是实验基线，不需要在插件说明里重复包装成新的 MemRSI 功能。

## 3. 有代码的相邻工作及 Penguin 集成状态

本节核对截至 2026-12-09 可访问的论文、作者仓库和 Penguin 插件目录。“代码可复现”表示仓库公开了可识别的训练、推理或评测入口，不表示本次已执行并复现论文结果。此前没有在服务器 4a 上运行这些候选代码。

### 3.1 可训练的记忆管理方法

| 工作 | 方法关系 | 公开代码与复现入口 | 4a 与 API 适配要点 |
| --- | --- | --- | --- |
| Memory-R1（ACL 2026） | RL 训练 Memory Manager 执行 `ADD/UPDATE/DELETE/NOOP`，再用 Answer Agent 做 memory distillation 和回答。与 MemRSI 的 transaction manager 最接近 | 作者仓库当前已包含数据构建、两个 agent 的 PPO/GRPO 训练、评测和部署入口，代码 Apache-2.0。LoCoMo 衍生数据注明 CC BY-NC 4.0。官方默认 manager 配置每节点使用 4 GPU，并要求 manager、answerer、evaluation 环境分离 | 适合作为直接训练型对照，但4a 当前空闲 GPU 数少于默认每节点 4 卡拓扑。DeepSeek 可用于独立 answerer/judge 适配，不能替代本地策略梯度更新 |
| Mem-α（2025） | 用 GRPO 训练 Agent 管理 Core、Episodic、Semantic 多类记忆，奖励来自整段历史上的下游 QA | 官方仓库提供 Qwen3-4B/8B 训练脚本、处理后数据和 MemoryAgentBench 评测入口。主配置脚本名含 `4node`，属于多节点配置。仓库根目录未声明许可证，`MEM1/LICENSE` 的 MIT 文本只位于子目录，不能据此认定整个仓库均为 MIT | 与 MemRSI 同属显式记忆写入策略学习。单卡 A100 40GB 不能复现默认 4 节点配置，可用于后续按同协议缩小规模的对照。API 可用于 teacher、reader 或 judge 适配 |
| MemBuilder（2026） | Qwen3-4B 管理 Core、Episodic、Semantic、Procedural 四类记忆，以 SFT 初始化，再用 ADRPO 对 session QA 提供稠密奖励并按记忆组件贡献加权 | 官方仓库提供 LongMemEval 的 SFT/RL split、轨迹生成、SFT、`run_memory_grpo_multinode.sh`、reward server 与 LoCoMo/LongMemEval/PerLTQA 评测。代码 MIT。评测 CLI 支持 `openai` provider、`base-url` 和 `api-key` | 可先用 DeepSeek-compatible endpoint 做 API 评测或轨迹生成 smoke。SFT/GRPO 仍训练本地模型，作者的 RL 启动入口是 multinode，单卡 feasibility 要先测 |
| AgeMem（ACL 2026） | 将短期上下文操作与长期记忆操作并入一个策略，使用三阶段渐进训练和 step-wise GRPO | 官方仓库基于 Trinity-RFT，给出 Qwen2.5-7B、HotpotQA、训练配置和 train/eval 命令。DashScope 用于 distractor 生成与 LLM judge。仓库未声明许可证 | 可以把 API 用在数据生成或 judge 适配，policy 训练仍使用本地模型。单卡显存需求需要按配置 smoke 确认 |
| AtomMem（EMNLP 2026，RUCBM） | 将记忆管理拆成 atomic CRUD 与 summarization 操作，学习何时及如何执行操作 | 作者仓库给出 HotpotQA、2WikiMultiHopQA、Musique 数据入口、SFT 与 veRL 训练脚本及 Qwen 评测入口。README 建议 8-GPU 拓扑，embedding 服务可能占用一张 GPU。论文摘要将 policy 描述为 RL-only，README 同时列出 SFT 与 RL 阶段，复现前应按论文配置核清两者关系。README 的 MIT badge 指向的 LICENSE 文件当前不存在 | 资源拓扑偏多卡。DeepSeek API 可做推理对照，不能替代本地 veRL policy 更新 |
| MemFactory（2026） | 将 Extractor、Updater、Retriever 等模块统一到 memory lifecycle 和 GRPO 训练/评测接口，兼有框架与方法基线属性 | 官方仓库给出 Qwen3-1.7B 和 4B 的 `RunMemoryAgent` 训练脚本及三个测试集评测入口。README 建议 A800 80G 或更高配置。代码 Apache-2.0 | 作者报告单张 A800 80GB 环境。4a 单卡只有 40GB，`Qwen3-1.7B` 需先做单步训练和峰值显存 smoke。`.env` 支持 API 和 embedding endpoint，但训练策略仍需本地模型 |

### 3.2 相关的在线记忆、潜在记忆与 Skill 演化

| 工作 | 方法关系 | 公开代码与复现入口 | DeepSeek API 与范围 |
| --- | --- | --- | --- |
| MemRL（2026） | 在 episodic memory 上做非参数化 runtime RL，以两阶段检索和 utility/Q 值更新选择经验，模型参数保持冻结 | 官方仓库有 Python 3.10 环境、HLE/BigCodeBench/ALFWorld/Lifelong Agent Bench runner、配置和结果目录。MIT。LLM 与 embedding 均可配置 API key 和 OpenAI-compatible base URL | 最适合做 API-first 的 runtime-memory smoke。DeepSeek 可作为 LLM endpoint，embedding 需另配支持的服务。任务集与 MemRSI 的长对话记忆评测不同，适合作为独立机制对照 |
| MemGen（ICLR 2026） | Memory Trigger 决定是否调用记忆，Memory Weaver 生成 latent memory tokens，记忆表示位于推理流中 | 官方仓库提供 1.5B/3B 模型的部分 SFT、GRPO 和评测脚本。README 说明部分 checkpoint 仍在验证，多轮 GRPO 当前覆盖 TriviaQA，DDP 可用而 FSDP 尚不支持。仓库未声明许可证 | 属于潜在记忆与在线自进化路线，和 MemRSI 的可审计外部 transaction bank 不同。可以纳入后续 RSI 方法表，首轮 Penguin plugin 集成优先级较低 |
| FlexA-Mem / A-Mem（2025–2026） | A-Mem 用关联 notes 组织记忆。FlexA-Mem 在固定 token budget 下组合 linked notes、原始片段或 excerpts，不训练 memory policy | FlexA-Mem 官方代码含 LongMemEval-S、LoCoMo、SWE-bench Verified、AppWorld runner，并含 A-Mem 等比较方法。Python 3.12、MIT | 适合作为低成本检索/上下文管理 baseline。若接入 DeepSeek reader，应记录 endpoint 并和论文默认模型分开报告 |
| AutoSkill（2026） | 从对话和 Agent trace 提取可复用 Skill，并以 replay、mutation、evaluation、promotion 维护版本 | 官方仓库含 SDK、SkillEvo、Local Skill Manager 和测试。论文描述为 model-agnostic plug-in layer。仓库未声明许可证 | 可用 DeepSeek 做经验整理和 Skill 生成，适合 API integration smoke。它演化的是 Skill artifact，Penguin 已有 SkillAdam、SkillOpt、TRACE 等近邻实现 |
| RMM（ACL 2025） | 通过 prospective reflection 构造多粒度记忆，再用 retrospective reflection 和在线 RL 调整检索 | 论文作者仓库代码未在本次检索中找到。GitHub 有第三方自称 high-fidelity 的实现 `frederickhoffman/rmm`，仓库未声明许可证，仅作为非作者实现线索 | 需要先核查第三方实现与论文差异，并独立复现后再作为正式 baseline |
| AtomMem（EMNLP 2026，MINE-USTC） | 用 Atomic Facts、Event Memories、Temporal User Profiles 和关联图检索组织长对话记忆，不训练 CRUD policy | 作者仓库含 LoCoMo 数据、预提取 facts、端到端评测脚本和 fact extractor SFT 数据；直接评测可复用预提取 facts。MIT | 可作长对话记忆架构与检索对照；若用 DeepSeek 重新提取 facts，应与论文提供的预提取 facts 结果分开报告 |
| Memora（ICML 2026） | 用 harmonic memory representation 将记忆内容与组织/访问结构分离，提供 semantic、prompted、hybrid retrieval，GRPO retrieval 仍标为 experimental | Microsoft 官方仓库为 MIT，含 LoCoMo 与 LongMemEval 运行入口。它是记忆架构和检索策略基线，和 MemRSI 的可训练 CRUD manager 不是同一类策略 | 可作为 API-backed memory architecture 对照；DeepSeek endpoint 与 embedding provider 分开核验，不把 retrieval adaptation 当作 manager 训练收益 |

### 代码许可与复现边界

- 仓库许可文件显示 Memory-R1、MemFactory 为 Apache-2.0；MemBuilder、MemRL、FlexA-Mem/A-Mem、MINE-USTC AtomMem 和 Memora 为 MIT。
- Mem-α 根目录没有许可证文件，只有 `MEM1/LICENSE` 含 MIT 文本。AgeMem、MemGen、AutoSkill、第三方 RMM 和 RUCBM AtomMem 仓库没有根目录许可证文件。RUCBM AtomMem README 有 MIT badge，但 badge 目标 `LICENSE` 当前返回 404。可阅读或执行的公开代码并不自动说明允许再分发，许可覆盖范围应在打包前核实。
- “有复现代码”在本笔记中指作者仓库提供可识别的训练、推理或评测入口。除了前述 MemRSI `compileall` 记录，本次没有在 4a 上运行这些候选代码，不能把入口存在写成论文结果已复现。

### Penguin 中的相邻实现和缺口

截至 2026-12-10，Penguin 社区还有三项与本任务相邻的公开工作。状态依据 issue 正文和认领记录核对。GitHub 的内置 Assignees 字段未显示成员，社区 issue 正文与 `/claim` 记录仍列出认领者。

| Issue | 当前状态与认领记录 | 目标仓库与工作范围 | MemRSI 本任务交付边界 |
| --- | --- | --- | --- |
| [#90 Memory Tax benchmark](https://github.com/Prism-Shadow/penguin-harness-community/issues/90) | `in_progress`，正文记录 @Chasen-Liao 于 2026-12-07 认领，尚无关联 PR | `penguin-harness-benchmark`，原始对话历史检索与记忆成本/能力评估 | #90 持续维护 benchmark 与 Memory Tax 指标。MemRSI toolkit 提供自身 session/transaction runner 和结果导出 |
| [#91 Obelisk](https://github.com/Prism-Shadow/penguin-harness-community/issues/91) | `in_progress`，正文和 2026-11-28 认领记录列出 @ussumer，尚无关联 PR | `penguin-harness-plugins`，原始历史检索、分层记忆/图结构与工具集成 | #91 维护通用历史检索与分层图记忆基础设施。MemRSI runner 使用上游 State/History/Records 语义和确定性 executor |
| [#95 RSI Simple APIs](https://github.com/Prism-Shadow/penguin-harness-community/issues/95) | `open`，未认领，尚无关联 PR | `penguin-harness`，标准化 `sample`、`evaluate`、`update` RSI APIs 与 memory state/result interfaces | #95 维护通用 `sample/evaluate/update` contract。MemRSI toolkit 增加算法专属 runner 与数据映射，并按 #95 的接口演进适配 |

Penguin 第一方 RSI toolkit 仍包括 Default、OPRO、APE、ACE、AWM、SkillAdam、SkillOpt、OpenSkill、TRACE 和 RRSI。官方插件索引还列有社区 RSIAgent Toolkit。2026-12-10 对上述平台、索引和社区 issue/PR 的精确方法名检索未发现 MemRSI package 或同名任务。MemRSI 适合以独立 algorithm toolkit 提交，核心增量限定为 transaction manager、SC-GRPO 和 policy–harness evolution。
### 对本任务的优先级

| 优先级 | 方法 | 重要性 | 可复现性 | 4a 首轮决定 |
| --- | --- | --- | --- | --- |
| P0 | MemRSI | 最高 | 中 | 首要完成 Penguin toolkit 和 DeepSeek transaction smoke。API 结果与本地训练分开。 |
| P1 | MemRL | 高 | 高 | 作为 API-first runtime-memory 对照，复用 OPD-Evolver 已有 provider/adapter 代码，按自身 benchmark 单独评估。 |
| P1 | MemFactory `Qwen3-1.7B` | 中高 | 中 | 作为唯一首轮本地训练方法。作者报告为 A800 80GB，先在单张 A100 40GB 验证单步、保存与重载。 |
| P2 | LightMem | 高 | 高 | 复用已有 LoCoMo 论文协议结果，不重复同一设置。 |
| P3 | OPD-Evolver、BudgetMem | 中 | 已有部分结果 | 复用旧 run 作为代码/API 与资源记录，不扩展训练。 |
| P4 | Fine-Mem、MemBuilder、MemGen、Memory-R1 | 中或较低 | 低至中 | 留作机制参考或后续候选。当前不加入首轮三方法。 |

MemRSI 与 MemRL 的 API smoke 不加载本地生成模型权重。DeepSeek 负责 chat/completions 时，记忆 embedding 仍要另选服务或在 CPU 上运行小型模型。已有资料确认 DeepSeek 提供 OpenAI-compatible chat 接口，不据此推断它提供 embedding endpoint。MemRSI 的本地 SFT/SC-GRPO 参数更新仍由本地训练流程完成。
## 4. 实验问题与评测设计

### 研究问题

1. 相同基座、memory environment 和预算下，SFT 与 SC-GRPO 是否提升 manager 写入记忆的效用？
2. 从 E0 出发的递归 credit-assignment 修改，在固定候选训练和 validation 预算内，是否进一步提升冻结后的 held-out QA？
3. 训练提升能否迁移到新对话、新问题类别和外部 memory benchmark，成本增量是多少？

### 对照矩阵

| Arm | 系统 | 用途 |
| --- | --- | --- |
| B0 | Full-context 或无持久 memory | 估计持久记忆的净收益 |
| B1 | MemRSI-Env 固定管理器，未做 SFT/RL | 控制环境与 transaction schema 的作用 |
| B2 | MemRSI-Warmup SFT manager | 测量监督式 transaction imitation 的增益 |
| B3 | E0 SC-GRPO manager | 测量 outcome-driven RL 的增益 |
| B4 | E1–E4 retained evolution modes | 测量递归修改 credit assignment 的增益 |
| B5 | Penguin AWM、RSIAgent | 对照 trajectory-derived workflow memory 和 frozen memory |
| B6 | MemFactory | 单列可训练 memory policy。作者数据集和 scorer 与 Mem-Gallery 不同，跨 benchmark 分数不得直接并表 |
| B7 | MemRL | 单列 runtime-memory/API 对照，记录不同任务协议和 embedding provider |
| B8 | FlexA-Mem/A-Mem | 作为检索与 token-budget memory 的扩展对照 |
| B9 | Memora | 作为组织结构与检索策略的 API-backed memory architecture 对照，单独报告 reader 和 embedding provider |

首轮固定 B0–B4，不要求 smoke run 同时跑完全部外部 baseline。外部系统单独记录接口适配、模型、预算、数据版本和评测器，不把跨协议结果直接作为同一组的优劣排序。
### 数据划分与指标

- 首轮使用 Mem-Gallery 作者切分。15 个训练 conversations 用于 SFT/SC-GRPO，Fashion conversation 用于 validation，4 个 held-out conversations 的 426 QAs 只用于最终评测。
- 首要指标记录 `judge_mean`，同时记录 `judge_rounded_ge_0_5`、token F1、exact match 和 QA category。每个方法保留按 conversation 的 paired scores。
- 记忆质量另计 transaction schema valid rate、来源轮次 provenance coverage、operation counts、memory size、每个 QA 的检索 token 数与调用成本。
- 递归演化逐轮写出 proposer prompt、proposal JSON、code diff、训练 config、诊断、测试结果、validation score 与保留决策。每个候选基于冻结 parent，测试集仅用于最终 report。
- 结果报告单次探索值与正式复跑值。正式比较至少保留相同数据、随机种子、模型 revision、预算和评分器的 paired run。小样本波动需按 conversation 汇总并展示，不把单次涨分写成稳健结论。

### API 与 4a 的实验线

**MemRSI 与 MemRL API smoke**

DeepSeek API 提供 OpenAI-compatible chat/completions。MemRSI 的 `evolution/run_proposer.py` 当前直接调用本地 vLLM `LLM`，使用 262,144 token context，作者文档要求约 120 GiB 可用显存，超过 4a 当前约 60GB 空闲显存。需要加入 provider adapter 才能将 proposer 或 manager 改接 API。MemRL 的聊天模型与 embedding provider 可分开配置。

两个 API 方法先用各自训练/开发 split 验证请求、JSON/transaction schema、memory update、重试与失败日志，不读取 held-out QA。MemRSI 的 API manager/proposer 结果记为 provider adaptation，不计入 SFT/SC-GRPO 训练增益。MemRL 更新外部 memory utility/Q 值，不更新 LLM 参数。

**本地低显存训练候选**

MemFactory 首选 `Qwen/Qwen3-1.7B`。论文报告的训练机是 1 张 A800 80GB，不能据此断言 4a 的 A100 40GB 足够。先在一张空闲卡完成短上下文单步、adapter/checkpoint 保存和重新加载，记录每卡峰值显存。若需 QLoRA、量化或缩短上下文，结果标为 reduced-scale。

MemRSI 原始 SFT 使用 Qwen3.5-9B、LoRA 和 32,768 token 总长度，作者报告在 1 张 H200 上约 45 分钟完成 105 个 optimizer steps。若资源闸门通过，后续可在 4a 单张 40GB 卡单独测试一个训练 step。MemRSI 本地训练与 MemFactory 不并行占用 GPU。

论文 SC-GRPO 配置使用 3 张 H200，评测使用 8 张 GPU，4a 当前空闲资源不支持直接按论文拓扑照搬。把 answerer、judge、proposer 改接 DeepSeek 会改变实验协议，应记录为独立 run type。
## 5. 分阶段执行计划

| 阶段 | 工作 | 通过条件 | 产物 |
| --- | --- | --- | --- |
| P0 固定输入 | 确认上游 commit、model revisions、数据许可、Mem-Gallery split、Penguin release。记录 4a 每卡显存、进程、driver/CUDA、磁盘与内存快照，并核对 #90/#91/#95 范围 | 数据、权限、资源和 API 边界清楚 | `experiment.yaml`、环境记录、SHA-256 manifest、社区边界记录 |
| P1 本地测试 | 在 Python 3.12/CUDA 12.8 环境运行 `python -m pytest benchmark evaluation`，运行 dataset validation 和 memory executor tests | 上游测试和 split audit 通过 | pytest log、数据校验报告 |
| P2 MemRSI API smoke | 只用训练 split 验证 DeepSeek provider、manager transaction、executor、重试和错误记录。embedding 单独配置 | 可记录 model ID、token/cost，非法 JSON 与失败请求可追踪 | API run manifest、transaction 样例、费用账本 |
| P3 MemRL API smoke | 复用现有 adapter 起点，按 MemRL 官方配置做 endpoint、embedding 和 runtime Q-value 更新 smoke | 任务域、更新状态和 API 成本均可审计 | MemRL run manifest、utility/Q 记录 |
| P4 MemFactory 低显存 gate | 用 `Qwen/Qwen3-1.7B` 完成单卡短步训练、保存和 reload，再决定是否跑短切片 | 峰值显存低于单卡可用预算，输出可重新加载 | config、checkpoint hash、GPU log、结果摘要 |
| P5 MemRSI 本地 SFT feasibility | 在独立 GPU 时段测试 `Qwen/Qwen3.5-9B` 单步、保存/加载和合法 transaction。修改配置要标记 reduced-scale | 一个有效 optimizer step 和完整恢复通过 | config、adapter hash、峰值显存与时间 |
| P6 SC-GRPO feasibility | 验证 trainer、rollout、answerer 与 embedding 服务布局。不得据总空闲显存假定单设备可放下 | activation gate、状态恢复和 trace replay 通过 | optimizer log、服务记录、显存和时间 |
| P7 RSI toolkit | 在 Penguin RSI Platform 添加 card/Skill，适配 Mem-Gallery split 并导出结果 provenance | `pnpm typecheck`、`pnpm test`、`pnpm build`、`pnpm format:check`、`pnpm pack:check` 通过 | plugin package、README、sample experiment report |
| P8 社区交付 | 发布 ESM npm package 或不可变 HTTPS tarball，按 plugin-index 流程准备 manifest 和 SHA-512 integrity PR | package 可安装并在 Penguin deployment 中加载，platform PR 与 index PR CI 通过 | task、平台 PR、release、index PR 链接 |

若 SC-GRPO 出现 OOM 或训练服务无法同时部署，保留 P2/P3 API smoke、P4 MemFactory 低显存 gate 和 P5 MemRSI SFT feasibility 结果，将 SC-GRPO 记录为 compute-blocked。API 推理结果与本地参数训练结果分别报告。完整 MemRSI 结果须满足论文算力配置，或明确标注缩小设置。
## 6. Penguin plugin 实施草案

### package 草案

- Package name 建议 `@penguinharness/memrsi-rsi-toolkit`，category 为 `rsi`。
- Plugin card 描述 session-based memory learning 和 policy–harness evolution，Quick Start 让用户选 Agent、Benchmark、模型、显存和运行预算。
- `SKILL.md` 定义 source revision、venv、dataset split、命令、resume、scoreboard/artifact 输出、清理与报告步骤。
- `README.md` 清楚说明会拉取模型/数据、启动 Python/CUDA 进程、需要本地磁盘和 GPU、支持哪些 endpoint，以及哪些结果属于 API adaptation。
- 外部 MemRSI repo 以固定 commit 检出，保留 MIT `LICENSE` 与原始引用。若将代码 vendoring 到 Apache-2.0 平台，必须保留上游版权和许可文件。
- API key 只由用户环境注入，不写入 plugin、配置产物或日志。

### Penguin Club 任务文本草案

**标题**

Integrate MemRSI as a PenguinHarness RSI toolkit

**任务说明**

Add a first-party MemRSI toolkit to PenguinHarness RSI Platform. The toolkit should orchestrate the pinned upstream MemRSI implementation, preserve its training/validation/test boundaries, run an auditable memory benchmark, and report any compute or API adaptations. The initial path should work with a small reproducibility smoke run and produce enough run metadata for another contributor to continue on a larger GPU setup.

**验收项**

- 新增 plugin card 和 Skill，说明本地 GPU、Python/CUDA、模型、数据和 provider 依赖。
- 固定上游 MemRSI commit、模型 revision、数据 revision 和命令，不把模型权重或 API key 打包进 plugin。
- 提供 Mem-Gallery adapter，隔离 15 train、1 validation、4 test conversation 的数据流。
- 提供 CPU tests、environment check、one-step training smoke 的验证记录，完整 suite 的不可用项注明原因。
- 将 score、操作合法率、provenance、模型/API 用量和方法偏离写入可审计报告。
- 提交 Penguin RSI Platform PR，并附 `pnpm` checks 结果。market index release 作为合并后的后续 PR。

这是一份待提交草案。本次没有在 Penguin Club 创建公开任务、没有开 GitHub issue/PR，也没有修改上游仓库。

## 7. 资源与待验证项

- **显存**：当前目标服务器 4a 有 4 张 A100 40GB，林润报告约 2 张相对空闲、合计约 60GB 可用。尚未登录服务器确认 CUDA、驱动、每卡空闲显存与磁盘。跨卡显存不可当作单卡显存，官方 3-GPU GRPO 拓扑也不能据总量推定可运行。
- **API**：当前 Codex 会话没有接入 DeepSeek API key/endpoint，也未发起 API 调用。历史 OPD fixture smoke 的成功记录与 BudgetMem 402 记录见第 9 节。先确定 DeepSeek 是 proposer、manager、answerer 还是 judge，再锁定 provider 与成本记录。
- **评测**：MemRSI 原始 judge 使用 AWS Bedrock Llama-3.3-70B。若改用 DeepSeek judge 或自动指标，必须报告 evaluator adaptation。
- **adapter**：Hugging Face 搜索未发现 `MemRSI` 命名 adapter。需按上游文档训练，或后续重新检查作者 release。
- **Penguin state**：当前 release v0.2.21 的 Workbench schema 与 0.2.21 之后 `main` 的变化需在 implementation branch 上再核对。当前 plugin source review 以 `penguin-harness-rsi-platform/main` 和截至当日最新 release 为依据。
- **模型成本**：DeepSeek 价格和限流具有时效性，实验开跑当天把具体模型 ID、价格、token 数和请求失败重试写入 run manifest。

## 8. 首轮执行顺序

1. 固定 MemRSI 上游 commit、Mem-Gallery split、Penguin release。记录服务器 4a 的 `nvidia-smi`、每卡空闲显存、driver/CUDA、CPU/RAM 与磁盘快照。
2. 完成 MemRSI API provider smoke，验证训练 split 上的 transaction schema、executor 和 provenance。 held-out QA 保持隔离。
3. 复用 OPD-Evolver 的 provider 适配经验，运行 MemRL 的独立 API smoke 与小切片验证，单独记录 embedding provider、任务和成本。
4. 对 MemFactory `Qwen3-1.7B` 做单卡单步、保存/重载和小切片验证。检查 40GB 单卡峰值后再决定是否训练。
5. MemRSI 本地 Qwen3.5-9B SFT 作为额外独立 gate，在 MemFactory GPU 任务完成后再评估。SC-GRPO 只在多服务布局与显存均通过后继续。
6. 并行推进 Penguin RSI toolkit package。固定上游版本和实验 provenance，按 #90/#91/#95 的范围交付，API 适配与论文协议结果分开。

## 9. 补充调研与已有资产复核

### 9.1 可复现的 API-first 与低显存路线

API-first 路线将答案与记忆管理交给远程 LLM。embedding、向量库和数据使用本地 CPU、RAM 与磁盘。表内区分 API model ID 和本地 checkpoint。DeepSeek 运行时锁定当日 model ID，并记录 provider adaptation。

| 顺序 | 工作 | 公开实现与实际执行模型 | 低显存方式 | 与 MemRSI 的相关性与取舍 |
| --- | --- | --- | --- | --- |
| 1 | MemRSI API inference adapter | 上游训练 manager 基座是 `Qwen/Qwen3.5-9B`，没有发布训练好的 manager adapter。API 模式可将 manager/proposer 或 answerer 改接 DeepSeek | 不加载本地 LLM。上游写入/读取 embedding 分别用 `Qwen/Qwen3-VL-Embedding-2B` 与 `Alibaba-NLP/gme-Qwen2-VL-2B-Instruct`。低显存运行可把 encoder 放 CPU 或替换 provider，但会增加时延或形成方法偏离 | 首选用于插件连通性和 JSON/executor smoke，结果归入 inference adaptation，和 SFT/SC-GRPO 训练结果分开记录 |
| 2 | MemRL | 原始配置使用 API LLM `gpt-4o-mini` 和 API embedding `text-embedding-3-large`。策略通过 memory utility/Q 更新，LLM 参数冻结 | 不需本地生成模型。embedding 可用 API，也可用 CPU `all-MiniLM-L6-v2`，避免占用 4a GPU | API-first 且代码支持 OpenAI-compatible URL。HLE/BigCodeBench/ALFWorld 等与 MemRSI 任务域不同，结果单独报告 |
| 3 | MemFactory 低显存训练 | 提供 `Qwen/Qwen3-1.7B` 和 `Qwen/Qwen3-4B` 训练入口 | 先用 1.7B 在一张 A100 40GB 做单步 gate。作者只报告 A800 80GB，资源可行性仍待测 | 作为首轮唯一 GPU 训练方法，smoke 通过后再决定是否继续 |
| 4 | MemBuilder API evaluation | 训练 manager 使用 `Qwen/Qwen3-4B`。代码支持 OpenAI-compatible provider、自定义 `base-url` 和 `api-key` | API evaluation 可不加载本地 manager 权重，训练仍要更新本地模型参数 | 训练入口是 multinode，API evaluation 不等于方法训练复现，暂缓 |
| 5 | FlexA-Mem | 当前仓库配置使用 `gpt-5.4-mini` 处理 memory/answer roles，`all-MiniLM-L6-v2` 做 embedding，judge 配置为 Claude Sonnet 4.6 与 GPT-5.4 | LLM 可走 API，MiniLM 可在 CPU 运行，不需要 GPU | 代码和 LongMemEval-S、LoCoMo runner 齐全，当前优先级低于所选两种 API 方法 |
| 6 | MINE-USTC AtomMem | 官方 `.env.example` 使用 OpenAI-compatible API `gpt-4o-mini` 和 `all-MiniLM-L6-v2`，可配置独立 Fact Executor endpoint。LoCoMo 预提取 facts 已随代码提供 | API LLM 加 CPU embedding 可运行，端到端 fact extraction 也可改 API | 个人对话记忆相关度高。其 associative graph 与 #91 的分层/图记忆基础设施相邻，当前保留为候选 |
| 7 | Mem0 | 上游开源库当前默认配置使用 API 型 `gpt-5-mini`，embedding 可配置为 `text-embedding-3-small`，也可替换 provider | 默认无需本地 LLM 权重 | 可作为应用型 baseline。官方仓库注明托管平台使用额外专有优化，暂缓 |
| 8 | Memora | Microsoft 官方 quickstart 使用 API `gpt-4.1-mini` 与 `text-embedding-3-small`，检索增强和 GRPO retrieval 属不同实验路径 | API quickstart 无本地生成模型权重 | 有 LoCoMo 与 LongMemEval runner，但与 MemRSI 的操作级 policy 训练距离较远，当前留作备选 |

Penguin API 配置边界对照 issue #95 处理。MemRSI toolkit 负责调用上游算法和保存训练/评测 provenance，通用 `sample/evaluate/update` contract 由 Penguin 主仓统一维护。若只测试 DeepSeek chat endpoint，可在训练 split 上验证 schema 和 executor，并用 CPU embedding 降低显存需求。当前 DeepSeek 官方文档可确认 OpenAI-compatible chat/completions。embedding 继续使用本地模型或另一个 embedding provider。

### 9.2 其他可复现方法的预训练权重清单

以下记录现有笔记或官方代码明确写出的 backbone、API model ID、embedding model 与 evaluator，并区分远程 endpoint 和本地权重。训练 adapter 尚未发布的方法需从基座开始训练。

论文全文与精读笔记副本见 [11-baselines](../../../../11-baselines/README.md)。MemRL 在原 vault 中只有论文 PDF 与 MinerU 全文，未找到独立中文分析笔记。

| 工作 | 论文/官方代码实际使用的模型或 checkpoint | 对本任务的资源判断 |
| --- | --- | --- |
| MemRSI | Manager `Qwen/Qwen3.5-9B`；写入 embedding `Qwen/Qwen3-VL-Embedding-2B`；读取 embedding `Alibaba-NLP/gme-Qwen2-VL-2B-Instruct`；judge `Llama-3.3-70B` via AWS Bedrock。官方 manager adapter 当前未发布 | 本地 faithful path 至少要取 manager 与两个 embedding checkpoint。API manager 适配可省本地生成模型，但不产生 RL 训练结果 |
| Memory-R1 | 主结果 backbone `Meta-Llama-3.1-8B-Instruct`；代码提供 `Qwen/Qwen2.5-7B-Instruct` variant。Manager 与 Answer Agent 都需要训练/adapter | 主训练拓扑多卡，4a 的两张空闲卡仍少于作者默认拓扑，暂缓 |
| Mem-α | Manager 主配置 `Qwen/Qwen3-4B`，另有 `Qwen/Qwen3-8B` 训练脚本；answer baseline 使用 API `Qwen3-32B` | 有公开模型 `YuWangX/Memalpha-4B`，训练脚本仍按多节点配置，暂缓本地复现 |
| MemBuilder | Manager training checkpoint `Qwen/Qwen3-4B`；API 配置可用外部 OpenAI-compatible chat model，作者示例涉及 Claude Sonnet 4.5、GPT-4.1-mini 等 | API evaluation 无需下载 4B manager。训练方法复现仍需要本地参数更新 |
| AgeMem | Policy backbone `Qwen/Qwen2.5-7B-Instruct`；DashScope API 用于 distractor generation 与 judge | 单卡能否按论文长序列配置运行须实测，当前不做训练 |
| AtomMem（RUCBM） | 作者发布 `Yupeng123/AtomMem-8B` inference checkpoint；训练/推理另配置 embedding service | README 建议 8-GPU 拓扑，暂缓 |
| MemFactory | `Qwen/Qwen3-1.7B` 与 `Qwen/Qwen3-4B` manager configurations | 论文报告 A800 80G 训练环境，A100 40GB 是否可运行仍需 smoke |
| MemRL | API config example 使用 `gpt-4o-mini` 与 `text-embedding-3-large`，没有要训练的 LLM checkpoint | 可零 GPU 推理。OPD adapter 默认本地 embedding 为 `Qwen/Qwen3-Embedding-0.6B`，也支持外部 embedding provider；首轮可先评估 API embedding 或 CPU `all-MiniLM-L6-v2` |
| MemGen | `Qwen2.5-1.5B-Instruct`、`SmolLM3-3B`，以及 `SmolLM3-3B` Reasoner 配 `Qwen2.5-1.5B-Instruct` 或 `SmolLM3-3B` Weaver 的公开组合 | 1.5B/3B 权重体量较小，但需训练 latent memory 模块，与 API-first 路线不同 |
| A-Mem | OpenAI API `gpt-4o-mini`；论文还比较 `Qwen2.5-3B-Instruct` 等本地 backbone，embedding 模型由配置选择 | API path 可免本地生成模型；作为 baseline 可运行，不新增 Penguin memory backend |
| FlexA-Mem | 当前 `configs/models/default.yaml` 使用 `gpt-5.4-mini` roles、`all-MiniLM-L6-v2` embedding、Claude Sonnet 4.6 与 GPT-5.4 judges | CPU embedding + API LLM，无本地 LLM checkpoint |
| AutoSkill | 仓库是 model-agnostic SDK/SkillEvo，未固定统一 pretrained checkpoint | 需在 run manifest 记录实际 API/model endpoint。和 Penguin 已有 SkillAdam、SkillOpt、TRACE 相邻 |
| RMM | 本地笔记只找到第三方 `frederickhoffman/rmm`，未核实作者官方 checkpoint 或权重配置 | 暂不列入复现计划 |
| AtomMem（MINE-USTC） | API `gpt-4o-mini`；embedding `all-MiniLM-L6-v2`；可配置独立 Fact Executor API。另提供 SFT training data，但评测预提取 facts 可直接使用 | API 与 CPU embedding 足够复现作者提供的预提取-facts评测路径。图存储方案遵循 Penguin #91 的社区接口边界 |
| Memora | 官方 quickstart `gpt-4.1-mini` + `text-embedding-3-small`；paper comparison 还列出 `Qwen3-32B` | API quickstart 可不加载模型。与 policy-RL 结论分开 |
| Fine-Mem | Manager `Qwen3-4B`；Reasoning Agent `Qwen3-32B`；GPT-4o-mini 生成局部 QA，Qwen3-32B 验证/评估 | 当前官方仓库可见文件为 README 与 LICENSE，未提供可运行训练入口或 manager checkpoint。现有本地记录属于精读和 CSR/EARA 方案借鉴 |
| LightMem | 本地复现 Actor `Qwen3-30B-A3B-Instruct-2507`；embedding `all-MiniLM-L6-v2`；压缩器 `llmlingua-2-bert-base-multilingual-cased-meetingbank`；独立 judge `Qwen2.5-32B-Instruct`。论文另有 GPT-4o-mini judge 结果 | 论文协议结果已在 `zhangj-8h-202609` 记录，可直接作为 baseline。DeepSeek actor 作为独立 adaptation 运行并标注 |
| BudgetMem | 本地答案/Judge 使用 `Qwen3-30B-A3B-Instruct-2507`；本地另有 PPO router checkpoint 约 9.9 MB；论文比较还含 Llama-3.3-70B、Qwen3-Next-80B-A3B 和 `openai/gpt-oss-120b` judge | 已有 LongMemEval 105 题结果可作方向性证据。DeepSeek 全链路在 326/395 处因 HTTP 402 中止，未生成 DeepSeek checkpoint |
| OPD-Evolver | 本地 pilot 以 `Qwen3.5-9B` 为 LoRA 学生，`Qwen2.5-32B-Instruct` 生成 rollout；MemRL wrapper 默认 `Qwen/Qwen3-Embedding-0.6B`，支持 OpenAI/OpenRouter embedding；另下载过 `Sun-Lx/opd-evolver-9b` adapter bundle | 现成 adapter 可做代码/方法复用。实际 6 个 held-out tasks 上 base 与 LoRA 均为 2/6，pilot 未观测到增益 |

### 9.3 你已有实验资产的复用判断

| 资产 | 目录中可核对的结果 | 对 MemRSI 任务的处理 |
| --- | --- | --- |
| LightMem | [LoCoMo Phase0 摘要](../../../../11-baselines/README.md#lightmem-prior-result) 记录 Qwen2.5-32B judge 下 `(th=768,r=0.6)` 69.09% ACC、`(th=1024,r=0.8)` 71.43% ACC，和对应官方值仅差 +0.06/+0.07 个百分点。两组各完成 1,540 QA。LongMemEval 轨道在模型服务 CUDA Xid 错误后中止，当前记录为未完成 | 直接复用 LoCoMo 结果。LongMemEval 轨道保持未完成状态，API 改写版本作为单独 adaptation 报告 |
| OPD-Evolver | [DeepSeek fixture smoke 摘要](../../../../11-baselines/README.md#opd-evolver-prior-result) 记载 API HTTP 200，模型 `deepseek-flash`，2 个 MemoryArena fixture 加 1 个 AMA-Bench fixture 全部生成成功。该流程是 generation-only API smoke，未运行 judge，也没有正式 benchmark 分数。后续 AWM pilot 用 Qwen2.5-32B rollout、10 条训练候选和 Qwen3.5-9B LoRA，在 6 个 held-out tasks 上 base 与 adapter 均为 2/6 | 复用 DeepSeek provider smoke 与 MemRL adapter 源码。6-task 结果只记录为小样本 pilot，当前不继续扩展训练 |
| BudgetMem | [本地复现摘要](../../../../11-baselines/README.md#budgetmem-prior-result) 记录本地 Qwen3-30B-A3B 的 LongMemEval F1 24.56、Qwen Judge 48.57 和约 9.9 MB router checkpoint。DeepSeek full run 因 HTTP 402 在 326/395 停止 | 复用已完成的 Qwen 结果与 router checkpoint，进一步 API 运行待实验预算与 endpoint 验证后安排 |
| Fine-Mem | 有 ACL 2026 精读与 CSR/EARA 借鉴讨论。指定实验目录没有 Fine-Mem loader、manager、训练循环或 checkpoint。作者仓库目前只有 README 与 LICENSE | 实验状态记录为“已阅读/方案借鉴”。局部保真与检索证据归因可作为 MemRSI/LightMem 后续训练信号候选，代码发布后再评估 executable integration |


#### LightMem、OPD-Evolver 与 Fine-Mem 的 Penguin 接入判断

| 方法 | 可整合资产 | Penguin 接入判断 |
| --- | --- | --- |
| LightMem | 完整 LoCoMo runner 结果、LightMemory pipeline、embedding 与压缩器配置 | 技术上可包装为独立 toolkit。当前先把已复现结果作为 baseline，社区基准 API 边界由 #90 与 #95 对齐后再判断是否单独提 plugin |
| OPD-Evolver | OpenAI-compatible LLM 配置、MemRL runtime adapter、Qwen embedding 配置与本地 LoRA pilot | MemRL adapter 可用于 MemRSI 的 API/provider 联调。OPD-Evolver 的 AWM/MiniHack policy 训练与长对话记忆协议不同，保持为独立实验 runner |
| Fine-Mem | CSR 局部保真与 EARA 检索来源归因机制的精读笔记 | 当前作者仓库无可运行 manager/trainer/checkpoint。先把机制作为研究设计参考，代码与权重可用后再评估 package 集成 |
以上 `zhangj-8h-202609` 是历史实验记录标识，不是当前目标服务器。当前实验目标为 `202612-zhangj-4a`。8h 结果仅作为已有证据复用，不代表 4a 的资源或实测结果。

### 9.4 当前投入结论

| 优先级 | 方法 | 重要性 | 可复现性 | 4a 上的范围 |
| --- | --- | --- | --- | --- |
| P0 | MemRSI | 最高 | 中 | 首先整合 Penguin toolkit，并做 DeepSeek API transaction smoke。论文训练配置作为后续单独的显存门槛，不把 API adaptation 计为训练复现。[MemRSI 精读笔记](../../../../11-baselines/01-selected/2026_arXiv_MemRSI%20learning%20self-improving%20memory%20agents%20via%20recursive%20policy-harness%20evolution/2026_arXiv_%E6%96%B9%E6%B3%95_MemRSI_Learning_Self-Improving_Memory_Agents_via_Recursive_Policy-Harness_Evolution.md) |
| P1 | MemRL | 高 | 高 | 第二个 API 方法。先复用 OPD-Evolver 的 provider/adapter，运行 MemRL 自有 runtime update 和 benchmark，不加载本地生成模型。[MemRL MinerU 全文](../../../../11-baselines/01-selected/2026_arXiv_MemRL%20self-evolving%20agents%20via%20runtime%20reinforcement%20learning%20on%20episodic%20memory/metadata/mineru/full.md) |
| P1 | MemFactory `Qwen/Qwen3-1.7B` | 中高 | 中 | 本轮唯一本地训练模型。先做单张 A100 40GB 短步训练 gate。论文环境为 A800 80GB，资源适配尚未验证。[MemFactory 精读笔记](../../../../11-baselines/01-selected/2026_arXiv_MemFactory%20Unified%20Inference%20%26%20Training%20Framework%20for%20Agent%20Memory/2026_arXiv_MemFactory_%E7%BB%9F%E4%B8%80%E8%AE%B0%E5%BF%86%E6%A1%86%E6%9E%B6.md) |
| P2 | LightMem | 高 | 高 | 复用既有 LoCoMo 论文协议结果，不重复跑相同设置。[LightMem 精读笔记](../../../../11-baselines/02-existing-evidence/2026_ICLR_LightMem%20Lightweight%20and%20Efficient%20Memory-Augmented%20Generation/2026_ICLR_%E6%96%B9%E6%B3%95_LightMem%20Lightweight%20and%20Efficient%20Memory-Augmented%20Generation.md) |
| P3 | OPD-Evolver、BudgetMem、Fine-Mem | 中 | 已有部分结果或无训练入口 | 分别复用 API smoke/adapter、历史 router 结果和 Fine-Mem 奖励设计。[OPD-Evolver 精读笔记](../../../../11-baselines/02-existing-evidence/2026_arXiv_OPD-Evolver%20Cultivating%20Holistic%20Agent%20Evolver%20via%20On-Policy%20Distillation/2026_arXiv_OPD-Evolver_%E8%AE%BA%E6%96%87%E7%B2%BE%E8%AF%BB.md) [BudgetMem 精读笔记](../../../../11-baselines/02-existing-evidence/2026_ICML_Learning%20Query-Aware%20Budget-Tier%20Routing%20for%20Runtime%20Agent%20Memory/2026_ICML_BudgetMem_Learning%20Query-Aware%20Budget-Tier%20Routing%20for%20Runtime%20Agent%20Memory.md) [Fine-Mem 精读笔记](../../../../11-baselines/02-existing-evidence/2026_ACL_Fine-mem%20fine-grained%20feedback%20alignment%20for%20long-horizon%20memory%20management/2026_ACL_Fine-Mem_Fine-grained%20feedback%20alignment%20for%20long-horizon%20memory%20management.md) |
| P4 | MemBuilder、MemGen、Memory-R1 | 中 | 低至中 | 暂缓。训练拓扑、模型与代码成熟度不适合本轮资源限制。[MemBuilder 精读笔记](../../../../11-baselines/03-deferred-comparisons/2026_ACL_MemBuilder%20Reinforcing%20LLMs%20for%20Long-Term%20Memory%20Construction%20via%20Attributed%20Dense%20Rewards/2026_ACL_MemBuilder_Attributed%20Dense%20Rewards%20for%20Long-Term%20Memory.md) [MemGen 精读笔记](../../../../11-baselines/03-deferred-comparisons/2026_ICLR_MemGen%20Weaving%20Generative%20Latent%20Memory%20for%20Self-Evolving%20Agents/2026_ICLR_MemGen_%E7%94%9F%E6%88%90%E5%BC%8F%E6%BD%9C%E5%9C%A8%E8%AE%B0%E5%BF%86.md) [Memory-R1 原文](../../../../11-baselines/03-deferred-comparisons/2026_ACL_Memory-R1%20enhancing%20large%20language%20model%20agents%20to%20manage%20and%20utilize%20memories%20via%20reinforcement%20learning/Yan%20%E7%AD%89%20-%202026%20-%20Memory-R1%20enhancing%20large%20language%20model%20agents%20to%20manage%20and%20utilize%20memories%20via%20reinforcement%20le.pdf) |

两项 API 工作与 MemFactory 可在同一服务器项目周期内开展。两个 API run 是否并行以 provider 配额和费用为准。MemFactory 本地训练期间不同时启动其他占用 GPU 的训练。后续 MemRSI 本地 SFT/SC-GRPO 另排 GPU 时段，并按实际配置标注论文协议复现或 reduced-scale。

Penguin #90/#91 的 benchmark 与记忆基础设施由社区贡献者继续推进。#95 的通用 API 按当前接口适配。MemRSI toolkit 只增加算法专属 runner 与结果 provenance。
## 参考链接与版本

- 会议 TODO 与任务图来自本目录上方的相对链接。当前 TODO 任务编号已核对为第二点 `2. RSI方法`。
- MemRSI 论文与代码仓库：[arXiv:2611.36706](https://arxiv.org/abs/2611.36706) · [GitHub](https://github.com/Litong-Liu/MemRSI) · [环境](https://github.com/Litong-Liu/MemRSI/blob/main/docs/ENVIRONMENT.md) · [训练](https://github.com/Litong-Liu/MemRSI/blob/main/docs/TRAINING.md) · [演化](https://github.com/Litong-Liu/MemRSI/blob/main/docs/EVOLUTION.md) · [评测](https://github.com/Litong-Liu/MemRSI/blob/main/docs/EVALUATION.md) · [数据](https://github.com/Litong-Liu/MemRSI/blob/main/docs/DATA.md)。核对 commit `c294fbe0f6236469a53ce9d9f27b3901942e189d`。
- PenguinHarness 当前 release：[v0.2.21](https://github.com/Prism-Shadow/penguin-harness/releases/tag/v0.2.21)。
- Penguin RSI toolkit platform：[平台仓库](https://github.com/Prism-Shadow/penguin-harness-rsi-platform)，核验 main commit `e7f50c2197da0d3d1581df98c36a883bcf9d551d` · [插件源码目录](https://github.com/Prism-Shadow/penguin-harness-rsi-platform/tree/main/plugins) · [AWM package declaration](https://github.com/Prism-Shadow/penguin-harness-rsi-platform/blob/main/plugins/awm-rsi-toolkit/src/index.ts) · [AWM skill](https://github.com/Prism-Shadow/penguin-harness-rsi-platform/blob/main/plugins/awm-rsi-toolkit/skills/awm-rsi-toolkit/SKILL.md) · [Workbench package manifest](https://github.com/Prism-Shadow/penguin-harness-rsi-platform/blob/main/workbenches/benchmark/package.json)。
- Penguin plugin index：[索引仓库](https://github.com/Prism-Shadow/penguin-harness-plugins) · [贡献规则](https://github.com/Prism-Shadow/penguin-harness-plugins/blob/main/CONTRIBUTING.md) · [当前索引](https://plugins.penguin.ooo/index/v1/index.json)。官方要求先发布可安装 package 或 immutable tarball，再生成 manifest 并提交 index PR。
- 已上架相邻 plugin：[RSIAgent Toolkit](https://github.com/KeBbboy/rsiagent-rsi-toolkit)。
- 训练型记忆方法：[Memory-R1 ACL 2026 paper](https://aclanthology.org/2026.acl-long.583/) · [Memory-R1 official code](https://github.com/yansikuan/memory-r1) · [Mem-α paper](https://arxiv.org/abs/2509.25911) · [Mem-α code](https://github.com/wangyu-ustc/Mem-alpha) · [MemBuilder ACL 2026 paper](https://aclanthology.org/2026.acl-long.1284/) · [MemBuilder code](https://github.com/Zh1yuShen/MemBuilder) · [AgeMem ACL 2026 paper](https://aclanthology.org/2026.acl-long.981/) · [AgeMem code](https://github.com/y1y5/AgeMem) · [AtomMem EMNLP 2026 paper, RUCBM](https://aclanthology.org/2026.emnlp-main.1431/) · [AtomMem code, RUCBM](https://github.com/RUCBM/AtomMem) · [MemFactory paper](https://arxiv.org/abs/2603.29493) · [MemFactory code](https://github.com/MemTensor/MemFactory)。
- 在线/相邻记忆方法：[MemRL paper](https://arxiv.org/abs/2601.03192) · [MemRL code](https://github.com/MemTensor/MemRL) · [MemGen ICLR 2026 paper](https://openreview.net/forum?id=vI56m4Iu4e) · [MemGen code](https://github.com/bingreeky/MemGen) · [Memora ICML 2026 paper](https://arxiv.org/abs/2602.03315) · [Memora code](https://github.com/microsoft/Memora) · [AtomMem EMNLP 2026 paper, MINE-USTC](https://aclanthology.org/2026.emnlp-main.2387/) · [AtomMem code, MINE-USTC](https://github.com/MINE-USTC/AtomMem) · [RMM ACL 2025 paper](https://aclanthology.org/2025.acl-long.411/) · [RMM third-party implementation](https://github.com/frederickhoffman/rmm) · [A-Mem paper](https://arxiv.org/abs/2502.12110) · [A-Mem code](https://github.com/WujiangXu/A-mem) · [FlexA-Mem paper](https://arxiv.org/abs/2610.33274) · [FlexA-Mem code](https://github.com/WujiangXu/Flex-Amem) · [AutoSkill paper](https://arxiv.org/abs/2603.01145) · [AutoSkill code](https://github.com/ECNU-ICALK/AutoSkill)。
- DeepSeek provider：[API quick start](https://api-docs.deepseek.com/)。本规划仅据官方文档确认 OpenAI-compatible chat/completions。模型 ID、接口能力和费用须在实验运行日写入 manifest。
- API-first 与低显存实现配置：[MemRL BCB config](https://github.com/MemTensor/MemRL/blob/main/configs/rl_bcb_config.yaml) · [FlexA-Mem model config](https://github.com/WujiangXu/Flex-Amem/blob/main/configs/models/default.yaml) · [MINE-USTC AtomMem env example](https://github.com/MINE-USTC/AtomMem/blob/main/.env.example) · [Mem0 open-source code](https://github.com/mem0ai/mem0) · [Fine-Mem official repository](https://github.com/LVYUERLVR/Fine-Mem)。
