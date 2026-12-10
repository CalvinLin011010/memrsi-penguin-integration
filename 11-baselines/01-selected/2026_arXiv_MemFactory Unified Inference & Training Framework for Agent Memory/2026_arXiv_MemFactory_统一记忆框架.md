---
title: "MemFactory: Unified Inference & Training Framework for Agent Memory"
aliases:
  - MemFactory
tags:
  - literature-note
  - reading-note
created: "2026-12-10"
updated: "2026-12-10"
source: "arXiv preprint"
venue_short: "arXiv"
author: "Ziliang Guo; Ziheng Li; Bo Tang; Feiyu Xiong; Zhiyu Li"
year: "2026"
theme: "面向记忆增强智能体的模块化训练、推理与评测框架"
study_area: "LLM Agent 的长期记忆操作与 Memory-RL 工作流"
data_source: "MemAgent 公开训练集及 eval_50、eval_100、eval_fwe_16384 三个评测集"
methodology: "四层可组合架构与 GRPO 策略优化"
core_variable: "抽取、更新、检索和循环记忆策略；以任务奖励优化策略"
key_finding: "MemFactory 在两种 Qwen3 基座上的 avg@4 平均分分别提高 14.8% 和 7.3%，但 1.7B 模型的 OOD 分数下降。"
relevance: "适合作为复现 Memory-RL 方法的工程底座；评估时应把框架能力与单一 MemAgent 实验结果分开。"
zotero_key: "T3KPVFLI"
attachment_key: "CP3URARI"
doi: "10.48550/arXiv.2603.29493"
category: "Agentic RL"
zotero_collections:
  - "3.4 方向：LLM -> 3.4.1 Agentic RL -> Agentic RL"
mineru_full_md: "metadata/mineru/full.md"
local_attachment: "2603.29493.pdf"
status: "analyzed"
---

# MemFactory: Unified Inference & Training Framework for Agent Memory

## 基本信息

| 项目 | 内容 |
| --- | --- |
| 作者 | Ziliang Guo、Ziheng Li、Bo Tang、Feiyu Xiong、Zhiyu Li |
| 年份 | 2026；arXiv:2603.29493，当前核对版本 v4 |
| 来源 | arXiv 预印本；未检索到正式会议/期刊来源 |
| 研究主题 | 将记忆增强 Agent 的构建、训练、推理和评测纳入统一框架 |
| Zotero | [条目](zotero://select/library/items/T3KPVFLI) · [arXiv 页面](https://arxiv.org/abs/2603.29493v4) · [PDF](2603.29493.pdf) |
| MinerU 原文 | [[metadata/mineru/full.md]] |

## 一句话摘要

MemFactory 把记忆抽取、更新、检索、Agent 执行、环境奖励和 GRPO 训练组织成可替换的模块，并用 MemAgent 风格的循环记忆任务验证了该框架能够运行训练流程、提升两个 Qwen3 基座的平均分。[原文摘要、§3–4，第 1、4–8 页](2603.29493.pdf#page=1)

## 摘要重构

作者关注的是记忆强化学习研究中的工程碎片化：不同方法把数据格式、记忆操作、Agent 交互和训练代码绑在各自实现中，复用和比较成本较高。MemFactory 将长期记忆生命周期拆成抽取、更新、检索等操作，再通过 Agent、Environment 和 Trainer 层把它们接起来。Trainer 当前集成 GRPO。作者提供受 Memory-R1、RMM 和 MemAgent 启发的 Agent 实现，并以公开 MemAgent 数据训练循环记忆策略。实验报告两个 Qwen3 基座的平均得分提升；其中小模型的 OOD 子集出现回退，所以“整体平均提升”不等于所有模型、所有测试集都提升。

## 研究对象与问题

- **研究对象**：记忆增强 LLM Agent 的训练和推理软件工作流，尤其是需要反复读写记忆、与环境交互并根据任务反馈优化策略的 Memory-RL 系统。
- **核心问题**：能否用标准接口把记忆生命周期和策略训练解耦，让研究者组合不同记忆模块、运行统一 rollout，并复用训练和评估设施？
- **问题边界**：论文的主要实证不是对多种记忆方法做同条件算法比较，而是用 MemAgent 风格的循环记忆实现展示框架及其 GRPO 训练流程。

## 方法分析

### 总体架构

![MemFactory 四层框架](fig/memfactory-fig1-architecture.jpg)

> 图 1：Module 层定义记忆原子操作；Agent 层组合模块并执行策略；Environment 层统一数据状态并计算奖励；Trainer 层据此更新策略。图展示的是框架接口关系，不能单凭架构图推断每类模块都已完成充分实证验证。[原文 Figure 1，第 4 页](2603.29493.pdf#page=4)

1. **Module 层**：将记忆处理拆成 extractor、updater、retriever，并额外提供面向端到端循环记忆的 Agent Module。论文实现的例子包括 NaiveExtractor、NaiveUpdater、NaiveRetriever、RerankRetriever 和 RecurrentMemoryModule。
2. **Agent 层**：按任务组合模块，负责初始化、rollout 和推理。更换检索器、更新器或循环记忆模块时，尽量沿用相同的 Agent 和 Trainer 管线。
3. **Environment 层**：把不同原始数据转换成统一状态，并在轨迹完成后产生奖励。作者描述的奖励包括格式奖励和 LLM-as-a-Judge 评价。
4. **Trainer 层**：用 GRPO 对 Agent 中的预训练模型进行优化。训练时按输入采样一组轨迹，根据组内相对奖励计算优势；推理时可以绕过 Trainer，单独比较记忆模块组合。

模块接口包括 `generate`（生成中间状态，奖励可延后）、`rollout`（生成完整轨迹并接收最终任务奖励）和 `inference`（推理模型或 API，不参与训练）。这组接口是 MemFactory 的关键工程抽象：模块可以在训练和部署中扮演不同角色，但接口名称统一。[原文 §3.1、Table 1，第 5 页](2603.29493.pdf#page=5)

### 训练目标

论文在介绍 GRPO 时给出组内标准化优势：

$$
\hat A_i = \frac{r_i - \operatorname{mean}(r_1,\ldots,r_G)}{\operatorname{std}(r_1,\ldots,r_G)}
$$

其中，$G$ 是同一输入采样的轨迹数，$r_i$ 是第 $i$ 条轨迹的奖励。这个式子说明了论文采用的相对奖励基线；它不是完整的 GRPO 更新式，也没有单独描述裁剪项、KL 项等实现细节。[原文 §2.3，第 3 页](2603.29493.pdf#page=3)

## 实验设计与结果

### 设置

- **训练数据**：来自 MemAgent 发布的训练数据。作者为提高训练效率，把样本上下文缩短到原长度约三分之一，每条样本保留约 50–80 份文档。
- **测试集**：`eval_50`、`eval_100` 两个主任务集，以及 `eval_fwe_16384`，作者将其作为 OOD 测试集。
- **基座模型**：Qwen3-1.7B、Qwen3-4B-Instruct。
- **训练预算**：每个模型训练 250 个有效步骤；分数为每个问题 4 次独立生成试验的平均值（avg@4）。作者称完整流程可在单张 NVIDIA A800 80GB 上运行。
- **比较对象**：同一基座的 checkpoint 与加入 MemFactory RL 训练后的模型。该表没有提供与其他记忆/RL 方法在完全相同设置下的基线比较。

### 主结果

| 模型 | 设置 | eval_50 | eval_100 | eval_fwe_16384（OOD） | 平均 |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-1.7B | 基座 | 0.4727 | 0.4297 | 0.0332 | 0.3118 |
| Qwen3-1.7B | MemFactory RL | 0.5684 | 0.4863 | 0.0195 | 0.3581 |
| Qwen3-4B-Instruct | 基座 | 0.6523 | 0.5645 | 0.6270 | 0.6146 |
| Qwen3-4B-Instruct | MemFactory RL | 0.7051 | 0.6309 | 0.6426 | 0.6595 |

1.7B 模型平均分从 0.3118 升到 0.3581，作者报告相对提升 14.8%；但 OOD 分数从 0.0332 降至 0.0195。4B 模型平均分从 0.6146 升到 0.6595，作者报告相对提升 7.3%，三个测试集的分数均上升。这里的“平均”是表中三个数据集的算术平均，不代表跨任务、跨随机种子的总体估计。[原文 Table 2、§4.2，第 7 页](2603.29493.pdf#page=7)

![MemFactory 表 2：各测试集结果](fig/memfactory-table2-results.jpg)

> 表 2：保留了各测试集分数，以免平均值掩盖小模型 OOD 结果下降这一点。[原文 Table 2，第 7 页](2603.29493.pdf#page=7)

## 研究结论

1. **工程贡献主要在统一接口和工作流。** 框架把模块生成、轨迹 rollout、环境奖励与策略训练接入同一套结构，适合开展可组合的 Memory-RL 实验。[§3.1–3.4，第 5–6 页](2603.29493.pdf#page=5)
2. **实验证明了一个具体用例可运行并取得提升。** MemAgent 风格策略在两个 Qwen3 基座上平均分上升，但 1.7B 模型 OOD 子集下降，结论需要限定到这些模型、数据和训练配置。[Table 2，第 7 页](2603.29493.pdf#page=7)
3. **作者承认覆盖范围和训练效率仍有限。** 结论提到当前只覆盖有限的代表性范式，训练效率还有改进空间。[§5，第 8 页](2603.29493.pdf#page=8)

## 我的判断

MemFactory 的价值在于降低复现和拼装成本，而不是提出新的记忆算法。对研究者来说，可复用接口有现实意义：它能把“换记忆操作”“换 Agent 结构”和“换训练器”变成相对独立的工程改动。不过，论文中的模块化能力展示与性能证据应分开看：主表只对 MemAgent 风格循环记忆做定量验证，没有系统比较框架支持的多种记忆范式，也没有拆分奖励设计、GRPO 算法和实现细节各自带来的收益。小模型 OOD 回退也提示，单看 overall average 不足以判断策略是否稳健。

## 与本轮另外两篇的关系

MemFactory 是训练和推理基础设施；MemGen 研究在推理过程中何时生成并插入潜在记忆；Memora 研究如何组织外部记忆并进行多步检索。三者解决的问题层次不同，论文没有在统一数据、基座和预算下互相比过，因此不能把各自报告的分数直接排成优劣。

## 可追问问题

- 把 Memory-R1、RMM 和 MemAgent 放进同一任务、同一奖励及相同训练预算后，框架能否稳定复现各自原论文结果？
- `eval_fwe_16384` 对 1.7B 模型的下降来自长度外推、记忆压缩策略还是奖励与训练分布不匹配？
- 把 GRPO 换成 PPO、DAPO 或不做 RL 时，框架本身的工程收益和最终任务分数分别怎样？
- 不同 extractor、updater、retriever 是否能共享统一的评估指标，同时避免奖励定义偏向某一类记忆策略？

## 资料与证据边界

本文依据 Zotero 条目 `T3KPVFLI` 的 MinerU 全文、arXiv v4 PDF 和论文页面整理。Zotero 当前关联的附件 `CP3URARI` 是 MinerU ZIP，并非 PDF；因此笔记用 Zotero 条目链接定位记录，用本地 arXiv PDF 链接标注页码。下载的 PDF 位于本目录，短文件名图表副本位于 `fig/`；未将 ZIP 当成 PDF 打开。
