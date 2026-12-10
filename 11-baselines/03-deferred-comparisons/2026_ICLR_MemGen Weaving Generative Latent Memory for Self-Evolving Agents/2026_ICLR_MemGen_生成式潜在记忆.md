---
title: "MemGen: Weaving Generative Latent Memory for Self-Evolving Agents"
aliases:
  - MemGen
tags:
  - literature-note
  - reading-note
created: "2026-12-10"
updated: "2026-12-10"
source: "International Conference on Learning Representations"
venue_short: "ICLR"
author: "Guibin Zhang; Muxin Fu; Shuicheng Yan"
year: "2026"
theme: "在 Agent 推理过程中学习何时触发并生成潜在记忆"
study_area: "跨数学、知识问答、具身任务和代码任务的 LLM Agent 经验复用"
data_source: "九个任务数据集，覆盖五类任务域；另含 ScienceWorld、FEVER 迁移测试"
methodology: "冻结 reasoner、RL 训练 memory trigger、用 LoRA weaver 生成固定长度潜在 token"
core_variable: "记忆触发位置、潜在记忆长度 K、下游任务奖励与生成时间"
key_finding: "MemGen 在多类任务上提高了部分基座的准确率；触发器消融优于随机或每个分隔符都触发，但收益随任务和训练方案变化。"
relevance: "可作为学习型记忆触发与潜在状态注入的代表；需区分触发器 RL 与 weaver 的 SFT/GRPO 训练。"
zotero_key: "VFE55C4W"
attachment_key: "5J6AAKWL"
doi: "10.48550/arXiv.2509.24704"
category: "Agentic RL"
zotero_collections:
  - "3.4 方向：LLM -> 3.4.1 Agentic RL -> Agentic RL"
mineru_full_md: "metadata/mineru/full.md"
local_attachment: "2509.24704.pdf"
status: "analyzed"
---

# MemGen: Weaving Generative Latent Memory for Self-Evolving Agents

## 基本信息

| 项目 | 内容 |
| --- | --- |
| 作者 | Guibin Zhang、Muxin Fu、Shuicheng Yan |
| 年份 | 2026；ICLR 2026。arXiv 首发于 2025，编号 2509.24704 |
| 来源 | International Conference on Learning Representations (ICLR 2026)；会议收录可在 [ICLR 2026 论文列表](https://iclr.cc/virtual/2026/papers.html) 核对 |
| Zotero | [条目](zotero://select/library/items/VFE55C4W) · [PDF](zotero://open-pdf/library/items/5J6AAKWL) · [arXiv](https://arxiv.org/abs/2509.24704v2) |
| 本地材料 | [[2509.24704.pdf]] · [[metadata/mineru/full.md]] |

## 一句话摘要

MemGen 让 Agent 在逐 token 推理中由一个学习型 trigger 判断是否暂停推理，再由 weaver 根据当前隐藏状态合成定长潜在记忆并插入后续计算；实验显示这种设计在多种任务上有收益，但触发策略、weaver 训练目标和任务域都会影响结果。[原文 Figure 2、§4，第 4–7 页](zotero://open-pdf/library/items/5J6AAKWL?page=4)

## 摘要重构

作者把 Agent 记忆分成参数记忆、外部检索记忆和潜在记忆三类。参数记忆能把经验写进模型，却可能带来遗忘；外部检索保存经验，但需要先检索再拼到上下文中。MemGen 希望让记忆以模型原生的潜在向量形式在推理中途出现。其 trigger 观察推理隐藏状态，选择记忆插入时机；weaver 读取该状态，生成固定长度的潜在 token。作者报告其在数学、知识问答、具身操作、科学推理和代码任务上的表现，并通过触发器消融、连续学习、跨域测试和聚类干预分析机制。

## 研究对象与问题

- **研究对象**：有历史经验的 LLM Agent，关注经验如何在后续推理中被重新调用，而不是只在新任务开始时检索一次。
- **核心问题**：能否根据正在生成的推理状态，决定何时生成一段任务相关的潜在记忆，使记忆和推理交替进行？
- **与检索的差别**：MemGen 的主记忆载体是潜在向量序列，不是可读文本条目；weaver 可选地接收 MemoryBank、ExpeL 等外部检索文本，但那是可组合扩展，不是其核心表示。

## 方法分析

### 整体结构

![参数记忆、检索记忆与潜在记忆的对照](fig/memgen-fig1-paradigms.jpg)

![MemGen 的推理和记忆生成流程](fig/memgen-fig2-architecture.jpg)

> 图 1 对照了参数、检索和潜在记忆；图 2 展示 MemGen 在推理轨迹中插入 trigger 和 weaver 的位置。图中的“类人记忆”是论文的概念类比，不代表潜在 token 可被人直接理解。[原文 Figures 1–2，第 2、4 页](zotero://open-pdf/library/items/5J6AAKWL?page=2)

1. **Reasoner**：负责正常的 autoregressive 生成。训练记忆时核心 reasoner 保持冻结，避免直接把新任务经验写进其主参数。
2. **Memory trigger**：以当前推理 token 的隐藏状态序列为输入，输出是否 `INVOKE` 的概率。为控制成本，实际实现只在逗号、句号等分隔符位置考虑触发。
3. **Memory weaver**：触发后读取当前隐藏状态，生成长度为 $K$ 的潜在向量序列，再把它接入 reasoner 的当前隐藏状态，让模型继续生成。
4. **经验学习**：trigger 使用 RL 学习何时触发；weaver 参数单独学习如何形成有用记忆。论文实验包含 SFT 和 GRPO 两种 weaver 训练方案。不能把“trigger 用 RL”简写成“整个 MemGen 只用 RL 训练”。

### 关键机制

触发概率可写作：

$$
p_j = \sigma\bigl(\mathcal{T}_{\mathrm{trigger}}(\mathbf H_{t,<j})\bigr),
\qquad d_j \sim \operatorname{Bernoulli}(p_j)
$$

若触发，weaver 生成：

$$
\mathbf M_t = \mathcal{W}_{\mathrm{weaver}}(\mathbf H_{t,<j})
\in \mathbb{R}^{K\times d_{\mathrm{model}}}
$$

其中，$\mathbf H_{t,<j}$ 是当前动作中已生成 token 的隐藏状态，$d_j$ 是跳过或调用记忆的决策，$K$ 是记忆向量数量。$\mathbf M_t$ 不等于一段人可读的总结；它作为隐藏向量直接影响后续生成。trigger 的奖励目标还加入过度触发惩罚，鼓励模型把 weaver 调用放在对任务有帮助的位置。[原文 Eqs. (4)–(9)，§4.1–4.2，第 5–6 页](zotero://open-pdf/library/items/5J6AAKWL?page=6)

### 训练区分

- **Trigger**：轻量 LoRA adapter；只在定义好的文本分隔符处决定是否调用 weaver。训练目标结合轨迹任务奖励与触发频率惩罚。
- **Weaver**：另一个 LoRA adapter，读当前隐藏状态并输出潜在记忆。作者以 SFT 或 GRPO 更新 weaver；reasoner 主参数不更新。
- **推理成本**：一次触发意味着额外的潜在序列生成/注入，因此 trigger 需要在记忆收益和额外计算之间取舍。
- **外部记忆接口**：触发后可把外部检索文本与当前 hook 一并交给 weaver，再由 weaver 转为潜在序列；这不改变主方法的 latent carrier 设定。[原文 §4.2–4.3，第 6–7 页](zotero://open-pdf/library/items/5J6AAKWL?page=7)

## 实验设计与结果

### 任务与基线

论文实验设置列出九个数据集、五类任务：Web 搜索（TriviaQA、PopQA）、具身任务（ALFWorld）、数学（AQuA、GSM8K、MATH）、科学问答（GPQA）和代码（KodCode、BigCodeBench）。不同表覆盖的数据集和模型并不完全相同；摘要提到“八个 benchmarks”，而设置部分列出九个数据集，本笔记按实验设置记录为九个数据集，并保留摘要与正文口径差异。

基座包括 Qwen2.5-1.5B、SmolLM3-3B 和 Qwen3-8B。基线覆盖直接提示、SFT/GRPO/REINFORCE 系列、MemoryBank/ExpeL/AWM，以及 SoftCoT、Co-processor 等潜在计算方法。主表中的主要结果如下，数值为任务准确率（%）：

| 基座 | 方法 | ALFWorld | KodCode | GSM8K | MATH |
| --- | --- | ---: | ---: | ---: | ---: |
| SmolLM3-3B | Vanilla | 18.96 | 37.05 | 47.63 | 16.22 |
| SmolLM3-3B | GRPO | 55.35 | 68.48 | 80.03 | 61.23 |
| SmolLM3-3B | MemGen SFT | 50.60 | 62.65 | 70.42 | 57.44 |
| SmolLM3-3B | MemGen GRPO | 63.60 | 72.85 | 83.47 | 63.65 |
| Qwen3-8B | Vanilla | 58.93 | 49.10 | 89.48 | 79.82 |
| Qwen3-8B | GRPO | 85.60 | 73.35 | 92.30 | 83.54 |
| Qwen3-8B | MemGen SFT | 85.82 | 66.15 | 91.25 | 83.30 |
| Qwen3-8B | MemGen GRPO | 90.60 | 76.16 | 93.20 | 88.24 |

在这四个任务中，MemGen GRPO 相对同一基座的 Vanilla 均提高。与 GRPO 对照相比，MemGen GRPO 在这四项也更高；但不能据此外推到所有九个数据集、全部训练方案或所有 Agent 任务。Figure 1/Table 1 原文给出完整比较矩阵。[原文 Table 1，第 8 页](zotero://open-pdf/library/items/5J6AAKWL?page=8)

![MemGen 表 1：主要实验结果](fig/memgen-table1-main-results.jpg)

### 机制消融与迁移

1. **触发器消融**：在 Qwen2.5-1.5B 的 GPQA、KodCode、TriviaQA 测试中，训练 trigger 的结果分别为 18.28%、58.16%、65.02%；在所有分隔符都触发时为 17.34%、56.20%、64.15%；随机触发的表现更低且随触发概率变化。结果支持“选择触发时机有用”，但这只是三项任务上的消融。[原文 Table 5，PDF 第 22 页](zotero://open-pdf/library/items/5J6AAKWL?page=22)

![MemGen 表 5：记忆触发器消融](fig/memgen-table5-trigger-ablation.jpg)

2. **跨域结果**：作者报告在 KodCode 上训练后，MATH 准确率由 36.6% 升至 54.2%；另加入 ScienceWorld、FEVER 作为域外任务。跨域能力是特定训练/测试任务组合的结果，不意味着任意域均能无损迁移。[§5.2，第 8 页](zotero://open-pdf/library/items/5J6AAKWL?page=8)
3. **连续学习**：在 Qwen2.5-1.5B-Instruct 上顺序训练 AQuA、GPQA、GSM8K、KodCode。KodCode 训练后，MemGen 在 AQuA 保留 40.34%，SFT 为 28.61%，ExpeL 为 27.14%。这支持该协议中的保持能力，但覆盖的是四个数据集和一个较小基座。[原文 Table 4、Appendix D.1，PDF 第 21 页](zotero://open-pdf/library/items/5J6AAKWL?page=21)

![MemGen 表 4：连续学习结果](fig/memgen-table4-continual.jpg)

4. **推理效率**：在 SmolLM3-3B 的 KodCode 上，MemGen SFT 平均 3.48 秒，Vanilla 为 13.12 秒，准确率从 37.05% 升至 62.65%；在 Qwen3-8B 的 ALFWorld 上，MemGen SFT 为 20.08 秒，SFT 为 19.76 秒，准确率从 83.59% 升至 85.82%。不同任务的时间方向并不相同，不能把某个任务的更短耗时概括成固定加速。[原文 Table 7，PDF 第 23 页](zotero://open-pdf/library/items/5J6AAKWL?page=23)

![MemGen 表 7：推理效率](fig/memgen-table7-efficiency.jpg)

## 研究结论

- MemGen 的核心设计是**按需、逐步生成潜在记忆**，而非先把历史全部转成文本摘要再一次性检索。
- 触发器消融说明，基于隐藏状态选择触发位置优于随机或每个分隔符都触发的设置；其效果和任务有关。
- 潜在记忆聚类及移除实验被作者解释为规划、程序和工作记忆等功能。它们是基于模型输出和失败分类的事后分析，尚不能证明模型具备与人类同构的记忆机制。
- 主表覆盖面较广，但数据集、基座和训练配置分散在不同实验中；作者没有把全部结果汇总成单一、同预算的比较。精读时应按具体表格引用，而不是只复述摘要中的最大相对提升。

## 我的判断

MemGen 最有区分度的地方是“何时回忆”与“如何把经验编码成潜在向量”分成两个可学习组件。它把记忆从任务起点的一次检索，改成推理中途可重复调用的计算操作。复现时要特别注意：trigger 使用 RL，不等于 weaver 一定用 RL；weaver 的主结果分成 SFT 和 GRPO 版本；插入位置以分隔符为边界；核心 reasoner 冻结。若复现只记录总分而不同时统计 trigger 次数、序列长度和延迟，就难以判断提升来自记忆内容、触发策略还是额外计算。

## 与本轮另外两篇的关系

MemGen 的创新点是推理过程中的潜在记忆生成；Memora 把显式记忆拆成抽象索引、具体值和 cue anchors，并优化检索；MemFactory 则提供把这些类型组件接入训练和推理流程的基础设施。三篇没有统一实验，不宜直接比较性能高低。

## 可追问问题

- 在控制触发次数和新增推理 FLOPs 后，潜在记忆本身相对更多 test-time compute 的净贡献有多大？
- trigger 能否在 token、句子、环境步骤三种粒度下学习到稳定策略？
- 记忆 weaver 的表示在训练任务之外是否有可复用性，还是更像任务分布内的隐式技能编码？
- 潜在记忆能否与可审计的外部证据或事实更新机制结合，避免不可读表示难以定位错误来源？

## 引用与材料

ICLR 2026 收录信息来自官方论文列表；研究内容与数据来自 arXiv:2509.24704 v2 的 MinerU 全文及 PDF。正文引用均指向 Zotero 附件 `5J6AAKWL`。图片副本使用 `fig/` 下的短文件名，完整解析原文仍在 `metadata/mineru/full.md`。
