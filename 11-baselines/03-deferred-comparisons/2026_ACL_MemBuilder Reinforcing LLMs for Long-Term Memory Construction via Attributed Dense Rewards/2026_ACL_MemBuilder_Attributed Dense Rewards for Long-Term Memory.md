---
title: "MemBuilder: Reinforcing LLMs for Long-Term Memory Construction via Attributed Dense Rewards"
aliases:
  - MemBuilder
tags:
  - literature-note
  - reading-note
created: "2026-12-10"
source: "Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Long Papers)"
venue_short: "ACL"
author: "Zhiyu Shen; Ziming Wu; Fuming Lai; Shaobing Lian; Yanghui Rao"
year: "2026"
theme: "训练智能体为长程对话构建有用且可更新的记忆"
study_area: "长程对话中的用户记忆构建与问答"
data_source: "LongMemEval 训练；LoCoMo、PerLTQA 域外测试"
methodology: "SFT 与 ADRPO；会话问答奖励和记忆类型归因"
core_variable: "会话级 QA 准确率、四类记忆及其检索贡献"
key_finding: "Qwen3-4B 经 SFT 与 RL 后在三项基准上领先"
relevance: "可比较稀疏终局回报与会话级记忆信用分配"
zotero_key: "QRP5QP24"
attachment_key: "2VKZBSPJ"
doi: "10.18653/v1/2026.acl-long.1284"
category: "Agentic RL"
zotero_collections:
  - "3.4 方向：LLM -> 3.4.1 Agentic RL -> Agentic RL"
mineru_full_md: "metadata/mineru/full.md"
local_attachment: "2026.acl-long.1284.pdf"
status: "analyzed"
---

# MemBuilder: Reinforcing LLMs for Long-Term Memory Construction via Attributed Dense Rewards

## 基本信息

| 项目 | 内容 |
| --- | --- |
| 作者 | Zhiyu Shen、Ziming Wu、Fuming Lai、Shaobing Lian、Yanghui Rao |
| 年份与来源 | 2026，ACL 2026 Long Papers |
| 研究对象 | 长程对话记忆构建及基于记忆的问答 |
| Zotero | [条目](zotero://select/library/items/QRP5QP24) / [PDF](zotero://open-pdf/library/items/2VKZBSPJ) |
| DOI | [10.18653/v1/2026.acl-long.1284](https://doi.org/10.18653/v1/2026.acl-long.1284) |
| 本地材料 | [[2026.acl-long.1284.pdf]]；MinerU 全文：metadata/mineru/full.md |

## 一句话摘要

> MemBuilder 用逐会话合成问答给长期对话记忆提供较密集的训练回报，再按各类记忆对下游检索问答的贡献调整梯度。

## 摘要重构

长对话中的事实会随时间变化，普通 RAG 把对话切成相对静态的检索片段，难以表达事实更新和事件之间的关系。MemBuilder 将记忆构建当作可训练的策略：先把对话整理成不同用途的记忆，再用下游问答表现判断这些记忆是否有用。它的两个主要设计分别处理奖励太稀疏的问题，以及同一条总奖励无法说明哪种记忆操作真正帮上忙的问题。

论文先用 Claude 4.5 Sonnet 生成记忆操作示范，帮助 Qwen3-4B 学会输出有效结构；随后用 ADRPO 做强化学习。训练时为各个对话会话预先生成问题，让候选记忆能在每一会话后接受问答评估。作者报告，Qwen3-4B 经 SFT 与 RL 后在 LongMemEval、LoCoMo 和 PerLTQA 上取得较强结果，并能迁移到训练中未用的两种对话基准。

## 研究对象

- **任务**：给定按时间排列的多轮对话会话，在有限上下文下构建外部记忆，并回答之后提出的问题。
- **输入**：新会话、已有记忆、时间信息；记忆构建策略需决定不同记忆类型如何新增、更新、合并或跳过。
- **输出**：结构化记忆操作；答题时从记忆库检索信息并生成答案。
- **核心问题**：长轨迹结束时才给一个 QA 奖励，难以判断此前哪次记忆操作带来收益；四种记忆类型共用同一优势，也忽略了它们的实际用途差别。

## 研究方法

### 方法概述

- **方法类型**：长程对话记忆系统与强化学习训练方法。
- **核心方法**：多维记忆架构 + SFT 冷启动 + ADRPO（Attributed Dense Rewards Policy Optimization）。
- **基座模型**：Qwen3-4B-Instruct-2507。
- **答题与评估模型**：主比较固定 Claude 4.5 Sonnet 作为答题模型；GPT-4.1 用于主设置中的 LLM 判分，RL 奖励计算使用 GPT-4.1-mini。

### 记忆结构与动作

论文把记忆分为四类，每类由同一个 LLM 按专门提示处理：

1. **Core**：用户身份、偏好、关系等持久信息，以固定文本块保存，回答时始终放入上下文。
2. **Episodic**：带日期的事件记录，支持追踪“何时发生了什么”。
3. **Semantic**：用户生活中的实体和事实；跳过模型已掌握的常识，减少冗余。
4. **Procedural**：对话中出现的流程、习惯和操作步骤。

Core 支持 APPEND、REPLACE、REWRITE；Episodic 支持 ADD、UPDATE、MERGE；Semantic 支持 ADD、UPDATE、SKIP；Procedural 支持 ADD、UPDATE。对事件和事实的 UPDATE 会新建带时间戳、指向旧条目的记录，而不是直接覆盖旧值。MERGE 则把相关事件概括成跨时间段的结论，同时保留原始事件作为依据。后三类进入向量库，按语义相似度检索；Core 常驻上下文。

![MemBuilder 图 2：四类记忆的构建与检索](fig/architecture.jpg)

图 2 展示四类记忆在构建阶段分别处理、答题阶段按需检索的结构。图像已复制到论文目录的短路径 fig/architecture.jpg，不依赖 MinerU 的长哈希路径。

### ADRPO 的训练流程

1. **SFT 冷启动**：用 Claude 4.5 Sonnet 生成专家轨迹，训练模型输出合法的多类型记忆操作。该阶段解决小模型早期常见的 JSON 错误、字段缺失和非法动作问题。
2. **按会话构造密集 QA**：每个会话生成 5 个 QA，覆盖单会话信息、多会话整合和时间推理。策略在当前会话后产生四类记忆候选；答题模型从候选记忆中检索并回答，LLM judge 与标准答案比较，平均正确率作为该会话的任务奖励。
3. **格式与长度约束**：格式无效时奖励为零；另外对新增记忆量施加长度惩罚，避免单纯靠堆入更多内容提高召回。
4. **按记忆类型分配梯度权重**：记录 Episodic、Semantic、Procedural 记忆被检索的次数，把检索次数最多的一类视为本批 QA 的主贡献类型，并将其更新权重乘以 α；其余类型权重为 1。Core 总是进入上下文，权重固定为 1。
5. **GRPO 更新**：每个会话采样多个记忆构建 rollout，同会话 rollout 的奖励做组内标准化；奖励信号仍是共享的，但不同记忆类型的策略梯度被不同权重缩放。

简写成机制关系：会话奖励 = QA 正确率 × 格式有效指示 × 长度正则项；类型权重则根据该类型被检索的次数决定。这里的“归因”是检索频率代理，不是严格的因果贡献估计。

![MemBuilder 图 3：ADRPO 训练流程](fig/adrpo.jpg)

图 3 是 ADRPO 流程。SFT 示范、合成问题与 QA 判分共同构成训练管线，类型权重作用在各记忆输出对应的策略梯度上。

## 数据来源与实验设计

- **训练集**：仅使用 LongMemEval。50 段对话用于 SFT，另 50 段用于 RL；每部分约 2,400 个会话。
- **测试集**：LongMemEval 作为训练域评估；LoCoMo 与 PerLTQA 作为域外测试。LoCoMo 是虚构人物之间、带时间事件结构的对话；PerLTQA 包含虚构人物档案、关系和生活事件。
- **合成监督**：SFT 约 9,600 个记忆操作样本；RL 使用 12,000 个会话级 QA 对。RL 共进行 96,000 次 session-rollout 评估。
- **对照方法**：RAG-Session、RAG-Utterance、Mem0、MIRIX、Memory-R1，以及不同记忆构建模型。Memory-R1 的分数取自原论文，且其答题模型不同。
- **主要指标**：下游 QA 准确率；另有记忆操作行为、不同问题类型和训练曲线分析。
- **训练资源**：SFT 为 10 个 epoch；RL 为 5 个 epoch，32 张 H20、约 70 小时。α=4、长度惩罚系数 λ=0.8。

## 主要结果

| 设定 | LoCoMo | LongMemEval | PerLTQA | 说明 |
| --- | ---: | ---: | ---: | --- |
| Qwen3-4B，未经训练 | 68.07 | 56.00 | 76.85 | 基线 |
| + SFT | 81.74 | 84.25 | 91.67 | 学会合法的多类型操作 |
| + RL | 79.31 | 62.75 | 82.19 | 未经 SFT 的 RL 低于 SFT |
| + SFT + RL | **84.23** | **85.75** | **93.14** | 论文主结果 |

主表把答题模型统一为 Claude 4.5 Sonnet，以减少答题能力对记忆质量比较的干扰。另在 Qwen3-4B 自身答题时，论文报告 LoCoMo 为 82.00%，高于 Memory-R1 的 62.74%；但 Memory-R1 的结果来自原文且使用不同答题模型，比较条件并不完全相同。

| 消融 | 结果 | 解释 |
| --- | --- | --- |
| 梯度权重 α=1 → α=4 | LoCoMo 82.82% → 84.04% | 该消融使用缩小训练集；α 过大则因类型间梯度失衡而退化 |
| 奖励密度降至每 8 个会话奖励 1 次 | 80.92%，低于 SFT 的 81.74% | 更稀疏的奖励在该消融设定下不如只做 SFT |
| 按问题类型拆分 | MultiHop 77.88%，Temporal 71.71% | 相对 Memory-R1 分别高 24.87 和 20.16 个百分点 |

![MemBuilder 表 1：主要实验结果](fig/results.jpg)

图为论文主结果表。数值来自正文 Table 1；比较不同数据集时应保留各自数据构造和评价口径。

## 研究结论

- **主要发现 1**：SFT 与 RL 作用互补；SFT 先建立可用的结构化操作能力，随后 RL 才能有效对齐下游 QA。RL 单独训练低于 SFT。
- **原文依据 1**：“RL without SFT (79.31%) underperforms SFT alone.” [PDF 第 7 页](zotero://open-pdf/library/items/2VKZBSPJ?page=7)
- **主要发现 2**：用逐会话 QA 奖励的 MemBuilder 在三项基准上均取得主表最高分，且两项域外测试优于训练域。
- **原文依据 2**：“We train exclusively on the LongMemEval subset.” [PDF 第 6 页](zotero://open-pdf/library/items/2VKZBSPJ?page=6)
- **主要发现 3**：记忆类型梯度加权有帮助，但 α 过大会造成梯度失衡；作者用 100 个抽样 QA 的人工核验支持检索频率代理，报告其主导类型与实际信息来源在 95% 案例中吻合。
- **原文依据 3**：“the dominant memory type aligning with the actual information source in 95% of cases.” [附录 PDF 第 16 页](zotero://open-pdf/library/items/2VKZBSPJ?page=16)

## 我的判断

- **最有启发的点**：它把“记忆写得好不好”落到下游任务是否能从记忆中答对，而不是只评价摘要流畅度；奖励在会话边界计算，也更容易定位长程记忆构建失败发生在哪一段。
- **方法边界**：奖励虽变密，但在单次会话内部，多个记忆动作仍共用同一个会话 QA 奖励。类型归因也主要依据检索次数，因此不能直接称为逐条记忆的因果信用分配。
- **证据边界**：两项域外结果支持跨数据集迁移，但仍来自三项对话 QA 基准；不能由此推断对开放式环境智能体或持续真实用户交互同样有效。
- **对 Agentic RL 的启发**：若要评价“哪一步操作帮到最终任务”，可以把不同时间尺度拆开：先比较 MemBuilder 的会话级中间目标，再测它是否比只把终局优势广播给整条轨迹更能定位有效动作。检索频率应作为候选归因信号，与反事实移除或打乱对照一起验证。
- **可借鉴部分**：四类记忆职责拆分、带引用的时间更新，以及对无效输出和记忆膨胀的显式惩罚。

## 可追问问题

- 合成 QA 的质量和答案判分器是否会共同偏向某种更容易被检索的记忆表达？
- 检索频率与记忆贡献之间的关系，在多类型记忆共同支持同一答案时如何校准？
- 若将记忆更新从会话级下沉到单条条目，反事实删去某条记忆能否得到更直接的贡献估计？
- 32 张 H20、约 70 小时的训练和外部模型调用成本是否能由开源组件复现？论文的单次训练数据与判分成本需要一并纳入复现预算。
