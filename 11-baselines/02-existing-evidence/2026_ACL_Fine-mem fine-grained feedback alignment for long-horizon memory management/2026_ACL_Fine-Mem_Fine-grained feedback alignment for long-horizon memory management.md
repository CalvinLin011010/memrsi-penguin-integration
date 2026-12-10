---
title: "Fine-Mem: Fine-Grained Feedback Alignment for Long-Horizon Memory Management"
aliases:
  - "Fine-Mem"
  - "Fine-Mem 精读"
tags:
  - literature-note
  - reading-note
  - agentic-rl
  - agent-memory
  - credit-assignment
  - reinforcement-learning
created: "2026-09-20"
updated: "2026-09-20"
source: "ACL 2026"
venue_short: "ACL"
author: "Weitao Ma; Xiaocheng Feng; Lei Huang; Xiachong Feng; Zhanyu Ma; Jun Xu; Jiuchong Gao; Jinghua Hao; Renqing He; Bing Qin"
year: "2026"
theme: "用细粒度奖励训练长程记忆管理策略"
study_area: "长程文本流中的外部记忆构建与问答"
data_source: "Memalpha 训练与验证集、MemoryAgentBench 及 30215 个块级问答"
methodology: "CSR 局部过程奖励、EARA 证据归因与 GRPO 联合优化"
core_variable: "块级保真度、证据贡献、全局问答得分、格式合法性与压缩率"
key_finding: "细粒度反馈将 Memalpha 和 MAB 平均分分别提高到 0.663 和 0.664"
relevance: "为长程 Agent 的步骤奖励与检索证据归因提供可复用设计"
quality_score: "8.2/10"
zotero_key: "EWE8W2TA"
attachment_key: "KRTWXYQJ"
doi: "10.18653/v1/2026.acl-long.900"
anthology_id: "2026.acl-long.900"
category: "Agentic RL"
zotero_collections:
  - "3.4 方向：LLM -> 3.4.1 Agentic RL -> Agentic RL"
mineru_full_md: "metadata/mineru/full.md"
local_attachment: "Ma 等 - 2026 - Fine-mem fine-grained feedback alignment for long-horizon memory management.pdf"
pdf_sha256: "03DC79A7032DBF588019193545DF67AB56D60B49F3E9307040779B28D234A05F"
mineru_full_md_sha256: "55B1D158CAC94B3EE750694D4D0F5D2AF72E8AA6E5DC622362FE696E989F5975"
status: "analyzed"
---

# Fine-Mem: Fine-Grained Feedback Alignment for Long-Horizon Memory Management

## 基本信息

| 项目 | 内容 |
| --- | --- |
| 作者 | Weitao Ma, Xiaocheng Feng, Lei Huang, Xiachong Feng, Zhanyu Ma, Jun Xu, Jiuchong Gao, Jinghua Hao, Renqing He, Bing Qin |
| 机构 | Harbin Institute of Technology、Meituan、Peng Cheng Laboratory、The University of Hong Kong |
| 发表 | ACL 2026 Long Papers，2026 年 7 月，pp. 19666-19684 |
| 研究主题 | 用强化学习训练专用 Memory Manager，在长信息流中执行外部记忆增删改 |
| 官方链接 | [ACL Anthology](https://aclanthology.org/2026.acl-long.900/) / [DOI](https://doi.org/10.18653/v1/2026.acl-long.900) / [官方 PDF](https://aclanthology.org/2026.acl-long.900.pdf) |
| 本地材料 | [Zotero 条目](zotero://select/library/items/EWE8W2TA) / [Zotero PDF](zotero://open-pdf/library/items/KRTWXYQJ?page=0) / [[Ma 等 - 2026 - Fine-mem fine-grained feedback alignment for long-horizon memory management.pdf|本地 PDF]] / [[metadata/mineru/full|MinerU 全文]] |

> [!note] 身份核验
> PDF、ACL Anthology 与 Crossref 均列出上述 10 位作者。Zotero 当前 creator 字段另外混入 4 位 ACL 卷编辑；本笔记以论文 PDF 和 ACL 官方记录为准，没有修改 Zotero 库本体。用户给出的 `32EG9J4J` MinerU 压缩包与同步后的 `metadata/mineru/full.md` SHA256 完全一致。

## 一句话摘要

> Fine-Mem 沿用已有记忆结构，重点改进训练信号：CSR 通过块级即时问答提供局部反馈，EARA 再把最终任务奖励分配给相关记忆步骤，manager 由此学习 INSERT、UPDATE、DELETE、SKIP 四类操作。

## 研究问题

长程 Agent 会连续接收信息块 $c_1,c_2,\ldots,c_T$。Memory Manager 每读到一块信息，都要决定新增记忆、修改旧记忆、删除过时记忆，还是忽略当前信息。难点在于如何为这些操作提供有效的训练信号：

1. **奖励稀疏**：如果只在所有信息处理完、最终问题回答后给一次奖励，中间大量记忆操作没有即时反馈。
2. **归因困难**：即使最终答对，也不知道是第几步的 INSERT 或 UPDATE 起了作用；把同一终局奖励平均发给所有步骤，会奖励很多无关动作。
3. **保真与压缩冲突**：逐块完整保存会造成记忆线性膨胀；过度压缩又会丢掉后续问答需要的细节。

![Fine-Mem 图 1：记忆管理方法对比](./fig/fig1-paradigms.jpg)

> 图 1 对比了两条路线。workflow-based 系统依赖强模型和手工流程，成本较高，也不易扩展；training-based 系统训练小型专用 manager，但受到稀疏奖励和长程信用分配的限制。Fine-Mem 处理的是后一类系统的训练问题。[PDF 第 1 页](zotero://open-pdf/library/items/KRTWXYQJ?page=0)

## 输入、状态、动作与输出

### 输入

- 连续历史信息块：$\mathcal{C}=\{c_1,c_2,\ldots,c_T\}$。一个 chunk 是 manager 的处理单位，不等同于标准 RAG 中的检索切块。
- 上一步记忆状态：$\mathcal{M}_{t-1}$。
- 训练时的局部 QA、全局 QA 和检索证据；推理时不再需要构造奖励。

### 状态与动作

- 单层记忆中的每个 item 表示为 $m_i=\{id_i,content_i,s_i\}$，其中 $s_i$ 记录该记忆产生或更新的步骤。
- 动作空间只有四类：`INSERT`、`UPDATE`、`DELETE`、`SKIP`。前三类用 JSON function-call schema 输出，`SKIP` 返回 `done`。

### 输出

- 每一步输出操作集合 $P_t$，经状态转移得到新记忆 $\mathcal{M}_t$。
- 所有 chunk 处理完后，Reasoning Agent 针对查询 $q_j$ 从最终记忆 $\mathcal{M}_T$ 检索子集 $M_j$，再生成答案 $a_j$。

$$
P_t \sim \pi_\theta(\cdot\mid c_t,\mathcal{M}_{t-1}),\qquad
\mathcal{M}_t=\mathcal{T}(\mathcal{M}_{t-1},P_t).
$$

$$
M_j=\operatorname{Retrieve}(q_j,\mathcal{M}_T),\qquad
a_j\sim\pi_{\mathrm{reason}}(\cdot\mid q_j,M_j).
$$

manager 把长历史整理成可维护的外部记忆库，reasoner 只在回答问题时读取相关记忆。训练期间只更新 manager，reasoner 保持固定。作者采用单层记忆，以免 manager 还要学习记忆层级的选择。因此，Fine-Mem 的改动集中在奖励和训练方法，而非记忆结构。[PDF 第 2 页](zotero://open-pdf/library/items/KRTWXYQJ?page=1)

## 方法总览

![Fine-Mem 图 2：训练框架](./fig/fig2-framework.jpg)

> 图 2 左侧是 manager 按 chunk 更新记忆并接受全局/局部奖励的训练框架；右上是 CSR，用当前 chunk 生成的问答检查本步记忆是否保留了信息；右下是 EARA，用最终回答实际检索到的 memory item 反查其来源步骤，再分配终局奖励。[PDF 第 3 页](zotero://open-pdf/library/items/KRTWXYQJ?page=2)

训练流程分为四步：

1. 用 manager 依次处理信息块，产生记忆操作与状态轨迹。
2. 用本 chunk 的局部 QA 立即检测本步记忆保真度，得到 CSR。
3. 在最终全局 QA 中记录被检索的 memory item，把答题得分沿 item 的来源步骤回传，得到 EARA。
4. 加上格式合法性与压缩效率奖励，使用 GRPO 更新 manager。

## 核心机制 1：Chunk-level Step Reward（CSR）

### 为什么需要它

只看最终答案时，一条包含上百个 chunk 的轨迹可能只有一个终局分数。CSR 把每个 chunk 转成少量可自动判定的事实问答，直接检查更新后的 $\mathcal{M}_t$ 是否仍能回答当前信息中的关键事实。

### 数据构造流程

1. GPT-4o-mini 从每个 chunk 生成简短、偏事实型的 QA，并允许问题措辞改写。
2. Qwen3-32B 只能使用原 chunk 回答这些问题；答不出的 QA 被删除。
3. 与历史问题去重后，每个 chunk 最多保留 5 个 QA。
4. 该流程离线执行一次，不进入在线推理；论文报告约 30K chunks 用时 6 小时、API 成本约 20 美元。

第 $t$ 步的 CSR 为：

$$
r_{\mathrm{chunk}}^{(t)}=
\frac{1}{K}\sum_{j=1}^{K}
\mathbb{I}\!\left[
\pi_{\mathrm{reason}}(\cdot\mid\mathcal{M}_t,q_j^{(t)}),
y_j^{(t)}
\right].
$$

- $K$：当前 chunk 的局部 QA 数，默认上限为 5。
- $\mathbb{I}[\cdot]$：答案按对应任务指标判定正确时为 1，否则为 0。
- CSR 约束 manager 不要过早丢掉实体、日期、关系等可能有用的信息。
- 局部可答并不等于具备跨 chunk 的长期价值，因此仍需 EARA 和全局 QA 补充长期信号。
- 原文依据：[PDF 第 3 页](zotero://open-pdf/library/items/KRTWXYQJ?page=2)；[附录 B.1，第 11 页](zotero://open-pdf/library/items/KRTWXYQJ?page=10)

## 核心机制 2：Evidence-Anchored Reward Attribution（EARA）

### 直观例子

假设第 2 步把“用户搬到上海”写入记忆；最终问题是“用户现在住哪里？”。Reasoning Agent 检索到这条 item 并答对，EARA 就把更多终局奖励分给产生该 item 的第 2 步，而不是平均奖励所有步骤。它用“被下游实际检索”作为长期效用的可观测代理。

### 归因公式

对第 $j$ 个全局问题，得分为 $s_j\in[0,1]$，检索集合为 $M_j$。$\phi(m)$ 表示 memory item $m$ 来自哪个操作步骤。步骤 $t$ 的归一化证据贡献（NEC）为：

$$
N_t=
\sum_{j=1}^{n}
\sum_{\substack{m\in M_j\\\phi(m)=t}}
\frac{s_j}{|M_j|\,n}.
$$

然后将均匀奖励和证据奖励混合：

$$
r_{\mathrm{EARA}}^{(t)}=
(1-\beta)\frac{r_{\mathrm{global}}}{T}+\beta N_t,
\qquad \beta\in[0,1].
$$

- 均匀项给所有参与步骤一个基础信用，避免只有少量被检索步骤有梯度。
- 证据项把更多奖励给实际支撑正确回答的记忆来源步骤。
- 作者证明 $\sum_t N_t=r_{\mathrm{global}}$，因此 $\sum_t r_{\mathrm{EARA}}^{(t)}=r_{\mathrm{global}}$：EARA 只重新分配总奖励，不改变总量。
- 这里证明的是奖励总量守恒，并不能证明被检索的 item 对答案具有因果贡献。检索集合可能包含干扰项，也可能漏掉必要但未被显式检索的证据。
- 原文依据：[PDF 第 4 页](zotero://open-pdf/library/items/KRTWXYQJ?page=3)；[附录 B.2，第 11-12 页](zotero://open-pdf/library/items/KRTWXYQJ?page=10)

## 核心机制 3：混合奖励与 GRPO

Fine-Mem 的单步总奖励为：

$$
r_t=
r_{\mathrm{EARA}}^{(t)}+
r_{\mathrm{fmt}}^{(t)}+
w_1r_{\mathrm{chunk}}^{(t)}+
w_2r_{\mathrm{comp}}.
$$

其中压缩奖励定义为：

$$
r_{\mathrm{comp}}=
1-\frac{L(\mathcal{M}_T)}{\sum_{t=1}^{T}L(c_t)}.
$$

| 奖励项                  | 约束什么                             | 可能的副作用              |
| -------------------- | -------------------------------- | ------------------- |
| $r_{\mathrm{EARA}}$  | 长期问答中实际被检索的记忆步骤                  | 把检索行为误当成因果贡献        |
| $r_{\mathrm{chunk}}$ | 当前 chunk 的关键信息是否被保留              | 鼓励保存易考察的局部事实，导致记忆变长 |
| $r_{\mathrm{fmt}}$   | INSERT/UPDATE/DELETE/SKIP 输出是否合法 | 只保证接口正确，不保证语义正确     |
| $r_{\mathrm{comp}}$  | 最终记忆相对输入流是否足够短                   | 权重过高会删除关键证据         |

作者用 GRPO 在每一步采样一组操作，根据组内奖励均值和标准差计算优势。主实验设置 $w_1=0.5$、$w_2=0.05$、$\beta=0.5$。这四个奖励里，格式奖励与压缩奖励来自 Mem-$\alpha$ 思路；Fine-Mem 的新增部分是 CSR 和 EARA。

## 数据与实验设置

### 训练数据

![Fine-Mem 表 7：训练数据](./fig/tab7-train-data.jpg)

训练集沿用 Mem-$\alpha$ 的多任务混合，并增加 CSR 的 chunk-level QA：

| 能力 | 数据集 | 训练实例 | ChunkQA |
| --- | --- | ---: | ---: |
| Accurate Retrieval | SQuAD、HotpotQA、PerLTQA、LME-Train | 277 | 16,800 |
| Test-Time Learning | NLU、TREC-Coarse、PubMed-RCT | 190 | 9,500 |
| Long-Range Understanding | BookSum | 100 | 3,915 |
| **合计** | 8 个子集 | **567** | **30,215** |

### 评测数据与指标

- **ID**：Memalpha validation，468 个实例、7 个子集；训练用的 LME-Train 被排除。
- **OOD**：MemoryAgentBench，112 个实例、9 个数据集，chunk 数和单 chunk token 明显更长。
- **三类能力**：Accurate Retrieval（AR）、Test-Time Learning（TTL）、Long-Range Understanding（LRU）。
- **五类指标**：Substring Exact Match、Exact Match、Source-based、Qwen3-32B LLM-as-Judge、Keyword Hit。

![Fine-Mem 表 8：评测数据](./fig/tab8-eval-data.jpg)

> 表 8 有一个需要注意的统计问题：MAB 中若干 OOD 分类子集只有 1 个 instance，RULER-QA1/2 合计只有 2 个 instance，只是每个 instance 内含很多 query。因此，表中平均分不能视为大量独立样本上的稳定均值，论文也没有给出多次运行的标准差。[PDF 第 16 页](zotero://open-pdf/library/items/KRTWXYQJ?page=15)

### 对比基线

1. **不构建记忆**：Long-Context、BM25 RAG-Top2。
2. **工作流式记忆**：A-Mem、LightMem。
3. **训练式记忆 Agent**：MemAgent、MEM1、Mem-$\alpha$。

Memory-R1 因代码和数据未公开而未进入主表。作者用“只有全局 QA outcome reward”的 OR-Based 消融近似检验其奖励设定，但这不能替代与 Memory-R1 系统本身的直接比较。

### 主实现设置

| 模块 | 设置 |
| --- | --- |
| Memory Manager | Qwen3-4B，单层外部记忆 |
| Reasoning Agent | Qwen3-32B long-context，vLLM，non-thinking，temperature 0.1 |
| 检索 | BM25 |
| 训练框架 | 修改版 VERL + GRPO |
| 学习率 / batch / rollouts | $1\times10^{-6}$ / 32 / 8 |
| 训练轮数 | 2 epochs，使用最终 checkpoint |
| 奖励权重 | $w_1=0.5$，$w_2=0.05$，$\beta=0.5$ |
| 全局奖励加速 | 每个实例随机抽取 20% Global QA 计算奖励 |

## 主结果

### Memalpha（ID）

![Fine-Mem 表 1：Memalpha 结果](./fig/tab1-memalpha.jpg)

| 方法 | 平均分 | 平均记忆长度 |
| --- | ---: | ---: |
| Long-Context | 0.588 | 10.8K |
| A-Mem | 0.545 | 11.5K |
| Mem-$\alpha$ | 0.619 | 7.90K |
| **Fine-Mem** | **0.663** | 10.2K |

- Fine-Mem 相对最强基线 Mem-$\alpha$ **绝对提高 0.044**；论文称为 4.4% improvement。
- 7 个子任务上 Fine-Mem 均为最佳，但代价是平均记忆从 7.90K 增至 10.2K，约增加 29%。
- 因此结论应写成“以更长但仍远小于总输入的记忆换取更高准确率”，不能写成“同时比 Mem-$\alpha$ 更短”。
- **原文依据**：[PDF 第 5 页](zotero://open-pdf/library/items/KRTWXYQJ?page=4)

### MemoryAgentBench（OOD）

![Fine-Mem 表 2：MemoryAgentBench 结果](./fig/tab2-mab.jpg)

| 方法 | 平均分 | 平均记忆长度 |
| --- | ---: | ---: |
| Long-Context | 0.480 | 33K |
| RAG-Top2 | 0.532 | 209K |
| Mem-$\alpha$ | 0.592 | 129K |
| **Fine-Mem** | **0.664** | 148K |

- Fine-Mem 相对 Mem-$\alpha$ **绝对提高 0.072**；论文称为 7.2% improvement。
- Fine-Mem 在 Single-Doc、Multi-Doc、NLU、TREC-Fine、Clinic、Banking77 和 InfBench 上最佳；TREC-Coarse 为 0.690，低于 Mem-$\alpha$ 的 0.710；LME(S) 为 0.550，低于 RAG-Top2 的 0.581。
- 平均记忆长度同时从 129K 增至 148K，约增加 15%。因此，OOD 得分的提升更可能来自保留了更多有用信息，而不是更强的压缩。
- **原文依据**：[PDF 第 6 页](zotero://open-pdf/library/items/KRTWXYQJ?page=5)

## 消融与超参数

### CSR 与 EARA 的互补性

![Fine-Mem 表 3：CSR 与 EARA 消融](./fig/tab3-ablation.jpg)

| 变体 | 平均性能 | 平均记忆长度 | 说明 |
| --- | ---: | ---: | --- |
| OR-Based | 0.627 | 92.4K | 只有终局结果奖励，局部反馈稀疏 |
| + CSR | 0.639 | 86.2K | 性能上升，说明局部 QA 提供了有效过程监督 |
| + EARA | 0.622 | **60.7K** | 记忆最短，但单独使用仍受全局信号稀疏影响 |
| CSR + EARA | **0.663** | 79.1K | 性能最高，长度介于两者之间 |

两个模块的优化偏好不同：CSR 更重视信息保真，EARA 更偏向保留下游实际使用的证据。联合使用后，性能与记忆长度介于各自单独使用时的结果之间。

### 权重敏感性

- $w_1$ 从 0.5 提高到 1.0 会使平均性能从 0.546 降至 0.497，平均长度从 79.1K 增至 83.7K：局部保真奖励太强会鼓励过度记忆。
- $w_2$ 从 0.05 提高到 0.10 或 0.20 并没有稳定缩短 OOD 记忆，反而使 MAB 长度从 148K 增到 165K/151K，说明强压缩奖励可能破坏策略并产生补偿性行为。

![Fine-Mem 图 3：奖励系数 β 的影响](./fig/fig3-beta.jpg)

- $\beta=0.5$ 时 ID 与 OOD 都达到峰值。$\beta$ 太高会把奖励集中到少数检索步骤，再次造成监督稀疏；太低则接近均匀分配，失去精确归因。
- EARA 的证据权重并非越高越好；保留一定的均匀基础信用有助于避免监督再次变得稀疏。
- **原文依据**：[PDF 第 7 页](zotero://open-pdf/library/items/KRTWXYQJ?page=6)

## 跨模型泛化

![Fine-Mem 表 6：不同基座模型的结果](./fig/tab6-backbones.jpg)

| Manager backbone | Base 平均分 | Fine-Mem 平均分 | 绝对增益 | Base / Fine-Mem 长度 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-4B | 0.601 | 0.663 | +0.062 | 61.4K / 79.1K |
| Qwen3-1.7B | 0.491 | 0.625 | +0.134 | 42.5K / 73.7K |
| Llama3.2-3B | 0.637 | 0.653 | +0.016 | 69.6K / 82.1K |

- 三种 backbone 都有正增益，说明奖励框架不是只对 Qwen3-4B 有效。
- 增益幅度差异很大：1.7B 模型提升最大，Llama3.2-3B 只有 +0.016；“跨模型通用”成立，但“同等有效”不成立。
- 三个 backbone 使用 Fine-Mem 后记忆都更长，说明它学到的是任务导向的保留策略，而不是单纯压缩记忆。
- 作者还更换 Qwen3-32B 与 GPT-4o-mini reasoning model，Fine-Mem 均优于未训练 manager，表明 manager 与 reasoner 具有一定解耦性。[PDF 第 8 页](zotero://open-pdf/library/items/KRTWXYQJ?page=7)

## 方法贡献与已有组件

### 方法贡献

1. **CSR**：把每个信息块转成经 verifier 筛选的局部 QA，将记忆保真变成可自动判定的步骤奖励。
2. **EARA**：利用“最终回答检索了哪些 memory item”建立 item 到写入步骤的映射，再把终局奖励守恒地分回步骤。
3. **互补的奖励组合**：局部密集奖励缓解训练信号不足，全局证据归因则限制模型机械保存局部事实。

### 沿用的组件

- INSERT/UPDATE/DELETE/SKIP 操作空间沿用 Mem-$\alpha$、Memory-R1 等路线。
- GRPO、格式奖励、压缩奖励和 VERL 训练框架都来自既有方法。
- BM25 检索、固定 Reasoning Agent、单层外部记忆是工程选择，不是新的记忆理论。
- 因此，Fine-Mem 更适合被归为面向外部记忆操作的 reward design / credit assignment 方法，而不是一种完整的新型记忆系统。

## 局限与风险

### 作者列出的局限

1. **检索能力弱**：只用 BM25，难以捕获深层语义关系；dense retrieval 或 graph retrieval 可能改变 EARA 的归因质量。
2. **仅文本模态**：没有验证图像、音频或多模态记忆。
3. **只训练 manager**：Reasoning Agent 固定，无法实现 manager 与 reasoner 共同进化。

### 需要额外注意的问题

1. **EARA 是证据相关性归因，不是严格因果归因**。同一检索集合内所有 item 平分单题得分，无法区分必要证据、冗余证据和干扰项。
2. **评价的独立样本数偏小**。MAB 部分子集只有 1-2 个 instance；每个 instance 虽有很多 query，但共享同一长历史，不能当作完全独立样本。
3. **缺少方差与显著性**。主表和消融只给单点结果，没有多随机种子均值、标准差或置信区间。
4. **性能与记忆长度并非双赢**。相对 Mem-$\alpha$，Fine-Mem 在 ID 和 OOD 上都更长；论文的优势是更高任务分数，而非更强绝对压缩。
5. **CSR 可能偏向事实记忆**。QA 由 GPT-4o-mini 生成、Qwen3-32B 验证，且偏好实体和日期等短答案，可能弱化抽象、冲突消解和叙事级理解。
6. **基线并非完全同构**。不同系统使用不同模型规模、记忆结构与输入适配；作者还修改 A-Mem embedding，并排除未开源的 Memory-R1，主表只能证明在本文统一实现下优于所选基线。
7. **20% Global QA 抽样的证据不充分**。附录声称与全量奖励表现相当，但正文没有给出完整对照表，随机抽样的训练方差需要复现确认。
8. **成本报告不完整**。论文给出 CSR 数据构造的时间和 API 费，但没有完整报告 RL 训练 GPU 成本、在线检索延迟和端到端部署吞吐。

## 与 Agentic RL 的关系

Fine-Mem 的奖励设计也适用于长程 Agent 的步骤信用分配：

- 把每个局部 observation 转成可验证的小任务，提供密集过程奖励。
- 从最终成功轨迹中找出下游实际使用的中间产物，例如被引用的网页证据、被执行的计划节点或被复用的技能，再把奖励回传到产生它们的步骤。
- 保留一部分均匀信用，避免所有奖励只落到最后几个显式证据步骤。

后续可以把 EARA 的“是否被检索”替换为更可信的贡献估计，例如 leave-one-evidence-out、反事实删除、Shapley 近似或基于依赖图的 reward propagation。这样才能区分“检索到了”与“缺少它就无法答对”。

## 复现清单

### 最小复现

- [ ] 构造与 Mem-$\alpha$ 一致的单层记忆和四类操作 schema。
- [ ] 复现 567 个训练实例与 30,215 个经验证 ChunkQA。
- [ ] 固定 Qwen3-32B reasoner、BM25 retriever 和 Qwen3-4B manager。
- [ ] 对每个操作步骤记录 memory item 的来源 step，保证 EARA 可追踪。
- [ ] 使用 $w_1=0.5$、$w_2=0.05$、$\beta=0.5$，GRPO rollouts=8，训练 2 epochs。
- [ ] 分开报告 AR、TTL、LRU、平均分和 memory length，避免只看单一平均分。

### 需要额外补做的验证

- [ ] 至少 3-5 个随机种子，报告均值与标准差。
- [ ] 用全量 Global QA 对比随机 20% 抽样，检查训练方差与成本。
- [ ] 用 dense retriever 替换 BM25，验证 EARA 是否依赖特定检索器。
- [ ] 对检索证据做反事实删除，检验 EARA 是否真的把奖励给必要证据。
- [ ] 报告同等 memory length 或同等 token budget 下的性能，拆开“多记”与“记得更好”。
- [ ] 增加冲突更新、过时信息删除和跨 session 身份变化的细粒度行为评测。

## 研究结论

- CSR 缓解了局部奖励稀疏，EARA 则把终局奖励分配到相关记忆步骤。消融中，OR-Based 平均分为 0.627，CSR+EARA 为 0.663。[PDF 第 6 页](zotero://open-pdf/library/items/KRTWXYQJ?page=5)
- Fine-Mem 在 Memalpha 与 MemoryAgentBench 上分别达到 0.663 和 0.664，较 Mem-$\alpha$ 绝对提升 0.044 和 0.072。[PDF 第 5-6 页](zotero://open-pdf/library/items/KRTWXYQJ?page=4)
- Qwen3-4B、Qwen3-1.7B 和 Llama3.2-3B manager 均获得正增益，但幅度和记忆长度代价不同，绝对增益分别为 +0.062、+0.134、+0.016。[PDF 第 8 页](zotero://open-pdf/library/items/KRTWXYQJ?page=7)
- 在论文的实验设置中，$\beta=0.5$、$w_1=0.5$、$w_2=0.05$ 取得了较好的折中。继续提高局部保真、压缩或证据集中奖励，都可能降低 OOD 表现。[PDF 第 7 页](zotero://open-pdf/library/items/KRTWXYQJ?page=6)

## 我的判断

- **创新性：8.2/10**。两个奖励设计都针对长程 RL 中的稀疏奖励和信用分配问题。EARA 将检索轨迹用于 credit assignment，结构简单，也容易迁移，但“证据即贡献”的假设仍较粗。
- **技术质量：8.0/10**。公式、奖励守恒证明、消融和跨 backbone 结果完整；不过统计不确定性、因果归因和基线同构性仍不够强。
- **实验充分性：7.6/10**。覆盖 ID/OOD、三类能力、七个基线和三种 backbone，但缺少多种子、同 token budget、公平的 Memory-R1 对比和更细的行为诊断。
- **实用性：8.5/10**。CSR 数据只需离线生成，EARA 依赖已有检索日志，工程接入成本相对可控；论文报告 30K chunk 的监督构造仅约 20 美元。
- **总体评价：8.2/10**。论文的方法边界较清楚，实验结果也支持 CSR 与 EARA 的互补性。对 Agentic RL 更有参考价值的是“局部可验证奖励 + 下游证据归因”的组合，而不是 BM25 或单层记忆这些具体实现。

## 可追问问题

1. 检索到但并非必要的 memory item 是否会长期得到错误正奖励？
2. UPDATE 后旧 item 的来源 step 如何追踪；奖励应归给初次 INSERT、最近 UPDATE，还是整条修改链？
3. CSR 偏好的事实型 QA 是否会损害摘要、规则归纳和冲突消解能力？
4. 如果 reasoner 与 retriever 一起训练，EARA 的归因目标是否会发生漂移或被策略利用？
5. 在固定 memory token budget 下，Fine-Mem 是否仍显著优于 Mem-$\alpha$？
6. 对网页搜索、工具使用和代码 Agent，什么才是对应的“被下游实际使用的证据”？

## 交付检查

- 笔记命名遵循 `年份_会议_方法名_论文名.md`，物理论文目录保持 Zotero fetcher 的稳定路径。
- 9 张核心图表已复制到目录内 `fig/` 并使用短文件名；正文使用从 vault 根目录开始的精确 Obsidian 链接，不依赖 MinerU 哈希路径或短名索引。
- Frontmatter 已补齐模板字段与 Zotero/MinerU 溯源字段，状态为 `analyzed`。
- 公式均根据 PDF 与 MinerU 上下文人工整理，未保留乱码或残片；行内与块级公式分隔符均成对闭合。
- Zotero 页码链接使用 0-based page 参数；首个 PDF 页面为 `page=0`。
- 原始 PDF、MinerU 缓存和 Zotero storage 文件均未覆盖或移动。
