---
title: "Learning Query-Aware Budget-Tier Routing for Runtime Agent Memory"
aliases:
  - BudgetMem
tags:
  - literature-note
  - reading-note
  - Agentic-RL
created: "2026-10-19"
source: "ICML 2026（arXiv 页面标注 accepted）"
author: "Haozhen Zhang 等"
year: "2026"
theme: "查询到来后，如何为智能体记忆提取的各模块分配计算预算。"
study_area: "长对话记忆和长上下文问答中的运行时记忆提取。"
data_source: "LoCoMo、LongMemEval 和 HotpotQA 的训练、验证、测试问答。"
methodology: "固定五模块记忆流水线，使用 PPO 训练共享路由器逐模块选择三级预算。"
core_variable: "模块预算档位、答案 F1/Judge、按模型 token 价格计算的提取成本。"
key_finding: "在性能优先设置下，三种预算实现均优于所比记忆基线；成本权重可调节质量与开销。"
relevance: "为 Agentic RL 中的记忆工具调用提供逐模块、查询条件化的成本奖励设计。"
zotero_key: "87VSVGK4"
attachment_key: "RCS5MV4B"
doi: "10.48550/arXiv.2602.06025"
venue_short: "ICML"
category: "Agentic RL"
zotero_collections:
  - "3.4 方向：LLM -> 3.4.1 Agentic RL -> Agentic RL"
mineru_full_md: "metadata/mineru/full.md"
status: "analyzed"
---

# Learning Query-Aware Budget-Tier Routing for Runtime Agent Memory

## 基本信息

| 项目 | 内容 |
| --- | --- |
| 方法 | BudgetMem |
| 作者 | Haozhen Zhang、Haodong Yue、Tao Feng 等 |
| 年份、来源 | 2026，ICML；[arXiv 条目](https://arxiv.org/abs/2602.06025)注明已接收，Zotero 原字段尚为空 |
| 论文 | [Zotero 条目](zotero://select/library/items/87VSVGK4) · [PDF](zotero://open-pdf/library/items/RCS5MV4B?page=1) · [原始解析](metadata/mineru/full.md) |
| 代码 | [BudgetMem](https://github.com/ViktorAxelsen/BudgetMem) |

## 一句话摘要

BudgetMem 在查询到来后，从原始历史中提取当前问题需要的记忆，并让 PPO 训练的轻量路由器为每个提取模块选择 LOW/MID/HIGH 档位，以答案质量和提取成本共同决定计算分配。

## 研究对象与问题

离线记忆系统先压缩或结构化整个历史，处理时不知道之后会问什么，可能提前丢掉某个查询所需的细节。运行时提取保留原始历史，却把处理成本放到每次查询。本文研究的是**提取阶段**的计算分配，而非直接优化最终答题模型。[问题设定与式 (1)–(2)，PDF 第 3 页](zotero://open-pdf/library/items/RCS5MV4B?page=3)。

输入是历史 $H$、查询 $q$ 和由历史切分的文本块集合 $\mathcal C$。检索器先取 $\mathcal C_q=\mathcal R(q,\mathcal C)$；提取器生成压缩记忆 $m=f_{\mathrm{mem}}(q,\mathcal C_q)$，固定的答案模型再生成 $\hat y=f_{\mathrm{ans}}(q,m)$。因此，本文的路由决定会改变答案所见的证据，也会改变提取成本。[PDF 第 3 页](zotero://open-pdf/library/items/RCS5MV4B?page=3)。

## 研究方法

### 固定流水线，逐模块选档

运行时流水线依次为：过滤检索块 → 并行提取实体关系、时间线索、主题线索 → 汇总成记忆。过滤输出 $\tilde{\mathcal C}_q$，并行模块输出 $e,t,p$，最后 $m=\mathcal M_{\mathrm{sum}}(q,e,t,p)$。每个模块都遵守同一输入输出接口，各有 LOW/MID/HIGH 档位；结构不随预算变化。[式 (3)–(6) 与图 1，PDF 第 4 页](zotero://open-pdf/library/items/RCS5MV4B?page=4)。

![BudgetMem 运行时记忆处理流程](figures/fig-01.jpg)

三个档位有三种实现轴，论文分别实验，而非把三轴同时叠加：

| 变体 | LOW → MID → HIGH | 主要改变 |
| --- | --- | --- |
| IMP（实现） | 规则/轻量 NLP → 小型学习模型 → LLM | 模块内部算法复杂度 |
| REA（推理） | 直接推理 → CoT 式推理 → 多步/反思式推理 | 同一模型的推理行为与 token 用量 |
| CAP（容量） | 小模型 → 中模型 → 大模型 | 模块所用模型规模 |

CAP 的 LLaMA 档位分别为 3B、8B、70B；Qwen 档位分别为 Qwen2.5-7B、QwQ-32B、Qwen3-Next-80B-A3B。模块接口与提示模板在档位间保持一致。[第 4.2 节，PDF 第 5 页；附录 A.5，PDF 第 14–15 页](zotero://open-pdf/library/items/RCS5MV4B?page=14)。

### 路由状态、动作与奖励

一条查询是一段完整的 RL episode。共享 actor–critic 路由器在每个模块调用前观察查询、当前模块输入和模块描述，输出三档动作。三段文本分别由冻结的 all-mpnet-base-v2 编成 768 维向量；查询和输入合并投影为 256 维，模块描述另投影为 256 维，拼成 512 维路由状态。路由器和投影层接受训练。[第 4.3 节与附录 A.3，PDF 第 5、12–13 页](zotero://open-pdf/library/items/RCS5MV4B?page=12)。

论文的标量奖励是

$$
r=r_{\mathrm{task}}+\lambda\alpha r_{\mathrm{cost}},\qquad
c_{\mathrm{raw}}=\sum_k c(\mathcal M_k,a_k).
$$

$r_{\mathrm{task}}\in[0,1]$ 来自答案 F1 或 LLM Judge；LLM 档位的成本按输入、输出 token 及对应价格计算，非 LLM 档位成本相对视为可忽略。这里 $r_{\mathrm{cost}}$ 是**低成本得高分**的奖励，故与任务奖励相加；$\lambda=0$ 是性能优先，增大 $\lambda$ 会提高节省成本的重要性。论文使用滑动窗口中 $\sqrt{c_{\mathrm{raw}}}$ 的第 5/95 百分位做归一化，并用 $\alpha=\mathrm{std}(r_{\mathrm{task}})/(\mathrm{std}(r_{\mathrm{cost}})+\epsilon)$ 对齐两项波动幅度。[式 (7)–(10)，PDF 第 5 页](zotero://open-pdf/library/items/RCS5MV4B?page=5)。

训练采用 PPO，以整个多模块动作序列的联合对数概率计算策略比率。默认 Adam 学习率 $3\times10^{-4}$、batch 32、最多 600 步、每次更新 4 个 PPO epoch；这些是**路由器**训练参数，不表示对基础 LLM 做 RL 微调。[附录 A.4，PDF 第 13 页](zotero://open-pdf/library/items/RCS5MV4B?page=13)。

## 数据来源与实验设计

| 数据集 | 任务与平均原始上下文 | 训练/验证/测试查询数 |
| --- | --- | --- |
| LoCoMo | 长对话记忆，18.0K token | 1,236 / 446 / 304 |
| LongMemEval | 长期记忆问答，122.1K token | 282 / 94 / 94 |
| HotpotQA | 将证据与干扰文档拼接的多跳问答，26.0K token | 5,250 / 1,750 / 128 |

数字取自[附录表 4，PDF 第 12 页](zotero://open-pdf/library/items/RCS5MV4B?page=12)。作者在 LoCoMo 中排除第 5 类对抗样例。[附录 B，PDF 第 16 页](zotero://open-pdf/library/items/RCS5MV4B?page=16)。

默认用 Contriever 检索；LoCoMo/LongMemEval 切块大小 256，HotpotQA 为 1024，送入记忆流水线的 top-K 均为 5。基础 LLM 分别为 LLaMA-3.3-70B-Instruct 与 Qwen3-Next-80B-A3B-Instruct；路由器在 LLaMA 背骨上训练，Qwen 结果是直接迁移测试。评价报告答案 F1、由 openai/gpt-oss-120b 评判的 Judge，以及按模块 API token 价格折算的提取成本。作者称 BudgetMem 实验一般用 3 个随机种子取平均。[第 5 节、附录 A.2，PDF 第 5–6、12 页](zotero://open-pdf/library/items/RCS5MV4B?page=12)。

比较基线是 ReadAgent、MemoryBank、A-MEM、LangMem、Mem0、MemoryOS、LightMem。需要注意：表 1 的 Cost 是作者所用服务定价下的提取成本，跨模型或服务价格变化时不等于稳定的计算量；主表也没有给出每个数字的方差。[表 1，PDF 第 6 页](zotero://open-pdf/library/items/RCS5MV4B?page=6)。

## 实验结果

### 性能优先：$\lambda=0$

| 设置 | 对照 | BudgetMem | 解释 |
| --- | --- | --- | --- |
| LLaMA / LongMemEval | LightMem Judge 48.51，成本 5.28 | CAP Judge 60.50，成本 0.80 | Judge 高 11.99 点；在该表条件下成本也低 |
| LLaMA / LoCoMo | LightMem F1 33.88，Judge 40.76 | CAP F1 43.05，Judge 54.62 | 问答指标均上升，但 CAP 成本 2.40，高于 LightMem 的 1.50 |
| Qwen / HotpotQA | LightMem Judge 55.42，成本 8.56 | CAP Judge 72.08，成本 0.22；REA Judge 70.83，成本 0.17 | 高分与低提取成本同时出现 |

这些数值均来自[表 1，PDF 第 6 页](zotero://open-pdf/library/items/RCS5MV4B?page=6)。不能据此断言所有数据集上同时更准、更便宜：例如 LLaMA/LoCoMo 的 CAP 成本上升。Qwen 测试也体现了路由器跨基础模型迁移，但表内并未隔离模型更换和档位定义更换的影响。

### 成本曲线和消融

图 2 在 LoCoMo 上改变 $\lambda$：IMP 和 CAP 覆盖较宽的成本范围，IMP 在中等预算下较快改善 Judge，CAP 在高预算端达到更高质量；REA 的成本更集中，适合在较窄区间微调质量。这是图中的经验趋势，非三个策略在所有预算下的固定排序。[第 6.2 节与图 2，PDF 第 7 页](zotero://open-pdf/library/items/RCS5MV4B?page=7)。

![BudgetMem 在不同预算下的成本与质量](figures/fig-02.jpg)

去掉奖励尺度对齐后，在 CAP、LoCoMo、$\lambda=0.3$ 的消融中，路由器倾向多数模块选 LOW，Judge 降至图中最低区间；保留对齐后档位使用更有层次。图 3 主要给曲线和档位分布，正文未提供可直接引用的精确 Judge 降幅。[第 6.3 节与图 3，PDF 第 8 页](zotero://open-pdf/library/items/RCS5MV4B?page=8)。

![BudgetMem 奖励尺度对齐消融的成本曲线](figures/fig-03.jpg)

上图是成本；对应的 Judge 曲线如下，两幅共同构成原文图 3。

![BudgetMem 奖励尺度对齐消融的 Judge 评分曲线](figures/fig-04.jpg)

作者还发现：随着 $\lambda$ 提高，LongMemEval 上 CAP 的各模块更多选择 LOW；检索块数从少到多会增加成本，但质量并非单调上升，在其 LoCoMo 设置中 5 块是较好的平衡点。后者说明预算路由之前的检索召回和噪声仍会约束最终质量。[第 6.4 节，PDF 第 8 页](zotero://open-pdf/library/items/RCS5MV4B?page=8)。

## 研究结论与我的判断

BudgetMem 把“是否检索记忆”细化为“每个记忆处理模块该花多少计算”。方法亮点是接口固定、决策逐模块发生，既能在不改答案模型的条件下训练策略，也便于观察每个模块的档位比例。证据支持其在本文三个基准和指定模型/价格体系下形成可调质量—成本曲线；对真实长期在线智能体的持续更新效果，还需额外验证。[图 1–4 与结论，PDF 第 4–9 页](zotero://open-pdf/library/items/RCS5MV4B?page=9)。

对 Agentic RL 研究，最可操作的借鉴是把记忆调用视为一串离散决策：状态包含当前任务、已有证据和工具身份；动作选择模块档位；终局奖励同时记录答题质量与实际 token 成本。实验时应分别报告检索失败、提取失败和答案生成失败，避免把上游召回问题误判为路由策略问题。可以先用固定 top-K 与固定答案模型验证路由本身，再考察检索规模和路由的联合控制。这是基于论文设计提出的后续实验建议，并非作者已经证明的结果。

## 局限与可追问问题

- 本文在查询时处理原始历史，但先经过检索 top-K；被检索器漏掉的证据，后续预算无法补回。作者的检索规模敏感性实验已经显示 5 块之外可能引入噪声。[PDF 第 8 页](zotero://open-pdf/library/items/RCS5MV4B?page=8)。
- 主表的成本主要是 API 金额；作者另用受控本地部署报告延迟，但延迟与价格不是同一个目标。跨服务、跨时间的价格变化会改变策略偏好。[PDF 第 6、9 页](zotero://open-pdf/library/items/RCS5MV4B?page=9)。
- LoCoMo 排除了对抗类别；HotpotQA 使用重组的长上下文测试集，而非原始短上下文任务全量结果。外推到对抗记忆或开放式工具使用仍需实验。[PDF 第 12、16 页](zotero://open-pdf/library/items/RCS5MV4B?page=16)。
- 还需检验：如果给路由状态加入当前检索可信度、历史记忆新鲜度和真实延迟，策略能否在分布变化下保持成本与质量的平衡？
