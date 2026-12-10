---
title: "OPD-Evolver: Cultivating Holistic Agent Evolver via On-Policy Distillation"
aliases:
  - "OPD-Evolver"
tags:
  - literature-note
  - reading-note
  - Agentic-RL
  - agent-memory
created: "2026-10-09"
updated: "2026-10-09"
source: "arXiv preprint"
venue_short: "arXiv"
author: "Guibin Zhang; Xun Xu; Yanwei Yue; Zikun Su; Wangchunshu Zhou; Xiaobin Hu; Shuicheng Yan"
year: "2026"
theme: "训练智能体持续选择、使用、写入和维护经验"
study_area: "五类智能体基准中的交互任务与跨会话问答"
data_source: "三种交互语料共七千项训练任务"
methodology: "慢快循环与带事后信息的同策略自蒸馏"
core_variable: "任务成功率、记忆归因分数与执行步数"
key_finding: "同骨干下十个主表子项均优于所比较的记忆基线"
relevance: "提供记忆生命周期联合训练及归因误差的研究参照"
zotero_key: "SEU37BAW"
attachment_key: "7Y9ZKREK"
doi: ""
category: "Agentic RL"
zotero_collections: []
mineru_full_md: "metadata/mineru/full.md"
local_attachment: "opd-evolver-2606.17628.pdf"
status: "analyzed"
---

# OPD-Evolver：通过同策略蒸馏训练会管理经验的智能体

## 基本信息

- **论文**：OPD-Evolver: Cultivating Holistic Agent Evolver via On-Policy Distillation，2026 年 arXiv 预印本。
- **作者**：Guibin Zhang、Xun Xu、Yanwei Yue、Zikun Su、Wangchunshu Zhou、Xiaobin Hu、Shuicheng Yan。
- **材料**：[Zotero 条目](zotero://select/library/items/SEU37BAW)；[Zotero PDF](zotero://open-pdf/library/items/7Y9ZKREK)；[本地 PDF](opd-evolver-2606.17628.pdf)；[MinerU 全文](metadata/mineru/full.md)。
- **证据范围**：以下数字与机制以论文全文为准，尚未独立复现。

## 一句话摘要

论文让同一个智能体在任务中选经验、据此行动、写新经验并整理记忆库，再用任务结果及事后可见的信息训练这四项能力；在作者设置的基准上，训练后的 4B/9B 模型整体优于同骨干的记忆方法。

## 研究问题与直觉

许多“会记忆”的智能体能保存轨迹，却不一定能判断哪段轨迹适合当前任务；失败之后写出的提示也可能太笼统，后续检索反而引入噪声。作者把长期改进拆成四个相连的决策：**选择**当前有用的经验、**执行**当前任务、**写入**可复用经验、**维护**增长的仓库。执行有任务奖励可看，其他三个环节却很难直接得到训练信号。论文试图把终局反馈传回这些环节，再把带“事后答案”的判断蒸馏进部署时只看当前信息的模型。

直观例子（仅用于解释机制）：过去有十条 SQL 经验，当前任务要求单条语句返回指定字段。检索器可能捞出相似但无关的统计轨迹；选择器需要筛掉它，执行器要遵守单条语句的接口约束。如果失败是因为字段名拼错，写入器应记录“先核对 schema 中的字段名”，而非“认真检查 SQL”。记忆库持续扩大后，维护器再合并重复提示、删除低价值条目。四步中的任一步出错，都可能损害之后的任务。

![快循环、四级记忆与慢循环的整体结构](fig/fig-01-framework.jpg)

图 1 展示作者的两条循环：[PDF 第 3 页](zotero://open-pdf/library/items/7Y9ZKREK?page=3)。

## 方法：从当轮行为到可部署能力

### 1. 任务流与四级记忆

在第 $t$ 个任务，智能体读到任务 $x_t$ 和当前仓库 $M_t$，与环境交互形成轨迹 $\tau_t$，获得任务回报 $R_t$，并决定如何更新仓库。仓库分成四级，表示经验的复用粒度，并非四个独立训练的模型：

| 层级 | 保存什么 | 用在何处 | 典型风险 |
| --- | --- | --- | --- |
| trajectory（轨迹） | 带操作细节的历史回合 | 找相近任务、追溯证据 | 忠实但冗长，照搬容易错配 |
| tip（提示） | 局部警告或启发 | 提醒某个约束或失败原因 | 脱离条件会变成泛泛建议 |
| skill（技能） | 跨任务可复用的过程 | 指导多步行动 | 抽象过度会忽视当前环境 |
| tool（工具） | 可执行命令或代码模板 | 快速调用具体操作 | 依赖接口、权限和环境版本 |

论文用 Qwen3-Embedding-0.6B 先按相似度找候选，再由同一智能体选出要放进提示词的紧凑记忆；“被检索到”与“实际注入”因此是两个不同事件。执行器按当前观察和所选记忆行动。回合结束后，写入器可向任意层级写入零条或多条记忆。每隔 $Q=30$ 个任务，维护器可通过 `lookup`、`merge`、`delete` 整理仓库。快循环只改外部记忆，不更新模型参数。[方法 §3.2，PDF 第 4 页](zotero://open-pdf/library/items/7Y9ZKREK?page=4)

### 2. 从终局结果估计记忆价值

慢循环先为记忆 $m$ 构造 outcome-calibrated attribution。作者只比较**同一任务组内，且该记忆进入候选集合**的任务：一组最终选用了它，另一组虽检索到却未选用。两组平均任务回报之差，经组权重、记忆层级先验和使用次数置信因子调整，得到 $V(m)$。这样能避免拿完全无关的任务给某条记忆打分。[公式 11–12，PDF 第 5 页](zotero://open-pdf/library/items/7Y9ZKREK?page=5)

$$
\widehat A(m)=\sum_g\rho_g(m)\bigl(\mathbb E[R_t\mid m\in S_t,g]-\mathbb E[R_t\mid m\in C_t\setminus S_t,g]\bigr),\qquad V(m)=\alpha_{\ell(m)}\gamma(m)\widehat A(m).
$$

这里 $C_t$ 是检索候选，$S_t$ 是注入上下文的子集，$g$ 是任务组，$\rho_g$ 压低证据少的组的影响，$\alpha_{\ell(m)}$ 是记忆层级先验，$\gamma$ 随被选用次数增长。**这个分数是观察数据上的校准关联，不等于某条记忆的因果效应**：难易任务、共同注入的其他记忆以及选择策略本身都可能影响回报；分组和候选控制只能缓解部分混杂。论文把 $V(m)$ 当作构造训练标签的代理信号。

### 3. 有事后信息的同策略自蒸馏

作者为四类决策分别准备学生输入 $z^k$ 与教师额外信息 $h^k$，教师与学生来自同一 evolver，教师参数停止梯度。学生先在**部署时能看到的条件**下生成输出；教师随后在学生已经走到的 token 前缀上，结合事后信息给出下一 token 分布。训练用两种分布的 token 级 KL 差异，四类决策合到同一个慢循环目标。这里的 “on-policy” 指训练样本沿当前学生访问的状态和前缀生成，不是对最终任务回报直接做策略梯度。[方法 §3.3，PDF 第 5 页](zotero://open-pdf/library/items/7Y9ZKREK?page=5)

| 决策 | 学生能看见 | 教师多看见什么 | 期望学到 |
| --- | --- | --- | --- |
| 选择 | 当前任务、候选记忆 | 每条候选的 $V(m)$ | 少选无关或低值记忆 |
| 执行 | 当前任务及执行上下文 | 有用的选中记忆、同组成功轨迹 | 将经验内化为动作；该支路还让学生在无外部记忆条件下学习 |
| 写入 | 本轮轨迹、回报、已选记忆 | 本轮写出的记忆在未来得到的 $V(m)$ | 抓住可复用的约束和失败原因 |
| 维护 | 仓库、历史、维护工具 | 价值、置信度、使用统计、冗余关系 | 合并和删除不再有用的条目 |

训练结束后部署的是仅依赖学生可见输入的策略，推理时不把未来效用或成功轨迹泄露给智能体。需要区分两种“快慢”：**快循环**在任务流里读写外部仓库；**慢循环**在训练阶段改模型参数。两者的时间尺度和可用信息不同。

## 数据、训练与评估协议

- **训练数据**：7,000 个交互任务，Agent World Model 3,000、nvidia/Nemotron-Terminal-Corpus 2,000、EnvScaler 2,000；作者称这些来源与评估基准不重叠。[附录 D.1，PDF 第 13 页](zotero://open-pdf/library/items/7Y9ZKREK?page=13)
- **骨干与检索**：Qwen3-4B-Instruct-2507、Qwen3.5-9B；Qwen3-Embedding-0.6B 检索。附录写明教师侧先检索 50 条候选，再选 20 条注入；记忆过滤阈值 0.01，写入侧按分数保留前 30%。这些是论文实现设置。[附录 D.2，PDF 第 14 页](zotero://open-pdf/library/items/7Y9ZKREK?page=14)
- **四个主表基准，十个子项**：LifelongAgentBench 的 DB/OS（各 100 任务）；MemoryArena 的 Math/Physics（354/86 任务）；AMA-Bench 的 Causal Inference/State Updating/State Abstraction（从 208 episode、2,496 个问答对中选这三类）；InterCode 的 Bash/CTF/SQL（224/100/314 任务）。不同基准的数值不可直接当成同一指标求统一排名。[附录 C，PDF 第 12–13 页](zotero://open-pdf/library/items/7Y9ZKREK?page=12)
- **第五个基准 MiniHack**：Room/Maze/KeyRoom 各 51 个测试任务，用于另一张训练方法比较表。它不属于表 1 的十个子项。[附录 C，PDF 第 12 页](zotero://open-pdf/library/items/7Y9ZKREK?page=12)
- **记忆评估协议**：各记忆方法从空仓库开始，沿同一测试流逐任务积累记忆；每轮只得到环境成功/失败等反馈，不给正确答案或专家轨迹。MiniHack 的训练方法比较另外让各方法使用相同训练数据。[附录 C.1，PDF 第 13 页](zotero://open-pdf/library/items/7Y9ZKREK?page=13)

## 实验结果与证据边界

![四个基准十个子项的主表](fig/fig-02-results.jpg)

表 1：[PDF 第 6 页](zotero://open-pdf/library/items/7Y9ZKREK?page=6)。在相同骨干的比较中，OPD-Evolver-4B 与 9B 在表 1 的十个子项都高于所列记忆基线。9B 的例子：LifelongAgentBench-OS 为 65.00，对表中最佳其他记忆方法 MemEvolve 的 61.00；AMA-State Abstraction 为 52.92，对 AWM 的 48.00；InterCode-CTF 为 57.00，对 MemEvolve 的 53.00。作者还报告 9B 在该表的 9/10 子项超过 STEP-3.5-FLASH，在 6/10 子项超过 Qwen3.5-397B-A17B。这里是**按表内具体任务设置**的比较，不能推出一般能力或计算成本优于大模型。

![训练方法对比表](fig/table-2.jpg)

表 2：[PDF 第 7 页](zotero://open-pdf/library/items/7Y9ZKREK?page=7)。OPD-Evolver 在六个子项中有五项为最高：MiniHack Maze 27.45、KeyRoom 9.80，InterCode 表 2 所列 Bash 64.01、CTF 59.00、SQL 49.55；Room 为 98.04，低于 GRPO 的 100.00。KeyRoom 从 GRPO 的 3.92 提高到 9.80，但样本只有 51 个任务，差几个任务就会显著改变百分比。**校核提醒**：表 2 的 InterCode 数值与表 1 对同名 Bash/CTF/SQL 的 OPD-Evolver-9B 数值及排列不一致，正文也未清楚解释表间协议差异；引用具体 InterCode 数字时须注明表号，不宜把两张表拼接成一条统一结论。

![4B 模型在 InterCode 的消融表](fig/fig-03-ablation.jpg)

表 3：[PDF 第 7 页](zotero://open-pdf/library/items/7Y9ZKREK?page=7)。在 4B 的 Bash/CTF/SQL 上，完整方法分别为 36.16/34.00/45.86，简单平均 38.67。去掉记忆归因后变为 31.20/26.69/38.50，平均 32.13，下降 6.54 个百分点；去掉慢循环变为 32.14/28.00/39.17，平均约 33.10。去掉选择器、写入蒸馏或维护训练也分别降低三个子项的表现。消融支持这些部件在该设置中有贡献，但没有单独识别四项能力的纯因果交互，也没有报告所有基准上的对应消融。

![不注入外部记忆时执行成功率与步数的变化](fig/fig-04-internalization.jpg)

图 2–4 分析：作者报告在 SQL/CTF/Bash 上，选择记忆的分数中位数从 0.66/0.69/0.66 到 0.79/0.76/0.76，写入记忆的分数中位数从 0.80/0.82/0.82 到 0.91/0.90/0.89；无外部记忆的执行测试也朝更高成功率、更少步数移动。[PDF 第 7–8 页](zotero://open-pdf/library/items/7Y9ZKREK?page=7) 这些分数来自作者设计的归因指标，因此是内部诊断；无记忆执行的结果则更直接支持“部分行为进入了参数”，但不能据此断言记忆模块已可完全去掉。

![选择与写入的论文案例](fig/fig-05-case.jpg)

图 5 的 LifelongAgentBench-OS 案例中，训练后的选择器保留修改日志技能和权限提示；MiniHack-Room 失败案例中，写入器把笼统建议改成“仅检查相邻位置还不够”的局部探索经验。[PDF 第 8 页](zotero://open-pdf/library/items/7Y9ZKREK?page=8) 这解释了模型可能怎样受益，但个案不代表总体效果。附录还展示[执行案例](fig/figure-8.jpg)和[选择案例](fig/figure-9.jpg)。

## 研究结论：发现与原文核对

1. **主要发现**：作者把选择、执行、写入和维护作为同一经验生命周期训练。**原文**：“The slow loop trains these coupled abilities by turning the agent’s own interaction stream into supervision.” [PDF 第 4 页](zotero://open-pdf/library/items/7Y9ZKREK?page=4)
2. **主要发现**：同骨干的主表比较里，4B/9B 均在十个子项超过所列记忆基线。**原文**：“OPD-Evolver achieves the best result on all 10 subsets among same-backbone memory baselines for both 4B and 9B.” [PDF 第 6 页](zotero://open-pdf/library/items/7Y9ZKREK?page=6)
3. **主要发现**：记忆归因与慢循环对 4B 的 InterCode 表现贡献较大。**原文**：“All variants degrade InterCode performance, with the largest drop from removing memory attribution.” [PDF 第 7 页](zotero://open-pdf/library/items/7Y9ZKREK?page=7)
4. **主要发现**：无外部记忆的执行分析显示训练后的策略仍有改善。**原文**：“Every arrow moves toward higher success and fewer steps.” [PDF 第 8 页](zotero://open-pdf/library/items/7Y9ZKREK?page=8)

## 我的判断：可借鉴之处与验证缺口

**最有启发的是训练信号的安放位置。** 任务奖励直接评价执行，却没有告诉系统哪条记忆值得留下。OPD-Evolver 先在被检索到的候选内做选用与未选用的回报比较，再把分数用于选择、写入和维护的事后监督；它把“记忆质量”变成可记录、可消融的中间对象。对 Agentic RL 的记忆信用分配研究，可以借鉴四类事件日志：候选曝光、实际注入、当轮结果、后续被复用与维护动作。应保留原始轨迹、版本化记忆和当轮有效上下文的边界，再估计某项操作对未来可决策性的边际贡献。

**不能直接把 $V(m)$ 当作可靠奖励。** 当前分数来自非随机选择后的组间平均回报差，受任务难度、共同注入的其他记忆以及选择器偏好影响。可保存同一任务状态与仓库快照，对“选入/不选入该记忆”做配对续跑，并记录后续行为与结果；写入和删除也应以版本化记忆的配对续跑测未来效用。若配对结果与观察分数不一致，应调整归因，避免强化原有选择偏差。这是从论文机制延伸出的研究设计建议，论文没有完成这种因果验证。

**适用范围还有三点限制。** 第一，训练阶段教师能看到未来记忆价值和同组成功轨迹，这些信号需要足够多且可比的后续任务；开放域任务流不一定满足。第二，四层仓库与周期维护会带来检索、写入、审计和训练成本，论文主表未给出足够完整的成本收益核算。第三，MemoryArena 和 AMA-Bench 不涉及实时环境控制；把这些问答结果与 InterCode、MiniHack 的行动成功率合称“通用智能体自进化”会越过实验边界。论文附录还提醒工具使用与持久化记忆带来安全、隐私及错误泛化风险。[附录 B，PDF 第 12 页](zotero://open-pdf/library/items/7Y9ZKREK?page=12)

**后续追问**：候选记忆的曝光/选用概率若显式记录，归因能否做倾向校正？若未来任务分布变化，旧记忆的 $V(m)$ 应如何折旧？四类决策共用模型时，写入质量提升是否会以执行能力或推理成本为代价？这些问题需要独立实验回答。
