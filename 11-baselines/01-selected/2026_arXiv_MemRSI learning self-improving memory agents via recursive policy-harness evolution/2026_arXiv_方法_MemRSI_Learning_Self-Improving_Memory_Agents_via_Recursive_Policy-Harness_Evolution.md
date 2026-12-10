---
title: "MemRSI: Learning Self-Improving Memory Agents via Recursive Policy-Harness Evolution"
aliases:
  - "MemRSI"
tags:
  - literature-note
  - reading-note
  - agentic-rl
  - agent-memory
  - reinforcement-learning
  - recursive-self-improvement
  - multimodal-memory
created: "2026-12-10"
updated: "2026-12-10"
source: "arXiv preprint"
venue_short: "arXiv"
author: "Litong Liu; Tianxin Wei; Yuanchen Bei; Sikai Cheng; Xuying Ning; Zihao Li; Zhining Liu; Jiaru Zou; Haonan Wang; Zhenrui Yue; Dongqi Fu; Jianhui Sun; Haixu Ma; Yao Zhang; Qifei Wang; Ruiyi Li; Serena Li; Xiangjun Fan; Bo Peng; Weiwei Li; Lizhu Zhang"
year: "2026"
theme: "让记忆策略与训练它的 harness 递归共同演化，根据当前策略的失败诊断修改反馈和优化过程"
study_area: "多模态长期对话中的个人记忆管理，由可训练 memory manager 写入记忆、冻结 answer agent 读取并回答"
data_source: "Mem-Gallery、MemEye、LoCoMo 三个主基准；MemLens、LongMemEval、LongMemEval-v2 Web/Enterprise、PersonaMem 七个无目标适配迁移设置"
methodology: "Stateful Multimodal Memory Environment + SFT + State-Conditioned GRPO（SC-GRPO）初始化 manager，再由 manager 根据可追溯记忆轨迹提出并验证 Recursive Policy-Harness Evolution"
core_variable: "Memory Bank 的 State/History/Records 三层结构、交易操作及来源证据；harness 三组件 H^mem/H^sig/H^opt；固定读取协议下的验证效用 V"
key_finding: "MemRSI 在三个主基准的平均 judge score 达到 77.5，比最强受控基线高 8.6 分；Mem-Gallery 上从 SC-GRPO 的 85.62 递归提升到 E4 的 88.03，单一训练策略在七个未见设置中均优于未训练 manager"
relevance: "它把长程 memory policy 的信用分配从会话级结果推进到可追溯的操作级反馈，但优化对象仍是 memory manager，不是 OPD 式 teacher scoring 或 token-level 蒸馏"
zotero_key: "GGRRUZXH"
attachment_key: "9W3ZEWC5"
doi: "10.48550/arXiv.2611.36706"
category: "Agentic RL"
zotero_collections:
  - "3.4 方向：LLM -> 3.4.1 Agentic RL -> Agentic RL"
mineru_full_md: "metadata/mineru/full.md"
local_attachment: "2611.36706.pdf"
status: "analyzed"
---

# MemRSI：Learning Self-Improving Memory Agents via Recursive Policy-Harness Evolution

## 基本信息

| 项目 | 内容 |
| --- | --- |
| 作者 | Litong Liu 等 21 人；Meta AI、Georgia Tech、UIUC、Stanford、NUS |
| 年份 | 2026 |
| 来源 | arXiv 预印本，arXiv:2611.36706，v2 于 2026-12-07 更新 |
| 研究主题 | 记忆策略与训练 harness 的递归共同演化 |
| Zotero | [条目](zotero://select/library/items/GGRRUZXH) / [PDF](zotero://open-pdf/library/items/9W3ZEWC5) |
| 原文材料 | [[metadata/mineru/full.md]] |
| 本地 PDF | [[2611.36706.pdf]] |
| 代码 | [Litong-Liu/MemRSI](https://github.com/Litong-Liu/MemRSI) |

## 一句话摘要

MemRSI 先用结构化、多模态、可追溯的 Memory Environment 训练一个记忆 manager，再让这个 manager 根据自己的失败诊断修改训练 harness；只有修改后的 harness 继续训练并提升留出验证效用时，策略和 harness 才会一起保留。

![固定 harness 与 MemRSI 递归演化的差别](fig/memrsi-problem.jpg)

## 1. 论文要解决什么问题

论文关注的瓶颈不是“有没有记忆”，而是**记忆策略学到一定程度后，原先固定的学习循环不再适合它剩下的错误**。

在个人助理场景中，一次错误回答可能来自：

- 很早以前没有写入某条事实；
- 后续 UPDATE 覆盖了仍然有用的旧状态；
- 记录缺少原图或来源轮次；
- 正确证据已经在 bank 中，但检索没有呈现给 answer agent；
- manager 的反馈只在会话级给分，无法判断哪一个操作导致了结果。

固定 harness 只能继续用原来的交互、反馈和优化方式训练。MemRSI 的主张是：当 manager 变强后，应该让它基于可追溯的失败证据提出下一版 harness，让“策略怎么改”和“从哪里学习”一起变化。

## 2. Memory Environment：把记忆变成可执行、可追溯的状态系统

### 2.1 三层 Memory Bank

MemRSI 将记忆库写成：

$$
\mathcal{M}_t=(\mathcal{S}_t,\mathcal{H}_t,\mathcal{R}_t)
$$

- $\mathcal{S}_t$（State）：每个实体当前有效的知识；新值覆盖旧值，但不要求把历史全部放在当前状态中。
- $\mathcal{H}_t$（History）：跨会话的、有日期的事件链，保留“发生过什么以及顺序”。
- $\mathcal{R}_t$（Records）：原子事实、指令和视觉观察，每条都链接到产生它的会话。

manager 对新会话输出一个有序 transaction：

$$
a_t\sim\pi_\theta(\cdot|s_t,\mathcal{M}_{t-1}),\qquad
\mathcal{M}_t=\operatorname{Execute}(\mathcal{M}_{t-1},a_t)
$$

操作类型包括 ADD、UPDATE、DELETE 和 NOOP。确定性 executor 会检查操作类型、目标层级和 source reference，再把合法变更应用到持久化 bank。

### 2.2 来源证据与失败归因

每个压缩记忆条目都可以回到原始对话轮次和图像。系统还保存：

- 写入该条目的 operation history；
- 被替换的版本；
- 某次问题回答时实际暴露给 answer agent 的条目；
- 条目对应的原始观察和图像。

这样，错误回答可以被拆解为“写错、更新错、没有检索到、证据本身被概括掉”等类型。由于 executor 是确定性的，论文还能删除某个疑似操作后重放其余交易，观察答案是否改变。这一步是后续 harness 演化的证据基础。

![Memory Environment 的状态、交易和 SC-GRPO 共享状态](fig/memrsi-environment.jpg)

### 2.3 训练目标

在最终 bank 上，manager 的目标是最大化冻结 answer agent 对问题的回答质量：

$$
\max_\theta\mathbb{E}_{(s_{1:T},q)\sim p_{data}}
\mathbb{E}_{\tau\sim P_\theta(\cdot|s_{1:T})}
[\operatorname{Score}(q,\mathcal{M}_T(\tau))]
$$

这里的重点是：manager 不直接输出答案，而是输出一串改变记忆库的操作；奖励来自之后 answer agent 能否用这个 bank 回答问题。

## 3. Memory Policy Learning：SFT + SC-GRPO

### 3.1 SFT 先学会合法交易

Gemini 3.1 Pro 在 Memory Environment 内生成示例交易，示例同时包含多模态 session、之前的 bank 和合法操作格式。SFT 只对 transaction tokens 计算损失，不对 session 和 memory prompt 计算损失。目的不是先追求最终 QA 分数，而是让 manager 先学会三层结构、操作类型、来源链接和可执行输出。

### 3.2 SC-GRPO 的关键是共享历史状态

对当前 session $s_t$，论文从同一个历史 bank $\mathcal{M}_{t-1}$ 出发采样 $G$ 个独立 transaction，每个候选在自己的 bank 副本上执行：

$$
a_t^{(j)}\sim\pi_\theta(\cdot|s_t,\mathcal{M}_{t-1}),
\qquad \mathcal{M}_t^{(j)}=\operatorname{Execute}(\mathcal{M}_{t-1},a_t^{(j)}),
\quad j=1,\ldots,G
$$

因此，同一组 rollout 的差异主要来自当前 session 的 memory decision，而不是不同的历史状态。论文把这种 session-level 的 GRPO 叫作 State-Conditioned GRPO。

候选奖励为：

$$
R_j=R_{\mathrm{QA},j}-R_{\mathrm{fmt},j}+\lambda_{\mathrm{img}}R_{\mathrm{img},j}
$$

- $R_{QA}$：answer agent 的回答质量。
- $R_{fmt}$：非法、截断或格式错误交易的惩罚。
- $R_{img}$：视觉任务可选的图像证据奖励。

组内优势标准化为：

$$
A_j=\frac{R_j-\bar R}{\operatorname{std}(R_{1:G})+\epsilon}
$$

随后将 transaction 的组内优势用于带 clipping 和 KL regularization 的 GRPO 目标。论文中的隐藏问题是：如果所有交易都得到同一种会话级优势，长期写入的某个原子操作仍然很难得到准确 credit；递归演化正是用来修正这件事。

![MemRSI 的完整闭环：构建记忆、追踪结果、提出修改、训练并筛选](fig/memrsi-overview.jpg)

## 4. Recursive Policy-Harness Evolution

### 4.1 三类可修改组件

论文把 harness 写成：

$$
H=(H^{\mathrm{mem}},H^{\mathrm{sig}},H^{\mathrm{opt}})
$$

- $H^{mem}$：记忆库怎么构建、怎么检索。
- $H^{sig}$：什么结果被测量、怎样形成 reward。
- $H^{opt}$：reward 如何变成 advantage，怎样分组、加权和正则化。

每轮演化包含四步：

1. manager 阅读由训练统计和 memory trace 组成的诊断报告；
2. manager 自己提出一个可执行的 harness revision；
3. 对 revision 做激活、有限值、支持掩码等检查，并用固定预算继续训练；
4. 如果留出验证效用提升，则保留新的 $(\theta,H)$，否则恢复原 pair。

形式化地，revision 为：

$$
r_k\sim\pi_{\theta_k}(\cdot|\mathcal{D}_k,H_k),\qquad H'_k=H_k\oplus r_k
$$

其学习增益为：

$$
\Delta V_k(r_k)=V\left(\mathcal{U}_{H_k\oplus r_k}^{(B)}(\theta_k)\right)-V(\theta_k)
$$

只有 $\Delta V_k>0$ 时才推进：

$$
(\theta_{k+1},H_{k+1})=
\begin{cases}
(\theta'_k,H'_k),&\Delta V_k>0,\\
(\theta_k,H_k),&\text{otherwise}.
\end{cases}
$$

验证读取协议固定，更新预算 $B$ 固定。论文还用 matched-continuation 控制额外训练步数，避免把“训练得更久”误判为“harness 更好”。

### 4.2 实际保留下来的 revision 在改什么

9B manager 从 SC-GRPO 的 $E_0=85.62$ 开始，最多搜索 10 个被拒绝候选，保留四次修改：

| 阶段 | 主要改变 | Mem-Gallery judge |
| --- | --- | ---: |
| $E_0$ | SC-GRPO 初始策略 | 85.62 |
| $E_1$ | leave-one-action-out replay，细化到 operation credit | 85.92 |
| $E_2$ | 在最终 bank 上测量 action contribution，而不是刚写完 session 就测 | 86.97 |
| $E_3$ | 按改变 memory state 的操作分组 credit | 87.21 |
| $E_4$ | 只对确实有 replay 支持的操作做 variance control | 88.03 |

四个保留 revision 都改了 $H^{sig}$ 或 $H^{opt}$。作者对 $H^{mem}$ 的搜索反而没有得到收益：改变 bank 结构会让策略面对不同的状态分布，需要重新学习；改变 reward-time retrieval 则可能只提高训练时 reward，正式固定读取协议下的分数反而下降。

## 5. 实验设置与主要结果

### 5.1 数据、读路径与评测

| 范围 | 设置 |
| --- | --- |
| 主基准 | Mem-Gallery、MemEye、LoCoMo |
| 迁移设置 | MemLens、LongMemEval、LongMemEval-v2 Web、LongMemEval-v2 Enterprise、PersonaMem，以及 MemEye/LoCoMo 在无目标适配条件下的迁移 |
| 受控 answer agent | Qwen3.5-9B；保持 prompt 和 decoding 一致 |
| manager | 默认 Qwen3.5-9B；另测 Gemma4-4B 与 Qwen3.8-27B |
| 检索与证据 | GME Top-10，恢复原始 source rounds；写入/更新使用 Qwen3-VL-Embedding-2B，读取使用 gme-Qwen2-VL-2B-Instruct |
| judge | 冻结 Llama-3.3，五级 rubric；PersonaMem 使用归一化 MCQ exact match |
| 训练 | Mem-Gallery SFT：6 个对话中的 69 条审计 transaction，另留 1 个对话；RL 使用 15 个训练对话、181 个 session、1,091 个有依据问题 |

MemLens 的附录规模是 195 个问题、2,613 个 session 和 2,494 张已解析图像；LongMemEval-cleaned 有 500 个问题。训练和正式评测的 token、思考开关、重试和温度设置不同，论文明确把这些 protocol 写入附录，因此复现时不能只照搬一个总 prompt。

![三个主基准的整体结果与分任务结果](fig/memrsi-results.jpg)

### 5.2 RQ1：Memory Quality

主表中 MemRSI 的整体平均 judge score 为 77.5，比最强受控基线高 8.6 分；三个主基准的代表性分数如下：

| 方法 | Mem-Gallery | MemEye | LoCoMo |
| --- | ---: | ---: | ---: |
| MemRSI-Env | 83.8 | 64.6 | 68.8 |
| MemRSI-Warmup | 83.2 | 68.1 | 71.3 |
| MemRSI | 88.0 | 70.6 | 74.0 |
| UniversalRAG | 83.3 | 63.4 | 60.0 |

分数提升的来源不同：LoCoMo 主要受益于 dated History 层；Mem-Gallery 主要受益于训练后对多证据推理的改善；MemEye 的细粒度视觉任务更依赖原始图像证据是否真正被恢复。

组件消融进一步给出清晰的阶梯：

- 自由格式 memory、没有结构化环境：78.20。
- 结构化 Memory Environment：83.80。
- 加 SFT：83.22；这一步主要教会合法 transaction，单独分数不一定高于 Env。
- 加标准 GRPO：81.65；整段 conversation rollout 会引入更长、更嘈杂的比较。
- 加 SC-GRPO：85.62。
- 在 SC-GRPO 上递归演化：88.03。

### 5.3 RQ2：无目标适配的泛化

只用 Mem-Gallery 训练、在目标数据上不训练也不选 checkpoint 的策略，在七个未见设置中全部超过对应的未训练 MemRSI-Env。论文报告的代表性增益包括：

- MemLens：+10.4 分；
- LongMemEval-v2 Enterprise：+11.3 分；
- PersonaMem：+11.1 个百分点的 exact match。

Mem-Gallery 训练策略在迁移表中的分数为：MemEye 69.7、MemLens 63.1、LongMemEval-v2 Web 53.9、Enterprise 52.7、PersonaMem 72.7、LoCoMo 71.9、LongMemEval 81.6。这个结果支持的具体结论是：迁移的是“如何组织历史”的策略，而不是针对某个问题集合硬记 retrieval pattern。

改变 manager 规模后，4B 的提升最大，9B 为 4–6 分，27B 仍有 1–4 分；固定同一个 evolved 9B bank、只更换 answer agent 时，Qwen、GPT 和 Claude 都比 Env bank 高 3.8–6.3 分。

![Mem-Gallery 训练策略在未见设置上的迁移](fig/memrsi-transfer.jpg)

### 5.4 RQ3：递归演化到底带来了什么

论文用两类控制排除“只是继续训练”的解释：

- 在初始 harness 下匹配额外训练步数，分数降到 $E_0$ 以下；
- 从 SFT 开始直接用最终 evolved harness 训练，训练不稳定，也达不到 $E_4$。

因此，作者把提升归因于“revision 针对当时 policy 的错误逐步形成”，而不是一个从一开始就更好的固定训练配方。9B 上从 85.62 到 88.03；27B 也只有在 harness 修改后才继续提高。27B 自己提出的 revision 高于套用 9B revision 或让 GPT 提议，说明 revision 与提出它的 policy 的失败模式有关。

![递归 revision 的搜索、接受与拒绝结果](fig/memrsi-evolution.jpg)

### 5.5 案例：为什么来源证据和原子记录有用

- **MemEye 血糖图表**：用户在第 6 个 session 分享三个相似图表，第 11 个 session 又分享一个后续图表。MemRSI 保留图表名称，检索能同时找回两个相关屏幕；初始策略把它们写成泛化的 daily dashboard，无法区分。MemRSI 对四种选项顺序都答对，两个对照 manager 均失败。
- **程序与绘图图像**：用户分享四个绘图程序和前三个程序的输出图，问题要求判断未展示的对数图对应哪个程序。MemRSI 给程序保留视觉记录和代码图像，能找回四个程序；SC-GRPO 把程序写成无图文本，检索不到正确对应关系。
- **17 张自然步道照片**：在 21 个关于该 session 的问题上，SC-GRPO 答对 15 个，MemRSI 答对 21 个。关键差异是 MemRSI 为照片保留了更细的原子记录、图像和对话中的名称。

![MemEye 案例：跨 session 找回相似图表](fig/memrsi-case-memeye.jpg)

![程序恢复案例：代码与输出图像的对应](fig/memrsi-case-program.jpg)

## 6. 论文结论与限制

### 论文真正证明了什么

1. 结构化、可验证、带来源的 Memory Environment 本身就能显著改善 memory manager 的训练接口。
2. SC-GRPO 通过共享历史状态比较当前 session 的 transaction，比把整段长对话混在一起更容易给出可用的相对反馈。
3. 当固定 harness 饱和后，改进瓶颈会转移到 credit assignment：哪个操作、在什么最终状态下、通过什么证据影响了后续答案。
4. 递归演化在作者的 Mem-Gallery 选择协议下取得了连续提升，并且单一 Mem-Gallery policy 能迁移到多个未见设置。

### 限制与需要保留的谨慎

- 论文主要针对个人助理的单一 multimodal memory manager；具身、多 Agent 或 web-agent procedural memory 可能需要不同 harness。
- 递归演化实验主要使用 9B、27B manager 和 Mem-Gallery 作为来源基准，不能把当前 revision 序列视为跨环境最优方案。
- revision 选择重复使用了 policy training 之外的 426 个问题、4 段对话作为 development gate。论文用 matched-continuation 控制额外更新，但这仍然是开发信号，不等于独立测试集上的无偏选择。
- 所有保留下来的 revision 都修改 feedback 或 policy update；作者搜索过的 memory-build 和 memory-read 修改没有帮助，但其他环境未必如此。
- answer agent、retriever 和 judge 被固定后，memory manager 的收益较容易被隔离；换成不同的读取协议时，需要重新检查收益是否来自 bank 内容还是 evaluator 适配。

## 7. 我的判断

### 最有启发的点

MemRSI 最有价值的地方是把“记忆写得好不好”转成可以重放和归因的操作级问题。它没有直接把最终 QA 分数平均撒给整条长轨迹，而是利用 source link、版本和 executor replay 把 credit 逐步靠近真正改变 memory state 的动作。

### 与 Agentic RL 术语边界的关系

这篇工作属于 memory-manager policy learning 和 recursive harness adaptation。它的 manager 交易由 SFT、SC-GRPO 和后续 feedback 优化；它没有 OPD 那种在 student trajectory 上对 sampled token 做 teacher K3-IS scoring，也没有把一个 teacher policy 当作蒸馏来源。把 MemRSI 归为“teacher-capacity experiment”会混淆其主要贡献：论文考察的是 memory environment、credit signal 和 harness 是否随策略一起改进。

### 可借鉴的方法

- 对长程 Agentic RL 保存原始 observation、压缩状态、动作历史和来源证据，而不是只保存最后 reward。
- 让同一组候选在共享状态下竞争，减少历史状态差异对相对优势的污染。
- 把 credit assignment 分成“信号测什么”和“优化怎么用”两个层次，允许分别演化。
- 设计 revision 时固定 evaluation read path，并配套 matched-continuation，避免把多训练步数误认作算法收益。
- 对于可验证的 transaction，先做 validity gate，再把正 advantage 传给策略；格式错误和无效图像引用不能被正奖励掩盖。

### 可继续追问的问题

1. 递归 proposer 是否会在同一 development gate 上形成自我强化，独立验证集或多 seed 下还能保留多少提升？
2. 如果把 $H^{mem}$ 的结构变化和 $H^{sig}/H^{opt}$ 的 credit 变化同时搜索，如何避免状态分布漂移掩盖真实收益？
3. source evidence、retrieval 和 answer model 的误差如何拆开，才能知道 manager 仍然缺什么？
4. 能否把 SC-GRPO 的 operation-level credit 迁移到工具调用 Agent 的多轮轨迹，并与时间线/片段恢复结合？

## 8. 图片与原始证据

图片已复制到当前论文目录的 `fig/`，笔记只引用短文件名，避免 Obsidian 因路径过长无法展示。原始全文保留在 [[metadata/mineru/full.md]]，关键页码如下：

- Memory Environment 与三层 bank： [PDF 第 4–5 页](zotero://open-pdf/library/items/9W3ZEWC5?page=4)
- SC-GRPO 与递归演化算法： [PDF 第 6–7 页](zotero://open-pdf/library/items/9W3ZEWC5?page=6)
- 主实验与组件消融： [PDF 第 9–10 页](zotero://open-pdf/library/items/9W3ZEWC5?page=9)
- 递归演化与 transfer： [PDF 第 11–12 页](zotero://open-pdf/library/items/9W3ZEWC5?page=11)
- 案例分析： [PDF 第 23–25 页](zotero://open-pdf/library/items/9W3ZEWC5?page=23)
