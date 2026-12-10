---
title: RSI 方法基线与 4a 首轮实验筛选
updated: 2026-12-10
---

# RSI 方法基线与 4a 首轮实验筛选

本目录收纳与 MemRSI/Penguin 集成直接相关的完整论文资料文件夹。选型按林润提供的 `202612-zhangj-4a` 当前资源情况制定。服务器有 4 张 A100 40GB，目前约 2 张相对空闲、合计约 60GB 显存可用，CPU 和内存约有 70 核及 500GB 可用。该信息是用户提供的资源快照，实验启动前仍需在服务器核验。

## 首轮三项

| 顺序 | 方法与定位 | 实际使用的模型/权重 | 4a 运行方式 | 重要性与可复现性 |
| --- | --- | --- | --- | --- |
| P0 | MemRSI 主线，完成 Penguin toolkit 与 transaction runner 集成 | 论文 manager `Qwen/Qwen3.5-9B`；写入 embedding `Qwen/Qwen3-VL-Embedding-2B`；读取 embedding `Alibaba-NLP/gme-Qwen2-VL-2B-Instruct`；judge 为 Bedrock 上的 `Llama-3.3-70B`。作者训练 adapter 尚未发布 | 先用 DeepSeek API 做 schema/executor/provider smoke。该 API adaptation 不等于论文的 SFT、SC-GRPO 或递归演化复现。论文级训练另设资源闸门 | 研究优先级最高。代码、训练数据和配置公开，完整训练配置对当前可用 GPU 数仍偏重 |
| P1 | MemRL，API 驱动的 runtime memory RL 对照 | 原配置包括 `gpt-4o-mini` 和 `text-embedding-3-large` API，无需下载生成模型 checkpoint。4a 可把聊天模型接 DeepSeek compatible endpoint，embedding 用 API 或 CPU `all-MiniLM-L6-v2` | 复用已有 OPD-Evolver 的 MemRL/provider adapter 做接口起点，按 MemRL 自己的 benchmark 和更新规则运行。它更新外部 memory utility/Q 值，不更新 LLM 权重，不能标成参数训练 | 资源匹配度高，公开代码和 API 配置齐全。其任务域与 MemRSI 的长对话记忆测试不同，分开报告 |
| P1 | MemFactory，唯一优先安排的本地低显存训练方法 | 首选 `Qwen/Qwen3-1.7B`，可选 `Qwen/Qwen3-4B`。论文训练 250 个有效步骤，作者报告单张 A800 80GB | 先在单张 A100 40GB 做依赖、单步训练、峰值显存、保存/重载 smoke。40GB 能否执行仍未验证，必要时缩短上下文或改用 LoRA/量化并标明与原配置差异 | 方法与训练入口公开，1.7B 是当前候选中最轻的参数训练路线。论文所报 A800 80GB 不能直接证明 A100 40GB 可复现 |

### API 与训练结果的边界

- MemRSI 的 DeepSeek manager/proposer 结果记为 `API-adaptation` 或 `smoke`。它验证 Penguin 接口和记忆事务，不代表作者训练的 manager。
- MemRL 的在线更新发生在外部记忆的 utility/Q 值上。LLM 通过 API 冻结调用，结果不能表述为 LLM 参数微调。
- MemFactory 使用本地 `Qwen3-1.7B` 的训练结果单独记录。未经 A100 40GB smoke，不启动长训练。
- 后续若执行 MemRSI 本地 Qwen3.5-9B SFT 或 SC-GRPO，应作为独立阶段。不要与 MemFactory 占用同一批空闲 GPU 同时启动。两张 40GB GPU 的显存合计不构成一个 80GB 单设备显存池。

## 优先复用的既有结果

以下结果来自历史 run `zhangj-8h-202609`。只带入摘要和限制，不把旧服务器资源认作 4a 实测，也不复制大型日志与 checkpoint。

<a id="lightmem-prior-result"></a>
### LightMem LoCoMo

两种设置分别完成 1,540 QA。`(th=768,r=0.6)` 的 Qwen2.5-32B judge ACC 为 69.09%，`(th=1024,r=0.8)` 为 71.43%，接近各自论文结果。LongMemEval-S 因模型服务 CUDA Xid 错误中止，仍未完成。本轮复用 LoCoMo，不重跑相同协议。

<a id="opd-evolver-prior-result"></a>
### OPD-Evolver

DeepSeek fixture smoke 返回 HTTP 200，生成 2 个 MemoryArena fixture 和 1 个 AMA-Bench fixture。该流程没有运行 judge，也没有正式 benchmark 分数。另一个 6-task held-out pilot 中，base 与 LoRA 均为 2/6。本轮只复用 provider 联调经验与 MemRL adapter 源码。

<a id="budgetmem-prior-result"></a>
### BudgetMem

本地 `Qwen3-30B-A3B-Instruct-2507` LongMemEval 结果为 F1 24.56、Qwen Judge 48.57，并保存约 9.9MB router checkpoint。DeepSeek full run 在 326/395 因 HTTP 402 停止，未形成 DeepSeek 结果。本轮保留历史记录，不重新消耗 API 预算或 GPU。

<a id="fine-mem-reference"></a>
### Fine-Mem

已有 ACL 2026 精读与 CSR/EARA 机制分析。此前检查作者仓库时只找到 README 与 LICENSE，未找到可运行训练入口或 manager checkpoint。本轮将其作为奖励与检索归因设计参考，不安排训练复现。
## 暂缓的方法

| 方法 | 论文/代码实际模型 | 暂缓原因 |
| --- | --- | --- |
| MemBuilder | manager 训练使用 `Qwen3-4B`，另有 OpenAI-compatible API evaluation | 论文训练入口是 multinode。API evaluation 不是训练方法复现，本轮已有 MemRL 覆盖 API-first runtime learning |
| MemGen | `Qwen2.5-1.5B-Instruct`、`SmolLM3-3B`、`Qwen3-8B` 等 reasoner/weaver 组合 | trigger 与 latent-memory weaver 都需训练，部分 checkpoint/多轮训练入口仍有限，暂不投入 |
| Memory-R1 | 主结果 `Meta-Llama-3.1-8B-Instruct`，代码也提供 `Qwen2.5-7B-Instruct` | Manager 与 Answer Agent 的训练和默认多 GPU 拓扑超出本轮首选范围 |

## 完整精读资料

### 首轮候选

- [MemRSI 中文精读笔记](01-selected/2026_arXiv_MemRSI%20learning%20self-improving%20memory%20agents%20via%20recursive%20policy-harness%20evolution/2026_arXiv_%E6%96%B9%E6%B3%95_MemRSI_Learning_Self-Improving_Memory_Agents_via_Recursive_Policy-Harness_Evolution.md)
- [MemRL 原文 PDF](01-selected/2026_arXiv_MemRL%20self-evolving%20agents%20via%20runtime%20reinforcement%20learning%20on%20episodic%20memory/Zhang%20%E7%AD%89%20-%202026%20-%20MemRL%20self-evolving%20agents%20via%20runtime%20reinforcement%20learning%20on%20episodic%20memory.pdf) · [MemRL MinerU 全文](01-selected/2026_arXiv_MemRL%20self-evolving%20agents%20via%20runtime%20reinforcement%20learning%20on%20episodic%20memory/metadata/mineru/full.md)。源目录中未找到独立的中文分析笔记，因此这里保留完整原文与 MinerU 解析，不将其称为已有中文精读笔记。
- [MemFactory 中文精读笔记](01-selected/2026_arXiv_MemFactory%20Unified%20Inference%20%26%20Training%20Framework%20for%20Agent%20Memory/2026_arXiv_MemFactory_%E7%BB%9F%E4%B8%80%E8%AE%B0%E5%BF%86%E6%A1%86%E6%9E%B6.md)

### 既有实验及设计参考

- [LightMem 中文精读笔记](02-existing-evidence/2026_ICLR_LightMem%20Lightweight%20and%20Efficient%20Memory-Augmented%20Generation/2026_ICLR_%E6%96%B9%E6%B3%95_LightMem%20Lightweight%20and%20Efficient%20Memory-Augmented%20Generation.md)
- [OPD-Evolver 中文精读笔记](02-existing-evidence/2026_arXiv_OPD-Evolver%20Cultivating%20Holistic%20Agent%20Evolver%20via%20On-Policy%20Distillation/2026_arXiv_OPD-Evolver_%E8%AE%BA%E6%96%87%E7%B2%BE%E8%AF%BB.md)
- [BudgetMem 中文精读笔记](02-existing-evidence/2026_ICML_Learning%20Query-Aware%20Budget-Tier%20Routing%20for%20Runtime%20Agent%20Memory/2026_ICML_BudgetMem_Learning%20Query-Aware%20Budget-Tier%20Routing%20for%20Runtime%20Agent%20Memory.md)
- [Fine-Mem 中文精读笔记](02-existing-evidence/2026_ACL_Fine-mem%20fine-grained%20feedback%20alignment%20for%20long-horizon%20memory%20management/2026_ACL_Fine-Mem_Fine-grained%20feedback%20alignment%20for%20long-horizon%20memory%20management.md)

### 暂缓对照

- [MemBuilder 中文精读笔记](03-deferred-comparisons/2026_ACL_MemBuilder%20Reinforcing%20LLMs%20for%20Long-Term%20Memory%20Construction%20via%20Attributed%20Dense%20Rewards/2026_ACL_MemBuilder_Attributed%20Dense%20Rewards%20for%20Long-Term%20Memory.md)
- [MemGen 中文精读笔记](03-deferred-comparisons/2026_ICLR_MemGen%20Weaving%20Generative%20Latent%20Memory%20for%20Self-Evolving%20Agents/2026_ICLR_MemGen_%E7%94%9F%E6%88%90%E5%BC%8F%E6%BD%9C%E5%9C%A8%E8%AE%B0%E5%BF%86.md)
- [Memory-R1 原文 PDF](03-deferred-comparisons/2026_ACL_Memory-R1%20enhancing%20large%20language%20model%20agents%20to%20manage%20and%20utilize%20memories%20via%20reinforcement%20learning/Yan%20%E7%AD%89%20-%202026%20-%20Memory-R1%20enhancing%20large%20language%20model%20agents%20to%20manage%20and%20utilize%20memories%20via%20reinforcement%20le.pdf)。源目录中未找到独立的中文分析笔记，附带 PDF 与 MinerU 全文。

完整资料文件夹保留了源文件、笔记、PDF、图片和 MinerU 材料。LightMem 与 Fine-Mem 笔记中的图片链接已改为相对各自论文目录的路径，便于克隆后打开，Obsidian vault 中的源文件未修改。MemRL 与 Memory-R1 的源文件夹没有独立中文精读笔记，已在上方标出，保留原文与 MinerU 全文供后续精读。
