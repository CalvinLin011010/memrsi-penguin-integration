# RSI梳理

飞书链接： [my.feishu.cn/wiki/Pg4UwTgazixRxpk9B8jchjKznVe?create_from=create_doc_to_wiki](https://my.feishu.cn/wiki/Pg4UwTgazixRxpk9B8jchjKznVe?create_from=create_doc_to_wiki)

下面为其2026-12-09 的内容复制

# ACE / AHE 完整解释（EvoCoWork论文里的两套Harness层RSI递归自进化方法）

> 前提：**模型权重完全冻结，只进化Agent外壳（harness，执行层、提示、代码逻辑），不微调LLM参数**[arXiv](https://arxiv.org/pdf/2610.14828?f_link_type=f_linkinlinenote&flow_extra=eyJpbmxpbmVfZGlzcGxheV9wb3NpdGlvbiI6MCwiZG9jX3Bvc2l0aW9uIjowLCJkb2NfaWQiOiJmYmQ2N2Q0MjJjNzYzZTgyLWI1YzVlNDFjNWUyNTgyMDUifQ%3D%3D)。

## ACE

**全称：Agentic Context Engineering，智能上下文工程**[OpenReview](https://openreview.net/forum?f_link_type=f_linkinlinenote&flow_extra=eyJpbmxpbmVfZGlzcGxheV9wb3NpdGlvbiI6MCwiZG9jX3Bvc2l0aW9uIjowLCJkb2NfaWQiOiIwOWU4MTZkMDk3MzU0YjZmLTFhZmVmYzU1MWFiYjgyOWIifQ%3D%3D&id=9EPY8DDQYv)

- **改动对象：只改文本类产物 playbook\.md（经验规则手册）**，**不去修改agent的Python执行代码**。
- 工作方式：从任务失败轨迹提炼自然语言经验、规则、注意事项，追加/更新到playbook手册，Agent运行时把这份手册读入上下文，靠文本规则约束行为。
- EvoCoWork实验现象：

  - ✅同域单模态PPT/Word/Excel涨分明显（\+4\.90）；
  - ❌跨‑office多文件协同几乎无增益（\+0\.03，属于实验噪声）；
- 内在短板：只有文字提示规则，**不能真正修改运行逻辑**；遇到复杂多工件协同场景，文本规则难以落地执行，泛化能力有限[arXiv](https://arxiv.org/pdf/2610.14828?f_link_type=f_linkinlinenote&flow_extra=eyJpbmxpbmVfZGlzcGxheV9wb3NpdGlvbiI6MCwiZG9jX3Bvc2l0aW9uIjowLCJkb2NfaWQiOiJmYmQ2N2Q0MjJjNzYzZTgyLWI1YzVlNDFjNWUyNTgyMDUifQ%3D%3D)。

## AHE

**全称：Agentic Harness Engineering，智能Harness工程**[arXiv](https://arxiv.org/html/2604.25850v4?f_link_type=f_linkinlinenote&flow_extra=eyJpbmxpbmVfZGlzcGxheV9wb3NpdGlvbiI6MCwiZG9jX3Bvc2l0aW9uIjowLCJkb2NfaWQiOiI1ODYyYWFmNjBjOWZmNmNiLTkwMTQ0NTFmZGVjNzJiNWEifQ%3D%3D)

- **改动对象：直接修改Harness的源代码文件**（`agent.py`、`environment.py`、system prompt等），可以改动Agent运行逻辑、完成检测、异常处理钩子。
- 工作方式：基于轨迹可观测性，自动分析失败日志，**编辑Agent的执行代码**，而不是仅仅增加几条提示规则。
- EvoCoWork实验现象：

  - ✅同域单模态有提升（\+2\.64）；
  - ❗**跨‑office出现负迁移（−1\.72）**；
- 内在短板：修改真实代码容易引入新bug；论文附录发现AHE新增的完成检测逻辑，在复杂跨办公任务频繁触发崩溃异常，造成性能倒退[arXiv](https://arxiv.org/pdf/2610.14828?f_link_type=f_linkinlinenote&flow_extra=eyJpbmxpbmVfZGlzcGxheV9wb3NpdGlvbiI6MCwiZG9jX3Bvc2l0aW9uIjowLCJkb2NfaWQiOiJmYmQ2N2Q0MjJjNzYzZTgyLWI1YzVlNDFjNWUyNTgyMDUifQ%3D%3D)。

## 关键对比表

| **项目**                 | **ACE**                      | **AHE**                      |
| ------------------------------ | ---------------------------------- | ---------------------------------- |
| 全称                           | Agentic Context Engineering        | Agentic Harness Engineering        |
| 修改内容                       | 仅更新playbook文本规则手册         | 修改harness Python源代码、运行逻辑 |
| 是否改动执行代码               | ❌不改动                           | ✅直接改代码                       |
| 提升来源                       | 给Agent增加经验性自然语言提示      | 改写Agent的运行时逻辑、异常处理    |
| EvoCoWork表现（in‑domain）    | \+4\.90                            | \+2\.64                            |
| EvoCoWork表现（cross‑office） | \+0\.03（几乎无收益）              | −1\.72（负迁移，bug导致退化）     |
| 主要风险                       | 规则只是文本，复杂场景无法强制生效 | 代码改动容易引入新缺陷、崩溃       |

## 论文核心结论（对应图1）

> 两种Harness自进化方法，都能在**见过的单模态任务上拿到性能提升；但这种提升不会自动迁移到多文件协同的跨办公任务**。

1. ACE靠文本规则，复杂协同任务迁移失效；
2. AHE虽然能改执行逻辑，但改动代码会引入新bug，复杂场景发生负迁移。

> 所以RSI评测不能只报整体平均分，**必须分开报告同域in‑domain和跨办公cross‑office两套指标**，否则会掩盖泛化失效、性能退化的问题[arXiv](https://arxiv.org/pdf/2610.14828?f_link_type=f_linkinlinenote&flow_extra=eyJpbmxpbmVfZGlzcGxheV9wb3NpdGlvbiI6MCwiZG9jX3Bvc2l0aW9uIjowLCJkb2NfaWQiOiJmYmQ2N2Q0MjJjNzYzZTgyLWI1YzVlNDFjNWUyNTgyMDUifQ%3D%3D)。

# EvoCoWork Figure1主图完整分析

> 实验条件：固定大模型GLM‑5\.3，共用MSA初始Harness $H_0$（基准未进化版本）；对比两种RSI自进化方法：**ACE（更新playbook规则手册）、AHE（直接修改Agent执行代码）**[arXiv](https://arxiv.org/pdf/2610.14828?f_link_type=f_linkinlinenote&flow_extra=eyJpbmxpbmVfZGlzcGxheV9wb3NpdGlvbiI6MCwiZG9jX3Bvc2l0aW9uIjowLCJkb2NfaWQiOiJmYmQ2N2Q0MjJjNzYzZTgyLWI1YzVlNDFjNWUyNTgyMDUifQ%3D%3D)。 数据集划分：
>
> - **In‑domain（同域）**：PPT / Word / Excel单模态任务（各20道，合计60道），进化阶段见过同类单模态任务；
> - **Cross‑office（跨办公）**：60道多文件协同任务，**完全不参与Feedback进化过程，只做最终OOD泛化测试**。
>
> 子图\(a\)：Final scores by task type —— 三类Harness在不同任务类型上的**绝对得分** 子图\(b\)：Gain over $H_0$ —— 相对于冻结基线$H_0$的**分数增益（Δ）**

## 子图\(a\) 绝对得分柱状图

- 横坐标：PPT、Word、Excel（单模态in‑domain）、Cross‑office跨办公；
- 三组柱子：蓝色 = Frozen $H_0$（原始未进化harness）；橙色 = ACE；绿色 = AHE。

1. **单模态PPT/Word/Excel**：ACE、AHE得分全部高于原始$H_0$。说明两种Harness进化方法，**在见过同类范式的单文件任务上，都实实在在拿到性能提升**。
2. **Cross‑office跨办公任务**：三类整体分数显著低于单模态，这说明多工件协同本身难度远高于单文件办公任务。
3. 关键现象：ACE略高于$H_0$，AHE反而略低于ACE，提升几乎消失。

> 肉眼看绝对分看不出问题：单模态涨分，跨办公数值差距不大；**真正的核心结论要看子图\(b\)增益图**。

## 子图\(b\) 相对增益图（核心结论图）

横坐标两组：In‑domain同域、Cross‑office跨办公；纵坐标：相对于$H_0$的分数变化（points）。

- **ACE**：in‑domain **\+4\.90分**；cross‑office仅 **\+0\.03分**（落在实验噪声区间≈几乎无提升）
- **AHE**：in‑domain **\+2\.64分**；cross‑office **−1\.72分（负迁移，性能退化）**

### 解读关键点

1. ✅ **同域（单模态）都涨分**：ACE/AHE经过Feedback单模态任务进化之后，**在同类未见过的单文件任务确实获得收益**，证明RSI是有效的，能学到针对单模态的改进策略。
2. ❗**几乎没有向跨办公协同任务迁移**：

   - ACE：单模态涨分全部无法迁移到多文件协同；跨办公几乎零增益；
   - AHE：不但没有迁移收益，反而出现性能倒退；论文附录定位根源：AHE新增的执行代码引入bug，在跨办公复杂场景高频崩溃。
3. 实验噪声说明：论文标定$H_0$重跑噪声约 ±0\.37；ACE跨办公\+0\.03属于噪声；AHE −1\.72远大于噪声，属于真实退化。

## 整张图的科学含义（论文核心论点）

> Harness层递归自进化RSI，在训练见过的**单模态任务刷出来的性能提升，不会自动泛化到多文件协同的跨办公工作流**。

1. 如果只报告整体平均分，会掩盖这个现象：整体平均分上涨，但是跨办公任务可能不涨甚至下跌。
2. 所以评测RSI必须**分开报告in‑domain同域增益、cross‑office跨任务迁移增益**，不能只给一个综合总分。
3. 两种RSI范式各自局限：

   - **ACE（****修改playbook文本规则****）**：给agent增加大量经验提示规则，单模态有效；但是规则文本约束无法真正改变执行逻辑，遇到复杂多文件协同，规则无法落地，迁移失效。
   - **AHE（****改写agent运行时代码****）**：虽然可以改动执行逻辑，但容易引入新缺陷；复杂跨办公场景触发新增代码bug，造成负迁移。

## 配套现实启示

1. 不能仅凭单任务域上的RSI涨分，就宣称学到通用办公能力；
2. RSI评测协议必须把**迁移任务完全隔离，不能放进feedback训练集**；
3. 即使模型权重完全冻结，只修改harness外壳，依然会出现过拟合、负迁移。

### 汇报slide一句话caption

> Figure1：在GLM‑5\.3\+MSA种子下的最终得分与进化增益。ACE、AHE均在in‑domain单模态任务取得提升；但跨办公协同任务几乎无收益，AHE出现性能退化，证明单模态的harness改进不能自动迁移至多工件协同工作流。

### **1月份的论文思路**：@潘长在@刘壮

核心思路：把 EvoCoWork 的「Harness 层递归自进化（RSI）评测范式」迁移到 SkillTab‑Bench，**不改动表格数据集本身，重点进化 Agent 的技能调用外壳，同时把 in\-domain / cross\-domain 迁移作为核心评测维度**，用来检验技能编排、工具调用的泛化，而不是只测单任务正确率。

## 两者差异

- EvoCoWork：办公多工件（PPT/Word/Excel），进化对象是 Agent harness（playbook 或者执行代码），区分同域、跨办公迁移；
- SkillTab‑Bench：工业表格分析，核心是**技能池（表格专用技能 \+ 通用计算技能）、多轮对话 DAG、技能选择/参数/调用时序**。
- 目标：不再只评测固定 Agent 在固定提示下的效果；而是评测 Agent 能不能在失败轨迹上自我迭代，并且把学到的技能策略迁移到新领域表格任务。

## 两条进化路径（对应 ACE / AHE）

### ACE 版本（Agentic Context Engineering，优先先做，风险低）

进化对象：技能使用手册 `skill_playbook.md`，不改执行代码。

1. 收集失败轨迹：模型选错技能、参数错、调用顺序不对、跨轮忘记上下文、DAG 顺序违规；
2. 从失败样本提炼规则：什么时候优先用表格定位技能、多表关联怎么传参数、异常值诊断的调用次序、什么时候要校验中间结果；
3. 追加/更新 playbook，后续 Agent 把这份文档放进上下文；
4. 评测：在**训练域表格（in\-domain）**和**未见过的新行业表格（cross\-domain）**分别测指标（Avg@k、技能 F1、TPSR、SC）。

优点：稳定，不会引入代码 bug，适合先验证“技能经验能不能泛化”。

### AHE 版本（Agentic Harness Engineering，后续进阶）

进化对象：Agent 技能调度、路由、参数校验、错误恢复逻辑代码。

1. 基于失败轨迹，自动修改 harness：技能检索策略、参数合法性检查、调用失败重试、多轮状态维护逻辑；
2. 约束：模型权重冻结，只改调度层；
3. 重点监控负迁移：避免改完调度逻辑，在陌生行业表格上反而变差（对应 EvoCoWork 里 AHE 的退化问题）。

## 改造 Bench 的评测协议（核心点）

原有 SkillTab‑Bench：一次性跑所有任务，输出任务成功率、技能指标。 改造为 RSI 闭环流水线：

1. 划分：进化集（用来做 RSI 自我改进）\+ 同域测试集 \+ 跨域（新行业）测试集；跨域集全程不参与进化，只用来测迁移；
2. 迭代循环：Agent 在进化集上跑 → 收集失败轨迹 → RSI（ACE/AHE）更新 harness → 再次评估 in\-domain 和 cross\-domain；
3. 指标新增：

   - 原有：任务成功率、技能召回/精确率、表格定位指标；
   - 新增：**增益分离指标**：in\-domain 提升量、cross\-domain 提升量、是否负迁移；跟踪每一轮进化之后技能选择错误率、参数错误率、级联错误率的变化；
4. 对照基线：固定原始 Agent（无进化）、随机技能选择、只进化通用技能规则、只进化表格专属技能规则。

## 消融设计（对应你的论文审稿关注点）

- 消融 1：ACE，只更新自然语言技能手册；
- 消融 2：AHE，修改技能调度代码；
- 消融 3：仅在通用计算技能上进化；
- 消融 4：仅在表格专属技能上进化；
- 对照：不进化、oracle 技能选择上限。

用来回答：学到的是“领域表格特有的套路”，还是通用的表格技能编排能力。

## 风险控制（吸取 EvoCoWork 教训）

1. 隔离：跨域测试集绝不进入 RSI 训练闭环，防止泄露；
2. 检测负迁移：每一轮进化都同时看跨域指标，不能只报平均得分；
3. 安全：AHE 修改代码要加沙箱校验，防止自动生成的调度逻辑破坏技能沙箱、注入不安全调用；
4. 区分边界：RSI 改进的是**技能调用策略**，不是表格理解本身；表格理解错误不属于 harness 进化能解决的范围，分析错误来源时要拆开。

## 论文可以写的贡献点

- 将 Harness 层递归自进化范式引入表格智能体基准；
- 提出面向技能编排的 RSI 评测协议，区分同域拟合与跨行业迁移；
- 验证：基于文本 playbook（ACE）的技能经验迁移上限，以及直接修改调度代码（AHE）带来的潜在负迁移风险；
- 给出 Bench 新指标，用来诊断 Agent 自我改进是不是真学到了通用技能策略，而不是记住领域特例。
