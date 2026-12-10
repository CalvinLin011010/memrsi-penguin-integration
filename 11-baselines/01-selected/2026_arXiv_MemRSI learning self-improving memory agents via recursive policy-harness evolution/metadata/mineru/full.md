# MemRSI: Learning Self-Improving Memory Agents via Recursive Policy–Harness Evolution

Litong Liu<sup>\*2</sup>, Tianxin Wei<sup>\*†1</sup>, Yuanchen Bei<sup>3</sup>, Sikai Cheng<sup>2</sup>, Xuying Ning<sup>3</sup>, Zihao Li<sup>3</sup>, Zhining Liu<sup>3</sup>, Jiaru Zou<sup>4</sup>, Haonan Wang<sup>5</sup>, Zhenrui Yue<sup>3</sup>, Dongqi Fu<sup>1</sup>, Jianhui Sun<sup>1</sup>, Haixu Ma<sup>1</sup>, Yao Zhang<sup>1</sup>, Qifei Wang<sup>1</sup>, Ruiyi Li<sup>1</sup>, Serena Li<sup>1</sup>, Xiangjun Fan<sup>1</sup>, Bo Peng<sup>1</sup>, Weiwei Li<sup>1</sup>, Lizhu Zhang<sup>1</sup>

<sup>1</sup>Meta AI, <sup>2</sup>Georgia Institute of Technology, <sup>3</sup>University of Illinois Urbana-Champaign, <sup>4</sup>Stanford University, <sup>5</sup>National University of Singapore

<sup>∗</sup>Equal contribution, <sup>†</sup>Project lead.

Efective memory management enables personalized agents to use historical interactions and adapt to evolving user needs, and recent advances in reinforcement learning (RL) have opened new opportunities for learning memory management policies. However, memory policy learning typically relies on a harness designed in advance. As the policy improves, its remaining failure modes and learning needs change, while a fixed harness continues to organize interaction, feedback, and optimization according to its original design, which can limit further improvement. To address this challenge, this paper introduces MemRSI<sup>a</sup>, a framework for learning self-improving personal memory agents through recursive policy–harness evolution. MemRSI builds a multimodal Memory Environment with a structured Memory Bank, validated operations, source evidence, and outcome feedback; initializes the manager through Memory Policy Learning with SFT and State-Conditioned GRPO (SC-GRPO); and applies Recursive Policy–Harness Evolution, in which the manager diagnoses its own failures, revises the harness, and keeps a revision only when further learning improves memory utility. On three main multimodal long-term conversational memory benchmarks, MemRSI raises the average judge score by 8.6 points over the strongest controlled baseline. A policy trained only on Mem-Gallery also improves over its untrained manager in all seven unseen evaluation settings without adaptation, by up to 11.3 points. The benefits hold across 4B, 9B, and 27B memory managers and extend to diverse answer models, including proprietary LLMs such as GPT and Claude.

Date: November 26, 2026 Correspondence: Litong Liu (lliu607@gatech.edu), Tianxin Wei (tianxinwei@meta.com)

<sup>a</sup>Code is available at https://github.com/Litong-Liu/MemRSI.

∞Meta

## 1 Introduction

Large language model (LLM) agents (OpenAI, 2023; Yang et al., 2025) are increasingly deployed in longhorizon settings, such as software engineering (Yang et al., 2024b), web navigation (Zhou et al., 2024a), and personal assistance (Wang and Chen, 2025). These settings involve interactions that often extend across many sessions. The need for memory is particularly pronounced in personal assistance, where information shared in early sessions may be needed only long afterward (Bei et al., 2026; Maharana et al., 2024). For example, a user may share a photograph of a plant, later correct its name, and describe a change in its condition weeks afterward. In such settings, relying on the entire conversation history is insuficient, as models become less reliable over long inputs (Liu et al., 2024; Wu et al., 2025; Li et al., 2025) and the raw history leaves the current state implicit.

Agents thus need a memory that selects and stores information across sessions. Earlier systems decide what to remember using hand-designed rules (Packer et al., 2023; Chhikara et al., 2025; Wang and Chen, 2025). Following the success of RL in post-training language models (Ouyang et al., 2022; DeepSeek-AI, 2025), recent methods train a memory manager to make these decisions, using the accuracy of later answers as reward (Yan et al., 2025; Wang et al., 2025). Subsequent work refines this sparse outcome reward with intermediate and decision-level signals (Shen et al., 2026; Ma et al., 2026; Yan et al., 2026).

However, continued memory-policy improvement faces a central challenge: the learning and testing loop is usually organized by a harness designed in advance, while the policy’s needs evolve. The harness determines how the manager interacts with memory, receives feedback, and turns experience into policy updates (Shao et al., 2024). As the policy improves, its remaining failure modes and learning needs change, but a fixed harness cannot adjust this guidance accordingly. For memory agents, persistent state and interdependent operations make these needs especially dependent on current behavior: a failed answer may reflect an earlier write, a later update, retrieval, or answering (Liu et al., 2026a). Connecting outcomes to memory interactions and supporting evidence makes it possible to identify where the harness should adapt (Sutton and Barto, 2018).

Memory research improves agents through several complementary routes. Mem0 and A-Mem use designed prompts to extract, link, and revise memory entries (Chhikara et al., 2025; Xu et al., 2025), while MemGPT, MIRIX, and M<sup>2</sup>A organize memory interaction through hierarchies or specialized components (Packer et al., 2023; Wang and Chen, 2025; Feng et al., 2026). Memory-R1 and Mem-α train memory decisions from downstream outcomes (Yan et al., 2025; Wang et al., 2025); MemBuilder, Fine-Mem, and Memory-R2 further improve the feedback used for learning these decisions (Shen et al., 2026; Ma et al., 2026; Yan et al., 2026). These methods improve memory content or policy behavior within a chosen prompt, workflow, or training design, while the procedure for further improving the manager is generally prescribed (Fig. 1, left). What remains less explored is how the manager ’s own memory experience can guide revisions to that design as its limitations change. Recursive self-improvement (RSI) ofers a general route to this adaptation (Good, 1966; Schmidhuber, 2007): the current manager identifies emerging weaknesses from memory construction and use, proposes a harness revision, and learns from the revised process.

To address this mismatch, this paper introduces MemRSI, a unified framework for learning self-improving personal memory agents through recursive policy–harness evolution (Fig. 1, right). Following Memory-R1 (Yan et al., 2025), MemRSI assigns memory construction and question answering to two models. A trainable memory manager writes a persistent Memory Bank, and a frozen answer agent reads the bank to answer questions. The Memory Environment integrates multimodal observations, Memory Bank, validated state transitions, source-evidence access, and outcome feedback. The Memory Bank organizes current states, historical episodes, and atomic evidence; execution and feedback records make the manager’s behavior available for diagnosis. Within this environment, Memory Policy Learning initializes the manager through SFT and RL. Recursive Policy–Harness Evolution then adapts the harness to the policy’s current learning needs: the manager diagnoses its experience, proposes a revision, and learns under the revised harness (Fig. 3). Each revision is judged by the memory utility obtained after further learning under a fixed read protocol. Successful policy–harness pairs guide subsequent rounds, keeping the improvement mechanism responsive to the

Figure 1 Fixed-harness RL versus MemRSI. Left: the harness stays fixed while the policy improves. Right: MemRSI uses the manager’s successes and failures to revise the harness, continues learning, and keeps the revised policy–harness pair when validation improves.

## policy it trains.

Extensive experiments on eight evaluation settings against eleven memory baselines demonstrate the scalability of MemRSI across 4B, 9B, and 27B memory managers, with an average gain of 8.6 judge points over the strongest baseline on the three main multimodal long-term conversational memory benchmarks. Recursive evolution further improves the outcome-trained 9B and 27B managers. The evolved 9B policy generalizes to seven additional evaluation settings without adaptation. The resulting memories also benefit diverse answer models, including proprietary LLMs such as GPT and Claude.

Main contributions are summarized as follows:

• Stateful Multimodal Memory Environment. We integrate a structured Memory Bank, validated memory interactions, original-evidence access, and controlled outcome feedback, providing a foundation for policy learning and diagnosis of the agent’s changing needs.

• Recursive Policy–Harness Evolution. We introduce agent-driven revisions grounded in the current manager’s memory experience, retaining the revised policy–harness pair only when further learning improves memory utility and inheriting useful changes into subsequent rounds.

• ExtensiveEmpiricalValidation. Experiments demonstrate consistent improvements across memory managers from 4B to 27B parameters, strong transfer to seven additional evaluation settings without adaptation, and generalization across diverse answer models, including GPT and Claude.

## 2 Related Work

Memory for multimodal agents. Agent memory has progressed from preserving long histories to organizing and learning reusable knowledge (Huang et al., 2026). Hierarchical and summarization-based systems extend usable context (Packer et al., 2023; Zhong et al., 2024; Park et al., 2023), while Mem0, A-Mem, and Zep maintain editable, linked entries (Chhikara et al., 2025; Xu et al., 2025; Rasmussen et al., 2025). Multimoda systems organize textual and visual knowledge and recover original evidence when summaries are insuficient (Wang and Chen, 2025; Feng et al., 2026; Zhu et al., 2026); other methods learn from audiovisual streams or anticipate the evidence needed for future questions (Long et al., 2025; Zou et al., 2026; Sun et al., 2026). Memory benchmarks expose the demands of temporal reasoning, knowledge updates, visual grounding, and evidence recovery (Maharana et al., 2024; Wu et al., 2025; Bei et al., 2026; Guo et al., 2026; Liu et al., 2026a). Following advances in RL post-training (Ouyang et al., 2022; Shao et al., 2024; DeepSeek-AI, 2025), learned managers optimize memory decisions from downstream feedback (Yan et al., 2025; Wang et al., 2025; Yu et al., 2026a; Du et al., 2026). Long-horizon optimization and memory-specific methods improve feedback and credit assignment (Zhou et al., 2024b; Feng et al., 2025; Shen et al., 2026; Ma et al., 2026; Yan et al., 2026), while CMI-Mem supplements QA rewards with a query-independent information signal (Wang et al., 2026b). Memory construction and reading can themselves adapt: MemSkill evolves the skills that guide extraction, and EvolveMem revises its retrieval configuration from diagnosed failures (Zhang et al., 2026c; Liu et al., 2026b). These advances largely focus on memory organization, retrieval, or valuation under a harness designed in advance. Yet memory operations induce persistent, interdependent state changes: a later update can invalidate an earlier write, and a visual summary can omit evidence needed by a future question. Stored content and aggregate answer scores alone cannot reveal which operation introduced a failure or which source observation it misrepresented. MemRSI links current state, historical changes, and atomic multimodal evidence to the operations that produced them, making downstream failures traceable to memory decisions and their original sources.

Self-improving agents. Self-improving agents have progressed from accumulating experience to revising their own design and updating their own weights. With model weights fixed, agents accumulate reflections, insights, and reusable strategies (Shinn et al., 2023; Zhao et al., 2024; Suzgun et al., 2026; Zhang et al., 2025a; Ouyang et al., 2026), and this stored experience supports continual learning (Zheng et al., 2026; Wei et al., 2025); MemEvolve further evolves the memory design that holds it (Zhang et al., 2026a). Beyond stored experience, agents search over prompts, designs, or executable agent code (Yang et al., 2024a; Fernando et al., 2024; Hu et al., 2025; Zhang et al., 2026d; Yin et al., 2025; Zelikman et al., 2024). Recent work extends this search to agent harnesses (Lee et al., 2026a,b; Zhang et al., 2026b; Wei et al., 2026a; Ning et al., 2026), including over continual task streams (Xiao et al., 2026; Liu et al., 2026c); SIM (Yu et al., 2026b) records the rationale and outcomes of earlier harness edits so that optimization can continue across benchmarks and policy models. Self-improvement also reaches the model weights: SkillRL evolves skills alongside policy training (Xia et al., 2026), and Self-Improving Memory (Chen et al., 2026) has a model rewrite its own memory instructions and then distills the improved behavior into its weights. Terminal-RSI makes this process recursive, writing experience back into the model so that each improved terminal agent helps train its successor (Yang et al., 2026). The training procedure and the policy can also be adapted together, an idea with a long history in reinforcement learning: population based training evolves hyperparameters with policy weights (Jaderberg et al., 2017), AutoRL automates such design choices more broadly (Parker-Holder et al., 2022), and Eureka lets an LLM write reward code and refine it from training feedback (Ma et al., 2024). For LLM agents, harness adaptation is likewise coupled with policy training, as in Self-HPO, HarnessRL, and Continual Harness (We et al., 2026b; Wang et al., 2026a; Karten et al., 2026). Self-HPO selects executable revisions for the current policy before further training; HarnessRL adapts sampling, guidance, and rubric criteria; Continual Harness refines harness state online and updates the model from teacher-relabeled rollouts. These frameworks use failure history to adapt execution scafolds, experience stores, or task-level learning signals, but they are not designed for memory. For personal memory, stored knowledge is shaped by interdependent operations, so revising the harness well requires evidence that traces outcomes back to those operations. MemRSI defines a memory-specific recursive framework in which the current manager uses environment states, operation histories, and source evidence to revise its harness, which can cover how memory is built and read, wha feedback is measured, and how that feedback updates the policy; the revised policy–harness pair is retained only when further learning improves utility under a fixed read protocol.

## 3 Methodology

A memory policy trained under a fixed harness eventually stops improving: the feedback that helped it early on no longer matches the mistakes it still makes. MemRSI lets the policy revise that harness itself. The Memory Environment records how each memory decision changes the bank and afects later answers (§3.1); Memory Policy Learning trains a capable manager under the initial harness (§3.2); Recursive Policy–Harness Evolution then has the manager diagnose its remaining failures, propose a harness revision, and keep it only if learning under it improves memory quality (§3.3).

Throughout, H denotes the agent harness, which governs how the manager interacts with memory, what feedback it receives, and how that feedback updates the policy; θ denotes the policy parameters. Memory Policy Learning produces the initial pair $( \theta _ { 0 } , H _ { 0 } )$ , and Recursive Policy–Harness Evolution revises θ and H together.

## 3.1 Stateful Multimodal Memory Environment

In the Memory Environment, the manager reads each session and writes changes into a persistent Memory Bank; later, a fixed reader answers questions from that bank, and answer quality is the feedback (Fig. 2). A deterministic executor applies validated changes, and every entry keeps links to its source evidence and to the operations that produced it, so outcomes can be traced back to decisions.

Memory Bank. A personal memory must retain current knowledge without losing the historical and observational evidence that later questions may require. A raw transcript keeps every observation but leaves the current state implicit (Maharana et al., 2024); a rolling summary keeps the current state but loses what it replaced (Packer et al., 2023).

The memory bank therefore separates what is true now, how it came to be, and what was actually observed (Fig. 2):

$$
\mathcal {M} _ {t} = (\mathcal {S} _ {t}, \mathcal {H} _ {t}, \mathcal {R} _ {t}),\tag{1}
$$

where (i) the State $S _ { t }$ holds the currently valid knowledge about each entity and keeps only the new value when a later observation supersedes an entry; (ii) the History $\mathcal { H } _ { t }$ records what happened to the user as a chain of dated events across sessions, preserving an order that a single state entry cannot show; and (iii) the

Figure 2 Memory Environment. The manager writes one transaction per session to the Memory Bank, forming a write trajectory $\tau _ { j }$ . SC-GRPO compares transactions sampled for the same session from a shared memory state (§3.2), each scored by $R _ { \mathrm { Q A } }$ , the optional $R _ { \mathrm { i m g } } ,$ , and $R _ { \mathrm { f m t } }$

Records $\mathcal { R } _ { t }$ store individual facts, instructions, and visual observations as atomic entries, each linked to the session it came from.

The manager described next maintains all three layers through ADD, UPDATE, DELETE, and NOOP operations (Yan et al., 2025).

Memory management. In long-horizon personal assistance, a conversation is a sequence of sessions $s _ { 1 : T }$ each containing dialogue and images. The memory manager $\pi _ { \theta }$ (the manager for short) reads each incoming session $s _ { t }$ together with a view of the existing memory bank $\mathcal { M } _ { t - 1 }$ . It then writes a transaction $a _ { t }$ , an ordered sequence of memory operations. The executor validates operation types, layers, and source references, and applies accepted operations to the persistent bank:

$$
\begin{array}{c} a _ {t} \sim \pi_ {\theta} (\cdot | s _ {t}, \mathcal {M} _ {t - 1}), \\ \mathcal {M} _ {t} = \mathrm{Execute} (\mathcal {M} _ {t - 1}, a _ {t}). \end{array}\tag{2}
$$

At question time, the environment’s frozen retriever selects entries and their original source evidence from $\mathcal { M } _ { T }$ for a question $q ,$ and an answer agent produces the answer from them. The objective is to learn manager parameters θ that maximize the expected answer quality,

$$
\max _ {\theta} \mathbb {E} _ {(s _ {1: T}, q) \sim p _ {\mathrm{data}}} \mathbb {E} _ {\tau \sim P _ {\theta} (\cdot | s _ {1: T})} \big [ \operatorname{Score} (q, \mathcal {M} _ {T} (\tau)) \big ],\tag{3}
$$

where $p _ { \mathrm { d a t a } }$ is the distribution of conversation–question pairs, $\tau = ( a _ { 1 } , \dots , a _ { T } )$ is the write trajectory generated by Eq. 2, and $\mathrm { S c o r e } ( q , \mathcal { M } _ { T } ( \tau ) )$ is the quality of the answer produced by the answer agent from $\mathcal { M } _ { T }$

Source-linked answering. Compressed entries may omit details a future question needs. Each retrieved entry therefore carries source links that resolve the corresponding dialogue rounds and images, so the answer agent can inspect evidence that a summary may omit.

Provenance for self-improvement. A wrong answer may originate from an early omission, a later update, or a record that was never retrieved. The final bank alone does not identify the responsible decision. We therefore preserve source links, the operation history and replaced versions, and the entries exposed to the reader for each question. With these records, a wrong answer can be traced back to the entries the reader saw, the operations that wrote them, and the observations they came from. This reveals, for example, a description that lacks visual support, an update that overwrote earlier knowledge, or evidence that was never retrieved. Because execution is deterministic, the trace also supports controlled tests: remove a suspected operation, replay the rest, and see whether the answer changes.

Figure 3 Overview of MemRSI. (A) The manager builds source-linked memory for future answering. (B) Outcomes are traced to operations and evidence. The manager diagnoses them, proposes a harness revision, and keeps it if validation improves. Step 3 lists the revisable components: memory environment $\left( H ^ { \mathrm { m e m } } \right)$ , learning signals $\left( H ^ { \mathrm { s i g } } \right)$ and optimization setup $( H ^ { \mathrm { o p t } } )$ .

## 3.2 Memory Policy Learning

Memory Policy Learning produces the initial pair $( \theta _ { 0 } , H _ { 0 } )$ in two steps. SFT establishes valid transaction structure, layers, operations, and source references; SC-GRPO then trains preferences among executable memory decisions under the fixed initial harness $H _ { 0 }$ until validation performance saturates. We denote the resulting policy $E _ { 0 } ;$ its parameters are $\theta _ { 0 }$ . Its executed decisions and outcomes become the evidence from which the later revisions start.

Environment-generated SFT data. We generate SFT examples with Gemini 3.1 Pro inside the Memory Environment, so that demonstrations follow its observation and writing interface. Each example pairs a multimodal session and its preceding memory state with a teacher-generated transaction in the environment’s operation format. The teacher uses the environment specification to generate memory updates with the appropriate layers and source references; audited transactions provide the supervision targets. SFT optimizes transaction tokens while excluding the session and memory prompts from the loss. This aligns the manager with executable memory behavior before downstream utility optimization.

State-Conditioned GRPO. A reliable comparison must isolate the current session’s memory decisions from the history they inherit. We instantiate Group Relative Policy Optimization (GRPO) (Shao et al., 2024) at the session level, conditioning each rollout group on the same historical memory state. We call this State-Conditioned GRPO (SC-GRPO). For session $s _ { t } .$ the historical environment state is built from preceding sessions and includes the current bank $\mathcal { M } _ { t - 1 }$ . The manager generates G independent rollouts from this shared history; each rollout consists of a transaction and its execution on a private copy of the environment

state:

$$
\begin{array}{r l} & a _ {t} ^ {(j)} \sim \pi_ {\theta} (\cdot | s _ {t}, \mathcal {M} _ {t - 1}), \\ & \mathcal {M} _ {t} ^ {(j)} = \mathrm{Execute} (\mathcal {M} _ {t - 1}, a _ {t} ^ {(j)}), \qquad j = 1, \ldots , G. \end{array}\tag{4}
$$

Thus candidates face the same observed past and difer in their current memory decisions. Each candidate bank is then scored by how well the frozen retriever and answer agent answer the questions assigned to this session, Q<sub>t</sub>. A question is assigned to the session in which its last supporting clue appears, and it is never shown to the manager. Scoring $\mathcal { M } _ { t } ^ { ( j ) }$ on $\mathcal { Q } _ { t }$ is thus a session-level surrogate for the objective on the final bank $\mathcal { M } _ { T }$ in Eq. 3. The reward for candidate $j$ is

$$
R _ {j} = R _ {\mathrm{QA}, j} - R _ {\mathrm{fmt}, j} + \lambda_ {\mathrm{img}} R _ {\mathrm{img}, j},\tag{5}
$$

where $R _ { \mathrm { Q A } }$ measures answer quality and $R _ { \mathrm { f m t } }$ penalizes transactions that are not well formed. $R _ { \mathrm { i m g } }$ is an optional term designed for tasks that depend heavily on visual evidence, weighted by $\lambda _ { \mathrm { i m g } }$ . It checks visual records against their source images and rewards descriptions that identify the right image among similar ones. Rewards are standardized within each group,

$$
A _ {j} = \frac {R _ {j} - \bar {R}}{\mathrm{std} (R _ {1 : G}) + \epsilon}, \qquad \bar {R} = \frac {1}{G} \sum_ {j = 1} ^ {G} R _ {j},\tag{6}
$$

and the advantage $A _ { j }$ is applied to all tokens of transaction j through the clipped GRPO objective with KL regularization.

Under $H _ { 0 } ,$ , what feedback is measured and how it is assigned are fixed before training begins. As the policy improves, however, the mistakes it still makes change, and a feedback rule chosen in advance cannot follow them. Once the policy saturates under $H _ { 0 } ,$ , further gains require revising that rule, and which revision helps can only be seen from the failures of the trained policy.

## 3.3 Recursive Policy–Harness Evolution

Each round of Recursive Policy–Harness Evolution has four steps (Fig. 3): the manager reads a report on its own failures, proposes a harness revision, trains under the revised harness for a fixed budget, and keeps the revision only if memory quality improves. Because the proposer is the current manager, each revision targets the failures of the current policy.

Harness components. In existing memory-training procedures, the harness, including its feedback rules, is typically prescribed before optimization (Shen et al., 2026; Ma et al., 2026; Yan et al., 2026). We instead evolve the pair (θ, H), where the harness has three components, $H = ( H ^ { \mathrm { m e m } } , H ^ { \mathrm { s i g } } , H ^ { \mathrm { o p t } } )$ , each a possible revision target (Fig. 3). H<sup>mem</sup> governs how the bank is constructed and how records are retrieved (§3.1). H<sup>sig</sup> determines what feedback is measured, such as which outcomes are scored and how they become rewards. $H ^ { \mathrm { o p t } }$ determines how that feedback enters the policy update, such as how rewards become advantages and how the update is regularized. Which components are worth revising is left to the recursive process rather than fixed in advance (§4.4). Learning under H for B optimizer updates is written

$$
\theta^ {\prime} = \mathcal {U} _ {H} ^ {(B)} (\theta).\tag{7}
$$

Across revisions, the update budget B and the evaluation read path stay fixed.

Diagnosis from memory traces. The manager uses evidence from its current decisions to choose what to revise. The report $\mathcal { D } _ { k }$ combines training statistics with traces linking exposed entries to their writing operations, versions, and original observations. These traces expose stale states, missing updates, or unsupported descriptions and point to the harness component worth revising.

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1 Recursive memory-agent self-improvement
Require: initial manager $\theta_0$ and harness $H_0$ (§3.2); update budget $B$; rounds $K$; validation score $V$
1: for $k = 0, \ldots, K - 1$ do
2: $\mathcal{D}_k \leftarrow$ diagnostic report from the training rollouts of $\pi_{\theta_k}$, traced through the memory bank
3: $r_k \sim \pi_{\theta_k}(\cdot \mid \mathcal{D}_k, H_k)$ ▷ manager proposes a revision
4: $H_k' \leftarrow H_k \oplus r_k$ ▷ implement
5: if $H_k'$ fails verification then
6: $(\theta_{k+1}, H_{k+1}) \leftarrow (\theta_k, H_k)$; continue
7: end if
8: $\theta_k' \leftarrow \mathcal{U}_{H_k'}^{(B)}(\theta_k)$ ▷ train under the revised harness
9: if $V(\theta_k') &gt; V(\theta_k)$ then
10: $(\theta_{k+1}, H_{k+1}) \leftarrow (\theta_k', H_k')$ ▷ promote the pair
11: else
12: $(\theta_{k+1}, H_{k+1}) \leftarrow (\theta_k, H_k)$ ▷ reject
13: end if
14: end for
15: return $(\theta_K, H_K)$
</div>

Revision hypotheses and executable constraints. The current manager turns its diagnosis into an executable revision:

$$
r _ {k} \sim \pi_ {\theta_ {k}} (\cdot | \mathcal {D} _ {k}, H _ {k}), \qquad H _ {k} ^ {\prime} = H _ {k} \oplus r _ {k},\tag{8}
$$

where $H _ { k } \oplus r _ { k }$ denotes the harness with the revision applied. A proposal identifies its target weakness, changed component, and expected learning efect. For example, a diagnosis that the bank confuses similar images could lead to a revision of how records are constructed $\left( H ^ { \mathrm { m e m } } \right)$ , of which outcomes are scored $( H ^ { \mathrm { s i g } } )$ or of how the resulting rewards update the policy $( H ^ { \mathrm { o p t } } ) ;$ a proposal may change several components at once. Before policy learning, each revision is checked to run on the intended decisions and produce finite learning signals; a revision that fails is rejected without training.

Selection for learning gains. A revision’s value shows only after the policy has learned under it, so selection compares memory utility after adaptation. With the evaluation protocol held fixed, the gain of a candidate revision is

$$
\Delta V _ {k} (r _ {k}) = V \left(\mathcal {U} _ {H _ {k} \oplus r _ {k}} ^ {(B)} (\theta_ {k})\right) - V (\theta_ {k}).\tag{9}
$$

In each round, one candidate that passes the checks is trained from the retained checkpoint. Writing $\theta _ { k } ^ { \prime } =$ $\mathcal { U } _ { H _ { k } ^ { \prime } } ^ { ( B ) } ( \theta _ { k } )$ , the manager and harness advance together only if the gain is positive:

$$
(\theta_ {k + 1}, H _ {k + 1}) = \left\{ \begin{array}{l l} (\theta_ {k} ^ {\prime}, H _ {k} ^ {\prime}), & \Delta V _ {k} (r _ {k}) > 0, \\ (\theta_ {k}, H _ {k}), & \mathrm{otherwise}, \end{array} \right.\tag{10}
$$

where V is a validation score on conversations held out from policy training and defined before evolution starts. Reusing these conversations makes the gate a development signal; matched-continuation controls separately assess the efect of revision beyond the extra updates. A rejected revision leaves the pair unchanged, and the next proposal starts from the same pair. We index retained pairs as $E _ { 0 } , E _ { 1 } , . . . ,$ so $E _ { i }$ is the pair after the i-th accepted revision. Algorithm 1 summarizes the loop.

Recursive coupling. Each improvement changes which failures remain, so the next proposal must come from the updated agent. The retained manager stays the proposer in Eq. 8: its new memory outcomes refresh the diagnostic evidence, while $H _ { k + 1 }$ carries the useful mechanisms forward. Each revision therefore builds on both the current behavior and the revisions before it (§4.4).

## 4 Experiments

In this section, we conduct comprehensive experiments to address three research questions:

• RQ1: Memory quality. Does MemRSI outperform memory baselines, and how much does each of its components contribute?

• RQ2: Generalization. Does learned memory transfer across benchmarks, answer agents, manager sizes, and model families?

• RQ3: Recursive evolution. How much does Recursive Policy–Harness Evolution improve an SC-GRPO policy, and what changes drive those gains?

## 4.1 Setup

Benchmarks and protocol. Experiments are conducted on three main benchmarks: Mem-Gallery (Bei et al., 2026) for long-term multimodal conversational memory, MemEye (Guo et al., 2026) for fine-grained visual evidence and temporal change, and LoCoMo (Maharana et al., 2024) for reasoning over extended multisession dialogue. Five further settings measure transfer without target training or checkpoint selection: MemLens (Ren et al., 2026), LongMemEval (Wu et al., 2025), LongMemEval-v2 Web and Enterprise (Wu et al., 2026), and PersonaMem (Jiang et al., 2025). Together with MemEye and LoCoMo, these give seven settings unseen by the Mem-Gallery policy. The default answer agent is Qwen3.5-9B, with the same prompt and decoding for the controlled memory baselines; every answer is graded by a frozen Llama-3.3 judge. MemRSI retrieves ten evidence units with GME (Zhang et al., 2025b) and resolves their original source rounds.

Baselines and metrics. To evaluate the efectiveness of MemRSI, we compare it with eleven representative memory baselines in two categories. (i) Training-free memory systems: Full Memory (Text), FIFO, RAG (Bei et al., 2026), Generative Agents (Park et al., 2023), MemGPT (Packer et al., 2023), Full Memory (Multimodal), NGM (Fisher, 2025), AUGUSTUS (Jain et al., 2025), and UniversalRAG (Yeo et al., 2026). These methods cover full-history, structured memory, and retrieval-based approaches. (ii) Trained memory managers: Memory-R2 (Yan et al., 2026) and MemAgent (Yu et al., 2026a), which optimize memory management through learned policies. For fair comparisons, all eleven baselines use the same frozen answer agent, while retaining their respective memory construction and retrieval mechanisms. We additionally include GPT-5.6 Luna and Claude Sonnet 5 as frontier model references, which perform memory writing and question answering using their own models and are reported separately from the controlled baselines. The primary metric is the judge score, defined as the mean grade assigned by a frozen Llama-3.3 judge under a five-level rubric. We report overall and question-family-level judge scores, while PersonaMem uses normalized multiple-choice exact match.

Implementation. The default manager is Qwen3.5-9B, and Gemma4-4B and Qwen3.8-27B test other sizes and model families. We compare four manager stages, each adding one component: MemRSI-Env (Memory Environment; Env in compact plots), MemRSI-Warmup (+SFT), SC-GRPO (E ), and MemRSI (+Recursive Policy–Harness Evolution). In the main table, MemRSI denotes the final policy trained on each benchmark. The transfer study uses only the Mem-Gallery-trained policy. Full settings appear in Appendix A.

## 4.2 Memory Quality (RQ1)

The Memory Environment already gives a strong memory before any training. With no post-training, MemRSI-Env matches or exceeds the strongest training-free method on all three benchmarks and outperforms both trained baselines on two of them (Table 1). Its lead is largest on LoCoMo, where questions connect events scattered across many sessions and the dated History layer keeps them in order, and smallest on Mem-Gallery, where human-written captions already make visual evidence easy to find.

MemRSI achieves the best score on all three benchmarks. MemRSI averages 77.5, 8.6 points above the strongest baseline, UniversalRAG, and also outperforms GPT and Claude, which write and answer with their own frontier models. Where the gain comes from difers by benchmark. On LoCoMo, the layered bank of MemRSI-Env already supplies most of the margin; on Mem-Gallery, most of it comes from training, led by reasoning questions that combine several pieces of evidence (78.5 to 85.5).

Sparse memories score well on questions that call for declining. Two question families reverse the usual ranking: Mem-Gallery management, which includes answer-refusal questions, and LoCoMo open–robustness, which includes questions the history cannot answer. FIFO answers almost no direct LoCoMo question (3.4) yet has the best open–robustness score (84.5); on Mem-Gallery it scores 3.7 on reasoning but 70.9 on management. A memory that keeps little gives the answer agent little to work with, so it often declines, and on these questions declining is correct. A richer memory pulls the other way: when the bank holds many related observations, the answer agent more often finds something that looks relevant and answers instead of declining. Accordingly, answer refusal is the category where MemRSI drops most relative to MemRSI-Env on Mem-Gallery (90.5 to 86.9; Table 4), while refusals on questions that the evidence does support remain rare (Fig. 15). The lower scores on these families therefore reflect how much the bank exposes, not missing knowledge.

<table><tr><td rowspan="2">Method / Model</td><td colspan="4">Mem-Gallery</td><td colspan="4">MemEye</td><td colspan="4">LoCoMo</td></tr><tr><td>Ext.</td><td>Reas.</td><td>Mgmt.</td><td>Avg.</td><td>Y1</td><td>Y2</td><td>Y3</td><td>Avg.</td><td>Dir.</td><td>Comp.-T.</td><td>Open-R.</td><td>Avg.</td></tr><tr><td colspan="13">Frontier capacity references</td></tr><tr><td>GPT-5.6 Luna</td><td>89.4</td><td>74.1</td><td>86.9</td><td>85.2</td><td>64.8</td><td>62.6</td><td>74.8</td><td>64.6</td><td>76.5</td><td>70.4</td><td>59.6</td><td>70.0</td></tr><tr><td>Claude Sonnet 5</td><td>86.2</td><td>84.8</td><td>81.7</td><td>85.2</td><td>62.4</td><td>52.8</td><td>64.5</td><td>57.2</td><td>76.5</td><td>71.7</td><td>70.0</td><td>73.2</td></tr><tr><td colspan="13">Training-free memory methods</td></tr><tr><td>Full Memory (Text)</td><td>39.0</td><td>23.4</td><td>74.6</td><td>38.7</td><td>19.1</td><td>24.5</td><td>38.9</td><td>23.7</td><td>24.5</td><td>21.1</td><td>80.4</td><td>38.9</td></tr><tr><td>FIFO</td><td>20.5</td><td>3.7</td><td>70.9</td><td>24.7</td><td>28.4</td><td>23.2</td><td>33.9</td><td>26.1</td><td>3.4</td><td>5.1</td><td>84.5</td><td>25.6</td></tr><tr><td>RAG</td><td>50.7</td><td>57.0</td><td>82.1</td><td>56.3</td><td>32.5</td><td>29.4</td><td>52.7</td><td>32.9</td><td>58.1</td><td>44.4</td><td>79.5</td><td>60.2</td></tr><tr><td>Generative Agents</td><td>29.8</td><td>21.5</td><td>78.7</td><td>33.7</td><td>27.5</td><td>22.0</td><td>46.4</td><td>27.2</td><td>14.2</td><td>15.1</td><td>84.5</td><td>33.2</td></tr><tr><td>MemGPT</td><td>48.3</td><td>51.6</td><td>78.0</td><td>53.0</td><td>33.9</td><td>28.0</td><td>47.3</td><td>27.2</td><td>58.7</td><td>43.1</td><td>78.6</td><td>59.8</td></tr><tr><td>Full Memory (Multimodal)</td><td>34.6</td><td>11.2</td><td>67.2</td><td>33.5</td><td>33.9</td><td>29.8</td><td>45.5</td><td>32.4</td><td>13.8</td><td>11.4</td><td>80.6</td><td>32.3</td></tr><tr><td>NGM</td><td>88.1</td><td>70.1</td><td>87.3</td><td>83.3</td><td>74.8</td><td>52.4</td><td>79.8</td><td>62.6</td><td>48.7</td><td>35.6</td><td>79.8</td><td>53.3</td></tr><tr><td>AUGUSTUS</td><td>66.1</td><td>61.4</td><td>79.5</td><td>67.4</td><td>67.5</td><td>46.6</td><td>72.7</td><td>55.9</td><td>44.7</td><td>33.3</td><td>81.1</td><td>51.0</td></tr><tr><td>UniversalRAG</td><td>90.1</td><td>70.6</td><td>73.5</td><td>83.3</td><td>75.8</td><td>52.8</td><td>76.4</td><td>63.4</td><td>58.2</td><td>44.6</td><td>78.6</td><td>60.0</td></tr><tr><td colspan="13">External trained managers</td></tr><tr><td>Memory-R2</td><td>75.8</td><td>49.1</td><td>83.6</td><td>74.0</td><td>80.0</td><td>62.1</td><td>81.4</td><td>67.0</td><td>53.3</td><td>39.8</td><td>77.4</td><td>55.8</td></tr><tr><td>MemAgent</td><td>36.3</td><td>18.2</td><td>79.9</td><td>40.3</td><td>35.1</td><td>28.2</td><td>35.7</td><td>33.6</td><td>27.3</td><td>22.2</td><td>82.8</td><td>38.6</td></tr><tr><td colspan="13">Ours: Qwen3.5-9B memory policy</td></tr><tr><td>MemRSI-Env</td><td>84.4</td><td>78.5</td><td>89.9</td><td>83.8</td><td>73.1</td><td>57.7</td><td>75.4</td><td>64.6</td><td>71.1</td><td>56.4</td><td>78.8</td><td>68.8</td></tr><tr><td>MemRSI-Warmup</td><td>85.8</td><td>77.8</td><td>82.1</td><td>83.2</td><td>73.4</td><td>63.8</td><td>75.0</td><td>68.1</td><td>72.9</td><td>60.9</td><td>80.2</td><td>71.3</td></tr><tr><td>MemRSI</td><td>89.3</td><td>85.5</td><td>87.3</td><td>88.0</td><td>80.4</td><td>64.0</td><td>75.5</td><td>70.6</td><td>76.3</td><td>64.5</td><td>80.7</td><td>74.0</td></tr></table>

Table 1 Answer quality on the three main benchmarks (Llama-3.3 judge, %). Ext./Reas./Mgmt.: extraction/reasoning/management; Y1–Y3: MemEye levels; Dir./Comp.-T./Open-R.: direct/compositional–temporal/open–robustness. Controlled methods share the Qwen3.5-9B answer agent; GPT and Claude write and answer with their own models. MemRSI-Env uses the Memory Environment without post-training, and MemRSI-Warmup adds SFT. Bold marks the best average, computed over all questions including categories not shown.

<table><tr><td colspan="2">Memory Environment</td><td colspan="2">Memory Policy Learning</td><td colspan="2">Recursive Policy-Harness Evolution</td></tr><tr><td>Free-form memory (w/o Environment)</td><td>78.20</td><td>+ SFT</td><td>83.22</td><td>Matched continuation</td><td>84.36</td></tr><tr><td>Structured memory (MemRSI-Env)</td><td>83.80</td><td>+ Standard GRPO</td><td>81.65</td><td>Fixed best-evolved harness</td><td>86.33</td></tr><tr><td></td><td></td><td>+ SC-GRPO ( $E_0$ )</td><td>85.62</td><td>Recursive evolution ( $E_4$ )</td><td>88.03</td></tr></table>

Table 2 Component ablation on Mem-Gallery. Judge scores (%) with the Qwen3.5-9B manager and answer agent.

Each of the three components of MemRSI contributes, and each has a natural weaker alternative. Table 2 replaces each component of §3 with a simpler choice on Mem-Gallery. Letting the manager write free-form notes, without layers, validated operations, or source links, gives 78.2; the structured bank alone raises this to 83.8. SFT then teaches the manager to write valid transactions, and SC-GRPO rewards banks that lead to correct answers (Ranzato et al., 2016), reaching 85.6. Standard GRPO, which rolls out whole conversations instead of single sessions from a shared state, produces long and noisy rollouts and stops at 81.7. On top of the saturated policy, Recursive Policy–Harness Evolution adds 2.4 points, more than either fixed-harness control (§4.4).

The learned bank is both smaller and more useful than a retrieval store. UniversalRAG stores retrieval units for the whole history, whereas the manager decides what to keep, merge, or replace. In twelve of fourteen histories, the learned bank uses fewer tokens, typically about half as many (median reduction 48.4%), and it still answers better on every benchmark (Fig. 9). On MemEye, where the two banks are about the same size, the learned bank still scores about 10% higher, so the gain comes from what is stored rather than how much.

<table><tr><td>Method</td><td>Mem-Gallery</td><td>MemEye</td><td>LoCoMo</td><td>MemLens</td><td>LongMemEval</td><td>LME-v2 Web</td><td>LME-v2 Enterprise</td><td>PersonaMem</td></tr><tr><td>Ours (MemRSI)</td><td>88.0</td><td>69.7</td><td>71.9</td><td>63.1</td><td>81.6</td><td>53.9</td><td>52.7</td><td>72.7</td></tr><tr><td>Ours (MemRSI-Env)</td><td>83.8</td><td>64.6</td><td>68.8</td><td>52.7</td><td>76.8</td><td>52.4</td><td>41.4</td><td>61.6</td></tr><tr><td>UniversalRAG</td><td>83.3</td><td>63.4</td><td>60.0</td><td>59.4</td><td>72.4</td><td>26.8</td><td>27.8</td><td>72.7</td></tr><tr><td>NGM</td><td>83.3</td><td>62.6</td><td>53.3</td><td>57.4</td><td>63.8</td><td>22.0</td><td>19.3</td><td>72.5</td></tr></table>

Table 3 Cross-dataset transfer under a fixed answer protocol. One Mem-Gallery-trained policy is reused without target adaptation. PersonaMem reports normalized MCQ exact match; all other datasets report the judge score.

Figure 4 Manager generalization. Judge scores of Env and trained managers, each trained on the evaluated benchmark and read by the Qwen3.5-9B answer agent. Labels give gains over Env.

Figure 5 Answer-agent generalization. Mem-Gallery judge scores when four answer agents read the same evolved 9B bank (filled markers) or the matching Env bank (hollow markers). Labels give gains.

## 4.3 Generalization (RQ2)

Beyond accuracy on the training benchmarks, a useful memory policy should also generalize to new histories, model backbones, and answer agents. This section therefore applies the Mem-Gallery policy to unseen benchmarks, repeats policy learning with other manager backbones, and reads the learned memory with other answer agents.

One policy trained on Mem-Gallery improves memory in all eight settings. We apply the Mem-Gallery manager unchanged to each target history, with no target training or checkpoint selection. It improves over MemRSI-Env on Mem-Gallery and in all seven unseen settings and matches or exceeds UniversalRAG and NGM throughout (Table 3). The gains are largest where histories are long or heterogeneous: 10.4 points on MemLens, 11.3 on LongMemEval-v2 Enterprise, and 11.1 points of exact match on PersonaMem (Fig. 10). LongMemEval-v2 shows the contrast most clearly: its web and enterprise histories are far from conversational, and the two retrieval baselines fall to 24.0 on average, consistent with the reported bias of retrieval pipelines toward conversational context (Wu et al., 2026), while the learned memory stays at 53.3. What transfers is therefore how the manager organizes a history, not a fit to particular questions.

Policy learning benefits managers of different sizes and model families. With the answer agent fixed, training improves every manager on both Mem-Gallery and MemEye (Fig. 4). The smaller the manager, the larger the gain: Gemma4-4B improves by more than 20 points on both benchmarks, Qwen3.5-9B by 4–6, and Qwen3.8-27B by 1–4. An untrained small model writes poor memory and has the most to gain, but even the 27B manager, which already writes a strong bank, still improves.

The learned memory remains useful when the answer agent changes. We keep the evolved 9B bank fixed and change who reads it: two Qwen models, GPT, and Claude (Fig. 5). Every answer agent scores 3.8 to 6.3 points higher with the learned bank than with the MemRSI-Env bank. The improvement therefore lies in the memory itself rather than in a fit to the 9B answer agent used during training.

Figure 6 Recursive Policy–Harness Evolution of 9B and 27B managers (Mem-Gallery judge score, %). Env is MemRSI-Env, $E _ { 0 }$ the SC-GRPO policy, and $E _ { 1 } { - } E _ { 4 }$ the retained revisions; the 27B manager keeps $E _ { 2 }$ after the second round. (a,c) Scores under the 9B and 27B answer agents. (b) Retraining from SFT with the best-evolved harness fixed, plotted at the training lengths of $E _ { 0 } , E _ { 2 }$ , and $E _ { 4 }$ . (d) Endpoints of the 9B recipe and GPT-proposed revisions after two rounds on 27B. Red dashed lines mark matched continuation.

## 4.4 Recursive Policy–Harness Evolution (RQ3)

The preceding results do not separate recursive evolution from the training that precedes it. We therefore start from SC-GRPO policies trained to saturation $\left( E _ { 0 } \right)$ and ask two questions: does evolving the harness keep improving the policy, and is the gain due to the revisions rather than to further training?

Recursive evolution keeps improving after fixed-harness training has saturated. For the 9B manager, each retained revision raises the score, from 85.6 at $E _ { 0 }$ to 88.0 at $E _ { 4 } ~ ( \mathrm { F i g . ~ 6 a } )$ . This gain is larger than what SFT and SC-GRPO together add over MemRSI-Env. The 27B manager shows the same pattern more sharply: fixed-harness SC-GRPO leaves its score unchanged under the 9B answer agent, and the improvement comes only once the harness is revised (Fig. 6c).

The gain comes from revising the harness, not from training longer. Two controls give the policy the same extra training without recursive revision $( \mathrm { F i g . ~ 6 b . d ) }$ . Matched continuation keeps training $E _ { 0 }$ under the initial harness, and the score drops below $E _ { 0 }$ for both managers: further training under the initial harness brings no additional gain. The second control takes the final evolved harness and trains a new policy with it from SFT. If the evolved harness were simply a better fixed recipe, this should reach $E _ { 4 }$ . Instead, training is unstable and never reaches $E _ { 4 }$ . One likely reason is that each revision was designed for the failures of the policy at that point; applied from the start, it acts on a policy that has not yet developed the behavior those revisions were meant to refine. The harness is useful because it evolves together with the policy.

Revisions work best for the policy that proposed them. For the 27B manager, we compare its own revisions with two alternatives: applying the 9B revision sequence, and letting GPT propose revisions (Fig. 6d). Both alternatives improve over $E _ { 0 }$ , but the 27B manager’s own revisions end highest. Revisions found for the 9B manager only partly fit the 27B manager, whose failures difer. GPT is a stronger general model, yet in this comparison its proposals end slightly below those of the 27B manager itself, suggesting that having the policy diagnose its own behavior and propose its own revisions can matter as much as the strength of the proposer.

A stronger answer agent reveals more of the improvement. Revisions are selected with the 9B answer agent, yet the same banks also improve under the 27B answer agent, often by more (Fig. 6a,c). For the 27B manager, the gain over MemRSI-Env doubles when the 27B agent reads the bank, reaching 89.8. The 9B agent thus cannot use all of what the improved memory contains, and selection with it, if anything, understates the improvement.

Effective revisions refine the feedback the policy learns from. All four retained revisions modify $H ^ { \mathrm { s i g } }$ or $H ^ { \mathrm { o p t } }$ and each refines the credit structure of its parent (Fig. 7a). $E _ { 1 }$ replaces the session-level reward, shared by all operations, with per-operation credit measured by replaying the transaction without each operation. $E _ { 2 }$ measures that credit on the final bank instead of right after the session, and gives the largest gain: a write’s value often shows only later, for example when a subsequent update overwrites what an earlier question needed. $E _ { 3 }$ groups credit around the operations that change memory state, and $E _ { 4 }$ restricts variance control to operations whose credit is actually measured. Read together, the sequence moves from one score per session toward credit for each decision, measured where its consequences appear. Each step was proposed from the failures that remained after the previous revision, refining the credit structure progressively rather than specifying it at once. After SC-GRPO saturates, the bottleneck is attributing answer outcomes to individual memory decisions.

Figure 7 Effects of recursive harness revisions. (a) Judge gain of each retained revision over its parent, colored by the revised component. (b) Judge change after training under the two memory-harness $\left( H ^ { \mathrm { m e m } } \right)$ searches: Memory Build changes the bank structure, and Memory Read changes only reward-time retrieval. Table 7 lists all searched attempts.

Revising the memory harness instead disrupts learning. To understand why the efective revisions concentrate on credit, we run the same recursive process restricted to $H ^ { \mathrm { m e m } }$ , in two settings (Fig. 7b). In Memory Build, revisions change how the bank is structured, for example linking each record to more source rounds and images. The score falls by 4.6 points: the new structure changes the states the policy had learned to handle so it must relearn them, and the added links introduce redundant records. In Memory Read, revisions change the retrieval used to compute the training reward. The reward rises during search, but the score falls by 1.0 point under the fixed retrieval of formal evaluation: better retrieval raised the reward without the policy writing a better bank. Both failures share a cause. Changing the memory structure alters the environment the policy acts in, and changing the reward-time retrieval alters what the reward measures; neither improves what the policy learns from its own decisions, which is what the credit revisions do.

## 5 Conclusion and Limitations

MemRSI introduces a framework in which a memory manager and the harness that trains it improve together. A stateful Memory Environment organizes multimodal experience into State, History, and Records with source provenance, and Memory Policy Learning with SFT and SC-GRPO establishes a capable manager on it. Recursive Policy–Harness Evolution then lets the manager diagnose its own memory experience and revise the harness it learns from. MemRSI achieves the highest score among controlled methods on three benchmarks and exceeds both frontier references, and recursive evolution brings further gains beyond policy learning under a fixed harness. A single policy selected on Mem-Gallery generalizes to unseen benchmarks and answer agents, policy learning carries over to other manager backbones, and the learned memory is on average more compact than raw retrieval. The analysis shows how successive revisions turn memory outcomes into more useful feedback for the manager ’s next updates.

Limitations and future work. MemRSI is developed primarily for personal assistance, in which a single memory manager maintains memory over multimodal conversations. Other forms of agent memory are evaluated through transfer to web-agent trajectories, and settings such as embodied or multi-agent systems may involve additional forms of interaction and feedback in the harness. The recursive evolution study uses 9B and 27B managers and Mem-Gallery as the source benchmark. The retained revisions all change feedback and policy updates, while revisions to the memory harness did not help in our searches; other environments may favor diferent components. Future work could apply recursive evolution to other memory environments, such as procedural memory in web and embodied agents. It can also scale the evolution search with larger budgets and more eficient strategies to explore more harness components.

## References

Yuanchen Bei, Tianxin Wei, Xuying Ning, Yanjun Zhao, Zhining Liu, Xiao Lin, Yada Zhu, Hendrik Hamann, Jingrui He, and Hanghang Tong. Mem-Gallery: Benchmarking multimodal long-term conversational memory for MLLM agents. In Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 40750–40784, San Diego, California, United States, July 2026. Association for Computational Linguistics. doi: 10.18653/v1/2026.acl-long.1892. https://aclanthology.org/2026.acl-long.1892/.

Tong Chen, Chuanyang Jin, Eryk Helenowski, Weizhe Yuan, Jason Weston, Ilia Kulikov, Xian Li, and Swarnadeep Saha. Self-improving memory: Meta-optimization and harness distillation for continual learning agents. Blog post, RAM @ Meta AI, 2026. https://facebookresearch.github.io/RAM/blogs/self\_improving\_memory/.

Prateek Chhikara, Dev Khant, Saket Aryan, Taranjeet Singh, and Deshraj Yadav. Mem0: Building production-ready AI agents with scalable long-term memory. arXiv preprint arXiv:2504.19413, 2025.

DeepSeek-AI. DeepSeek-R1: Incentivizing reasoning capability in LLMs via reinforcement learning. arXiv preprint arXiv:2501.12948, 2025.

Yiming Du, Baojun Wang, Yifan Xiang, Zhaowei Wang, Wenyu Huang, Boyang Xue, Bin Liang, Xingshan Zeng, Fei Mi, Haoli Bai, Lifeng Shang, Jef Z. Pan, Yuxin Jiang, and Kam-Fai Wong. Memory-T1: Reinforcement learning for temporal reasoning in multi-session agents. In The Fourteenth International Conference on Learning Representations, 2026. arXiv:2512.20092.

Junyu Feng, Binxiao Xu, Jiayi Chen, Mengyu Dai, Cenyang Wu, Haodong Li, Bohan Zeng, Yunliu Xie, Hao Liang, Ming Lu, and Wentao Zhang. M2A: Multimodal memory agent with dual-layer hybrid memory for long-term personalized interactions, 2026. https://arxiv.org/abs/2602.07624.

Lang Feng, Zhenghai Xue, Tingcong Liu, and Bo An. Group-in-group policy optimization for LLM agent training. In Advances in Neural Information Processing Systems, 2025. arXiv:2505.10978.

Chrisantha Fernando, Dylan Banarse, Henryk Michalewski, Simon Osindero, and Tim Rocktäschel. Promptbreeder: Self-referential self-improvement via prompt evolution. In International Conference on Machine Learning, 2024. arXiv:2309.16797.

Matthew Fisher. Neural graph memory: A structured approach to long-term memory in multimodal agents. Zenodo preprint, 2025.

Irving John Good. Speculations concerning the first ultraintelligent machine. In Advances in Computers, volume 6, pages 31–88. Academic Press, 1966.

Minghao Guo, Qingyue Jiao, Zeru Shi, Yihao Quan, Boxuan Zhang, Danrui Li, Liwei Che, Wujiang Xu, Shilong Liu, Zirui Liu, Mubbasir Kapadia, Vladimir Pavlovic, Jiang Liu, Mengdi Wang, Yiyu Shi, Dimitris N. Metaxas, and Ruixiang Tang. MemEye: A visual-centric evaluation framework for multimodal agent memory, 2026. https: //arxiv.org/abs/2605.15128.

Shengran Hu, Cong Lu, and Jef Clune. Automated design of agentic systems. In International Conference on Learning Representations, 2025.

Wei-Chieh Huang, Weizhi Zhang, Yueqing Liang, Yuanchen Bei, Yankai Chen, Tao Feng, Zhen Tan, Yu Wang, Tianxin Wei, Shanglin Wu, et al. A survey of agent memory in the second half: Towards self-evolving and long-horizon agents. Transactions on Machine Learning Research, 2026.

Max Jaderberg, Valentin Dalibard, Simon Osindero, Wojciech M. Czarnecki, Jef Donahue, Ali Razavi, Oriol Vinyals, Tim Green, Iain Dunning, Karen Simonyan, et al. Population based training of neural networks. arXiv preprint arXiv:1711.09846, 2017.

Jitesh Jain, Shubham Maheshwari, Ning Yu, Wen-mei Hwu, and Humphrey Shi. Augustus: An llm-driven multimoda agent system with contextualized user memory. arXiv preprint arXiv:2510.15261, 2025.

Bowen Jiang, Zhuoqun Hao, Young-Min Cho, Bryan Li, Yuan Yuan, Sihao Chen, Lyle Ungar, Camillo J. Taylor, and Dan Roth. Know me, respond to me: Benchmarking LLMs for dynamic user profiling and personalized responses at scale, 2025. https://arxiv.org/abs/2504.14225.

Seth Karten, Joel Zhang, Tersoo Upaa Jr, Ruirong Feng, Wenzhe Li, Chengshuai Shi, Chi Jin, and Kiran Vodrahalli. Continual harness: Online adaptation for self-improving foundation agents. arXiv preprint arXiv:2605.09998, 2026.

Hyunin Lee, Jinglue Xu, Jefrey Seely, Donghyun Lee, Matei Zaharia, and Yujin Tang. Recursive harness selfimprovement. arXiv preprint arXiv:2607.15524, 2026a. https://arxiv.org/abs/2607.15524.

Yoonho Lee, Roshen Nair, Qizheng Zhang, Kangwook Lee, Omar Khattab, and Chelsea Finn. Meta-harness: End-toend optimization of model harnesses. arXiv preprint arXiv:2603.28052, 2026b.

Yangning Li, Weizhi Zhang, Yuyao Yang, Wei-Chieh Huang, Yaozu Wu, Junyu Luo, Yuanchen Bei, Henry Peng Zou, Xiao Luo, Yusheng Zhao, et al. A survey of rag-reasoning systems in large language models. In Findings of the Association for Computational Linguistics: EMNLP 2025, pages 12120–12145, 2025.

Chengzhi Liu, Yuzhe Yang, Sophia Xiao Pu, Yepeng Liu, Lin Long, Yichen Guo, Nuo Chen, Zhaotian Weng, Elena Kochkina, Simerjot Kaur, Charese Smiley, Xiaomo Liu, James Zou, Sheng Liu, Yuheng Bu, Songyou Peng, and Xin Eric Wang. WorldMemArena: Evaluating multimodal agent memory through action-world interaction, 2026a. https://arxiv.org/abs/2605.29341.

Jiaqi Liu, Xinyu Ye, Peng Xia, Zeyu Zheng, Cihang Xie, Mingyu Ding, and Huaxiu Yao. EvolveMem: Self-evolving memory architecture via AutoResearch for LLM agents. arXiv preprint arXiv:2605.13941, 2026b.

Nelson F. Liu, Kevin Lin, John Hewitt, Ashwin Paranjape, Michele Bevilacqua, Fabio Petroni, and Percy Liang. Lost in the middle: How language models use long contexts. Transactions of the Association for Computational Linguistics, 12:157–173, 2024. doi: 10.1162/tacl\_a\_00638. https://aclanthology.org/2024.tacl-1.9/.

Zewen Liu, Zhan Shi, Yisi Sang, Bing He, Minhua Lin, Tianxin Wei, Dakuo Wang, Benoit Dumoulin, Wei Jin, and Hanqing Lu. Adaptive auto-harness: Sustained self-improvement for agentic system deployment on open-ended task streams. arXiv preprint arXiv:2606.01770, 2026c.

Lin Long, Yichen He, Wentao Ye, Yiyuan Pan, Yuan Lin, Hang Li, Junbo Zhao, and Wei Li. Seeing, listening, remembering, and reasoning: A multimodal agent with long-term memory, 2025. https://arxiv.org/abs/2508.09736.

Weitao Ma, Xiaocheng Feng, Lei Huang, Xiachong Feng, Zhanyu Ma, Jun Xu, Jiuchong Gao, Jinghua Hao, Renqing He, and Bing Qin. Fine-Mem: Fine-grained feedback alignment for long-horizon memory management, 2026. https://arxiv.org/abs/2601.08435.

Yecheng Jason Ma, William Liang, Guanzhi Wang, De-An Huang, Osbert Bastani, Dinesh Jayaraman, Yuke Zhu, Linxi Fan, and Anima Anandkumar. Eureka: Human-level reward design via coding large language models. In The Twelfth International Conference on Learning Representations, 2024.

Adyasha Maharana, Dong-Ho Lee, Sergey Tulyakov, Mohit Bansal, Francesco Barbieri, and Yuwei Fang. Evaluating very long-term conversational memory of LLM agents. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 13851–13870, Bangkok, Thailand, August 2024. Association for Computational Linguistics. doi: 10.18653/v1/2024.acl-long.747. https://aclanthology.org/2024. acl-long.747/.

Xuying Ning, Dongqi Fu, Tianxin Wei, Yuanchen Bei, Xiyuan Yang, Wujiang Xu, Yueqi Song, Bingxuan Li, Zihao Li, Hanqing Zeng, et al. EvoHarness-RL: Learning runtime harness coordination for self-evolving agents. arXiv preprint arXiv:2608.05446, 2026.

OpenAI. GPT-4 technical report. arXiv preprint arXiv:2303.08774, 2023.

Long Ouyang, Jef Wu, Xu Jiang, Diogo Almeida, Carroll L. Wainwright, Pamela Mishkin, Chong Zhang, Sandhini Agarwal, Katarina Slama, Alex Ray, et al. Training language models to follow instructions with human feedback. In Advances in Neural Information Processing Systems, volume 35, 2022.

Siru Ouyang, Jun Yan, I-Hung Hsu, Yanfei Chen, Ke Jiang, Zifeng Wang, Rujun Han, Long T. Le, Samira Daruki, Xiangru Tang, Vishy Tirumalashetty, George Lee, Mahsan Rofouei, Hangfei Lin, Jiawei Han, Chen-Yu Lee, and Tomas Pfister. ReasoningBank: Scaling agent self-evolving with reasoning memory. In The Fourteenth International Conference on Learning Representations, 2026. arXiv:2509.25140.

Charles Packer, Sarah Wooders, Kevin Lin, Vivian Fang, Shishir G. Patil, Ion Stoica, and Joseph E. Gonzalez. MemGPT: Towards LLMs as operating systems, 2023. https://arxiv.org/abs/2310.08560.

Joon Sung Park, Joseph O’Brien, Carrie Jun Cai, Meredith Ringel Morris, Percy Liang, and Michael S Bernstein. Generative agents: Interactive simulacra of human behavior. In Proceedings of the 36th annual acm symposium on user interface software and technology, pages 1–22, 2023.

Jack Parker-Holder, Raghu Rajan, Xingyou Song, André Biedenkapp, Yingjie Miao, Theresa Eimer, Baohe Zhang, Vu Nguyen, Roberto Calandra, Aleksandra Faust, Frank Hutter, and Marius Lindauer. Automated reinforcement learning (AutoRL): A survey and open problems. Journal of Artificial Intelligence Research, 74:517–568, 2022.

Marc’Aurelio Ranzato, Sumit Chopra, Michael Auli, and Wojciech Zaremba. Sequence level training with recurrent neural networks. In International Conference on Learning Representations, 2016. arXiv:1511.06732.

Preston Rasmussen, Pavlo Paliychuk, Travis Beauvais, Jack Ryan, and Daniel Chalef. Zep: A temporal knowledge graph architecture for agent memory. arXiv preprint arXiv:2501.13956, 2025.

Xiyu Ren, Zhaowei Wang, Yiming Du, Zhongwei Xie, Chi Liu, Xinlin Yang, Haoyue Feng, Wenjun Pan, Tianshi Zheng, Baixuan Xu, et al. Memlens: Benchmarking multimodal long-term memory in large vision-language models. arXiv preprint arXiv:2605.14906, 2026.

Jürgen Schmidhuber. Gödel machines: Fully self-referential optimal universal self-improvers. In Ben Goertzel and Cassio Pennachin, editors, Artificial General Intelligence, pages 199–226. Springer, 2007.

Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, Y. K. Li, Y. Wu, and Daya Guo. DeepSeekMath: Pushing the limits of mathematical reasoning in open language models. arXiv preprint arXiv:2402.03300, 2024. https://arxiv.org/abs/2402.03300.

Zhiyu Shen, Ziming Wu, Fuming Lai, Shaobing Lian, and Yanghui Rao. MemBuilder: Reinforcing LLMs for long-term memory construction via attributed dense rewards, 2026. https://arxiv.org/abs/2601.05488.

Noah Shinn, Federico Cassano, Ashwin Gopinath, Karthik Narasimhan, and Shunyu Yao. Reflexion: Language agents with verbal reinforcement learning. In Advances in Neural Information Processing Systems, volume 36, 2023.

Jingyu Sun, Yan Lin, Yuyang Xue, Yifan Wang, Zhengtao Yao, Rui Qian, Zefeng Xu, Jiachen Li, Xianyang Liu, Jiancheng Pan, Jingyuan Sun, Syed Murtuza Baker, and Hongpeng Zhou. PMMC: Prospective multimodal memory compilation for long-term LVLM agents, 2026. https://arxiv.org/abs/2608.00962.

Richard S. Sutton and Andrew G. Barto. Reinforcement Learning: An Introduction. MIT Press, second edition, 2018.

Mirac Suzgun, Mert Yuksekgonul, Federico Bianchi, Dan Jurafsky, and James Zou. Dynamic cheatsheet: Test-time learning with adaptive memory. In Proceedings of the 19th Conference of the European Chapter of the Association for Computational Linguistics (Volume 1: Long Papers), pages 7080–7106, 2026.

Xiaoqiang Wang, Ting-En Lin, Yuchuan Wu, Pinyi Zhang, Caixin Kang, Ling Li, Bingxue Qiu, Jieping Ye, Yongbin Li, and Bang Liu. Harnessrl: Co-evolving policies with a just-in-time training harness for open-ended rl. arXiv preprint arXiv:2610.26426, 2026a. https://arxiv.org/abs/2610.26426.

Yu Wang and Xi Chen. MIRIX: Multi-agent memory system for LLM-based agents, 2025. https://arxiv.org/abs/ 2507.07957.

Yu Wang, Ryuichi Takanobu, Zhiqi Liang, Yuzhen Mao, Yuanzhe Hu, Julian McAuley, and Xiaojian Wu. Mem-α: Learning memory construction via reinforcement learning. arXiv preprint arXiv:2509.25911, 2025.

Yubo Wang, Qiuyu Zhao, Zenghui Sun, Shichao Dong, Jinsong Lan, Xiaoyong Zhu, Haoyang Li, Bo Zheng, and Lei Chen. CMI-Mem: Toward generalizable long-term memory management via CMI-augmented reinforcement learning, 2026b. https://arxiv.org/abs/2607.20553.

Tianxin Wei, Noveen Sachdeva, Benjamin Coleman, Zhankui He, Yuanchen Bei, Xuying Ning, Mengting Ai, Yunzhe Li, Jingrui He, Ed H. Chi, Chi Wang, Shuo Chen, Fernando Pereira, Wang-Cheng Kang, and Derek Zhiyuan Cheng. Evo-Memory: Benchmarking LLM agent test-time learning with self-evolving memory. arXiv preprin arXiv:2511.20857, 2025.

Tianxin Wei, Zhan Shi, Minhua Lin, Bing He, Zewen Liu, Yisi Sang, Yuanchen Bei, Xuying Ning, Jiaru Zou, Ting-Wei Li, Xiao Lin, Yanjun Zhao, Chi Wang, Benoit Dumoulin, Dakuo Wang, Jingrui He, and Hanqing Lu. Evo-Harness: Context-to-harness skill compilation for self-evolving agents. In Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing, pages 22343–22358. Association for Computational Linguistics, Octobe 2026a. doi: 10.18653/v1/2026.emnlp-main.969. https://aclanthology.org/2026.emnlp-main.969/.

Zhepei Wei, Wenlin Yao, Baolin Peng, Danqing Wang, Qianhui Wu, Hao Cheng, Yu Meng, and Jianfeng Gao. Selfevolving coding agents via harness-policy optimization. arXiv preprint arXiv:2610.22791, 2026b. https://arxiv. org/abs/2610.22791.

Di Wu, Hongwei Wang, Wenhao Yu, Yuwei Zhang, Kai-Wei Chang, and Dong Yu. LongMemEval: Benchmarking chat assistants on long-term interactive memory. In The Thirteenth International Conference on Learning Representations, 2025. https://arxiv.org/abs/2410.10813.

Di Wu, Zixiang Ji, Asmi Kawatkar, Bryan Kwan, Jia-Chen Gu, Nanyun Peng, and Kai-Wei Chang. LongMemEval-V2: Evaluating long-term agent memory toward experienced colleagues. arXiv preprint arXiv:2605.12493, 2026.

Peng Xia, Jianwen Chen, Hanyang Wang, Jiaqi Liu, Kaide Zeng, Yu Wang, Siwei Han, Yiyang Zhou, Xujiang Zhao, Haifeng Chen, et al. SkillRL: Evolving agents via recursive skill-augmented reinforcement learning. arXiv preprint arXiv:2602.08234, 2026.

Yuxin Xiao, Zhiyun Lu, Jianyu Wang, Yangtian Zhang, Yang Song, Qifan Wang, and Bailin Wang. Recurrent harness for agentic continual learning. arXiv preprint arXiv:2610.12668, 2026.

Wujiang Xu, Zujie Liang, Kai Mei, Hang Gao, Juntao Tan, and Yongfeng Zhang. A-Mem: Agentic memory for LLM agents, 2025. https://arxiv.org/abs/2502.12110.

Sikuan Yan, Xiufeng Yang, Zuchao Huang, Ercong Nie, Zifeng Ding, Zonggen Li, Xiaowen Ma, Jinhe Bi, Kristian Kersting, Jef Z. Pan, Hinrich Schütze, Volker Tresp, and Yunpu Ma. Memory-R1: Enhancing large language model agents to manage and utilize memories via reinforcement learning, 2025. https://arxiv.org/abs/2508.19828.

Sikuan Yan, Ahmed Bahloul, Ercong Nie, Susanna Schwarzmann, Riccardo Trivisonno, Volker Tresp, and Yunpu Ma. Memory-R2: Fair credit assignment for long-horizon memory-augmented LLM agents, 2026. https://arxiv.org/ abs/2605.21768.

An Yang, Anfeng Li, Baosong Yang, et al. Qwen3 technical report. arXiv preprint arXiv:2505.09388, 2025.

Chengrun Yang, Xuezhi Wang, Yifeng Lu, Hanxiao Liu, Quoc V. Le, Denny Zhou, and Xinyun Chen. Large language models as optimizers. In International Conference on Learning Representations, 2024a.

John Yang, Carlos E. Jimenez, Alexander Wettig, Kilian Lieret, Shunyu Yao, Karthik Narasimhan, and Ofir Press. SWE-agent: Agent-computer interfaces enable automated software engineering. In Advances in Neural Information Processing Systems, volume 37, 2024b.

Junyao Yang, Zongxia Li, Yucheng Shi, Zhongzhi Li, Ruhan Wang, Ruiwen Zhou, Haitao Mi, Shuicheng Yan, and Leowei Liang. Terminal-RSI: Recursive self-improving terminal agents via recursive self-rewrite and policy-refine. arXiv preprint arXiv:2610.22192, 2026.

Woongyeong Yeo, Kangsan Kim, Soyeong Jeong, Jinheon Baek, and Sung Ju Hwang. Universalrag: Retrievalaugmented generation over corpora of diverse modalities and granularities. In Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 3843–3871, 2026.

Xunjian Yin, Xinyi Wang, Liangming Pan, Li Lin, Xiaojun Wan, and William Yang Wang. Gödel agent: A selfreferential agent framework for recursively self-improvement. In Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 27890–27913, 2025. doi: 10.18653/v1 2025.acl-long.1354.

Hongli Yu, Tinghong Chen, Jiangtao Feng, Jiangjie Chen, Weinan Dai, Qiying Yu, Ya-Qin Zhang, Wei-Ying Ma, Jingjing Liu, Mingxuan Wang, and Hao Zhou. MemAgent: Reshaping long-context LLM with multi-conv RLbased memory agent. In International Conference on Learning Representations, 2026a. arXiv:2507.02259.

Xin Yu, Fei Xia, Jiaqi Pan, Youbao Tang, Chengzhi Liu, Adams Yu, Sicong Jiang, Yanfei Chen, Lingzhou Xue, and Ting Yu. Self-improvement memory enables continual recursive self-improvement. arXiv preprint arXiv:2611.18856, 2026b. https://arxiv.org/abs/2611.18856.

Eric Zelikman, Eliana Lorch, Lester Mackey, and Adam Tauman Kalai. Self-taught optimizer (STOP): Recursively self-improving code generation. In Conference on Language Modeling, 2024. arXiv:2310.02304.

Guibin Zhang, Haotian Ren, Chong Zhan, Junhao Wang, He Zhu, Wangchunshu Zhou, and Shuicheng Yan. MemEvolve: Meta-evolution of agent memory systems. In Proceedings of the 43rd International Conference on Machine Learning, volume 306 of Proceedings of Machine Learning Research, pages 158215–158234, 2026a.

Hangfan Zhang, Shao Zhang, Kangcong Li, Chen Zhang, Yang Chen, Yiqun Zhang, Lei Bai, and Shuyue Hu. Selfharness: Harnesses that improve themselves. arXiv preprint arXiv:2606.09498, 2026b.

Haozhen Zhang, Quanyu Long, Jianzhu Bao, Tao Feng, Weizhi Zhang, Haodong Yue, and Wenya Wang. MemSkill: Learning and evolving memory skills for self-evolving agents. In Advances in Neural Information Processing Systems, 2026c. arXiv:2602.02474.

Jenny Zhang, Shengran Hu, Cong Lu, Robert Lange, and Jef Clune. Darwin Gödel Machine: Open-ended evolution of self-improving agents. In The Fourteenth International Conference on Learning Representations, 2026d. https: //arxiv.org/abs/2505.22954.

Qizheng Zhang, Changran Hu, Shubhangi Upasani, Boyuan Ma, Fenglu Hong, Vamsidhar Kamanuru, Jay Rainton, Chen Wu, Mengmeng Ji, Hanchen Li, et al. Agentic context engineering: Evolving contexts for self-improving language models. arXiv preprint arXiv:2510.04618, 2025a.

Xin Zhang, Yanzhao Zhang, Wen Xie, Mingxin Li, Ziqi Dai, Dingkun Long, Pengjun Xie, Meishan Zhang, Wenjie Li, and Min Zhang. Bridging modalities: Improving universal multimodal retrieval by multimodal large language models. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 9274–9285, 2025b. arXiv:2412.16855.

Andrew Zhao, Daniel Huang, Quentin Xu, Matthieu Lin, Yong-Jin Liu, and Gao Huang. ExpeL: LLM agents are experiential learners. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 38, pages 19632– 19642, 2024.

Junhao Zheng, Chengming Shi, Xidi Cai, Qiuke Li, Duzhen Zhang, Chenxing Li, Dong Yu, and Qianli Ma. Lifelong learning of large language model based agents: A roadmap. IEEE Transactions on Pattern Analysis and Machine Intelligence, 2026. doi: 10.1109/TPAMI.2025.3650546.

Wanjun Zhong, Lianghong Guo, Qiqi Gao, He Ye, and Yanlin Wang. MemoryBank: Enhancing large language models with long-term memory. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 38, 2024.

Shuyan Zhou, Frank F. Xu, Hao Zhu, Xuhui Zhou, Robert Lo, Abishek Sridhar, Xianyi Cheng, Tianyue Ou, Yonatan Bisk, Daniel Fried, Uri Alon, and Graham Neubig. WebArena: A realistic web environment for building autonomous agents. In The Twelfth International Conference on Learning Representations, 2024a.

Yifei Zhou, Andrea Zanette, Jiayi Pan, Sergey Levine, and Aviral Kumar. ArCHer: Training language model agents via hierarchical multi-turn RL. In International Conference on Machine Learning, 2024b.

Qiming Zhu, Shunian Chen, Rui Yu, Zhehao Wu, and Benyou Wang. From lossy to verified: A provenance-aware tiered memory for agents, 2026. https://arxiv.org/abs/2602.17913.

Tao Zou, Yichen He, Tian Qiu, Yuan Lin, and Hang Li. Task-focused memorization for multimodal agents, 2026. https://arxiv.org/abs/2605.31075.

## Table of Contents

A Implementation Details 19
A.1 Benchmarks and Baselines 19
A.2 Inference and Scoring 19
A.3 Policy Learning 19
A.4 Recursive Evolution Protocol 19
B Additional Results 20
B.1 Memory Quality (RQ1) 20
B.2 Generalization and Source Evidence (RQ2) 21
B.3 Recursive Evolution (RQ3) 22
C Case Studies 23
D Error Analysis 27
E Prompts 27

## A Implementation Details

## A.1 Benchmarks and Baselines

Benchmark coverage. MemLens uses the pinned agent subset of 195 questions, 2,613 sessions, and 2,494 resolved images. LongMemEval-cleaned contains 500 questions, and LongMemEval-v2 keeps its browser screenshots and question images.

Baseline adaptation. All training-free baselines share the dataset adapter and answer agent while keeping their own storage and retrieval mechanisms. Memory-R2 uses its public checkpoint and prompt, constrained JSON decoding, and the published no-op fallback, and MemAgent is reported as a second trained manager. MemBuilder (Shen et al., 2026) and Memory-T1 (Du et al., 2026) are omitted because complete public weights are unavailable.

## A.2 Inference and Scoring

At evaluation, manager transactions are decoded greedily with thinking disabled (temperature 0, top-p 1, seed 42), with up to 229,376 input tokens and 32,768 output tokens in a 262,144-token engine context. Write and update retrieval uses Qwen3-VL-Embedding-2B. For answering, each read path is frozen: evidence is ranked by cosine similarity with gme-Qwen2-VL-2B-Instruct, ten units are selected, and their original source rounds are merged in order without duplicates. Unless noted otherwise, the answer agent is BF16 Qwen3.5-9B with medium thinking efort, a 32,768-token context, a 4,096-token output cap, and temperature 0; PersonaMem uses the same context limit. Empty or truncated answers are retried once with thinking disabled and a 256-token cap. The judge score averages Llama-3.3 grades, and rounded accuracy counts grades of at least 0.5. Benchmark-specific token F1 is preserved, and PersonaMem uses normalized MCQ exact match.

## A.3 Policy Learning

Policy initialization. Gemini 3.1 Pro generates demonstration transactions from each session, the current bank, and the available operations. Mem-Gallery SFT trains for three epochs on 69 audited transactions from six dialogues, with a seventh held out, using LoRA rank 16 and scale 32 and excluding prompt tokens from the loss. RL uses 181 sessions and 1,091 grounded questions from 15 training dialogues. A question is scored after its last supporting clue appears and stays hidden from the manager. Each session receives eight rollouts at temperature 1, all starting from the same historical state and each executed on its own bank copy. Prefix banks are generated greedily and refreshed between epochs.

Outcome learning. The reward combines answer F1 (0.85) with category-balanced answer quality (0.15) and penalizes truncation, duplicate actions, missing EOS, excessive length, invalid image references, and missing answer entities. A validity gate blocks positive advantage for recovered invalid writes. Each update uses eight groups of eight rollouts, AdamW at 10<sup>−5</sup>, gradient clipping at 1, and KL weight $\beta = 0 . 0 3$ against the policy at the start of the round, with manager rollouts capped at 8,192 tokens. Training rewards use deterministic answers with thinking disabled and a 256-token cap, while formal evaluation uses the frozen protocol above.

## A.4 Recursive Evolution Protocol

Selection protocol. Because of the computational budget, the 9B search allows at most ten rejected revisions $\left( A _ { 1 } { - } A _ { 1 0 } \right)$ and stops early when this limit is reached; by then, four revisions have been retained $( E _ { 1 } - E _ { 4 } ;$ Table 7). Each 9B candidate starts from its recorded parent. A completed run uses ten updates and 640 sampled trajectories on the same episode schedule, with learning rates of $1 0 ^ { - 5 }$ and $2 \times 1 0 ^ { - 6 }$ for the first two retained revisions and $1 0 ^ { - 6 }$ for later searches. The BF16 Qwen3.5-9B proposer receives the current harness, training outcomes, diagnostic evidence, and protocol constraints, and returns one revision. Revisions are selected on 426 questions from four conversations held out from policy training; this development set is reused across candidates. GME Top-10 retrieval, merged original-round evidence, the thinking 9B answer agent, and the Llama-3.3 judge stay fixed. The continuation control matches the update count of the retained path, excluding evaluations of other proposals.

<table><tr><td>Backbone</td><td>Stage</td><td>FR</td><td>VS</td><td>TTL</td><td>TR</td><td>VR</td><td>MR</td><td>KR</td><td>CD</td><td>AR</td><td>Overall</td></tr><tr><td rowspan="3">Qwen3.5-9B</td><td>Env</td><td>81.5</td><td>78.4</td><td>90.8</td><td>83.3</td><td>80.3</td><td>73.6</td><td>84.7</td><td>100.0</td><td>90.5</td><td>83.8</td></tr><tr><td>Warmup</td><td>83.7</td><td>84.2</td><td>88.1</td><td>100.0</td><td>70.2</td><td>77.7</td><td>69.4</td><td>100.0</td><td>84.5</td><td>83.2</td></tr><tr><td>MemRSI</td><td>84.2</td><td>90.3</td><td>90.5</td><td>100.0</td><td>82.7</td><td>82.4</td><td>83.3</td><td>100.0</td><td>86.9</td><td>88.0</td></tr></table>

Table 4 Mem-Gallery results by task category. Judge scores (%) under the fixed read path. Categories cover memory extraction and adaptation (FR: factual retrieval, VS: visual-centric search, TTL: test-time learning), memory reasoning (TR: temporal reasoning, VR: visual-centric reasoning, MR: multi-entity reasoning), and knowledge management (KR: knowledge resolution, CD: conflict detection, AR: answer refusal) (Bei et al., 2026).

Figure 8 Write quality and source links. (a) Share of the 359 session transactions, pooled over the three benchmarks, that are complete (not truncated) and duplicate-free (no duplicate operations). (b) Increase over MemRSI-Env in source rounds linked per record. Policies are trained on Mem-Gallery.

Credit revisions and implementation checks. The retained revisions (§4.4) all redistribute credit within a transaction. Such a revision splits the actions $a _ { 1 : n }$ of one transaction into spans with a segmentation rule $\mathrm { S e g } _ { H }$ and estimates the contribution $\Delta _ { i }$ of each span by bounded executor replay. A credit router $C _ { H }$ then redistributes the session-level group advantage $A _ { g }$ of Eq. 6 into span-level advantages $\widetilde { A } _ { 1 : n } .$ , subject to conservation: \~

$$
\begin{array}{c} \widetilde {A} _ {1: n} = C _ {H} (A _ {g}, \mathrm{Seg} _ {H} (a _ {1: n}), \Delta_ {1: n})  , \\ \sum_ {i} \widetilde {A} _ {i} = A _ {g}. \end{array}\tag{11}
$$

Both $\mathrm { S e g } _ { H }$ and $C _ { H }$ are part of the harness and can change across revisions. Spans without replay support receive zero credit. Before training, each revision is checked for activation, finite values, the support mask, and conservation of credit, and it is selected by memory utility after training.

Audit trail. Proposals, difs, training settings, checkpoints, and available evaluations are retained. Codingassisted repairs to trace alignment and to numerical or conservation guards are recorded separately.

## B Additional Results

## B.1 Memory Quality (RQ1)

Task categories. Table 4 breaks down Mem-Gallery by task category. The largest gains over MemRSI-Env appear in temporal reasoning, visual-centric search, and multi-entity reasoning. These categories require locating a specific observation or combining evidence across sessions, consistent with the main finding that post-training helps most on multi-step and temporal questions. Answer refusal is the only category with a clear drop (90.5 to 86.9): with a richer bank, the answer agent more often finds related evidence and answers questions it should decline (§4.2).

Write quality. After training, more transactions are complete and free of duplicates, and each record links to more source rounds (Fig. 8). The trained manager therefore writes updates that execute as intended and keeps the evidence links that answering later relies on.

(d) Median token reduction

(e) Judge relative to UniversalRAG

Judge relative to UniversalRAG (%)

Figure 9 Evidence age and memory efficiency (Mem-Gallery-trained policy). (a–c) Mean judge and standard error by age of the latest source round. (d) Median per-history token reduction (48.4% over all 14 histories) and (e) relative judge against UniversalRAG, where 100% means equal quality. Parentheses count histories with smaller banks.
Figure 10 Gains of the Mem-Gallery policy over MemRSI-Env (points). Blue: training benchmark; green: seven unseen settings. \*PersonaMem uses normalized MCQ exact match; the other settings use the judge score.

Memory eficiency and evidence age. Compared with UniversalRAG, the learned banks are smaller in 12 of 14 histories and reach higher judge scores at the dataset level (Fig. 9). On MemEye, bank size relative to UniversalRAG varies across histories, yet the relative judge stays about 10% higher, indicating that the gain comes from what the bank stores rather than from storing more. Evidence-age bins are assigned after inference and leave retrieval unchanged. The learned policy gains on questions whose evidence appeared long before, showing that early observations remain accessible; since each bin holds a diferent group of questions, the bins compare question groups rather than measure memory decay (Fig. 9).

## B.2 Generalization and Source Evidence (RQ2)

Transfer gains. The Mem-Gallery policy is reused on seven unseen settings and compared with the matching MemRSI-Env manager in each (Fig. 10). Every setting improves, and the largest gains appear on MemLens, LongMemEval-v2 Enterprise, and PersonaMem, whose histories are long or heterogeneous. This suggests that the learned construction policy matters most when the raw history is hardest to organize.

Figure 11 Contribution of source images. (a) Judge scores with and without linked pixels; memory text, captions, and retrieval are unchanged. (b) MemEye gains in judge score, rounded accuracy (grades of at least 0.5), token F1, and exact match. Memory comes from the Mem-Gallery-trained policy.

<table><tr><td>Policy</td><td>Source decision</td><td>Mem-Gallery</td><td>MemEye</td><td>LoCoMo</td></tr><tr><td>SC-GRPO</td><td>Starting point</td><td>85.62</td><td>66.53</td><td>71.98</td></tr><tr><td> $MemRSI (E_4)$ </td><td>Retained</td><td>88.03</td><td>69.73</td><td>71.87</td></tr><tr><td>Ordered-prefix candidate (A9)</td><td>Not retained</td><td>85.74</td><td>68.59</td><td>71.59</td></tr><tr><td>Trunk/branch candidate (A10)</td><td>Not retained</td><td>87.21</td><td>70.70</td><td>71.12</td></tr></table>

Table 5 Transfer of candidate revisions. Judge scores $( \% )$ with the 9B answer agent. $E _ { 4 }$ is selected on Mem-Gallery; A9 and A10 both start from $E _ { 4 }$ . MemEye (1,030 questions) and LoCoMo (1,174) serve as transfer settings outside selection.

<table><tr><td>Benchmark</td><td>MemRSI-Env</td><td>SC-GRPO</td><td>MemRSI</td><td>Change</td></tr><tr><td>Mem-Gallery (source)</td><td>83.8</td><td>85.6</td><td>88.0</td><td>+2.4</td></tr><tr><td colspan="5">Unseen settings</td></tr><tr><td>MemEye</td><td>64.6</td><td>66.5</td><td>69.7</td><td>+3.2</td></tr><tr><td>MemLens</td><td>52.7</td><td>62.4</td><td>63.1</td><td>+0.7</td></tr><tr><td>LME-v2 Web</td><td>52.4</td><td>50.1</td><td>53.9</td><td>+3.8</td></tr><tr><td>LME-v2 Enterprise</td><td>41.4</td><td>51.0</td><td>52.7</td><td>+1.7</td></tr><tr><td> $PersonaMem^†$ </td><td>61.6</td><td>70.5</td><td>72.7</td><td>+2.2</td></tr><tr><td>LoCoMo</td><td>68.8</td><td>72.0</td><td>71.9</td><td>-0.1</td></tr><tr><td>LongMemEval</td><td>76.8</td><td>84.2</td><td>81.6</td><td>-2.6</td></tr></table>

Table 6 MemRSI-Env, SC-GRPO, and MemRSI on the source and unseen settings. Both trained policies use Mem-Gallery only, and the seven unseen settings are excluded from proposal and selection. MemEye and LoCoMo scores therefore difer from Table 1, which reports the policy trained on each benchmark. Change is MemRSI minus SC-GRPO. <sup>†</sup>PersonaMem uses normalized MCQ exact match; the other rows use the judge score.

Visual evidence. With memory text, captions, and retrieval rankings fixed, only access to the linked source pixels is varied (Fig. 11). Restoring the pixels adds 32.6 judge points on MemEye, while Mem-Gallery and LoCoMo change little. MemEye questions depend on fine visual details that captions and compressed descriptions do not recover, so the source links let the manager consolidate memory without losing evidence that an abstraction may omit.

## B.3 Recursive Evolution (RQ3)

Transfer of revisions. Table 6 follows each setting from the Memory Environment through SC-GRPO to recursive revision. SC-GRPO training on Mem-Gallery lifts most settings above MemRSI-Env, recursive revision adds further gains in five of the seven unseen settings, and with both, MemRSI is above MemRSI-Env on all eight. Revision is driven only by Mem-Gallery, which is multimodal, and its gains transfer best to the other multimodal settings: MemEye and LongMemEval-v2 Web, which keeps its browser screenshots, gain the most. The two settings without a revision gain, LoCoMo and LongMemEval, are conversational benchmarks whose questions rest mainly on text: LongMemEval has no images, and removing the source pixels barely changes LoCoMo (Fig. 11). Two rejected candidates show that selection on one benchmark does not always pick the best revision for another (Table 5). A10 falls short of $E _ { 4 }$ on Mem-Gallery and is therefore not retained, but it scores highest on MemEye; A9 is below $E _ { 4 }$ on all three benchmarks.

<table><tr><td>Attempt</td><td>Parent</td><td>Component</td><td>Revision</td><td>Judge</td><td>Change</td><td>Decision</td></tr><tr><td> $E_0$ </td><td>—</td><td>—</td><td>SC-GRPO</td><td>85.62</td><td>—</td><td>Start</td></tr><tr><td> $A_1$ </td><td> $E_0$ </td><td> $H^{\text{sig}} + H^{\text{opt}}$ </td><td>Provenance-filtered action deletion with group centering</td><td>—</td><td>—</td><td>Stopped at 2/10</td></tr><tr><td> $E_1$ </td><td> $E_0$ </td><td> $H^{\text{sig}} + H^{\text{opt}}$ </td><td>Leave-one-action-out replay and action-level credit</td><td>85.92</td><td>+0.30</td><td>Retained</td></tr><tr><td> $A_2$ </td><td> $E_0$ </td><td> $H^{\text{opt}}$ </td><td>Independent fixed five-turn chunks</td><td>84.15</td><td>-1.47</td><td>Not retained</td></tr><tr><td> $A_3$ </td><td> $E_1$ </td><td> $H^{\text{opt}}$ </td><td>Stateful fixed five-turn chunks</td><td>84.86</td><td>-1.06</td><td>Not retained</td></tr><tr><td> $E_2$ </td><td> $E_1$ </td><td> $H^{\text{sig}}$ </td><td>Measure action contributions at the final bank</td><td>86.97</td><td>+1.05</td><td>Retained</td></tr><tr><td> $A_4$ </td><td> $E_2$ </td><td> $H^{\text{sig}}$ </td><td>Select replay counterfactuals by operation type</td><td>85.33</td><td>-1.64</td><td>Not retained</td></tr><tr><td> $E_3$ </td><td> $E_2$ </td><td> $H^{\text{opt}}$ </td><td>Group credit at state-changing operations</td><td>87.21</td><td>+0.24</td><td>Retained</td></tr><tr><td> $A_5$ </td><td> $E_3$ </td><td> $H^{\text{opt}}$ </td><td>Weight segment credit by action density</td><td>83.57</td><td>-3.64</td><td>Not retained</td></tr><tr><td> $A_6$ </td><td> $E_3$ </td><td> $H^{\text{opt}}$ </td><td>Shrink credit by confidence</td><td>86.74</td><td>-0.47</td><td>Not retained</td></tr><tr><td> $E_4$ </td><td> $E_3$ </td><td> $H^{\text{opt}}$ </td><td>Restrict variance control to supported actions</td><td>88.03</td><td>+0.82</td><td>Retained</td></tr><tr><td> $A_7$ </td><td> $E_4$ </td><td> $H^{\text{sig}} + H^{\text{opt}}$ </td><td>Measure per-QA sign and coherence to route credit</td><td>85.09</td><td>-2.94</td><td>Not retained</td></tr><tr><td> $A_8$ </td><td> $E_4$ </td><td> $H^{\text{sig}}$ </td><td>Estimate joint contributions of actions by coalition</td><td>—</td><td>—</td><td>Inactive</td></tr><tr><td> $A_9$ </td><td> $E_4$ </td><td> $H^{\text{sig}} + H^{\text{opt}}$ </td><td>Score ordered-prefix deletions and assign path credit</td><td>85.74</td><td>-2.29</td><td>Not retained</td></tr><tr><td> $A_{10}$ </td><td> $E_4$ </td><td> $H^{\text{opt}}$ </td><td>Route credit by state-transition trunk and branch</td><td>87.21</td><td>-0.82</td><td>Not retained</td></tr></table>

Table 7 9B revision attempts on Mem-Gallery. Judge is reported as a percentage with the 9B answer agent; change is in points relative to the listed parent. $A _ { 1 }$ stopped during training; $A _ { 8 }$ ended at the activation check before the first update.

Revision record. Table 7 classifies each 9B attempt by what it changes relative to its parent: a signal revision changes what is scored, and an optimization revision changes how that feedback is grouped or weighted. Attempts that end before scoring are classified by their proposal.

Memory-side search diagnostics. Construction revisions expanded coverage of source rounds and images through provenance closure, which also introduced redundant records. Retrieval revisions changed the evidence supplied to answer calls during reward computation, and their local search gains did not persist in formal QA (Fig. 7b). Formal evaluation keeps frozen GME Top-10 retrieval and merged original-round evidence throughout these searches.

## C Case Studies

This section examines what the evolved manager retains compared with SC-GRPO $\left( E _ { 0 } \right)$ , the policy that recursive evolution starts from. Fig. 12 follows one question on an unseen MemEye history through the stored note, the retrieved evidence, and the answer, Fig. 13 compares what the two policies store for a Mem-Gallery question, and Fig. 14 follows every question about one photo-rich Mem-Gallery session. In all three cases, the stages share the same environment, retrieval, and answer agent, only the manager difers, and MemRSI is the policy trained on Mem-Gallery.

Evidence recovery on an unseen history. In this MemEye history, the user shares three similar glucose dashboards in Session 6 and a follow-up dashboard in Session 11. The question asks which Session-6 screen has the same time in range as the follow-up, which requires linking two images five sessions apart (Fig. 12). Both MemRSI-Env and $E _ { 0 }$ fail across all four option orders, whereas MemRSI answers all four correctly. The answer options name the screens, and the question with its options is the retrieval query, so a note that keeps a screen’s name can be retrieved for it. $E _ { 0 }$ stores the matching screen as a generic daily dashboard without its name, and of the two matching screens retrieval returns only the follow-up. MemRSI keeps the screen name, so retrieval returns both screens and the answer agent can compare them. Keeping the name pays of only five sessions later, which is the kind of delayed value that $E _ { 2 }$ credits by measuring each write on the final bank (Fig. 7a). The policy was never trained on MemEye, and the behavior that preserves the name was learned on Mem-Gallery.

Figure12 EvidencerecoveryonanunseenMemEyehistory. Top: Maya shares three similar glucose dashboards in Session 6 and a follow-up five sessions later; labels are her names for the screens, and green frames mark the two with the same time in range. Bottom: the question, whose options name the Session-6 screens and are asked in four orders, and for each manager, the note stored for the supporting trend (1), the matching screens retrieval returns in every order (2), and the answer (3). MemRSI-Env fails in all four orders.

Program recovery. In Fig. 13, Liam shares four plotting programs and the plots of the first three, and the question shows the missing logarithm plot and asks which program draws it. Retrieval matches the question text and the plot against the stored notes and their images. $E _ { 0 }$ attaches images to the three plots but stores each program as a text-only fact without its image, so retrieval returns the three plots but none of the four programs, and the answer agent picks the exponential plot. MemRSI stores each program as a visual record with its code image, retrieval returns all four programs, and the answer agent identifies the logarithm program.

Photo-level records. Fig. 14 comes from another held-out history, whose user is also named Liam. In Session 16, he shares 17 photos from a nature trail: five Mexican Petunias, four Blanket Flowers, and two lookalike sparrow species with four photos each. $E _ { 0 }$ condenses the session into a single summary that names the species but describes no individual photo, whereas MemRSI writes one record for each photo, with its image and what the conversation says about it. The summary is enough to name what Liam saw but not to answer questions about individual photos: $E _ { 0 }$ undercounts both flowers, finds no image for either described photo, and identifies the sparrow in only two of four new photos. Over all 21 questions about the session, $E _ { 0 }$ answers 15 correctly and MemRSI answers all 21. In all three cases, the evolved manager stores more of each observation (its name, its image, or a record of its own), and the later questions depend on exactly this information.

Figure 13 Program recovery on a held-out Mem-Gallery history. Top: the program and plot images Liam shares in Session 11, with the logarithm program enlarged; its plot is never shared. Bottom: for each manager, the record type and note stored for the logarithm program (1), what retrieval returns for the question, namely the three plots and how many of the four programs (2), and the answer (3).

<table><tr><td>Question</td><td>Correct answer</td><td>SC-GRPO</td><td>MemRSI</td></tr><tr><td>How many Mexican Petunia photos did Liam share?</td><td>5</td><td>1 ✗</td><td>5 ✓</td></tr><tr><td>How many Blanket Flower photos did Liam share?</td><td>4</td><td>2 ✗</td><td>4 ✓</td></tr><tr><td>Which image shows the pale pinkish white Mexican Petunia?</td><td>IMG_005</td><td>none found ✗</td><td>IMG_005 ✓</td></tr><tr><td>Which image shows a close-up of Blanket Flower with flame-like petals?</td><td>IMG_008</td><td>none found ✗</td><td>IMG_008 ✓</td></tr><tr><td>Which species is the bird in this photo? (four new photos)</td><td>Baird&#x27;s Sparrow</td><td>2 of 4</td><td>4 of 4 ✓</td></tr><tr><td>All 21 questions about Session 16, judged correct</td><td></td><td>15 of 21</td><td>21 of 21 ✓</td></tr></table>

Figure 14 Photo-level records on a held-out Mem-Gallery history. Top: the 17 photos Liam shares in Session 16; green frames mark the two photos that questions ask for by description. Middle: the notes each manager stores for the session (1). Bottom: questions about the session (2). The species question is asked once for each of four photos of the bird that are not in the history, so the rows include all six questions that SC-GRPO misses; the last row counts the 21 questions about the session with a judge score of at least 0.5.

## D Error Analysis

After training, fewer answers fall below the judge threshold on all three benchmarks (Fig. 15). Among the remaining errors, visual choice and counting dominate on MemEye, while LoCoMo shows more temporal and answer-side reasoning errors. Refusals on questions the evidence supports stay rare at every stage. These error types arise when the answer agent must discriminate fine visual details or reason over time from the retrieved evidence, suggesting that part of the remaining gap lies on the answering side rather than in the stored memory.

Figure 15 Error types among answers with judge score below 0.5. Each answer has one type. In the figure, “No clue in Top-10 provenance” denotes answers whose annotated source round was not retrieved, and “No clue annotation” denotes questions without an annotated source round. Labels give count changes from MemRSI-Env. Memory comes from the Mem-Gallery-trained policy.

## E Prompts

Key excerpts of the prompts of the manager, revision proposer, answer agent, and judge are shown below; [. . . ] marks omitted passages, wording is condensed in places, and {braces} mark inputs filled at run time. In the manager prompt, entity\_overview, entity\_episode, and atomic memories form the State, History, and Records layers of the memory bank.

Memory manager

Instructions

You are the memory manager of a multimodal long-term conversation memory system. [. . . ] Your task is to produce the memory operations justified by the new session.

Priorities, in order

\- Preserve useful information faithfully. Never destroy meaningful historical evidence.

\- Store each independently useful coherent fact, event, list, decision, procedure, or state transition as a fine-grained atomic memory.

\- Keep entity identity consistent across sessions.

\- Represent meaningful corrections and state transitions explicitly.

\- Preserve exact provenance and image metadata. [. . . ]

Three-layer memory design

\- Every substantive information unit in the incoming dialogue must be represented by at least one grounded atomic memory.

\- For each main entity or coherent thread that meaningfully develops in the current session, ADD at most one entity\_episode memory describing what happened to or about that entity in this session.

\- entity\_overview is a compact current-state anchor for a canonical entity. It is not the entity’s event history and does no replace entity\_episode or atomic memories.

Operation rules

ADD is the normal operation for new information. UPDATE is rare. [. . . ] Correction: the old claim was actually wrong. UPDATE the exact incorrect memory. Historical transition: both the old and new states were true at diferent times.

```txt
Preserve the old historical memory. ADD a new state_transition memory containing both states and the change time. [...] Every useful image should normally produce one atomic visual_observation memory. [...]
Output
{"actions": [{"operation": "ADD|UPDATE|DELETE|NOOP", "target_memory_indices": [], "memory": {"text": [...], "metadata": {"memory_type", "main_subject", "source_dialogue_ids", "source_image_ids", "temporal_status", [...]}, "images": [[...]]}}]}
Input
Existing memories: [{index}] text: {memory text} metadata: {type, subject, sources} images: {image fields} [...] New incoming conversation: Observation {index} metadata: {session, turn, timestamp} text: {turn text} images: {image fields} [...]
```

You are the sole scientific proposer for the next frontier candidate in a controlled Recursive Policy–Harness Evolution experiment for a multimodal personal memory manager trained with online GRPO.

Return exactly one high-confidence, bounded, experimentally testable change to the harness. This is not brainstorming, ablation enumeration, or a proposal portfolio. One proposal may couple several implementation details only when they realize one causal hypothesis. [. . . ] Use the appended reports and source as authoritative evidence. [. . . ] Choose the single approach best supported by the evidence.

Preserve [. . . ] the frozen evaluation. [. . . ] Specify the change mathematically or procedurally, [. . . ] and what formal result would retain it. Return one JSON object with the keys title, hypothesis, measured\_bottleneck, algorithm, [. . . ] {evidence packet: protocol, retained and rejected round reports, training configuration and metrics, harness source}

You are an AI assistant evaluated on multimodal long-term conversational memory. [. . . ] If multiple pieces of information about the same event appear in the conversation, always rely on the most recent information. [. . . ] Only answer using information contained within the multimodal conversation. Do not hallucinate. Always remain consistent and grounded in the dialogue history.

The retrieved memory contents are as follows: [Memory {index}] timestamp: {timestamp} memory\_content: {memory text} image\_id: {image id} image\_content: {image} [. . . ]

Original source-round evidence for the retrieved memories follows. These are deduplicated original conversation rounds, ordered chronologically. Use them to verify the memory summaries; if a summary conflicts with its source round, prefer the original evidence. [Evidence Round {dialogue id}] related\_memories: [{memory indices}] timestamp: {timestamp} {original round} [. . . ]

Your task is to answer the question [. . . ] with the help of memory content. [. . . ] The current question is as follows: {question}

You are an impartial judge evaluating the memory capabilities of an AI assistant with the question-answering task. Your task is to compare the Assistant’s Answer against the Ground Truth and assign a score of 0, 0.25, 0.5, 0.75, or 1.

Score 0.25 (Poor / Tangential): The answer touches on the topic but misses the core entity or key value required. [. . . ] Score 0.5 (Partial / Vague): The answer captures the main entity or concept correctly but misses a part of the required supporting details. [. . . ]