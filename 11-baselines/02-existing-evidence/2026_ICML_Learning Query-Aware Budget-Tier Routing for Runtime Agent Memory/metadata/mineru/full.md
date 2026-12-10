# Learning Query-Aware Budget-Tier Routing for Runtime Agent Memory

Haozhen Zhang <sup>\*</sup> <sup>1</sup> Haodong Yue <sup>\*</sup> <sup>2</sup> Tao Feng <sup>3</sup> Quanyu Long <sup>1</sup> Jianzhu Bao <sup>1</sup> Bowen Jin <sup>3</sup> Weizhi Zhang <sup>4</sup> Xiao Li <sup>5</sup> Jiaxuan You <sup>3</sup> Chengwei Qin <sup>6</sup> Wenya Wang <sup>1</sup>

## Abstract

Memory is increasingly central to Large Language Model (LLM) agents operating beyond a single context window, yet most existing systems rely on offline, query-agnostic memory construction that can be inefficient and may discard querycritical information. Although runtime memory utilization is a natural alternative, prior work often incurs substantial overhead and offers limited explicit control over the performance-cost tradeoff. In this work, we present BudgetMem, a runtime agent memory framework for explicit, queryaware performance–cost control. BudgetMem structures memory processing as a set of memory modules, each offered in three budget tiers (i.e., LOW/MID/HIGH). A lightweight router performs budget-tier routing across modules to balance task performance and memory construction cost, which is implemented as a compact neural policy trained with reinforcement learning. Using BudgetMem as a unified testbed, we study three complementary strategies for realizing budget tiers: implementation (method complexity), reasoning (inference behavior), and capacity (module model size). Across LoCoMo, LongMemEval, and HotpotQA, BudgetMem surpasses strong baselines when performance is prioritized (i.e., high-budget setting), and delivers better accuracy–cost frontiers under tighter budgets. Moreover, our analysis disentangles the strengths and weaknesses of different tiering strategies, clarifying when each axis delivers the most favorable trade-offs under varying budget regimes. Code is available at https://github.com/ViktorAxelsen/BudgetMem

## 1. Introduction

Memory has become a core component of modern Large Language Model (LLM) agents, enabling them to retain and reuse information beyond a single context window for long-horizon interaction, personalization, and knowledgeintensive reasoning (Hu et al., 2025). Nevertheless, most prior work centers on offline, query-agnostic memory construction, where past context is preprocessed, compressed, or indexed in a fixed manner without conditioning on the downstream query (Kang et al., 2025; Fang et al., 2025; Zhong et al., 2024; Xu et al., 2025; Packer et al., 2023; Chhikara et al., 2025). This “build once, use always” paradigm can be wasteful and brittle: it spends computation regardless of what a particular query needs, while potentially omitting crucial information for specific queries.

Instead, an intuitive alternative is on-demand memory extraction, where computation is triggered at runtime based on the current query. This flexibility comes at a cost: it pushes memory processing to runtime, making cost and latency first-class concerns. In practice, industrial LLM systems increasingly provide explicit, often tiered compute controls (e.g., “thinking” modes (Singh et al., 2025), reasoning levels (OpenAI, 2025), or heavier-model options (Anthropic, 2025)), reflecting the need to balance quality against runtime cost. This motivates a key question for agent memory: how can we enable explicit and controllable performance–cost trade-offs for runtime memory extraction?

Unfortunately, enabling performance-cost trade-offs for runtime agent memory is fundamentally challenging. Most existing trade-off mechanisms operate offline, while ondemand memory pushes these decisions to runtime, where each query raises a quality-cost choice. This exposes two core questions. First, where should budgets be applied? Existing systems often treat memory as a monolithic pipeline with a fixed compute setting, making trade-offs coarse and difficult to control (Kang et al., 2025; Zhong et al., 2024). This motivates defining an appropriate budgeting unit for runtime settings, i.e., which modular part(s) of the memory extraction process should be assigned budgets, so that computation can be controlled in a targeted and effective way. Second, how should budgets be realized? Prior work provides little systematic guidance on trade-offs for runtime memory, often resorting to ad hoc cost reduction or simply increasing compute (Yan et al., 2025a). As a result, even after a budgeting scheme is specified, it remains unclear how to operationalize budget control, which design axes best capture meaningful trade-offs, and how these choices behave across different budget regimes. Addressing these questions requires moving beyond one-off heuristics or compute-heavy escalation toward a more systematic view of performance–cost control for runtime agent memory.

To address the above challenges, we propose BudgetMem, a runtime agent memory framework that enables explicit, controllable performance–cost trade-offs for on-demand memory extraction. BudgetMem views runtime memory extraction as a multi-stage modular pipeline and makes computation controllable at the module level. Specifically, BudgetMem standardizes how each module is invoked by exposing a common budget-tier interface, so that a learned router can select among budget tiers within modules while keeping the overall extraction structure fixed.

Building on this modular backbone, BudgetMem provides three budget tiers (i.e., LOW/MID/HIGH) for each module, offering different quality-cost trade-offs. We instantiate budget tiers through three complementary tiering strategies: implementation tiering (varying the module implementation), reasoning tiering (varying inference behavior), and capacity tiering (varying the module’s model capacity). To navigate these tiered choices, BudgetMem employs a shared lightweight router that performs budget-tier routing as the query is processed: at each module, it selects a tier based on the available context (i.e., the query and intermediate module states). We train the router with reinforcement learning under a cost-aware reward that trades off task performance against memory extraction cost, forming controllable performance–cost behavior. This design yields a practical and controllable runtime memory system, while also enabling a unified comparison of different budget realization strategies.

In experiments on LoCoMo, LongMemEval, and HotpotQA, BudgetMem delivers strong gains over competitive baselines in performance-first (high-budget) settings, and exhibits clear performance–cost trade-off curves as budgets tighten. Moreover, our analyses disentangle the relative strengths of different budget tiering strategies, offering insights into which mechanisms provide the best returns under different budget regimes.

## Our contributions are summarized as follows:

• We introduce BudgetMem, a modular runtime agent memory framework that enables explicit performance– cost control for on-demand memory extraction via budget-tiered modules.

• We propose budget-tier routing, learning a shared lightweight router with reinforcement learning to select budget tiers during extraction and further instantiate three complementary budget realization strategies (i.e., implementation, reasoning, and capacity tiering) within a unified framework.

• Experiments on LoCoMo, LongMemEval, and HotpotQA demonstrate strong performance and clear performance–cost trade-offs, and our further analyses provide valuable insights into when different strategies deliver the best returns across budget regimes.

## 2. Related Work

## 2.1. Memory-Augmented LLM Agents

Memory-augmented LLM agents typically maintain an external memory store to overcome finite context windows and support long-horizon use. A large portion of prior work emphasizes offline or ahead-of-time memory construction, where past interactions are periodically summarized/compressed and indexed, and later accessed via retrieval at query time (Zhong et al., 2024; Packer et al., 2023; Lee et al., 2024; Kang et al., 2025; Fang et al., 2025). Representative designs organize memories chronologically and hierarchically (e.g., event summaries and persona profiles) with information retrieval and heuristic update rules such as recency-based decay (Zhong et al., 2024; Kang et al., 2025). More recent work enriches memory with agentic updates and structure, e.g., constructing metadata-rich notes and linking them into graphs for scalable retrieval and evolution (Xu et al., 2025), or using LLM-based memory managers to retrieve similar entries and apply discrete operations (i.e., add, update, delete, and no-op), with variants that build structured memories such as knowledge graphs (Chhikara et al., 2025). Several methods further introduce learning-based memory management (often via reinforcement learning) to optimize memory operations using downstream task signals (Yan et al., 2025b; Wang et al., 2025). On-demand utilization approaches also push beyond “retrieve-then-answer” by invoking deeper planning over memories (Yan et al., 2025a).

Despite these advances, runtime memory remains costly and is rarely framed as explicit performance–cost control: most work relies on fixed pipelines or studies efficiency mainly in offline construction (Fang et al., 2025). In contrast, we focus on runtime memory extraction and systematically compare controllable performance–cost trade-offs under budgets.

## 2.2. Inference-Time Performance-Cost Trade-offs in LLM Systems

A growing body of work studies how to trade LLM quality against runtime cost and latency by exposing controllable “compute knobs”. Existing approaches broadly fall into three categories. (i) Algorithmic and systems-level optimizations reduce inference cost without changing the task, including faster decoding (Fu et al., 2024; Cai et al., 2024; Li et al., 2024b), early-exit or adaptive-depth inference (Schuster et al., 2022), pruning/sparsity (Ma et al., 2023; Frantar & Alistarh, 2023; Sun et al., 2023), quantization (Xiao et al., 2023a; Liu et al., 2024), and serving-side optimizations such as caching/batching and KV-cache efficiency for long contexts (Zhang et al., 2023; Xiao et al., 2023b; Ge et al., 2023; Li et al., 2024a). (ii) Reasoning-level controls vary inference behavior under different budgets, e.g., direct generation vs. chain-of-thought (Wei et al., 2022), self-refinement and reflection loops (Yao et al., 2022; Shinn et al., 2023; Madaan et al., 2023), or bounded deliberation via limits on steps, samples, or search (Wang et al., 2022). (iii) Capacity-level controls vary effective model capacity, including mixture-ofexperts activation (Shazeer et al., 2017; Fedus et al., 2022) and distillation-based deployments (Gu et al., 2023; Agarwal et al., 2024), closely related to LLM routing across backends under budget constraints (Chen et al., 2024; Feng et al., 2024; Zhang et al., 2025; Jin et al., 2025).

While these directions offer practical mechanisms for controllable trade-offs, they have been less systematically explored in runtime agent memory, where computation is spent on memory extraction rather than answer generation. In this work, we take a first step toward bringing explicit performance–cost control to runtime agent memory by introducing a budget-tiered framework and studying complementary budget realization strategies in a unified setting.

## 3. Problem Setup and Method Overview

In this work, we study runtime agent memory extraction, where the system selectively processes raw historical records at query time to construct a compact memory for answering the current user query. Unlike offline pipelines that pre-compress or pre-structure the entire history, we keep past records intact and defer memory computation until a query arrives, avoiding irreversible information loss introduced by query-agnostic preprocessing. Before detailing the methodology, we briefly summarize the task setup from the perspectives of inputs and outputs.

Inputs. Let H denote the LLM agent’s history, e.g., prior conversations, logs, or documents. We first perform a lightweight, task-agnostic segmentation of H into a chunk store $\mathcal { C } \stackrel { - } { = } \{ c _ { i } \} _ { i = 1 } ^ { N }$ , where each $c _ { i }$ is a short text chunk<sup>1</sup>. Given a user query $q ,$ , a retriever $\mathcal { R }$ returns a subset of potentially relevant chunks:

$$
\mathcal {C} _ {q} = \mathcal {R} (q, \mathcal {C}), \qquad \mathcal {C} _ {q} \subset \mathcal {C}.\tag{1}
$$

where $( q , \mathcal { C } _ { q } )$ serves as input to runtime memory pipeline.

Outputs. The system produces (i) an extracted memory m that is compact and useful for the query, and (ii) a final answer $\hat { y }$ generated by an LLM conditioned on (q, m):

$$
m = f _ {\text { mem }} (q, \mathcal {C} _ {q}), \quad \hat {y} = f _ {\text { ans }} (q, m).\tag{2}
$$

Here $f _ { \mathrm { m e m } }$ is a learned, budget-controlled memory extraction procedure (our focus), while $f _ { \mathrm { a n s } }$ is an answer generator (e.g., a fixed LLM).

Budgeted runtime extraction. A key challenge is that runtime extraction occurs online and can be expensive; thus we seek explicit and controllable performance–cost tradeoffs. To this end, we design a modular memory pipeline in which each module exposes a small set of budget tiers (LOW/MID/HIGH). A shared lightweight router makes budget-tier routing decisions as the query is processed, selecting which tier to use for each module based on the available context (the query and intermediate signals). The extracted memory produced by the final module is then used to answer the query, and the end-to-end process yields a task-level performance signal and an extraction cost signal for optimizing the router in an end-to-end manner.

## 4. BudgetMem

In this section, we first introduce the BudgetMem modular pipeline backbone (Sec. 4.1), then formalize budget tiers and present three tiering strategies (Sec. 4.2), and finally detail how we learn budget-tier routing with a lightweight router optimized via reinforcement learning (Sec. 4.3).

## 4.1. Modular Runtime Memory Pipeline

As shown in Figure 1, BudgetMem implements $f _ { \mathrm { m e m } }$ as a multi-stage modular pipeline that progressively refines retrieved raw chunks into a query-focused memory. We instantiate the pipeline with a simple, interpretable module composition (filtering → parallel extraction → summarization) for our dialogue-centric evaluation, serving as a concrete backbone for studying budget control. Note that while we use this instantiation in our experiments, the framework itself does not assume a specific module set, and can be adapted to other modular memory pipelines.

Pipeline structure. Given $( q , \mathcal { C } _ { q } )$ , BudgetMem executes a fixed modular pipeline:

$$
\mathcal {M} _ {\text { fil }} \to \{\mathcal {M} _ {\text { ent }}, \mathcal {M} _ {\text { tmp }}, \mathcal {M} _ {\text { top }} \} \to \mathcal {M} _ {\text { sum }}.\tag{3}
$$

At a high level, $\mathcal { M } _ { \mathrm { f i l } }$ (i.e., filter module) refines the retrieved context, the parallel modules $\{ \mathcal { M } _ { \mathrm { e n t } } , \mathcal { M } _ { \mathrm { t m p } } , \mathcal { M } _ { \mathrm { t o p } } \}$ (i.e., entity, temporal, and topic module) extract complementary intermediate contexts, and $\mathcal { M } _ { \mathrm { s u m } }$ aggregates them into the final memory. The output of an earlier module is fed into later modules, forming intermediate states that the pipeline refines over stages. Since our focus is on budget-tier control and routing rather than the specific module implementations, we leave module details to Appendix A.5.

Figure 1. BudgetMem overview. Given a user query q, we retrieve raw chunks $\mathcal { C } _ { q }$ from a chunked history (without offline memory preprocessing) and process them with a modular pipeline (filter → entity/temporal/topic → summary). Each module exposes LOW/MID/HIGH budget tiers instantiated by one of three strategies (implementation, reasoning, capacity). A shared lightweight router selects tiers module-wise based on the query and intermediate states, and is trained with reinforcement learning using task and cost rewards to yield controllable performance–cost trade-offs. $( { \mathcal { C } } _ { q } ) \mathrm { ~ : ~ }$ retrieved raw chunks, ${ \tilde { \mathcal { C } } } _ { q } \colon$ filtered chunks, e, t, p: extracted contexts, m: extracted memory)

Module interfaces and intermediate states. We represent each module invocation by a context that includes the query and the currently available signals. The filtering module produces a refined chunk set

$$
\tilde {\mathcal {C}} _ {q} = \mathcal {M} _ {\mathrm{fil}} (q, \mathcal {C} _ {q}).\tag{4}
$$

where $\tilde { \mathcal { C } } _ { q }$ can be viewed as a more focused subset or reweighted set of chunks. Next, three extraction modules operate in parallel on the filtered context:

$$
e = \mathcal {M} _ {\mathrm{ent}} (q, \tilde {\mathcal {C}} _ {q}), \quad t = \mathcal {M} _ {\mathrm{tmp}} (q, \tilde {\mathcal {C}} _ {q}), \quad p = \mathcal {M} _ {\mathrm{top}} (q, \tilde {\mathcal {C}} _ {q}).\tag{5}
$$

where $e , t , p$ denote extracted contexts (e.g., entity-centric facts, temporal cues, topical summaries) that can be represented as text, structured fields, or compact natural-language notes. Finally, the summarization module aggregates these outputs into the extracted memory:

$$
m = \mathcal {M} _ {\text { sum }} (q, e, t, p),\tag{6}
$$

which is then provided to the answer generator $( \mathrm { i } . \mathrm { e } . , \hat { y } =$ $f _ { \mathrm { a n s } } ( q , m ) ,$ ).

Budget-tier interface (conceptual). Each module M in the pipeline is exposed through a common budget-tier interface, meaning that the module can be invoked under different computation budgets (LOW/MID/HIGH) while preserving the same input–output contract. This standardization enables module-level budget control and lays the foundation for learning budget-tier routing (Sec. 4.3) and for comparing different tiering strategies (Sec. 4.2).

## 4.2. Budget Tiers and Tiering Strategies

BudgetMem equips each module M in the pipeline with a small set of budget tiers to expose explicit quality–cost options during runtime extraction. Specifically, every module provides three tiers, LOW/MID/HIGH, which correspond to increasing computational budget and (typically) improved extraction quality. Importantly, budget tiers are defined within each module via a common budget-tier interface (Sec. 4.1), enabling the router to make fine-grained, modulewise budget decisions without altering the pipeline structure.

Tiering strategies. A key question is how to realize these tiers in practice. Motivated by common performance–cost knobs used in modern LLM systems (Sec. 2.2), we study three complementary tiering strategies that capture different sources of cost variation: (i) implementation tiering, which varies the module implementation (from lightweight heuristics to learned task-specific models to LLM-based processing); (ii) reasoning tiering, which varies the inference behavior while keeping the underlying model backbone fixed (e.g., direct generation vs. more deliberative inference patterns); and (iii) capacity tiering, which varies the model capacity used inside a module (e.g., smaller vs. larger LMs). These strategies are orthogonal: they trade computation through different mechanisms (algorithmic procedure, reasoning patterns, and model size), enabling direct comparison of their trade-off characteristics in a unified framework.

Realizing LOW/MID/HIGH. For implementation tiering, LOW uses lightweight rule-based or pattern-based processing, MID uses a compact learned model specialized for the module function (typically BERT-based models (Devlin et al., 2019)), and HIGH upgrades the module to LLM-based processing for higher-quality extraction. For reasoning tiering, tiers are realized by progressively more computeintensive inference behaviors (e.g., LOW: direct; MID: CoT-style (Wei et al., 2022); HIGH: multi-step/reflectionstyle (Shinn et al., 2023)). For capacity tiering, tiers correspond to increasing model sizes used to implement the same module function. Concrete instantiations for each module under each strategy are provided in Appendix A.5.

## 4.3. Learning Module-Wise Budget-Tier Routing

Given tiered modules, BudgetMem learns a shared lightweight router that performs budget-tier routing throughout the modular pipeline. As the query is processed stageby-stage, the router selects a budget tier for each module invocation, yielding a sequence of tier decisions for a single query. Since the memory extraction process can involve non-differentiable components, we formulate routing as a sequential decision problem and optimize the router with reinforcement learning.

Policy, state, and action. Let $\pi _ { \theta }$ denote the router policy with parameters θ. At each module invocation step $k ,$ the router observes a state $s _ { k }$ that summarizes the available context, and outputs an action $a _ { k } ~ \in$ {LOW, MID, HIGH} selecting the tier for the current module. Concretely, we construct $s _ { k }$ from: (i) the query q, (ii) the current module input (i.e., the output from the previous module), and (iii) a module descriptor indicating which module is being routed<sup>2</sup>. The chosen action $a _ { k }$ determines the budget tier at which the module is executed, producing the next intermediate signal(s) and thus the next state.

Episode and objective. A complete run of the modular pipeline for one query constitutes an episode. After executing all routed modules, we obtain an extracted memory m and generate an answer $\hat { y } = f _ { \mathrm { a n s } } ( q , m )$ , from which we compute a task performance reward $r _ { \mathrm { t a s k } } \in [ 0 , 1 ]$ . In addition, the routed module executions incur an extraction cost, which we convert into a cost reward $r _ { \mathrm { c o s t } } .$ . We optimize the router under a cost-aware objective that trades off task performance and extraction cost:

$$
r = r _ {\text { task }} + \lambda \cdot \alpha \cdot r _ {\text { cost }},\tag{7}
$$

where λ controls the performance–cost trade-off preference, and α is a scaling factor used to align reward magnitudes (described below). We use a standard policy optimization algorithm (e.g., PPO (Schulman et al., 2017)) to optimize π<sub>θ</sub>; algorithmic details are provided in Appendix A.4.

Cost modeling. We define the raw extraction cost as the sum of per-module costs along the routed pipeline:

$$
c _ {\mathrm{raw}} = \sum_ {k} c (\mathcal {M} _ {k}, a _ {k}).\tag{8}
$$

For LLM-based tiers, we measure $c ( \cdot )$ by token usage multiplied by the corresponding input/output token prices; for non-LLM tiers (e.g., lightweight heuristics), the cost is treated as negligible in comparison. To make the cost term commensurate with $r _ { \mathrm { t a s k } } .$ , we apply a sliding-window normalization to map costs to a bounded scale (Zhang et al., 2025). Specifically, we maintain a recent window of raw costs and normalize $\sqrt { c _ { \mathrm { r a w } } }$ using robust quantiles:

$$
\tilde {c} = \frac {\sqrt {c _ {\mathrm{raw}}} - Q _ {5}}{Q _ {9 5} - Q _ {5}}, \qquad r _ {\mathrm{cost}} = 1 - \operatorname{clip} (\tilde {c}, 0, 1),\tag{9}
$$

where $Q _ { 5 }$ and $Q _ { 9 5 }$ denote the 5th and 95th percentiles computed over the sliding window.

Reward-scale alignment. In practice, we observe that $r _ { \mathrm { t a s k } }$ and $r _ { \mathrm { c o s t } }$ can exhibit different variances during training, which may cause the higher-variance term to dominate policy updates. To mitigate this, we introduce a simple variance-based alignment factor:

$$
\alpha = \frac {\mathrm{std} (r _ {\mathrm{task}})}{\mathrm{std} (r _ {\mathrm{cost}}) + \epsilon},\tag{10}
$$

where $\operatorname { s t d } ( \cdot )$ is computed over recent training rewards and ϵ is a small constant. The final reward in Eq. 7 then balances (i) the controllable trade-off via λ and (ii) stabilized optimization via α.

## 5. Experimental Setup

## 5.1. Datasets, Metrics, and Baselines

Datasets. We evaluate BudgetMem on three benchmarks that stress long-horizon memory and long-context question answering (QA): LoCoMo (Maharana et al., 2024) and LongMemEval (Wu et al., 2024), which are widely used for agent memory evaluation, and HotpotQA (Yang et al., 2018)<sup>3</sup> as a representative long-context QA task.

Metrics. We report both task performance and cost to characterize performance–cost trade-offs. For task performance, we use F1-score (F1) and LLM-as-a-judge (Judge)

Cost is computed by summing all tokens across model calls and applying the model’s respective input- and output-token prices <sup>†</sup> indicates no training using this base model (transfer evaluation only).
Table 1. Experimental results on LoCoMo, LongMemEval, and HotpotQA datasets using F1-score (F1), LLM-as-a-Judge (Judge), and Cost under the performance-first setting.

<table><tr><td rowspan="2">Methods</td><td colspan="3">LoCoMo</td><td colspan="3">LongMemEval</td><td colspan="3">HotpotQA</td><td colspan="3">Avg.</td></tr><tr><td>F1</td><td>Judge</td><td>Cost $^{\downarrow}$ </td><td>F1</td><td>Judge</td><td>Cost $^{\downarrow}$ </td><td>F1</td><td>Judge</td><td>Cost $^{\downarrow}$ </td><td>F1</td><td>Judge</td><td>Cost $^{\downarrow}$ </td></tr><tr><td colspan="13">LLaMA-3.3-70B-Instruct</td></tr><tr><td>ReadAgent</td><td>22.48</td><td>31.05</td><td>0.57</td><td>20.75</td><td>27.72</td><td>13.68</td><td>15.33</td><td>30.08</td><td>4.19</td><td>19.52</td><td>29.62</td><td>6.14</td></tr><tr><td>MemoryBank</td><td>22.27</td><td>28.98</td><td>0.73</td><td>26.74</td><td>32.67</td><td>3.94</td><td>22.25</td><td>23.75</td><td>7.75</td><td>23.75</td><td>28.47</td><td>4.14</td></tr><tr><td>A-MEM</td><td>26.43</td><td>32.96</td><td>2.88</td><td>21.74</td><td>33.17</td><td>80.02</td><td>43.25</td><td>54.69</td><td>26.74</td><td>30.47</td><td>40.27</td><td>32.07</td></tr><tr><td>LangMem</td><td>22.31</td><td>25.96</td><td>0.48</td><td>12.00</td><td>17.00</td><td>16.60</td><td>22.78</td><td>22.66</td><td>10.95</td><td>19.03</td><td>21.87</td><td>9.34</td></tr><tr><td>Mem0</td><td>11.04</td><td>28.18</td><td>2.89</td><td>27.70</td><td>42.08</td><td>13.57</td><td>28.03</td><td>36.72</td><td>4.30</td><td>22.26</td><td>35.66</td><td>6.92</td></tr><tr><td>MemoryOS</td><td>30.62</td><td>34.55</td><td>1.97</td><td>12.97</td><td>33.50</td><td>38.83</td><td>34.50</td><td>43.36</td><td>13.32</td><td>26.03</td><td>37.14</td><td>18.04</td></tr><tr><td>LightMem</td><td>33.88</td><td>40.76</td><td>1.50</td><td>26.74</td><td>48.51</td><td>5.28</td><td>45.73</td><td>58.37</td><td>10.10</td><td>35.45</td><td>49.21</td><td>5.63</td></tr><tr><td>BudgetMem-IMP</td><td>38.75</td><td>50.32</td><td>1.80</td><td>37.47</td><td>56.00</td><td>0.71</td><td>49.31</td><td>65.77</td><td>1.35</td><td>41.84</td><td>57.36</td><td>1.29</td></tr><tr><td>BudgetMem-REA</td><td>40.92</td><td>52.23</td><td>2.90</td><td>40.53</td><td>58.00</td><td>0.67</td><td>51.12</td><td>61.93</td><td>0.99</td><td>44.19</td><td>57.39</td><td>1.52</td></tr><tr><td>BudgetMem-CAP</td><td>43.05</td><td>54.62</td><td>2.40</td><td>40.24</td><td>60.50</td><td>0.80</td><td>53.87</td><td>64.85</td><td>0.93</td><td>45.72</td><td>59.99</td><td>1.38</td></tr><tr><td colspan="13">Qwen3-Next-80B-A3B-Instruct $^{\dagger }$ </td></tr><tr><td>ReadAgent</td><td>22.45</td><td>31.37</td><td>0.24</td><td>27.72</td><td>20.75</td><td>4.97</td><td>18.05</td><td>25.78</td><td>1.75</td><td>22.74</td><td>25.97</td><td>2.32</td></tr><tr><td>MemoryBank</td><td>23.53</td><td>34.71</td><td>0.25</td><td>10.56</td><td>28.22</td><td>3.45</td><td>18.64</td><td>31.25</td><td>1.79</td><td>17.58</td><td>31.39</td><td>1.83</td></tr><tr><td>A-MEM</td><td>27.65</td><td>38.54</td><td>2.88</td><td>10.82</td><td>31.19</td><td>21.00</td><td>40.54</td><td>50.39</td><td>8.34</td><td>26.34</td><td>40.04</td><td>10.74</td></tr><tr><td>LangMem</td><td>20.89</td><td>23.40</td><td>0.14</td><td>11.01</td><td>14.00</td><td>3.99</td><td>20.77</td><td>21.09</td><td>17.56</td><td>17.56</td><td>19.50</td><td>2.82</td></tr><tr><td>Mem0</td><td>10.77</td><td>25.32</td><td>1.15</td><td>25.71</td><td>36.14</td><td>4.96</td><td>24.72</td><td>37.89</td><td>2.02</td><td>20.40</td><td>33.12</td><td>2.71</td></tr><tr><td>MemoryOS</td><td>35.43</td><td>38.85</td><td>0.75</td><td>13.35</td><td>33.00</td><td>15.84</td><td>41.21</td><td>53.52</td><td>11.68</td><td>30.00</td><td>41.79</td><td>9.42</td></tr><tr><td>LightMem</td><td>32.85</td><td>42.83</td><td>0.70</td><td>27.70</td><td>47.52</td><td>3.39</td><td>41.29</td><td>55.42</td><td>8.56</td><td>33.95</td><td>48.59</td><td>4.21</td></tr><tr><td>BudgetMem-IMP</td><td>40.14</td><td>54.38</td><td>0.80</td><td>29.18</td><td>52.00</td><td>0.30</td><td>46.67</td><td>57.42</td><td>0.63</td><td>38.66</td><td>54.60</td><td>0.58</td></tr><tr><td>BudgetMem-REA</td><td>40.19</td><td>53.34</td><td>1.11</td><td>35.84</td><td>59.00</td><td>0.26</td><td>57.67</td><td>70.83</td><td>0.17</td><td>44.57</td><td>61.06</td><td>0.51</td></tr><tr><td>BudgetMem-CAP</td><td>41.22</td><td>53.18</td><td>0.61</td><td>31.01</td><td>56.00</td><td>0.17</td><td>58.70</td><td>72.08</td><td>0.22</td><td>43.64</td><td>60.42</td><td>0.33</td></tr></table>

Bold indicates the best score within each base model block. Avg. is averaged over datasets for each metric.

to assess the correctness of a model prediction against the ground-truth answer. For cost, we measure memory extraction cost by aggregating API usage (input & output tokens) for all model calls made by BudgetMem during extraction, and converting token counts into monetary cost using the corresponding service pricing<sup>4</sup>.

Baselines. We compare BudgetMem against a diverse set of strong memory-augmented baselines: (1) ReadAgent (Lee et al., 2024), (2) MemoryBank (Zhong et al., 2024), (3) A-MEM (Xu et al., 2025), (4) Lang-Mem (LangChain, 2025), (5) Mem0 (Chhikara et al., 2025), (6) MemoryOS (Kang et al., 2025), and (7) Light-Mem (Fang et al., 2025). These baselines cover a broad range of memory architectures, providing a comprehensive comparison against prior agent memory systems. More details are provided in Appendix A.

## 5.2. Implementation Details

We use LLaMA-3.3-70B-Instruct (Grattafiori et al., 2024) and Qwen3-Next-80B-A3B-Instruct (Yang et al., 2025) as the base LLMs, accessed via an API service. We train the budget-tier router with LLaMA as the memory-extraction backbone, then directly test the same trained router with Qwen as the backbone without retraining. For the retrieval and chunking, we split each history or document into fixedlength text chunks (with a default chunk size of 256 for LoCoMo and LongMemEval; 1024 for HotpotQA) and use Contriever (Izacard et al., 2021) as the default retriever. For each query, we retrieve a candidate set of chunks and then apply the same top-K budget (K=5) for downstream memory processing, so that BudgetMem and all baselines operate under a matched retrieval context size.

As for training, we follow a 6/2/2 split for train/validation/test across datasets, and keep the same data splits and evaluation protocols for all methods to ensure fair comparison. We employ the Proximal Policy Optimization (PPO) (Schulman et al., 2017) as the default RL algorithm and use Adam optimizer with a batch size of 32 for up to 600 training steps. Appendix A and C provide additional hyperparameters, prompts, and implementation details.

## 6. Experimental Analysis

We organize experiments as follows. In Sec. 6.1, we report performance-first results (λ = 0) and compare three variants: BudgetMem-IMP, BudgetMem-REA, and BudgetMem-CAP. Sec. 6.2 varies λ to trace performance– cost curves, Sec. 6.3 ablates cost modeling and reward design, and Sec. 6.4 provides further analysis.

Figure 2. Performance–cost trade-offs across tiering strategies on LoCoMo. By varying the cost weight λ, BudgetMem traces smooth, controllable frontiers that shift toward higher performance as budget increases, and envelop baselines in both low- and high-cost regimes.

## 6.1. Main Results

As shown in Table 1, we evaluate BudgetMem under the performance-first setting on LoCoMo, LongMemEval, and HotpotQA, comparing against a diverse set of representative memory systems. The results support three key findings.

Effectiveness. BudgetMem delivers substantial improvements across all three datasets, consistently outperforming prior methods in both F1 and LLM-Judge. For example, on LongMemEval with the LLaMA-3.3-70B backbone, BudgetMem-CAP achieves a Judge score of 60.50, surpassing the strongest baseline LightMem (48.51) by a large margin, demonstrating stronger long-context evidence utilization and higher answer quality.

Strong performance under controlled cost. Even in the performance-first regime, BudgetMem remains costefficient, achieving higher quality without incurring excessive overhead. Notably, on HotpotQA with Qwen3-Next-80B-A3B, BudgetMem-CAP achieves the best Judge score (72.08) at a cost of 0.22, while BudgetMem-REA reaches a comparable Judge score (70.83) at an even lower cost (0.17). This efficiency stems from BudgetMem’s runtime, on-demand design: rather than processing the entire history offline, it retrieves query-relevant raw chunks and spends extraction compute only when needed. We note an exception on LoCoMo, where histories are shorter and offline pipelines incur less overhead, so cost differences across methods become less pronounced.

Strongest overall performance on aggregate. When aggregating results across datasets, BudgetMem variants consistently rank at the top within each backbone block, indicating strong overall effectiveness rather than gains limited to a single benchmark. This trend holds for both LLaMA and Qwen, showing that BudgetMem delivers broadly strong performance across diverse evaluation settings under the performance-first regime.

## 6.2. Exploring Trade-off Across Tiering Strategies

As shown in Figure 2, we systematically compare the performance–cost distributions on LoCoMo across the three tiering axes. As the budget is relaxed (smaller λ), BudgetMem exhibits a smooth upward-leftward trend in the cost–performance, yielding a continuous and controllable trade-off frontier that envelopes prior baselines in both lowand high-cost regimes, achieving higher Judge at comparable cost or lower cost at comparable performance. Notably, implementation and capacity tiering span a broader cost range: implementation tiering delivers rapid Judge gains under moderate budgets, while capacity tiering continues to push the frontier outward as the budget increases, attaining the best quality in the high-budget regime. In contrast, reasoning tiering exhibits pronounced cost concentration: because it primarily adjusts inference behaviors (e.g., direct/reflection) while holding the underlying model capacity fixed, the additional cost is dominated by a relatively stable token overhead, leading to a narrower spread in cost. This pattern suggests that the reasoning axis acts more like a fine-grained quality knob within a limited cost bandwidth, providing meaningful improvements at similar cost, but offering less room for exploring extremely low-budget settings or extrapolating to very high-budget performance than implementation/capacity tiering. Overall, BudgetMem consistently advances the Pareto frontier from budget-constrained to performance-first regimes, and the differences among tiering axes further indicate that implementation/capacity tiering is better suited for widening budget coverage and extrapolating the boundary, whereas reasoning tiering is most effective for refining quality within a relatively concentrated cost region.

## 6.3. Ablating Reward-scale Alignment

As shown in Figure 3, we ablate the reward-scale alignment (Sec. 4.3) under the capacity tiering strategy on LoCoMo. Because the task reward and cost reward can differ markedly in scale and variability, removing alignment makes optimization unstable and can bias learning toward the cost term, yielding a degenerate low-cost policy. Empirically, without reward-scale alignment (and with a cost weight λ=0.3), the router collapses to selecting the LOW tier for most modules, substantially reducing answer quality and driving the Judge score to the lowest level. In contrast, with reward-scale alignment enabled, the router learns a more graded use of tiers, producing a much smoother and betterbehaved performance–cost frontier. This ablation highlights that reward-scale alignment is important for balancing learning signals, enabling meaningful cost–performance control rather than trivial cost minimization.

w/ Reward-scale Alignment w/o Reward-scale Alignment

Figure 3. Ablation of reward-scale alignment under capacity tiering strategy on LoCoMo.

## 6.4. Discussion

Budget tier selection ratio. Figure 4 analyzes modulelevel routing behavior on LongMemEval using the capacity tiering strategy by reporting the selection ratios of LOW/MID/HIGH tiers under different cost weights λ. Overall, the router exhibits a clear and interpretable budget response: as cost pressure increases, it systematically shifts probability mass from higher-cost tiers to cheaper ones, providing module-level evidence that BudgetMem allocates computation in a cost-aware manner.

More concretely, with a small λ (e.g., 0.1), the router assigns most modules to MID, prioritizing quality. At λ = 0.3, it increases the share of LOW while maintaining a substantial MID fraction, reflecting a controlled reduction in compute. Under larger λ, the policy further concentrates on LOW across modules to meet stricter cost preferences. Overall, these trends confirm that BudgetMem modulates tier usage in a predictable way as the budget preference changes.

Retrieval-size sensitivity analysis. Figure 5 shows cost and Judge score as we vary the number of retrieved raw chunks on LoCoMo, evaluated under all three tiering strategies. Increasing the retrieval size predictably raises cost due to longer inputs and additional processing, and it often improves Judge score by providing more supporting evidence, reflecting the standard trade-off between evidence coverage and computational overhead.

Figure 4. Budget-tier selection ratios. Module-wise LOW/MID/HIGH routing ratios on LongMemEval under varying cost weights λ using the capacity tiering strategy.

However, the benefit is not monotonic. In our setting, retrieving 5 chunks provides the best balance between cost and quality. Retrieving too many chunks can degrade performance: additional chunks introduce more redundant or weakly relevant content, increasing noise and potentially distracting the LLM, which lowers Judge score. Conversely, retrieving too few chunks provides insufficient evidence and limits downstream gains. Overall, these results highlight retrieval size as an important practical knob for balancing evidence sufficiency against context noise and cost.

Implementation Tiering Reasoning Tiering Capacity Tiering
Figure 5. Retrieval-size sensitivity on LoCoMo. Cost and Judge versus the number of retrieved raw chunks, evaluated under all three tiering strategies.

Latency analysis. Although our main cost metric focuses on monetary cost, latency is also important for practical deployment. We therefore additionally measure latency under a controlled local deployment, using Qwen as the shared backbone and the same hardware and inference stack for all methods. We avoid API latency in this comparison because it can be strongly affected by network conditions and provider-side scheduling, making it less suitable for fair relative comparison. Tables 2 and 3 report absolute latency in this setting, while we mainly use them to compare relative pipeline overhead across methods.

As shown in Table 2, BudgetMem exhibits the expected latency trade-off under different budget settings. For implementation tiering, increasing the cost weight reduces total inference latency from 3881 ms at λ = 0 to 1167 ms at λ = 0.9, while the retrieval/filter latency drops from 1176 ms to 46 ms. Reasoning and capacity tiering also reduce latency, although the reduction is milder because their tiers mainly change inference behavior or model capacity rather than replacing the filtering implementation. In addition, the measured GPU time remains small, around 44–52 ms per query, indicating that the lightweight router itself introduces limited overhead. As shown in Table 3, all methods benefit from batching, and the relative overhead of BudgetMem remains broadly consistent across serving settings. Overall, these results indicate that the retrieval/filter overhead is practically controllable, while system-level acceleration of the full pipeline is orthogonal to our goal and left for future work.

Table 2. Detailed latency on LoCoMo under controlled local deployment. Batch size is 1. All values are in milliseconds. Off. denotes average offline memory construction time, Total denotes average total inference latency, Filt. denotes average retrieval/filter module latency, and GPU denotes average GPU time. N/A indicates not applicable or not measured.

<table><tr><td>Method</td><td>Off.</td><td>Total</td><td>Filt.</td><td>GPU</td></tr><tr><td>MemoryOS</td><td>40657</td><td>2842</td><td>1488</td><td>N/A</td></tr><tr><td>A-MEM</td><td>26842</td><td>1449</td><td>49</td><td>N/A</td></tr><tr><td>LightMem</td><td>9740</td><td>1662</td><td>62</td><td>N/A</td></tr><tr><td>Ours-IMP ( $\lambda = 0$ )</td><td>N/A</td><td>3881</td><td>1176</td><td>46</td></tr><tr><td>Ours-IMP ( $\lambda = 0.3$ )</td><td>N/A</td><td>2432</td><td>556</td><td>46</td></tr><tr><td>Ours-IMP ( $\lambda = 0.9$ )</td><td>N/A</td><td>1167</td><td>46</td><td>46</td></tr><tr><td>Ours-REA ( $\lambda = 0$ )</td><td>N/A</td><td>3678</td><td>1274</td><td>47</td></tr><tr><td>Ours-REA ( $\lambda = 0.3$ )</td><td>N/A</td><td>3429</td><td>1216</td><td>45</td></tr><tr><td>Ours-REA ( $\lambda = 0.9$ )</td><td>N/A</td><td>3318</td><td>1209</td><td>48</td></tr><tr><td>Ours-CAP ( $\lambda = 0$ )</td><td>N/A</td><td>3461</td><td>1228</td><td>44</td></tr><tr><td>Ours-CAP ( $\lambda = 0.3$ )</td><td>N/A</td><td>3058</td><td>1079</td><td>46</td></tr><tr><td>Ours-CAP ( $\lambda = 0.9$ )</td><td>N/A</td><td>2853</td><td>976</td><td>52</td></tr></table>

Table 3. Batch-size scaling on LoCoMo. We report average total inference latency under different batch sizes. All values are in milliseconds. BS denotes batch size. For BudgetMem, we report Ours-REA with λ = 0.

<table><tr><td>BS</td><td>MemoryOS</td><td>A-MEM</td><td>LightMem</td><td>Ours-REA</td></tr><tr><td>1</td><td>2842</td><td>1449</td><td>1662</td><td>3678</td></tr><tr><td>2</td><td>1633</td><td>845</td><td>1059</td><td>2295</td></tr><tr><td>4</td><td>974</td><td>518</td><td>775</td><td>1327</td></tr><tr><td>8</td><td>604</td><td>296</td><td>438</td><td>858</td></tr><tr><td>16</td><td>387</td><td>154</td><td>269</td><td>547</td></tr><tr><td>32</td><td>203</td><td>96</td><td>163</td><td>326</td></tr></table>

## 7. Conclusion

We present BudgetMem, a runtime agent memory framework for explicit performance–cost control in on-demand memory extraction. BudgetMem equips each module in a modular memory pipeline with LOW/MID/HIGH budget tiers and learns a lightweight router to select tiers under a cost-aware objective. Using BudgetMem as a unified testbed, we compare three complementary tiering strategies—implementation, reasoning, and capacity—and characterize their trade-off behaviors across budgets. Experiments on LoCoMo, LongMemEval, and HotpotQA show strong performance in performance-first settings and improved performance–cost frontiers under tighter budgets, together with insights on when each strategy provides the best returns.

## Acknowledgements

This research/project is supported by the NTU Start-Up Grant (#023284-00001), Singapore, the MOE AcRF Tier 1 Seed Grant (RS37/24, #025041-00001), Singapore, and the Youth S&T Talent Support Programme of GDSTA (SKXRC2025462).

## Impact Statement

BudgetMem targets practical deployment challenges for memory-augmented agents by making memory computation explicitly controllable under budget constraints. This can benefit applications that require predictable latency or cost, and can lower barriers to using agent memory in resourcelimited settings.

BudgetMem is an architectural and training framework and does not introduce new data sources beyond what memoryaugmented agents already use. Potential risks are therefore similar to existing memory systems, such as occasional retrieval of irrelevant context or exposure of benign but unintended historical details. In practice, standard safeguards— e.g., sensible retention policies, basic access control, and routine evaluation of failure cases—can mitigate these issues. Overall, we expect BudgetMem’s primary impact to be improving the usability and controllability of agent memory under real-world budget constraints.

## References

Agarwal, R., Vieillard, N., Zhou, Y., Stanczyk, P., Garea, S. R., Geist, M., and Bachem, O. On-policy distillation of language models: Learning from self-generated mistakes. In The twelfth international conference on learning representations, 2024.

Anthropic. Claude code. https://github.com/

anthropics/claude-code, 2025. GitHub repository.

Cai, T., Li, Y., Geng, Z., Peng, H., Lee, J. D., Chen, D., and Dao, T. Medusa: Simple llm inference acceleration framework with multiple decoding heads. arXiv preprint arXiv:2401.10774, 2024.

Chen, S., Jiang, W., Lin, B., Kwok, J., and Zhang, Y. Routerdc: Query-based router by dual contrastive learning for assembling large language models. Advances in Neural Information Processing Systems, 37:66305–66328, 2024.

Chhikara, P., Khant, D., Aryan, S., Singh, T., and Yadav, D. Mem0: Building production-ready ai agents with scalable long-term memory. arXiv preprint arXiv:2504.19413, 2025.

Devlin, J., Chang, M.-W., Lee, K., and Toutanova, K. Bert: Pre-training of deep bidirectional transformers for language understanding. In Proceedings ofthe 2019 conference ofthe North American chapter ofthe associationfor computational linguistics: human language technologies, volume 1 (long and short papers), pp. 4171–4186, 2019.

Fang, J., Deng, X., Xu, H., Jiang, Z., Tang, Y., Xu, Z., Deng, S., Yao, Y., Wang, M., Qiao, S., et al. Lightmem: Lightweight and efficient memory-augmented generation. arXiv preprint arXiv:2510.18866, 2025.

Fedus, W., Zoph, B., and Shazeer, N. Switch transformers: Scaling to trillion parameter models with simple and efficient sparsity. Journal of Machine Learning Research, 23(120):1–39, 2022.

Feng, T., Shen, Y., and You, J. Graphrouter: A graph-based router for llm selections. arXiv preprint arXiv:2410.03834, 2024.

Frantar, E. and Alistarh, D. Sparsegpt: Massive language models can be accurately pruned in one-shot. In International conference on machine learning, pp. 10323–10337. PMLR, 2023.

Fu, Y., Bailis, P., Stoica, I., and Zhang, H. Break the sequential dependency of llm inference using lookahead decoding. arXiv preprint arXiv:2402.02057, 2024.

Ge, S., Zhang, Y., Liu, L., Zhang, M., Han, J., and Gao, J. Model tells you what to discard: Adaptive kv cache compression for llms. arXiv preprint arXiv:2310.01801, 2023.

Grattafiori, A., Dubey, A., Jauhri, A., Pandey, A., Kadian, A., Al-Dahle, A., Letman, A., Mathur, A., Schelten, A., Vaughan, A., et al. The llama 3 herd of models. arXiv preprint arXiv:2407.21783, 2024.

Gu, Y., Dong, L., Wei, F., and Huang, M. Minillm: Knowledge distillation of large language models. arXiv preprint arXiv:2306.08543, 2023.

Hu, Y., Liu, S., Yue, Y., Zhang, G., Liu, B., Zhu, F., Lin, J., Guo, H., Dou, S., Xi, Z., et al. Memory in the age of ai agents. arXiv preprint arXiv:2512.13564, 2025.

Izacard, G., Caron, M., Hosseini, L., Riedel, S., Bojanowski, P., Joulin, A., and Grave, E. Unsupervised dense information retrieval with contrastive learning. arXiv preprint arXiv:2112.09118, 2021.

Jin, B., Collins, T., Yu, D., Cemri, M., Zhang, S., Li, M., Tang, J., Qin, T., Xu, Z., Lu, J., et al. Controlling performance and budget of a centralized multi-agent llm system with reinforcement learning. arXiv preprint arXiv:2511.02755, 2025.

Kang, J., Ji, M., Zhao, Z., and Bai, T. Memory os of ai agent. arXiv preprint arXiv:2506.06326, 2025.

LangChain. Langmem. https://github.com/ langchain-ai/langmem, 2025. GitHub repository.

Lee, K.-H., Chen, X., Furuta, H., Canny, J., and Fischer, I. A human-inspired reading agent with gist memory of very long contexts. arXiv preprint arXiv:2402.09727, 2024.

Li, Y., Huang, Y., Yang, B., Venkitesh, B., Locatelli, A., Ye, H., Cai, T., Lewis, P., and Chen, D. Snapkv: Llm knows what you are looking for before generation. Advances in Neural Information Processing Systems, 37:22947– 22970, 2024a.

Li, Y., Wei, F., Zhang, C., and Zhang, H. Eagle: Speculative sampling requires rethinking feature uncertainty. arXiv preprint arXiv:2401.15077, 2024b.

Liu, Z., Oguz, B., Zhao, C., Chang, E., Stock, P., Mehdad, Y., Shi, Y., Krishnamoorthi, R., and Chandra, V. Llm-qat: Data-free quantization aware training for large language models. In Findings ofthe Associationfor Computational Linguistics: ACL 2024, pp. 467–484, 2024.

Ma, X., Fang, G., and Wang, X. Llm-pruner: On the structural pruning of large language models. Advances in neural information processing systems, 36:21702–21720, 2023.

Madaan, A., Tandon, N., Gupta, P., Hallinan, S., Gao, L., Wiegreffe, S., Alon, U., Dziri, N., Prabhumoye, S., Yang, Y., et al. Self-refine: Iterative refinement with selffeedback. Advances in Neural Information Processing Systems, 36:46534–46594, 2023.

Maharana, A., Lee, D.-H., Tulyakov, S., Bansal, M., Barbieri, F., and Fang, Y. Evaluating very long-term

conversational memory of llm agents. arXiv preprint arXiv:2402.17753, 2024.

OpenAI. Codex. https://github.com/openai/ codex, 2025. GitHub repository.

Packer, C., Fang, V., Patil, S., Lin, K., Wooders, S., and Gonzalez, J. Memgpt: Towards llms as operating systems. 2023.

Schulman, J., Wolski, F., Dhariwal, P., Radford, A., and Klimov, O. Proximal policy optimization algorithms. arXiv preprint arXiv:1707.06347, 2017.

Schuster, T., Fisch, A., Gupta, J., Dehghani, M., Bahri, D., Tran, V., Tay, Y., and Metzler, D. Confident adaptive language modeling. Advances in Neural Information Processing Systems, 35:17456–17472, 2022.

Shazeer, N., Mirhoseini, A., Maziarz, K., Davis, A., Le, Q., Hinton, G., and Dean, J. Outrageously large neural networks: The sparsely-gated mixture-of-experts layer. arXiv preprint arXiv:1701.06538, 2017.

Shinn, N., Cassano, F., Gopinath, A., Narasimhan, K., and Yao, S. Reflexion: Language agents with verbal reinforcement learning. Advances in Neural Information Processing Systems, 36:8634–8652, 2023.

Singh, A., Fry, A., Perelman, A., Tart, A., Ganesh, A., El-Kishky, A., McLaughlin, A., Low, A., Ostrow, A., Ananthram, A., et al. Openai gpt-5 system card. arXiv preprint arXiv:2601.03267, 2025.

Sun, M., Liu, Z., Bair, A., and Kolter, J. Z. A simple and effective pruning approach for large language models. arXiv preprint arXiv:2306.11695, 2023.

Wang, X., Wei, J., Schuurmans, D., Le, Q., Chi, E., Narang, S., Chowdhery, A., and Zhou, D. Self-consistency improves chain of thought reasoning in language models. arXiv preprint arXiv:2203.11171, 2022.

Wang, Y., Takanobu, R., Liang, Z., Mao, Y., Hu, Y., McAuley, J., and Wu, X. Mem-{\alpha}: Learning memory construction via reinforcement learning. arXiv preprint arXiv:2509.25911, 2025.

Wei, J., Wang, X., Schuurmans, D., Bosma, M., Xia, F., Chi, E., Le, Q. V., Zhou, D., et al. Chain-of-thought prompting elicits reasoning in large language models. Advances in neural information processing systems, 35:24824–24837, 2022.

Wu, D., Wang, H., Yu, W., Zhang, Y., Chang, K.-W., and Yu, D. Longmemeval: Benchmarking chat assistants on long-term interactive memory. arXiv preprint arXiv:2410.10813, 2024.

Xiao, G., Lin, J., Seznec, M., Wu, H., Demouth, J., and Han, S. Smoothquant: Accurate and efficient post-training quantization for large language models. In International conference on machine learning, pp. 38087–38099. PMLR, 2023a.

Xiao, G., Tian, Y., Chen, B., Han, S., and Lewis, M. Efficient streaming language models with attention sinks. arXiv preprint arXiv:2309.17453, 2023b.

Xu, W., Liang, Z., Mei, K., Gao, H., Tan, J., and Zhang, Y. A-mem: Agentic memory for llm agents. arXiv preprint arXiv:2502.12110, 2025.

Yan, B., Li, C., Qian, H., Lu, S., and Liu, Z. General agentic memory via deep research. arXiv preprint arXiv:2511.18423, 2025a.

Yan, S., Yang, X., Huang, Z., Nie, E., Ding, Z., Li, Z., Ma, X., Kersting, K., Pan, J. Z., Schutze, H., et al. Memory-¨ r1: Enhancing large language model agents to manage and utilize memories via reinforcement learning. arXiv preprint arXiv:2508.19828, 2025b.

Yang, A., Li, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Gao, C., Huang, C., Lv, C., et al. Qwen3 technical report. arXiv preprint arXiv:2505.09388, 2025.

Yang, Z., Qi, P., Zhang, S., Bengio, Y., Cohen, W., Salakhutdinov, R., and Manning, C. D. Hotpotqa: A dataset for diverse, explainable multi-hop question answering. In Proceedings of the 2018 conference on empirical methods in natural language processing, pp. 2369–2380, 2018.

Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K. R., and Cao, Y. React: Synergizing reasoning and acting in language models. In The eleventh international conference on learning representations, 2022.

Yu, H., Chen, T., Feng, J., Chen, J., Dai, W., Yu, Q., Zhang, Y.-Q., Ma, W.-Y., Liu, J., Wang, M., et al. Memagent: Reshaping long-context llm with multi-conv rl-based memory agent. arXiv preprint arXiv:2507.02259, 2025.

Zhang, H., Feng, T., and You, J. Router-r1: Teaching llms multi-round routing and aggregation via reinforcement learning. In The Thirty-ninth Annual Conference on Neural Information Processing Systems, 2025.

Zhang, Z., Sheng, Y., Zhou, T., Chen, T., Zheng, L., Cai, R., Song, Z., Tian, Y., Re, C., Barrett, C., et al. H2o:´ Heavy-hitter oracle for efficient generative inference of large language models. Advances in Neural Information Processing Systems, 36:34661–34710, 2023.

Zhong, W., Guo, L., Gao, Q., Ye, H., and Wang, Y. Memorybank: Enhancing large language models with long-term memory. In Proceedings ofthe AAAI Conference on Artificial Intelligence, volume 38, pp. 19724–19731, 2024.

## A. More Implementation Details

## A.1. Dataset Statistics

Table 4 summarizes the dataset statistics used in our experiments, including the train/validation/test split sizes (the number of training queries) and the average context length (in tokens) for LoCoMo (Maharana et al., 2024), LongMemEval (Wu et al., 2024), and HotpotQA (Yang et al., 2018).

Note that for HotpotQA, we follow the evaluation protocol and dataset construction in prior work (Yu et al., 2025): we concatenate evidence and distractor documents to form a long context, and use the same preprocessed test queries released in that setup.

Table 4. Dataset statistics.

<table><tr><td>Dataset</td><td>#Train/Val/Test</td><td>Avg. context len.</td></tr><tr><td>LoCoMo (Maharana et al., 2024)</td><td>1,236/446/304</td><td>18.0K tokens</td></tr><tr><td>LongMemEval (Wu et al., 2024)</td><td>282/94/94</td><td>122.1K tokens</td></tr><tr><td>HotpotQA (Yang et al., 2018; Yu et al., 2025)</td><td>5,250/1,750/128</td><td>26.0K tokens</td></tr></table>

## A.2. Evaluation Details

Tables 5 and 6 report the evaluation configuration. Table 5 lists hyperparameters shared across all datasets. Table 6 further specifies dataset-dependent evaluation settings.

Unless otherwise specified, we repeat each BudgetMem experiment with three different random seeds and report the averaged results. This reduces the effect of random initialization and training stochasticity, especially for the reinforcementlearning-based router. We use the same data splits, retrieval settings, and evaluation protocol across runs to ensure a fair and reproducible comparison.

Table 5. Hyperparameter Settings (shared across all datasets)

<table><tr><td>Hyperparameter</td><td>Value</td><td>Hyperparameter</td><td>Value</td></tr><tr><td>LLM Decoding Temperature</td><td>0.0</td><td>Batch Size</td><td>32</td></tr><tr><td>Embedding Dim (query/memory/desc)</td><td>768</td><td>Retrieval Top-K</td><td>5</td></tr><tr><td>LLM-Judge Model</td><td colspan="3">openai/gpt-oss-120b</td></tr><tr><td rowspan="3">Capacity Tiering Module Tier (LOW/MID/HIGH for Llama)</td><td colspan="3">L: meta/llama-3.2-3b-instruct;</td></tr><tr><td colspan="3">M: meta/llama-3.1-8b-instruct;</td></tr><tr><td colspan="3">H: meta/llama-3.3-70b-instruct</td></tr><tr><td rowspan="3">Capacity Tiering Module Tier (LOW/MID/HIGH for Qwen)</td><td colspan="3">L: qwen/qwen2.5-7b-instruct;</td></tr><tr><td colspan="3">M: qwen/qwq-32b;</td></tr><tr><td colspan="3">H: qwen/qwen3-next-80b-a3b-instruct</td></tr></table>

Table 6. Evaluation hyperparameters (dataset-specific).

<table><tr><td>Hyperparameter</td><td>LoCoMo</td><td>LongMemEval</td><td>HotpotQA</td></tr><tr><td>Chunking / chunk size</td><td>256</td><td>256</td><td>1024</td></tr><tr><td>Max Tokens for LLM Model</td><td>32</td><td>512</td><td>512</td></tr></table>

## A.3. Router State Representation

We provide additional details on the router state representation used in Sec. 4.3 to improve reproducibility. For each module invocation, the router state is constructed from three textual components: the user query, the current module input, and a module descriptor indicating which module is being routed. We encode these three components separately using all-mpnet-base-v2. This produces one 768-dimensional embedding for the query, one 768-dimensional embedding for the module input, and one 768-dimensional embedding for the module descriptor.

We then concatenate the query embedding and the module-input embedding, and apply a linear projection to obtain a 256-dimensional context representation. The module descriptor embedding is projected separately into a 256-dimensional module representation. Finally, we concatenate the 256-dimensional context representation and the 256-dimensional module representation to form the final 512-dimensional router state vector. This state vector is fed into the shared budget-tier router to predict the tier selection distribution over LOW, MID, and HIGH for the current module. The embedding model is kep frozen during training, while the projection layers and the router policy network are optimized with reinforcement learning.

## A.4. Details on PPO Training Objectives

We train the shared budget-tier router policy $\pi _ { \theta }$ with Proximal Policy Optimization (PPO) to make query-aware, module-wise tier selections along the fixed modular runtime memory pipeline: $M _ { \mathrm { f i l } }  \{ M _ { \mathrm { e n t } } , M _ { \mathrm { t m p } } , M _ { \mathrm { t o p } } \}  M _ { \mathrm { s u m } }$

Episode, actions, and states. A single query constitutes one PPO episode: given $( q , C _ { q } )$ , the router sequentially selects a budget tier for each module invocation, executes the routed pipeline to obtain extracted memory $m ,$ and then produces the final answer $\hat { y } = f _ { \mathrm { a n s } } ( q , m )$ . At each routing step $k ,$ the action $a _ { k }$ chooses the module tier. We use a 3-way action space per module {LOW, MID, HIGH}. The state $s _ { k }$ is a compact embedding of (i) the query $q ,$ (ii) the current module input (i.e., the intermediate output from the previous stage), and (iii) a module descriptor that indicates which module is being routed. We use a single unified actor–critic network shared across modules; the module identity is injected via the module-descriptor embedding, enabling parameter sharing while retaining module-specific routing behavior.

Reward: performance–cost trade-off with normalization and alignment. After finishing all routed module executions for a query, we compute a task reward $r _ { \mathrm { t a s k } } \in [ 0 , 1 ]$ from answer quality (F1 or LLM-judge), and a cost reward $r _ { \mathrm { c o s t } }$ from the extraction cost incurred by routed module calls. We optimize the cost-aware scalar reward as follows:

$$
r = r _ {\mathrm{task}} + \lambda \cdot \alpha \cdot r _ {\mathrm{cost}}.\tag{11}
$$

Where. $r _ { \mathrm { t a s k } } \in [ 0 , 1 ]$ is the task reward computed from answer quality (F1 or LLM-as-a-judge); $r _ { \mathrm { c o s t } }$ is the (normalized) cost reward derived from the extraction cost incurred by routed module calls; λ controls the performance–cost trade-off; and α is the reward-scale alignment factor.

We compute $r _ { \mathrm { c o s t } }$ by applying sliding-window normalization to raw costs and mapping them to a bounded reward (Eq. 9), and compute α via variance-based reward-scale alignment (Eq. 10).

PPO objective with joint (multi-module) likelihood ratio. Let log $\pi _ { \boldsymbol { \theta } } ( a _ { k } \mid s _ { k } )$ be the per-module log-probability under the current policy. Because each query episode yields a sequence of module actions, we use the joint action probability over the routed trajectory:

$$
\log \pi_ {\theta} (\mathbf {a} \mid \mathbf {s}) = \sum_ {k} \log \pi_ {\theta} (a _ {k} \mid s _ {k}), \quad \rho = \exp \left(\log \pi_ {\theta} ^ {\text { new }} - \log \pi_ {\theta} ^ {\text { old }}\right).\tag{12}
$$

Where. At routing step $k , s _ { k }$ is the router state embedding and $a _ { k } \in \{ \mathrm { L O W }$ , MID, HIGH} is the chosen budget-tier action for the current module; $\pi _ { \boldsymbol { \theta } } ( \cdot )$ is the router policy parameterized by θ and log $\pi _ { \boldsymbol { \theta } } ( a _ { k } \mid s _ { k } )$ is the corresponding log-probability; $\mathbf { s } = \{ s _ { k } \} _ { k }$ and $\mathbf { a } = \{ a _ { k } \} _ { k }$ denote the full state–action sequence over a query episode, with joint log-likelihood log $\pi _ { \boldsymbol { \theta } } ( \mathbf { a } \mid \mathbf { s } )$ and $\rho$ is the PPO likelihood ratio between the updated policy (superscript new) and the behavior policy used to collect rollouts.

We then apply the standard PPO clipped surrogate objective with ratio $\rho ,$ together with a value-function loss and an entropy bonus:

$$
{\cal L} = {\cal L} _ {\mathrm{policy}} + c _ {v} {\cal L} _ {\mathrm{value}} - c _ {e} {\cal H}.\tag{13}
$$

Where. $\scriptstyle L _ { \mathrm { p o l i c y } }$ is the PPO clipped surrogate policy loss; $L _ { \mathrm { v a l u e } }$ is the value-function regression loss; H is the policy entropy; and $c _ { v }$ and $c _ { e }$ are the coefficients for the value loss and entropy bonus, respectively.

We estimate advantages with a one-step Monte-Carlo return (the episode terminates after the routed pipeline completes), and use the critic as a baseline. For stability, we average entropy across module decisions (rather than summing), preventing the entropy term from scaling with the number of routed modules.

Optimization and hyperparameters. We use PPO as the default RL optimizer for router training. Unless otherwise specified, we use Adam with learning rate $3 \times 1 0 ^ { - 4 }$ , clip $\epsilon = 0 . 2$ , value-loss coefficient $c _ { v } = 0 . 5 ,$ entropy coefficient $c _ { e } = 0 . 0 1$ , 4 PPO epochs per update, and gradient-norm clipping at 0.5. We train with batch size 32 and up to 600 training steps. The router operates on 768-d embeddings (query/memory/descriptor), consistent with our shared hyperparameter settings.

## A.5. Module Implementation Details

Unified budget-tier interface. We follow the unified budget-tier interface: each module exposes three tiers (LOW/MID/HIGH). Budget tiers only alter the module’s internal compute and inferential strength, enabling modulewise routing without changing the overall pipeline structure. To control for prompt effects across tiers, we standardize prompting by using each module’s HIGH-tier prompt template consistently for LOW/MID/HIGH.

## A.5.1. TIERING STRATEGY: IMPLEMENTATION TIERING

Budgeted tiers with a fixed contract. Implementation tiering realizes LOW/MID/HIGH by increasing the internal compute budget of a module while keeping its input–output contract unchanged. textscLow uses cheap symbolic pipelines (rules, regex, lightweight NLP such as spaCy) for fast and controllable processing; MID upgrades to a compact learned specialist (typically BERT-style encoders (Devlin et al., 2019)) that improves semantic modeling at moderate cost; HIGH further upgrades to LLM-based processing for the strongest open-ended reasoning and cross-context integration, at the highest cost.

Filter Module. The filter module realizes budget tiering through a monotonic upgrade of its internal relevance estimator, moving from inexpensive symbolic signals to semantic representations and finally to LLM-based evaluation. At LOW, it relies on sparse lexical/pattern matching with lightweight heuristic scoring, which is fast and deterministic and thus suitable for aggressive cost control. At MID, it introduces representation-based relevance $( \mathrm { e . g . }$ , embedding- and BERT-style similarity), so that semantic matches beyond exact overlap can be recovered under a moderate compute budget. At HIGH, it further upgrades to LLM-based scoring over candidates, thereby enabling context-sensitive discrimination when relevance depends on implicit references, paraphrases, or multi-hop semantics; importantly, across tiers the module keeps the same output contract (a ranked top-k candidate set), so improvements can be attributed to increased internal compute rather than interface changes.

Entity Module. The entity relation module follows the same budget ladder, but instantiates it for structured relational cue extraction. At LOW, it uses lightweight rules and shallow NLP cues (e.g., regex patterns and spaCy NER/dependency signals) to extract explicit relational traces with high controllability, although coverage is limited when relations are implicit or span multiple chunks. At MID, it replaces heuristics with a compact task-specific extractor—typically BERT-style relation extraction (e.g., REBEL-like triplet generation)—which improves normalization and coverage of subject–relation–object tuples under a moderate budget. At HIGH, it employs an LLM to perform open-domain relation completion and abstraction, so that missing links can be recovered and paraphrased relations can be consolidated into consistent tuples across chunks; nevertheless, the module continues to emit a standardized relation list, ensuring that downstream fusion remains unchanged.

Temporal Module. The temporal relation module is tiered as explicit cue detection → learned temporal extraction → generative temporal inference, aligning budget increases with progressively stronger temporal modeling. At LOW, it identifies explicit time expressions and constructs event–time anchors using lightweight NLP, which is reliable when temporal cues are directly stated. At MID, it adopts a compact learned extractor (e.g., BERT-style) to select temporally relevant relations and normalize them into a consistent form. At HIGH, it upgrades to LLM-based temporal reasoning, enabling implicit ordering, cross-chunk alignment, and global consistency checking when the timeline must be inferred rather than read off; across all tiers, the output contract is preserved as a standardized set of temporal facts/anchors.

Topic Module. The topic module implements budget tiering by progressively strengthening discourse-level abstraction from cheap lexical cues to learned representations and finally LLM-based topic reasoning. At LOW, it extracts controllable topical signals from inexpensive lexical/statistical cues (e.g., keywords, TF-IDF-like patterns, and simple transition markers), providing a low-cost but coarse description of topical content and shifts. At MID, it incorporates compact learned representations (e.g., BERT-style encoders and lightweight segment/topic modeling optionally assisted by NLP structure), which yields more stable topical units and more reliable transition detection under moderate compute. At HIGH, it uses an LLM to produce higher-level topic relations and evolution narratives, improving abstraction and interpretability for long or heterogeneous contexts; critically, each tier still outputs the same standardized topic-cue list so that downstream summarization can consume it uniformly.

Summary Module. The summary module realizes budget tiering by varying the depth of evidence fusion while keeping the final memory format unchanged. At LOW, it produces a deterministic evidence digest (e.g., concise aggregation/concatenation of retrieved memories and cues), minimizing compute and distortion. At MID, it outputs a structured synthesis that organizes key evidence, entities, temporal anchors, and topic cues into a parseable template, thereby improving usability and reducing brittleness without invoking expensive generative reasoning. At HIGH, it upgrades to LLM-based integrative summarization, where the model fuses multi-source cues, resolves conflicts, and generates an explanatory final memory representation that better supports complex queries; across tiers, the summary remains contract-compatible, so tier effects reflect the allocated compute budget rather than changes in downstream expectations.

## A.5.2. TIERING STRATEGY: INFERENCE BEHAVIOUR

Budgeted inference via behaviourally tiered reasoning. We realize reasoning tiering by allocating different compute budgets to a module through progressively stronger inference behaviours, while keeping the module interface fixed. Specifically, LOW executes direct inference; MID executes CoT-style inference; and HIGH executes multi-step/reflection style inference that emphasizes iterative refinement and global consistency. Across tiers, each module consumes the same conditional inputs (the query and candidate memories or intermediate cues) and produces the same standardized artifact (e.g., a ranked subset or a cue list); therefore, tier differences reflect changes in internal reasoning depth and token footprint rather than changes in pipeline structure.

Filter Module. Across tiers, the filter module ranks retrieved chunks by relevance and returns the top-k. LOW performs direct scoring to maximize efficiency and determinism; MID adopts CoT-style scoring to improve semantic calibration beyond surface overlap; and HIGH adopts multi-step/reflection-style scoring to better resolve cases where relevance depends on implicit constraints or cross-memory interactions.

Entity Module. The entity module outputs the same relation list format across tiers; tiers only affect relation extraction strength. LOW extracts relations via direct inference and thus prioritizes precision on explicitly stated facts; MID uses CoT-style inference to improve coverage and normalization of relation tuples; and HIGH uses multi-step/reflection-style inference to consolidate paraphrases, reconcile competing candidates, and enforce relation consistency across memories.

Temporal Module. The temporal module always outputs the same set of temporal facts/anchors; tiers only change how well it infers and normalizes them. LOW identifies explicit anchors via direct inference; MID uses CoT-style inference to select and normalize query-relevant temporal constraints; and HIGH uses multi-step/reflection-style inference to improve cross-chunk alignment, infer implicit ordering, and promote global timeline coherence.

Topic Module. Across tiers, the topic module preserves the topic-cue list format, while producing progressively higher-level topic abstractions.LOW produces coarse topical cues via direct inference; MID uses CoT-style inference to yield more stable topic relations and transitions; and HIGH uses multi-step/reflection-style inference to improve abstraction quality and maintain global coherence over long and heterogeneous contexts.

Summary Module. Across tiers, the summary module preserves the final memory interface, while improving evidence aggregation and fusion. LOW performs direct synthesis with minimal inference; MID performs CoT-style synthesis that better organizes entity/temporal/topic cues into a coherent structure; and HIGH performs multi-step/reflection-style synthesis to integrate multi-source evidence, reduce inconsistencies, and improve overall faithfulness under complex queries.

## A.5.3. TIERING STRATEGY: MODULE’S MODEL CAPACITY

For capacity tiering, we operationalize the LOW/MID/HIGH budgets by swapping the backbone LLM used inside the same module, while keeping the module interface and inference behavior fixed. To control for prompt effects across tiers, we further standardize the prompting by using the same HIGH-tier prompt template for each module at all budget levels. In our implementation, tiers correspond to increasing model capacities drawn from widely used open-weight families: LOW instantiates modules with a small model (e.g., Llama-3.2-3B-Instruct and qwen/qwen2.5-7b-instruct), MID uses a medium model (e.g., Llama-3.1-8B-Instruct and qwen/qwq-32b), and HIGH uses a large model (e.g., Llama-3.3-70B-Instruct and qwen3-next-80b-a3b-instruct).

Filter Module. The filter module preserves an identical relevance scoring and selection procedure across tiers, and varies only the capacity of the scoring backbone. Given the query and a set of candidate memories, it assigns relevance scores and returns a ranked top-k subset for downstream extraction. Under LOW/MID/HIGH, this scoring is executed by increasingly larger backbones, which improves semantic calibration and robustness under the same top-k contract.

Entity Module. The entity module keeps the same extraction objective and output format across tiers, producing a standardized list of entity-centric relations from the filtered evidence. Capacity tiering affects only the model used to instantiate the extractor: larger backbones better recover implicit relations, while the emitted relation list remains interfacecompatible with downstream fusion.

Temporal Module. The temporal module follows a fixed temporal extraction procedure for all tiers and outputs a standardized set of temporal facts/anchors. Capacity tiering changes only the underlying backbone used to infer and normalize temporally relevant constraints from the filtered memories, trading temporal fidelity and consistency against runtime cost without modifying the module contract.

Topic Module. The topic module maintains a fixed topic-relation extraction function and emits a standardized topic-cue list across all tiers. By varying only the backbone capacity, larger models can induce more stable topical structure and discourse transitions from the same evidence, while the interface and downstream consumption remain unchanged.

Summary Module. The summary module aggregates the upstream module outputs into a final compact memory representation under an identical summarization interface across tiers. Capacity tiering instantiates the summarizer with increasingly larger backbones, improving synthesis robustness and conflict handling under complex evidence, while keeping the final memory format and downstream expectations fixed.

## B. More Experimental Results

For LoCoMo (Maharana et al., 2024), we report the per-category performance in terms of F1-score, Judge score, and Cost. The results are computed separately for each category defined in the dataset, providing a fine-grained analysis of model performance across different long-context conversational scenarios. Following prior practice, we exclude Category 5 (adversarial) from our evaluation. To facilitate a clear comparison across model families, the results are reported in two separate tables, corresponding to LLaMA-based models and Qwen-based models, respectively. The detailed category-wise results on LoCoMo are summarized in Tables 7 and 8.

For LongMemEval (Wu et al., 2024), we present the category-level evaluation results, including F1-score, Judge score, and Cost. Each category is evaluated independently to reflect the model’s ability to retain, retrieve, and reason over long-term contextual information under different memory-intensive settings. The results are organized into two separate tables for LLaMA-based and Qwen-based models, respectively, enabling a direct comparison between the two model families. The complete per-category results for LongMemEval are reported in Tables 9 and 10.

For HotpotQA (Yang et al., 2018), we provide the per-category performance measured by F1-score, Judge score, and Cost. The results are organized according to the predefined categories of the dataset, enabling a detailed examination of model behavior across different multi-hop reasoning types. For clarity, we report the results of LLaMA-based models and Qwen-based models in separate tables. The full category-wise results on HotpotQA are shown in Tables 11 and 12.

## C. Prompts

## C.1. Answer Prompt for the Locomo Dataset

Answer Prompt for the Locomo Dataset

```txt
Answer Prompt for the Locomo Dataset
Based on the above context, write an answer in the form of a short phrase for the following question. Answer with exact words from the context whenever possible.
Question: {} Short answer:
```

Table 7. LoCoMo (LLaMA-based models). Per-category results in terms of F1-score / Judge score (%) and Cost (\$).

<table><tr><td>Method</td><td>Single-hop (F1/J)</td><td>Multi-hop (F1/J)</td><td>Temporal (F1/J)</td><td>Open-domain (F1/J)</td><td>Avg. (F1/J)</td><td>Cost ($)</td></tr><tr><td colspan="7">Baselines</td></tr><tr><td>MemoryBank</td><td>31.45/38.44</td><td>19.82/28.26</td><td>5.30/9.23</td><td>12.52/20.00</td><td>22.27/28.98</td><td>0.73</td></tr><tr><td>ReadAgent</td><td>28.67/36.56</td><td>25.65/42.75</td><td>5.55/4.62</td><td>17.06/32.50</td><td>22.48/31.05</td><td>0.57</td></tr><tr><td>MemoryOS</td><td>33.77/41.88</td><td>34.91/34.06</td><td>20.49/16.15</td><td>23.50/37.50</td><td>30.62/34.55</td><td>1.97</td></tr><tr><td>A-MEM</td><td>33.69/41.56</td><td>27.60/42.03</td><td>11.18/6.15</td><td>13.92/20.00</td><td>26.43/32.96</td><td>2.88</td></tr><tr><td>Mem0</td><td>13.61/34.06</td><td>12.22/32.61</td><td>2.79/1.54</td><td>13.22/52.50</td><td>11.04/28.18</td><td>2.89</td></tr><tr><td>LangMem</td><td>25.90/29.68</td><td>28.22/36.23</td><td>6.14/6.15</td><td>25.67/25.00</td><td>22.31/25.96</td><td>0.48</td></tr><tr><td>LightMem</td><td>39.13/41.90</td><td>33.01/35.25</td><td>37.94/42.27</td><td>40.83/47.17</td><td>33.88/40.76</td><td>1.50</td></tr><tr><td colspan="7">BudgetMem-IMP (COE)</td></tr><tr><td>COE=0</td><td>43.76/57.81</td><td>34.01/42.75</td><td>36.88/38.46</td><td>21.09/55.00</td><td>38.75/50.32</td><td>1.80</td></tr><tr><td>0.05</td><td>43.61/55.94</td><td>32.98/43.48</td><td>37.93/40.77</td><td>23.13/55.00</td><td>38.80/50.00</td><td>1.75</td></tr><tr><td>0.1</td><td>46.55/59.38</td><td>34.37/44.93</td><td>44.57/43.08</td><td>26.81/55.00</td><td>42.21/52.55</td><td>1.26</td></tr><tr><td>0.3</td><td>23.72/31.25</td><td>23.99/32.61</td><td>14.72/12.31</td><td>10.48/30.00</td><td>21.07/27.55</td><td>0.45</td></tr><tr><td>0.5</td><td>25.19/31.56</td><td>25.47/36.23</td><td>16.64/13.85</td><td>9.52/27.50</td><td>22.48/28.66</td><td>0.48</td></tr><tr><td>0.7</td><td>28.76/36.25</td><td>26.51/37.68</td><td>18.09/14.62</td><td>9.37/32.50</td><td>24.82/31.85</td><td>0.48</td></tr><tr><td>0.9</td><td>25.77/32.81</td><td>24.73/36.23</td><td>22.27/19.23</td><td>19.05/37.50</td><td>24.39/31.05</td><td>0.48</td></tr><tr><td colspan="7">BudgetMem-REA (COE)</td></tr><tr><td>COE=0</td><td>44.95/57.19</td><td>30.32/47.10</td><td>44.48/44.62</td><td>33.77/55.00</td><td>40.92/52.23</td><td>2.90</td></tr><tr><td>0.05</td><td>47.55/61.88</td><td>32.83/49.28</td><td>37.07/39.23</td><td>32.16/60.00</td><td>41.16/54.30</td><td>2.65</td></tr><tr><td>0.1</td><td>46.44/60.00</td><td>30.65/43.48</td><td>44.36/44.62</td><td>37.28/65.00</td><td>41.95/53.50</td><td>2.72</td></tr><tr><td>0.3</td><td>42.34/57.19</td><td>30.16/42.03</td><td>40.64/40.00</td><td>25.15/50.00</td><td>38.22/49.84</td><td>2.33</td></tr><tr><td>0.5</td><td>41.61/57.50</td><td>24.97/47.10</td><td>40.65/43.08</td><td>22.02/50.00</td><td>36.51/51.75</td><td>2.34</td></tr><tr><td>0.7</td><td>40.64/51.88</td><td>32.51/47.10</td><td>41.72/49.23</td><td>24.19/47.50</td><td>38.03/50.00</td><td>2.33</td></tr><tr><td>0.9</td><td>40.55/53.12</td><td>31.82/44.20</td><td>35.03/39.23</td><td>21.46/47.50</td><td>36.27/47.93</td><td>2.32</td></tr><tr><td colspan="7">BudgetMem-CAP (COE)</td></tr><tr><td>COE=0</td><td>47.55/60.62</td><td>34.15/50.72</td><td>45.19/43.08</td><td>30.76/57.50</td><td>43.05/54.62</td><td>2.40</td></tr><tr><td>0.05</td><td>45.73/59.06</td><td>32.20/45.65</td><td>44.32/46.15</td><td>37.64/67.50</td><td>41.95/53.98</td><td>2.48</td></tr><tr><td>0.1</td><td>45.76/64.06</td><td>33.26/52.17</td><td>44.93/43.85</td><td>39.01/70.00</td><td>42.41/57.64</td><td>2.48</td></tr><tr><td>0.3</td><td>32.35/60.31</td><td>40.53/46.38</td><td>34.46/38.46</td><td>45.32/60.00</td><td>40.79/52.71</td><td>2.00</td></tr><tr><td>0.5</td><td>40.52/46.88</td><td>27.53/39.86</td><td>30.63/24.62</td><td>22.25/47.50</td><td>34.45/40.76</td><td>0.58</td></tr><tr><td>0.7</td><td>29.73/39.37</td><td>24.32/30.43</td><td>28.80/13.85</td><td>22.80/50.00</td><td>27.91/32.80</td><td>0.28</td></tr><tr><td>0.9</td><td>26.78/34.38</td><td>21.44/28.99</td><td>25.11/12.31</td><td>18.87/47.50</td><td>24.76/29.46</td><td>0.28</td></tr></table>

## C.2. Answer Prompt for the HotpotQA Dataset

```txt
Answer Prompt for the HotpotQA Dataset
Based on the following context, answer the question. The question may require → reasoning across multiple pieces of information.
{context}
Question: {question}
Instructions:
- Read the context carefully and identify relevant information
- If the answer can be found in the context, provide a short, precise answer
- Output your answer within <answer></answer> tags
<answer>your answer here</answer>
```

Table 8. LoCoMo (Qwen-based models). Per-category results (F1/Judge, %) and cost (\$).

<table><tr><td>Method</td><td>Single-hop (F1/J)</td><td>Multi-hop (F1/J)</td><td>Temporal (F1/J)</td><td>Open-domain (F1/J)</td><td>Avg. (F1/J)</td><td>Cost ($)</td></tr><tr><td colspan="7">Baselines</td></tr><tr><td>MemoryBank</td><td>30.50/44.37</td><td>22.80/36.23</td><td>6.44/6.15</td><td>25.88/45.00</td><td>23.53/34.71</td><td>0.25</td></tr><tr><td>MemoryOS</td><td>42.05/45.65</td><td>26.59/15.38</td><td>42.98/60.00</td><td>35.23/42.81</td><td>35.43/38.85</td><td>0.75</td></tr><tr><td>ReadAgent</td><td>29.04/36.88</td><td>23.71/40.58</td><td>3.93/3.85</td><td>25.56/45.00</td><td>22.45/31.37</td><td>0.24</td></tr><tr><td>A-MEM</td><td>32.02/45.31</td><td>26.66/46.38</td><td>17.81/9.23</td><td>28.12/52.50</td><td>27.65/38.54</td><td>2.88</td></tr><tr><td>LangMem</td><td>24.49/27.18</td><td>24.55/30.43</td><td>4.99/6.15</td><td>31.21/25.00</td><td>20.89/23.40</td><td>0.14</td></tr><tr><td>Mem0</td><td>11.52/28.77</td><td>15.25/31.08</td><td>3.54/3.03</td><td>12.19/46.15</td><td>10.77/25.32</td><td>1.15</td></tr><tr><td>LightMem</td><td>39.45/52.81</td><td>23.08/38.41</td><td>23.93/23.08</td><td>27.77/42.50</td><td>32.85/42.83</td><td>0.70</td></tr><tr><td colspan="7">BudgetMem-IMP (COE)</td></tr><tr><td>COE=0</td><td>46.52/62.90</td><td>28.91/46.09</td><td>38.39/40.98</td><td>30.63/55.88</td><td>40.14/54.38</td><td>0.80</td></tr><tr><td>0.05</td><td>45.58/59.29</td><td>30.12/43.94</td><td>44.09/45.24</td><td>24.22/52.63</td><td>40.58/52.63</td><td>0.52</td></tr><tr><td>0.1</td><td>46.92/61.08</td><td>31.00/44.78</td><td>43.87/39.68</td><td>31.40/63.89</td><td>41.89/53.27</td><td>0.46</td></tr><tr><td>0.3</td><td>30.09/35.94</td><td>26.52/36.23</td><td>21.25/16.15</td><td>25.04/55.00</td><td>27.15/33.12</td><td>0.07</td></tr><tr><td>0.5</td><td>27.79/34.06</td><td>25.12/34.06</td><td>21.37/13.08</td><td>23.74/55.00</td><td>25.62/31.05</td><td>0.10</td></tr><tr><td>0.7</td><td>25.98/32.81</td><td>26.14/35.51</td><td>26.23/19.23</td><td>25.17/52.50</td><td>26.01/31.85</td><td>0.09</td></tr><tr><td>0.9</td><td>26.05/32.19</td><td>25.48/32.61</td><td>22.62/16.92</td><td>24.87/55.00</td><td>25.14/30.57</td><td>0.09</td></tr><tr><td colspan="7">BudgetMem-REA (COE)</td></tr><tr><td>COE=0</td><td>45.47/63.44</td><td>32.41/45.65</td><td>37.57/34.62</td><td>33.31/60.00</td><td>40.19/53.34</td><td>1.11</td></tr><tr><td>0.05</td><td>44.49/60.94</td><td>34.63/50.72</td><td>40.52/36.92</td><td>30.39/55.00</td><td>41.00/53.34</td><td>0.62</td></tr><tr><td>0.1</td><td>45.17/18.24</td><td>33.14/6.07</td><td>40.63/11.93</td><td>28.46/5.67</td><td>40.52/55.25</td><td>0.61</td></tr><tr><td>0.3</td><td>44.20/62.81</td><td>33.05/46.38</td><td>41.70/38.46</td><td>33.41/60.00</td><td>40.55/53.98</td><td>0.61</td></tr><tr><td>0.5</td><td>43.78/63.44</td><td>34.60/47.83</td><td>46.00/44.62</td><td>26.94/60.00</td><td>41.15/55.89</td><td>0.61</td></tr><tr><td>0.7</td><td>44.54/64.06</td><td>32.25/45.65</td><td>43.29/41.54</td><td>28.80/47.50</td><td>40.58/54.30</td><td>0.61</td></tr><tr><td>0.9</td><td>46.47/63.44</td><td>37.43/50.00</td><td>38.96/40.00</td><td>26.84/55.00</td><td>41.68/55.10</td><td>0.62</td></tr><tr><td colspan="7">BudgetMem-CAP (COE)</td></tr><tr><td>COE=0</td><td>46.18/63.12</td><td>33.14/46.38</td><td>40.37/34.62</td><td>32.19/57.50</td><td>41.22/53.18</td><td>0.61</td></tr><tr><td>0.05</td><td>44.82/62.50</td><td>35.96/47.10</td><td>42.45/39.23</td><td>28.65/55.00</td><td>41.35/53.82</td><td>0.61</td></tr><tr><td>0.1</td><td>45.64/66.25</td><td>32.73/44.20</td><td>43.34/40.77</td><td>29.54/60.00</td><td>41.30/55.73</td><td>0.61</td></tr><tr><td>0.3</td><td>46.15/64.38</td><td>32.92/45.65</td><td>43.50/44.62</td><td>29.97/55.00</td><td>41.66/55.57</td><td>0.61</td></tr><tr><td>0.5</td><td>45.88/61.25</td><td>34.27/45.65</td><td>40.92/37.69</td><td>28.81/50.00</td><td>41.21/52.23</td><td>0.56</td></tr><tr><td>0.7</td><td>44.79/65.00</td><td>36.50/46.38</td><td>42.38/39.23</td><td>32.66/57.50</td><td>41.65/55.10</td><td>0.56</td></tr><tr><td>0.9</td><td>45.21/62.19</td><td>31.86/43.48</td><td>40.73/35.38</td><td>34.88/57.50</td><td>40.69/52.23</td><td>0.55</td></tr></table>

## C.3. Answer Prompt for the LongMemEval Dataset

```txt
Answer Prompt for the LongMemEval Dataset
I will give you several history chats between you and a user.
Please answer the question based on the relevant chat history.
History Chats: {}
Current Date: {}
Question: {}
Short Answer:
```

Table 9. LongMemEval (LLaMA-based models). Per-category results (F1/Judge, %) and cost (\$).

<table><tr><td>Method</td><td>SS-User(F1/J)</td><td>Multi-Session(F1/J)</td><td>SS-Pref(F1/J)</td><td>Temporal(F1/J)</td><td>Know.-Update(F1/J)</td><td>SS-Assist.(F1/J)</td><td>Avg.(F1/J)</td><td>Cost($)</td></tr><tr><td colspan="9">Baselines</td></tr><tr><td>MemoryBank</td><td>22.64/17.86</td><td>35.87/42.86</td><td>76.33/79.17</td><td>11.10/16.67</td><td>8.11/19.23</td><td>24.75/43.33</td><td>26.74/32.67</td><td>3.94</td></tr><tr><td>ReadAgent</td><td>16.91/12.50</td><td>60.71/67.86</td><td>14.52/8.33</td><td>22.35/33.33</td><td>2.77/15.38</td><td>26.14/53.33</td><td>20.75/27.72</td><td>13.68</td></tr><tr><td>MemoryOS</td><td>13.03/24.14</td><td>22.88/75.00</td><td>16.83/42.86</td><td>15.71/33.33</td><td>2.11/6.52</td><td>15.77/46.43</td><td>12.97/33.50</td><td>38.83</td></tr><tr><td>A-MEM</td><td>22.05/17.86</td><td>67.86/64.29</td><td>76.89/83.33</td><td>14.60/8.33</td><td>12.44/15.38</td><td>23.93/26.67</td><td>21.74/33.17</td><td>80.02</td></tr><tr><td>Mem0</td><td>22.31/25.00</td><td>73.48/82.14</td><td>19.47/41.67</td><td>19.89/41.67</td><td>4.78/23.08</td><td>44.46/70.00</td><td>27.70/42.08</td><td>13.57</td></tr><tr><td>LangMem</td><td>15.92/10.34</td><td>18.75/35.71</td><td>13.76/25.00</td><td>13.96/25.00</td><td>3.05/8.70</td><td>9.23/14.29</td><td>12.00/17.00</td><td>16.60</td></tr><tr><td>LightMem</td><td>74.31/82.14</td><td>8.10/50.00</td><td>23.12/58.33</td><td>19.79/28.57</td><td>36.99/70.00</td><td>16.88/20.83</td><td>26.74/48.51</td><td>5.28</td></tr><tr><td colspan="9">BudgetMem-IMP (COE)</td></tr><tr><td>COE=0</td><td>41.52/55.17</td><td>67.40/71.43</td><td>38.26/89.29</td><td>17.99/50.00</td><td>28.98/41.30</td><td>20.67/35.71</td><td>37.47/56.00</td><td>0.71</td></tr><tr><td>0.05</td><td>22.23/41.38</td><td>59.74/75.00</td><td>25.04/42.86</td><td>23.49/66.67</td><td>6.00/8.70</td><td>19.44/42.86</td><td>23.83/40.50</td><td>0.54</td></tr><tr><td>0.1</td><td>20.80/43.10</td><td>64.14/67.86</td><td>21.98/42.86</td><td>22.41/66.67</td><td>5.35/8.70</td><td>14.26/39.29</td><td>22.66/39.50</td><td>0.58</td></tr><tr><td>0.3</td><td>25.07/37.93</td><td>61.35/75.00</td><td>25.23/42.86</td><td>23.38/58.33</td><td>5.28/10.87</td><td>21.21/46.43</td><td>24.98/40.00</td><td>0.58</td></tr><tr><td>0.5</td><td>18.35/46.55</td><td>64.11/71.43</td><td>25.03/42.86</td><td>20.59/50.00</td><td>5.31/8.70</td><td>21.19/50.00</td><td>23.22/41.50</td><td>0.58</td></tr><tr><td>0.7</td><td>17.78/43.10</td><td>59.95/67.86</td><td>24.45/42.86</td><td>22.95/58.83</td><td>6.03/8.70</td><td>19.53/53.57</td><td>22.47/41.00</td><td>0.58</td></tr><tr><td>0.9</td><td>23.29/39.66</td><td>58.05/67.86</td><td>25.87/42.86</td><td>24.92/58.33</td><td>5.98/8.70</td><td>18.99/46.43</td><td>24.03/39.00</td><td>0.58</td></tr><tr><td colspan="9">BudgetMem-REA (COE)</td></tr><tr><td>COE=0</td><td>40.51/53.45</td><td>73.21/82.14</td><td>45.28/89.29</td><td>22.77/50.00</td><td>31.39/36.96</td><td>25.75/50.00</td><td>40.53/58.00</td><td>0.67</td></tr><tr><td>0.05</td><td>38.49/44.83</td><td>77.11/82.14</td><td>40.46/92.86</td><td>24.45/58.33</td><td>35.54/41.30</td><td>28.79/42.86</td><td>41.29/56.50</td><td>0.66</td></tr><tr><td>0.1</td><td>42.38/48.28</td><td>76.79/82.14</td><td>44.55/89.29</td><td>20.55/41.67</td><td>23.65/36.96</td><td>17.10/42.86</td><td>38.34/55.00</td><td>0.62</td></tr><tr><td>0.3</td><td>34.90/51.72</td><td>77.11/85.71</td><td>30.37/75.00</td><td>17.52/25.00</td><td>25.87/39.13</td><td>24.75/46.43</td><td>35.63/54.50</td><td>0.67</td></tr><tr><td>0.5</td><td>35.84/46.55</td><td>77.11/85.71</td><td>42.88/89.29</td><td>18.81/41.67</td><td>32.30/30.43</td><td>30.46/42.86</td><td>40.01/53.50</td><td>0.68</td></tr><tr><td>0.7</td><td>36.48/48.28</td><td>77.98/82.14</td><td>40.64/89.29</td><td>20.70/50.00</td><td>32.91/39.13</td><td>26.24/39.29</td><td>39.67/55.50</td><td>0.68</td></tr><tr><td>0.9</td><td>33.66/44.83</td><td>76.79/85.71</td><td>34.55/92.86</td><td>17.94/33.33</td><td>20.66/32.61</td><td>27.95/46.43</td><td>35.09/54.00</td><td>0.61</td></tr><tr><td colspan="9">BudgetMem-CAP (COE)</td></tr><tr><td>COE=0</td><td>36.78/50.00</td><td>75.60/82.14</td><td>39.73/92.86</td><td>19.46/58.33</td><td>34.38/43.48</td><td>31.08/57.14</td><td>40.24/60.50</td><td>0.80</td></tr><tr><td>0.05</td><td>36.19/53.45</td><td>72.01/82.14</td><td>36.80/82.14</td><td>21.65/33.33</td><td>30.71/47.83</td><td>29.31/39.29</td><td>38.19/57.00</td><td>0.63</td></tr><tr><td>0.1</td><td>35.16/41.38</td><td>69.64/78.57</td><td>42.49/89.29</td><td>19.56/50.00</td><td>24.54/30.43</td><td>7.84/21.43</td><td>33.81/48.50</td><td>0.13</td></tr><tr><td>0.3</td><td>39.59/53.45</td><td>80.36/85.71</td><td>39.59/89.29</td><td>18.44/16.67</td><td>32.31/41.30</td><td>38.80/46.43</td><td>42.25/57.00</td><td>0.10</td></tr><tr><td>0.5</td><td>29.28/34.48</td><td>60.97/67.86</td><td>29.14/67.86</td><td>17.58/33.33</td><td>14.07/17.39</td><td>11.36/25.00</td><td>26.98/38.50</td><td>0.10</td></tr><tr><td>0.7</td><td>25.30/31.03</td><td>59.88/67.86</td><td>36.48/71.43</td><td>18.28/41.67</td><td>14.67/21.74</td><td>10.62/17.86</td><td>26.79/38.50</td><td>0.10</td></tr><tr><td>0.9</td><td>33.77/34.48</td><td>60.97/60.71</td><td>23.56/53.57</td><td>18.72/33.33</td><td>14.98/17.39</td><td>17.29/32.14</td><td>28.62/36.50</td><td>0.10</td></tr></table>

Table 10. LongMemEval (Qwen-based models). Per-category results (F1/Judge, %) and cost (\$).

<table><tr><td>Method</td><td>SS-User(F1/J)</td><td>Multi-Session(F1/J)</td><td>SS-Pref(F1/J)</td><td>Temporal(F1/J)</td><td>Know.-Update(F1/J)</td><td>SS-Assist.(F1/J)</td><td>Avg.(F1/J)</td><td>Cost($)</td></tr><tr><td colspan="9">Baselines</td></tr><tr><td>MemoryBank</td><td>10.41/12.50</td><td>5.08/14.29</td><td>15.39/33.33</td><td>14.54/75.00</td><td>9.36/23.08</td><td>12.58/56.67</td><td>10.56/28.22</td><td>3.45</td></tr><tr><td>MemoryOS</td><td>13.45/27.59</td><td>25.24/75.00</td><td>17.59/42.86</td><td>13.47/25.00</td><td>2.57/4.35</td><td>14.64/42.86</td><td>13.35/33.00</td><td>15.84</td></tr><tr><td>ReadAgent</td><td>13.65/14.29</td><td>41.39/64.29</td><td>8.83/8.33</td><td>11.93/58.33</td><td>2.75/15.38</td><td>12.49/46.67</td><td>27.72/20.75</td><td>4.97</td></tr><tr><td>A-MEM</td><td>14.66/7.14</td><td>46.81/53.57</td><td>65.14/79.17</td><td>15.18/16.67</td><td>3.60/19.23</td><td>13.62/33.33</td><td>10.82/31.19</td><td>21.00</td></tr><tr><td>LangMem</td><td>16.68/10.34</td><td>10.43/25.00</td><td>13.58/28.57</td><td>13.64/33.33</td><td>4.14/0.00</td><td>7.44/10.71</td><td>11.01/14.00</td><td>3.99</td></tr><tr><td>Mem0</td><td>17.93/14.29</td><td>78.84/85.71</td><td>21.06/45.83</td><td>20.66/41.67</td><td>4.95/18.31</td><td>32.34/53.33</td><td>25.71/36.14</td><td>4.96</td></tr><tr><td>LightMem</td><td>65.70/85.71</td><td>17.84/50.00</td><td>13.81/66.66</td><td>18.49/12.50</td><td>36.26/80.00</td><td>29.16/22.50</td><td>27.70/47.52</td><td>3.39</td></tr><tr><td colspan="9">BudgetMem-IMP (COE)</td></tr><tr><td>COE=0</td><td>32.47/32.76</td><td>43.92/85.71</td><td>42.07/92.86</td><td>17.08/66.67</td><td>11.49/26.09</td><td>29.01/53.57</td><td>29.18/52.00</td><td>0.30</td></tr><tr><td>0.05</td><td>29.02/44.83</td><td>53.92/85.71</td><td>31.27/92.86</td><td>20.27/50.00</td><td>21.50/34.78</td><td>21.62/46.43</td><td>29.53/55.50</td><td>0.41</td></tr><tr><td>0.1</td><td>12.73/37.93</td><td>33.08/85.71</td><td>23.06/60.71</td><td>15.20/66.67</td><td>6.74/17.39</td><td>6.32/46.43</td><td>14.90/46.00</td><td>0.13</td></tr><tr><td>0.3</td><td>12.54/49.29</td><td>25.26/75.00</td><td>9.20/57.14</td><td>15.64/58.33</td><td>2.20/8.70</td><td>13.45/42.86</td><td>11.41/44.00</td><td>0.15</td></tr><tr><td>0.5</td><td>12.16/43.10</td><td>24.85/78.57</td><td>11.79/46.43</td><td>13.42/50.00</td><td>2.19/10.87</td><td>13.40/46.43</td><td>11.84/42.00</td><td>0.15</td></tr><tr><td>0.7</td><td>11.07/39.66</td><td>22.57/75.00</td><td>8.40/53.57</td><td>15.33/75.00</td><td>2.27/8.70</td><td>13.76/42.86</td><td>10.91/42.00</td><td>0.15</td></tr><tr><td>0.9</td><td>11.39/44.83</td><td>22.44/78.57</td><td>12.63/64.29</td><td>14.38/58.33</td><td>2.15/8.70</td><td>14.02/42.86</td><td>11.39/44.50</td><td>0.15</td></tr><tr><td colspan="9">BudgetMem-REA (COE)</td></tr><tr><td>COE=0</td><td>40.99/48.28</td><td>63.24/85.71</td><td>38.56/89.29</td><td>17.38/66.67</td><td>20.89/43.48</td><td>27.56/46.43</td><td>35.84/59.00</td><td>0.26</td></tr><tr><td>0.05</td><td>40.67/41.38</td><td>49.64/85.71</td><td>43.22/82.14</td><td>16.30/66.67</td><td>13.64/39.13</td><td>26.16/42.86</td><td>32.57/54.50</td><td>0.17</td></tr><tr><td>0.1</td><td>35.64/34.48</td><td>49.31/85.71</td><td>37.05/75.00</td><td>16.03/58.33</td><td>20.87/47.83</td><td>31.23/50.00</td><td>32.56/54.00</td><td>0.17</td></tr><tr><td>0.3</td><td>37.32/37.93</td><td>47.10/85.71</td><td>43.43/85.71</td><td>16.77/66.67</td><td>14.92/39.13</td><td>26.22/53.57</td><td>31.60/55.50</td><td>0.17</td></tr><tr><td>0.5</td><td>38.58/41.38</td><td>57.88/82.14</td><td>47.13/85.71</td><td>16.96/66.67</td><td>16.52/43.48</td><td>35.06/60.71</td><td>35.62/58.00</td><td>0.17</td></tr><tr><td>0.7</td><td>33.56/37.93</td><td>53.60/85.71</td><td>38.49/89.29</td><td>16.60/41.67</td><td>21.91/47.83</td><td>24.12/46.43</td><td>32.04/55.50</td><td>0.17</td></tr><tr><td>0.9</td><td>40.91/44.83</td><td>54.31/85.71</td><td>34.74/85.71</td><td>15.68/66.67</td><td>24.34/43.48</td><td>26.05/50.00</td><td>34.52/58.00</td><td>0.17</td></tr><tr><td colspan="9">BudgetMem-CAP (COE)</td></tr><tr><td>COE=0</td><td>30.47/34.48</td><td>49.77/85.71</td><td>43.91/92.86</td><td>16.55/58.33</td><td>16.55/47.83</td><td>22.86/46.43</td><td>32.01/56.00</td><td>0.17</td></tr><tr><td>0.05</td><td>38.31/41.38</td><td>58.60/85.71</td><td>40.21/82.14</td><td>17.89/66.67</td><td>20.49/47.83</td><td>26.98/46.43</td><td>34.51/57.00</td><td>0.17</td></tr><tr><td>0.1</td><td>31.56/34.48</td><td>48.16/85.71</td><td>44.08/92.86</td><td>16.16/66.67</td><td>23.01/47.83</td><td>27.61/53.57</td><td>32.19/57.50</td><td>0.17</td></tr><tr><td>0.3</td><td>36.57/41.38</td><td>54.31/85.71</td><td>46.93/85.71</td><td>17.38/66.67</td><td>17.30/43.48</td><td>27.76/46.43</td><td>33.69/56.50</td><td>0.17</td></tr><tr><td>0.5</td><td>29.30/29.31</td><td>51.08/92.86</td><td>43.26/100.00</td><td>14.58/33.33</td><td>12.96/28.26</td><td>16.15/46.43</td><td>27.82/50.50</td><td>0.22</td></tr><tr><td>0.7</td><td>34.46/36.21</td><td>49.14/85.71</td><td>42.23/92.86</td><td>12.89/50.00</td><td>14.38/32.61</td><td>11.06/42.86</td><td>28.42/52.00</td><td>0.17</td></tr><tr><td>0.9</td><td>33.79/34.48</td><td>56.25/89.29</td><td>44.92/92.86</td><td>13.38/50.00</td><td>16.89/32.61</td><td>14.54/46.43</td><td>30.68/52.50</td><td>0.22</td></tr></table>

Table 11. HotpotQA (LLaMA-based models). Overall results (F1/Judge, %) and cost (\$).

<table><tr><td>Method</td><td>Overall (F1/J)</td><td>Cost ($)</td></tr><tr><td colspan="3">Baselines</td></tr><tr><td>MemoryBank</td><td>22.25/23.75</td><td>7.75</td></tr><tr><td>ReadAgent</td><td>15.33/30.08</td><td>4.19</td></tr><tr><td>MemoryOS</td><td>34.50/43.36</td><td>13.32</td></tr><tr><td>A-MEM</td><td>43.25/54.69</td><td>26.74</td></tr><tr><td>Mem0</td><td>28.03/36.72</td><td>4.30</td></tr><tr><td>LangMem</td><td>22.78/22.66</td><td>10.95</td></tr><tr><td>LightMem</td><td>45.73/58.37</td><td>10.10</td></tr><tr><td colspan="3">BudgetMem-IMP (COE)</td></tr><tr><td>COE=0</td><td>49.31/65.77</td><td>1.35</td></tr><tr><td>0.05</td><td>51.40/63.28</td><td>1.23</td></tr><tr><td>0.1</td><td>48.49/60.94</td><td>1.15</td></tr><tr><td>0.3</td><td>40.95/45.70</td><td>1.14</td></tr><tr><td>0.5</td><td>37.40/44.14</td><td>1.37</td></tr><tr><td>0.7</td><td>37.52/43.36</td><td>1.37</td></tr><tr><td>0.9</td><td>39.01/44.53</td><td>1.37</td></tr><tr><td colspan="3">BudgetMem-REA (COE)</td></tr><tr><td>COE=0</td><td>51.12/61.93</td><td>0.99</td></tr><tr><td>0.05</td><td>51.23/63.55</td><td>0.95</td></tr><tr><td>0.1</td><td>53.93/66.36</td><td>0.77</td></tr><tr><td>0.3</td><td>57.17/68.40</td><td>0.79</td></tr><tr><td>0.5</td><td>56.86/66.07</td><td>0.82</td></tr><tr><td>0.7</td><td>56.66/68.40</td><td>0.77</td></tr><tr><td>0.9</td><td>55.04/66.20</td><td>0.80</td></tr><tr><td colspan="3">BudgetMem-CAP (COE)</td></tr><tr><td>COE=0</td><td>53.87/64.85</td><td>0.93</td></tr><tr><td>0.05</td><td>38.62/50.00</td><td>0.84</td></tr><tr><td>0.1</td><td>31.71/36.27</td><td>0.10</td></tr><tr><td>0.3</td><td>24.65/32.57</td><td>0.11</td></tr><tr><td>0.5</td><td>22.16/28.90</td><td>0.11</td></tr><tr><td>0.7</td><td>30.92/37.62</td><td>0.10</td></tr><tr><td>0.9</td><td>35.29/36.57</td><td>0.10</td></tr></table>

Table 12. HotpotQA (Qwen-based models). Overall results (F1/Judge, %) and cost (\$).

<table><tr><td>Method</td><td>Overall(F1/J)</td><td>Cost($)</td></tr><tr><td colspan="3">Baselines</td></tr><tr><td>MemoryBank</td><td>18.64/31.25</td><td>1.79</td></tr><tr><td>MemoryOS</td><td>41.21/53.52</td><td>11.68</td></tr><tr><td>ReadAgent</td><td>18.05/25.78</td><td>1.75</td></tr><tr><td>A-MEM</td><td>40.54/50.39</td><td>8.34</td></tr><tr><td>LangMem</td><td>20.77/21.09</td><td>4.32</td></tr><tr><td>Mem0</td><td>24.72/37.89</td><td>2.02</td></tr><tr><td>LightMem</td><td>41.29/55.42</td><td>8.56</td></tr><tr><td colspan="3">BudgetMem-IMP (COE)</td></tr><tr><td>COE=0</td><td>46.67/57.42</td><td>0.63</td></tr><tr><td>0.05</td><td>32.33/42.58</td><td>0.26</td></tr><tr><td>0.1</td><td>34.01/42.97</td><td>0.26</td></tr><tr><td>0.3</td><td>33.51/44.14</td><td>0.30</td></tr><tr><td>0.5</td><td>30.17/41.02</td><td>0.30</td></tr><tr><td>0.7</td><td>31.53/42.97</td><td>0.30</td></tr><tr><td>0.9</td><td>32.26/42.58</td><td>0.30</td></tr><tr><td colspan="3">BudgetMem-REA (COE)</td></tr><tr><td>COE=0</td><td>57.67/70.83</td><td>0.17</td></tr><tr><td>0.05</td><td>50.74/58.50</td><td>0.32</td></tr><tr><td>0.1</td><td>60.26/69.89</td><td>0.18</td></tr><tr><td>0.3</td><td>57.04/68.75</td><td>0.19</td></tr><tr><td>0.5</td><td>59.28/69.79</td><td>0.19</td></tr><tr><td>0.7</td><td>58.79/70.00</td><td>0.19</td></tr><tr><td>0.9</td><td>59.96/71.43</td><td>0.12</td></tr><tr><td colspan="3">BudgetMem-CAP (COE)</td></tr><tr><td>COE=0</td><td>58.70/72.08</td><td>0.22</td></tr><tr><td>0.05</td><td>59.57/71.91</td><td>0.18</td></tr><tr><td>0.1</td><td>60.03/71.51</td><td>0.19</td></tr><tr><td>0.3</td><td>59.61/71.98</td><td>0.18</td></tr><tr><td>0.5</td><td>64.24/74.75</td><td>0.20</td></tr><tr><td>0.7</td><td>58.63/69.41</td><td>0.17</td></tr><tr><td>0.9</td><td>59.90/71.05</td><td>0.15</td></tr></table>

## C.4. LLM JUDGE GENERAL PROMPT

```txt
LLM JUDGE GENERAL PROMPT
You are an expert judge evaluating the quality of an answer for a QA task.
Your goal is to determine whether the model's answer correctly and sufficiently answers the given question.

Read the following information carefully:
[Question]
{question}

[Ground Truth Answers]
{ground_truth}

[Model Answer]
{model_answer}

Your evaluation criteria:
1. Correctness:
- Is the model answer factually consistent with ANY of the correct answers?
- Does it avoid contradictions or introducing false information?

2. Relevance:
- Does the answer address the question directly without unnecessary content?

3. Completeness:
- Does the answer include all essential information needed to fully answer the question?
- Partial answers are allowed but should receive lower scores.

Scoring Rules:
- Score = 1.0 if the answer is fully correct.
- Score = 0.5 if the answer is partially correct but incomplete or slightly inaccurate.
- Score = 0.0 if the answer is incorrect, irrelevant, or contradicts the ground truth.

Output Format (STRICT):
Return your output as a JSON dictionary with two fields:
{{ "explanation": "<brief explanation of your reasoning>", "score": <0.0 | 0.5 | 1.0> }}

Be concise and objective. Do not include anything outside the JSON.
```

## C.5. FILTER MODULE PROMPT

```txt
FILTER MODULE PROMPT (Low)

**Role:** You are a relevance scoring system.
**Task:** Given a query and an ordered list of memories, output a score for
    each memory indicating how directly and usefully it helps answer the
    query.

**Scoring Rules:**
- 10: directly answers the query or provides essential constraints/info to
    answer it
- 7{9: clearly relevant and helpful, but not fully sufficient alone
- 4{6: partially relevant; some usefulness but missing key connection
- 1{3: weak/tangential relevance; mostly not useful
- 0: completely irrelevant

**Input Format:**
The input consists of:
1. A `<query>` section containing the user's question.
2. A `<memories>` section containing individual `<memory>` elements.
Each memory is formatted as:

<memory index="N" [date_time="..." session_id="..." dia_id="..."]>
memory content text
</memory>

Where:
- `index` is the memory's position in the list.
- `date_time`, `session_id`, `dia_id` are optional metadata attributes.
- The text between the tags is the memory content to be scored.

**Output Format:**
Your entire response must be **only** the following line:
`<answer>[s0, s1, s2, ...]</answer>
- The array must contain exactly one integer score per memory, in the same
    order as the input indices.
- If there are no memories, output: `<answer>[]</answer>

**Input:**
<query>{query}</query>
<memories>{memories_text}</memories>
```

```txt
Filter Module Prompt (Mid)

**Role:** You are a relevance scoring system.
**Task:** Given a query and an ordered list of memories, output a score for
→ each memory indicating how directly and usefully it helps answer the
→ query.

**Scoring Rules:**
- 10: directly answers the query or provides essential constraints/info to
→ answer it
- 7{9: clearly relevant and helpful, but not fully sufficient alone
- 4{6: partially relevant; some usefulness but missing key connection
- 1{3: weak/tangential relevance; mostly not useful
- 0: completely irrelevant

**Input Format:**
The input consists of:
1. A `<query>` section containing the user's question.
2. A `<memories>` section containing individual `<memory>` elements.
Each memory is formatted as:

<memory index="N" [date_time="..." session_id="..." dia_id="..."]>
memory content text
</memory>

Where:
- `index` is the memory's position in the list.
- `date_time`, `session_id`, `dia_id` are optional metadata attributes.
- The text between the tags is the memory content to be scored.

**Output Format:**
Your entire response must be **only** the following line:
`<answer>[s0, s1, s2, ...]</answer>
- The array must contain exactly one integer score per memory, in the same
→ order as the input indices.
- If there are no memories, output: `<answer>[]</answer>

Let's think step by step to score the relevance of each memory to the query.

**Input:**
<query>{query}</query>
<memories>{memories_text}</memories>
```

```txt
FILTER MODULE PROMPT (High)

**Role:** You are a relevance scoring system.
**Task:** Given a query and an ordered list of memories, output a score for
    → each memory indicating how directly and usefully it helps answer the
    → query.

**Scoring Rules:**
- 9{10: directly answers the query or contains essential key facts
- 6{8: clearly helpful and strongly related to the query
- 3{5: somewhat related or only partially helpful
- 1{2: very weakly related (e.g., superficial keyword overlap only)
- 0: completely irrelevant or not useful for the query

**Input Format:**
The input consists of:
1. A `<query>` section containing the user's question.
2. A `<memories>` section containing individual `<memory>` elements.
Each memory is formatted as:
...
<memory index="N" [date_time="..." session_id="..." dia_id="..."]>
memory content text
</memory>

Where:
- `index` is the memory's position in the list.
- `date_time`, `session_id`, `dia_id` are optional metadata attributes.
- The text between the tags is the memory content to be scored.

To complete the task systematically, please follow the steps reasoning
    → framework outlined below:

**Reasoning Steps:**
**PLAN:**
- Analyze the query's intent and define relevance criteria.
- Identify key scoring dimensions (e.g., topical alignment, factual
    → support).

**ACT:**
- Evaluate each memory against the criteria.
- For each memory, briefly justify the provisional score based on its
    → content.

**REFLECT:**
- Review all scores for consistency and calibration.
- Make adjustments if needed to ensure fairness and coherence.

**Output Format:**
First write your reasoning following the PLAN → ACT → REFLECT structure.
Then, your final response must be **only** the following line:
```<answer>[s0, s1, s2, ...]</answer>
- The array must contain exactly one integer score per memory, in the same
    → order as the input indices.
- If there are no memories, output: `<answer>[]</answer>

**Input:**
<query>{query}</query>
<memories>{memories_text}</memories>
```

## C.6. ENTITY MODULE RELATION PROMPT

```markdown
**Role:** You are a specialist in entity semantic relationship extraction.
**Task:** From the provided memories, extract **only** concrete
    relationships between entities that are central to answering the given
    query.

**Extraction Criteria:**
- Focus on factual connections where the entities and their relationship
    directly help answer the query.
- Ignore background entities, anecdotes, or side topics.
- Each extracted relationship should be a concise, useful fact.

**Input Format:**
The `<memories>` section contains a list of `<memory>` tags.
Each memory is formatted as:
````
<memory [date_time="..." session_id="..." dia_id="..."]>
memory content text
</memory>
Where:
- `date_time`, `session_id`, `dia_id` are optional metadata attributes.
- The text within the tags is the content to analyze for relationships.

**Output Format:**
Your entire response must be a JSON array of relationship strings, formatted
    as follows:
    `<answer>["relationship1", "relationship2", ...]</answer>
Each relationship string must be in the format: \"EntityA - relation -
    EntityB (optional context)"
If no relevant relationships are found, output: `<answer>[]</answer>
**Input:**
<query>{query}</query>
<memories>{memories_text}</memories>
```

```txt
**Role:** You are a specialist in entity semantic relationship extraction.
**Task:** From the provided memories, extract **only** concrete
    relationships between entities that are central to answering the given
    query.

**Extraction Criteria:**
- Focus on factual connections where the entities and their relationship
    directly help answer the query.
- Ignore background entities, anecdotes, or side topics.
- Each extracted relationship should be a concise, useful fact.

**Input Format:**
The `<memories>` section contains a list of `<memory>` tags.
Each memory is formatted as:

    <memory [date_time="..." session_id="..." dia_id="..."]>
memory content text

Where:
- `date_time`, `session_id`, `dia_id` are optional metadata attributes.
- The text within the tags is the content to analyze for relationships.

**Output Format:**
Your entire response must be a JSON array of relationship strings, formatted
    as follows:
    `<answer>["relationship1", "relationship2", ...]</answer>
Each relationship string must be in the format: \"EntityA - relation -
    EntityB (optional context)"
If no relevant relationships are found, output: `<answer>[]</answer>

Let's think step by step to extract the relationships between entities.

**Input:**
<query>{query}</query>
<memories>{memories_text}</memories>
```

```txt
ENTITY MODULE RELATION PROMPT (High)

**Role:** You are a specialist in entity semantic relationship extraction.
**Task:** From the provided memories, extract **only** concrete
    relationships between entities that are central to answering the given
    query.

**Extraction Criteria:**
- Focus on factual connections where the entities and their relationship
    directly help answer the query.
- Ignore background entities, anecdotes, or side topics.
- Each extracted relationship should be a concise, useful fact.

**Input Format:**
The `<memories>` section contains a list of `<memory>` tags.
Each memory is formatted as:
...
<memory [date_time="..." session_id="..." dia_id="..."]>
memory content text
</memory>

Where:
- `date_time`, `session_id`, `dia_id` are optional metadata attributes.
- The text within the tags is the content to analyze for relationships.

To complete the task systematically, please follow the steps reasoning
    framework outlined below:

**Reasoning Steps:**
**PLAN:**
- Analyze the query to determine its precise intent.
- Identify which entity types and relationship types are essential for
    answering it.

**ACT:**
- From the memories, extract candidate relations that involve only
    query-relevant entities.
- Format each relation as a concise, factual statement.

**REFLECT:**
- **CHECK:** Verify each extracted relation:
    - Does it directly help answer the query?
    - Is it clearly supported by the memory content?
- **REGENERATE (if needed):** If important query-relevant relations are
    missing, re-extract or rewrite them to better align with the query
    intent.

**Output Format:**
First write your reasoning following the PLAN → ACT → REFLECT structure.
Then, your final response must be **only** the following line:
    ["relationship1", "relationship2", ...]</answer>
Each relationship string must be in the format: \"EntityA - relation -
    EntityB (optional context)"
If no relevant relationships are found, output: `<answer>[]</answer>

**Input:**
<query>{query}</query>
<memories>{memories_text}</memories>
```

## C.7. TEMPORAL MODULE RELATION PROMPT

```txt
**Role:** You are a specialist in temporal information extraction.
**Task:** From the provided memories, extract **only** specific temporal facts that are necessary for answering the given query.

**Extraction Criteria:**
- Focus on precise temporal information that directly constrains or clarifies the answer.
- Ignore vague, irrelevant, or background time references.
- Each extracted item must represent a clear, factual temporal statement.

**Input Format:**
The `<memories>` section contains a list of `<memory>` tags.
Each memory is formatted as:

<<memory [date_time="..." session_id="..." dia_id="..."]>>
memory content text

Where:
- `date_time`, `session_id`, `dia_id` are optional metadata attributes.
- The text within the tags is the content to analyze for temporal information.

**Output Format:**
Your entire response must be a JSON array of temporal fact strings,
formatted as follows:
`<answer>["temporal_fact1", "temporal_fact2", ...]</answer>
Each string should clearly express a temporal fact (e.g., "Event occurred in March 2023", "Process lasted 3 days", "A happened before B").
If no relevant temporal information is found, output: `<answer>[]</answer>

**Input:**
<query>{query}</query>
<memories>{memories_text}</memories>
```

```txt
**Role:** You are a specialist in temporal information extraction.
**Task:** From the provided memories, extract **only** specific temporal facts that are necessary for answering the given query.

**Extraction Criteria:**
- Focus on precise temporal information that directly constrains or clarifies the answer.
- Ignore vague, irrelevant, or background time references.
- Each extracted item must represent a clear, factual temporal statement.

**Input Format:**
The `<memories>` section contains a list of `<memory>` tags.
Each memory is formatted as:

<memory [date_time="..." session_id="..." dia_id="..."]>
memory content text

Where:
- `date_time`, `session_id`, `dia_id` are optional metadata attributes.
- The text within the tags is the content to analyze for temporal information.

**Output Format:**
Your entire response must be a JSON array of temporal fact strings,
formatted as follows:
`<answer>["temporal_fact1", "temporal_fact2", ...]</answer>
Each string should clearly express a temporal fact (e.g., "Event occurred in March 2023", "Process lasted 3 days", "A happened before B").
If no relevant temporal information is found, output: `<answer>[]</answer>

Let's think step by step to extract the temporal information.

**Input:**
<query>{query}</query>
<memories>{memories_text}</memories>
```

```txt
**Role:** You are a specialist in temporal information extraction.
**Task:** From the provided memories, extract **only** specific temporal
    facts that are necessary for answering the given query.

**Extraction Criteria:**
- Focus on precise temporal information that directly constrains or
    clarifies the answer.
- Ignore vague, irrelevant, or background time references.
- Each extracted item must represent a clear, factual temporal statement.

**Input Format:**
The `<memories>` section contains a list of `<memory>` tags.
Each memory is formatted as:

<memory [date_time="..." session_id="..." dia_id="..."]>
memory content text

Where:
- `date_time`, `session_id`, `dia_id` are optional metadata attributes.
- The text within the tags is the content to analyze for temporal
    information.

To complete the task systematically, please follow the steps reasoning
    framework outlined below:

**Reasoning Steps:**
**PLAN:**
- Analyze the query's intent and define what constitutes relevant temporal
    information.
- Identify key temporal dimensions (e.g., dates, durations, sequences,
    constraints).

**ACT:**
- Extract temporal facts from each memory based on the defined criteria.
- For each fact, briefly justify its relevance to the query.

**REFLECT:**
- Review all extracted facts for consistency and query relevance.
- Make adjustments if needed to ensure factual support and coherence.

**Output Format:**
Your entire response must be a JSON array of temporal fact strings,
    formatted as follows:
    ["temporal_fact1", "temporal_fact2", ...]</answer>
Each string should clearly express a temporal fact (e.g., "Event occurred in
    March 2023", "Process lasted 3 days", "A happened before B").
If no relevant temporal information is found, output: `<answer>[]</answer>

**Input:**
<query>{query}</query>
<memories>{memories_text}</memories>
```

## C.8. TOPIC MODULE RELATION PROMPT

```txt
**Role:** You are a specialist in topic relationship extraction.
**Task:** From the provided memories, extract **only** topic relationships
→ that are central to answering the given query.

**Extraction Criteria:**
- Focus on thematic connections and topic transitions that help understand
→ the conversation flow.
- Identify main topics discussed and how they relate to each other.
- Extract topic shifts, topic continuations, and thematic relationships.

**Input Format:**
The `<memories>` section contains a list of `<memory>` tags.
Each memory is formatted as:
...
<memory [date_time="..." session_id="..." dia_id="..."]>)
memory content text
</memory>
...
Where:
- `date_time`, `session_id`, `dia_id` are optional metadata attributes.
- The text within the tags is the content to analyze for topic
→ relationships.

**Output Format:**
Your entire response must be a JSON array of topic relationship strings,
→ formatted as follows:
`<answer>["topic_relationship1", "topic_relationship2", ...]</answer>
Each string should clearly express a topic relationship (e.g., "Topic A
→ leads to Topic B", "Discussion shifts from X to Y", "Topic C is related
→ to Topic D through Z").
If no relevant topic relationships are found, output: `<answer>[]</answer>

**Input:**
<query>{query}</query>
<memories>{memories_text}</memories>
```

```txt
**Role:** You are a specialist in topic relationship extraction.
**Task:** From the provided memories, extract **only** topic relationships
→ that are central to answering the given query.

**Extraction Criteria:**
- Focus on thematic connections and topic transitions that help understand
→ the conversation flow.
- Identify main topics discussed and how they relate to each other.
- Extract topic shifts, topic continuations, and thematic relationships.

**Input Format:**
The `<memories>` section contains a list of `<memory>` tags.
Each memory is formatted as:
...
<memory [date_time="..." session_id="..." dia_id="..."]>
memory content text
</memory>
...
Where:
- `date_time`, `session_id`, `dia_id` are optional metadata attributes.
- The text within the tags is the content to analyze for topic
→ relationships.

**Output Format:**
Your entire response must be a JSON array of topic relationship strings,
→ formatted as follows:
`<answer>["topic_relationship1", "topic_relationship2", ...]</answer>
Each string should clearly express a topic relationship (e.g., "Topic A
→ leads to Topic B", "Discussion shifts from X to Y", "Topic C is related
→ to Topic D through Z").
If no relevant topic relationships are found, output: `<answer>[]</answer>
Let's think step by step to extract the topic relationships.

**Input:**
<query>{query}</query>
<memories>{memories_text}</memories>
```

```markdown
**Role:** You are a specialist in topic relationship extraction.
**Task:** From the provided memories, extract **only** topic relationships
→ that are central to answering the given query.

**Extraction Criteria:**
- Focus on thematic connections and topic transitions that help understand
→ the conversation flow.
- Identify main topics discussed and how they relate to each other.
- Extract topic shifts, topic continuations, and thematic relationships.

**Input Format:**
The `<memories>` section contains a list of `<memory>` tags.
Each memory is formatted as:

<<memory [date_time="..." session_id="..." dia_id="..."]>
memory content text
</memory>

Where:
- `date_time`, `session_id`, `dia_id` are optional metadata attributes.
- The text within the tags is the content to analyze for topic
→ relationships.

To complete the task systematically, please follow the steps reasoning
→ framework outlined below:

**Reasoning Steps:**
**PLAN:**
- Analyze the query's intent to determine what topic relationships are
→ relevant.
- Identify key thematic elements and potential connections.

**ACT:**
- Extract topic relationships from each memory based on content analysis.
- Identify thematic shifts, continuations, and interconnections.

**REFLECT:**
- Review all extracted relationships for relevance to the query.
- Ensure relationships are clearly supported by the memory content.

**Output Format:**
First write your reasoning following the PLAN → ACT → REFLECT structure.
Then, your final response must be **only** the following line:
`<answer>["topic_relationship1", "topic_relationship2", ...]</answer>
Each string should clearly express a topic relationship (e.g., "Topic A
→ leads to Topic B", "Discussion shifts from X to Y", "Topic C is related
→ to Topic D through Z").
If no relevant topic relationships are found, output: `<answer>[]</answer>

**Input:**
<query>{query}</query>
<memories>{memories_text}</memories>
```

## C.9. SUMMARY MODULE PROMPT

```txt
SUMMARY MODULE PROMPT (Low)

**Role:** You are a specialist in information synthesis.
**Task:** Based strictly on the provided entity, temporal, and topic
    relations, integrate, extract, and reorganize this knowledge to create a
    concise summary that clearly highlights the most useful information for
    answering the query.

**Input Format:** The input includes:
1. A `<query>` defining the subject and scope.
2. An `<Entity Relations>` section containing one `<entity>` tag per
    relationship string.
3. A `<Temporal Relations>` section containing one `<temporal>` tag per
    temporal fact.
4. A `<Topic Relations>` section containing one `<topic>` tag per topic
    relationship.

**Synthesis Guidelines:**
- Do **not** answer the query directly.
- Explain what information is available and how it should be used to
    formulate an answer.

**Output Format:** Your entire response must end with the following line:
`<answer>your summary text here</answer>
The content inside `<answer>` must be plain text.

**Input:** <query>{query}</query>
    <Entity Relations>{entity_text}</Entity Relations>
    <Temporal Relations>{temporal_text}</Temporal Relations>
    <Topic Relations>{topic_text}</Topic Relations>
```

```txt
SUMMARY MODULE PROMPT (Mid)

**Role:** You are a specialist in information synthesis.
**Task:** Based strictly on the provided entity, temporal, and topic
    relations, integrate, extract, and reorganize this knowledge to create a
    concise summary that clearly highlights the most useful information for
    answering the query.

**Input Format:** The input includes:
1. A `<query>` defining the subject and scope.
2. An `Entity Relations>` section containing one `<entity>` tag per
    relationship string.
3. A `Temporal Relations>` section containing one `<temporal>` tag per
    temporal fact.
4. A `Topic Relations>` section containing one `<topic>` tag per topic
    relationship.

**Synthesis Guidelines:**
- **Integrate** relevant entity, temporal, and topic facts into a coherent
    structure.
- **Extract** key information that directly supports or constrains the
    answer.
- **Reorganize** content for clarity and logical flow.
- Do **not** answer the query directly.
- Explain what information is available and how it should be used to
    formulate an answer.

**Output Format:** Your entire response must end with the following line:
```<answer>your summary text here</answer>
The content inside `<answer>` must be plain text.

Let's think step by step to synthesize the summary.

**Input:** <query>{query}</query>
    <Entity Relations>{entity_text}</Entity Relations>
    <Temporal Relations>{temporal_text}</Temporal Relations>
    <Topic Relations>{topic_text}</Topic Relations>
```

```txt
SUMMARY MODULE PROMPT (High)

**Role:** You are a specialist in information synthesis.
**Task:** Based strictly on the provided entity, temporal, and topic
    relations, integrate, extract, and reorganize this knowledge to create a
    concise summary that clearly highlights the most useful information for
    answering the query.

**Input Format:**
The input includes:
1. A```defining the subject and scope.
2. An```section containing one```tag per
    relationship string.
3. An```section containing one```tag per
    temporal fact.
4. A```section containing one```tag per topic
    relationship.

**Synthesis Guidelines:**
- Do **not** answer the query directly.
- Explain what information is available and how it should be used to
    formulate an answer.

To complete the task systematically, please follow the steps reasoning
    framework outlined below:

**Reasoning Steps:**
**PLAN:**
- Analyze the query's intent to determine the core information requirements.
- Identify how to organize and prioritize the provided relations.

**ACT:**
- Integrate entity, temporal, and topic facts into a coherent structure.
- Extract and highlight key information most relevant to answering the
    query.

**REFLECT:**
- Review the summary for clarity, completeness, and focus on the query.
- Ensure the summary effectively explains how the information should be
    used.

**Output Format:**
First write your reasoning following the PLAN → ACT → REFLECT structure.
Then, your final response must be **only** the following line:
```your summary text here```
The content inside```must be plain text.

**Input:**
<query>{query}</query>
 Entity Relations {entity_text}</Entity Relations>
 Temporal Relations {temporal_text}</Temporal Relations>
 <Topic Relations {topic_text}</Topic Relations>
```