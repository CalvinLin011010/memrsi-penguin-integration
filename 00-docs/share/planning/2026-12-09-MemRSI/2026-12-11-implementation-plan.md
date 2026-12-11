# MemRSI DeepSeek 与 Penguin 接入执行计划

> 使用 subagent-driven-development 完成隔离的 toolkit 子任务；主执行线程完成 Python runtime、实验与证据复核。用户已授权参照主规划直接推进。

**Goal:** 在保留上游来源的前提下，建立可运行的 MemRSI API 记忆实验、Penguin toolkit 和可重现的训练可行性证据。

**Architecture:** `memrsi-penguin/upstream/` 保存未修改的 MemRSI、PenguinHarness 和 RSI platform checkout；`memrsi-penguin/integration/` 保存 Python 适配器与独立 toolkit。数据和大产物保存在忽略目录，摘要放入 `01-exps/202612-zhangj-4a/`。API manager 使用上游 transaction executor；与无记忆/历史上下文 baseline 共用数据、reader、评分方式和预算。

**Tech Stack:** 独立 Python 环境、OpenAI-compatible DeepSeek chat completions、MemRSI deterministic executor、Penguin ESM toolkit。

## 全局约束

- 不修改上游 checkout；记录精确 commit、数据 checksum、软件版本和模型 ID。
- 不打印或复制 credential 内容到代码、日志和 Git。仅运行进程读取用户指定 credential 文件。
- API 不更新 DeepSeek 参数；API memory update、训练数据准备、本地 SFT 分开报告。
- 优先复用 Penguin 已有 memory 数据切分和评分器；若当前平台未提供匹配的数据集，使用 MemRSI train/dev 做配对开发实验，并明确榜单可比性边界。
- 不用 held-out QA 做设计、提示词调节或选版。
- 只允许 GPU2/3；训练前再次检查资源，不干预其他进程。每次运行保留资源快照。
- 不自动发布 npm package、推送代码或变更远端榜单。

## Task 1：来源、环境与数据审计

- [x] 固定三个源码仓库，在 `memrsi-penguin/sources.lock.json` 记录 URL/commit。
- [x] 安装 `.venv/memrsi-api/`，保存精确依赖；训练环境独立。
- [x] 核对 Penguin benchmark 实际 split、scorer 与结果导入契约。
- [x] 核对 MemRSI 数据角色、executor import 与 API 模型发现；记录失败。

## Task 2：Python API runtime 与配对实验

- [x] 在 `integration/tests/` 先覆盖 secret redaction、预算/重试、transaction 验证、split 隔离和结果 schema。
- [x] 在 `integration/memrsi_penguin/` 实现 provider、upstream loader、data adapter、runner 与 manifest。
- [x] 使用 `python -m pytest integration/tests` 验证边界，并运行可导入的上游 executor tests。
- [x] 运行真实 API transaction smoke，再冻结设置运行同样 QA 的 baseline/MemRSI 对照。
- [x] 产出调用账本、case 级分数、memory traces、`summary_final.json` 和清晰的 invalid/failed 状态。

## Task 3：Penguin toolkit package

- [x] 按 upstream platform 的现有 package 声明实现 `integration/plugins/memrsi-rsi-toolkit/`。
- [x] Skill 使用独立 Python runtime，明确预算、数据角色、manifest 和结果导出。
- [x] 执行实际支持的 typecheck/test/build/format/pack 验证，记录宿主加载能力及未验证边界。

## Task 4：训练推进与最终证据

- [x] 检查本地模型和上游训练契约，选择可行的单步训练路径并记录其偏离。
- [x] 资源 gate 通过才运行训练；完成 optimizer step、保存和重新加载后再做短训练。
- [x] API 数据或缩小模型训练必须标为 reduced-scale，不能声称完成原始 9B SC-GRPO。
- [x] 每个 run 建立 README、manifest、结果、失败和下一决策；更新主规划与根 README 的运行命令。
- [x] 完成已返回的独立审查意见修复、主线程复核、测试与 secret/artifact Git 审计，报告实际结果。独立 reviewer 后续因自身服务配额中断，未取得完整最终独立审查通过结论。

## 执行状态（2026-12-11）

当前范围已完成：真实 API probe、transaction smoke、24 paired QA、Penguin package/scoreboard contract 验证、raw/chat 单步 gate 和 8-step SFT。详细结论与未执行边界见 [实验报告](../../../experiments/2026-12-11-MemRSI-Penguin-DeepSeek与训练试验.md)。

未把本轮推进到论文 9B/SC-GRPO、held-out benchmark、公开发布或完整 UI 验证。初始 raw gate 的格式失败、完整 upstream suite 的视觉依赖 collection 失败、workbench npm 0.2.1 不存在均已保留。任务完成标记只对应上面本轮可审查交付，不表示这些更大范围已完成。

补充：SFT8 的 schema 合法但生成虚构来源 D1:1:1；post-run audit 判定完整 generation gate 失败。原始数值训练与重载成功证据保留，已增加来源 gate 回归测试；不启动长训练。
