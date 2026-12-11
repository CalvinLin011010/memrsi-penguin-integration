# 跑通前测试与预检记录

本目录收录完整 Memory Benchmark 主实验之前的 API、MemRSI transaction、小规模训练和 Penguin package 预检。它们用于确认链路、失败边界和环境可运行性，不应与主 benchmark 的 held-out 结果合并。原始产物仍保存在服务器 `memrsi-penguin/artifacts/`。

| 记录 | 目的与结论 |
|---|---|
| [DeepSeek provider probe](2026-12-11-deepseek-probe/README.md) | 单次 JSON/API 连通 smoke；成功，不含任务评测 |
| [MemRSI API smoke](2026-12-11-memrsi-api-smoke/README.md) | 1 session / 1 QA；链路成功，样本不足以判断效果 |
| [MemRSI paired24](2026-12-11-memrsi-deepseek-paired24/README.md) | 24 个训练前缀开发 QA；不作为 held-out benchmark。judge 与 EM 两方法逐题相同，F1 差异很小且 context token 增长 |
| [Qwen3-1.7B raw SFT gate](2026-12-11-memrsi-qwen3-1.7b-sft-gate/README.md) | 单步更新和保存/重载成功，严格生成格式 gate 失败 |
| [Qwen3-1.7B chat gate](2026-12-11-memrsi-qwen3-1.7b-chat-gate/README.md) | 单步更新、保存/重载和合成 transaction 检查通过 |
| [Qwen3-1.7B SFT8](2026-12-11-memrsi-qwen3-1.7b-sft8/README.md) | 8 步 reduced-scale SFT；后续 provenance audit 发现虚构 source ID，整体 gate 不通过 |
| [Penguin toolkit package smoke](2026-12-11-penguin-toolkit-package/README.md) | package loader、scoreboard parser、构建/格式/测试检查通过；未验证宿主 UI/session |
| [验证清单](verification.json) | Python integration、上游可运行测试、插件打包及已知限制的机器可读汇总 |

本次集成审阅时重跑了 Python integration tests（58 passed、4 warnings），并重跑 toolkit typecheck、package loader test、format、pack check 和固定版 Penguin scoreboard parser，均通过。Python 测试需要训练 venv Transformers overlay；直接使用 API venv 会因导入旧版 Transformers 失败。

已移动的 run README 保留原始内容和同目录相对链接。主实验入口见 [LoCoMo v2 Memory Benchmark](../2026-12-11-memorybench-locomo-v2/README.md)；建模和 PenguinHarness 集成核对见 [集成审阅笔记](../2026-12-11-memrsi-penguin-integration-review/README.md)。
