# Penguin toolkit package smoke

目标：验证 MemRSI toolkit 能按 Penguin 的 data-only package contract 构建、打包并被宿主读取；验证真实配对结果不会被官方 scoreboard parser 丢弃。

证据类别：`smoke`。没有训练、数据集 score 或 API cost（均不适用/0），无 GPU 分配。Node 24.12.0，`@prismshadow/penguin-core@0.2.19`。原始 platform commit、tarball 大小、SHA-256 和 npm SHA-512 integrity 见 [manifest.json](manifest.json)。

工作目录：`memrsi-penguin/integration/plugins/memrsi-rsi-toolkit`。执行了 `npm run build`、`npm run typecheck`、`npm test`、`npm run format:check`、`npm run pack:check`。测试调用真实 `readLibraryPackage`，不是仅检查手写 JSON。生成 7-file package，连续两次 npm pack 字节一致。

```bash
npm pack --json --pack-destination ../../../artifacts/2026-12-11-penguin-toolkit-package
node test/check-scoreboard.mjs ../../../upstream/penguin-harness-rsi-platform \
  ../../../artifacts/2026-12-11-memrsi-deepseek-paired24/scoreboard.yaml
```

实际模型和分数属于 paired24 run，不属于 package smoke。官方 parser 输出两条 evaluation、每条 24 cases、81.25 分。完整 UI/agent 安装运行未验证，marketplace/npm 未发布；本地 package 已可供审阅。初次 pack 因目标目录未创建返回 ENOENT，创建正确目录后成功；无 API 请求或实验数据丢失。

下一决策：在指定 Penguin deployment 中安装该本地 tarball，配置真实 Project/Agent/Benchmark 后再验证 UI 与 session links；没有匹配 memory benchmark 时不得声称现有榜单可比。
