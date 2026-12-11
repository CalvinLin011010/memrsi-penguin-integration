# 2026-12-11-deepseek-probe

目标：验证用户提供的 DeepSeek endpoint、认证、模型 ID、JSON response 与 token usage。此次请求未处理 memory transaction 或 benchmark QA。
假设：官方 models 列出的 deepseek-flash 接受非 thinking JSON chat-completions 请求。

证据类别：`smoke`。进程状态：`success`。

## 来源与配置

- MemRSI：`Litong-Liu/MemRSI@c294fbe0f6236469a53ce9d9f27b3901942e189d`；Penguin RSI platform：`e7f50c2197da0d3d1581df98c36a883bcf9d551d`。
- 集成仓库基线 commit 为 `0b9d315`；本轮工作文件未提交，逐 Python 文件 SHA-256 已记录在 manifest 的 `integration_files`，不能只用基线 commit 代指新代码。
- 完整配置、软件版本、进程/GPU/CPU/RAM/磁盘快照见 [manifest.json](manifest.json)。服务器标识为 `202612-zhangj-4a`，容器 hostname 以 manifest 为准。
- 开始时间：`2026-12-11T00:23:36.159430+08:00`；结束时间：`2026-12-11T00:23:48.184419+08:00`（Asia/Shanghai）。
- Provider：DeepSeek `https://api.deepseek.com/v1/chat/completions`，request/response model 均为 `deepseek-flash`；当日官方文档将其映射为 `DeepSeek-V4.1-Flash-1017`。远端别名不提供不可变 checkpoint revision。
- API probe 仅使用 CPU，OMP/OpenBLAS 4 threads，GPU 显存增量 0。无数据集、embedding、reader 或 judge；请求是固定的 {"ok":true} 连通性 fixture。

## 结果

- 实际请求：1；总 token：43。API 日志没有 credentials，原始账本留在 server artifact directory。
- 官方价格估算：**USD 0.00000915**，本次时段为 off-peak；这是用实际 cache-hit/miss/output tokens 计算的估值，并非账单扣款。详见 [api_cost_estimate.json](api_cost_estimate.json)。

## 复现命令

在仓库根目录执行；下列为本次配置。重跑必须更换 `--output`，旧目录不可覆盖。raw gate 的原始命令未显式写 prompt-format，当时默认 raw；下面显式写出以保证当前代码可复现。

```bash
PYTHONPATH=memrsi-penguin/integration OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES='' .venv/memrsi-api/bin/python -m memrsi_penguin probe --credentials-file tmp/deepseek-api --model deepseek-flash --output memrsi-penguin/artifacts/2026-12-11-deepseek-probe
```

## 产物与边界

- 大产物 server path：`/gemini/code/Tele-lr/RSI/Penguin-Integration/memrsi-penguin-integration/memrsi-penguin/artifacts/2026-12-11-deepseek-probe`。
- 文件大小和 SHA-256：[artifact_inventory.json](artifact_inventory.json)。本目录只保存小 manifest、过滤指标与摘要；不保存权重、原始 QA、日志、rollout 或缓存。
- 结果摘要：[summary_final.json](summary_final.json)。完整配置：[manifest.json](manifest.json)。
- API adapter 与 reduced-scale SFT 不等同于 MemRSI 论文复现。未发布 npm package、未写入远端榜单。
