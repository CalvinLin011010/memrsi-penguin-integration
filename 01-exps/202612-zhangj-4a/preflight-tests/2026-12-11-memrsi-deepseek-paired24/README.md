# 2026-12-11-memrsi-deepseek-paired24

目标：验证 DeepSeek provider 与 MemRSI transaction / paired QA 链路；大于 smoke 的运行检验同源完整历史基线是否有差异。
假设：同一 DeepSeek reader/judge 和同一 QA 集上，结构化 memory 可能改变正确率与输入成本。

证据类别：`API-adaptation`。进程状态：`completed`。

## 来源与配置

- MemRSI：`Litong-Liu/MemRSI@c294fbe0f6236469a53ce9d9f27b3901942e189d`；Penguin RSI platform：`e7f50c2197da0d3d1581df98c36a883bcf9d551d`。
- 集成仓库基线 commit 为 `0b9d315`；本轮工作文件未提交，逐 Python 文件 SHA-256 已记录在 manifest 的 `integration_files`，不能只用基线 commit 代指新代码。
- 完整配置、软件版本、进程/GPU/CPU/RAM/磁盘快照见 [manifest.json](manifest.json)。服务器标识为 `202612-zhangj-4a`，容器 hostname 以 manifest 为准。
- 开始时间：`2026-12-11T00:26:03.348579+08:00`；结束时间：`2026-12-11T00:29:25.465617+08:00`（Asia/Shanghai）。
- Provider：DeepSeek `https://api.deepseek.com/v1/chat/completions`，request/response model 均为 `deepseek-flash`；当日官方文档将其映射为 `DeepSeek-V4.1-Flash-1017`。远端别名不提供不可变 checkpoint revision。
- API 仅使用 CPU，OMP/OpenBLAS 4 threads，GPU 显存增量 0。未加载本地 embedding；bounded prefix 内全部 memory records 作为 reader 上下文。
- 数据：官方 SC-GRPO training conversations，Mem-Gallery revision `af912daba984e896e253016b7c7e334ef92c2a6f`；仅使用仓库预处理 episodes 的 caption-only 观察，不下载或读取 held-out QA。
- QA 仅进入 reader 和 judge，不进入 manager；两个方法的 reader prompt、temperature=0、thinking disabled、输出 cap 与 QA 完全一致。采用上游 token F1/EM 与五档 judge rubric，judge 模型换为 DeepSeek，区别于论文 Bedrock Llama。

## 结果

- 实际请求：105；总 token：589570。API 日志没有 credentials，原始账本留在 server artifact directory。

| method | QA | judge mean | token F1 | exact match |
|---|---:|---:|---:|---:|
| full_history | 24 | 0.8125 | 0.5362 | 0.4167 |
| memrsi | 24 | 0.8125 | 0.5417 | 0.4167 |

- Transaction：9/9 合法；操作 `{"ADD": 177, "UPDATE": 2}`。
- Runtime：202.147 秒。配对 case 指标见 [case_metrics.jsonl](case_metrics.jsonl)，无问题正文/答案。
- 样本按 conversation 轮转分配 QA cap，单个 conversation 内按原始顺序选择且排除带 question_image 的 QA；case 列表在 selection.json 冻结。3-session/24-QA 运行中被选 QA 位于前两 session，第三 session 仍执行写入并计入总成本。
- 此配置没有 top-k retrieval/压缩预算。结构化 memory 可能膨胀；不能把这里的 reader 成本解释成论文检索配置。
- 下一决策：不依据微小 F1 差异声称胜出。优先固定 reader retrieval/token budget，并建立真正开发/留出评测，然后才扩大样本和方法比较。
- 官方价格估算：**USD 0.05038862**，本次时段为 off-peak；这是用实际 cache-hit/miss/output tokens 计算的估值，并非账单扣款。详见 [api_cost_estimate.json](api_cost_estimate.json)。

## 复现命令

在仓库根目录执行；下列为本次配置。重跑必须更换 `--output`，旧目录不可覆盖。raw gate 的原始命令未显式写 prompt-format，当时默认 raw；下面显式写出以保证当前代码可复现。

```bash
PYTHONPATH=memrsi-penguin/integration OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES='' .venv/memrsi-api/bin/python -m memrsi_penguin run --credentials-file tmp/deepseek-api --model deepseek-flash --output memrsi-penguin/artifacts/2026-12-11-memrsi-deepseek-paired24 --conversations 3 --sessions 3 --max-qas 24 --max-api-calls 140 --max-total-tokens 800000 --manager-max-tokens 16384 --context-chars 160000 --judge
```

## 产物与边界

- 大产物 server path：`/gemini/code/Tele-lr/RSI/Penguin-Integration/memrsi-penguin-integration/memrsi-penguin/artifacts/2026-12-11-memrsi-deepseek-paired24`。
- 文件大小和 SHA-256：[artifact_inventory.json](artifact_inventory.json)。本目录只保存小 manifest、过滤指标与摘要；不保存权重、原始 QA、日志、rollout 或缓存。
- 结果摘要：[summary_final.json](summary_final.json)。完整配置：[manifest.json](manifest.json)。
- API adapter 与 reduced-scale SFT 不等同于 MemRSI 论文复现。未发布 npm package、未写入远端榜单。
