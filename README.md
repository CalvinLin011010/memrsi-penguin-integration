# MemRSI × Penguin 集成资料

本仓库存放 MemRSI 接入 Penguin Harness 的源码适配、调研笔记、实验配置和可复核结果。

## 已运行的集成

- [代码布局、环境安装与运行命令](memrsi-penguin/README.md)
- [2026-12-11 DeepSeek 配对实验与 reduced-scale SFT 报告](00-docs/experiments/2026-12-11-MemRSI-Penguin-DeepSeek与训练试验.md)
- [MemRSI 建模和 PenguinHarness 集成核对](01-exps/202612-zhangj-4a/2026-12-11-memrsi-penguin-integration-review/README.md)
- [LoCoMo v2 五方法 Memory Benchmark](01-exps/202612-zhangj-4a/2026-12-11-memorybench-locomo-v2/README.md)
- [跑通前测试与预检记录](01-exps/202612-zhangj-4a/preflight-tests/README.md)

原始 MemRSI/Penguin 源码固定在 `memrsi-penguin/sources.lock.json`，checkout、大产物和环境不进入 Git。小 manifests、过滤指标和报告保存在 `01-exps/202612-zhangj-4a/`。当前结果属于 API adaptation / reduced-scale，不是论文复现或现有 Penguin 榜单结果。

## 在实验服务器上获取

```powershell
git clone https://github.com/CalvinLin011010/memrsi-penguin-integration.git
```

更新本地副本时，在仓库目录执行：

```powershell
git pull --ff-only
```

提交实验记录后推送：

```powershell
git add <文件或目录>
git commit -m "记录实验进展"
git push
```

仓库当前为私有仓库。服务器需要配置有该仓库访问权限的 GitHub SSH key 或凭据。
