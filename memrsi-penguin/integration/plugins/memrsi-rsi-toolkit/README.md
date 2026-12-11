# Memory Benchmark RSI Toolkit

This data-only PenguinHarness plugin installs `memrsi-rsi-toolkit`. The Skill runs the repository's isolated Python runtime and guides import of its two frozen LoCoMo benchmark packages. The npm package contains no provider client, credentials, dataset, model weights or experiment output.

The five arms are RAG, MemRSI API, MemRL API, MemFactory Qwen3-1.7B base and MemFactory GRPO LoRA. They share the same DeepSeek reader and held-out conversation split. The 1,307 primary QA use official category-aware F1; 375 adversarial QA have a separate abstention scoreboard. Evidence classes remain API-adaptation or reduced-scale, not paper reproduction.

The benchmark ZIPs follow the Penguin archive contract and omit local evaluation history. Offline scoreboards use explicitly local trace IDs; parser and package-loader checks do not establish host Session or UI execution. `published` means the external dataset package is frozen, not that an endogenous calibration threshold has been met. The pinned Penguin format source is `e7f50c2197da0d3d1581df98c36a883bcf9d551d`.

From the integration repository root:

```bash
PYTHONPATH=memrsi-penguin/integration \
  .venv/memrsi-api/bin/python -m memory_benchmark.run --help
```

Read the installed Skill for stages, budgets, data isolation, training gates, complete coverage and benchmark import. The earlier two-arm MemRSI development runtime remains separately available via `python -m memrsi_penguin --help`.

## Development

Node 24 or newer is required.

```bash
npm install
npm run typecheck
npm run build
npm test
npm run format:check
```

Validate a generated offline export using the pinned upstream parser:

```bash
node test/check-memory-benchmark.mjs \
  ../../../upstream/penguin-harness-rsi-platform \
  <absolute-export-directory>
```

The source is Apache-2.0 licensed. MemRSI, MemRL, MemFactory, PenguinHarness and LoCoMo retain their upstream licenses and provenance.
