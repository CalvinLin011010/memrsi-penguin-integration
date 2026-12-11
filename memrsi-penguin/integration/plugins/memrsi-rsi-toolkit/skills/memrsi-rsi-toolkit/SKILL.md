---
name: memrsi-rsi-toolkit
description: Use when running or reviewing the repository's MemRSI, MemRL, MemFactory or LoCoMo memory benchmark, or importing its offline Penguin benchmark packages.
version: 2026.12.11.2
---

# Memory Benchmark RSI Toolkit

Use the isolated Python runtime from the integration repository root. Preserve the pinned, unmodified upstream checkouts. Follow the run's frozen protocol and existing user authorization; do not introduce repeated confirmation gates for already-authorized stages.

## Protocol and evidence

The five arms are `rag`, `memrsi`, `memrl`, `memfactory_base` and `memfactory_grpo`. Every arm uses the same DeepSeek `deepseek-flash` reader with thinking disabled, temperature 0, and an 8,000 UTF-8 byte evidence cap. MemFactory changes memory generation, not the reader. Label API adaptations and reduced-scale LoRA GRPO separately from paper-protocol reproduction.

LoCoMo conversations `conv-26` and `conv-30` are the training/development domain; the other eight conversations are held out. The primary benchmark contains all 1,307 category 1–4 QA, scored by official category-aware token F1. The separate adversarial benchmark contains all 375 category 5 QA, scored by the frozen deterministic abstention rule. One QA is one Penguin Case. Never combine these two scores, select checkpoints on held-out scores, feed test answers to memory generation, or update MemRL Q values from test feedback.

Before each run record GPU allocation and ownership, CPU/RAM, disk, source commits, dataset SHA-256, model/checkpoint revisions, the exact command and output paths. Only one local GPU training method runs at a time. The MemFactory one-update, save and reload gate must pass before longer training. Retain ineffective groups, failed attempts and protocol deviations.

All API stages share the configured 45 CNY hard budget, including training, development, memory building, reading and retries; reserve at least 5 CNY from the user-provided 50 CNY balance. Record actual provider usage; keep estimated charges separate from billed cost. Unknown billed cost stays `null`. Do not read or print credential contents. Pass an authorized credential-file path only to the benchmark runtime's `--credentials` option (the older MemRSI runtime uses `--credentials-file`).

## Execute the frozen stages

Use current CLI help for all required paths and stage-specific arguments:

```bash
PYTHONPATH=memrsi-penguin/integration \
  .venv/memrsi-api/bin/python -m memory_benchmark.run --help
```

The runtime stages are `prepare`, `memrsi`, `memrl`, `evaluate` and `report`. Use the same run output directory and recorded protocol for all stages. For example, the data-only preparation stage is:

```bash
PYTHONPATH=memrsi-penguin/integration \
  .venv/memrsi-api/bin/python -m memory_benchmark.run \
  --stage prepare --output <run-directory>
```

Run the MemFactory training and memory-generation commands specified by the run manifest and the runtime help before evaluating its two arms. Do not silently replace a failed trained checkpoint with the base model. Run `evaluate` only after all five methods have the required memories. Resume using the runtime's supported ledger and case checkpoints; preserve already-completed valid results and every failed attempt. A low score alone is never a retry reason.

`report` validates the complete five-method matrix, scores the fixed cases, writes summaries and exports the two Penguin benchmark packages. Export is final only when every expected method/case pair exists once and succeeds. Transport errors are failures, not score-zero answers. An incomplete run remains incomplete and must retain its partial results and failure report.

## Validate and import

Follow [references/results.md](references/results.md) for the Python exporter interface and official parser checks. Require source/data provenance, all 8,410 evaluation rows, category and conversation summaries, API/token accounting, training status and local trace mapping before claiming a complete benchmark run. Report conversation-cluster uncertainty; do not treat every QA as an independent conversation.

The generated ZIPs contain `benchmark_config.toml` and `CASE-*` trees, with gold confined to evaluator-only `rubric/` files. They exclude scoreboards, traces, `.jobs/`, raw histories, checkpoints and credentials. Their `published` status means a frozen external dataset package, not endogenous benchmark calibration.

Import the desired ZIP through the installed RSI workbench's Benchmark import. Import starts with empty evaluation history. Keep exported offline scoreboards beside the local run: their `local-trace:` identifiers are not Penguin host Sessions. Do not fabricate host session IDs or claim UI execution from successful parser checks. Host evaluation is a separate operation and must use the frozen test-agent/evaluator separation.

## Existing MemRSI development experiment

The older `python -m memrsi_penguin audit|probe|run` runtime remains available for Mem-Gallery development-training, caption-only, prefix-limited `memrsi` versus `full_history` experiments. Its results are API-adaptation development evidence and do not enter this LoCoMo held-out benchmark. Use its own `--help` and manifest; never mix its QA identities, scores or budgets into the five-arm result.
