# Result validation and Penguin mapping

The authoritative runtime evidence is the run manifest, public/private split files, case result JSONL, API ledger and checkpoint metadata. A complete result has all five methods (`rag`, `memrsi`, `memrl`, `memfactory_base`, `memfactory_grpo`) for every one of the 1,682 public QA: 8,410 unique method/case pairs. Failed transport or generation remains a failure; missing cases are never filled with score zero.

## Python export contract

```python
from memory_benchmark.penguin import export_benchmarks

manifest = export_benchmarks(
    public_cases="<run>/public-test.jsonl",
    results="<run>/results.jsonl",
    output_dir="<run>/penguin-export",  # must not already exist
    metadata={
        "run_id": "<frozen-run-id>",
        "timestamp": "2026-12-11T00:00:00Z",
        "dataset_commit": "<40-character lowercase commit>",
        "dataset_sha256": "<64-character lowercase SHA-256>",
        "dataset_repository": "https://github.com/snap-research/locomo",
        "dataset_path": "data/locomo10.json",
        "results_path": "<run>/results.jsonl",
    },
    private_references="<run>/private-test.jsonl",
)
```

`public_cases` and `results` also accept iterable mappings. Public fields are `case_id`, `conversation_id`, `question`, `category` and optional `split`. Extra public fields are refused to keep labels out. Results require `case_id`, `conversation_id`, `category`, `method`, `prediction`, `score` in `[0,1]`, integer `duration_ms`, and explicit `cost_cny`. Set `cost_cny` to `None` unless actual billed attribution is known; estimates belong only in the separate ledger. Explicit failure statuses or error records invalidate export.

`private_references` also accepts a mapping keyed by case ID or iterable rows. Only `answer` and `evidence` are copied, only into each case's private `rubric/reference.json`. If references are omitted, metadata must name `private_reference_path` for evaluator lookup. Neither variant places gold in `statement/` or the public case file.

Production counts are fixed at 1,307 primary and 375 adversarial cases. Smaller parser fixtures require explicit `evidence_class="smoke"` and `expected_counts={"primary": ..., "adversarial": ...}`; their benchmark IDs carry `-smoke`. Validate the fixture separately and never substitute it for a complete experiment.

Export creates two local directories plus portable ZIPs, `export-manifest.json`, and `local-traces.jsonl`. The export manifest records archive sizes and SHA-256. Export validates all coverage before writing and publishes the completed tree only after packaging succeeds. Reusing a destination raises an error and preserves the existing export.

## Scores and costs

Each QA is a separate Case with one run per method. A case score is `100 * score`, rounded to two decimal places, and the evaluation score averages those case scores. This gives every QA equal weight. The primary score is official category-aware LoCoMo F1; category 1 uses comma-separated sub-answer matching, and category 3 uses the first semicolon-separated reference. The adversarial score is the separate frozen abstention criterion.

Penguin reads averages as written and silently drops malformed evaluations. Cost is mean known billed CNY (six decimal places), or `null` if unknown; duration is mean case milliseconds rounded to an integer. The training and memory-construction totals remain in the run ledger and must be reported alongside reader costs and latency.

`session_id` values deliberately start with `local-trace:` and map to the local result file; they are not real host Sessions. A syntactically valid scoreboard is offline evidence, not a UI or host execution claim.

## Official contract verification

From the plugin directory, with Node 24 or later on PATH:

```bash
node test/check-memory-benchmark.mjs \
  ../../../upstream/penguin-harness-rsi-platform \
  <absolute-export-directory>
```

The check compiles an isolated copy of the pinned upstream parser, admits both ZIPs using `readBenchmarkArchive`, and parses every scoreboard with `parseScoreboard`. It checks case counts, all five methods, scores, nullable costs and local trace identifiers. It writes no files into the upstream checkout.

Penguin import allows 14 MiB zipped, 5 MiB per file and 20 MiB inflated. A package contains only `benchmark_config.toml` and `CASE-*` trees; it excludes scoreboard, `.jobs/`, other dot entries and symlinks. Import resets evaluation history. The exported manifest uses the official `origin.kind="manual"`, because no repository or host import event has occurred yet. The host records the actual import origin when importing.

## Older development evidence

The separate `memrsi_penguin` runtime retains `summary_final.json`, `case_scores.jsonl` and its native two-arm scoreboard. Keep that training-prefix Mem-Gallery evidence outside the LoCoMo held-out exports. Its paired delta is a comparison statistic, never an absolute Benchmark score.
