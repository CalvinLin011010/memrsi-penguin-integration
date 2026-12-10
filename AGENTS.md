# MemRSI Penguin Integration project instructions

These instructions apply to this repository and its subdirectories. Explicit user instructions in the active task take precedence.

## Project purpose

- Integrate MemRSI with Penguin RSI Platform and evaluate a resource-bounded set of memory/self-improvement methods.
- Keep paper-protocol reproduction, reduced-scale training, API adaptation, and smoke checks distinct in notes and results.
- Start with MemRSI integration. The selected first-round comparison set is MemRSI, MemRL, and MemFactory Qwen3-1.7B. Reuse existing LightMem, OPD-Evolver, BudgetMem, and Fine-Mem evidence as described in `11-baselines/README.md`.

## Project layout

- `00-docs/share/planning/` stores research decisions, paper comparisons, Penguin boundaries, and experiment plans.
- `00-docs/experiments/` stores concise experiment reports and decision records. Do not put raw logs, rollout archives, checkpoints, model weights, datasets, or caches here.
- `01-exps/202612-zhangj-4a/` stores experiment manifests, small analysis scripts, filtered results, and run summaries for server 4a. Create a named subfolder per run with a `README.md` entry point.
- `11-baselines/` stores selected full-paper folders and the method index. Preserve upstream filenames and provenance.
- Large artifacts stay on the experiment server. Record their server path, size, checksum, source commit, and relevant configuration in the run report.

## Server 4a resource guidance

The user-provided current snapshot is four A100 GPUs with 40GB per card, about two relatively free cards and roughly 60GB total free VRAM, around 70 free CPU cores, and roughly 500GB free host RAM. This is a planning snapshot, not live telemetry.

- Before every run, inspect `nvidia-smi`, active processes, disk space, available RAM, and GPU memory per device. Record the snapshot in the run manifest.
- VRAM on two GPUs is not one shared 60GB device. Check whether each model fits per card or whether an explicitly configured sharded/offloaded topology is supported.
- Run only one local GPU training method at a time unless live telemetry and the configured resource plan establish safe per-card allocation. MemFactory Qwen3-1.7B is the first low-memory candidate and must pass a one-step training, save, and reload smoke before a longer job.
- The MemRSI paper's H200 SFT, three-H200 SC-GRPO, eight-GPU evaluation, and proposer memory requirements are not established on 4a. Run MemRSI DeepSeek/API smoke separately from any paper-faithful local training claim. A local Qwen3.5-9B training attempt requires its own memory gate and must not be represented as paper reproduction when reduced or modified.
- API calls still consume service quota and budget. Record provider, exact model ID, endpoint type, token usage, retries, and costs per run. Never commit credentials or write them to logs.
- CPU embedding and preprocessing may use host memory, but verify latency and resource use. Do not assume a DeepSeek chat API also provides embeddings.

## Experiment record requirements

Each run README should state:

- Goal and hypothesis
- Method and evidence class such as `paper-protocol`, `reduced-scale`, `API-adaptation`, or `smoke`
- Source repository and commit, configuration, actual model IDs and checkpoint revisions
- Dataset/version/split and exact command
- Server, per-GPU allocation, CPU/RAM, software versions, start time, and output paths
- Metrics and scoring protocol, token/API cost, runtime, and peak VRAM
- Results, deviations, failures, and the next decision

Do not promote a smoke test or an unpaired cross-benchmark score into a paper-level result. Record invalid runs and limitations rather than silently dropping them.

## Safety and reproducibility

- Do not kill, pause, or restart other users' processes. Verify PID, user, command, and GPU ownership before stopping any process. If ownership is unclear, leave it running and report the conflict.
- Pin upstream commits, model revisions, datasets, and evaluation splits. Keep held-out data out of prompt, model selection, and training decisions.
- Keep API keys in environment variables or approved secret stores. Do not commit `.env`, tokens, credentials, SSH keys, or endpoint secrets.
- Before editing, inspect `git status --short --branch` and the relevant diff. Preserve existing user changes.
- Stage only intended project files. Do not add weights, raw datasets, logs, caches, generated checkpoints, or unrelated working files.
- Push only to this repository's `origin` after checking the commit and current remote branch. Never force-push or rewrite published history.

## GitHub handoff

Use `README.md` for clone and synchronization commands. Experiment jobs on 4a should record the checked-out commit and their result folder. Push small manifests, code, and summarized evidence so local work and server runs can be traced to the same version.
