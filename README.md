# Interlat 0.5B reduced-scale experiment archive

This repository stores reproducible scripts, source fixes, configurations,
training logs, per-task ALFWorld traces and raw metrics from a single-seed,
reduced-scale 0.5B comparison. It does not claim to reproduce the full paper's
reported scores. A narrative report will be prepared after the GPU server is
closed, as requested by the owner.

## Layout

- `source/`: upstream Interlat source at the recorded commit, with required fixes.
- `scripts/`: data preparation, CUDA training, environment evaluation and validation.
- `experiments/20261130_critical_05b/`: configurations, split IDs, logs, raw results and traces.

Earlier smoke-test records, trajectory text and hidden-state caches are retained
in the owner's local archives rather than published to this repository.

## Protocol

All LLM backbones are Qwen2.5-0.5B. The shared planning model is its 0.5B
Instruct counterpart. The main training set has 512 trajectories and validation
has 64 trajectories, sampled with seed 42. Planning is greedy and limited to
128 generated tokens; full latent communication means the complete states
within this reduced planning budget, not an unlimited-length paper setting.
The three actors use the same data,
eight epochs and effective batch size 16. Compression uses a frozen Interlat
actor, K=8 and two sender-training epochs. Evaluation uses the same 12 seen and
12 unseen ALFWorld tasks per condition with a 20-step horizon: two tasks from
each of the six task categories in each split. MATH is outside this run's scope.

The four primary conditions are no external plan, text CoT, full latent
communication before compression, and trained K=8 latent communication after
compression. Two auxiliary conditions evaluate the same Interlat actor with no
communication and with raw instruction-model latents directly truncated to the
first eight positions, following the untrained-truncation idea in paper Table 3.
The prefix is truncated before the actor's communication adapter. An independent
eight-step generation records its actual latency and checks equality against the
full-generation prefix. There is no untrained Base-compressor condition.
Cross-task and random-action rollouts were omitted to shorten the run. The independent
scripted successful scoring control validates environment feedback; it is not
included as an LLM performance baseline. LLM conditions do not receive legal-command lists.

## Reproduction

The scripts record the original absolute run root `/root/autodl-tmp/interlat-run`.
To reuse that layout, copy `source/` to `<run-root>/Interlat` and `scripts/*.py`
to `<run-root>/`. Install the frozen dependencies in a compatible CUDA environment.
Data and model downloads are implemented in `prepare_demo.py` and
`prepare_alfworld.py`. Exact sample IDs and environment task paths are saved.
Read the scripts and configuration before launching a new billable run.

## Validation and deviations

`record_validation.json` checks record completeness, finite training metrics,
CUDA usage, updated backbone parameters and matched evaluation tasks. Passing
these checks is not a claim of improved task performance. See raw episode files
for successes, failures, action validity and latency definitions.

Required fixes include BF16-to-NumPy conversion, first-step hidden-state
alignment, the compression model's preassembled-embedding path, frozen actor
evaluation mode, full reference latents and supervised-token alignment.
PyTorch SDPA is used instead of an external FlashAttention build. FP32 trainable
parameters use BF16 autocast. The corrected Interlat run disables the autocast
weight cache to prevent no-grad reference passes from detaching cached casts.
The rejected cache-enabled Interlat attempt and its diagnostic logs are retained
separately and excluded from the final comparison.

The ETO trajectories use `put OBJECT in/on RECEPTACLE`, while the installed
ALFWorld 0.4.2 grammar expects `move OBJECT to RECEPTACLE`. A deterministic
syntax adapter is applied uniformly to all LLM conditions; it does not select
actions from the legal-command list. Raw text and adapted actions are logged.
The grammar check and a successful scripted scoring control are retained.
The incompatible initial evaluation is archived separately and excluded.
Evaluation supports resuming completed episodes; per-episode latency records
remain the source for total rollout timing across process restarts.

## Model weights

Full weights are retained only on the GPU server at the owner's request.
Checkpoint sizes and SHA-256 hashes are listed in the results. Model weights,
SSH credentials and GitHub authentication files are excluded from this repository.

Upstream: https://github.com/XiaoDu-flying/Interlat
Paper: https://aclanthology.org/2026.acl-long.1248/
The upstream license is preserved in `source/LICENSE`.
