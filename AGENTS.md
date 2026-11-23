# Biowulf batch resources

Apply this policy whenever preparing or changing cluster batches in this repository.

- Size host RAM from measured whole-job peak usage for the actual job role, model, dataset size, precision, and number of concurrent workers. Do not copy a blanket 32 or 64 GiB request or scale RAM automatically with CPU count.
- Validate representative cases before a large submission. Include data preparation, JAX compilation, fitting, scoring, and simultaneous child processes. Retain headroom above observed peaks because accounting can miss short spikes. Inspect Biowulf `jobhist` and `jobdata --show-time-series`; a largest-task `MaxRSS` alone may not represent the whole job.
- The 2026-10-29 to 2026-10-30 report covered 1,040 CPU jobs: 520 `cops-family` jobs requested 32 GiB with recorded peaks at most 1.1 GiB; 520 two-worker `cops-family-weak-scratch` jobs requested 64 GiB with recorded peaks at most 2.8 GiB. Reported allocation efficiency was about 3.5%. Provisional TEST requests for these same recovery workloads are 4 GiB and 8 GiB respectively, subject to whole-job validation. These are not universal defaults for empirical VL2 fits.
- Keep host RAM (`--mem`), GPU VRAM, persistent `/data` disk quota, and allocated `/lscratch` disk space separate. Use node-local scratch for temporary simulations, staging, and compilation caches. Persist compact checkpoints and required results, not redundant per-candidate datasets or belief-map histories.
- Have one authoritative memory setting per job role drive the planner, `sbatch` command, batch template, and recorded allocation. Command-line options override template directives. Make memory overrides explicit and preserve scientific settings, seeds, CV folds, provenance, and compatible completed results.
- Record peak host memory, GPU memory when applicable, CPU/GPU utilization, timings, and exit reasons. Re-profile new datasets or execution modes rather than reusing recovery-job memory estimates. Diagnose failed or near-walltime jobs from logs before increasing RAM.
- Check fresh `batchlim` limits and existing allocations before submission. The user confirmed a 56-GPU limit on 2026-10-30; verify it again for later batches. Prefer independent single-GPU fits when appropriate, without reserving exclusive whole-node memory unnecessarily.

# Reusable empirical VL2 batch workflow

- For new empirical VL2 batches, use `lqg-main/notebooks/vl2_batch` (`README.txt`, `python -m vl2_batch`) instead of cloning another dated animal-specific controller. Edit a project JSON, prepare/resume, then explicitly send/submit.
- Reuse compatible physical-session preparation/fixed-reference caches and immutable portable input bundles. Model selection, fitted bounds and SG persistence changes must not trigger raw-data reloads or fixed-reference replay. Changed scientific preprocessing requires matching new inputs.
- Keep running code, studies, inputs and results frozen. The reusable workflow is a separate package, not a patch to a submitted batch. Preserve exact CV folds, source hashes, learning history, diagnostics and belief-replay inputs.
- Default new projects to complete learning history and representative resource preflight. Incomplete-history pause and direct release require explicit project-specific choices; do not inherit an old batch's waiver. Use role-specific resources and the workflow's fresh account-limit check.

# Repository boundaries

- This is the active analysis repository. Keep vsg and cops intact as legacy snapshots.
- Keep acquisition code in cops-task. cops-data is reserved for a separate task.
- Keep copied results, portable bundles, frozen runtimes and scientific provenance immutable. Start new batch projects instead of rebasing submitted configurations.
- Do not add raw data, local exports, caches, virtual environments or large fitted artifacts to ordinary Git history.

