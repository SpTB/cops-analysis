VL2 reusable batch workflow
===========================

Purpose
-------
Prepare a project with one repeatable command, then submit from a self-contained
delivery directory. The existing running Kaki batch is not changed by this tool.
Scientific equations remain in the frozen runtime source; this package handles
configuration, input preparation, caching, delivery and scheduling.

Quick start (from lqg-main/notebooks, in the analysis Python environment)
-----------------------------------------------------------------------

On Windows, ./vl2_batch/run.ps1 uses the existing .venv automatically;
replace "python -m vl2_batch" below with that wrapper if desired. On WSL,
bash vl2_batch/run.sh uses lqg-main/.venv-jax-gpu/bin/python. Override either
interpreter with COPS_LOCAL_PYTHON. Preparation itself stays on CPU.

For a NEW animal/date range, initialize a project and edit its JSON once:

python -m vl2_batch init --output batches/kaki_next.json --animal kaki --dataset rewSwitches
python -m vl2_batch prepare --config batches/kaki_next.json

The project records animal/task/date/session selection, input paths, all study
settings and role-specific cluster resources. Preparation prints progress to
the terminal; JSON output stays compact. Rerunning the same command resumes
compatible work rather than starting again from raw data.

For another fit using TODAY'S existing Kaki data, reuse the completed portable
bundle explicitly instead of reloading or replaying the sessions:

python -m vl2_batch init --output batches/kaki_reuse.json --animal kaki --dataset rewSwitches --inputs artifacts/vl2_kaki_sg_inputs_20261105 --missing-history-policy pause --direct
python -m vl2_batch prepare --config batches/kaki_reuse.json

The explicit --missing-history-policy pause is needed here because that bundle
was deliberately made with skipped uncovered trials. Strict history remains
the default for NEW projects. --direct records a project-specific waiver of
resource preflight; it is not a permanent default or a new measured RAM claim.

Use the concrete delivery/transfer commands printed by prepare. Once the
delivery is ready, upload and submit its last completed version with:

python -m vl2_batch send --config batches/kaki_next.json --submit

Or combine preparation, upload and submission on future runs:

python -m vl2_batch run --config batches/kaki_next.json --submit

Without --submit, prepare never contacts the cluster; send only uploads.
Changing the project after prepare requires prepare again before send --config,
so an old frozen study cannot accidentally be submitted as the new one.
Authentication uses your normal SSH/SFTP connection; no credentials are stored.

On Biowulf the generated code/launch.sh plans and submits without requiring you
to invent or copy a run-ID placeholder. There is no local "vl2_batch launch"
subcommand. The generated NEXT_STEPS.txt and remote command contain concrete
paths. To inspect/approve a preflight manually, rerun that launch.sh with the
same --input-root, --archives and --output-root arguments, adding first
--preflight-report, then --approve --remaining after reviewing whole-job peaks.
An explicit --fit-memory-gib override must reflect those measurements, not CPU
count. Planning alone is available with --plan-only and submits no jobs.

What is reused
--------------
- Loaded physical sessions are cached independently from learning preparation.
- Prepared sensory/state histories are cached independently from fixed ideal
  reference values and from final fold assignment.
- Completed session entries are atomic and resumable. A failure on a later
  file does not discard earlier completed session work.
- Changing fitted model families, learning-gain bounds or SG persistence does
  not change the observed input histories. Compatible cached inputs can be
  reused without replaying the fixed ideal reference.
- Changing only CV seed/fold settings reassembles fold metadata, not beliefs.
- New raw data, native exports, SM3 artifacts or relevant preparation code
  invalidate the affected cache stages. Scientific preprocessing changes are
  never silently treated as compatible.
- Existing portable bundles can be adopted directly. They remain immutable;
  fitting uses exact held-out folds, never averages of fold parameters.

What still needs work on a genuinely new dataset
------------------------------------------------
Missing authoritative MATLAB histories cannot be invented. If the local
MATLAB launcher is unavailable, complete the generated/manual export step in
your working MATLAB and rerun prepare; cached completed sessions are retained.
The project's execution.matlab_mode controls this: auto tries one bounded
launcher for the missing caches, request only writes an actionable MATLAB
script, and cache_only never launches MATLAB. Failed startup is remembered so
repeated prepare commands do not repeatedly stall at sign-in. After fixing
MATLAB, either run the saved script yourself or explicitly set
execution.retry_matlab_startup to true for another automatic attempt. The
startup/total timeouts are configurable separately.
This does not fit SM3 automatically or infer missing two-target states by
assuming which target was tracked. One-target evidence follows the production
valid-on-screen gaze policy. Whole physical files remain the learning-reset
unit; internal reward-center jumps do not reset beliefs.

Missing history policy
----------------------
Default: error. A reward-history gap before retained outcomes stops preparation.
Explicit pause: uncovered whole trials supply no learning evidence for any
family, including the task-informed ideal observer. Later covered observations
remain scored. This is an incomplete-history approximation, clearly recorded
in the project, input bundle and report; original rewards/gaze remain archived.
Changing this choice is a scientific change, not merely an execution option.

Cluster submission and visible progress
---------------------------------------
The fast default groups equal-resource tasks into Slurm arrays. The standard
one-animal/seven-model/five-fold/three-start case represents 112 scientific tasks,
but normally needs only five submission calls: prepare, fixed readouts, fit
starts, winner/scoring and reporting. Progress is printed after each accepted
group rather than remaining silent until 112 individual calls finish.

All starts required by a selected model/fold must finish before a winner can
be chosen. Selection uses training objective only. Failed or missing starts
produce blocked scores, never a hidden selection from fewer starts.

To maintain one global configured GPU concurrency limit, fit arrays precede
score arrays; heterogeneous GPU resource groups are chained as necessary.
This coarse barrier reduces submission overhead but can delay partial scoring
until the slowest fit array finishes. Legacy individual submission remains an
option when early partial diagnostics are more important than quick setup.

Rerunning launch/submit skips compatible completed work and detects active
array elements. Do not manually launch a second submitter while the first is
active. An ambiguous scheduler response is not permission to blindly retry;
the durable submission intent and unique job name support safe recovery.

Resource and storage policy
---------------------------
Host RAM is a measured per-role setting, not CPU count times an arbitrary
multiplier. The supplied empirical example allocation is provisional; read its
measurement note and preserve headroom. New workloads should use representative
preflight unless a direct waiver is explicitly recorded for that project.
Memory overrides must be explicit and propagate through planning, sbatch and
saved allocation records.

Host RAM, GPU VRAM, persistent /data quota and allocated /lscratch are different
budgets. The shared portable inputs are retained once. Temporary staging and
JAX caches use scratch. Compact results/checkpoints and selected belief states
are retained; per-candidate copies and full time-by-grid map histories are not.
The local preparation cache is separate: it retains loaded and prepared stages
to make later batches fast, plus quarantined invalid stages for diagnosis.
Those local files still consume space; inspect their size before keeping many
cohorts. No automatic broad deletion is performed. Reuse one extracted delivery
on the cluster instead of creating timestamped copies for every retry.
Check current Biowulf limits and account allocations before large submissions;
the historical 56-GPU allowance is not a promise of current availability.
Before a real submission the launcher reads fresh batchlim and squeue output,
records account_snapshot.json, and stops if the limit/allocation check cannot
be read safely. Planning, preflight reporting and approval alone do not submit
or probe the scheduler. The configured cap is not a reservation of free GPUs.

No scientific defaults or running outputs are rewritten on resume. A delivery
freezes source/configuration identity; make a new delivery for a scientific
change rather than modifying a live run's code.

Optional transfer configuration
-------------------------------
Add a top-level remote object to the project to override login/root:
"remote": {"login": "zajkowskiwk@helix.nih.gov",
           "ssh_login": "zajkowskiwk@biowulf.nih.gov",
           "root": "/data/zajkowskiwk/vl2_batches"}
If the EXACT portable input bundle is already extracted on the cluster, add
"bundle": "/data/zajkowskiwk/your_existing_bundle" to that remote object.
The launcher checks its manifest identity; no large input archive is uploaded.
Otherwise archives use deterministic names, resumable SFTP reput, and one
shared extraction per input identity. A changed fit specification transfers
only its small new code/config archive, not another dataset copy.

The sender first checks the exact archive destinations over SSH to the transfer
host (normally Helix). Missing targets are created atomically without truncating
existing files. A temporary SFTP batch resumes only incomplete archives; complete
archives are checksum-verified and skipped. OpenSSH reput alone fails both for
missing targets and for files already complete. Existing frozen delivery scripts,
archives, inputs and scientific identities are not rewritten by this repair.
The extra transfer-host check can prompt for authentication before SFTP; final
submission uses the separate Biowulf login as before. A failed check/upload never
starts jobs. Do not run concurrent senders for the same delivery.

Versioning and verification
----------------------------
The shipped worker engine is validated-vl2-20261109-history-retry: the validated
2026-11-05 learning equations plus the 2026-11-06 history/sensory coverage fix
and the 2026-11-09 dependency-blocked scoring retry repair,
explicitly versioned and content-hashed in each delivery. It is not silently
replaced by whichever notebook modules happen to be on a later Python path.
Local preparation uses the project's notebook loaders; their source hashes
and native/SM3/raw identities are recorded independently. Existing environment
dependencies are reused, never upgraded while jobs are running.

Rejected SM3 blocks and learning history (2026-11-06)
--------------------------------------------------
Block inclusion and learning availability are independent. New preparation
automatically builds/reuses versioned, history-only SM3 sidecars for usable
trials in rejected blocks. Inference uses saved condition/population parameters
with zero rejected-block random effects; it never refits SM3 or creates new
likelihood outcomes. Physical file chronology and physical reward/refractory
timing are retained. Unknown observations are censored, not counted as omissions.
The strict coverage gate includes wholly missing zero-reward middle trials.
Sidecar dependencies enter the preparation identity. Old portable bundles and
running batches stay frozen: adopting an old bundle does NOT add the new history.
Prepare new inputs from source to use this change; fitting existing inputs only
reuses their original learning evidence. Do not overwrite a submitted delivery.

Expected cohort and retry safety (2026-11-09)
--------------------------------------------
An optional data.required_session_ids list records physical files that must be
included. Preparation stops if a required new file lacks predictions; it cannot
silently package only the older successfully processed sessions. Populate this
list when a batch explicitly includes newly acquired sessions.
Dependency-blocked tasks can resume after their prerequisites complete. Real
results still require exact scientific signatures, and existing completed fits
are never overwritten by dependency markers. New blocked records retain run,
task and signature identity. Legacy signatureless markers are accepted only
after exact task/dependency and frozen-run provenance validation. This repair
ships in new deliveries; already submitted code and inputs remain immutable.

Run local tests with your analysis interpreter:
python -m pytest vl2_batch/tests -q
Tests use tiny synthetic fixtures and mocked scheduler/SSH/MATLAB interfaces.
They do not submit cluster jobs. Actual cluster scheduling, authentication and
MathWorks licensing cannot be guaranteed by those local tests.
