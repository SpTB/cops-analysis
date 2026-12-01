# cops-analysis

Analysis of behavioral data generated with cops-task: MATLAB preprocessing and
summaries, Python LQG/SM/VL2 modeling and notebooks, and the R analyses previously
kept in the separate cops repository.

The three projects have separate responsibilities:

- cops-task: experiment acquisition and hardware/runtime code. Its redundant
  cops_analysis tree was separated; the nine functions needed for the existing
  F9 gaze quicklook live in its own helpers/ folder.
- cops-analysis: preprocessing, modeling, statistics, plots, and analysis tests.
- cops-data: raw datasets and verified snapshots. The local human test-data
  snapshot is under data/human/ and is versioned with Git LFS.

This is a standalone Git repository. It does not import code from vsg or require
cops-task to be checked out to run the existing empirical analysis. A few optional
legacy simulation/rig inspection scripts under legacy/matlab still require the
acquisition tools. The six small MATLAB helpers shared with acquisition are
pinned copies from the legacy analysis version, with hashes in migration/.

## Start here

Open this folder as your analysis project. The extracted layout is intentionally
preserved:

- Root *.m and helpers/: MATLAB preprocessing, exporters, and summaries.
- lqg-main/lqg/: the existing LQG package; its LICENSE and package metadata remain.
- lqg-main/notebooks/: Python analyses, notebooks, and the reusable vl2_batch CLI.
- r/: the former cops R project, scripts, and functions; see r/README.txt.
- documentation/, materials/, poster/, plots/: supporting analysis material.
- legacy/matlab/: ancillary inspection and exploratory scripts from the vsg root.
- migration/: source commits, original dirty-file inventory, byte hashes, and
  verification results for this extraction.

For MATLAB, run setup_cops_analysis from this folder. It adds only the active
analysis folders to the current MATLAB session; it does not save a global path.
Use setup_cops_analysis(true) to include the optional legacy inspection scripts.

For Python on this Windows machine, a separate lqg-main/.venv was prepared from
the installed analysis packages. Select its Scripts/python.exe as your notebook
interpreter; it points at this checkout's lqg package. From the repository root:

    .\lqg-main\.venv\Scripts\python.exe -B -c "import lqg; print(lqg.__file__)"
    .\lqg-main\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider lqg-main/notebooks/test_cops_paths.py

Further validation results are recorded in migration/VALIDATION.txt.
The inherited environment is missing statsmodels' `formulaic` dependency;
see migration/python-environment-notes.txt before using formula-based analyses.
To recreate dependencies on another Windows machine with Python 3.11:

    python -m venv lqg-main/.venv
    .\lqg-main\.venv\Scripts\python.exe -m pip install -r requirements-environment.txt

The requirements snapshot records the source machine's installed versions, not
a universal CPU/GPU environment. WSL/Linux GPU environments need the matching
JAX platform installation; do not copy a Windows virtual environment into WSL.
If this folder is relocated again, run its environment's Python with
`tools/relocate_environment.py` to regenerate local console scripts.

Open r/cops.Rproj for R work, or set the working directory to r/ before sourcing
an R analysis. The R environment is not copied from interactive .RData sessions.

## Data, outputs, and compatible saved work

Raw data stays at its existing location. Python notebooks use COPS_DATA_ROOT;
the existing default is V:\lsr-nienborg\data\CoPs. Set this variable to an actual
readable CoPs root for another machine. MATLAB legacy scripts also expose their
own data/output arguments. No drives are mounted automatically.

The sibling cops-data repository now contains a byte-verified copy of the human
test recordings, including their participant/date/experimental hierarchy. Pass
project_root=Path.home()/"Documents/cops-data" to the human report pipeline and
set output_dir to the existing OneDrive or cops-results report folder. Its
README documents the layout and checksum verifier. Existing report defaults
continue to use the OneDrive project unless explicitly overridden.

Existing local example data, exports, .vl2_cache, immutable VL2 input bundles,
frozen deliveries, posterior/model artifacts, R behavioral data and results
were copied into the same relative locations here. These files are ignored by
Git; a future Git clone alone does not contain them. See
migration/source-manifest.json for the exact copied files. The source vsg and
cops folders remain intact. MRI volumes and interactive/editor/environment cache
state were excluded from the analysis content copy; the Python environment was
recreated separately. No raw network datasets or external OneDrive result trees
were copied or modified.

Stored absolute paths inside historical configs, checkpoints and manifests are
provenance and remain unchanged. Do not run an old submitted batch config as a
new project. Some old cache identities include absolute code paths; preserve the
old cache rather than rewriting its identity. Reuse a compatible copied portable
VL2 bundle explicitly with --inputs when starting a NEW project.

## Human pilot recordings

For a new Windows PC, follow [the setup PDF](human/setup_new_pc.pdf) or the
[editable instructions](human/SETUP_NEW_PC.txt). Install the CPU report runtime
with `python -m pip install -r human/requirements-report.txt`.

The standard entry point is `human/generate_report.ipynb` or
`python -m human.report_pipeline PARTICIPANT --project-root PATH_TO_COPS_DATA`.
The pipeline preserves original native EyeLink pixels and trial/calibration
identities; it produces QC, points-by-condition summaries, visibility-adjusted
trial trends, authentic five-fold held-out SM3 states, separate all-trial
parameter estimates, state-conditioned CCGs and downstream behavioral summaries.
Native-gaze-free completed trials remain in QC/points summaries and are excluded
from SM3/CCG; original raw records are unchanged. See [human/README.txt](human/README.txt)
for the full selection, timing, uncertainty and immutable-cache policies.

## New empirical VL2 projects

From lqg-main/notebooks, use the reusable workflow:

    python -m vl2_batch init --output batches/new_project.json --animal kaki --dataset rewSwitches
    python -m vl2_batch prepare --config batches/new_project.json

Edit the new project JSON before preparation: its scientific selection, data and
model-output roots, models, and role-specific resources must match the new work.
`vl2_batch/run.ps1` selects the local Windows environment; COPS_LOCAL_PYTHON can
override it. `prepare` does not submit jobs. See vl2_batch/README.txt for the
explicit send/submit commands and immutable-input reuse.

New projects require complete learning history and representative resource
preflight by default. Do not copy an old project's incomplete-history or direct
submission waiver. Check fresh Biowulf batchlim allocations before submission;
size host RAM from whole-job measurements with headroom. See AGENTS.md.

## Source history

The first commit is a new working-tree snapshot, including the uncommitted
analysis changes present on 2026-11-23. It does not import the acquisition or
large dataset history. Earlier history remains in the unmodified vsg/cops legacy repos;
migration/source-manifest.json records their exact commits and remotes. Only
portability fixes and the documented pre-existing R syntax fix differ from the
copied analysis source. No remote was created and nothing was pushed.


The task-side cleanup was checked with 57 hardware-free MATLAB regression
tests, including the existing F9 quicklook. Exact task-side originals are
archived under ignored local/ and indexed by
migration/cops-task-analysis-archive.json.
