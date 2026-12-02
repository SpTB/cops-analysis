Human session QC and vector CCG
===============================

One-page display timing report
------------------------------

Run from cops-analysis after installing human/requirements-report.txt:

  from human.generate_frame_report import generate_frame_report
  pdf = generate_frame_report(
      ["t005", "t006", "t007"], project_root="../cops-data",
      output_dir="../cops-results/human/reports", filename="t005-t007_frame_report.pdf",
  )

Pass a single subject ID, a list of subject IDs, or explicit raw session MAT
files via session_files=[path1, path2]. Both selectors can be used together.
Each recording gets its own row, including multiple recordings from one subject.
The CLI is python -m human.generate_frame_report t005 t006 t007. Use repeated
--session-file options for explicit recordings. The default destination is
frame_reports/frame_report.pdf under the current working directory.

The report presents VBL timing and photodiode timing separately on one page.
Optical decoding uses the saved binary patch code and native ADC signal. It
currently expects one code bit per refresh and approximately 500 Hz ADC sampling
as in the pilot data. Unusable timing is marked unavailable. The report can be
generated directly from MAT files in Python.

Standard participant report and notebook
---------------------------------------

Windows setup is in human/setup_new_pc.pdf (editable source
human/SETUP_NEW_PC.txt). For macOS and Linux, see human/setup_mac_linux.pdf
(editable source human/SETUP_MAC_LINUX.txt). To regenerate the macOS and Linux
guide, run python tools/build_human_setup_pdf.py --platform mac-linux.

Install the report-specific Python dependencies with:

  python -m pip install -r human/requirements-report.txt

Open human/generate_report.ipynb from the cops-analysis repository, or use:

  from human.report_pipeline import generate_report
  report_path = generate_report('t004')

Standard reports include only recordings with at least six completed and
scored main trials. This cutoff applies to explicit session_files as well.
Included recordings from the same participant on the same calendar date
form one session. Different days get separate fits/reports; the return value is a PDF
Path for one day or {ISO_date: Path} for multiple days. Select one explicitly
with session_date='YYYY-MM-DD'. Recording/trial boundaries, calibration epochs
and per-trial reward locations remain distinct within a daily session.

Both flat data/human/<participant> folders and dated hierarchies such as
<participant>/<date>/experimental/*.mat are accepted. Experimental task files
are authoritative for dated hierarchies; calibration companions are resolved
recursively outside that folder. Practice, EDF companions and logs are excluded.
All same-day recordings contribute eligible trials to one pooled analysis.
For included recordings, aborted attempts, one-target trials and recordings
with no eligible two-target trials are counted in the inventory. They are
excluded from SM3. Short recordings are listed in the plan's file exclusions.
Completed native EyeLink trials with no saved gaze stream also remain in QC
and points summaries, while the unobserved two-target trials are excluded from
SM3/CCG. No reward threshold is used to choose the model trials. Accuracy and
points trends retain their separate finite-outcome trial counts.

New reports use five-fold whole-trial CV plus a separate final all-trial fit.
The main parameter page shows the final all-trial estimates; CV fold variation
is a stability diagnostic, not parameter uncertainty. Time allocation uses
actual display durations and held-out filtered probabilities; switching uses
joint transition posteriors with explicit observed-adjacent support. Fitted
switch probabilities and inferred realized switching rates are distinct.

Defaults discover the project containing data/human and output/human. Set
COPS_PROJECT_ROOT or pass project_root=Path(...) if discovery is ambiguous.
Reports publish to output/human/reports/<participant>_report.pdf for one day,
or <participant>_<date>_report.pdf for multiple days. Supporting figures,
tables, source hashes and manifests are stored under reports/<participant>/
<report-version>/. Earlier report versions and scientific results are retained.
COPS_REPORT_OUTPUT_DIR and COPS_REPORT_CACHE_DIR (or output_dir/cache_dir)
override those locations; COPS_REPORT_ANALYSIS_DATE controls the report date.
PDFs, versioned supporting artifacts, and a notebook template snapshot are
also mirrored by default to Documents/cops-results/human/reports. Override
mirror_dir or COPS_REPORT_MIRROR_DIR; mirror_dir=False disables mirroring.
Each results root has a convenient generate_report.ipynb snapshot; the editable
source remains human/generate_report.ipynb in this analysis repository.
Set COPS_ANALYSIS_ROOT if a copied notebook cannot locate the source checkout.
Complete rendered versions are reused by hash without rebuilding. Tampered or
partial existing versions are preserved and rejected instead of overwritten.

  plan = generate_report('t004', dry_run=True)

The nonmutating plan lists raw files, duplicate resolution, same-day grouping,
trial counts and scientific stages to reuse/compute. Only compatible caches
with matching sources, scientific settings, trial mapping and hashes are used.
Completed fits must pass convergence checks before reuse/publication. Layout
or report-statistics changes do not refit SM3. Missing stages run the existing
MATLAB exporters and authentic CPU/Numba SM3 workflow; a fresh fit can take time.
No acquisition/legacy files or raw MAT/EDF recordings are changed.

The report order is coverage, clock quality, points earned by condition,
visibility-adjusted trial-number trends, two SM3 fit/parameter pages,
held-out tracking/non-tracking time and switching summaries, SM3-based CCG, illustrative native gaze, reward-nearer selection, tracking-state
gaze bias, validation details for each calibration epoch, and methods. Motion
coherence and target visibility are labeled separately; these pilot recordings
vary target visibility while saved motion coherence is 1.

Performance summaries use the frozen QC trial table and do not refit SM3.
Average fractional points are shown per background/target-count/visibility/
coherence condition, with trial counts and 95% whole-trial bootstrap intervals.
No-background one-target and two-target controls remain separate. Linear
tracking-error and points trends use completed/scored noisy two-target trials,
categorical recording/block/condition baselines and within-recording HAC
standard errors (three adjacent analyzed-trial lags; lag 1/5/8 sensitivities).
Main-trial number preserves intervening controls and resets per recording.
Accuracy is native-gaze median distance to the nearest displayed target,
independent of SM3 labels. These are within-participant descriptions.

Selection uses held-out filtered strict-MAP tracking labels and separately
detected target-entry events. Events enter exactly one zone from outside at
onset to inside at landing; this does not establish uniquely targeted landings
or behavioral intent. Native detector settings are fixed and documented, with
all exclusions/denominators exported. The primary event definition is retained
alongside an explicitly separate peak-speed <=1000 deg/s sensitivity; that is
an operational QC check, not a validated physiological cutoff. Tracking bias
is signed native gaze error relative to the current tracked target projected
toward reward, with screen-center and geometric reward-specific controls;
there is no latency correction or causal interpretation.

Numerical/report Python 3.11+ needs NumPy, SciPy, pandas, Matplotlib and joblib. The
notebook additionally needs Jupyter/ipykernel (nbformat/nbclient for automated
execution). PDF rendering needs ReportLab and Pillow; the pipeline probes the
selected/current Python and the optional Codex bundled PDF runtime. Override
python_executable, pdf_python or matlab_executable when needed. MATLAB R2023a+
and Signal Processing Toolbox are needed only for missing export stages; the
existing analysis environment supplies the fitting dependencies.

Frozen sidecars retain historical absolute input paths as provenance. The
pipeline passes the current verified input path explicitly when rebuilding
CCGs or behavioral exports, requiring the original input SHA-256 to match.
Relocated scientific caches resolve files and analysis code by recorded hashes
without rewriting sidecars or depending on temporary preparation folders.

Legacy standalone entry points
-----------------------------

This workflow supports the native EyeLink human pilot recording format. Keep
raw MAT/EDF files unchanged, outside Git. Outputs belong under the project's
output/human/<subject>/<session> directory, separate from data/human/.

MATLAB R2023a+ with Signal Processing Toolbox is used for the established
plotCCG2 filtering/correlation code. The initial QC workflow does not fit a model;
the optional SM3 workflow below estimates tracking states separately.
The new native gaze branch uses tracker/PTB timestamps and per-trial optional
pixel corrections; analog output compatibility was checked separately.

From the cops-analysis root in MATLAB:

  addpath(pwd, fullfile(pwd,'helpers'), fullfile(pwd,'human'));
  results = runtests('testReconstructEyePxNative.m');
  assertSuccess(results);
  export_human_session_qc('FULL_SESSION_MAT_PATH', 'OUTPUT_DIRECTORY');

The output directory must be outside the raw input folder. The exporter
requires completed scored main trials, native EyeLink data, consistent native
sampling matching the existing CCG preprocessing rate, and no clock gaps beyond
its explicit guard. A mismatch stops execution instead of silently changing
sample rates. General heterogeneous clocks require a separate processing path.

Figures, trial-bootstrap intervals and the PDF:

  python human/build_human_qc_report.py OUTPUT_DIRECTORY --subject t002 --pdf-python PYTHON_WITH_REPORTLAB

The first Python needs numpy, pandas and matplotlib; the PDF Python needs
reportlab and Pillow. They may be the same environment if all packages are
installed. The generated report is currently scoped to this pilot's protocol
and 2026-11-24 evaluation; review narrative assumptions before applying it to
another protocol/session. The report builder validates plotted means against
exported plotCCG2 means before drawing whole-trial bootstrap intervals.

Saved coherence vs target visibility
-----------------------------------

The requested comparison uses the recorded target_visibility conditions
0.6,0.7,0.8,0.9,1.0; T.coherence is a separate motion variable fixed at1 in this
recording. Background=-1 trials form a separate no-background reference.
Pre/practice trials do not enter the main CCG comparison.

CCG interpretation
------------------

The main view selects the geometrically closer target once per trial. This
is a selection-conditioned proxy, not an inferred tracking state. Fixed
canonical initially-left/right target controls and an unfiltered sensitivity
are exported. No monkey-specific reward threshold, HMM sidecars, learned
attention labels, or per-session cross-validation is assumed.

The existing plotCCG2 implementation uses actual frameStep/flip_info mapping
and then collapses to target steps. Clock offsets are explicitly zero. Gaze
is filtered at2Hz in the primary view, with no blink interpolation or saccade
removal. Chunks use the established minimum0.1s rule, and trial means receive
equal weight. Positive lag means gaze follows the target. The lag grid is
about33ms, and filtered maxima are not physiological latency estimates.

There are1000 deterministic whole-trial bootstrap resamples within condition
(seed20261124), giving pointwise95% descriptive intervals for one session.
No population inference or reward-switch learning fit is made.

Provenance and validation
-------------------------

provenance.json records input/source hashes; generation_provenance.json records
report code and package versions. trials.csv retains original trial IDs and
quality flags; ccg_trials.csv retains per-trial curves; ccg_bootstrap.csv is the
plotted interval table. Eight native/analog regression tests and20 before/after
analog parity cases passed. The latter comparison used a transient finite-vector
range compatibility function because this machine lacks Statistics Toolbox;
that test support is not part of the deployed workflow or data computation.
The production finite-time spread guard uses max-min, mathematically identical
on its already-validated finite vector, without the optional toolbox.

Optional held-out SM3 states
---------------------------

For an all-two-target pilot, use the existing distance-gated three-state
model directly. The animal/day workflow requires one-target calibration.
Analyze sessions separately by default; use the explicit pooling workflow
below when a shared fit across sessions is requested. States identify the canonical
initially-left target, initially-right target, or non-tracking; identities
stay fixed when targets cross. No raw MAT file is edited.

1. Freeze inputs in MATLAB, using the paths set above:

  export_human_sm3_inputs('FULL_SESSION_MAT_PATH', 'MODEL_INPUT_DIRECTORY');

The export retains original trial and step identifiers, actual frame timing,
standard 5Hz gaze preprocessing and all valid observations. Degree conversion
uses the saved display geometry. Hashes bind the input to its raw source.

2. From the analysis Python environment (lqg-main/.venv on this machine):

  python human/fit_human_sm3.py --input MODEL_INPUT_DIRECTORY/session_model_inputs.mat --raw-source FULL_SESSION_MAT_PATH --output FIT_DIRECTORY --expected-trials MAIN_TRIAL_COUNT --expected-conditions CONDITION_COUNT --n-folds 5 --cycles 128 --maxiter 160 --starts 3 --all-trial-fit

Whole-trial folds are balanced within each background/visibility cell.
The default is five whole-trial folds. Conditions with fewer than five trials
can have empty held-out cells in some folds; every training fold must still
contain support for every condition. Empty test cells contribute no score.
Sparse condition-specific estimates remain weakly supported. Do not duplicate
trials or drop conditions to create folds. Use a separate --all-trial-fit for
final parameter estimates; validation and CCG states remain held out.
All sensory, motor, latency, switching and hazard parameters are learned from
the training trials. Optimizer starts are selected separately for each fold
using training likelihood only. The two-state container is initialization;
all exported probabilities come from the fitted three-state model.

Inspect fit_diagnostics.json and optimization_history.json before accepting a
fit. Iteration limits do not establish convergence. For a longer run, preserve
the existing directory and add --folds FIT_DIRECTORY/folds.csv with a NEW output
directory. Configuration, folds and scientific source hashes are immutable
within each fit directory. Checkpoints are local trusted joblib artifacts.

3. Generate CCG tables in MATLAB:

  export_human_sm3_ccg('FULL_SESSION_MAT_PATH', 'FIT_DIRECTORY/heldout_predictions.mat', 'STATE_CCG_DIRECTORY');

4. Generate figures with numpy, pandas, scipy and matplotlib:

  python human/build_human_sm3_plots.py --input STATE_CCG_DIRECTORY --fit FIT_DIRECTORY --output FIGURE_DIRECTORY

The primary figure uses held-out filtered strict-MAP states. Non-tracking,
ties and missing states are excluded; gaps are not bridged. A separate
smoothed-state figure conditions on future gaze. CCG gaze remains filtered
at 2Hz, with the same step timebase, minimum chunk duration and whole-trial
aggregation as the initial QC. Occupancy tables retain raw MAP assignments
before short tracking runs are removed, and report retained CCG support.

These are descriptive state-conditioned associations. State inference uses
the same gaze, and zero-phase gaze filtering introduces lookahead even for
filtered posteriors. Cross-validation prevents fitting on the held-out trial;
it does not make state selection independent of gaze or establish a neural
latency. Trial bootstrap intervals hold fitted parameters and state estimates
fixed; they do not propagate model-fitting or state-label uncertainty.
Shared parameters without one-target calibration can be weakly
identified in this small pilot. Hazard difficulty slopes have imposed signs;
a monotonic occupancy trend is not an unconstrained model discovery.

Explicit pooling across human sessions
-------------------------------------

pool_human_sessions builds a derived analysis-only MAT from an explicitly
ordered list of compatible recordings. It selects main trials, requires each
to be completed/scored, and assigns unique analysis IDs with a CSV/JSON mapping to
each source session and original trial index. Every trial's gaze, calibration,
reward center, target positions and clocks remain unchanged. Trials remain
independent sequences; there is no HMM transition across trial/session gaps.
Checked global geometry, timing, sampling and mask settings must agree.
Original raw files and completed separate-session analyses remain unchanged.

From MATLAB, using NEW output directories outside raw data and the Git tree:

  pool_human_sessions({'FIRST_RAW_MAT','SECOND_RAW_MAT'}, 'POOLED_SOURCE_DIRECTORY', {'first','second'});
  export_human_sm3_inputs('POOLED_SOURCE_DIRECTORY/pooled_session.mat', 'MODEL_INPUT_DIRECTORY');

Verify the pooled arrays against the compatible frozen session inputs before
fitting. The pooling manifest binds all source hashes and the derived MAT.
The existing input/fit sidecar's rawSourcePath/rawSourceSha256 field names then
refer to this analysis-only derived MAT; the pooling manifest retains the
actual raw recording paths/hashes. Do not treat it as an acquisition recording.

Prepare folds balanced by condition and source session where possible:

  python human/prepare_human_pooled_folds.py --input MODEL_INPUT_DIRECTORY/session_model_inputs.mat --mapping POOLED_SOURCE_DIRECTORY/pooled_trial_mapping.csv --output MODEL_INPUT_DIRECTORY/pooled_folds.csv --n-folds 5 --seed 20261124

Pass --folds MODEL_INPUT_DIRECTORY/pooled_folds.csv and the measured combined
trial/condition counts to fit_human_sm3.py. Use the same fitting settings and
convergence review above, then export_human_sm3_ccg with the derived pooled MAT
as its first argument. build_human_sm3_plots.py accepts --session-label to put
the participant and pooled session identity on each figure.

This fits shared parameters across the included recordings. Five-fold CV
holds out whole trials within those sessions; it does not test generalization
to a new session. Reward locations/calibration/timing can differ per trial and
must stay visible in provenance. The pooled CCG gives equal weight to trials,
so source-session proportions can differ by condition. Whole-trial bootstrap
bands condition on the included sessions and fixed fitted states/parameters;
they do not estimate between-session or between-person variation.

Repeating QC for another session
-------------------------------

The QC builder accepts --subject, --session-label and --analysis-date so titles
and findings describe the actual session. Supply a sibling timing report with
--timing-summary PATH_TO_TIMING_SUMMARY_JSON. The raw-source hash must match.
The report derives phase counts, geometry, cadence, calibration, reward blocks,
condition counts and descriptive findings from the exported session tables.

When a session uses multiple calibration periods, supply the matching EyeCal
MAT files explicitly as an optional third MATLAB argument:

  export_human_session_qc('FULL_SESSION_MAT_PATH', 'OUTPUT_DIRECTORY', {'FIRST_EYECAL_MAT', 'SECOND_EYECAL_MAT'});

Calibration epochs are matched by saved native calibration timestamps. The
extra validation files supply validation summaries only; gaze reconstruction
continues to use each trial's saved eyeCal. validation.csv describes the final
embedded validation; calibration_validation.csv and calibrationEpochs retain
the distinct matched periods and trial membership. Missing validation remains
explicitly unavailable instead of being borrowed from an unrelated session.


Recorded timing distributions
-----------------------------

Run from cops-analysis with NumPy, SciPy, pandas and Matplotlib available:

  python human/build_human_timing_report.py "path/to/session.mat" "path/to/new/timing-output"

For the t002 pilot, optional regression guards are:
  --expect-main-active 101470 --expect-main-late 9295 --expect-main-missed-slots 10657

The script reads the original MAT file and verifies its SHA256 again after
analysis. It exports timing/indices only, not gaze samples or free text. It
refuses an output directory inside the raw-data directory and preserves an
existing completed timing report by requiring a new destination.

Outputs include timing_distributions.png/.svg (primary),
timing_localization.png/.svg (late events and schedule recovery), detailed
flip_intervals.csv, go_step_transitions.csv, target_first_onsets.csv,
timing_by_trial.csv, timing_quantiles.csv and two refresh-multiple tables.
The refresh-multiple table reports separate percentages of all main active
intervals and of late intervals. timing_summary.json records definitions,
raw/code hashes, counts and quantiles.

Scopes are explicit: all saved sync-active intervals, completed-main
sync-active, GO-only, and GO-and-sync-active. The t002 reference 9,295 late
intervals / 101,470 active intervals uses completed/scored main trials.
An interval is late if it exceeds 1.5 times that trial's saved sync IFI.
10,657 missed refresh slots is a separate quantity and is not a count of
lost target steps. These are PTB/VBL software timestamps; the flat diode
channels do not provide independent physical-onset verification.

Target onsets use the first GO frame recording each saved frameStep value.
The first target can already be present before GO. The interior target
intervals, effective rate and schedule drift therefore start at the first
newly advanced GO target (step 2 in t002), through step 540. The nominal
30-Hz schedule is anchored there. Repeated frameStep values on adjacent
refreshes are ordinary target holds. Zero skipped steps does not establish
uniform timing: short/long intervals and subsequent schedule recovery can
coexist with an overall rate close to 30 Hz.
