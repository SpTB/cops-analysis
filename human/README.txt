Human session QC and vector CCG
===============================

This workflow supports the native EyeLink human pilot recording format. Keep
raw MAT/EDF files unchanged, outside Git. Outputs belong under the project's
output/human/<subject>/<session> directory, separate from data/human/.

MATLAB R2023a+ with Signal Processing Toolbox is used for the established
plotCCG2 filtering/correlation code. No HMM or model fitting is performed.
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
