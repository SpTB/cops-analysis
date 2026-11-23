R analysis workspace
====================

Open cops.Rproj in RStudio, or change the R working directory to this r/
directory. Each top-level analysis script sources setup.R. For interactive
helper use, first run source("setup.R"), then source the required functions.
These are exploratory scripts with selected dates, plot sections and in-memory
objects; run relevant sections after loading their inputs. They are not a
single unattended pipeline. Statistical formulas and scientific settings were
carried over from the original cops repository.

Portable paths
--------------

Set environment variables before sourcing a script or setup.R:

  Sys.setenv(COPS_R_DATA_ROOT = "/path/to/behavioral/csv/data")
  Sys.setenv(COPS_R_RESULTS_ROOT = "/path/to/analysis/results")
  Sys.setenv(COPS_MODEL_OUTPUT_ROOT = "/path/to/output/hmm")

COPS_R_DATA_ROOT defaults to r/data. Its structure includes ka_csv/, ly_csv/,
and example_data/ from the original R workspace. This can point into a
separately managed cops-data checkout without requiring a particular location.
COPS_R_RESULTS_ROOT defaults to r/results. New hardcoded plot destinations now
use this root; nested parent directories are created before export. Both roots
may be absolute or relative to the R working directory. An optional .Renviron
in this project can hold machine-specific choices; do not commit local paths.

COPS_MODEL_OUTPUT_ROOT has no automatic fallback. Set it explicitly for
hmm_explore.R, sm_batch.R, sm_pars.R, sm_pupil.R, sm_selection.R and sm_tracking.R.
It names the HMM directory containing tidSM/ and tidSM3/, not its parent output/
directory. These scripts need previously generated modeling exports such as:

  tidSM/processed/*trials*.csv and *chunk*.csv
  tidSM3/processed/*trials*.csv, *chunk*.csv, *pupil*.csv, *tracking*.csv
  tidSM3/fits/params/kaki_sm3_fitted_parameters.csv
  tidSM3/fits/params/lychee_sm3_fitted_parameters.csv

Those external modeling results are not produced by setup.R. Different scripts
use different subsets, and some exploratory sections select a particular file
index. Inspect that selection before interpreting results from a new run.

Historical day_summaries.R expects ka_days_13apr.csv and ly_days_13apr.csv at
the configured data root; these legacy files may need to be supplied from the
original export. may_sums.R additionally selects ly_csv/lychee_May16_day_trials.csv,
which is not present in the copied workspace. No substitute dataset is selected.

MATLAB table import
-------------------

functions/readmat_func.R uses MATLAB's exportCollectCoPsSessionSummariesForR.m
in this r/ directory. MATLAB must be available as `matlab` (or provide its path
through the helper's matlab argument). The input MAT file is supplied by the
caller; temporary CSV files are created under the system temporary directory.

Dependencies
------------

Package references in the preserved scripts/helpers include tidyverse, rlang,
purrr, readr, dplyr, ggplot2, scales, patchwork, ggthemes, lme4, lmerTest, ggpubr,
sjPlot, ggeffects, brms and wztools. Base/recommended R packages include stats,
utils, grDevices and grid. `showtext` is only mentioned in a commented optional
font section. Some exploratory scripts assume packages were loaded earlier in
the interactive session; load the packages needed by the selected section.
brms also requires its supported Stan toolchain. wztools is a personal/external
package used by day_summaries.R and must be provided separately. No dependency
versions are inferred or changed by this migration.

Migration notes
---------------

The source R repository remains untouched. One bare prose note in sm_tracking.R
was turned into a comment so the file parses. Legacy paths to another user's
Downloads, the old cops checkout and OneDrive output were replaced by the roots
above. Existing fit equations, dates, CV/scientific settings and seeds remain as
copied. RStudio workspace/history restoration is disabled so the project starts
without hidden objects from the source workspace.
