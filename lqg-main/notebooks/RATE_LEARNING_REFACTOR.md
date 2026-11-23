# Associative value learning: physical-rate and spatial-grid refactor

## Scope and motivation

The initialization audit showed that the old raw field amplitude, field-to-rate
multiplier, and learning rate were not independently interpretable. In addition,
normalizing a spatial cue to sum to one while initializing every cell to one made
the size of an update depend on the number of grid cells. Larger apparent PH eta
separation after changing these settings did not by itself establish better
learning, better calibration, or successful parameter recovery.

This refactor separates physical reward expectation from learning gain, fixes
the quadrature convention, and exposes two prediction-error formulations for a
matched comparison. Initial expected reward rate remains **0.5 per second**.
It does not add a fitted initial-rate or prior-confidence parameter.

The feature is versioned: `associative_update='legacy'` preserves the previous
recurrence and numerical grid; `rate_local` and `rate_shared` select the new
conventions. Existing saved results are not silently reinterpreted or refitted.
The implementation covers the audited simulation, replay and within-family
recovery machinery for positive evidence, RW, PH and dual-timescale learners.
It does not silently replace the separate empirical `vallearn_joint` learners.

## 1. Stored field and units

For the rate modes, the stored field is directly

\[
R_j=R(c_j), \qquad [R_j]=\mathrm{s}^{-1}.
\]

A flat initialization has `R_j = 0.5` at every location regardless of grid size.
For a deliberately nonflat prior, the prior is peak-normalized before multiplying
by 0.5; in that case 0.5 is the peak initial rate, not the domain average.

There is no additional raw-field-to-rate multiplier in the rate modes. The rate
field is clipped to `[1e-9, 30]` per eligible second as a numerical/model bound.
The upper limit does **not** imply that 30 releases per active second are possible:
the task's 0.25-second dead time is separate. For a constant eligible-time hazard
lambda, adding fixed dead time gives an active-time rate approximately
`lambda / (1 + 0.25 * lambda)`, bounded above by four releases per second.

The alpha parameters now express **effective rate-update gain**, not a fraction
of a spatial probability replaced on each trial. Their numerical `[0, 1]` range
is a chosen gain range, not a mathematical probability constraint. Results with
old alpha values cannot be relabeled as new alpha estimates.

### Reference-grid gain matching

For identical cue masses on the identical old grid, exact physical update matching
between an unclipped old local recurrence and a new local recurrence requires

\[
\alpha_{\rm new}
=\alpha_{\rm old}\,s_{\rm old}\,\Delta A/A_0.
\]

Here `s_old` is the old multiplier, `Delta A` the reference-grid cell area, and
`A0 = 1 deg^2`. This algebraic check deliberately holds cue quadrature fixed.
It is separate from the new Gaussian-integration and grid-geometry changes.
Reusing the same numeric alpha without this compensation is a different gain.

## 2. Spatial quadrature and credit

Rate-mode grids contain equal-area **cell centers** tiling the same square screen
domain. Legacy grids retain their original endpoints. Sensory Gaussian mass in
each rate-mode cell is calculated by integrating its two-dimensional Gaussian
over that cell and normalizing over the displayed domain:

\[
q_{t,j}=P(X_t\text{ is in cell }j\mid\text{sensory information}),
\qquad \sum_jq_{t,j}=1.
\]

This uses the SM3-derived uncertainty; it does not broaden uncertainty to half a
grid spacing. Cell probabilities are appropriate for taking an expectation of a
rate, whereas update credit must be represented on a fixed physical scale:

\[
K_{t,j}=A_0q_{t,j}/\Delta A,\qquad A_0=1\ \mathrm{deg}^2.
\]

`K` is dimensionless. The reference area is a fixed unit convention, not a fitted
width, confidence, or learning parameter. Multiplying `A0` by a constant and
dividing the learning gain by the same constant leaves the update unchanged.

The credit trace uses the existing exponential eligibility rule:

\[
E_{t+dt,j}
=e^{-dt/\tau}E_{t,j}+(1-e^{-dt/\tau})K_{t,j}.
\]

It resets **after** a reward update. The pre-reset trace assigns credit for that
reward; resetting before the update would erase the evidence being credited.
The trace, field, and PH associability do not collect omission evidence during
the fixed refractory interval. Trial boundaries retain the specified trace reset.

Finite grid results need not be identical. The goal is convergence to the same
continuous model as resolution increases. Very narrow cues remain underresolved
on coarse grids even when their integrated probability mass is accurate: a
piecewise-constant learned field cannot represent arbitrary subcell structure.

## 3. The two prediction-error formulations

Let `dN_t` be one at a release onset and zero otherwise, `a_t` PH associability,
and alpha the learning gain. A reward is one event, not 250 ms of repeated events.
The common current-cue prediction is

\[
\lambda_t=\sum_jq_{t,j}R_j.
\]

Both rate modes use this common pre-update prediction to drive PH surprise. Their
**field error** differs:

\[
\begin{aligned}
\text{rate_local:}\quad dR_j
  &=\alpha a_tE_{t,j}(dN_t-R_jdt),\\
\text{rate_shared:}\quad dR_j
  &=\alpha a_tE_{t,j}(dN_t-\lambda_tdt).
\end{aligned}
\]

The local formulation asks every eligible location to match its own expectation.
The shared formulation first predicts the one observed reward stream from the
current sensory cue, then uses eligibility to distribute the shared error.
Neither field is automatically a Bayesian posterior over reward-center location.

The positive-evidence-only family deliberately omits the negative term. Its
rate-scaled field is therefore cumulative positive evidence, not generally a
calibrated reward-rate estimator. It can share the initializer, spatial units,
credit convention, and behavioral readout without gaining omission learning.

For PH, the unchanged one-second outcome convention converts the common rate to
reward and omission surprise:

\[
S_{\rm reward}=e^{-\lambda_tT},\quad
S_{\rm omission}=1-e^{-\lambda_tT},\quad T=1\ \mathrm{s}.
\]

The reward uses the pre-event field and pre-reset trace. The new-mode omission
prediction is evaluated before the omission update; an outcome should not change
the expectation used to judge its own surprise. Legacy retains its previous order
and trace-weighted expectation for reproducibility.

### Nontracking

There is no current tracking opportunity in N: `q_t = 0`, hence `lambda_t = 0` in
the shared formulation. A residual trace can still receive positive credit if a
delayed release occurs. Local omission updates can decay a residual eligible field
in N, while shared omission updates are zero there. That is a real formulation
difference to inspect, not a numerical discrepancy to hide.

### What shared error does not fix automatically

The task uses point accumulation and refractory timing, not a stationary Poisson
reward generator. Even with a shared prediction error, eligibility may be higher
when releases occur than during the rest of eligible exposure. Under a constant
cue and approximately constant associability, the learned prediction can approach

\[
R^*\approx
\frac{\sum_{\rm events}E(t)}{\int E(t)dt},
\]

not unweighted `number of releases / eligible time`. PH associability adds another
weight. Shared error separates prediction from credit but does not guarantee
unweighted reward-count calibration or solve eta identification. Predictable
eligibility need not cause this bias under a correctly specified Poisson hazard;
the task's structured reward timing matters.

## 4. Behavioral readout

The common behavioral readout retains a normalized spatial preference map

\[
b_j=R_j/\sum_kR_k.
\]

Its sensory overlap is corrected for physical cell area:

\[
V_i=\frac{\sum_jb_jq_{i,j}}{\Delta A}.
\]

This is a relative spatial-preference overlap, with units `deg^-2`; it is not an
absolute reward-rate prediction. `lambda = sum(q * R)` is the absolute prediction.
Both local/shared modes use the identical readout and value-difference scaling.
The corresponding readout gain has a chosen unit convention. It must not be
silently compared with an old per-cell overlap scale as if units were unchanged.

For a flat map, the rate-mode overlap is exactly `1 / screen_area` at all grid
sizes. Smooth maps should converge with increasing grid resolution. Keeping this
readout common avoids confusing a learning-rule change with a choice-rule change.

## 5. Acceptance tests and comparison design

### Exact invariants

- Legacy grid, initializer, trace, behavior, and recovery remain unchanged when
  no new mode is selected.
- Flat initial expected rate is exactly 0.5/s for every tested grid.
- Gaussian cell masses sum to one, including boundary-truncated and narrow cues;
  fine-cell masses aggregate to the corresponding coarse-cell probabilities.
- NumPy simulation, NumPy replay, and JAX replay agree for the same history, mode,
  parameters, reward timestamps, and refractory periods.
- A simulated generating trace agrees with replay at its own parameters.
- Reward updates use pre-reset eligibility, and forced omissions during refractory
  periods change neither values nor associability.
- Reference-area/gain changes and legacy physical-gain compensation have their
  stated algebraic invariance when quadrature and inactive bounds are held fixed.
- JAX gradients agree with finite differences away from clipping boundaries.
- Checkpoint/cache identities distinguish legacy/local/shared, grid quadrature,
  reference area, and field bounds.

### Convergence and stress tests

- Compare grids spanning at least 21, 31, 61, and 81 cells per dimension for smooth,
  well-resolved cues. Compare maps after a common physical-space interpolation,
  as well as directly comparable rates, target values, and transition predictions.
- Separately test boundary cues, very narrow cues, trial-start resets, N intervals,
  within-step releases, and the exact onset/offset of refractory intervals.
- Record floor/cap hits and clipped update magnitude. Check time-step convergence:
  a grid-invariant density can still expose an unstable explicit Euler update.
  A sufficient local omission condition is approximately
  `alpha * a * max(E) * dt <= 1`; narrow cues may require smaller update steps.
- Treat spatial convergence, time-step convergence, and exact backend parity as
  distinct requirements; passing one does not imply the others.

### Scientific comparison

1. Hold initial expected rate at 0.5/s and use matched physical gains/readouts.
2. Replay identical saved observations under legacy/local/shared. These are
   conditional counterfactual predictions, not independently generated recoveries.
3. Use controlled Poisson and regular/threshold-like reward schedules. Compare
   predicted release counts, timing, field adaptation, surprise, and clipping.
4. Measure eta contrasts at fixed gain and again after gain profiling. Large
   fixed-gain differences that disappear after profiling do not identify eta.
5. If the contract/convergence tests pass, perform separate matched closed-loop
   simulations and recover generating alpha/eta within each formulation. Include
   several generating gains, eta levels, and random histories.

At `eta = 0` with initial associability one, PH reduces exactly to RW at the same
gain. This family intersection should remain exact. It is not reasonable to
require family identification at that intersection, and a broad eta profile near
it can be a genuine model-identifiability result rather than optimizer failure.

Larger transition KL, faster center movement, or larger reward surprise alone is
not evidence that a formulation is better. Interpret these together with reward
calibration, held-out behavior, parameter recovery, optimization diagnostics, and
the known limitations of the reward-timing approximation.

## Validation status

Independent helper contracts: **9 passed** (`test_vlrate_contract.py`). They cover
physical screen area, flat expectation, legacy initialization, gain conversion,
reference-area units, exact Gaussian mass aggregation, narrow cues, batched cues,
and convergence against an analytic Gaussian expectation.

Checkpoint/cache isolation: **13 passed** (`test_vlrate_checkpoint.py`) without
simulating or fitting a history. New rate modes reject legacy results even when
legacy-resume compatibility is enabled. Their checkpoint identity includes the
schema, mode, and full semantic configuration. Changes to reference area, rate
bound, readout scale, or schema cannot silently resume an incompatible result.
Independent-session simulation caches can still reuse existing sessions when
only the requested session count or scoring likelihood changes. The completed
checkpoint loader keeps different modes/configurations separate and can filter
them explicitly using `associative_updates=('rate_local',)`.

The full `test_vl*.py` suite passed **151 tests** in 53.991 seconds on CPU float64.
This includes independent NumPy/JAX generation and replay, eight gradient
checks, refractory and nontracking cases, bounds, physical quadrature, legacy
behavior, bounded-cache parity and checkpoint isolation. Unchanged data-loader
dependencies were resolved from the active project because the worktree is
partial. Writable JAX and Numba cache directories are required for sandboxed
tests. These numerical tests do not establish parameter identifiability.
An additional **57 tests passed on the existing WSL CUDA GPU**, also in float64,
including cross-engine recurrence/gradient checks and actual-delay alignment.
GPU verification took about 22 seconds including setup; the scientific recovery comparison below
uses CPU float64 consistently, rather than mixing numerical precision across
formulations.

Task-informed ideal/change-point observers are isolated from these associative
options. Mixed-family configurations cannot silently change their grid, sensory
width, field metadata or default alignment. Explicit alignment migration remains
available. Six additional scope tests check this without a large fit.

### Using the implementation

Open `0.2.11.rateLearningValidationVL2.ipynb` and run its cells to load the saved
tables and figures. All expensive `RUN_*` flags default to `False`. Saved data
are under `output/simulation/phRateValidationVL2`, with relative paths recorded
in `validation_manifest.json`; no original session reload is needed for plotting.

For a new simulation/recovery design, use the shared configuration helper rather
than changing only simulation or only replay:

```python
import vlrate_validation as validation
local_config = validation.rate_configuration(base_design, 'rate_local', initial_rate=.5)
shared_config = validation.rate_configuration(base_design, 'rate_shared', initial_rate=.5)
```

This copies the design, matches simulation/replay settings, converts the readout
scale once from the reference grid, and requests actual-simulator alignment.
Direct simulator/replay APIs also expose `associative_update`,
`associative_reference_area_deg2` and `associative_max_rate_per_s`; their default
remains legacy for backward compatibility. Do not mix old and new alpha units
when using those APIs directly.

### Spatial convergence

In the imposed exposure experiment at gain 0.5 and eta 0.5, the relative RMS
difference between 31 and 61 grids was:

| Quantity | Legacy | Rate local | Rate shared |
| --- | ---: | ---: | ---: |
| Model expected rate | 7.25% | 0.83% | 0.97% |
| Spatial preference density contrast | 292.57% | 3.94% | 4.44% |

Each comparison uses the finest grid's RMS as its denominator. The old
preference contrast becomes much smaller on finer grids, making its relative
error particularly large. The rate modes converge to the same physical-scale
model rather than becoming exactly identical at finite resolution. At gain
0.5 neither rate mode reached a field bound. Shared gain 1 reached the lower
bound in some controlled intervals; the saved summaries report its clipped
spatial update integral rather than excluding those cases.

A second check replayed one full saved SM3-calibrated history at gain 0.5,
eta 0.5 and grids 21/31/61. Between 31 and 61, local/shared preference-contrast
relative RMS differences were 2.40%/3.13%, while transition-probability RMS
differences were 0.000188/0.000297. Conditional expected transition KL totaled
0.452/1.174 nats over that history. Predicted release counts were stable across
grids, and neither field hit a bound. Fine-grid precision can therefore matter
when likelihood profiles differ by only about one nat, although grid mismatch
cannot explain poor recovery when generation and fitting use the same grid.

### Matched history controls

Nine unchanged legacy-generated histories were replayed under 135 combinations
of convention, eta and gain control. At the same numerical alpha, mean
conditional eta 0.1-versus-1 KL was 0.161 nats/history for legacy, 1.751 for local
and 2.152 for shared. After matching the legacy physical learning gain, local
and shared contrasts were only 0.176 and 0.214 nats/history. Most of the apparent
increase at the same numeric alpha is therefore attributable to the change in
gain units, not a demonstration that the new formulation identifies eta better.

Mean predicted/observed count ratios across the tested histories and eta values
were 1.051 for legacy, 1.143/1.149 for the same-alpha rate modes, and 1.008/1.011
for the gain-matched rate modes. These are counterfactual predictions on old
observations, not empirical reward fits or new-generative recovery scores.
They illustrate why surprise and transition separation must be interpreted
alongside calibration. The behavioral contrast reached its optional clip more
often at the stronger, same-numeric new gain; clipping is recorded in the
results and is not treated as additional evidence of better learning.

### Candidate independent computation

Gaussian cell masses are separable: one CDF calculation along each grid axis
replaces a redundant CDF at every two-dimensional location. Replay can cache
those two axes once because sensory evidence is fixed across learning-parameter
candidates. The default retained-cache budget is 256 MiB shared across sessions;
`associative_cue_cache_mb=0` disables it. Above the budget the replay computes
the same masses on demand. It never caches a full time-by-spatial-location map.
Cached and uncached diagnostics agree within the same numerical tolerances.
CPU recovery jobs can run independently; a shared GPU uses one worker.

### Matching the actual behavioral delay

The JAX simulator reads its fixed delay buffer before appending the current
value evidence. Its effective delay is therefore the nominal latency plus one
state interval. NumPy appends before indexing its history and uses the nominal
latency. The generic recovery scorer previously used the nominal delay for both.
At a 30-Hz state grid this mismatched JAX generation by 33.3 ms.

New rate-mode recovery matches the generator's recorded `readout_delay_steps`.
For older histories without that field, backend metadata determines whether the
extra interval is present. `transition_alignment='simulator'` requests this
explicitly; `legacy_nominal` retains old scoring for reproducibility. Legacy
configurations without an alignment setting keep their historical convention.
This fixes scoring rather than changing or relabeling the generated history.
Corrected scoring and old nominal scoring use different checkpoint identities.

An independent full-history check compared all 145,800 transition intervals
against the actual JAX FIFO reference. Probabilities matched within 1.11e-16,
and total NLL agreed with a manual probability lookup within 7.3e-12. An abrupt
evidence test also checks nominal zero delay, which must still incur one frame
in the existing JAX buffer. Preliminary recovery banks scored with nominal
alignment were excluded and recomputed; the fixed-history and grid results
already used the correct FIFO and remain valid.

### Independent reward-timing control

An imposed stationary sensory cue (SD 0.75 degrees, grid 21) was replayed for
3,000 seconds per history, evaluating the final 1,500 seconds. Initial rate was
0.5/s; eligibility tau 0.9 s; refractory period 0.25 s; PH eta was zero, making
this an RW-equivalent check of credit and reward timing, not eta recovery.
Gains 0.05 and 0.5 were tested under both rate formulations. Regular releases
occurred every 2.25 active seconds, yielding a 0.5/s eligible-time rate. The
matched stochastic control used exponential eligible-time waiting intervals
with mean two seconds plus the fixed dead time, with three random seeds.

At gain 0.5 and update step 0.1 s:

| Schedule | Observed eligible-time rate | Local predicted rate | Shared predicted rate |
| --- | ---: | ---: | ---: |
| Dead-time Poisson, mean across 3 seeds | 0.496934 | 0.498316 | 0.498486 |
| Regular releases | 0.500281 | 0.723056 | 0.724328 |

The regular-schedule increase persisted when the update step was reduced:

| Update step | Local predicted regular rate | Shared predicted regular rate |
| --- | ---: | ---: |
| 0.1 s | 0.723056 | 0.724328 |
| 0.025 s | 0.742423 | 0.743857 |

The theoretical small-gain, constant-associability credit-weighted limit for
this regular schedule is 0.744558/s, not the unweighted 0.5/s. The finer-step
results approach that limit. Thus, the regular-schedule effect is not removed
by shared error and is not just a coarse-time integration artifact. Conversely,
the matched Poisson check is approximately count-calibrated. This supports the
interpretation that the relationship between eligibility and the task's reward
timing must be evaluated separately from units and grid corrections.

All regular cases had zero clipping. Shared gain-0.5 Poisson histories had some
cumulative lower-bound clipping (mean raw-cell L1 0.1243 over 3,000 seconds);
other conditions had none. This is reported rather than silently discarded.
Raw-cell L1 is not a cross-grid physical integral; multiply it by cell area
when comparing resolutions.

The 16 base replays took about 70 seconds; four time-step checks took about
67 seconds including compilation. These checks deliberately omit behavior,
gaze, hidden-state inference, and parameter fitting. They cannot establish that
one formulation improves eta identifiability.

The reusable timing runner is `vlrate_timing.py`. From the notebook directory,
run `python -m vlrate_timing --output-dir PATH` to reproduce the base exposures,
time-step checks and figure. The validation notebook also exposes `RUN_TIMING`.
Saved CSVs and `rate_timing_summary.png` live in the validation output's `timing`
folder. The original independent audit script is retained with the worktree's
audit artifacts as provenance.

### Correctly aligned, new-generative PH recovery

Both new formulations generated their own closed-loop data. Each history had one
270-trial session, 18 seconds of active behavior per trial, fixed approximately
60-trial reward blocks, coherence 0.8/0.9/1, and strong value-behavior association.
Initial rate stayed 0.5/s, generating gain was 0.5, and generating eta was
0.1, 0.5 or 1. Two paired random streams were used at each setting. Behavioral
readout parameters were known rather than estimated.

Each of the 12 histories was simulated once, then scored against a finite bank
of five gains (0.1, 0.25, 0.5, 0.75, 1) by six eta values
(0, 0.1, 0.25, 0.5, 0.75, 1): 360 candidate likelihoods in total. The truth was
included. This removes continuous-optimizer failure as an explanation for these
results, but does not turn a small finite-bank test into a general recovery study.

| Formulation | Exact eta, gain profiled | Exact eta, gain known | Eta MAE, gain profiled | Eta MAE, gain known | Median eta-profile NLL margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| Local error | 1/6 | 2/6 | 0.592 | 0.383 | 0.125 |
| Shared error | 2/6 | 2/6 | 0.383 | 0.342 | 0.242 |

The NLL margin is the gap between the best two distinct eta profile values, not
a confidence interval or a held-out score. These margins are small on a whole
session. Shared error did somewhat better on one summary, but neither version
reliably identified eta; fixing gain did not rescue it. The two repeats are
insufficient for a precise success-rate comparison. Eta=0 is the RW intersection.

No generating history hit a field floor or cap. One selected shared-error fit
hit the floor on 0.142% of intervals; its cumulative physical negative clipping
was about 0.0603 versus 656 positive-update units (about 0.0092%). No selected fit
hit the upper cap. Clipping is therefore not a convincing primary explanation
for this particular recovery result.

Behavioral value-contrast clipping is separate from field bounds. It affected
up to 6.5%/8.0% of generating intervals (local/shared), and 12.0%/14.3% in selected
fits. Saturation can discard readout information and remains a limitation of
this matched, inherited behavioral configuration. Mean working predicted-to-
observed reward-count ratios were 1.155/local and 1.161/shared; these are segment
integrals, not an exact reward-timing likelihood or a demonstrated calibration
fix. Both diagnostics are retained in the individual recovery table.

Average simulation time was 31 seconds/local and 23 seconds/shared. Average bank
plus diagnostic-trace time was 173 seconds/local and 132 seconds/shared, under
three concurrent CPU workers. These timings include diagnostics and compilation;
they are not pure optimizer benchmarks or promises for a different device.

The reproducible, correctly aligned bank is
`recovery/3371d9248691/generative_recovery.joblib` in the validation bundle.
`recovery_summary.csv`, `recovery_details.csv` and `summary.json` contain the
summary and individual results. Invalid preliminary nominal-delay banks are not
included in that bundle.

## Decision and limits

Keep the initial expectation at 0.5/s as requested. Use the physical-rate modes
for explicit new analyses, and retain legacy mode for reproducing existing
results. Local and shared residuals remain exposed options: the present evidence
does not justify declaring one an identification solution or changing empirical
fits automatically.

The numerical fixes improved spatial convergence and made the gain convention
explicit. They did not solve eta identification. Most of the apparent eta
separation gain in same-numeric-alpha comparisons disappeared in the physical-
gain-matched control. The independent timing test also showed that changing to
shared error does not by itself remove credit-weighted rate projection.

A sensible next analysis is a preregistered, matched-physical-gain recovery across
more independent histories and generating gains, with fixed readout first. If
eta remains weak, report profiles or fix it in a reduced model rather than
interpreting an unstable point estimate. Any later empirical-model migration
requires a separate implementation/validation step; no old fitted alpha should
be relabeled as a physical-rate gain.

## Evidence aligned follow up

The final section of `0.2.11.rateLearningValidationVL2.ipynb` repeats the
0.2.10 mechanistic chain under all three conventions, using common archived
histories and evidence anchors with physical-gain matching. It separates fixed
alpha from descriptive alpha compensation, includes actual field changes and
stable-block controls, and audits nontracking contributions to associability.
The methods, quantitative findings and proposed fixes are documented in
`PH_RATE_EVIDENCE_DIAGNOSTIC.md`. This is a sensitivity diagnostic, not another
parameter-recovery experiment or a cross-formulation model-accuracy test.

## Spatial encounter follow up

Section 5 of the validation notebook now conditions on old/new-site visits.
Raw expected rates retain an old-site bias after the observed spatial reward
rates reverse. Omission targets are typically below ongoing associability;
larger eta reward pulses are largely gone before the next positive update.
`PH_SPATIAL_ENCOUNTER_AUDIT.md` documents the quantitative evidence and limits.
Prioritize raw-rate contrast/calibration and a coherent PH outcome clock before
a larger recovery run. Initial rate stays 0.5/s. These are proposed tests;
neither production learner rules nor empirical fits were migrated or changed.
