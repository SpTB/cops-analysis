# PH gain credit and eta sensitivity

Step 2 measures where eta-dependent differences become small, without changing
the production learner. Eta does alter associability and value learning.
The resulting behavioral separation depends on spatial credit, alpha and the
readout. Clipping hides substantial separation in fixed-location controls,
but does not explain the small separation in the moving-target control at
alpha 0.5. Neither result justifies normalizing the learner to force faster
adaptation.

## Controlled comparison

The audit reconstructs twelve stage-1 histories: typical sensory SD 0.7 degree
with 12-second visits, broad SD 1.5 degrees with 12-second visits, typical SD
with 1-second visits, and moving SM3 target estimates with time-varying posterior
uncertainty. There are three independent streams per case. Every candidate
within a case sees the same positions, prescribed tracking and exact reward
times. Different cases do not share identical observations.

Each history has 1,296 active seconds at 30 Hz, with one physical rate reversal
at 648 seconds. Reward generation, initial rate 0.5 per eligible second,
250-ms dead time, 0.9-second eligibility and spatial grid match stage 1.
Reward counts and eligible clocks reproduce those histories. Associability
starts at 1 and now changes according to the existing PH equations.

Reference learners have eta 0.5 and physical alpha 0.129432, 0.5 or 1. Candidate
etas are 0, 0.1, 0.5 and 1. There are 22 alpha candidates and 88 replayed
parameter pairs per history. The grid includes half, three-quarter, 0.9, 0.95,
1, 1.05, 1.1, 1.25, 1.5 and twice each reference alpha, retaining values in
(0,1]. No candidate-specific sensory kernel or readout scale is estimated.

The known readout uses the archived source-design value coefficients,
sensorimotor latency and physical value-scale conversion. Baseline hazards
are fixed means of the archived SM3 condition profile, identical across these
controls. The actual simulator FIFO delay is respected. All imposed states
are tracking, so these conditional predictions concern switching and loss;
acquisition is not tested.

## What alpha profiling means here

For each eta, alpha either stays at its reference value or is chosen from the
finite grid to minimize the sum of conditional categorical KL from the eta-0.5
reference predictions. The prescribed next-state sequence is not fitted:
it was not generated from this readout. This is predictive separation under
controlled exposure, not observed NLL, held-out validation or parameter recovery.

Each reference alpha is in the profile grid, so reference-relative KL cannot
increase after profiling. Ties prefer the alpha closest to the reference.
Profiling is not continuous optimization: remaining separation is an upper
bound on what a finer alpha profile might achieve. The smallest alpha is
0.064716; eta-0 compensation for the smallest reference can be range-limited.
Pairwise eta-0.1-versus-1 differences are a secondary comparison; alpha is
selected against eta 0.5, not specifically to minimize that pair's separation.

The recorded clipping policy limits value contrast to [-1,1]. Unclipped
predictions are also evaluated on the exact same learned fields. This is
an isolated readout diagnostic, not a new learner or evidence of better fit.

## Eta changes learning before the behavioral readout

For alpha 0.5, comparing eta 0.1 with reference eta 0.5, mean associability RMS
differences were 0.073, 0.052, 0.036 and 0.047 across the four cases. Current-cue
expected-rate RMS differences were 0.0131, 0.00649, 0.00602 and 0.00319 rewards/s.
Thus eta is not inactive, although the absolute field and prediction effects
can be small.

At a release, the production shared-error update satisfies
`Delta lambda = alpha * a_pre_reward * q' E` unless clipping the field intervenes.
Maximum error in this identity was below 6e-16. Eligibility overlap is identical
across candidates on a given history, so it directly scales the release-time
effect of eta-dependent associability. Its size alone does not establish
statistical information loss: it also scales stochastic updates.

| Exposure case | Mean reward-time q'E | Eligibility mass from other identity |
| --- | ---: | ---: |
| Typical SD, 12-s visits | 0.0857 | 3.9% |
| Broad SD, 12-s visits | 0.0207 | 4.0% |
| Typical SD, 1-s visits | 0.0553 | 36.5% |
| Moving SM3 targets | 0.0550 | 36.2% |

The identity-origin decomposition uses two exact scalar eligibility-mass
recurrences and agrees with full-grid production eligibility within 4e-15.
Other-origin percentages are averages of per-release eligibility fractions,
not actual alpha/associability-weighted learning fractions and not proof of
incorrect assignment. Determining whether a different credit rule is better
would require an intervention and an accuracy comparison.

## Behavioral clipping is important but condition dependent

The table compares eta 0.1 and eta 1 with alpha fixed at 0.5. Values are RMS
differences in next-state probabilities, expressed in percentage points
(100 times raw probability RMS), averaged over three streams.

| Exposure case | Recorded clipping | Same fields, unclipped readout |
| --- | ---: | ---: |
| Typical SD, 12-s visits | 0.0309 pp | 2.412 pp |
| Broad SD, 12-s visits | 0.0457 pp | 0.208 pp |
| Typical SD, 1-s visits | 0.0359 pp | 0.281 pp |
| Moving SM3 targets | 0.0201 pp | 0.0202 pp |

For the typical long-visit control, clipping reduced this separation by about
78-fold. Roughly 90% of value contrasts exceeded the clipping bound for its
alpha-0.5, eta-0.1 candidate. In the moving control the corresponding fraction
was only 0.04%, and removing clipping changed almost nothing. Consequently,
clipping cannot explain the weak moving-control separation at this gain.

Increasing alpha also has readout-dependent consequences. For moving targets,
fixed-alpha eta-0.1-versus-1 probability RMS was 0.0038, 0.0201 and 0.0453 pp
at reference gains 0.129432, 0.5 and 1 with recorded clipping. The corresponding
unclipped values were 0.0038, 0.0202 and 0.0903 pp. Larger gain can expose more
eta sensitivity, but that does not establish improved accuracy or recovery.

These clipping findings apply to the archived design used here, which records
clipping as enabled. They do not explain earlier recoveries that disabled it.
Unclipped predictions can imply much larger behavioral hazards; their realism
must be checked before treating increased separation as a desirable model.

## Alpha compensation reduces some predictive separation

At reference alpha 0.5, eta 0.1 versus reference eta 0.5 had the following
expected conditional KL totals per 1,296-second prescribed history, averaged
over streams, with recorded clipping:

| Exposure case | Fixed alpha | Finite-grid profiled alpha |
| --- | ---: | ---: |
| Typical SD, 12-s visits | 0.147 nats | 0.142 nats |
| Broad SD, 12-s visits | 0.194 nats | 0.0678 nats |
| Typical SD, 1-s visits | 0.231 nats | 0.231 nats |
| Moving SM3 targets | 0.109 nats | 0.0740 nats |

For moving targets, mean selected alpha was 0.475 instead of 0.5. Compensation
is therefore real but not equally large in all controls. A finer grid or
additional fitted readout parameters could reduce separation further. These
small conditional differences are not zero and may accumulate with additional
informative observations; this audit does not estimate a recovery ceiling.

The eta-0 control makes the scaling trade-off especially clear. At fixed alpha
0.5, its constant associability of 1 gave 16.6 nats/history separation from
the moving-case PH reference. Profiling alpha reduced this to 0.203 nats with
selected alpha 0.194. The unclipped values were 29.1 and 0.205 nats, respectively.
Thus RW-like learning at a lower alpha can closely reproduce this PH readout,
even without clipping. This is direct evidence of compensation on these
histories, not a demonstration of failed family recovery or global parameter
nonidentifiability.

## Decision and next step

Retain the base spatial update. There is no demonstrated need to normalize it
or change alpha bounds merely because reversal delays increase with uncertainty.
Eta affects learning, spatial credit scales that effect, and alpha can partly
compensate. The behavioral mapping can additionally discard substantial
information, but its role depends on the exposure regime.

Proceed to the planned reward-timing calibration (stage 3), then examine the
PH associability clock (stage 4). Keep clipping status explicit in all further
diagnostics. If a recovery already uses an unclipped readout, its eta problem
cannot be attributed to that clipping policy. Changes in normalization,
credit assignment or surprise remain hypotheses, not implemented fixes.

## Reproduction

Notebook `0.2.11.rateLearningValidationVL2.ipynb`, section 7, loads completed
results by default. Reference alpha, displayed eta, positive-eta profile
selection and clipped/unclipped readout are exposed. The source design,
settings, seeds, twelve per-history checkpoints, six CSV tables and combined
`ph_gain_audit.joblib` are saved under
`output/simulation/phRateValidationVL2/ph_gain_audit/baf64f988e4d`.
Snapshots are 12 seconds apart; full-rate associability and increment metrics
retain faster effects. No full time-by-location field history is stored.

The 1,056 parameter-pair/history combinations completed in about four GPU
minutes including diagnostic aggregation. CPU and GPU tests verify the exact reward-increment
identity, probability readout/FIFO parity, origin-mass decomposition, expected-KL
profiles, and plotting aggregation. Existing fits and learner equations remain
unchanged.
All 230 CPU regression tests and 23 step-2 GPU tests passed in float64. The
46-cell notebook executed without errors and includes five new diagnostic
figures; plotting loads saved results and does not repeat the replays.
