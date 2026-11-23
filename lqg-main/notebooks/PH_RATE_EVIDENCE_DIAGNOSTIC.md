# PH evidence aligned comparison

Shared prediction error modestly strengthens eta sensitivity, but it does not
remove the main belief/behavior bottleneck or alpha compensation. Some of the
extra associability sensitivity reflects the treatment of nontracking rather
than spatial reward surprise. The physical-rate corrections remain useful;
they should not be presented as a solution to eta identification.

## Question and comparison

The question is where information about PH eta is lost: reward prediction and
surprise, associability, effective learning gain, the spatial map, target values,
or tracking-transition probabilities. This comparison repeats the diagnostic
from 0.2.10 under the legacy, physical-rate local-error and physical-rate
shared-error formulations. It is separate from the earlier 12-history recovery
pilot, and it does not refit experimental sessions.

Shared error is the new prediction-error allocation. Both new formulations use
the same exponential eligibility trace, decay constant and reward reset. Local
error decrements each eligible location against its own expected rate; shared
error distributes the current cue-weighted reward-stream error through that
trace. Neither comparison introduces a different trace construction.

## Matched observations and physical units

Nine exact archived histories were reused: legacy generating alpha 0.25/0.5/1,
generating eta 0.5, and three paired random streams. Each history is one
270-trial session with 18 active seconds per trial, fixed 60-trial reward blocks,
coherence 0.8/0.9/1 and strong value-behavior coupling. The gain conditions are
not extra independent repeats: uncertainty uses three independent streams.

Every formulation sees the same latent states, sensory estimates, release
times and original evidence anchors. Candidate eta does not resimulate behavior
or select its own anchors. Initial expectation remains 0.5 rewards per eligible
second. Behavioral readout parameters are known and held fixed.

Both the fixed alpha and the entire profiling range are matched in physical
units. With reference cell area `dA`, initial legacy multiplier `s=0.5` and
reference area `A0=1 deg²`:

```
alpha_rate = alpha_legacy_equivalent * s * dA / A0
```

The nine equivalent gains are 0, 0.125, 0.25, ..., 1; the six eta values are
0, 0.1, 0.25, 0.5, 0.75 and 1. There are 27 formulation/history replays and
1,458 candidate likelihoods. This matching controls update units, not all
differences: the new modes also use integrated cell probabilities, no
mesh-dependent sensory-width floor, current-cue reward expectation and
pre-update omission surprise.

## Reference and profiling

Each formulation's fixed-gain eta=0.5 replay is its internal benchmark. For the
new formulations this is not the model that generated the archived observations.
Consequently, cross-formulation observed NLL is not an unbiased accuracy ranking.
The comparison measures how much eta changes predictions within each formulation.

Two analyses use the same candidate bank:

- Fixed alpha holds the physically matched generating gain at every eta.
- Profiled alpha selects the best all-history observed transition NLL separately
  at each eta. This is a descriptive compensation check, not held-out prediction.

Separate three-fold whole-trial CV selects alpha on training trials before
scoring test trials, conditional on the observed history. The descriptive chain
figures do not use those held-out alpha estimates. Neither analysis refits the
behavioral readout.

The main positive-eta contrast is 0.1 versus 1. Eta=0 versus 1 is also shown,
but eta=0 is special: associability stays at its initial value of 1 and PH
intersects RW. That contrast can be dominated by a change in average learning
gain rather than the adaptation speed among positive eta values.

## Reading the figures

The chain figures align individual reversals to the original evidence criterion,
average reversals within each history, and then show mean and SEM across streams.
Selectors allow physical-jump, first-release and strong-evidence anchors, and
post-jump versus matched stable-block references.

1. Reward surprise is conditional on actual release onsets; non-release samples
   are missing, not zero. Omission surprise is shown on eligible segments.
2. Associability is the candidate's own value, not copied from the reference.
3. Physical gain times associability is a nominal learning gain. Actual updates
   also depend on eligibility and prediction error.
4. Map JS is divergence of normalized spatial maps from the fixed-gain eta=0.5
   benchmark, not the size of that time step's map update.
5. Value-contrast differences use the actual sensorimotor-delay alignment.
6. Probability differences concern the full conditional next-state distribution.

The supplemental field-update figures show the spatial integral of the actual
post-bound positive/negative field-change magnitude per native step. They do
not substitute for normalized map JS. A release uses pre-release associability
for its own field update; its surprise changes associability for subsequent
updates. The profiled eta=0.5 candidate can select another gain and need not have
zero error from the fixed benchmark.

## Reproduction and numerical checks

The optimized candidate bank was extended to the two new formulations before
this analysis. It is tested against the public replay for rates, map snapshots,
evidence and trial NLL, including narrow cues, rewards, nontracking, refractory
intervals and cached sensory probabilities. Legacy bank outputs remained
bitwise identical in a direct comparison with the previous implementation.

Open the final section of `0.2.11.rateLearningValidationVL2.ipynb`.
`RUN_EVIDENCE_ALIGNED=False` loads the completed result. Change
`EVIDENCE_SOURCE_ALPHA`, `EVIDENCE_REFERENCE`, `EVIDENCE_ANCHOR`,
`EVIDENCE_KIND` or `EVIDENCE_ETAS_TO_PLOT` to examine another view.
`SHOW_FIELD_UPDATES=True` adds actual field-change panels.

The saved bundle is under
`output/simulation/phRateValidationVL2/evidence_aligned/09724332f45e`.
It contains per-history checkpoints, aggregated tables, profiles, trial-CV
scores, conditional-KL contrasts and figures. Old 0.2.10 results and existing
experimental fits are not overwritten.

## Results

### Shared error modestly increases sensitivity but does not resolve the bottleneck

For positive eta 0.1 versus 1 at fixed physically matched alpha:

| Quantity | Legacy | Rate local | Rate shared |
| --- | ---: | ---: | ---: |
| Associability RMS difference | 0.0600 | 0.0818 | 0.0816 |
| Transition-probability RMS difference, percentage points | 0.0079 | 0.0082 | 0.0091 |
| Conditional expected transition KL, nats per session | 0.161 | 0.176 | 0.214 |

These are equal-gain-condition averages within each independent stream, then
averages across streams. Shared error increases conditional KL by about 33%
relative to legacy and 22% relative to local error. However, the absolute
separation is only about 0.2 nats across 145,800 transition intervals in one
session. This is not evidence of a major improvement in eta identification.

The new formulations produce more internal associability variation, but
normalized-map JS for the positive-eta contrast remains around 3–4e-6. Their
median associability across the tested positive eta values stays around
0.47–0.49. The main difference is short-lived fluctuation and adaptation speed,
not a large difference in average learning strength. Most of that extra
internal variation does not survive into distinct spatial maps, target values
or behavioral predictions. First-release-aligned figures reach the same
qualitative conclusion; this is not merely an effect hidden by physical-jump
alignment.

### Alpha compensates the large eta zero contrast

| Eta 0 versus 1: conditional expected KL | Fixed gain | Gain profiled |
| --- | ---: | ---: |
| Legacy | 13.954 | 0.635 |
| Rate local | 15.258 | 0.829 |
| Rate shared | 18.214 | 0.754 |

Profiling removes roughly 95–96% of this separation. Eta=0 keeps associability
at 1; positive eta settles near 0.5. Reducing the eta=0 gain by about half
therefore approximates the positive-eta model's effective learning gain. For
the central source-gain condition, mean selected equivalent alpha was 0.208 for
eta=0 and 0.458 for eta=1 under all three formulations.

For the positive-eta contrast, observed-NLL profiling does not always reduce
pairwise expected KL: profiled totals were 0.235/0.208/0.415 for legacy/local/
shared. Each eta independently selects the gain that best fits one realized
state history, not the gain that minimizes distance between eta predictions.
Sampling variation can therefore increase pairwise separation. Those larger
profiled contrasts are not, by themselves, improved identifiability. The grid
is also coarse: equivalent alpha steps are 0.125, so a continuous profile could
find additional compensation between grid points.

### Calibration and bounds

At the fixed-gain eta=0.5 reference, mean working predicted/observed reward-count
ratios were 1.051/1.008/1.011 for legacy/local/shared. Both new modes are closer
to one in this check, but this is a segment-integrated prediction on legacy
histories, not an exact reward-timing likelihood or an empirical accuracy test.
Removing the legacy nonzero expected reward hazard during N is one possible
contributor to that change; it does not establish better spatial learning.

No selected candidate reached a field floor or cap. For positive eta, value
clipping was absent in the central gain condition; across all gain conditions
its mean fraction was 0.093%/0.125%/0.188%, with maxima 0.755%/1.047%/1.457%.
The eta=0, high-gain extremes clipped more often, up to 4.30%/5.09%/7.01%.
Clipping is therefore a limitation at extremes, not a convincing explanation
for the weak positive-eta distinction in the main central-gain figures.

The full CPU regression suite passed 168 tests; all 17 additional diagnostic
tests passed on the existing WSL GPU in float64. On all 27 full-history
comparisons, optimized-bank versus independent-trace trial NLL differed by at
most 3.6e-14. The finite candidate bank removes continuous optimizer failure as
an explanation for these diagnostic findings; it does not prove that a coarse
profile is a complete continuous-parameter analysis.

## Evidence specificity and nontracking

All 36 post-jump strong-evidence anchors in the selected histories were
omission-exposure crossings, not surprising releases. All 36 matched stable
controls reached the same criterion too. Mean delays were 2.447 seconds after
a jump versus 2.457 seconds after a stable reference; both medians were 1.95
seconds. Therefore, the chosen threshold identifies ordinary reward-free
exposure, not specifically evidence caused by a reversal. First-release and
physical-jump alignments are retained as separate checks.

A separate state audit used the central gain condition and all three independent
streams, comparing eta 0.1 with 1. Nontracking occupied 4.455% of intervals:

| Formulation | Share of squared eta-dependent associability contrast during N | Mean associability during N, eta=1 | Mean associability while tracking, eta=1 |
| --- | ---: | ---: | ---: |
| Legacy | 10.4% | 0.420 | 0.496 |
| Rate local | 30.1% | 0.242 | 0.492 |
| Rate shared | 30.3% | 0.242 | 0.492 |

The new modes set current-cue expected hazard to zero in N. Omission surprise
is then zero, but the current PH implementation still updates associability:

```
a_after = a_before * exp(-eta * eligible_duration / outcome_interval)
```

Thus, a substantial part of the extra internal eta sensitivity occurs during
periods with no currently tracked target. This is an explicit exposure-policy
choice, not a numerical error. It may represent attention dynamics, but cannot
automatically be interpreted as sensitivity to spatial reward surprise. The
state split is descriptive: it is not a causal freeze-N ablation, and effects
can persist after tracking resumes.

The saved `state_audit.joblib` and `state_audit_*.csv` contain the full results;
`vlrate_dynamics.audit_associability_by_state` reproduces this check without
changing a learner or resimulating the history.

## What to fix or test next

1. **Make the learning-opportunity policy explicit.** Test freezing PH
   associability during N/no valid sensory opportunity, while allowing
   eligibility to decay with real time and retaining credit for delayed
   positive events. For a fair local/shared comparison, define the same
   omission-exposure policy in both. The current local rule can also reduce
   a residual eligible field in N whereas shared field error is zero there.
   This ablation would clarify interpretation; it may reduce the apparent
   internal eta sensitivity rather than improve recovery.
2. **Test a coherent reward-outcome timebase and surprise calibration.** The
   current reward and omission targets are roughly 0.58 and 0.4. Both pull
   positive-eta associability toward a similar middle level. The one-second
   outcome convention is applied continuously to short no-release intervals,
   while task releases arise from point accumulation and dead time. Compare
   a separately named formulation using non-overlapping eligible-exposure
   windows or a compensator-based innovation, and validate reward timing and
   surprise against matched stable periods. An accumulation-aware or learned
   elapsed-exposure hazard can be shared across learners rather than granting
   PH hidden perfect task knowledge. Keep initial rate at 0.5/s; arbitrary
   amplification of gain or surprise is not a principled identification fix.
3. **Separate conditioning from information.** Use finer/continuous alpha
   profiles at selected eta values with the readout fixed. Expressing alpha
   through average effective gain can make the ridge easier to inspect, but
   cannot add information. If eta remains weak, a reduced model with a fixed
   positive eta and explicit sensitivity analysis is more defensible than
   interpreting an unstable estimate.
4. **Consider spatial associability if attention is meant to be location-specific.**
   The current associability is one global scalar multiplying every eligible
   location. That makes compensation by a global alpha particularly easy.
   A separately specified associability field `a(c)`, updated using local
   sensory/eligibility evidence, could let eta change the spatial pattern of
   learning rather than mainly its overall strength. This need not add another
   scalar free parameter, but it is a different, higher-dimensional latent
   model and requires new validation; better recovery is not guaranteed.
5. **Add another behavioral channel only if maps differ.** Reward-directed
   gaze or saccade endpoints can help distinguish spatial beliefs that imply
   the same target choices. Here much of the positive-eta distinction is
   already lost before a distinct spatial map forms, so a richer readout is
   not guaranteed to solve this particular within-PH problem.

The physical-rate and grid corrections should be retained for consistent units.
Shared prediction error offers a modestly stronger eta signal in this diagnostic,
but neither local nor shared error is established as a materially better
identification solution. The next priority is a matched exposure-policy and
surprise-timebase test, not a larger recovery run of the same specification.
No additional learner change or empirical refit was applied as part of this
diagnostic.

## Spatial encounter follow up

The next audit directly selects old/new-peak encounters independently of eta.
It finds weak spatial reward-rate expectations, omission targets below current
associability, and reward-triggered eta pulses that mostly disappear before
subsequent releases. See `PH_SPATIAL_ENCOUNTER_AUDIT.md` and section 5 of
`0.2.11.rateLearningValidationVL2.ipynb`. This follow-up is a fixed-alpha
mechanism audit, not a composite-likelihood fit or a new learner formulation.
