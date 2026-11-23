# Why reward reversals produce weak PH eta sensitivity

The current PH learner does encounter informative spatial evidence, but its raw
reward-rate field represents much less old-versus-new contrast than the observed
reward stream. Its omission-surprise target usually lies below current
associability, so an unrewarded old-site encounter lowers associability rather
than producing a learning boost. Larger eta produces clear reward-triggered
associability pulses, but these occur after the current spatial update and are
largely absent by the next reward. This explains weak eta-dependent learning in
the audited histories more directly than a downstream likelihood problem.

## Scope and plan

Three archived, independently seeded 270-trial sessions were reused. Each has
18 active seconds per trial, fixed 60-trial reward blocks, four reward-location
jumps, coherence 0.8/0.9/1 and strong value-to-behavior association. Generating
legacy alpha and eta were both 0.5. The same sensory inputs, states and actual
reward onsets were replayed in legacy, physical-rate local-error and
physical-rate shared-error modes at eta 0.1, 0.5 and 1.

Alpha stayed fixed and physically matched: 0.5 in legacy units and
0.129432 in the physical-rate modes. Initial expectation remained 0.5 rewards
per eligible second. No readout or learning parameter was fitted. This is an
upstream learning-mechanism audit with additional transition predictions,
**not a composite or saccade-endpoint likelihood comparison**.

The audit followed four steps:

1. Reconstruct exogenous target paths and reward centers, verifying sensory
   means, sensory SDs, thresholds and jump trials against the archive. Do not
   regenerate behavior or replace archived rewards.
2. Select old/new-site visits independently of candidate eta and reward
   presence. Compare the last 10 trials before each jump, the first 10 after
   it, and a stable 10-trial window halfway through the new block.
3. Trace expected rate, expected reward count during the visit, surprise,
   associability, actual spatial field updates and the next reward response.
4. Check whether eta-dependent differences grow at those encounters and
   propagate into transition predictions.

## Encounter definitions and controls

Primary visits use a tracked target's archived sensory mean within 2 degrees
of one center. That center's physical Gaussian field must exceed the other
center's field by at least 0.25. Visits last at least 100 ms and contain at
least 50 ms eligible exposure. Target-state changes and trial boundaries end
a visit; gaps are not merged. Nontracking cannot initiate a site visit.
Refractory samples may lie inside a visit but contribute zero omission exposure.

A 3.5-degree radius is a sensitivity check, not another independent sample.
Actual target distance is retained to check the effect of using the perceived
position. The primary mean actual distance is about 1.6–1.7 degrees. Both
rewarded and unrewarded opportunities enter rate calculations; selecting only
rewarded visits would hide the omission question.

Counts and eligible exposure are pooled within each stream before averaging
the three streams. Figures use stream SEM, not visit-level SEM. Optional
early/stable matching uses block, site, coherence, proximity and visit duration
without replacement. It is descriptive, not causal matching: time since the
previous release and all sensory/eligibility-history differences are not
controlled. Stable controls also retain ordinary surprise responses.

## Spatial expectations barely reflect the reward-rate reversal

The following are shared-error results at eta 0.5 and the primary 2-degree
radius. Rates are rewards per eligible second, averaged across streams:

| Site | Phase | Observed rate | Model expected rate |
| --- | --- | ---: | ---: |
| Old | Before jump | 0.851 | 0.582 |
| Old | Early after jump | 0.384 | 0.586 |
| Old | Stable new block | 0.346 | 0.578 |
| New | Before jump | 0.480 | 0.533 |
| New | Early after jump | 0.966 | 0.552 |
| New | Stable new block | 0.935 | 0.562 |

Observed spatial reward rates reverse, but the model still expects slightly
more reward near the old site. Fixed 0.75-degree probes of the raw rate field
show the same issue: at the early-window start, old/new expectations are
0.580/0.535; at the stable-window start they are 0.579/0.558. Those probes
describe the field, not the animal's actual sensory uncertainty or a normalized
posterior probability. Normalizing the field for behavioral readout or plotting
does not calibrate its absolute reward expectations.

The pattern persists at radius 3.5 degrees and in all three update formulations.
At radius 2, early old/new expected rates are 0.582/0.549 in legacy,
0.584/0.550 in local-error and 0.586/0.552 in shared-error mode.

Observed counts divided by exposure are not instantaneous ground-truth hazards:
task rewards depend on accumulated points, motor tracking error, threshold
crossings and a refractory period. Nonetheless, their large spatial contrast
compared with the model's weak, unreversed contrast is a concrete calibration
diagnostic. This audit does not isolate which upstream component causes the
weak contrast; update gain, spatial credit dispersion, initial-field persistence
and the rate model's approximation to the task remain separate hypotheses.

## Omissions usually lower associability in this formulation

The current one-second outcome convention sets

```
S_reward   = exp(-expected_rate * 1 second)
S_omission = 1 - exp(-expected_rate * 1 second)
```

During eligible reward-free exposure, associability relaxes toward
`S_omission`; eta controls the speed of that relaxation. At early old-site
encounters, mean omission target is 0.443 while associability is 0.471. The
target is lower, so faster adaptation is not a larger learning boost. In
reward-free old-site visits, associability decreases by 0.0123 on average at
eta 0.5. This is the implemented rule, not an optimizer failure.

Many individual omissions are also genuinely weak. Across streams, the median
expected reward count in an early, unrewarded old-site visit is 0.321; only
6.8% of those visits reach one expected reward. A Poisson working interpretation
would give `exp(-0.321) = 0.725` probability of no release. That is an illustration
of evidence scale, not the task's true point-accumulator likelihood.

Crucially, the one-second omission target is not the probability of missing a
reward during the actual visit. A long reward-free encounter can accumulate
substantial expected reward count, yet its associability target does not grow
with accumulated absence if the current rate remains similar. This separates
continuous negative field learning from reversal-specific surprise accumulation.

The true task also gives baseline points away from the peak:
`points = 1 + 1.25 * Gaussian_field`. Leaving the old peak reduces point rate;
it does not turn reward completely off. Old-site reward releases therefore do
not, by themselves, indicate a labeling or simulation error.

## Eta produces pulses that mostly miss subsequent reward updates

For early new-site reward onsets in shared-error mode:

| Eta | Associability before release | Immediately after | Before next same-trial release |
| ---: | ---: | ---: | ---: |
| 0.1 | 0.467 | 0.478 | 0.470 |
| 0.5 | 0.476 | 0.527 | 0.477 |
| 1.0 | 0.474 | 0.579 | 0.472 |

These tabulated onset means include all selected releases; next-release means
exclude trial-end censoring. The plotted trajectories use the same complete-case
events at all three stages. The next release need not be in the same spatial
zone. Its average delay is about 1.45 seconds.

The spatial update at a release uses **pre-release associability**. Only then
does surprise update associability. Consequently, the much larger eta=1 pulse
cannot increase that release's already-computed field increment. Between
releases, eligible reward-free samples pull associability back toward roughly
0.4–0.45. Mean positive field-update integrals at early new-site releases are
0.0400/0.0406/0.0402 for eta 0.1/0.5/1: nearly identical despite the different
immediate pulses. Eligibility-centroid lag is about 0.93 degrees there, so
reward credit is not exactly the current target location either.

This is evidence of pulse attenuation on these histories, not a causal ablation
proving that delayed update order alone explains recovery. Updating spatial
values using post-release associability would be a different learner.

## The remaining behavior signal is small

For eta 0.1 versus 1 at fixed alpha, shared-error transition-probability RMS
differences are about 0.0057 percentage points during early old-site visits,
0.0093 during early new-site visits and 0.0075 over the whole history.
Encounter selection exposes the mechanism but does not uncover a large hidden
behavioral eta signal. These comparisons include all selected visit steps,
including any refractory portions; associability/rate summaries use eligible
exposure. No composite likelihood or alpha profiling was used here.

## Next tests before larger recovery runs

First validate the learned raw rate field against spatially stratified reward
exposure and elapsed-exposure timing. Keep the initial 0.5/s expectation fixed;
changing that number alone would not resolve a persistent contrast/calibration
problem. Controlled histories can separately test field amplitude, spatial
credit dispersion and accumulation-aware reward timing.

Then compare a separately named PH surprise formulation with a coherent
outcome clock: for example, non-overlapping eligible-exposure outcomes or
surprise accumulated over a reward-free interval. Reward pulses and ordinary
between-reward samples should represent comparable evidence, not arbitrarily
different clocks. Preserve the canonical lag unless explicitly comparing a new
model. Also test the learning-opportunity policy in N; this audit restricts
site encounters but does not change associability updates elsewhere.

Only after verifying expectation contrast and surprise responses should we
repeat eta recovery and add/refit the endpoint likelihood. A composite likelihood
can reveal distinct maps, but cannot create spatial differences that this
learning rule barely produces. These recommendations are not implemented
learner changes.

## Reproduction and checks

The final section of `0.2.11.rateLearningValidationVL2.ipynb` loads the saved
audit by default. Select legacy/local/shared error and radius 2/3.5 degrees.
`RUN_ENCOUNTER_AUDIT=True` explicitly replays the fixed histories again.
Results live in `output/simulation/phRateValidationVL2/encounters/b0de3ab7ea1f`;
per-history checkpoints, coverage, matches, rates, reward responses, probes,
eta contrasts, timings and summary CSVs are saved.

Reconstructed sensory arrays and thresholds matched exactly. Replayed generating
value differences matched the archive within 9.1e-15. Independent eligibility
centroid bookkeeping matched production trace mass within 1.8e-15. Candidate
bank/production transition-loss equality is asserted during each replay.
No source session, archived history, empirical fit or learner recurrence was
modified. All 187 CPU regression tests passed. The 19 new encounter/plot tests
also passed on the existing WSL CUDA GPU in float64. The saved-result notebook
executed with 13 figure outputs and no cell errors. Verification metadata is
saved beside the results.
