# PH model audit and improvement plan

The objective is to identify why spatial expectations and adaptive learning
change weakly after reward-location reversals, before interpreting poor eta
recovery as a limitation of the PH family. Each stage has a separate decision.
Existing learner versions, fitted models and recovery checkpoints remain intact.

## Stage 1 Audit the spatial RW learner without PH

Status: complete, 2026-10-20. Hold associability at exactly one and use the production RW
recurrence. Start with known stationary rates, then two separated locations
whose rates reverse without changing exposure. Add realistic uncertainty,
short visits and moving SM3-derived target estimates progressively. Use common
exogenous histories across candidate gains, not candidate-dependent behavior.

Generate releases from a known conditional rate with a 250-ms refractory period.
For uncertain cues, the known hazard is the same sensory-weighted true field
used for evaluation. This is a well-specified control, not the actual task's
point-accumulation generator. Record exact releases and eligible exposure.

Measure rate accuracy, adaptation, effective cue/eligibility overlap, gain,
spatial contrast, numerical bounds and replay parity. Distinguish incorrect
asymptotic calibration from correct-but-slow finite-exposure learning. Use several
independent streams and keep individual results, not only pooled curves.

Decision: if the base learner is already sluggish or fails to learn the imposed
contrast, proceed to stage 2 before changing PH. If it learns adequately, retain
the base update and prioritize timing/associability. Stationary success alone
does not establish adequacy for brief moving-target encounters. Do not use an
arbitrary recovery-success threshold as the definition of a valid learner.

Recorded decision, clarified after discussion: retain the base learner. It
learns known stationary rates and reverses, with expected sensory/exposure
dependence and a speed/noise trade-off. These delays do not demonstrate a
defect or explain eta recovery, since eta never varied in stage 1. Stage 2
tests whether gain and credit actually attenuate eta-dependent information;
it is not a mandate to speed learning up. See `RW_BASE_STAGE1_AUDIT.md` and
notebook section 6.

## Stage 2 Diagnose gain credit and eta sensitivity

Status: complete, 2026-10-20. Keep production PH and the base spatial update unchanged.
On the completed stage-1 exposure/reward histories, trace eta differences
through associability, effective gain, actual reward increments, raw fields,
normalized maps and conditional transition probabilities. Compare alpha held
fixed with finite-grid alpha profiles that match a reference learner's
probabilities. Profile expected conditional KL, not realized likelihood of the
imposed alternation schedule. The original known behavioral readout stays fixed.

Use reference physical gains 0.129432, 0.5 and 1 with eta 0, 0.1, 0.5 and 1.
Compare typical/broad sensory width, short visits and moving SM3 estimates,
with three streams each. Each candidate shares its case's observed history;
different sensory/exposure cases are not literally identical histories.

Quantify current-cue eligibility overlap and eligibility mass originating from
the other identity. Neither other-origin mass nor slower adaptation is itself
evidence of incorrect credit assignment. Separate rate-field changes from
changes discarded by normalization or clipping in the behavioral readout.
Clipped and unclipped predictions use the exact same learned fields; removing
clipping is a sensitivity diagnostic, not a demonstrated improvement in fit.

Decision: determine which links actually reduce conditional predictive
separation. These controls have no nontracking observations, so acquisition
is not assessed, and conditional prediction separation is not parameter
recovery. No normalization, gain reinterpretation or PH-clock change follows
automatically. Preserve any appropriate effects of sensory uncertainty.

Recorded decision: retain the base update. Eta affects associability and
learning; alpha compensation reduces conditional predictive differences in
some controls. Recorded readout clipping hides substantial differences for
fixed-location controls, but barely matters for the moving control at alpha
0.5. In that moving control a lower-alpha eta-0 (RW-like) learner also closely
matches the PH reference, with or without clipping. Neither weak timing nor
low overlap establishes defective learning.
Proceed to stage 3 without changing normalization or PH. See
`PH_GAIN_CREDIT_STAGE2_AUDIT.md` and notebook section 7. Clipping findings apply
only to runs that actually enable that policy.

## Stage 3 Validate predicted reward timing

Status: pending. Check the actual point-accumulation task, including spatial
position, sensory/motor tracking quality, elapsed exposure, physical dead time,
trial resets and censoring. A learner receives only its allowed observations,
not the true center or hidden point counter. Evaluate conditional release-time
predictions, not just average count rate. Use timing percentiles only if the
predicted conditional hazard is adequately calibrated.

Decision: establish a defensible timing prediction before replacing PH surprise
with a timing-derived quantity. A surrogate Poisson field can be a useful
working model without being the correct physical release hazard.

## Stage 4 Compare associability specifications

Status: pending. Preserve the current continuous, fixed-one-second rule as a
reference. Compare reward-triggered associability with the same surprise
definition first, solely to isolate persistence. Then consider reward-triggered
updating with a calibrated timing-surprise definition, if stage 3 supports it.

Keep continuous omission learning in the value field and preserve the lag:
surprise changes subsequent updates. A release-only associability rule cannot
respond to a permanent omission until another release occurs. Explicitly state
any proposed surprise mapping; it is not uniquely dictated by PH.

Trace surprise, associability, subsequent gain, map change and behavioral
predictions. Compare with a constant-associability learner matched in average
effective gain, so uniformly faster learning is not mistaken for adaptation.

## Stage 5 Small recovery and family comparison

Status: pending. Start with known behavioral readout, a few generating alpha
and eta values and independent repeats. Inspect likelihood profiles, alpha/eta
compensation and lasting map differences. Evaluate within-family recovery and
PH versus RW identification. Only then vary behavioral readout parameters,
revisit the endpoint/composite likelihood and consider a larger recovery batch.

## Reporting and safeguards

Add clearly labeled stage sections to `0.2.11.rateLearningValidationVL2.ipynb`.
Save settings, seeds, checkpoints, summary tables, plots and tests under the
existing `phRateValidationVL2` output hierarchy. State whether each result is a
controlled mechanism check, empirical prediction or parameter recovery. No
large recovery or learner rewrite is authorized by a stage-1 decision alone.
