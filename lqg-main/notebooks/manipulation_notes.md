The main limitation of the current experiment is that a single stationary reward center is learned quickly. Once every learner has approximately converged, their value maps become similar, leaving little information about the learning rule. The most useful manipulations would repeatedly force the models to disagree.

My strongest recommendations are:

1. Unsignaled reward-center relocations

After a stable learning period, move the reward center to a new location without an explicit cue. Include both:

- Abrupt jumps.
- Gradual spatial drift.

Expected differences:

- RW produces approximately exponential adaptation governed by its learning rates.
- Kalman adaptation depends on current uncertainty and process noise. After a long stable period, it may initially resist a jump but should track gradual drift well.
- An ideal observer should detect the change rapidly if its generative model permits change points.
- A no-learning model cannot adapt.
- A low-forgetting rate learner should retain the old field longer.

Several relocations per session would be much more informative than adding sessions with the same stationary contingency.

2. Reward-omission catch periods

On a random subset of otherwise reward-eligible periods, withhold reward. These omissions need to be experimentally marked so they are distinguishable from ordinary periods in which threshold was not reached.

This directly separates:

- Positive-event Kalman: no update from omission.
- RW: negative update around the eligible location.
- Direct rate learner: decreases its estimated reward rate given accumulated exposure.
- Ideal observer: uses the omission according to the known threshold and task structure.

A particularly informative comparison would hold target location and tracking exposure constant while varying whether the expected reward was delivered.

3. Manipulate reward rate independently of reward location

Keep the spatial reward field fixed, but change threshold, delivery probability, or refractory duration in separate blocks. Ideally this manipulation should be orthogonal to perceptual difficulty.

Predictions:

- Direct rate learners should adapt strongly because reward count per unit eligible exposure changes.
- Center-only Kalman primarily learns location and should be relatively insensitive once location is established.
- RW may alter field strength but not necessarily its spatial center.
- An ideal observer given the new task parameters should adapt immediately; an uninformed observer must infer the change.

This would clarify whether the animal learns “where reward is” or “where and at what rate reward is available.”

4. Insert unrewarded probe trials

After different learning histories, run short trials with:

- Normal target motion.
- No reward delivery.
- Target trajectories deliberately sampling locations where the models disagree.

Use gaze acquisition, switching, and saccade pull during these probes as the readout. This is especially valuable because the behavioral measurement is separated from the reward events that generated the belief.

Probe trajectories could present:

- One target near the old center and one near the new center.
- One target near the estimated center but another in a region with greater uncertainty.
- Equal-distance targets located in regions with different reward histories.

5. Revisit previously rewarded locations

Use a sequence such as:

\[
A \rightarrow B \rightarrow A.
\]

This tests whether the old value is retained.

- A local model-free field may show savings when returning to \(A\).
- A single-center Kalman model may move away from \(A\) and have to relearn it.
- RW behavior depends on how strongly negative evidence erased the old field.
- Forgetting predicts how much of \(A\) survives during the \(B\) block.

This is a particularly strong test of model-free spatial fields versus a single latent-center representation.

6. Occasionally create two reward regions

Even if the normal experiment retains one center, occasional two-center sessions would expose a major structural difference:

- A model-free spatial field can maintain two peaks.
- The current single-center Kalman must represent them using one mean and covariance, potentially placing its estimate between them.
- A single-center rate model has the same limitation.
- RW can be multimodal if its spatial field is unconstrained.

Probe trials presenting one target near each center would provide a clean behavioral test.

A practical initial design would be:

- Stable \(A\) period.
- Short omission-catch period at \(A\).
- Unsignaled switch to \(B\).
- Unrewarded \(A\)-versus-\(B\) probe trials.
- Return to \(A\).

That one design tests positive versus negative evidence, adaptation speed, forgetting, rate sensitivity, and single-center versus spatial-field representations.

Crucially, visibility, target velocity, target separation, and target-side identity should be randomized or balanced independently of these manipulations. Otherwise sensory difficulty could masquerade as learning-rate differences.

Before running the experiment, I would simulate every candidate model under several possible schedules and choose the schedule maximizing held-out disagreement—such as expected pairwise KL divergence in predicted acquisition/loss/switch hazards. That would turn the manipulation choice into an explicit model-identification problem rather than relying only on intuition.

xx returning to a previous location (!)
xx explicit coh manipulation so that it's easier/tougher to find new center?