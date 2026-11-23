# Biological motivation for the reward-rate learning model

A reward-rate model also has a plausible biological interpretation, although it is less directly tied to one canonical signal such as the dopaminergic reward-prediction error.

It can be understood as two biologically implementable neural accumulators:

\[
\widehat r(c)=\frac{N(c)}{E(c)}
\]

where:

- \(N(c)\) is accumulated reward evidence credited to location \(c\).
- \(E(c)\) is accumulated opportunity or exposure while location \(c\) was sampled.
- Their ratio is the estimated reward rate at that location.

Neurally, \(N(c)\) could correspond to reward-gated synaptic potentiation of the recently active spatial representation. \(E(c)\) could correspond to slower activity-dependent adaptation, depression, or an eligibility/exposure trace that accumulates whenever that location is sampled. Divisive normalization—common throughout neural computation—could implement the approximate ratio.

This connects the model to several established ideas:

- **Average-reward reinforcement learning:** tonic dopamine has been proposed to reflect long-run average reward rate, while phasic dopamine represents momentary prediction errors.
- **Foraging theory:** reward rate per unit time is a central decision variable for evaluating patches and deciding when to leave or switch.
- **Bayesian rate estimation:** neural populations can approximately represent accumulated event counts and exposure, with uncertainty decreasing as evidence accumulates.
- **Reward-gated plasticity:** reward strengthens synapses carrying eligible spatial information; unrewarded occupancy accumulates evidence that the location has a low rate.
- **Divisive normalization:** provides a plausible circuit operation for converting accumulated reward and exposure signals into a normalized value.

The single-center rate model has an additional neural interpretation. A spatial population—possibly involving parietal, collicular, frontal eye-field, hippocampal, or striatal representations—maintains activity over candidate reward locations. Rewards increase activity near the recently eligible location, while unrewarded exposure suppresses it. Competition or normalization keeps the population focused around one inferred center.

## Relation to Rescorla–Wagner learning

The two accounts are not mutually exclusive. A rate estimate can itself be learned using prediction errors. For example,

\[
\hat r_{t+1}=\hat r_t+\alpha_t(R_t-\hat r_t\Delta t)
\]

is an error-driven update of reward rate. If \(\alpha_t\) decreases with accumulated exposure, it behaves like a count/exposure estimator. With a constant \(\alpha\), it becomes closer to Rescorla–Wagner learning.

Thus, the important empirical distinction is not necessarily “dopamine versus no dopamine.” It is whether the effective learning rate:

- remains approximately constant, as in standard Rescorla–Wagner learning; or
- decreases with accumulated experience and increases again through forgetting, as in the rate model.

A rate-model advantage would therefore support adaptive, confidence-weighted learning of reward frequency—not an absence of neural prediction-error signals.
