# Saccade-frequency analysis during visual tracking

## Purpose

This analysis asks whether the frequency of saccades during tracking changes as a function of the distance between the tracked target and the reward location. Its immediate purpose is descriptive: before fitting a recurrent-event hazard model, it estimates observed saccade rates while accounting for the amount of time during which a saccade could have occurred.

Tracking error is an important potential explanation for any apparent reward-distance effect. A target that is farther from reward may also be harder to track, and large tracking errors may themselves trigger corrective saccades. The analysis therefore reports both the raw relationship and a directly standardized relationship in which every reward-distance bin is evaluated at the same tracking-error distribution.

The implementation is contained in:

- `notebooks/saccTiming.ipynb`: configuration, data preparation, caching, analysis, and display.
- `notebooks/sacc_timing.py`: binning, exposure correction, standardization, day bootstrap, and plotting.
- `notebooks/attract_lm.py`: shared saccade detection and construction of the time-at-risk table.

## High-level analysis

### What is being estimated?

The primary descriptive quantity is the observed saccade rate:

\[
\text{saccade rate} =
\frac{\text{number of saccade onsets}}
     {\text{valid tracking exposure in seconds}}.
\]

This is different from simply counting saccades in each reward-distance bin. Some target–reward configurations occur much more often than others. Dividing by the available tracking time converts counts into a rate and prevents frequently visited configurations from appearing to have high saccade frequency merely because they were observed for longer.

The distance variable is the absolute distance in visual degrees between the tracked target and the reward location. It is not gaze-to-reward distance. Larger values mean that the target being tracked is farther from reward.

### Which saccades are included?

The analysis includes every detected saccade that begins while the animal is confidently tracking either target. The endpoint classification may be:

- maintain: tracking continues on the same target;
- switch: tracking changes to the other target;
- loss: the endpoint enters the nontracking state; or
- ambiguous: the postsaccadic state does not meet the confidence or stability criterion.

Endpoint classification is not used to decide whether an onset counts. This avoids selecting saccades according to their consequences. Acquisition and continued-nontracking saccades are excluded because they begin outside the tracked state.

### Why control for tracking error?

Tracking error is the distance between current gaze and the latency-adjusted position of the currently tracked target. A larger error may increase the need for a corrective saccade. If tracking error also varies with target–reward distance, a raw rate curve can mix two relationships:

1. a possible association between reward distance and saccade timing; and
2. the expected association between tracking error and corrective saccades.

The analysis controls for this without assuming a regression shape. Tracking error is divided into strata, rates are computed separately within distance-by-error cells, and those cell rates are averaged using the same error-stratum weights at every reward distance.

### Direct standardization

Let \(d\) index target–reward-distance bins and \(e\) index tracking-error strata. Within a day, the observed cell rate is

\[
r_{d,e}=\frac{N_{d,e}}{T_{d,e}},
\]

where \(N_{d,e}\) is the number of saccade onsets and \(T_{d,e}\) is valid tracking exposure.

Let \(w_e\) be the proportion of all valid tracking exposure found in error stratum \(e\). The standardized rate for distance bin \(d\) is

\[
r_d^{\mathrm{standardized}}
=\sum_e w_e r_{d,e}.
\]

The weights \(w_e\) are held constant across distance bins. Consequently, the standardized curve cannot change merely because high-error samples are more common at one reward distance than another.

This is a descriptive standardization, not a fitted hazard model. It controls only for the stratification variable and does not establish a causal reward effect.

### Unit of inference

Rates are first calculated within experimental day. Population curves are equal-day averages, so a day with many more samples does not automatically dominate the result. Confidence intervals are obtained by resampling complete days with replacement. This retains the dependence among samples, trials, and blocks within a day.

## Data preparation

### Dataset selection

The default notebook configuration analyzes Kaki and Lychee independently from 2 July onward through the newest available session. It uses held-out predictions from the three-state SM3 model and retains only trials with positive background noise (`background_noise_gt=0`). Control trials are therefore excluded.

The animal selection can be a single animal, `"both"`, or a sequence such as `("kaki", "lychee")`. All summaries and figures are produced separately by animal.

### Tracking-state definition

Tracking state is taken from the smoothed SM3 state probabilities. At each time point, the winning state must be target 1 or target 2 and its probability must be at least 0.5. The tracked state must have remained stable for 50 ms before the time point can contribute to the risk set.

Because smoothed state probabilities use information surrounding a time point, the resulting states are retrospective labels rather than strictly online estimates. A future prospective hazard analysis could repeat the procedure with filtered state probabilities.

### Saccade detection

Saccades are detected by the shared attractor-analysis detector. When native-resolution eye data are available, detection uses that native trace. The default criteria are:

- speed threshold: 30 degrees per second;
- minimum amplitude: 0.5 degrees;
- minimum duration: 8 ms;
- maximum duration: 300 ms;
- minimum presaccadic state probability: 0.5;
- required presaccadic state stability: 50 ms; and
- postsaccadic stability window: 50 ms for classifying the endpoint transition.

Failure to obtain a stable postsaccadic label produces an ambiguous transition, but the saccade onset is still included because ambiguous events are among the requested event types.

### Construction of tracking exposure

The time-at-risk table is built on the aligned SM3 analysis grid. A row contributes exposure only when:

- time, gaze, and both target positions are finite;
- gaze and target data are marked available;
- the winning SM3 state is one of the two tracked states;
- state probability meets the threshold; and
- the tracked state has met the stability requirement.

Risk intervals begin after the end of a detected saccade or at the first eligible sample. They are split by missing or unusable samples, gaps in time, and changes in the hard tracking state. Ongoing saccades do not contribute exposure. The last eligible grid bin before an included saccade onset receives `event=1`; other eligible bins receive `event=0`.

Each row stores its actual exposure duration. Saccade counts are always divided by summed exposure duration, rather than by the number of grid rows.

## Sensorimotor latency and spatial predictors

The center of the latency window is the fitted SM3 sensorimotor latency for the corresponding block. The default offset is zero.

Target geometry is averaged over a ±25 ms window centered on the latency-adjusted time. Gaussian weights are used, with standard deviation equal to half the half-window:

\[
\sigma = 12.5\ \text{ms}.
\]

Samples closer to the fitted latency therefore receive more weight. The upper end of the window is clipped at the current risk time so that future target positions cannot enter a predictor.

For each risk row, the analysis calculates:

- `tracked_target_reward_distance_deg`: distance between the latency-averaged tracked-target position and reward;
- `tracking_error_deg`: distance between current gaze and the latency-averaged tracked-target position;
- the fitted latency, spread, averaging method, and number of samples contributing to the window.

The reward position is fixed within the trial. The target position is latency adjusted; gaze is evaluated at the current risk time.

## Binning and rate calculation

### Quantile bins

The default analysis uses:

- 10 tracked-target–reward-distance bins; and
- 5 tracking-error strata.

Bin boundaries are exposure-weighted quantiles rather than unweighted sample quantiles. Thus, each bin is designed to contain a similar amount of valid tracking time, not merely a similar number of rows. Bins and strata are calculated independently for each animal.

The plotted x-coordinate of each distance bin is the exposure-weighted mean target–reward distance of the observations in that bin.

### Raw rates

For every day and distance bin, events and exposure are summed across tracking-error strata:

\[
r_d^{\mathrm{raw}} = \frac{\sum_e N_{d,e}}{\sum_e T_{d,e}}.
\]

These day-level rates form the gray curves in the raw-rate panel.

### Error-standardized rates

Cell rates are retained only when a day-by-distance-by-error cell has at least 1 second of exposure. By default, a day-by-distance estimate must retain at least 80% of the error strata, corresponding to at least four of five strata. The common exposure weights are renormalized over the retained strata before averaging.

This coverage rule reduces unstable rates from very sparse cells. It also means that the standardized curve can have a narrower displayed distance range than the raw curve when extreme distances lack adequate support across error strata.

### Across-day summaries and uncertainty

The default settings are:

- 2,000 bootstrap samples;
- 95% confidence intervals;
- random seed 2026; and
- at least 60% of days contributing to a displayed bin.

For each bootstrap sample, complete days are sampled with replacement and their rates are averaged. The reported confidence interval is the percentile interval of the bootstrap distribution. A bin failing the minimum day-coverage rule is returned as missing rather than extrapolated.

## Output figures

### Main three-panel figure

The main figure is generated separately for each animal.

1. **Observed data coverage.** A heat map displays valid tracking exposure in minutes for every reward-distance-by-tracking-error cell. This reveals sparse regions and shows whether reward distance and tracking error have overlapping support.
2. **Observed rate.** The raw saccade rate is plotted against tracked-target–reward distance. Gray lines show individual days; the black line is the equal-day mean and its band is the day-bootstrap interval.
3. **Common tracking-error distribution.** The directly standardized rate is plotted in the same units. Gray lines again show individual days; the colored line and band show the equal-day summary.

### Tracking-error-stratified figure

A second figure plots the rate-versus-distance relationship separately for every tracking-error stratum. These are observed stratified rates with day-bootstrap intervals. This plot checks whether a standardized trend is shared across error levels or is driven by a single stratum.

### Numerical outputs

The notebook displays:

- number of days, blocks, and trials;
- number of included saccade onsets;
- total valid tracking exposure in minutes;
- overall saccade rate;
- raw distance-bin rates and confidence intervals;
- standardized distance-bin rates and confidence intervals; and
- the number of days contributing to every bin.

The result dictionary also retains the row-level risk set, day-level cell rates, pooled coverage cells, bin boundaries, standardization weights, and bootstrap summaries.

## Caching and reproducibility

Building the risk set requires loading raw gaze data and SM3 predictions and detecting saccades. The notebook therefore saves an animal-specific Joblib cache under:

`output/attract/saccade_timing`

The cache filename records the date range, fitted-latency specification, latency offset, spread, weighting method, state-stability setting, probability threshold, background-noise filter, and included transition types.

On later runs, a cache is reused only when it contains the required distance, tracking-error, event, and exposure columns. Set `REBUILD_RISK_SET=True` to force reconstruction after changing preparation code or settings.

The real dataset is intentionally not loaded as part of code validation. The implementation was checked with synthetic multi-day risk sets, including successful calculation of raw and standardized summaries and rendering of both figures.

## Interpretation

If the raw relationship weakens substantially after standardizing tracking error, much of the observed timing pattern can be explained by saccades being more frequent when gaze is farther from the tracked target.

If a distance relationship remains after standardization and appears consistently within tracking-error strata, target–reward distance contains timing information beyond the marginal distribution of tracking error. This remains an association: reward distance may covary with other omitted quantities such as target velocity, coherence, trial time, or time since the preceding saccade.

The frequency analysis does not by itself estimate directional reward bias. It identifies when saccades occur, not where they land. The subsequent timing-aware reward-bias section combines these rates with the reward-axis endpoint displacement of each saccade and distinguishes:

- reward-axis bias per saccade, in degrees; and
- accumulated reward-axis bias per unit tracking time, in degrees per second.

The frequency-only results should still be interpreted independently before examining this extension.

## Implemented timing-aware reward-bias extension

### Reward-axis endpoint bias

Each event-marked risk row is matched to its detected saccade within animal, day, block, and trial. The default maximum onset-time discrepancy is 100 ms, and at least 90% of risk-set onsets must be matched. The notebook displays the match fraction and maximum observed discrepancy before plotting bias results.

For saccade \(i\), let \(\mathbf{e}_i\) be its endpoint, \(\mathbf{t}_i\) the latency-adjusted tracked-target position, and \(\mathbf{r}_i\) the reward position. Signed reward-axis bias is

\[
b_i=(\mathbf{e}_i-\mathbf{t}_i)\cdot
\frac{\mathbf{r}_i-\mathbf{t}_i}
     {\lVert\mathbf{r}_i-\mathbf{t}_i\rVert}.
\]

Positive values indicate an endpoint toward reward relative to the tracked target; negative values indicate an endpoint away from reward. The measure is expressed in visual degrees and is identical to the observed reward-axis definition used in the attractor posterior-predictive analysis.

This remains an observed directional measure. Center bias, ordinary target correction, and the other target can also project onto the reward axis, so the quantity is not automatically reward-attributed attraction.

### Bias per saccade and accumulated bias

Within every day-by-distance-by-error cell, the extension calculates:

\[
\text{mean bias per saccade}_{d,e}
=\frac{1}{N_{d,e}}\sum_{i\in(d,e)}b_i
\]

and

\[
\text{bias rate}_{d,e}
=\frac{\sum_{i\in(d,e)}b_i}{T_{d,e}}
=r_{d,e}\times\text{mean bias per saccade}_{d,e}.
\]

The latter is signed reward-axis endpoint displacement accumulated per second of valid tracking time. Both outcomes are standardized to the same tracking-error distribution used by the frequency analysis. A cell requires at least five matched saccades to contribute to the per-saccade curve. Bias-rate cells use the existing minimum-exposure criterion because a cell containing exposure but no saccade contributes zero accumulated displacement.

The main bias figure contains:

1. tracking-error-standardized saccade frequency in saccades per second;
2. tracking-error-standardized reward-axis bias in degrees per saccade; and
3. tracking-error-standardized accumulated reward-axis bias in degrees per second.

Days remain the inferential and bootstrap units.

### Distance-dependent timing counterfactual

The extension also asks whether preferential timing across target–reward distances changes the mean bias observed among saccades. The observed event-weighted mean is compared with a counterfactual that removes distance-dependent variation in saccade frequency while preserving the average saccade rate within each tracking-error stratum.

For each day and error stratum, the counterfactual replaces the cell-specific rate \(r_{d,e}\) with its exposure-weighted mean across distance bins. Endpoint-bias values and the joint exposure distribution are left unchanged. The reported distance-timing difference is

\[
\text{observed event-weighted bias}
-\text{bias without distance-dependent timing}.
\]

A positive difference means that saccades occur disproportionately at reward distances where their reward-axis bias is more positive. A negative difference means that the observed timing distribution suppresses mean reward-axis bias. Day-bootstrap intervals quantify across-day uncertainty.

The numerical result also retains a stricter constant-timing counterfactual in which rate variation across both distance and tracking-error cells is removed. The plotted comparison emphasizes the error-preserving counterfactual because it isolates distance-dependent timing more directly.

## Implemented post-saccade dwell analysis

The final notebook section asks a distinct temporal question: whether the signed reward-axis bias of one saccade predicts how long tracking remains without another saccade.

The primary analysis is restricted to maintain saccades. Switch and loss events do not preserve the same tracked-target reference after the endpoint, making “remaining there” ambiguous. Each maintain saccade is linked to the immediately following eligible tracking-risk interval in the same day, block, and trial. The interval must begin no more than 150 ms after the preceding saccade ends.

The next detected eligible saccade is treated as an event. An interval that instead ends at a state change, missing-data boundary, or trial boundary is retained as right-censored. The analysis reports:

- an unadjusted Kaplan–Meier curve for remaining without another saccade;
- the subsequent saccade rate per second of eligible tracking exposure; and
- restricted mean dwell time through a prespecified 1-second horizon.

Preceding reward-axis bias is divided into five bins. The adjusted rate and restricted-mean curves are standardized over five strata of presaccadic tracking error, with days retained as the bootstrap units.

Presaccadic rather than postsaccadic tracking error is the primary adjustment. Reward-axis bias is itself a component of postsaccadic error magnitude, so conditioning on endpoint error creates a deterministic support problem and may block part of the pathway through which endpoint direction affects subsequent stability. Postsaccadic error is retained in the episode-level table for later mediation or conditional analyses.

Lower subsequent saccade rate and higher restricted mean dwell indicate greater stability after the preceding saccade. These remain associations: bias may mark other aspects of saccade geometry or behavioral state that influence subsequent timing.

### Tracked-target–reward-distance version

A matched three-panel analysis replaces preceding reward-axis endpoint bias
with the absolute distance between the currently tracked target and reward at
the preceding saccade onset. The target position is the same latency-adjusted
tracked-target geometry stored in the timing risk set. The outcome remains the
time from that saccade endpoint to the next eligible saccade or censoring
boundary.

Distance can be divided either into quantile bins or user-specified bins over
the linked maintain-saccade episodes. The notebook defaults to manual edges
concentrated below 6 degrees so that close-distance behavior is not compressed
into one broad quantile bin. The x-coordinate in the adjusted panels is the
mean distance among episodes in each bin, expressed in visual degrees. It is
therefore a bin center determined by the observations, not the minimum edge of
the bin. The panels show:

1. unadjusted Kaplan–Meier dwell survival by distance bin;
2. subsequent saccade rate standardized to a common presaccadic-error
   distribution; and
3. restricted mean dwell through the prespecified horizon, standardized to the
   same presaccadic-error distribution.

This version asks whether saccades made while the tracked target is farther
from reward are followed by shorter or longer stable tracking intervals. It
does not use gaze-to-reward distance and does not replace the directional-bias
analysis: target-to-reward distance describes the task geometry, whereas
reward-axis endpoint bias describes where the saccade landed within that
geometry.

The accompanying support table reports each bin's observed minimum, observed
maximum, mean distance, number of episodes, available days, and number of days
contributing to the adjusted-rate estimate. Empty manual bins are omitted. A
close-distance bin can also disappear from panels 2 and 3 if it fails the
minimum episode, tracking-error-stratum, or day-coverage rules; the plot does
not extrapolate into unsupported distances.

## Limitations and next steps

The current analysis has the following limitations:

- Direct standardization controls tracking error only. It does not control coherence, target velocity, trial progress, block, or reward history.
- It does not explicitly model the refractory period or time since the preceding saccade.
- Quantile binning is descriptive and may obscure structure within bins.
- Smoothed SM3 states provide retrospective rather than prospective state labels.
- Day-bootstrap intervals quantify across-day variability but do not turn the descriptive association into a causal effect.
- The selected ±25 ms Gaussian window is a prespecified smoothing choice. A timing-specific latency sensitivity analysis would be needed to establish robustness for this outcome.

The natural next step is a discrete-time recurrent-event hazard model. Such a model can retain the observed exposure structure while incorporating time since the preceding saccade, flexible reward-distance and tracking-error effects, additional controls, and held-out predictive evaluation.

## Implemented time-weighted reward-axis gaze-bias analysis

### Scientific question

Bias per saccade describes where a typical saccade lands, but it does not
describe where gaze spends its time. A rewardward endpoint that is corrected
almost immediately has less influence on ongoing gaze position than the same
endpoint followed by a long stable interval. The time-weighted analysis asks
whether the coupling between endpoint direction and subsequent dwell time
increases or decreases rewardward gaze occupancy.

For each linked maintain saccade, (b_i) is its signed reward-axis endpoint
bias and (d_i) is the duration of its immediately following eligible
tracking interval. The observed time-weighted bias is

\[
B_{\mathrm{observed}}
=\frac{\sum_i b_i d_i}{\sum_i d_i}.
\]

Positive values mean that, during the analyzed post-saccadic tracking
intervals, gaze occupies positions toward reward relative to the tracked
target. The units are degrees: equivalently, the numerator is measured in
degree-seconds and is divided by seconds of eligible dwell.

### Spatial-only shuffled-duration counterfactual

The analysis separates endpoint geometry from endpoint-duration coupling. It
constructs strata defined by animal, day, block, target-to-reward-distance
quintile, and presaccadic-tracking-error quintile. Within each stratum it
breaks the pairing between endpoint bias and dwell duration while retaining
both marginal distributions.

Rather than drawing an arbitrary finite number of shuffles, the code computes
the exact mean over all possible within-stratum duration permutations. Every
endpoint in a stratum therefore receives that stratum's mean dwell duration:

\[
B_{\mathrm{spatial}}
=\frac{\sum_g\sum_{i\in g}b_i\bar d_g}{\sum_i d_i},
\]

where (g) indexes the shuffle strata. This is the expected time-weighted
bias if rewardward and reward-opposing endpoints had exchangeable dwell
durations among otherwise similar observations.

The timing contribution is the paired contrast

\[
B_{\mathrm{timing}}=B_{\mathrm{observed}}-B_{\mathrm{spatial}}.
\]

A positive value means that rewardward endpoints persist longer than
comparable endpoints and therefore amplify rewardward gaze occupancy. A
negative value means endpoint-duration coupling suppresses it. Zero means
that the dwell weighting does not alter the spatial-only estimate.

### Estimation and uncertainty

All three quantities are first calculated independently within day. The
population estimate is the equal-day mean, and confidence intervals resample
complete days with replacement. Gray points and connecting lines in the plot
show the day estimates. The colored points and error bars show the across-day
mean and day-bootstrap interval.

The notebook reports `dwell_in_swappable_strata` as a diagnostic. It is the
dwell-weighted fraction of episodes belonging to strata with at least two
observations. Singleton strata cannot contribute to identifying
endpoint-duration coupling because there is no alternative duration with
which to pair their endpoint. A low value indicates that the requested
day/block/distance/error stratification is too fine for the available data.
The number of distance and error strata and whether shuffling is constrained
within pooled data, day, or day-and-block groups are exposed as notebook
parameters.

By default, all observed eligible dwell time is used. An optional maximum
dwell duration can be specified as a sensitivity analysis so unusually long
intervals cannot dominate the time weighting.

### Interpretation limits

This implementation is an event-based endpoint-held approximation. It treats
the saccade endpoint bias as the gaze bias maintained throughout the linked
dwell interval. It does not yet integrate the continuously sampled gaze trace,
so postsaccadic drift or smooth tracking corrections within the interval are
not represented. A subsequent continuous-sample implementation should compute
the reward-axis projection of gaze relative to the latency-adjusted tracked
target at every eligible time sample and integrate that quantity directly.

The timing contribution is a conditional descriptive contrast, not a causal
effect. Stratification controls coarse differences in reward distance and
presaccadic error and preserves day and block, but coherence, target motion,
saccade amplitude, or other behavioral-state variables can still affect both
endpoint direction and dwell duration.

### Error- and coherence-control sensitivity analysis

The notebook additionally compares four counterfactual specifications:

1. reward-distance strata only;
2. reward-distance and presaccadic-error strata;
3. reward-distance and coherence strata; and
4. reward-distance, presaccadic-error, and coherence strata.

Coherence uses the task-defined `targetVisibility` values exactly rather than
quantile bins. Error remains divided into configurable quantile strata. The
observed dwell-weighted estimate is unchanged across specifications; what
changes is which dwell durations are considered exchangeable when constructing
the spatial-only counterfactual. Consequently, the comparison tests whether
the endpoint-duration coupling survives conditioning on error, coherence, or
both.

This sensitivity comparison defaults to `shuffle_grouping="pooled"`: day and
block do not define shuffle cells, which avoids an excessive number of
singletons when coherence is added. The observed and counterfactual values are
nevertheless calculated within day, and days remain the unit of inference and
bootstrap resampling. Stricter `day` and `day_block` grouping options are
available. Because pooled counterfactual dwell weights can differ in total
within a particular day, each day's counterfactual is normalized by its own
sum of assigned counterfactual dwell weights.

The reported swappable-dwell fraction should be compared across all four
specifications. If adding a control sharply lowers this fraction, a changed
timing estimate may reflect weak overlap rather than genuine adjustment. The
pooled analysis improves overlap but assumes that, conditional on the selected
strata, durations are exchangeable across days and blocks. Results should
therefore be checked against the stricter grouping options when coverage
permits.

### Conditional curves across coherence and tracking error

The aggregate control comparison conditions the duration permutation but
averages over the control variable. A second set of figures makes that
conditioning explicit by plotting the estimates across the variable itself.

For the coherence figure, each task-defined `targetVisibility` level is shown
separately. The spatial-only counterfactual exchanges dwell durations only
within the same coherence level, target-to-reward-distance stratum, and
presaccadic-error stratum. The resulting curves therefore show how observed
dwell-weighted bias and endpoint-duration coupling change across coherence
after coarse control for presaccadic error and reward distance.

For the tracking-error figure, presaccadic error is divided into configurable
quantile bins. Dwell durations are exchanged only within the same error bin,
target-to-reward-distance stratum, and exact coherence level. These curves show
how the estimates change across initial tracking error after control for
coherence and reward distance.

Each conditional figure contains two panels:

1. observed dwell-weighted bias and the spatial-only counterfactual; and
2. their paired difference, interpreted as the timing contribution.

A positive timing contribution at one level means that rewardward endpoints
have longer dwell than comparable endpoints within that portion of the
coherence/error distribution. A negative value means that rewardward
endpoints are corrected sooner. Gray curves in the timing panel are individual
days; colored lines and bands are equal-day means and day-bootstrap intervals.
As in the aggregate sensitivity analysis, pooled, day, and day-block shuffle
grouping are available, with pooled grouping used by default for coverage.

### Zero-referenced symmetric spatial–timing counterfactual

The shuffled-duration contrast defines timing relative to the observed mean
endpoint distribution. A separate factorial counterfactual addresses a
different question: whether dwell-duration asymmetry would create rewardward
bias if positive and negative endpoint deviations were equally represented
around zero.

Episodes are divided by absolute reward-axis-bias magnitude, target-to-reward
distance, presaccadic tracking error, and exact coherence. Within every cell,
positive and negative endpoints must both meet a configurable minimum count.
The symmetric spatial reference assigns half of the cell's endpoint mass to
each sign and uses the pooled mean absolute-bias magnitude for both signs. This
guarantees zero directional bias when dwell is independent of endpoint sign.

The calculation evaluates a two-by-two conceptual design:

| Endpoint distribution | Dwell relationship | Quantity |
|---|---|---|
| Symmetric | Sign independent | Zero reference |
| Observed | Sign independent | Spatial main effect |
| Symmetric | Observed positive/negative dwell | Timing main effect |
| Observed | Observed cell-mean dwell | Reconstructed full bias |

The spatial-by-timing interaction is

\[
B_{\mathrm{interaction}}
=B_{\mathrm{full}}-B_{\mathrm{spatial}}-B_{\mathrm{timing}}.
\]

Consequently, spatial, timing, and interaction terms sum exactly to the
reconstructed full bias. A positive timing main effect means that positive
reward-axis endpoints have longer mean dwell than matched negative endpoints
when evaluated on a sign-balanced endpoint distribution. This effect may have
a different sign from the shuffled-duration contrast because the two use
different spatial references.

The factorial calculation uses cell means and is therefore an approximation
to the exact individual-episode dwell-weighted result. The figure overlays the
exact bias on the retained matched support as an open diamond. The reported
reconstruction error quantifies its difference from the reconstructed full
bar, and the matched-episode fraction reports how much of the finite episode
sample has adequate positive and negative support. A small reconstruction
error and high matched fraction are necessary for a persuasive decomposition.

Uncertainty is calculated by resampling complete days and recomputing the
entire cell matching and factorial decomposition in every bootstrap draw.
Distance, error, and absolute-bias bin counts and the minimum per-sign cell
count are exposed in the notebook. Coarser bins improve overlap but represent
the dwell relationship less finely; finer bins reduce approximation bias but
can exclude much of the data.

The aggregate decomposition matches within each exact coherence value and
therefore controls for coherence, but its final bars average over those
values. The coherence-stratified extension repeats the full decomposition at
each exact task coherence level. Absolute-bias, target-to-reward-distance, and
presaccadic-error bin boundaries are calculated once from the complete sample
and reused at every coherence level, making the resulting curves directly
comparable. Within a coherence level, matching still conditions on reward
distance and presaccadic tracking error. The figure shows spatial, symmetric
timing, spatial-by-timing interaction, and full bias as functions of
coherence; the exact matched-support full bias is overlaid in the final panel.

Because sign overlap can differ by coherence, matched-episode fraction and
reconstruction error are reported separately for every level. Apparent
coherence moderation is most credible when it is not driven by a sharp loss
of matched support and when the reconstructed and exact full estimates remain
close. As elsewhere, these are standardized descriptive contrasts rather than
causal effects of coherence.
