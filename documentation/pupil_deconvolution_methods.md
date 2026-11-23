# Pupil deconvolution analysis

## Pupil acquisition and preprocessing

Pupil area and binocular gaze position were obtained from the left- and right-eye channels stored in the experimental structure. Eye-sample times were aligned to the experimental clock using the recorded eye-tracker timing and synchronization information. Samples with non-finite eye position or pupil measurements, extreme pupil values (more than six robust standard deviations from the session centre), or gaze positions outside the display were excluded. A blink was defined as a period in which valid measurements were unavailable from both eyes. Samples within 100 ms of invalid pupil measurements were excluded, and missing intervals no longer than 150 ms were linearly interpolated when bounded by valid samples. Each eye's pupil signal was centred and scaled using its robust median and median absolute deviation within session, after which the two available eye signals were averaged. The resulting trace was smoothed with a 100-ms moving-average kernel. By default, normalization was performed separately for each experimental session; day-level normalization was available as an alternative.

To reduce gaze-position-dependent measurement error, pupil measurements were corrected separately for each eye using the temporally corresponding eye-calibration session. Calibration pupil size was modelled as a quadratic function of horizontal and vertical gaze position,

\[
P = \alpha + \beta_x x + \beta_y y + \beta_{x^2}x^2 + \beta_{y^2}y^2 + \beta_{xy}xy + \varepsilon,
\]

with iterative median-absolute-deviation rejection of calibration outliers. The estimated spatial component, excluding the intercept, was subtracted from experimental pupil measurements. Each experimental session was assigned the most recent preceding calibration file; sessions reusing a calibration therefore shared its positional correction.

## Behavioural events and HMM states

Cross-validated state probabilities from the three-state sensory–motor hidden Markov model (SM3) were aligned to native eye-sample times using the recorded target-frame log when available and the model step times otherwise. At each model step, the hard state was the maximum-probability state among tracking the initially left target, tracking the initially right target and non-tracking. Target identities were canonicalized once at the beginning of each trial and retained thereafter. The reward-relative state identified whether the tracked target was closer to or farther from the reward centre.

Four transition classes were analysed: non-tracking to tracking, tracking to non-tracking, reward-closer to reward-farther tracking, and reward-farther to reward-closer tracking. A closer–farther event was accepted only when the HMM also indicated an actual change in tracked target identity. Both the source and destination states were required to persist for at least 100 ms. Transition time was defined as the first sample in the destination state. Reward-release times were transformed to the eye-aligned trial clock. Saccade onsets were detected from the synchronized binocular gaze trace using the common CoPs eye-movement detector. Blink onset was the first sample of a bilateral invalid-eye interval.

## Joint deconvolution model

The pupil trace was averaged into 50-ms bins. A single linear deconvolution model was fitted independently to each session by default. The design matrix contained finite-impulse-response regressors for the four HMM transitions (−1.5 to 3.0 s), saccade onsets (−0.5 to 1.0 s), blink onsets (−0.5 to 2.0 s) and reward releases (−1.5 to 3.0 s). Each event regressor consisted of one column for every 50-ms lag in its analysis window, allowing temporally overlapping pupil responses to be estimated simultaneously rather than removed by trial rejection. Separate saccade kernels were included for distinct calibration groups when a fitted unit contained more than one group. Slow pupil drift was modelled using a session-specific third-order polynomial over normalized elapsed session time. An optional quadratic eccentricity term could additionally be included.

The coefficients were estimated by penalized least squares,

\[
\hat{\boldsymbol\beta}=\arg\min_{\boldsymbol\beta}
\left\lVert\mathbf y-\mathbf X\boldsymbol\beta\right\rVert_2^2+
\lambda\left\lVert\mathbf D\boldsymbol\beta\right\rVert_2^2,
\]

where \(\mathbf y\) is the binned pupil signal, \(\mathbf X\) is the joint event and nuisance design matrix, and \(\lambda=1\) by default. The finite-impulse-response coefficients were ridge-regularized, whereas drift and association terms received only a negligible numerical penalty. Transition kernels were baseline-centred by subtracting their mean between −1.5 and −1.0 s. Model quality was summarized using in-sample root-mean-square error and coefficient of determination.

## State and spatial association models

State and spatial associations were estimated in two separate deconvolution models, each retaining the same transition, saccade, blink, reward and drift regressors described above. The state model included continuous HMM regressors for tracking probability and, conditional on tracking, probability of tracking the reward-closer target. Adjusted pupil estimates were reported for non-tracking versus tracking and, within tracked periods, reward-farther versus reward-closer tracking. Differences were tested using two-sided paired *t*-tests across independently fitted units (sessions by default).

The spatial model estimated pupil size as a joint function of gaze-to-reward distance and tracking accuracy. When `distance_tracking_only=True`, only 50-ms bins entirely classified as tracking one of the two targets were included, and tracking error was defined as Euclidean gaze distance from the HMM-tracked target. Otherwise, all valid bins were eligible and error was defined relative to the nearer target. Distances were expressed in degrees of visual angle and mean-centred within the fitted unit. Reward distance and target error could each be specified independently as either a linear effect or a continuous piecewise-linear spline. The spline basis used hinge functions with knots at the 25th, 50th and 75th percentiles of the corresponding observed predictor:

\[
f(x)=\beta_1(x-\bar{x})+\sum_k\beta_{k+1}
\left[\max(x-\kappa_k,0)-\overline{\max(x-\kappa_k,0)}\right].
\]

Thus, the spline was continuous but permitted its slope to change at each knot. Because reward distance and tracking error were entered jointly, each plotted association represented the estimated contribution of one predictor adjusted for the other and for all event-related and nuisance terms.

## Aggregation across sessions and days

Models were fitted independently at the session level unless day-level estimation was explicitly requested. Curves were subsequently aligned to a common time or predictor grid and aggregated across fitted units. Units could be weighted equally, by trial count or by the number of usable binned observations; equal-unit weighting treats each independently fitted session or day as one observation. Between-unit standard errors and 95% confidence intervals were calculated from the corresponding weighted variance and effective sample size. Raw source files, HMM prediction files and calibration files were tracked by file size and modification time. Locally cached prepared days and configuration-specific session fits were reused when these source signatures and all relevant preprocessing and model settings were unchanged.

