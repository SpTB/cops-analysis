
**Does a learned reward landscape change what the animal sees, which sensory information it selects, or how that information controls its eyes?**

Those mechanisms can all improve apparent tracking, but they imply different computations and recording targets.

## What is already established?

**1. Reward biases target selection.**  
Monkeys preferentially orient toward more valuable targets. In two-target pursuit experiments, anticipated reward biased the initial eye movement toward the higher-reward target, beyond its relatively modest effect on single-target tracking. This already establishes a role in competition between targets—not just general motivation. [Joshua and Lisberger, 2012](https://pubmed.ncbi.nlm.nih.gov/22357868/)

**2. Reward changes movement execution.**  
Rewarded saccades can have shorter latencies, higher peak velocities and lower variability. Importantly, this does not necessarily mean greater amplitude: speed, precision and endpoint bias are separable effects. [Takikawa et al., 2002](https://pubmed.ncbi.nlm.nih.gov/11807582/)

**3. Reward modulates visual and visuomotor responses—but increased firing is not necessarily better perception.**  
A particularly relevant V4 study found that behavioral attention followed **relative reward**, whereas neuronal responses primarily followed **absolute reward**. Neural response enhancement and perceptual improvement could therefore dissociate. [Baruni et al., 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4624579/)

Likewise, reward can influence superior-colliculus activity through both anticipatory baseline changes and stimulus-evoked response gain. These are different ways of biasing the sensorimotor pathway. [Ikeda and Hikosaka, 2003](https://pubmed.ncbi.nlm.nih.gov/12925282/)

So **“reward influences eye movements” would not be the novel contribution**. The opportunity is to identify *how a continuous spatial value field dynamically reorganizes the ongoing loop*.

## The most interesting questions for your task

### 1. Does reward improve sensory fidelity—or mainly change selection and readout?

This would be my first priority.

At the **same coherence, retinal eccentricity and target motion**, does a valuable target have:

- A more accurate neural representation of position or motion?
- More accurate subsequent gaze corrections?
- Or simply a greater probability of being selected and retained?

These outcomes distinguish three possibilities:

| Mechanism | Expected signature |
|---|---|
| Better sensory representation | Improved stimulus decoding, potentially accompanied by reduced estimation error |
| Stronger selection/readout | Greater influence on gaze without improved sensory encoding |
| Stronger motor control | Different error-to-movement responses despite similar sensory estimates |

Your randomized coherence manipulation is valuable here. It lets us ask whether reward compensates for weak evidence, changes the weighting of that evidence, or fails once the target becomes insufficiently visible.

However, **a reward-related increase in fitted `K` would not settle this**. Behavioral Kalman gain is not equivalent to neuronal response gain, and its interpretation depends on the model.

### 2. Does the landscape merely rank targets—or exert a spatial pull on gaze?

These are importantly different:

- **Selection:** choose whichever target currently has greater value.
- **Spatial attraction:** displace gaze toward the rewarding region, even while following the same target.

Your existing reward-pull analysis gets directly at this distinction.

The particularly informative cases are when the reward center lies **off the axis connecting gaze and the target**. A reward-directed component of endpoint error is then harder to explain as ordinary target-directed correction or undershoot.

We could ask whether this attraction:

- Persists during nontracking.
- Becomes stronger at low coherence.
- Follows a fixed screen location or remains attached to a previously valuable target.
- Improves reward collection while potentially worsening target-centering accuracy.

Reward effects on endpoints are not themselves unexplored. The interesting extension is their expression during **continuous, uncertain tracking through an invisible spatial reward field**.

A useful conceptual advantage of your task is that a rewarding location is not necessarily a *more probable target location*: **what is valuable and what is visually likely are different things.**

### 3. Does relative value allocate attention, while absolute value regulate engagement?

Suppose two moments have the same difference between target values, but:

- At one moment, both targets are highly valuable.
- At the other, both are relatively unrewarding.

Should target preference be similar, but overall tracking effort differ?

We can distinguish effects of:

- **Value difference:** which target is selected.
- **Mean/total value:** how strongly the animal engages with the task.

Possible engagement effects include reacquisition rate, tracking occupancy, corrective-saccade frequency, vigor and tolerance of temporary poor visibility.

This connects directly to our earlier discussion about acquisition and loss: **we should test whether total engagement changes, rather than require it to remain constant by model construction.** The separation between absolute and relative reward effects already has experimental precedent, but its organization during this continuous loop remains an interesting question.

### 4. How quickly—and predictively—is the loop reconfigured as targets traverse the landscape?

Even with a completely learned, stationary reward field, target values change continuously because the targets move.

That lets us ask:

- Does control reflect the target’s **current**, delayed, or anticipated future value?
- Does tracking improve before a target enters the rewarding region?
- Does preference persist after it leaves?
- Is there hysteresis: different behavior when entering versus exiting the same value contour?
- Does reward stabilize tracking at the cost of slower switching when circumstances change?

This is more informative than a single high-versus-low-reward comparison.

Your stochastic target motion could also support **system-identification analyses**: estimate how unexpected target-motion changes affect subsequent gaze, conditional on reward value and coherence. Brief randomized visual perturbations would make that inference substantially cleaner.

Pursuit studies provide evidence that reward can alter visual–motor transformation, but we should not assume the same mechanism explains your predominantly saccadic tracking. [Sensorimotor-linked reward study](https://pmc.ncbi.nlm.nih.gov/articles/PMC10803645/)

## What would make the conclusions convincing?

The main challenge is the closed loop: better tracking changes retinal input and reward delivery, which then affect subsequent behavior.

I would therefore distinguish:

- **Total reward effects**, including changes in target selection.
- **Within-target effects**, comparing performance while the same target is selected.

Otherwise, conditioning everything on tracking state could remove the very selection effect we want to explain. Conversely, pooling states could make increased selection look like improved sensory precision.

We would also need controls for geometry, target overlap, saccade amplitude/direction, recent reward, licking and arousal. Stable, well-learned periods would help separate value expression from learning.

**My strongest proposed main question is: does spatial value improve the fidelity of sensorimotor processing, or primarily redistribute control toward valuable targets?** The spatial-pull and absolute-versus-relative-value questions are excellent complementary aims.

For this narrower focus, I would shift recording priority toward **a sensory population together with an oculomotor population**—for example, MT/V4 alongside LIP/FEF—rather than relying on OFC plus LIP alone. That gives us a better chance of distinguishing altered sensory representation from altered downstream use of that representation.

**For the question we have narrowed down, I would favor V4 + FEF over V4 + SEF.** FEF offers a better-established connection between visual processing, attentional selection and saccade preparation, including direct evidence of attention-dependent interactions with V4. SEF becomes especially attractive for questions about maintaining versus abandoning a strategy, conflict and executive control. These are differences in emphasis, not exclusive functions. [Gregoriou et al., 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3297082/), [Stuphorn et al., 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC2822692/)


# ANALYSIS
I would organize the analyses around **where reward changes the transformation from visual input to gaze**, rather than simply identifying reward-responsive neurons.

## First: two essential prerequisites

- **Map V4 receptive fields and FEF visual/movement fields**, preferably obtaining overlapping coverage. During tracking, the selected target is often foveal and the alternative peripheral; we must not mistake that difference for attention or value.
- **Record several reward-center locations while the population remains stable.** Within one fixed-center block, reward value is a deterministic function of screen position. Multiple centers let us ask whether the same spatial configuration produces different neural responses when its value changes.

For the initial analyses, use well-learned portions of blocks and reconstruct retinal stimulation from actual display frames and eye position.

## 1. Does reward change V4 sensory responses independently of stimulation?

Fit time-resolved encoding models for individual neurons and populations.

Start with:

- Retinal target positions, visibility/coherence, texture and motion.
- Eye position and recent saccades.
- Target overlap and background.
- Recent reward delivery, licking and pupil measures.

Then add:

- Value of the target inside the receptive field.
- Value of the competing target.
- Value × coherence and value × stimulus-response interactions.

Compare **held-out neural prediction**, not just firing-rate differences between high- and low-value periods.

This would tell us whether reward changes response strength, spatial tuning or sensitivity to visibility. But **response enhancement alone would not establish improved sensory fidelity**: reward-related firing changes and perceptual benefits can dissociate. [Baruni et al., 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4624579/)

**Main figure:** stimulus-response curves across coherence, separated by target value, with geometry matched.

## 2. Does reward improve—or bias—the sensory representation?

Decode task-relevant stimulus properties from the V4 population:

- Target presence within the sampled region.
- Target position relative to gaze.
- Other stimulus features supported by the recorded neurons’ tuning.

I would not assume V4 will support precise motion decoding merely because the targets move.

Use a common, balanced decoder and compare held-out performance across **value × coherence**. Also train under one reward condition and test under another.

Separate:

- **Accuracy:** distance between decoded and actual target position.
- **Bias:** whether decoded position shifts toward the reward center.
- **Variability:** trial-to-trial dispersion at matched stimulation.

That distinction matters: reward could produce a stronger representation, a more accurate representation, or a systematically displaced one.

**Main figure:** decoding error and reward-directed decoding bias versus coherence.

Better decoding would indicate more accessible stimulus information in the sampled population—not, by itself, proof of a better subjective percept.

## 3. Does FEF encode target selection separately from movement execution?

Use an independent localizer to characterize visual, visuomovement and movement-related responses. FEF–V4 interactions can differ substantially between these response classes. [Gregoriou et al., 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3297082/)

Then examine activity around:

- Initial target acquisition.
- Target-to-target switches.
- Corrective saccades within tracking bouts.
- Tracking loss and reacquisition.

Ask separately whether activity predicts:

1. **Which target will be selected.**
2. **When a saccade will occur.**
3. **Its direction, amplitude and peak velocity.**

For example, value could alter a visual target-selection signal without changing the motor command conditional on that selection—or affect both.

**Main figure:** selection-related and movement-related population signals aligned to acquisition, switching and corrective saccades.

## 4. Where does reward-directed endpoint bias arise?

For each saccade, model the endpoint using target-directed correction and reward-directed displacement jointly, accounting for target motion during the saccade.

Then ask:

- Is a reward-directed bias already present in the V4 decoded target position?
- Does it emerge in FEF despite an approximately unbiased V4 representation?
- Does FEF activity predict the residual endpoint displacement beyond geometry and V4 activity?
- Does value instead affect speed or endpoint variability without a directional displacement?

The informative cases are those where reward lies **off the target-directed movement axis**. They help separate attraction toward reward from ordinary undershoot.

**Main figure:** reward-directed endpoint residuals against V4 and FEF population estimates.

Absence of a V4 bias would not exclude sensory biases elsewhere, but the comparison would constrain the mechanism.

## 5. Does reward change communication between V4 and FEF?

This is the major benefit of simultaneous recordings.

Fit models predicting future FEF activity from:

- Visual and behavioral history.
- FEF’s own recent activity.
- Earlier V4 population activity.
- Interactions between V4 activity, value and coherence.

Run the complementary FEF-to-V4 analysis. Cross-validated low-dimensional models can ask whether reward changes **which population patterns predict the other area**, rather than merely increasing average firing.

Then test whether those shared signals improve prediction of upcoming gaze behavior.

Gamma/spike–field coupling could be a secondary analysis, but I would prioritize population prediction over a catalogue of coherence changes. Lagged prediction and synchronization are **not proof of directed causal influence**; common input and eye movements remain alternative explanations.

## 6. Does reward change the dynamics of correction?

Use unexpected target-motion changes to estimate:

- Stimulus-to-V4 response kernels.
- Stimulus-to-FEF response kernels.
- Effects on the timing and size of subsequent corrective saccades.

Test whether value changes response strength, latency or persistence, and whether this depends on coherence.

Because this task is predominantly saccadic, I would model correction events rather than assume a smooth linear pursuit controller. Small randomized target perturbations would provide cleaner leverage than spontaneous correlations alone.

Also, **the SM3 sensorimotor latency should not be applied as a universal neural delay**. V4 sensory responses, FEF selection and movement preparation need their own temporal characterization.

## What would distinguish the main explanations?

| Finding under higher value | Interpretation supported |
|---|---|
| Better V4 stimulus decoding, followed by improved corrections | A sensory-representation contribution |
| Similar V4 decoding, but altered FEF selection and V4-to-behavior mapping | Selection/readout modulation |
| Similar sensory and selection signals, but changed speed, variability or endpoint bias | Motor-policy modulation |
| Changes at several stages | Distributed modification of the loop |

These are signatures to compare, not mutually exclusive diagnoses.

Throughout, I would use whole-trial/block cross-validation, uncertainty estimates across recording sessions, and independently measured saccades/endpoints as behavioral outcomes. SM3 states are useful uncertain labels—not independent ground truth for covert attention—and prospective predictors must not contain future gaze information.

**My three primary analyses would therefore be: V4 sensory fidelity, FEF selection versus execution, and the value-dependent mapping between neural activity and gaze.** Together, they directly address whether reward changes the visual evidence, its selection, or its conversion into action.