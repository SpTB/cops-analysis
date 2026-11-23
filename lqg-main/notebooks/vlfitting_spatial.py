"""Spatial accuracy of saved VL2 maps, independent of the learning family.

Only held-out parameter selection/replay belongs to the caller. This module
does not fit, reset, interpolate or alter a learner. It compares stored
trial-end maps with the CURRENT physical reward landscape and measures first
entry after actual center relocations, at the available trial-end resolution.

Center posteriors and local-rate fields are different objects. Whole-field
scores first convert a center posterior to its expected spatial task mapping,
using the same raw separable Gaussian mixture as the fitted readout. The task
mapping includes its actual baseline: 1 + (gauss_scalar - 1) * Gaussian. Its
mixture is globally normalized AFTER adding that baseline. Local-rate fields
are normalized directly; no ad-hoc baseline is subtracted from learned maps.

The primary whole-belief score integrates the DISPLAYED normalized native
map against the true unit-peak Gaussian. It measures localization and
concentration of the model's spatial mass in rewarding regions, not matching
the Gaussian's width. A point mass at a represented true center scores one;
a matching broad Gaussian does not generally score one (approximately .5 in
two unbounded dimensions). No posterior-to-rate convolution is applied to
this primary score. Native maps retain their different model interpretations.
The baseline-adjusted score subtracts the block-start pre-evidence map's
score against the NEW Gaussian. The map is frozen within each block, and
both maps are evaluated against the same current Gaussian if its SD changes.

Normalized-field overlap, 1 - total variation, is retained as a secondary
spatial SHAPE diagnostic with the conversions above. Neither quantity is an
absolute released-reward rate: threshold, refractory, gaze and coherence
effects are not simulated here. The actual task-multiplier expectation and
uniform-map reference are supplied separately to make their units explicit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SCHEMA = "vl2-spatial-diagnostics-v1"
FIELD_KINDS = {"center_belief", "center_posterior", "reward_rate_field"}
REFERENCE_KINDS = {"task_mapping", "gaussian_readout"}


def _normalized_map(values, shape=None):
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or (shape is not None and values.shape != shape):
        raise ValueError("Spatial map shape disagrees with its axes")
    if (not np.all(np.isfinite(values)) or np.any(values < 0)
            or not np.isfinite(values.sum()) or values.sum() <= 0):
        raise ValueError("Spatial maps must be finite, nonnegative and have positive mass")
    return values/values.sum()


def _axes(model):
    x, y = (np.asarray(model[key], float) for key in ("x_axis_px", "y_axis_px"))
    for axis in (x, y):
        if (axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all()
                or np.any(np.diff(axis) <= 0)
                or not np.allclose(np.diff(axis), np.diff(axis)[0], rtol=1e-6)):
            raise ValueError("Spatial axes must be increasing, finite, uniformly spaced grids")
    return x, y


def expected_reward_field(values, x_axis_px, y_axis_px, reward_sigma_px,
                          *, field_kind="reward_rate_field",
                          reference_kind="gaussian_readout", gauss_scalar=None):
    """Normalized spatial reward prediction on the original displayed grid.

    The Gaussian has unit peak before normalization. Screen truncation is
    retained: candidate Gaussians are NOT individually normalized before
    mixing them under a center posterior. ``task_mapping`` adds the actual
    unit baseline to the raw mixture, scaled by gauss_scalar - 1, before
    global normalization. ``gaussian_readout`` matches the Gaussian-only
    spatial shape used by the fitted behavioral readout. No sensory blur is
    added. A local-rate field is already a spatial prediction and is simply
    normalized, with no baseline manipulation in either reference mode.
    """
    x, y = np.asarray(x_axis_px, float), np.asarray(y_axis_px, float)
    distribution = _normalized_map(values, (len(y), len(x)))
    sigma = float(reward_sigma_px)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("reward_sigma_px must be finite and positive")
    if field_kind not in FIELD_KINDS:
        raise ValueError(f"Unknown spatial_field_kind: {field_kind}")
    if reference_kind not in REFERENCE_KINDS:
        raise ValueError(f"Unknown reference_kind: {reference_kind}")
    if field_kind == "reward_rate_field":
        return distribution
    gx = np.exp(-.5*((x[:, None]-x[None, :])/sigma)**2)
    gy = np.exp(-.5*((y[:, None]-y[None, :])/sigma)**2)
    raw = gy @ distribution @ gx.T
    if reference_kind == "task_mapping":
        if gauss_scalar is None or not np.isfinite(gauss_scalar) or gauss_scalar < 1:
            raise ValueError("task_mapping requires finite gauss_scalar >= 1")
        raw = 1.+(float(gauss_scalar)-1.)*raw
    return _normalized_map(raw)


def spatial_map_metrics(values, x_axis_px, y_axis_px, reward_center_px,
                        reward_sigma_px, *, px_per_degree,
                        field_kind="reward_rate_field", peak_tie_rtol=1e-10,
                        peak_tie_atol=0., reference_kind="gaussian_readout",
                        gauss_scalar=None):
    """Peak error, native belief-weighted reward, and secondary shape overlap.

    The peak is the MAP of a center posterior or maximum of a rate field.
    A tied maximum is explicitly unidentified rather than selecting an
    arbitrary array corner or inventing a centroid that need not be a peak.
    Whole-field scores remain defined for a flat/no-learning map. Primary
    ``reward_weighted_belief_score`` is sum(native_normalized_map * true_G),
    where true_G has unit peak and is NOT normalized by its spatial mass.
    It is concentration/localization, not width/shape accuracy or reward/s.
    """
    x, y = np.asarray(x_axis_px, float), np.asarray(y_axis_px, float)
    original = _normalized_map(values, (len(y), len(x)))
    ppd, sigma = float(px_per_degree), float(reward_sigma_px)
    center = np.asarray(reward_center_px, float)
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError("reward_center_px must be finite [x, y]")
    if not np.isfinite(ppd) or ppd <= 0:
        raise ValueError("px_per_degree must be finite and positive")
    if (not np.isfinite([peak_tie_rtol, peak_tie_atol]).all()
            or peak_tie_rtol < 0 or peak_tie_atol < 0):
        raise ValueError("Peak tie tolerances must be finite and nonnegative")
    if reference_kind not in REFERENCE_KINDS:
        raise ValueError(f"Unknown reference_kind: {reference_kind}")
    predicted_gaussian = expected_reward_field(original, x, y, sigma,
        field_kind=field_kind, reference_kind="gaussian_readout")
    xx, yy = np.meshgrid(x, y)
    raw_gaussian = np.exp(-.5*((xx-center[0])**2+(yy-center[1])**2)/sigma**2)
    reward_weighted = float(np.clip(np.sum(original*raw_gaussian), 0., 1.))
    uniform_reward_weighted = float(raw_gaussian.mean())
    truth_gaussian = _normalized_map(raw_gaussian)
    gaussian_l1 = float(np.sum(np.abs(predicted_gaussian-truth_gaussian)))
    gaussian_overlap = float(np.clip(1.-.5*gaussian_l1, 0., 1.))
    valid_task = gauss_scalar is not None and np.isfinite(gauss_scalar) and gauss_scalar >= 1
    task_overlap = np.nan
    if valid_task:
        truth_task = _normalized_map(1.+(float(gauss_scalar)-1.)*raw_gaussian)
        predicted_task = expected_reward_field(original, x, y, sigma,
            field_kind=field_kind, reference_kind="task_mapping", gauss_scalar=gauss_scalar)
        task_l1 = float(np.sum(np.abs(predicted_task-truth_task)))
        task_overlap = float(np.clip(1.-.5*task_l1, 0., 1.))
    weighted_multiplier = 1.+(float(gauss_scalar)-1.)*reward_weighted if valid_task else np.nan
    if reference_kind == "task_mapping":
        if not valid_task:
            raise ValueError("task_mapping requires finite gauss_scalar >= 1")
        truth, l1, overlap = truth_task, task_l1, task_overlap
    else:
        truth, l1, overlap = truth_gaussian, gaussian_l1, gaussian_overlap
    uniform = np.full_like(truth, 1./truth.size)
    uniform_overlap = float(np.clip(1.-.5*np.sum(np.abs(uniform-truth)), 0., 1.))
    uniform_gap = 1.-uniform_overlap
    skill = float((overlap-uniform_overlap)/uniform_gap) if uniform_gap > 1e-12 else np.nan
    tied = np.isclose(original, original.max(), rtol=peak_tie_rtol, atol=peak_tie_atol)
    n_peaks = int(tied.sum())
    identified = n_peaks == 1
    if identified:
        index = np.flatnonzero(tied)[0]
        peak_x, peak_y = float(xx.ravel()[index]), float(yy.ravel()[index])
        error = float(np.hypot(peak_x-center[0], peak_y-center[1])/ppd)
    else:
        peak_x = peak_y = error = np.nan
    return dict(peak_x_px=peak_x, peak_y_px=peak_y,
        peak_error_deg=error, peak_error_sd=error/(sigma/ppd),
        peak_identified=identified, n_peak_ties=n_peaks,
        reward_weighted_belief_score=reward_weighted,
        uniform_reward_weighted_score=uniform_reward_weighted,
        reward_weighted_task_multiplier=weighted_multiplier,
        reward_field_overlap=overlap, reward_field_l1=l1,
        gaussian_readout_overlap=gaussian_overlap, task_mapping_overlap=task_overlap,
        uniform_field_overlap=uniform_overlap, reward_field_skill=skill)


def _pixels_per_degree(session, steps, explicit):
    value = session.get("px_per_degree") if explicit is None else explicit
    if value is None and {"reward_sigma_px", "reward_sigma_deg"} <= set(steps):
        numerator = steps.reward_sigma_px.to_numpy(float)
        denominator = steps.reward_sigma_deg.to_numpy(float)
        valid = np.isfinite(numerator) & np.isfinite(denominator) & (denominator > 0)
        ratios = numerator[valid]/denominator[valid]
        if len(ratios):
            value = float(np.median(ratios))
            if not np.allclose(ratios, value, rtol=1e-5):
                raise ValueError("Pixels/degree changes within a physical session")
    if value is None or not np.isfinite(float(value)) or float(value) <= 0:
        raise ValueError("Supply px_per_degree or physical reward_sigma_px/reward_sigma_deg")
    return float(value)


def trial_landscapes(session, *, px_per_degree=None, reference_kind="task_mapping"):
    """One chronological row per trial and contiguous center-defined block."""
    steps = session["steps"]
    required = {"trial", "step_onset_abs", "step_offset_abs", "reward_center_x_px",
                "reward_center_y_px", "reward_sigma_px"}
    if reference_kind not in REFERENCE_KINDS:
        raise ValueError(f"Unknown reference_kind: {reference_kind}")
    if reference_kind == "task_mapping":
        required.add("gauss_scalar")
    if not required <= set(steps):
        raise ValueError(f"Missing physical trial metadata: {sorted(required-set(steps))}")
    ppd = _pixels_per_degree(session, steps, px_per_degree)
    rows, previous, block, within = [], None, 0, 0
    ordered = steps.sort_values("step_onset_abs", kind="stable")
    for trial, samples in ordered.groupby("trial", sort=False):
        centers = samples[["reward_center_x_px", "reward_center_y_px"]].dropna().to_numpy(float)
        widths = samples.reward_sigma_px.dropna().to_numpy(float)
        onsets, offsets = samples.step_onset_abs.to_numpy(float), samples.step_offset_abs.to_numpy(float)
        if not len(centers) or not np.isfinite(centers).all():
            raise ValueError(f"Trial {trial} has no finite true reward center")
        center = np.median(centers, axis=0)
        if not np.allclose(centers, center, atol=1e-6, rtol=0):
            raise ValueError(f"Trial {trial} contains multiple reward centers")
        if (not len(widths) or not np.isfinite(widths).all() or np.any(widths <= 0)
                or not np.allclose(widths, widths[0], atol=1e-6, rtol=0)):
            raise ValueError(f"Trial {trial} requires one finite positive physical reward SD")
        gauss = np.nan
        if "gauss_scalar" in samples:
            scalars = samples.gauss_scalar.dropna().to_numpy(float)
            if len(scalars):
                gauss = float(scalars[0])
                if not np.isfinite(scalars).all() or not np.allclose(scalars, gauss, atol=1e-8, rtol=0):
                    raise ValueError(f"Trial {trial} requires one finite gauss_scalar")
        if reference_kind == "task_mapping" and (not np.isfinite(gauss) or gauss < 1):
            raise ValueError(f"Trial {trial} requires gauss_scalar >= 1 for task_mapping")
        if not np.isfinite(onsets).all() or not np.isfinite(offsets).all() or np.any(offsets < onsets):
            raise ValueError(f"Trial {trial} has invalid original interval clocks")
        changed = previous is None or not np.allclose(center, previous, atol=1e-6, rtol=0)
        if changed:
            block += 1
            within = 0
        within += 1
        rows.append(dict(session_id=str(session.get("session_id", "session")),
            trial=int(trial), trial_ordinal=len(rows)+1, block_id=block,
            trial_in_block=within, is_relocation=block > 1,
            reward_center_x_px=float(center[0]), reward_center_y_px=float(center[1]),
            reward_sigma_px=float(widths[0]), reward_sigma_deg=float(widths[0]/ppd),
            gauss_scalar=gauss,
            trial_onset_abs=float(onsets.min()), trial_offset_abs=float(offsets.max()),
            px_per_degree=ppd))
        previous = center
    if not rows:
        raise ValueError("The physical session has no trials")
    result = pd.DataFrame(rows)
    if np.any(result.trial_onset_abs.to_numpy()[1:] < result.trial_offset_abs.to_numpy()[:-1]):
        raise ValueError("Recorded trials overlap in the absolute replay clock")
    return result


def _trial_maps(model):
    table = model.get("snapshots", pd.DataFrame()).reset_index(drop=True)
    maps = np.asarray(model.get("snapshot_beliefs", []))
    if table.empty or len(table) != len(maps):
        raise ValueError("A model requires aligned trial-end spatial snapshots")
    selected = table.index[table.phase.astype(str).eq("trial_end")]
    result = {}
    for index in selected:
        trial = int(table.iloc[index].trial)
        if trial in result:
            raise ValueError(f"Duplicate trial-end snapshot for trial {trial}")
        result[trial] = maps[index]
    initial = table.index[table.phase.astype(str).eq("initial")]
    return result, maps[int(initial[0])] if len(initial) == 1 else model.get("prior")


def _start_maps(model):
    table = model.get("reward_event_snapshots", pd.DataFrame()).reset_index(drop=True)
    maps = np.asarray(model.get("reward_event_snapshot_beliefs", []))
    if table.empty or len(table) != len(maps):
        return {}
    required = {"trial", "phase", "event_in_trial"}
    if not required <= set(table):
        return {}
    selected = table.index[(table.event_in_trial.astype(int) == 0)
                           & table.phase.astype(str).eq("pre_reward")]
    result = {}
    for index in selected:
        trial = int(table.iloc[index].trial)
        if trial in result:
            raise ValueError(f"Duplicate trial-start snapshot for trial {trial}")
        result[trial] = maps[index]
    return result


def summarize_spatial_metrics(trials, blocks):
    """Equal trial/block summaries with explicit undefined and censor counts."""
    rows = []
    if trials.empty:
        return pd.DataFrame()
    for model, current in trials.groupby("model", sort=False):
        selected = blocks.loc[blocks.model.eq(model)]
        eligible = selected.loc[selected.eligible]
        reached = eligible.loc[eligible.reached]
        rows.append(dict(model=model, model_name=current.model_name.iloc[0],
            n_sessions=int(current.session_id.nunique()), n_trials=len(current),
            n_peak_identified=int(current.peak_identified.sum()),
            n_peak_unidentified=int((~current.peak_identified).sum()),
            mean_peak_error_deg=float(current.peak_error_deg.mean()),
            median_peak_error_deg=float(current.peak_error_deg.median()),
            mean_reward_weighted_belief_score=float(current.reward_weighted_belief_score.mean()),
            mean_relocation_reward_score_gain_since_block_start=float(
                current.loc[current.is_relocation, "reward_score_gain_since_block_start"].mean()),
            mean_uniform_reward_weighted_score=float(current.uniform_reward_weighted_score.mean()),
            mean_reward_weighted_task_multiplier=float(current.reward_weighted_task_multiplier.mean()),
            mean_reward_field_overlap=float(current.reward_field_overlap.mean()),
            mean_uniform_field_overlap=float(current.uniform_field_overlap.mean()),
            mean_reward_field_skill=float(current.reward_field_skill.mean()),
            mean_task_mapping_overlap=float(current.task_mapping_overlap.mean()),
            mean_gaussian_readout_overlap=float(current.gaussian_readout_overlap.mean()),
            n_relocation_blocks=int(selected.is_relocation.sum()),
            n_initial_blocks_excluded=int(selected.excluded_initial.sum()),
            n_start_inside_excluded=int(selected.excluded_start_inside.sum()),
            n_start_peak_unidentified=int(selected.start_peak_identified.eq(False).sum()),
            n_eligible_start_peak_unidentified=int(eligible.start_peak_identified.eq(False).sum()),
            n_eligible_blocks=len(eligible), n_adapted_blocks=len(reached),
            n_right_censored=int(eligible.right_censored.sum()),
            adaptation_fraction=float(len(reached)/len(eligible)) if len(eligible) else np.nan,
            mean_adaptation_trials=float(reached.adaptation_trials.mean()),
            median_adaptation_trials=float(reached.adaptation_trials.median()),
            mean_adaptation_sec=float(reached.adaptation_sec.mean()),
            median_adaptation_sec=float(reached.adaptation_sec.median())))
    return pd.DataFrame(rows)


def evaluate_session_maps(value_session, models, *, px_per_degree=None,
                          adaptation_sd=1., include_initial_block=False,
                          peak_tie_rtol=1e-10, peak_tie_atol=0.,
                          reference_kind="task_mapping"):
    """Score each trial-end map and first-entry latency after center changes.

    Return ``{'trials', 'blocks', 'summary', 'metadata'}``. Block latency uses
    the original trial-end absolute clock minus the first trial's observed
    onset, so recorded intertrial gaps ARE included. ``adaptation_trials=1``
    means first entry at the end of the first affected trial. This is not an
    estimate of unobserved within-trial first passage. A trial-start Reward 0
    map takes precedence over the previous trial-end map for start exclusion
    and the frozen baseline map, followed by the initial prior when
    there is no previous trial. The baseline is scored against the NEW block's
    true Gaussian, not the previous reward location; when its SD changes,
    the same frozen map is rescored against that trial's current Gaussian.
    Every block retains its baseline and trial-end score gains, including
    already-within-SD blocks;
    adaptation eligibility does not filter these gains.

    Never-reaching blocks are right-censored, NOT dropped or assigned their
    final length as a latency. Reported means condition on successful blocks;
    use the companion eligible/censored counts when comparing models. Initial
    blocks are excluded from adaptation by default, but remain in accuracy.
    Flat/tied maps have undefined peak error and cannot establish an entry.
    """
    if not np.isfinite(adaptation_sd) or adaptation_sd <= 0:
        raise ValueError("adaptation_sd must be finite and positive")
    if not models:
        raise ValueError("Provide at least one model with trial-end spatial maps")
    landscape = trial_landscapes(value_session, px_per_degree=px_per_degree,
        reference_kind=reference_kind)
    trial_rows, block_rows = [], []
    for label, model in models.items():
        x, y = _axes(model)
        kind = model.get("parameters", {}).get("spatial_field_kind", "center_belief")
        maps, initial = _trial_maps(model)
        starts = _start_maps(model)
        current_rows = []
        for meta in landscape.to_dict("records"):
            trial = int(meta["trial"])
            if trial not in maps:
                raise ValueError(f"{label}: no trial-end map for physical trial {trial}")
            metrics = spatial_map_metrics(maps[trial], x, y,
                [meta["reward_center_x_px"], meta["reward_center_y_px"]],
                meta["reward_sigma_px"], px_per_degree=meta["px_per_degree"],
                field_kind=kind, peak_tie_rtol=peak_tie_rtol,
                peak_tie_atol=peak_tie_atol, reference_kind=reference_kind,
                gauss_scalar=meta["gauss_scalar"])
            row = dict(meta, model=str(label), model_name=str(model.get("name", label)),
                spatial_field_kind=kind, reference_kind=reference_kind, **metrics)
            row["peak_within_sd"] = bool(metrics["peak_identified"]
                and metrics["peak_error_sd"] <= adaptation_sd)
            current_rows.append(row)
        current = pd.DataFrame(current_rows)
        for block_id, block in current.groupby("block_id", sort=False):
            first, last = block.iloc[0], block.iloc[-1]
            first_trial = int(first.trial)
            previous = landscape.loc[landscape.trial_ordinal.eq(int(first.trial_ordinal)-1)]
            start_map, start_source = starts.get(first_trial), "trial_start_reward_0"
            if start_map is None and len(previous):
                start_map = maps.get(int(previous.iloc[0].trial))
                start_source = "previous_trial_end"
            if start_map is None and int(first.trial_ordinal) == 1:
                start_map, start_source = initial, "initial_prior"
            if start_map is None:
                raise ValueError(f"{label}: no pre-evidence map at block {block_id}")
            start = spatial_map_metrics(start_map, x, y,
                [first.reward_center_x_px, first.reward_center_y_px],
                first.reward_sigma_px, px_per_degree=first.px_per_degree,
                field_kind=kind, peak_tie_rtol=peak_tie_rtol,
                peak_tie_atol=peak_tie_atol, reference_kind=reference_kind,
                gauss_scalar=first.gauss_scalar)
            start_reward_score = start["reward_weighted_belief_score"]
            start_score_by_sigma = {float(first.reward_sigma_px): start_reward_score}
            for sigma, same_sigma in block.groupby("reward_sigma_px", sort=False):
                if sigma not in start_score_by_sigma:
                    start_score_by_sigma[sigma] = spatial_map_metrics(start_map, x, y,
                        [first.reward_center_x_px, first.reward_center_y_px], sigma,
                        px_per_degree=first.px_per_degree, field_kind=kind,
                        peak_tie_rtol=peak_tie_rtol, peak_tie_atol=peak_tie_atol,
                        reference_kind=reference_kind, gauss_scalar=first.gauss_scalar
                        )["reward_weighted_belief_score"]
                baseline = start_score_by_sigma[sigma]
                current.loc[same_sigma.index, "block_start_reward_weighted_belief_score"] = baseline
                current.loc[same_sigma.index, "reward_score_gain_since_block_start"] = (
                    same_sigma.reward_weighted_belief_score-baseline)
            inside = bool(start["peak_identified"] and start["peak_error_sd"] <= adaptation_sd)
            excluded_initial = bool(not include_initial_block and not first.is_relocation)
            eligible = not excluded_initial and not inside
            hits = block.loc[block.peak_within_sd]
            reached = bool(eligible and len(hits))
            hit = hits.iloc[0] if reached else None
            block_rows.append(dict(model=str(label), model_name=str(model.get("name", label)),
                session_id=first.session_id, block_id=int(block_id),
                is_relocation=bool(first.is_relocation), first_trial=first_trial,
                last_trial=int(last.trial), n_trials=len(block),
                reward_center_x_px=float(first.reward_center_x_px),
                reward_center_y_px=float(first.reward_center_y_px),
                reward_sigma_deg=float(first.reward_sigma_deg),
                start_peak_identified=bool(start["peak_identified"]),
                start_peak_error_deg=start["peak_error_deg"],
                start_peak_error_sd=start["peak_error_sd"],
                start_reward_weighted_belief_score=start_reward_score,
                start_snapshot_source=start_source, excluded_initial=excluded_initial,
                start_inside_sd=inside,
                excluded_start_inside=bool(inside and not excluded_initial),
                eligible=bool(eligible), reached=reached,
                right_censored=bool(eligible and not reached),
                adaptation_trials=float(hit.trial_in_block) if reached else np.nan,
                adaptation_sec=float(hit.trial_offset_abs-first.trial_onset_abs) if reached else np.nan,
                adaptation_trial_id=int(hit.trial) if reached else np.nan,
                censor_trials=float(last.trial_in_block) if eligible and not reached else np.nan,
                censor_sec=float(last.trial_offset_abs-first.trial_onset_abs) if eligible and not reached else np.nan))
        trial_rows.extend(current.to_dict("records"))
    trials, blocks = pd.DataFrame(trial_rows), pd.DataFrame(block_rows)
    return dict(schema=SCHEMA, trials=trials, blocks=blocks,
        summary=summarize_spatial_metrics(trials, blocks),
        metadata=dict(adaptation_sd=float(adaptation_sd),
            include_initial_block=bool(include_initial_block),
            sampling="original_trial_end_snapshots", peak_tie_rtol=float(peak_tie_rtol),
            peak_tie_atol=float(peak_tie_atol),
            reference_kind=reference_kind,
            primary_whole_belief_score="sum(displayed native normalized map * true unit-peak Gaussian); in [0,1], concentration/localization not width matching; no ideal posterior convolution",
            block_start_reward_score="block-first Reward 0 pre-evidence native normalized map, falling back to previous trial-end then initial prior; scored against the NEW true unit-peak Gaussian, not the old location; map frozen within block, with trial baseline rescored for current SD if it changes; block score records block-first SD",
            reward_score_gain_since_block_start="trial-end reward_weighted_belief_score minus block_start_reward_weighted_belief_score; baseline and current maps use the SAME current new true Gaussian, not a difference between old- and new-location scores; includes all relocation blocks, even already within the SD threshold",
            relocation_reward_score_gain_summary="equal-trial mean over all relocation blocks, including already-within-SD blocks; initial blocks excluded independently of adaptation eligibility",
            uniform_primary_reference="mean(true unit-peak Gaussian over displayed grid)",
            primary_task_multiplier="1 + (gauss_scalar - 1) * reward_weighted_belief_score; expected spatial point multiplier, NOT rewards/s",
            time_definition="trial-end absolute replay clock minus block-first observed onset; includes recorded ITIs",
            trials_definition="observed trial count within block; first affected trial is 1",
            whole_field_score="normalized field overlap = 1 - 0.5 * L1; selected task_mapping or gaussian_readout reference",
            task_mapping="point-accumulation spatial multiplier 1 + (gauss_scalar - 1) * Gaussian; not released-reward rate (threshold/refractory/gaze/coherence effects excluded)",
            whole_field_skill="(overlap - uniform_field_overlap) / (1 - uniform_field_overlap); zero=uniform, one=exact, negatives=worse than uniform; undefined for uniform truth",
            peak_definition="center-posterior MAP or local-rate-field maximum; tied peaks undefined",
            adaptation_mean="successful eligible blocks only; always report right-censor counts"))
