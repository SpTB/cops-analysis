"""Common-prior, causal ideal-reference and spatial-inspector adapters.

The associative update equations remain solely in ``vlfitting_learners``.
The task-informed reference remains solely in ``rewlearn``. This module only
translates their spatial representations into the same sensory-overlap value
units, and reconstructs maps for the existing generic notebook inspectors.

Associative maps are normalized local reward-rate fields, NOT posteriors over
one center. Ideal-observer maps remain center posteriors; its behavior uses
the normalized *expected physical Gaussian reward field*, evaluated through
the same normalized, SM3-derived target-location distributions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


LABELS = {
    "no_learning": "No learning", "ideal_observer": "Perfect learner",
    "positive_evidence": "Positive evidence", "rescorla_wagner": "RW",
    "pearce_hall": "PH (reward-triggered)", "dual_timescale": "Dual timescale",
}


def initialize_history_prior(history, prior_sd_deg=12.):
    """Apply one shared physical-session prior without changing update rules.

    ``None`` means a uniform spatial field. A positive SD specifies the same
    broad Gaussian prior used in the earlier notebooks, in degrees centered
    on the displayed texture. Initial peak expected rate remains initial_rate.
    Existing device arrays are invalidated because their initial field changed.
    """
    if prior_sd_deg is None:
        prior = np.ones(len(history["grid"]), dtype=float)
        kind = "uniform"
    else:
        sd = float(prior_sd_deg)
        if not np.isfinite(sd) or sd <= 0:
            raise ValueError("prior_sd_deg must be positive or None for a uniform prior")
        prior = np.exp(-.5*np.sum(np.asarray(history["grid"], float)**2, axis=1)/sd**2)
        kind = "gaussian"
    history["initial_shape"] = np.clip(
        float(history["initial_rate"])*prior/prior.max(), 1e-9, history["maximum_rate"])
    history["prior_type"], history["prior_sd_deg"] = kind, prior_sd_deg
    history.pop("_jax_arrays", None)
    history.pop("_jax_arrays_signature", None)
    return history


def _axes_px(history):
    axis = np.asarray(history["axis"], float)
    center = np.asarray(history["texture_center_px"], float)
    ppd = float(history["px_per_degree"])
    return center[0]+ppd*axis, center[1]+ppd*axis


def _value_scale(history, specification):
    if specification == "uniform_density":
        return 1./(history["grid_cell_area"]*len(history["grid"]))
    if specification == "cluster_reference":
        return .0009285976169652917
    if isinstance(specification, (int, float, np.number)) and specification > 0:
        return float(specification)
    raise ValueError("Unknown common value scaling")


def prepare_ideal_reference(session, history, *, threshold_sd_points=40.,
                            reward_rate_scale=1., prior_sd_deg=12.,
                      store_snapshots=False, reward_belief_builder=None,
                      store_reward_event_snapshots=True):
    """Stream the existing causal observer into common target-value units.

    Returns ``{'values': N x 2 in original step order,
    'inspector_model': legacy spatial-inspector dictionary or None}``.
    No T x grid tensor is retained. The center-posterior-to-reward-field
    convolution is separable; per-step contraction uses O(grid cells), with
    1-D Gaussian operators cached per physical reward width.

    This is the old task-informed ideal *learner*, not an oracle supplied the
    actual reward center. Center metadata is used only by plotting diagnostics.
    """
    if reward_belief_builder is None:
        import rewlearn
        reward_belief_builder = rewlearn.build_ideal_reward_belief

    steps = session["steps"].reset_index(drop=True)
    if len(steps) != int(history["n_steps"]):
        raise ValueError("Ideal reference history must match the original session step rows")
    keys = list(zip(steps.trial.astype(int), steps.step.astype(int)))
    if len(set(keys)) != len(keys):
        raise ValueError("Ideal reference requires unique trial/step row identities")
    original = {key: row for row, key in enumerate(keys)}
    values = np.empty((len(steps), 2), dtype=float)
    visited = np.zeros(len(steps), dtype=bool)
    axis = np.asarray(history["axis"], float)
    xpx, ypx = _axes_px(history)
    fx, fy = np.asarray(history["factor_x"]), np.asarray(history["factor_y"])
    sigma = steps["reward_sigma_px"].to_numpy(float)/float(history["px_per_degree"])
    if not np.isfinite(sigma).all() or np.any(sigma <= 0):
        raise ValueError("Physical reward-field widths must be finite and positive")
    inverse = np.asarray(history["inverse_order"], int)
    operators = {}
    scale = float(history["readout_scale"])/float(history["value_scale"])
    start_rows, start_maps = [], []
    first_sources = set(np.flatnonzero(~steps.trial.duplicated().to_numpy()))
    release_times = np.sort(session.get("events", pd.DataFrame()).get(
        "reward_time_abs", pd.Series(dtype=float)).to_numpy(float))

    def consume(row, center_posterior):
        source = original[(int(row.trial), int(row.step))]
        ordered = int(inverse[source])
        width = float(sigma[source])
        if width not in operators:
            gaussian = np.exp(-.5*((axis[:, None]-axis[None, :])/width)**2)
            mass = gaussian.sum(axis=0)
            operators[width] = gaussian, np.outer(mass, mass)
        gaussian, normalization = operators[width]
        belief = np.asarray(center_posterior, float)
        if store_snapshots and not store_reward_event_snapshots and source in first_sources:
            # At the first original step, the existing observer's accumulator
            # is zero. Its consumer therefore gives the exact trial-start
            # posterior without retaining every reward-release snapshot.
            for phase in ("pre_reward", "post_reward"):
                start_rows.append(dict(trial=int(row.trial), step=int(row.step),
                    event_in_trial=0,
                    event_in_session=int(np.searchsorted(release_times, row.step_onset_abs)),
                    reward_time_abs=float(row.step_onset_abs), phase=phase))
                start_maps.append(belief.copy())
        denominator = float(np.sum(belief*normalization))
        # A physical reward Gaussian centered at c is evaluated at each spatial
        # location u. Integrating u against each target's normalized sensory
        # distribution yields a separable operator over candidate centers c.
        ex, ey = fx[ordered] @ gaussian, fy[ordered] @ gaussian
        numerator = np.einsum('yx,ty,tx->t', belief, ey, ex, optimize=False)
        values[source] = numerator/denominator*scale
        visited[source] = True

    result = reward_belief_builder(
        session["ex"], steps, session.get("events", pd.DataFrame()),
        grid_shape=len(axis), prior_sd_deg=prior_sd_deg,
        threshold_sd_points=threshold_sd_points, reward_rate_scale=reward_rate_scale,
        store_reward_event_snapshots=bool(store_snapshots and store_reward_event_snapshots),
        grid_axes_px=(xpx, ypx), step_belief_consumer=consume, store_step_rows=False,
    )
    if not visited.all() or not np.isfinite(values).all():
        raise ValueError("Ideal reference did not produce finite causal values for every step")
    inspector = None
    if store_snapshots:
        inspector = result
        if not store_reward_event_snapshots:
            inspector["reward_event_snapshots"] = pd.DataFrame(start_rows)
            inspector["reward_event_snapshot_beliefs"] = np.asarray(start_maps)
        inspector["name"] = "ideal_observer"
        inspector["steps"] = steps.assign(belief_value_left=values[:, 0],
            belief_value_right=values[:, 1],
            belief_value_delta_left_minus_right=values[:, 0]-values[:, 1])
        inspector["parameters"].update(spatial_field_kind="center_belief",
            behavioral_readout="expected_physical_reward_field_x_sm3_sensory_density",
            value_scale=float(history["value_scale"]), prior_sd_deg=prior_sd_deg)
    return {"values": values, "inspector_model": inspector}


def _virtual_snapshot_history(session, history, *, store_reward_event_snapshots=True):
    """Add zero-duration observation rows at EXISTING replay boundaries only.

    Original rows are split only at their physical reward onsets, where the
    reference recurrence already splits them. Each release gets a zero-time
    event row (its pre-step map is the pre-reward snapshot) and a zero-time
    no-event row (its map is post-reward). Trial-end observation rows similarly
    consume no exposure. No learning, hazard, censoring or reset equation is
    duplicated; the unchanged NumPy replay computes every requested map.
    """
    steps = session["steps"].reset_index(drop=True)
    source, onset, offset, reset, events, counts, metadata = [], [], [], [], [], [], []
    original_first = np.full(int(history["n_steps"]), -1, int)
    order = np.asarray(history["order"], int)
    trials = steps.trial.to_numpy(int)[order]
    step_ids = steps.step.to_numpy(int)[order]
    event_in_trial = 0
    event_in_session = 0

    def append(i, start, stop, release=None, first=False):
        index = len(source)
        source.append(i)
        onset.append(start)
        offset.append(stop)
        reset.append(bool(history["trial_start"][i]) and first)
        events.append([0. if release is None else release])
        counts.append(0 if release is None else 1)
        return index

    for i in range(len(order)):
        if history["trial_start"][i]:
            event_in_trial = 0
        first = True
        cursor, end = float(history["onset"][i]), float(history["offset"][i])
        for reward in np.asarray(history["event_times"])[i, :int(history["event_count"][i])]:
            reward = float(reward)
            if reward > cursor:
                index = append(i, cursor, reward, first=first)
                if first:
                    original_first[int(order[i])] = index
                first = False
            pre = append(i, reward, reward, release=reward, first=first)
            if first:
                original_first[int(order[i])] = pre
            first = False
            post = append(i, reward, reward)
            event_in_trial += 1
            event_in_session += 1
            base = dict(trial=int(trials[i]), step=int(step_ids[i]),
                event_in_trial=event_in_trial, event_in_session=event_in_session,
                reward_time_abs=reward)
            if store_reward_event_snapshots:
                metadata.extend([(pre, "event", {**base, "phase": "pre_reward"}),
                                 (post, "event", {**base, "phase": "post_reward"})])
            cursor = reward
        if first or end > cursor:
            index = append(i, cursor, end, first=first)
            if first:
                original_first[int(order[i])] = index
        if history["trial_start"][i]:
            initial_index = int(original_first[int(order[i])])
            base = dict(trial=int(trials[i]), step=int(step_ids[i]), event_in_trial=0,
                event_in_session=event_in_session-int(history["event_count"][i]),
                reward_time_abs=float(history["onset"][i]))
            metadata.extend([(initial_index, "event", {**base, "phase": "pre_reward"}),
                             (initial_index, "event", {**base, "phase": "post_reward"})])
            if i == 0:
                metadata.append((initial_index, "trial", dict(trial=int(trials[i]), phase="initial")))
        if i == len(order)-1 or trials[i+1] != trials[i]:
            index = append(i, end, end)
            metadata.append((index, "trial", dict(trial=int(trials[i]), phase="trial_end")))
    source = np.asarray(source, int)
    result = {key: value for key, value in history.items() if not key.startswith("_jax")}
    for key in ("factor_x", "factor_y", "probabilities", "learning_interval_observed"):
        result[key] = np.asarray(history[key])[source]
    result.update(n_steps=len(source), order=np.arange(len(source)), inverse_order=np.arange(len(source)),
        onset=np.asarray(onset), offset=np.asarray(offset), trial_start=np.asarray(reset),
        event_times=np.asarray(events), event_count=np.asarray(counts, int))
    return result, metadata, original_first


def _snapshot_model(session, history, family, parameters, *, learner_module=None,
                    store_reward_event_snapshots=True):
    if learner_module is None:
        import vlfitting_learners as learner_module
    virtual, metadata, original_first = _virtual_snapshot_history(session, history,
        store_reward_event_snapshots=store_reward_event_snapshots)
    requested = {index for index, _, _ in metadata}
    expanded_values, maps = learner_module.replay_values(family, parameters, virtual,
        engine="numpy", snapshot_indices=requested)
    n = len(history["axis"])
    xpx, ypx = _axes_px(history)
    trial_rows, trial_maps, event_rows, event_maps = [], [], [], []
    gx, gy = np.meshgrid(xpx, ypx)
    for index, kind, row in metadata:
        belief = maps[index].reshape(n, n)
        row = dict(row)
        peak = int(np.argmax(belief))
        row.update(belief_map_x_px=float(gx.ravel()[peak]),
                   belief_map_y_px=float(gy.ravel()[peak]))
        if kind == "trial":
            trial_rows.append(row)
            trial_maps.append(belief)
        else:
            event_rows.append(row)
            event_maps.append(belief)
    values = expanded_values[original_first]
    steps = session["steps"].copy().reset_index(drop=True)
    steps["belief_value_left"], steps["belief_value_right"] = values[:, 0], values[:, 1]
    steps["belief_value_delta_left_minus_right"] = values[:, 0]-values[:, 1]
    centers = steps[["reward_center_x_px", "reward_center_y_px"]].dropna().drop_duplicates().to_numpy(float)
    return dict(schema="modern-vl2-inspector-v1", name=family, steps=steps,
        events=session.get("events", pd.DataFrame()), snapshots=pd.DataFrame(trial_rows),
        snapshot_beliefs=np.asarray(trial_maps), reward_event_snapshots=pd.DataFrame(event_rows),
        reward_event_snapshot_beliefs=np.asarray(event_maps), x_axis_px=xpx, y_axis_px=ypx,
        prior=(history["initial_shape"]/np.sum(history["initial_shape"])).reshape(n, n),
        true_center_px=centers[0] if len(centers) == 1 else None,
        parameters={**parameters, "grid_shape": n, "prior_sd_deg": history.get("prior_sd_deg"),
            "spatial_field_kind": "reward_rate_field", "value_scale": history["value_scale"]})


def _validate_prepared_history(session, history, config):
    """Reject unrelated frozen arrays before any reconstruction or plotting.

    The frozen history remains authoritative for its prior, sensory evidence,
    value normalization and censoring. Validation must never rebuild or alter
    those arrays merely to accommodate the current notebook environment.
    """
    steps = session["steps"]
    count = len(steps)
    if int(history.get("n_steps", -1)) != count or not count:
        raise ValueError("prepared_history does not match the session step count")
    if steps.duplicated(["trial", "step"]).any():
        raise ValueError("Session trial/step identities must be unique")
    order = np.asarray(history["order"])
    inverse = np.asarray(history["inverse_order"])
    expected = np.arange(count)
    if (order.shape != (count,) or inverse.shape != (count,)
            or not np.issubdtype(order.dtype, np.integer)
            or not np.issubdtype(inverse.dtype, np.integer)
            or not np.array_equal(np.sort(order), expected)
            or not np.array_equal(order[inverse], expected)):
        raise ValueError("prepared_history has invalid original/chronological row permutations")
    for key, column in (("onset", "step_onset_abs"), ("offset", "step_offset_abs")):
        if not np.array_equal(np.asarray(history[key]), steps[column].to_numpy(float)[order]):
            raise ValueError(f"prepared_history {key} clocks do not match the selected session/order")
    trial = steps.trial.to_numpy(int)[order]
    reset = np.r_[True, trial[1:] != trial[:-1]]
    if not np.array_equal(np.asarray(history["trial_start"], bool), reset):
        raise ValueError("prepared_history trial boundaries do not match the selected session")
    axis = np.asarray(history["axis"])
    n = len(axis)
    if (axis.ndim != 1 or n < 3 or not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0)
            or np.asarray(history["grid"]).shape != (n*n, 2)
            or np.asarray(history["initial_shape"]).shape != (n*n,)
            or ("grid_shape" in config and int(config["grid_shape"]) != n)):
        raise ValueError("prepared_history spatial grid does not match the fitted grid")
    for key, width in (("factor_x", n), ("factor_y", n)):
        if np.asarray(history[key]).shape != (count, 2, width):
            raise ValueError(f"prepared_history {key} dimensions do not match the session/grid")
    if (np.asarray(history["probabilities"]).shape != (count, 2)
            or np.asarray(history["learning_interval_observed"]).shape != (count,)):
        raise ValueError("prepared_history evidence/censoring dimensions do not match the session")
    coverage = history.get("coverage")
    if isinstance(coverage, pd.DataFrame) and "session_id" in coverage and session.get("session_id"):
        identities = set(coverage.session_id.dropna().astype(str)) - {""}
        if identities and identities != {str(session["session_id"])}:
            raise ValueError("prepared_history belongs to a different physical session")
    for key in ("reward_map_rect_px", "px_per_degree"):
        if key in session and not np.array_equal(np.asarray(session[key]), np.asarray(history[key])):
            raise ValueError(f"prepared_history {key} differs from the selected session geometry")
    times = np.asarray(history["event_times"])
    counts = np.asarray(history["event_count"])
    if (times.ndim != 2 or len(times) != count or counts.shape != (count,)
            or not np.issubdtype(counts.dtype, np.integer)
            or np.any(counts < 0) or np.any(counts > times.shape[1])):
        raise ValueError("prepared_history has invalid physical reward-event dimensions")
    mask = np.arange(times.shape[1])[None, :] < counts[:, None]
    represented = pd.DataFrame(dict(trial=np.repeat(trial, counts),
        step=np.repeat(steps.step.to_numpy(int)[order], counts), reward_time_abs=times[mask]))
    events = session.get("events", pd.DataFrame())
    columns = ["trial", "step", "reward_time_abs"]
    actual = events[columns] if len(events) else pd.DataFrame(columns=columns)
    actual = actual.sort_values(columns, kind="stable").reset_index(drop=True)
    represented = represented.sort_values(columns, kind="stable").reset_index(drop=True)
    if (len(actual) != len(represented)
            or not np.array_equal(actual[columns].to_numpy(float), represented[columns].to_numpy(float))):
        raise ValueError("prepared_history physical rewards do not match the selected session")


def build_value_inspector_models(value_session, fitted_result, *, models=None,
                                 learner_module=None, prepared_history=None,
                                 reward_belief_builder=None,
                                 store_reward_event_snapshots=True):
    """Reconstruct the six current families for the existing generic widgets.

    Uses fold-mean fitted learner parameters only as a qualitative summary,
    not as a held-out prediction. Modern RW/PH/DT equations are never rebuilt
    using the unrelated legacy RW builder. Trial/event maps come from the
    exact reference recurrence with zero-time snapshot observations.

    An explicitly supplied learner module permits frozen cluster equations
    without replacing process-global imports. A supplied prepared history is
    validated and reused unchanged, including its saved prior, normalization,
    physical clocks and omission/censoring state. Preselect a single fitted
    fold before calling when exact fold-specific rather than mean parameters
    are required.

    ``store_reward_event_snapshots=False`` keeps trial-end and trial-start
    maps only, reducing diagnostic memory without changing any updates.
    """
    if learner_module is None:
        import vlfitting_learners as learner_module
    animal = value_session.get("animal")
    components = fitted_result.get("animal_fits", ())
    if isinstance(components, dict):
        components = components.values()
    matched = [fit for fit in components if str(fit.get("animal")) == str(animal)]
    if len(matched) == 1:
        fitted_result = matched[0]
    config = fitted_result.get("config", {})
    parameters = fitted_result["fold_parameters"]
    if animal is not None and "animal" in parameters:
        # Separate-animal fits must never be averaged across monkeys when a
        # combined result is used by an inspector of one physical session.
        selected = parameters.animal.astype(str).eq(str(animal))
        if selected.any():
            parameters = parameters.loc[selected]
        elif bool(config.get("fit_by_animal", True)):
            raise ValueError(f"No fitted parameters for inspector animal {animal}")
    if models is None or isinstance(models, str) and models.lower() == "all":
        requested = tuple(config.get("models", pd.unique(parameters.model)))
    else:
        requested = (models,) if isinstance(models, str) else tuple(models)
    available = set(parameters.model.astype(str))
    requested = tuple(model for model in requested if model in available)
    if not requested:
        raise ValueError("No requested current model is present in the fitted result")
    # Fitting prepares rows in this exact chronological order; preserve all
    # earlier unscored learning history and never reset at internal blocks.
    session = dict(value_session)
    session["steps"] = value_session["steps"].sort_values(
        ["trial", "step_onset_abs", "step"], kind="stable").reset_index(drop=True)
    if prepared_history is None:
        history = learner_module.prepare_history(session, grid_shape=int(config.get("grid_shape", 41)),
            initial_rate=float(config.get("initial_rate", .5)),
            eligibility_tau=float(config.get("eligibility_tau", .9)),
            sensory_representation=config.get("sensory_representation", "sm3_undelayed"),
            jax_precision=config.get("jax_precision", "mixed"))
    else:
        history = prepared_history
        _validate_prepared_history(session, history, config)
    # Ordinary 2.1 results have no prior_sd_deg key and used a uniform prior.
    # The exploratory notebooks preserve their explicit broad Gaussian SD.
    prior_sd_deg = (config.get("prior_sd_deg") if prepared_history is None
                    else history.get("prior_sd_deg", config.get("prior_sd_deg")))
    if prepared_history is None:
        initialize_history_prior(history, prior_sd_deg)
        history["value_scale"] = _value_scale(history, config.get("value_scaling", "uniform_density"))
    # Reproduce the explicit incomplete-history approximation only when the
    # fitted result recorded it. Never silently pause missing rewarded history.
    if prepared_history is None and config.get("missing_history_policy", "error") == "pause":
        coverage = fitted_result.get("history_coverage", pd.DataFrame())
        if "session_id" in coverage:
            selected = coverage.loc[coverage.session_id.eq(session.get("session_id"))]
            if len(selected):
                missing = selected.iloc[0].get("missing_history_trials", [])
                if isinstance(missing, (list, tuple, np.ndarray)):
                    trials = session["steps"].trial.to_numpy(int)[history["order"]]
                    history["learning_interval_observed"] &= ~np.isin(trials, missing)
    result = {}
    for model in requested:
        if model == "ideal_observer":
            result[LABELS[model]] = prepare_ideal_reference(session, history,
                threshold_sd_points=float(config.get("threshold_sd_points", 40.)),
                reward_rate_scale=float(config.get("reward_rate_scale", 1.)),
                prior_sd_deg=prior_sd_deg, store_snapshots=True,
                reward_belief_builder=reward_belief_builder,
                store_reward_event_snapshots=store_reward_event_snapshots)["inspector_model"]
            continue
        rows = parameters.loc[parameters.model.astype(str).eq(model)]
        names = ("alpha_slow", "alpha_fast", "fast_weight") if model == "dual_timescale" else (
            ("alpha", "eta") if model == "pearce_hall" else ("alpha",))
        values = {}
        for name in names:
            finite = pd.to_numeric(rows[name], errors="coerce").dropna() if name in rows else pd.Series(dtype=float)
            if not len(finite) and model != "no_learning":
                raise ValueError(f"Missing fitted {name} for current learner {model}")
            values[name] = float(finite.mean()) if len(finite) else 0.
        result[LABELS.get(model, model)] = _snapshot_model(session, history, model, values,
            learner_module=learner_module,
            store_reward_event_snapshots=store_reward_event_snapshots)
    return result


def _trial_display_session(value_session, model, trial):
    """Restrict diagnostic center metadata, never trajectories or history.

    Legacy plotters expect one true center across the displayed session. A
    reward-switch file instead has a different center in each reward block.
    Mask only the out-of-trial center columns in an isolated display copy:
    earlier rewards and all target/gaze rows remain available for overlays.
    """
    steps = value_session["steps"]
    columns = ["reward_center_x_px", "reward_center_y_px"]
    if not set(columns).issubset(steps):
        raise ValueError("The loaded session has no true reward-center metadata")
    selected_trial = int(steps.trial.min()) if int(trial) == 0 else int(trial)
    selected = steps.trial.astype(int).eq(selected_trial)
    centers = steps.loc[selected, columns].dropna().drop_duplicates().to_numpy(float)
    if not len(centers):
        raise ValueError(f"No finite reward center exists for trial {selected_trial}")
    center = np.median(centers, axis=0)
    if np.max(np.linalg.norm(centers-center, axis=1)) > 1e-3:
        raise ValueError("The selected trial contains more than one true reward center")
    display_steps = steps.copy()
    display_steps.loc[~selected, columns] = np.nan
    display_session = {**value_session, "steps": display_steps}
    display_model = dict(model)
    all_centers = steps[columns].dropna().drop_duplicates().to_numpy(float)
    if len(all_centers) > 1:
        # A single global center in an older model is not meaningful for a
        # multi-center source. Actual current-trial metadata remains the sole
        # plotting reference; no belief/map or model trajectory is modified.
        display_model["true_center_px"] = None
    return display_session, display_model, selected_trial


def plot_value_trial_belief_inspector(value_session, model, trial, **kwargs):
    """Existing trial-map plot with the actual center of the selected trial.

    Suitable as ``plotter=...`` in the generic trial-widget factory. Trial 0
    shows the initial belief with the first physical trial's reward center.
    """
    from vallearn import plot_value_trial_belief_inspector as plotter
    display_session, display_model, _ = _trial_display_session(value_session, model, trial)
    return plotter(display_session, display_model, trial, **kwargs)


def plot_value_reward_event_inspector(value_session, model, trial,
                                      event_in_trial, phase="pre_reward", **kwargs):
    """Existing event-map plot with current-trial rather than median center."""
    from vallearn import plot_value_reward_event_inspector as plotter
    display_session, display_model, selected_trial = _trial_display_session(value_session, model, trial)
    return plotter(display_session, display_model, selected_trial, event_in_trial, phase, **kwargs)
