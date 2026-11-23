"""Empirically calibrated, learner-independent event-level observation process.

This is a staged observation simulator, NOT a full gaze-driven task simulator.
Latent tracking states, target positions, learning updates and reward histories
are supplied externally; emitted endpoints do not retroactively alter them.
Timing templates, neutral motor gains and residual-noise parameters are fitted
using an independent calibration set. Reward pull rho is an explicit scenario
parameter, not something this motor-only calibration identifies.

Whole-trial event trains are bootstrapped, including zero-event trials. Their
onsets/durations are never silently rescaled. Starts are sequential: after the
first empirically anchored event, each start equals the previous landing.
Endpoint noise depends on predicted movement amplitude, never the endpoint
being scored. A bounded Gaussian times an expected-reward-field exponential
is sampled continuously using vlendpoint_likelihood's matched density model.

Empirical residuals may include unmodeled reward pull, calibration drift and
state uncertainty. This is a pragmatic calibrated baseline, not an isolated
estimate of biological motor noise. Gaussian/isotropic residuals and templates
should be checked against held-out empirical events. Correlations between real
gaze-derived state posteriors and endpoints still require a composite score;
the staged synthetic experiment has explicitly generated latent states.
"""
from __future__ import annotations

import hashlib
import json
import time

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

import vlendpoint_likelihood as spatial


CONDITION_COLUMNS = ("background_noise", "target_visibility")
VECTOR_FEATURES = ("target_left", "target_right", "screen_center", "previous_movement")


def _trial_label(value):
    if isinstance(value, (int, float, np.integer, np.floating)) and np.isfinite(value):
        return f"{float(value):g}"
    return str(value)


def _keys(table):
    return [(str(session), _trial_label(trial))
            for session, trial in zip(table.session_id, table.trial)]


def _condition(row):
    return tuple(None if pd.isna(row.get(column, np.nan)) else float(row[column])
                 for column in CONDITION_COLUMNS)


def _condition_label(condition):
    return json.dumps(list(condition), separators=(",", ":"))


def _bounds_and_center(bounds, center):
    bounds = np.asarray(bounds, dtype=float)
    if bounds.shape == (4,):
        # Conventional screen rectangle: left, bottom, right, top (degrees).
        bounds = bounds[[0, 2, 1, 3]].reshape(2, 2)
    if (bounds.shape != (2, 2) or not np.all(np.isfinite(bounds))
            or np.any(bounds[:, 1] <= bounds[:, 0])):
        raise ValueError("screen_bounds_deg must be [[xmin,xmax],[ymin,ymax]] or [xmin,ymin,xmax,ymax]")
    center = bounds.mean(axis=1) if center is None else np.asarray(center, dtype=float)
    if center.shape != (2,) or not np.all(np.isfinite(center)):
        raise ValueError("screen_center_deg must be a finite x,y pair in the source frame")
    return bounds, center


def _validate_trials(trials):
    trials = pd.DataFrame(trials).copy().reset_index(drop=True)
    if not {"session_id", "trial", "duration_sec"}.issubset(trials):
        raise ValueError("trials requires session_id,trial,duration_sec, including zero-event trials")
    if len(set(_keys(trials))) != len(trials):
        raise ValueError("Trial metadata must have unique session_id/trial pairs")
    duration = trials.duration_sec.to_numpy(float)
    if not np.all(np.isfinite(duration)) or np.any(duration <= 0):
        raise ValueError("Trial duration_sec must be finite and positive")
    return trials


def _state_weights(row, mode):
    if mode == "state-independent":
        return np.ones(2)
    if mode == "intended":
        state = row.get("intended_state", np.nan)
        if not np.isfinite(state) or int(state) != state or state not in (0, 1, 2):
            raise ValueError("intended_state must be an explicitly supplied causal integer 0,1,2")
        return np.array([state == 0, state == 1], dtype=float)
    if mode == "filtered":
        values = np.asarray([row.get(name, np.nan) for name in
                             ("pre_p_left", "pre_p_right", "pre_p_nontracking")], dtype=float)
        if (not np.all(np.isfinite(values)) or np.any(values < 0)
                or not np.isclose(values.sum(), 1., atol=1e-6)):
            raise ValueError("Filtered target controls require finite normalized pre_p_* probabilities")
        return values[:2]
    raise ValueError("Unknown state-weighting mode")


def _feature_vectors(row, start, previous, mode):
    left = np.asarray([row["target_left_x_deg"], row["target_left_y_deg"]], dtype=float)
    right = np.asarray([row["target_right_x_deg"], row["target_right_y_deg"]], dtype=float)
    weights = _state_weights(row, mode)
    vectors = np.stack((weights[0]*(left-start), weights[1]*(right-start), -start, previous), axis=1)
    if not np.all(np.isfinite(vectors)):
        raise ValueError("Pre-event target/start/previous-movement controls must be finite")
    return vectors


def _fit_motor(design, displacement, ridge, noise_floor):
    # Scalar isotropic gains for vector controls plus independent x/y offsets.
    n, _, p = design.shape
    x = np.concatenate((design, np.broadcast_to(np.eye(2), (n, 2, 2))), axis=2).reshape(2*n, p+2)
    y = displacement.reshape(-1)
    scale = np.sqrt(np.mean(x*x, axis=0))
    scale[scale < 1e-12] = 1.
    normalized = x/scale
    coefficients = np.linalg.solve(normalized.T@normalized+ridge*np.eye(p+2), normalized.T@y)/scale
    predicted = np.einsum("ncp,p->nc", design, coefficients[:p])+coefficients[p:]
    residual = displacement-predicted
    amplitude_squared = np.sum(predicted*predicted, axis=1)
    residual_variance = .5*np.sum(residual*residual, axis=1)
    # sigma^2(A_pred) = intercept + slope*A_pred^2, both nonnegative, with
    # a physical SD floor. This cannot read the endpoint currently predicted.
    noise_design = np.column_stack((np.ones(n), amplitude_squared))
    fitted = lsq_linear(noise_design, residual_variance,
                        bounds=([noise_floor**2, 0.], [np.inf, np.inf]))
    return dict(gains=coefficients[:p], intercept_deg=coefficients[p:],
                noise_variance_intercept_deg2=float(fitted.x[0]),
                noise_variance_slope=float(fitted.x[1]), n_events=n,
                noise_fit_success=bool(fitted.success),
                residual_mean_deg=residual.mean(axis=0),
                residual_rmse_deg=float(np.sqrt(np.mean(np.sum(residual**2, axis=1)))),
                median_observed_amplitude_deg=float(np.median(np.linalg.norm(displacement, axis=1))),
                median_predicted_amplitude_deg=float(np.median(np.sqrt(amplitude_squared))),
                noise_sd_at_zero_amplitude_deg=float(np.sqrt(fitted.x[0])))


def calibrate_event_process(events, trials, *, train_mask=None, motor_event_mask=None, screen_bounds_deg,
                            screen_center_deg=None, state_weighting="auto",
                            probability_source="filtered", min_condition_trials=3,
                            minimum_condition_events=20, ridge=1e-3,
                            noise_floor_deg=.2, source_label=None):
    """Fit timing templates and a neutral motor/noise readout on training trials.

    ``trials`` must include ALL usable source trials, including those with no
    valid detected events. Required columns: session_id,trial,duration_sec;
    background_noise,target_visibility enable condition matching. ``train_mask``
    is Boolean over trials, not events. Source coordinates are recentered by
    the explicitly supplied screen center (or rectangle midpoint).

    ``motor_event_mask`` is an optional Boolean mask over INPUT events. All
    training events remain in timing/count templates; only selected events
    enter the motor/noise fit. This can exclude unavailable causal pre-state
    probabilities from motor calibration without reducing observed event rate.

    Events require onset_sec,offset_sec,start/endpoint_x/y_deg,target_left/right
    x/y_deg. state_weighting='auto' chooses explicit intended_state, else fully
    available causal pre_p_*, else state-independent target controls. Explicit
    filtered weighting requires probability_source='filtered'; smoothed landing
    labels must not be supplied as causal intended states. Rho is NOT fitted.
    """
    started = time.perf_counter()
    trials = _validate_trials(trials)
    source = pd.DataFrame(events).copy()
    required = {"session_id", "trial", "onset_sec", "offset_sec"}
    for name in ("start", "endpoint", "target_left", "target_right"):
        required.update((f"{name}_x_deg", f"{name}_y_deg"))
    if not required.issubset(source):
        raise ValueError("Calibration events are missing: "+", ".join(sorted(required-set(source))))
    if train_mask is None:
        mask = np.ones(len(trials), dtype=bool)
    else:
        mask = np.asarray(train_mask)
        if mask.dtype != bool or mask.shape != (len(trials),):
            raise ValueError("train_mask must be Boolean with one entry per source trial")
    if not mask.any():
        raise ValueError("At least one independent calibration trial is required")
    bounds, center = _bounds_and_center(screen_bounds_deg, screen_center_deg)
    if (not np.isfinite(ridge) or ridge <= 0 or not np.isfinite(noise_floor_deg)
            or noise_floor_deg <= 0 or int(min_condition_trials) < 1
            or int(minimum_condition_events) < 1):
        raise ValueError("Positive ridge, noise floor and minimum stratum sizes are required")
    trial_lookup = {key: record for key, record in zip(_keys(trials), trials.to_dict("records"))}
    training_keys = {key for key, selected in zip(_keys(trials), mask) if selected}
    source_keys = _keys(source)
    if not set(source_keys).issubset(trial_lookup):
        raise ValueError("Every calibration event must belong to declared trial exposure metadata")
    source["_key"] = source_keys
    if motor_event_mask is None:
        source["_motor_selected"] = True
    else:
        motor_mask = np.asarray(motor_event_mask)
        if motor_mask.dtype != bool or motor_mask.shape != (len(source),):
            raise ValueError("motor_event_mask must be Boolean with one entry per INPUT event")
        source["_motor_selected"] = motor_mask
    source = source.loc[source._key.map(lambda key: key in training_keys)].copy()
    if int(source._motor_selected.sum()) < 8:
        raise ValueError("At least eight finite training events are needed for motor calibration")
    # Coordinates become screen-centered; displacements, time and condition
    # metadata retain their units. No empirical reward location is consulted.
    for name in ("start", "endpoint", "target_left", "target_right"):
        source[[f"{name}_x_deg", f"{name}_y_deg"]] -= center
    coordinate_columns = sorted(required-{ "session_id", "trial" })
    if not np.all(np.isfinite(source[coordinate_columns].to_numpy(float))):
        raise ValueError("Apply one model-independent finite-event mask before calibration")
    for name in ("start", "endpoint"):
        xy = source[[f"{name}_x_deg", f"{name}_y_deg"]].to_numpy(float)
        if np.any(xy < (bounds[:, 0]-center)) or np.any(xy > (bounds[:, 1]-center)):
            raise ValueError("Calibration starts/endpoints lie outside declared screen bounds")
    motor_source = source.loc[source._motor_selected]
    if state_weighting == "auto":
        if "intended_state" in motor_source and motor_source.intended_state.notna().all():
            state_weighting = "intended"
        elif all(name in motor_source for name in ("pre_p_left", "pre_p_right", "pre_p_nontracking")) and np.all(np.isfinite(
                motor_source[["pre_p_left", "pre_p_right", "pre_p_nontracking"]].to_numpy(float))):
            state_weighting = "filtered"
        else:
            state_weighting = "state-independent"
    if state_weighting not in ("intended", "filtered", "state-independent"):
        raise ValueError("state_weighting must be auto, intended, filtered, or state-independent")
    if state_weighting == "filtered" and probability_source != "filtered":
        raise ValueError("Only explicitly filtered pre-event probabilities may weight target controls")

    templates, designs, displacements, conditions, temporal_gaps, motor_durations, motor_trial_keys = [], [], [], [], [], [], []
    for key, selected in zip(_keys(trials), mask):
        if not selected:
            continue
        trial = trial_lookup[key]
        part = source.loc[source._key.map(lambda value: value == key)].sort_values("onset_sec")
        onset, offset = part.onset_sec.to_numpy(float), part.offset_sec.to_numpy(float)
        if (np.any(onset < 0) or np.any(offset <= onset) or np.any(offset > float(trial["duration_sec"])+1e-8)
                or (len(onset) > 1 and np.any(onset[1:] < offset[:-1]-1e-10))):
            raise ValueError("Source event trains must be nonoverlapping and lie within declared trial duration")
        initial = (part[["start_x_deg", "start_y_deg"]].iloc[0].to_numpy(float)
                   if len(part) else np.zeros(2))
        templates.append(dict(source_session_id=key[0], source_trial=key[1],
                              duration_sec=float(trial["duration_sec"]), condition=_condition(trial),
                              onset_sec=onset, offset_sec=offset, initial_start_deg=initial,
                              source_start_deg=part[["start_x_deg", "start_y_deg"]].to_numpy(float),
                              n_events=len(part)))
        previous = np.zeros(2)
        for row in part.to_dict("records"):
            start = np.asarray([row["start_x_deg"], row["start_y_deg"]])
            end = np.asarray([row["endpoint_x_deg"], row["endpoint_y_deg"]])
            if row["_motor_selected"]:
                designs.append(_feature_vectors(row, start, previous, state_weighting))
                displacements.append(end-start)
                conditions.append(_condition(trial))
                motor_durations.append(float(row["offset_sec"]-row["onset_sec"]))
                motor_trial_keys.append(key)
            previous = end-start
        temporal_gaps.extend((onset[1:]-offset[:-1]).tolist())
    design, displacement = np.asarray(designs), np.asarray(displacements)
    global_motor = _fit_motor(design, displacement, ridge, noise_floor_deg)
    condition_motors = {}
    for condition in set(conditions):
        selected = np.array([value == condition for value in conditions])
        n_trials = len({key for key, included in zip(motor_trial_keys, selected) if included})
        if n_trials >= int(min_condition_trials) and selected.sum() >= int(minimum_condition_events):
            condition_motors[_condition_label(condition)] = _fit_motor(
                design[selected], displacement[selected], ridge, noise_floor_deg)
    count = np.asarray([template["n_events"] for template in templates])
    exposure = np.asarray([template["duration_sec"] for template in templates])
    source_hash = hashlib.sha256(pd.util.hash_pandas_object(
        source.drop(columns="_key"), index=False).to_numpy().tobytes()
        +pd.util.hash_pandas_object(trials.loc[mask], index=False).to_numpy().tobytes()).hexdigest()
    profile = dict(schema="empirical-saccade-process-v1", source_label=source_label,
                   source_hash=source_hash, templates=templates, global_motor=global_motor,
                   condition_motors=condition_motors, condition_columns=CONDITION_COLUMNS,
                   state_weighting=state_weighting, probability_source=probability_source,
                   bounds_deg=bounds-center[:, None], source_screen_center_deg=center,
                   coordinate_origin="screen_center", coordinate_unit="visual_degree",
                   min_condition_trials=int(min_condition_trials),
                   calibration_trial_keys=sorted(training_keys), n_calibration_trials=len(templates),
                   n_calibration_events=int(count.sum()), noise_floor_deg=float(noise_floor_deg),
                   n_timing_calibration_events=int(count.sum()), n_motor_calibration_events=len(displacement),
                   noise_model="isotropic variance = intercept_deg2 + slope*predicted_amplitude_deg^2",
                   timing_model="whole-trial bootstrap including zero-event trials; no time rescaling",
                   timing_summary=dict(mean_events_per_trial=float(count.mean()),
                                       median_events_per_trial=float(np.median(count)),
                                       zero_event_trial_fraction=float(np.mean(count == 0)),
                                       events_per_second=float(count.sum()/exposure.sum()),
                                       total_exposure_sec=float(exposure.sum()),
                                       median_event_duration_sec=float(np.median(source.offset_sec-source.onset_sec)),
                                       median_inter_event_gap_sec=float(np.median(temporal_gaps)) if temporal_gaps else None),
                   calibration_seconds=time.perf_counter()-started)
    predicted_displacement = (np.einsum("ncp,p->nc", design, global_motor["gains"])
                              +global_motor["intercept_deg"])
    diagnostic_index = np.unique(np.linspace(0, len(displacement)-1, min(4096, len(displacement))).round().astype(int))
    onset_intervals = [np.diff(template["onset_sec"]) for template in templates if template["n_events"] > 1]
    profile["calibration_diagnostics"] = dict(
        observed_amplitude_deg=np.linalg.norm(displacement[diagnostic_index], axis=1),
        predicted_amplitude_deg=np.linalg.norm(predicted_displacement[diagnostic_index], axis=1),
        residual_rms_per_coordinate_deg=np.sqrt(.5*np.sum(
            (displacement[diagnostic_index]-predicted_displacement[diagnostic_index])**2, axis=1)),
        duration_sec=(source.offset_sec-source.onset_sec).to_numpy(float)[:4096],
        motor_duration_sec=np.asarray(motor_durations)[diagnostic_index],
        onset_interval_sec=np.concatenate(onset_intervals)[:4096] if onset_intervals else np.empty(0),
        event_counts=count,
    )
    profile["profile_id"] = hashlib.sha256(json.dumps(
        dict(source_hash=source_hash, bounds=profile["bounds_deg"].tolist(), state_weighting=state_weighting,
             ridge=ridge, noise_floor_deg=noise_floor_deg, min_condition_trials=min_condition_trials,
             minimum_condition_events=minimum_condition_events), sort_keys=True).encode()).hexdigest()[:16]
    return profile


def event_schedule(trials, profile, *, seed=2026, duration_policy="crop", state_path=None, dt=None):
    """Bootstrap empirical whole-trial event trains without changing their time axis.

    duration_policy='crop' draws only source trains whose exposure covers the
    complete target trial, then crops events ending beyond its duration. This
    is explicit censoring, NOT time rescaling. 'require_equal' instead requires
    matched duration. A source train shorter than a target trial is never padded
    with an unsupported event-free interval. Condition matches are preferred;
    sparse/unknown strata use the global donor pool and are flagged.

    Optional ``state_path`` (trial x step) with ``dt`` annotates intended_state
    from the latent state at onset, never from a subsequently emitted endpoint.
    No extra transition-locked events are inserted without calibration.
    """
    trials = _validate_trials(trials)
    if duration_policy not in ("crop", "require_equal"):
        raise ValueError("duration_policy must be crop or require_equal; event times are never rescaled")
    if profile.get("schema") != "empirical-saccade-process-v1":
        raise ValueError("Unsupported empirical event-process profile")
    states = None if state_path is None else np.asarray(state_path)
    if states is not None:
        if (states.ndim != 2 or len(states) != len(trials) or not np.issubdtype(states.dtype, np.integer)
                or np.any((states < 0) | (states > 2)) or dt is None or not np.isfinite(dt) or dt <= 0):
            raise ValueError("state_path must be integer trial x step states 0/1/2 with positive dt")
    rng = np.random.default_rng(seed)
    records, audits = [], []
    templates = profile["templates"]
    for trial_index, trial in enumerate(trials.to_dict("records")):
        duration = float(trial["duration_sec"])
        available = [template for template in templates
                     if (template["duration_sec"]+1e-8 >= duration if duration_policy == "crop"
                         else np.isclose(template["duration_sec"], duration, atol=1e-8, rtol=0))]
        matching = [template for template in available if template["condition"] == _condition(trial)]
        condition_match = len(matching) >= int(profile["min_condition_trials"])
        pool = matching if condition_match else available
        if not pool:
            raise ValueError(f"No empirical donor exposure covers target trial duration {duration:g}s; do not silently rescale")
        donor = pool[int(rng.integers(len(pool)))]
        selected = donor["offset_sec"] <= duration+1e-8
        audit = dict(session_id=str(trial["session_id"]), trial=trial["trial"],
                     duration_sec=duration, n_events=int(selected.sum()),
                     donor_session_id=donor["source_session_id"], donor_trial=donor["source_trial"],
                     donor_duration_sec=donor["duration_sec"], donor_condition_match=condition_match,
                     n_censored_events=int((~selected).sum()))
        audits.append(audit)
        for source_event in np.flatnonzero(selected):
            onset, offset = donor["onset_sec"][source_event], donor["offset_sec"][source_event]
            # Every row carries its own empirical starting anchor, so an
            # explicitly removed initial latency-unsupported event does not
            # force the later first observation to use an earlier anchor.
            initial_start = donor.get("source_start_deg", np.broadcast_to(
                donor["initial_start_deg"], (donor["n_events"], 2)))[source_event]
            row = {**trial, **audit, "onset_sec": float(onset), "offset_sec": float(offset),
                   "duration_sec": float(offset-onset), "trial_duration_sec": duration,
                   "initial_start_x_deg": float(initial_start[0]),
                   "initial_start_y_deg": float(initial_start[1])}
            if states is not None:
                step = int(np.floor((float(onset)+1e-10)/float(dt)))
                if step >= states.shape[1]:
                    raise ValueError("Supplied state_path does not cover an event onset")
                row["intended_state"] = int(states[trial_index, step])
            records.append(row)
    columns = ["event_id", "session_id", "trial", "onset_sec", "offset_sec", "duration_sec"]
    events = pd.DataFrame(records)
    if not len(events):
        events = pd.DataFrame(columns=columns[1:])
    events.insert(0, "event_id", np.arange(len(events), dtype=int))
    events.attrs.update(schema="empirical-bootstrap-event-schedule-v1", profile_id=profile["profile_id"],
                        seed=int(seed), duration_policy=duration_policy, time_rescaling="none",
                        trial_audit=pd.DataFrame(audits), includes_zero_event_trials=True,
                        event_selection="empirical templates independent of learner belief and sampled endpoints")
    return events


def baseline_at_event(profile, row, start, previous_displacement):
    """Neutral endpoint mean/covariance from causal geometry and fixed calibration.

    Predicted amplitude means the length of the baseline mean displacement.
    It is not the observed/sampled amplitude, and no endpoint is read here.
    When calibration used filtered weights, simulations may supply pre_p_* as
    explicit one-hot known latent states; that ideal-state convention must be
    reported rather than mistaken for empirical inference certainty.
    """
    start, previous = np.asarray(start, float), np.asarray(previous_displacement, float)
    if start.shape != (2,) or previous.shape != (2,) or not np.all(np.isfinite(np.r_[start, previous])):
        raise ValueError("start and previous_displacement must be finite x,y vectors")
    motor = profile["condition_motors"].get(_condition_label(_condition(row)), profile["global_motor"])
    vectors = _feature_vectors(row, start, previous, profile["state_weighting"])
    displacement = vectors@np.asarray(motor["gains"])+np.asarray(motor["intercept_deg"])
    variance = (float(motor["noise_variance_intercept_deg2"])
                +float(motor["noise_variance_slope"])*float(displacement@displacement))
    return start+displacement, np.eye(2)*variance


def _event_field(fields, index, grid, n_events):
    if callable(fields):
        value = np.asarray(fields(np.array([index], dtype=int)), dtype=float)
        if value.shape in ((1, *grid.shape), (1, len(grid.points))):
            return value.reshape(grid.shape)
        raise ValueError("Field provider must return (len(indices),ny,nx) or (len(indices),point)")
    value = np.asarray(fields, dtype=float)
    if value.shape in (grid.shape, (len(grid.points),)):
        return value.reshape(grid.shape)
    if value.shape in ((n_events, *grid.shape), (n_events, len(grid.points))):
        return value[index].reshape(grid.shape)
    raise ValueError("fields must be a static field, event x field array, or provider(indices)")


def sample_sequential_events(events, grid, fields, profile, *, rho, value_scale=1.,
                              seed=2026, field_callback=None, max_proposals_per_event=1000000):
    """Generate matched continuous endpoints on a predeclared event schedule.

    Returns ``(events, known)``; known['mean'] and known['covariance'] are the
    conditional baseline arrays to score *every* candidate on these same
    observed starts. Never recursively generate candidate-specific starts when
    calculating observed-data likelihood. Fields may be arrays or a batched
    provider(indices). Alternatively, fields=None with
    field_callback(event_index,causal_row)->(ny,nx) computes only the current
    pre-event expected-reward field. Current endpoints are removed from that
    row; the callback is responsible for not using future external history.
    """
    started = time.perf_counter()
    attrs = dict(getattr(events, "attrs", {}))
    output = pd.DataFrame(events).copy().reset_index(drop=True)
    if (fields is None) == (field_callback is None):
        raise ValueError("Supply exactly one of fields or field_callback")
    if field_callback is not None and not callable(field_callback):
        raise ValueError("field_callback must be callable")
    if not {"session_id", "trial", "onset_sec", "offset_sec", "event_id"}.issubset(output):
        raise ValueError("Event schedule requires session_id,trial,onset_sec,offset_sec,event_id")
    bounds = np.asarray(profile["bounds_deg"])
    if not np.allclose(bounds, [[grid.x_deg[0], grid.x_deg[-1]], [grid.y_deg[0], grid.y_deg[-1]]]):
        raise ValueError("Endpoint field domain must equal the calibrated bounded observation domain")
    keys = _keys(output)
    seen = set()
    previous_key, previous_offset = None, -np.inf
    previous_landing, previous_movement = np.zeros(2), np.zeros(2)
    means, covariances, proposals = [], [], []
    rng = np.random.default_rng(seed)
    for index, row in enumerate(output.to_dict("records")):
        key = keys[index]
        onset, offset = float(row["onset_sec"]), float(row["offset_sec"])
        if not np.isfinite(onset+offset) or onset < 0 or offset <= onset:
            raise ValueError("Events need finite nonnegative onset and later offset")
        if key != previous_key:
            if key in seen:
                raise ValueError("Trial events must be contiguous, in chronological order")
            seen.add(key)
            start = np.asarray([row.get("initial_start_x_deg", 0.), row.get("initial_start_y_deg", 0.)])
            previous_movement = np.zeros(2)
            previous_offset = -np.inf
        else:
            start = previous_landing.copy()
        if onset < previous_offset-1e-10:
            raise ValueError("Overlapping/out-of-order event schedule cannot define sequential starts")
        if np.any(start < bounds[:, 0]) or np.any(start > bounds[:, 1]):
            raise ValueError("Initial/previous landing lies outside calibrated screen bounds")
        row["start_x_deg"], row["start_y_deg"] = start
        row["previous_movement_x_deg"], row["previous_movement_y_deg"] = previous_movement
        mean, covariance = baseline_at_event(profile, row, start, previous_movement)
        causal_row = {name: value for name, value in row.items()
                      if not name.startswith(("endpoint_", "displacement_"))
                      and name not in ("amplitude_deg",)}
        field = (np.asarray(field_callback(index, causal_row), dtype=float) if field_callback is not None
                 else _event_field(fields, index, grid, len(output)))
        sampled = spatial.sample_endpoints(
            grid, field, mean[None, :], covariance[None, :, :], rho=rho,
            value_scale=value_scale, seed=int(rng.integers(0, 2**32)),
            max_proposals_per_event=max_proposals_per_event)
        endpoint = sampled["endpoints"][0]
        movement = endpoint-start
        for name, values in (("start", start), ("endpoint", endpoint), ("displacement", movement),
                             ("previous_movement", previous_movement)):
            output.loc[index, [f"{name}_x_deg", f"{name}_y_deg"]] = values
        output.loc[index, "amplitude_deg"] = np.linalg.norm(movement)
        means.append(mean)
        covariances.append(covariance)
        proposals.append(int(sampled["proposal_counts"][0]))
        previous_landing, previous_movement = endpoint, movement
        previous_key, previous_offset = key, offset
    output.attrs.update(attrs)
    output.attrs.update(source="empirically-calibrated-staged-saccade-observations",
                        profile_id=profile["profile_id"], generation_seed=int(seed),
                        state_feedback="latent states/rewards fixed; endpoints do not alter reward history",
                        start_rule="previous landing within trial; empirical first-event anchor",
                        pull_rho=float(rho), value_scale=float(value_scale))
    known = dict(mean=np.asarray(means).reshape(-1, 2), covariance=np.asarray(covariances).reshape(-1, 2, 2),
                 proposal_counts=np.asarray(proposals, dtype=int), profile_id=profile["profile_id"],
                 sampler="continuous_gaussian_rejection_with_bilinear_field",
                 state_weighting=profile["state_weighting"], rho=float(rho), value_scale=float(value_scale),
                 runtime_sec=time.perf_counter()-started,
                 n_events=len(output), n_trials_including_zero=len(attrs.get("trial_audit", seen)))
    return output, known


def plot_event_validation(profile, events, *, trials=None, reference_events=None,
                          reference_trials=None):
    """Timing/geometry/noise checks, optionally against INDEPENDENT held-out data.

    Without reference_events, reference distributions are calibration summaries
    and are labeled as such (not validation). Supply reference_trials alongside
    held-out reference_events to retain its zero-event-trial denominator. The
    function only plots: it never estimates/revises the calibration profile.
    """
    import matplotlib.pyplot as plt
    event_attrs = dict(getattr(events, "attrs", {}))
    events = pd.DataFrame(events).copy()
    events.attrs.update(event_attrs)
    diagnostics = profile["calibration_diagnostics"]
    reference_label = "Calibration (not held out)"
    if reference_events is None:
        reference_counts = np.asarray(diagnostics["event_counts"])
        reference_isi = np.asarray(diagnostics["onset_interval_sec"])
        reference_duration = np.asarray(diagnostics["duration_sec"])
        reference_amplitude = np.asarray(diagnostics["observed_amplitude_deg"])
    else:
        reference_events = pd.DataFrame(reference_events)
        reference_label = "Independent held-out empirical"
        if reference_trials is None:
            raise ValueError("Held-out validation needs trial metadata including zero-event trials")
        reference_counts = _event_counts(reference_events, _validate_trials(reference_trials))
        reference_isi = _onset_intervals(reference_events)
        reference_duration = (reference_events.offset_sec-reference_events.onset_sec).to_numpy(float)
        reference_amplitude = np.linalg.norm(reference_events[["endpoint_x_deg", "endpoint_y_deg"]].to_numpy(float)
                                             -reference_events[["start_x_deg", "start_y_deg"]].to_numpy(float), axis=1)
    if trials is not None:
        simulated_counts = _event_counts(events, _validate_trials(trials))
    elif "trial_audit" in getattr(events, "attrs", {}):
        # Post-alignment exclusions may change counts; use trial_audit only
        # as a list of all trial exposures, not as stale accepted-event counts.
        simulated_counts = _event_counts(events, pd.DataFrame(events.attrs["trial_audit"]))
    else:
        raise ValueError("Provide simulation trial metadata so zero-event trials remain represented")
    simulated_isi = _onset_intervals(events)
    simulated_duration = (events.offset_sec-events.onset_sec).to_numpy(float)
    simulated_amplitude = np.linalg.norm(events[["endpoint_x_deg", "endpoint_y_deg"]].to_numpy(float)
                                         -events[["start_x_deg", "start_y_deg"]].to_numpy(float), axis=1)
    figure, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    for axis, reference, simulated, xlabel in zip(
            axes.ravel()[:4],
            (reference_counts, reference_isi, reference_duration, reference_amplitude),
            (simulated_counts, simulated_isi, simulated_duration, simulated_amplitude),
            ("Events per trial (including zero)", "Onset-to-onset interval (s)",
             "Event duration (s)", "Movement amplitude (deg)")):
        finite = [np.asarray(value)[np.isfinite(value)] for value in (reference, simulated)]
        combined = np.concatenate(finite)
        if len(combined):
            bins = np.histogram_bin_edges(combined, bins=25)
            for value, label, color in zip(finite, (reference_label, "Staged simulation"), ("black", "teal")):
                if len(value):
                    axis.hist(value, bins=bins, density=True, histtype="step", label=label, color=color)
        axis.set(xlabel=xlabel, ylabel="Density")
    axes[0, 0].legend(fontsize=8)
    amplitude = np.asarray(diagnostics["predicted_amplitude_deg"])
    residual = np.asarray(diagnostics["residual_rms_per_coordinate_deg"])
    axes[1, 1].scatter(amplitude, residual, s=5, alpha=.15, color="gray", label="Calibration residual")
    limit = max(1., float(np.quantile(amplitude, .99)))
    x = np.linspace(0, limit, 100)
    motor = profile["global_motor"]
    axes[1, 1].plot(x, np.sqrt(motor["noise_variance_intercept_deg2"]
                              +motor["noise_variance_slope"]*x*x), color="black", label="Fixed noise law")
    axes[1, 1].set(xlabel="Predicted baseline amplitude (deg)", ylabel="Per-coordinate residual SD (deg)",
                    title="Noise calibration; not a held-out fit test")
    axes[1, 1].legend(fontsize=8)
    text = (f"Calibration: {profile['n_calibration_trials']} trials; {profile['n_calibration_events']} events\n"
            f"Simulated: {len(simulated_counts)} trials; {len(events)} events\n"
            f"Reference: {len(reference_counts)} trials\n"
            f"Zero-event trials: reference {np.mean(reference_counts == 0):.1%}, "
            f"simulated {np.mean(simulated_counts == 0):.1%}\n"
            f"Target controls: {profile['state_weighting']}\n"
            "Sequential starts = previous landing\n"
            "Rho is an explicit scenario, not motor-calibrated\n"
            "Latent state/reward history unchanged by endpoints")
    axes[1, 2].text(0, 1, text, va="top", fontsize=9)
    axes[1, 2].set_axis_off()
    figure.suptitle("Event-level observation checks: timing, counts, geometry and residual noise")
    return figure


def _event_counts(events, trials):
    counts = {}
    for key in _keys(events):
        counts[key] = counts.get(key, 0)+1
    return np.asarray([counts.get(key, 0) for key in _keys(trials)], dtype=int)


def _onset_intervals(events):
    values = []
    keys = _keys(events)
    for key in dict.fromkeys(keys):
        mask = np.asarray([value == key for value in keys])
        values.extend(np.diff(np.sort(events.loc[mask, "onset_sec"].to_numpy(float))).tolist())
    return np.asarray(values, dtype=float)
