"""Conditional target-step response kernels for CoPs behavior.

This is deliberately a conditional, physically scaled CCG/local-projection
analysis, not a claim to identify a neural circuit or pure sensory latency.
Each input is one target-step event. Predictors precede that event; responses
are native gaze increments integrated into subsequent lag bins. Overlapping
responses are kept together in whole-trial cross-validation/bootstrap.
"""
from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

MODELS = ("baseline", "proximity_bias", "proximity_gain", "proximity_shape")


def _trials(dataset):
    return dataset["trials"] if isinstance(dataset, dict) else dataset


def _condition(trial):
    difficulty = f"bg={float(trial['bg']):g}, coh={float(trial['coherence']):g}, nT={int(trial.get('n_targets', 2))}"
    task = str(trial.get("condition_dataset", "") or "")
    return f"dataset={task}, {difficulty}" if task else difficulty


def _proximity(position, center, sigma, measure):
    distance = np.linalg.norm(position-center, axis=-1)
    if measure == "gaussian":
        return np.exp(-0.5*(distance/sigma)**2)
    if measure == "negative_distance":
        return -distance
    raise ValueError("proximity_measure must be 'gaussian' or 'negative_distance'")


def _boundary_distance(position, bounds):
    """Bounds follow systemid_data: [xmin,xmax,ymin,ymax], in degrees."""
    return np.minimum.reduce((position[:, 0]-bounds[0], bounds[1]-position[:, 0],
                              position[:, 1]-bounds[2], bounds[3]-position[:, 1]))


def prepare_response_data(
    dataset, *, lag_window_sec=0.8, lag_bin_sec=0.05,
    reference_source="auto", proximity_measure="gaussian",
    boundary_margin_deg=2.0, minimum_reference_margin_deg=0.0,
    max_pre_gaze_gap_sec=0.025, max_eye_gap_sec=0.010,
    minimum_bin_coverage=0.95, hard_threshold=0.9, max_state_age_sec=None,
):
    """Build event-aligned responses; never filter/interpolate eye positions.

    ``auto`` uses the single target model-free and requires held-out SM3
    filtered states for two targets. Only strictly earlier, sufficiently
    recent states with unconditional target probability > hard_threshold
    select a reference; missing, ambiguous and nontracking states are skipped.
    Explicit ``pre_gaze_nearest`` is a geometric comparison, NOT ground truth
    attention. ``identity`` is an explicit fixed-T1 synthetic/oracle reference.

    Every response bin uses complete native eye intervals lying inside that
    bin (no partial interval interpolation). Insufficient coverage is NaN.
    Outputs are average gaze velocity in deg/s. Its displacement-input
    regression coefficient has units 1/s; its lag integral is deg/deg.
    """
    from systemid_states import resolve_reference_source, lookup_pre_states, select_pre_reference
    if reference_source not in {"auto", "pre_gaze_nearest", "model-free", "pre_filtered", "identity"}:
        raise ValueError("Unknown reference_source")
    if lag_window_sec <= 0 or lag_bin_sec <= 0 or lag_bin_sec > lag_window_sec:
        raise ValueError("Lag window and bin must be positive, with bin <= window")
    if not 0 < minimum_bin_coverage <= 1:
        raise ValueError("minimum_bin_coverage must be in (0,1]")
    if boundary_margin_deg < 0 or minimum_reference_margin_deg < 0:
        raise ValueError("Margins must be nonnegative")
    if min(max_pre_gaze_gap_sec, max_eye_gap_sec) <= 0:
        raise ValueError("Gap limits must be positive")
    edges = np.arange(0, lag_window_sec+lag_bin_sec/2, lag_bin_sec)
    if edges[-1] < lag_window_sec-1e-10:
        edges = np.r_[edges, lag_window_sec]
    edges[-1] = lag_window_sec
    records, responses, audits, motion_audit = [], [], [], []
    for trial in _trials(dataset):
        t = np.asarray(trial["time"], float)
        g = np.asarray(trial["gaze"], float)
        s = np.asarray(trial["step_time"], float)
        targets = np.asarray(trial["targets"], float)
        n_targets = int(trial.get("n_targets", np.isfinite(targets[:, 1]).all(axis=1).any()+1))
        source = "identity" if reference_source == "identity" else resolve_reference_source(trial, reference_source)
        state_probabilities = np.full((len(s), 3), np.nan)
        state_times = np.full(len(s), np.nan)
        if source == "pre_filtered":
            state_probabilities, state_times, _ = lookup_pre_states(
                trial, s, max_age_sec=max_state_age_sec)
        center = np.asarray(trial["reward_center"], float)
        sigma = float(trial["reward_sigma"])
        if t.ndim != 1 or g.shape != (len(t), 2) or targets.shape != (len(s), 2, 2):
            raise ValueError("Invalid trial array shapes")
        if len(t) < 3 or len(s) < 2:
            continue
        if not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
            raise ValueError("Eye clocks must be finite and strictly increasing")
        if not np.all(np.isfinite(s)) or np.any(np.diff(s) <= 0):
            raise ValueError("Target step times must be finite and strictly increasing")
        if center.shape != (2,) or not np.all(np.isfinite(center)) or not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("Finite reward center and positive reward_sigma are required")
        if not np.isfinite(float(trial["coherence"])) or not np.isfinite(float(trial["bg"])):
            raise ValueError("Finite coherence and background metadata are required")
        valid = np.asarray(trial.get("valid", np.ones(len(t), bool)), bool) & np.all(np.isfinite(g), axis=1)
        dt = np.diff(t)
        good_interval = valid[:-1] & valid[1:] & (dt <= max_eye_gap_sec)
        d_g = np.diff(g, axis=0)
        # Prefix sums integrate only genuine observed eye intervals.
        duration = np.r_[0., np.cumsum(np.where(good_interval, dt, 0.))]
        displacement = np.vstack((np.zeros(2), np.cumsum(np.where(good_interval[:, None], d_g, 0.), axis=0)))
        rejected = {"pre_gaze_missing": 0, "boundary": 0, "ambiguous_reference": 0,
                    "target_missing": 0, "no_response": 0, "nontracking": 0,
                    "ambiguous": 0, "before_first_state": 0, "state_gap": 0,
                    "missing_probability": 0, "target_unavailable": 0}
        kept = 0
        group = f"{trial['session_id']}::trial={int(trial['trial'])}"
        task_metadata = {key: str(trial.get(key, "") or "") for key in
                         ("dataset", "condition_dataset", "source_folder", "source_session_id")}
        steps = np.diff(targets, axis=0)
        bounds = np.asarray(trial.get("bounds", []), float)
        if boundary_margin_deg > 0 and bounds.shape != (4,):
            raise ValueError("Texture bounds are required for boundary exclusion; explicitly set boundary_margin_deg=0 only after auditing")
        interior = np.ones(len(s)-1, bool)
        if bounds.shape == (4,):
            for k in range(1, len(s)):
                interior[k-1] = np.all(_boundary_distance(targets[k-1, :n_targets], bounds) >= boundary_margin_deg)
        for identity in range(n_targets):
            for axis, axis_name in enumerate(("x", "y")):
                u = steps[:, identity, axis]
                for lag in (1, 2, 3):
                    ok = interior[:-lag] & interior[lag:] & np.isfinite(u[:-lag]) & np.isfinite(u[lag:])
                    rho = np.nan
                    if np.sum(ok) > 5 and np.std(u[:-lag][ok]) > 0 and np.std(u[lag:][ok]) > 0:
                        rho = np.corrcoef(u[:-lag][ok], u[lag:][ok])[0, 1]
                    motion_audit.append({"group": group, **task_metadata,
                                         "date": str(trial.get("date", "")),
                                         "target": identity+1, "axis": axis_name,
                                         "lag_steps": lag, "correlation": rho, "n_pairs": int(ok.sum())})
        for k in range(1, len(s)):
            event_time = s[k]
            pre = np.searchsorted(t, event_time, side="left")-1
            if pre < 0 or not valid[pre] or event_time-t[pre] > max_pre_gaze_gap_sec:
                rejected["pre_gaze_missing"] += 1
                continue
            pre_pos = targets[k-1]
            u = steps[k-1]
            if not np.all(np.isfinite(pre_pos[:n_targets])) or not np.all(np.isfinite(u[:n_targets])):
                rejected["target_missing"] += 1
                continue
            if not interior[k-1]:
                rejected["boundary"] += 1
                continue
            errors = pre_pos-g[pre]
            distances = np.linalg.norm(errors, axis=1)
            ref = 0
            if n_targets == 2 and source == "pre_gaze_nearest":
                if abs(distances[0]-distances[1]) < minimum_reference_margin_deg:
                    rejected["ambiguous_reference"] += 1
                    continue
                ref = int(np.argmin(distances))
            elif n_targets == 2 and source == "pre_filtered":
                ref, reason = select_pre_reference(
                    trial, event_time, pre_pos, g[pre], reference_source=source,
                    hard_threshold=hard_threshold, max_age_sec=max_state_age_sec)
                if ref is None:
                    rejected[reason] = rejected.get(reason, 0)+1
                    continue
            alt = 1-ref
            y = np.full((len(edges)-1, 2), np.nan)
            for ell, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
                # Select full intervals [t_i,t_i+1] wholly inside this bin.
                start = np.searchsorted(t, event_time+lo, side="left")
                stop = np.searchsorted(t, event_time+hi, side="right")-1
                if stop <= start or stop >= len(t):
                    continue
                observed = duration[stop]-duration[start]
                if observed >= minimum_bin_coverage*(hi-lo)-1e-10:
                    y[ell] = (displacement[stop]-displacement[start])/observed
            if not np.any(np.isfinite(y)):
                rejected["no_response"] += 1
                continue
            proximity = _proximity(pre_pos, center, sigma, proximity_measure)
            reward_vector = center-g[pre]
            reward_direction = reward_vector/max(np.linalg.norm(reward_vector), 1e-8)
            previous_velocity = np.zeros(2)
            if pre >= 1 and good_interval[pre-1]:
                previous_velocity = d_g[pre-1]/dt[pre-1]
            row = {"group": group, "session_id": str(trial["session_id"]), "trial": int(trial["trial"]),
                   **task_metadata,
                   "date": str(trial.get("date", "")), "reference_source": source,
                   "state_source_time": state_times[k],
                   "state_age_sec": event_time-state_times[k],
                   "state_reference_probability": state_probabilities[k, ref],
                   "input_time": event_time, "condition": _condition(trial), "coherence": float(trial["coherence"]),
                   "bg": float(trial["bg"]), "n_targets": n_targets, "reference_identity": ref+1,
                   "p_reference": proximity[ref], "p_alternative": proximity[alt] if n_targets == 2 else 0.,
                   "distance_reference": np.linalg.norm(pre_pos[ref]-center),
                   "distance_alternative": np.linalg.norm(pre_pos[alt]-center) if n_targets == 2 else np.nan,
                   "separation": np.linalg.norm(pre_pos[ref]-pre_pos[alt]) if n_targets == 2 else 0.}
            for axis, name in enumerate(("x", "y")):
                row[f"u_reference_{name}"] = u[ref, axis]
                row[f"u_alternative_{name}"] = u[alt, axis] if n_targets == 2 else 0.
                row[f"error_reference_{name}"] = errors[ref, axis]
                row[f"error_alternative_{name}"] = errors[alt, axis] if n_targets == 2 else 0.
                row[f"reference_position_{name}"] = pre_pos[ref, axis]
                row[f"gaze_{name}"] = g[pre, axis]
                row[f"previous_velocity_{name}"] = previous_velocity[axis]
                row[f"reward_direction_{name}"] = reward_direction[axis]
            records.append(row)
            responses.append(y)
            kept += 1
        audits.append({"session_id": trial["session_id"], "trial": trial["trial"], "group": group,
                       **task_metadata,
                       "date": str(trial.get("date", "")), "condition": _condition(trial), "reference_source": source,
                       "inputs": len(s)-1, "retained_inputs": kept, **rejected,
                       "eye_valid_fraction": float(valid.mean()), "timing_source": trial.get("timing_source", "unknown")})
    if not records:
        raise ValueError("No usable input/response events. Inspect timing, gap limits, boundaries and trial selection")
    events = pd.DataFrame(records)
    centers = np.stack([np.asarray(t["reward_center"], float) for t in _trials(dataset)])
    warning_text = []
    if len(np.unique(np.round(centers, 3), axis=0)) < 2:
        warning_text.append("One reward center: proximity is confounded with screen location. Effects are associations, not isolated reward effects.")
    warning_text.append("Reference is defined before each input; subsequent switches/losses are retained. Alternative influence is not automatically interference.")
    warning_text.append("Responses overlap. Use whole-trial folds and bootstrap; eye samples/events are not independent experimental replicates.")
    return {"events": events, "response_velocity": np.stack(responses), "lag_edges": edges,
            "lag_sec": (edges[:-1]+edges[1:])/2, "audit": pd.DataFrame(audits),
            "input_autocorrelation": pd.DataFrame(motion_audit), "warnings": warning_text,
            "selection": dataset.get("selection") if isinstance(dataset, dict) else None,
            "config": {"reference_source": reference_source, "proximity_measure": proximity_measure,
                       "boundary_margin_deg": boundary_margin_deg, "lag_bin_sec": lag_bin_sec,
                       "lag_window_sec": lag_window_sec, "minimum_bin_coverage": minimum_bin_coverage,
                       "minimum_reference_margin_deg": minimum_reference_margin_deg,
                       "hard_threshold": hard_threshold,
                       "max_state_age_sec": max_state_age_sec,
                       "max_pre_gaze_gap_sec": max_pre_gaze_gap_sec, "max_eye_gap_sec": max_eye_gap_sec}}


def _condition_order(events):
    columns = ["condition", "bg", "coherence", "n_targets"]
    task = ["condition_dataset"] if "condition_dataset" in events else []
    table = events[columns+task].drop_duplicates()
    return table.sort_values(task+["bg", "coherence", "n_targets"],
                             ascending=[True]*len(task)+[True, False, True])["condition"].tolist()


def _means(events, conditions):
    return {c: {role: float(events.loc[events.condition == c, f"p_{role}"].mean())
                for role in ("reference", "alternative")} for c in conditions}


def _features(events, conditions, *, bias, shape, centers):
    """One x row and one y row per input; no post-input variables."""
    n = len(events)
    names, values = [], []
    for axis_index, axis in enumerate(("x", "y")):
        axis_mask = np.tile(np.eye(2)[axis_index], n)
        for c in conditions:
            cond = np.repeat((events.condition == c).to_numpy(float), 2)*axis_mask
            names.append(f"intercept|{c}|{axis}")
            values.append(cond)
            for role in ("reference", "alternative"):
                u = np.repeat(events[f"u_{role}_{axis}"].to_numpy(float), 2)*cond
                names.append(f"motion|{role}|{c}|{axis}")
                values.append(u)
                if shape:
                    p = np.repeat(events[f"p_{role}"].to_numpy(float)-centers[c][role], 2)
                    names.append(f"modulation|{role}|{c}|{axis}")
                    values.append(u*p)
        for key in ("error_reference", "error_alternative", "reference_position", "gaze", "previous_velocity"):
            v = events[f"{key}_{axis}"].to_numpy(float)
            names.append(f"control|{key}|{axis}")
            values.append(np.repeat(v, 2)*axis_mask)
        for key in ("separation", "input_time"):
            names.append(f"control|{key}|{axis}")
            values.append(np.repeat(events[key].to_numpy(float), 2)*axis_mask)
        if bias:
            reward_direction = np.repeat(events[f"reward_direction_{axis}"].to_numpy(float), 2)*axis_mask
            names.append(f"bias|reward_direction|{axis}")
            values.append(reward_direction)
            for role in ("reference", "alternative"):
                p = np.repeat(events[f"p_{role}"].to_numpy(float), 2)
                names.append(f"bias|proximity_{role}|{axis}")
                values.append(p*axis_mask)
                names.append(f"bias|reward_pull_{role}|{axis}")
                values.append(p*reward_direction)
    return np.column_stack(values), names


def _ridge_fit(x, y, ridge):
    good = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
    if good.sum() < 4:
        raise ValueError("Fewer than four finite responses in a lag bin")
    x, y = x[good], y[good]
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-10] = 1.
    z = (x-mean)/scale
    z = np.column_stack((np.ones(len(z)), z))
    gram = z.T@z
    penalty = np.eye(gram.shape[0])*float(ridge)*len(z)
    penalty[0, 0] = 0.
    try:
        b = np.linalg.solve(gram+penalty, z.T@y)
    except np.linalg.LinAlgError:
        b = np.linalg.lstsq(gram+penalty, z.T@y, rcond=None)[0]
    coef = b[1:]/scale
    return coef, b[0]-mean@coef


def _fit_models_reference(events, response, conditions, ridge, models):
    centers = _means(events, conditions)
    y = response.transpose(0, 2, 1).reshape(len(events)*2, -1)
    fits = {}
    requested = set(models)
    internal = requested | ({"proximity_bias"} if "proximity_gain" in requested else set())
    for name in MODELS:
        if name not in internal:
            continue
        if name == "proximity_gain":
            parent = fits["proximity_bias"]
            x, names = _features(events, conditions, bias=True, shape=False, centers=centers)
            motion_columns = []
            for c in conditions:
                condition_mask = (events.condition == c).to_numpy(float)
                for ri, role in enumerate(("reference", "alternative")):
                    p = events[f"p_{role}"].to_numpy(float)-centers[c][role]
                    for ai, axis in enumerate(("x", "y")):
                        column = names.index(f"motion|{role}|{c}|{axis}")
                        modifier = np.zeros(len(x))
                        modifier[ai::2] = p*condition_mask
                        motion_columns.append((column, ri, modifier))
            alpha, previous_loss = np.zeros(2), np.inf
            # Refit nuisance and main kernels after adding gain modulation.
            # A single frozen-parent residual fit otherwise spuriously favors
            # the free-shape model even when the true effect is pure gain.
            for cycle in range(10):
                scaled = x.copy()
                for column, ri, modifier in motion_columns:
                    scaled[:, column] *= 1+alpha[ri]*modifier
                estimates = [_ridge_fit(scaled, y[:, ell], ridge) for ell in range(y.shape[1])]
                parent = {**parent, "coef": np.column_stack([b for b, _ in estimates]),
                          "offset": np.array([a for _, a in estimates])}
                prediction = scaled@parent["coef"]+parent["offset"]
                interaction = np.zeros((len(y), y.shape[1], 2))
                for column, ri, modifier in motion_columns:
                    interaction[:, :, ri] += (x[:, column]*modifier)[:, None]*parent["coef"][column]
                z, residual = interaction.reshape(-1, 2), (y-prediction).reshape(-1)
                good = np.isfinite(residual)
                loss = float(residual[good]@residual[good])
                if abs(previous_loss-loss) <= 1e-7*max(loss, 1.):
                    break
                previous_loss = loss
                gram = z[good].T@z[good]
                regularizer = float(ridge)*np.maximum(np.diag(gram), 1e-10)
                alpha += np.linalg.solve(gram+np.diag(regularizer)+np.eye(2)*1e-12,
                                         z[good].T@residual[good])
            scaled = x.copy()
            for column, ri, modifier in motion_columns:
                scaled[:, column] *= 1+alpha[ri]*modifier
            estimates = [_ridge_fit(scaled, y[:, ell], ridge) for ell in range(y.shape[1])]
            parent = {**parent, "coef": np.column_stack([b for b, _ in estimates]),
                      "offset": np.array([a for _, a in estimates])}
            fits[name] = {"parent": parent, "gain_slope": alpha, "centers": centers,
                          "names": names, "conditions": conditions, "model": name,
                          "alternating_cycles": cycle+1}
            continue
        x, names = _features(events, conditions, bias=name != "baseline", shape=name == "proximity_shape", centers=centers)
        coefs, offsets = [], []
        for ell in range(y.shape[1]):
            b, a = _ridge_fit(x, y[:, ell], ridge)
            coefs.append(b)
            offsets.append(a)
        fits[name] = {"coef": np.column_stack(coefs), "offset": np.array(offsets),
                      "names": names, "centers": centers, "conditions": conditions, "model": name}
    return {name: fits[name] for name in models}


def _fit_models(events, response, conditions, ridge, models):
    """Same fits from reusable exact sufficient statistics (reference retained)."""
    from systemid_fast import fit_models
    return fit_models(events, response, conditions, ridge, models)


def _predict(fit, events):
    name, conditions = fit["model"], fit["conditions"]
    if name == "proximity_gain":
        parent = fit["parent"]
        x, names = _features(events, conditions, bias=True, shape=False, centers=fit["centers"])
        prediction = x@parent["coef"]+parent["offset"]
        for c in conditions:
            condition_mask = (events.condition == c).to_numpy(float)
            for ri, role in enumerate(("reference", "alternative")):
                p = events[f"p_{role}"].to_numpy(float)-fit["centers"][c][role]
                for ai, axis in enumerate(("x", "y")):
                    column = names.index(f"motion|{role}|{c}|{axis}")
                    prediction[ai::2] += fit["gain_slope"][ri]*(events[f"u_{role}_{axis}"].to_numpy(float)*p*condition_mask)[:, None]*parent["coef"][column]
    else:
        x, _ = _features(events, conditions, bias=name != "baseline", shape=name == "proximity_shape", centers=fit["centers"])
        prediction = x@fit["coef"]+fit["offset"]
    return prediction.reshape(len(events), 2, -1).transpose(0, 2, 1)


def _fold_assignment(events, n_folds, seed, cv_unit="trial"):
    if cv_unit not in {"trial", "session", "day"}:
        raise ValueError("cv_unit must be trial, session, or day")
    if cv_unit != "trial":
        key = "session_id" if cv_unit == "session" else "date"
        if key not in events or events[key].astype(str).eq("").any():
            raise ValueError(f"Nonempty {key} metadata is required for {cv_unit} CV")
        # One group can contain several conditions. Never stratify a day or
        # session separately by condition, which would leak the same group.
        support = pd.crosstab(
            events[[key, "group", "condition"]].drop_duplicates()[key],
            events[[key, "group", "condition"]].drop_duplicates()["condition"])
        if ((support > 0).sum(axis=0) < 2).any():
            raise ValueError(f"Every condition needs at least two {cv_unit} groups")
        effective = min(int(n_folds), len(support))
        if effective < 2:
            raise ValueError(f"At least two {cv_unit} groups are required")
        rng, best, best_loss = np.random.default_rng(seed), None, np.inf
        counts = support.to_numpy(float)
        for _ in range(256):
            candidate = np.empty(len(support), dtype=int)
            candidate[rng.permutation(len(support))] = np.arange(len(support)) % effective
            totals = np.stack([counts[candidate == f].sum(axis=0) for f in range(effective)])
            if np.any(totals >= counts.sum(axis=0)):
                continue  # No fold may remove a condition's entire support.
            loss = np.sum((totals-counts.sum(axis=0)/effective)**2 / np.maximum(counts.sum(axis=0), 1))
            if loss < best_loss:
                best, best_loss = candidate.copy(), loss
        if best is None:
            raise ValueError(f"No supported whole-{cv_unit} split; reduce folds or inspect condition coverage")
        mapping = dict(zip(support.index, best))
        return events[key].map(mapping).to_numpy(int), effective
    groups = events[["group", "condition"]].drop_duplicates()
    if groups.group.duplicated().any():
        raise ValueError("A trial must have a single difficulty condition")
    counts = groups.groupby("condition").size()
    effective = min(int(n_folds), int(counts.min()))
    if effective < 2:
        raise ValueError("Every condition needs at least two usable trials for whole-trial cross-validation")
    if effective != n_folds:
        warnings.warn(f"Using {effective} folds: limited by trials per condition", stacklevel=2)
    rng = np.random.default_rng(seed)
    mapping = {}
    for _, frame in groups.groupby("condition", sort=True):
        shuffled = rng.permutation(frame.group.to_numpy())
        for i, group in enumerate(shuffled):
            mapping[group] = i % effective
    return events.group.map(mapping).to_numpy(int), effective


def fit_response_kernels(prepared, *, n_folds=5, seed=2026, ridge=0.001,
                         models=MODELS, verbose=True, cv_unit="trial", n_jobs=1):
    """Whole-trial CV of conditional future-bin velocity, not full trajectories.

    Scaling, proximity centering and fitting are training-fold-only. Ridge is
    fixed in advance; tune it with nested training folds if changing it based
    on fit quality. 'gain' alternates shared role slopes with nuisance/main
    kernel refits. Compare held-out error, not a likelihood-ratio test.
    """
    models = tuple(models)
    if not models or any(m not in MODELS for m in models):
        raise ValueError(f"models must be selected from {MODELS}")
    if ridge <= 0 or int(n_folds) < 2:
        raise ValueError("Use positive ridge and at least two folds")
    events, y = prepared["events"].reset_index(drop=True), prepared["response_velocity"]
    conditions = _condition_order(events)
    assignment, n_folds = _fold_assignment(events, n_folds, seed, cv_unit)
    prediction = {m: np.full_like(y, np.nan) for m in models}
    null_prediction = np.full_like(y, np.nan)
    fold_fits, fold_rows = [], []
    def fit_fold(fold):
        train, test = assignment != fold, assignment == fold
        fits = _fit_models(events.loc[train].reset_index(drop=True), y[train], conditions, ridge, models)
        heldout = {m: _predict(fits[m], events.loc[test].reset_index(drop=True)) for m in models}
        return fold, fits, heldout
    if int(n_jobs) < 1:
        raise ValueError("n_jobs must be a positive integer")
    if int(n_jobs) == 1:
        iterator = map(fit_fold, range(n_folds))
    else:
        # Isolate native BLAS runtimes. Concurrent thread-based solves can
        # stall on this Windows BLAS build even when small smoke tests pass.
        # Joblib memmaps the large NumPy response array instead of copying it.
        from joblib import Parallel, delayed, parallel_config
        with parallel_config(backend="loky", inner_max_num_threads=2):
            iterator = iter(Parallel(n_jobs=min(int(n_jobs), n_folds),
                                     return_as="generator_unordered")(
                delayed(fit_fold)(fold) for fold in range(n_folds)))
    completed_folds = {}
    for fold, fits, heldout in iterator:
        train, test = assignment != fold, assignment == fold
        for m in models:
            prediction[m][test] = heldout[m]
        for c in conditions:
            selected_train = train & (events.condition == c).to_numpy()
            selected_test = test & (events.condition == c).to_numpy()
            null_prediction[selected_test] = np.nanmean(y[selected_train], axis=0)
        completed_folds[fold] = fits
        cluster_column = {"trial": "group", "session": "session_id", "day": "date"}[cv_unit]
        fold_rows.append({"fold": fold+1, "training_trials": events.loc[train, "group"].nunique(),
                          "test_trials": events.loc[test, "group"].nunique(), "training_inputs": int(train.sum()),
                          "test_inputs": int(test.sum()), "cv_unit": cv_unit,
                          "training_groups": events.loc[train, cluster_column].nunique(),
                          "test_groups": events.loc[test, cluster_column].nunique()})
        if verbose:
            print(f"Kernel CV folds finished: {len(completed_folds)}/{n_folds} (fold {fold+1})", flush=True)
    fold_fits = [completed_folds[fold] for fold in range(n_folds)]
    scores, trial_scores = [], []
    valid = np.isfinite(y) & np.isfinite(null_prediction)
    for m in models:
        residual = np.where(valid, y-prediction[m], 0.)
        null_residual = np.where(valid, y-null_prediction, 0.)
        for group, index in events.groupby("group", sort=False).indices.items():
            ss = float(np.sum(residual[index]**2))
            ss_null = float(np.sum(null_residual[index]**2))
            count = int(valid[index].sum())
            trial_scores.append({"model": m, "group": group, "session_id": events.iloc[index[0]].session_id,
                                 "trial": int(events.iloc[index[0]].trial), "condition": events.iloc[index[0]].condition,
                                 "fold": int(assignment[index[0]])+1, "n": count, "sse": ss, "null_sse": ss_null,
                                 "rmse_deg_per_s": np.sqrt(ss/count) if count else np.nan})
        sse, null_sse, count = float(np.sum(residual**2)), float(np.sum(null_residual**2)), int(valid.sum())
        scores.append({"model": m, "n_components": count, "n_inputs": len(events),
                       "n_trials": events.group.nunique(), "rmse_deg_per_s": np.sqrt(sse/count),
                       "predictive_r2_vs_training_mean": 1-sse/null_sse if null_sse > 0 else np.nan,
                       "sse": sse, "null_sse": null_sse})
    summary = pd.DataFrame(scores)
    baseline = float(summary.loc[summary.model == models[0], "sse"].iloc[0])
    summary["sse_improvement_percent_vs_first"] = 100*(baseline-summary.sse)/baseline
    full_fit = _fit_models(events, y, conditions, ridge, models)
    output = {"prepared": prepared, "config": {"n_folds": n_folds, "seed": seed, "ridge": ridge, "models": models, "cv_unit": cv_unit, "n_jobs": int(n_jobs)},
              "summary": summary, "trial_scores": pd.DataFrame(trial_scores), "fold_summary": pd.DataFrame(fold_rows).sort_values("fold").reset_index(drop=True),
              "fold_assignment": assignment+1, "predictions": prediction, "null_predictions": null_prediction,
              "fold_fits": fold_fits, "full_fit": full_fit, "conditions": conditions}
    output["kernel_table"] = kernel_table(output)
    output["parameter_table"] = parameter_table(output)
    return output


def _curve(fit, condition, axis, role, proximity):
    parent = fit["parent"] if fit["model"] == "proximity_gain" else fit
    names = parent["names"]
    curve = parent["coef"][names.index(f"motion|{role}|{condition}|{axis}")].copy()
    delta = float(proximity)-fit["centers"][condition][role]
    if fit["model"] == "proximity_shape":
        curve += delta*parent["coef"][names.index(f"modulation|{role}|{condition}|{axis}")]
    elif fit["model"] == "proximity_gain":
        curve *= 1+fit["gain_slope"][0 if role == "reference" else 1]*delta
    return curve


def kernel_table(result, *, quantiles=(0.1, 0.9)):
    events = result["prepared"]["events"]
    rows = []
    for model, fit in result["full_fit"].items():
        for c in result["conditions"]:
            part = events[events.condition == c]
            for role in ("reference", "alternative"):
                if role == "alternative" and not np.any(part.n_targets == 2):
                    continue
                for label, q in zip(("low_proximity", "high_proximity"), quantiles):
                    p = float(part[f"p_{role}"].quantile(q))
                    for axis in ("x", "y"):
                        curve = _curve(fit, c, axis, role, p)
                        for lag, height in zip(result["prepared"]["lag_sec"], curve):
                            rows.append({"model": model, "condition": c, "axis": axis, "role": role,
                                         "proximity_level": label, "proximity": p, "lag_sec": lag,
                                         "kernel_per_sec": height})
    return pd.DataFrame(rows)


def parameter_table(result):
    table = result.get("kernel_table")
    if table is None:
        table = kernel_table(result)
    rows = []
    widths = np.diff(result["prepared"]["lag_edges"])
    keys = ["model", "condition", "axis", "role", "proximity_level"]
    for key, group in table.groupby(keys, sort=False):
        group = group.sort_values("lag_sec")
        curve, lags = group.kernel_per_sec.to_numpy(), group.lag_sec.to_numpy()
        positive = np.maximum(curve, 0)*widths
        centroid = float(positive@lags/positive.sum()) if positive.sum() > 1e-9 else np.nan
        rows.append(dict(zip(keys, key), proximity=float(group.proximity.iloc[0]),
                         displacement_gain=float(curve@widths),
                         positive_response_centroid_ms=1000*centroid,
                         peak_lag_ms=1000*lags[np.argmax(curve)],
                         negative_area=float(np.minimum(curve, 0)@widths)))
    return pd.DataFrame(rows)


def bootstrap_kernels(result, *, model="proximity_shape", n_bootstrap=12, seed=2027, verbose=True,
                      resample_unit="trial"):
    """Whole-trial cluster bootstrap; proximity evaluation points stay fixed.

    Resample trials within conditions, or entire sessions/days jointly across
    all their conditions. Absent conditions in a cluster draw are not estimated.
    These intervals describe sampling
    uncertainty of the fitted conditional model, not causal identification.
    """
    if model not in result["full_fit"] or n_bootstrap < 2:
        raise ValueError("Choose a fitted model and n_bootstrap >= 2")
    if resample_unit not in {"trial", "session", "day"}:
        raise ValueError("resample_unit must be trial, session, or day")
    prepared, rng = result["prepared"], np.random.default_rng(seed)
    events, response = prepared["events"], prepared["response_velocity"]
    targets = result["kernel_table"].query("model == @model").copy()
    contexts = targets[["condition", "axis", "role", "proximity_level", "proximity"]].drop_duplicates()
    draws = []
    cluster_column = {"trial": "group", "session": "session_id", "day": "date"}[resample_unit]
    if cluster_column not in events or events[cluster_column].astype(str).eq("").any():
        raise ValueError(f"Nonempty {cluster_column} metadata is required")
    cluster_indices = events.groupby(cluster_column, sort=False).indices
    coverage = []
    for b in range(int(n_bootstrap)):
        indices = []
        strata = (result["conditions"] if resample_unit == "trial" else [None])
        for c in strata:
            groups = (events.loc[events.condition == c, cluster_column].unique()
                      if c is not None else events[cluster_column].unique())
            for group in rng.choice(groups, len(groups), replace=True):
                indices.extend(cluster_indices[group])
        indices = np.asarray(indices, int)
        sampled_events = events.iloc[indices].reset_index(drop=True)
        sampled_conditions = _condition_order(sampled_events)
        fit = _fit_models(sampled_events, response[indices],
                          sampled_conditions, result["config"]["ridge"], (model,))[model]
        coverage.extend({"bootstrap": b+1, "condition": c, "estimated": c in sampled_conditions}
                        for c in result["conditions"])
        for row in contexts.itertuples(index=False):
            if row.condition not in sampled_conditions:
                continue
            curve = _curve(fit, row.condition, row.axis, row.role, row.proximity)
            positive = np.maximum(curve, 0)*np.diff(prepared["lag_edges"])
            centroid = (positive@prepared["lag_sec"])/positive.sum() if positive.sum() > 1e-9 else np.nan
            for lag, height in zip(prepared["lag_sec"], curve):
                draws.append({"bootstrap": b+1, "condition": row.condition, "axis": row.axis,
                              "role": row.role, "proximity_level": row.proximity_level,
                              "lag_sec": lag, "kernel_per_sec": height,
                              "displacement_gain": curve@np.diff(prepared["lag_edges"]),
                              "positive_response_centroid_ms": 1000*centroid})
        if verbose:
            print(f"Kernel {resample_unit} bootstraps finished: {b+1}/{n_bootstrap}", flush=True)
    draws = pd.DataFrame(draws)
    keys = ["condition", "axis", "role", "proximity_level", "lag_sec"]
    intervals = draws.groupby(keys).kernel_per_sec.quantile([.025, .975]).unstack().reset_index()
    intervals = intervals.rename(columns={.025: "lower", .975: "upper"})
    return {"model": model, "draws": draws, "intervals": intervals, "n_bootstrap": int(n_bootstrap),
            "resample_unit": resample_unit, "condition_coverage": pd.DataFrame(coverage)}


def proximity_contrasts(result, *, model="proximity_shape", bootstrap=None):
    """High-minus-low contrasts, pairing proximity levels within bootstrap.

    Percentile intervals are conditional-model sampling summaries, not
    simultaneous significance tests or correction for spatial confounding.
    """
    parameters = ("displacement_gain", "positive_response_centroid_ms")
    keys = ["condition", "axis", "role"]
    table = result["parameter_table"]
    table = table.loc[table.model == model]
    rows = []
    for key, group in table.groupby(keys, sort=False):
        point = group.set_index("proximity_level")
        for parameter in parameters:
            difference = point.loc["high_proximity", parameter]-point.loc["low_proximity", parameter]
            rows.append({**dict(zip(keys, key)), "model": model, "parameter": parameter,
                         "high_minus_low": difference, "lower": np.nan, "upper": np.nan})
    output = pd.DataFrame(rows)
    if bootstrap is not None:
        if bootstrap["model"] != model:
            raise ValueError("Bootstrap model must match contrast model")
        draws = bootstrap["draws"].drop_duplicates(["bootstrap"]+keys+["proximity_level"])
        for i, row in output.iterrows():
            selected = draws
            for key in keys:
                selected = selected.loc[selected[key] == row[key]]
            wide = selected.pivot(index="bootstrap", columns="proximity_level", values=row.parameter)
            contrast = wide["high_proximity"]-wide["low_proximity"]
            output.loc[i, ["lower", "upper"]] = contrast.quantile([.025, .975]).to_numpy()
    return output


def ccg_table(prepared, *, proximity_quantiles=(1/3, 2/3)):
    """Descriptive normalized correlation and cov/var on identical windows.

    This is an event-aligned CCG, not a byte-for-byte copy of MATLAB chunkwise
    xcorr. Gain and covariance are calculated before pooling conditions.
    """
    e, y, rows = prepared["events"], prepared["response_velocity"], []
    for c in _condition_order(e):
        base = (e.condition == c).to_numpy()
        for role in ("reference", "alternative"):
            if role == "alternative" and not np.any(e.loc[base, "n_targets"] == 2):
                continue
            p = e[f"p_{role}"].to_numpy(float)
            lo, hi = np.quantile(p[base], proximity_quantiles)
            for level, selected in (("low_proximity", base & (p <= lo)), ("high_proximity", base & (p >= hi))):
                for ai, axis in enumerate(("x", "y")):
                    u = e[f"u_{role}_{axis}"].to_numpy(float)
                    for ell, lag in enumerate(prepared["lag_sec"]):
                        good = selected & np.isfinite(y[:, ell, ai])
                        n = int(good.sum())
                        correlation = kernel = np.nan
                        if n > 3:
                            x, z = u[good], y[good, ell, ai]
                            vx, vy = np.var(x), np.var(z)
                            covariance = np.mean((x-x.mean())*(z-z.mean()))
                            kernel = covariance/vx if vx > 0 else np.nan
                            correlation = covariance/np.sqrt(vx*vy) if vx*vy > 0 else np.nan
                        rows.append({"condition": c, "role": role, "axis": axis,
                                     "proximity_level": level, "lag_sec": lag, "n_inputs": n,
                                     "normalized_correlation": correlation, "kernel_per_sec": kernel})
    return pd.DataFrame(rows)


def plot_ccg_comparison(prepared, *, axis="x", role="reference"):
    import matplotlib.pyplot as plt
    table = ccg_table(prepared)
    conditions = _condition_order(prepared["events"])
    fig, axes = plt.subplots(len(conditions), 2, squeeze=False, figsize=(11, 2.6*len(conditions)), layout="constrained")
    for row, c in enumerate(conditions):
        for col, (value, label) in enumerate((("normalized_correlation", "Correlation"), ("kernel_per_sec", "Response kernel (1/s)"))):
            ax = axes[row, col]
            for level, color in (("low_proximity", "#35618f"), ("high_proximity", "#d17b20")):
                part = table[(table.condition == c) & (table.axis == axis) & (table.role == role) & (table.proximity_level == level)]
                ax.plot(part.lag_sec*1000, part[value], color=color, label=level.replace("_", " "))
            ax.axhline(0, color=".6", lw=.7)
            ax.set(title=c, xlabel="Delay after target step (ms)", ylabel=label)
    axes[0, 0].legend(frameon=False)
    fig.suptitle(f"Descriptive event-aligned CCG: {role}, {axis}; geometry is not matched")
    return fig


def plot_kernel_comparison(result, *, model="proximity_shape", axis="x", bootstrap=None):
    import matplotlib.pyplot as plt
    table = result["kernel_table"]
    conditions = result["conditions"]
    fig, axes = plt.subplots(len(conditions), 2, squeeze=False, figsize=(11, 2.7*len(conditions)), layout="constrained")
    for row, c in enumerate(conditions):
        for col, role in enumerate(("reference", "alternative")):
            ax = axes[row, col]
            for level, color in (("low_proximity", "#35618f"), ("high_proximity", "#d17b20")):
                part = table[(table.model == model) & (table.condition == c) & (table.axis == axis) & (table.role == role) & (table.proximity_level == level)]
                ax.plot(part.lag_sec*1000, part.kernel_per_sec, color=color, label=level.replace("_", " "))
                if bootstrap is not None and bootstrap["model"] == model:
                    ci = bootstrap["intervals"]
                    ci = ci[(ci.condition == c) & (ci.axis == axis) & (ci.role == role) & (ci.proximity_level == level)].sort_values("lag_sec")
                    ax.fill_between(ci.lag_sec*1000, ci.lower, ci.upper, color=color, alpha=.18)
            ax.axhline(0, color=".6", lw=.7)
            ax.set(title=f"{c}\n{role}", xlabel="Delay after target step (ms)", ylabel="Conditional response (1/s)")
    axes[0, 0].legend(frameon=False)
    fig.suptitle(f"{model}: {axis}; full-data fit, uncertainty from trial resampling when supplied")
    return fig


def plot_fit_comparison(result):
    import matplotlib.pyplot as plt
    table = result["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    labels = table.model.str.replace("proximity_", "", regex=False)
    axes[0].bar(labels, table.rmse_deg_per_s, color="#527a94")
    axes[0].set(ylabel="Held-out future-bin velocity RMSE (deg/s)", title="Whole-trial cross-validation")
    axes[1].bar(labels, table.sse_improvement_percent_vs_first, color="#aa773d")
    axes[1].axhline(0, color="k", lw=.8)
    axes[1].set(ylabel="Held-out SSE improvement vs first model (%)", title="Positive favors added proximity terms")
    return fig


def plot_trial_responses(result, trial_no, *, session_id=None,
                         model="proximity_shape", lag_range=(0.2, 0.35)):
    """Held-out future-bin velocity, not a predicted eye-position trace.

    Each point averages the selected lag bins after one target step. Adjacent
    outputs overlap in time and are not independent observations.
    """
    import matplotlib.pyplot as plt
    events, prepared = result["prepared"]["events"], result["prepared"]
    selected = events.trial == int(trial_no)
    possible = events.loc[selected, "session_id"].unique()
    if session_id is None:
        if len(possible) != 1:
            raise ValueError("Specify session_id when trial number occurs in multiple sessions (or is absent)")
        session_id = possible[0]
    selected &= events.session_id == session_id
    rows = np.flatnonzero(selected.to_numpy())
    if not len(rows):
        raise ValueError("No retained inputs for the selected session/trial")
    lag = prepared["lag_sec"]
    bins = (lag >= lag_range[0]) & (lag <= lag_range[1])
    if not np.any(bins):
        raise ValueError("lag_range must contain at least one fitted lag-bin center")
    observed = prepared["response_velocity"][rows][:, bins]
    predicted = result["predictions"][model][rows][:, bins]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        measured = np.nanmean(observed, axis=1)
        predicted = np.nanmean(np.where(np.isfinite(observed), predicted, np.nan), axis=1)
    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True, layout="constrained")
    times = events.iloc[rows].input_time.to_numpy(float)
    for ai, ax in enumerate(axes[:2]):
        ax.plot(times, measured[:, ai], color="#278f61", lw=1, label="measured future-bin response")
        ax.plot(times, predicted[:, ai], "--", color="#794f98", lw=1.3, label=f"held-out {model}")
        ax.set(ylabel=f"{('x', 'y')[ai]} velocity (deg/s)")
        ax.axhline(0, color=".7", lw=.6)
    axes[0].legend(frameon=False, fontsize=8)
    axes[2].plot(times, events.iloc[rows].p_reference, color="#b57628", label="pre-step reference proximity")
    axes[2].set(xlabel="Target input time (s relative to trial start)", ylabel="Proximity")
    axes[2].legend(frameon=False, fontsize=8)
    fig.suptitle(f"{session_id}, trial {trial_no}; {lag_range[0]*1000:g}–{lag_range[1]*1000:g} ms response\n"
                 "Conditional future velocity, not full gaze-trajectory reconstruction")
    return fig


def plot_parameter_summary(result, *, model="proximity_shape", axis="x", bootstrap=None):
    import matplotlib.pyplot as plt
    table = result["parameter_table"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    contexts = (("reference", "displacement_gain", "Reference displacement gain (deg/deg)"),
                ("reference", "positive_response_centroid_ms", "Reference positive-response centroid (ms)"),
                ("alternative", "displacement_gain", "Alternative influence (deg/deg)"))
    for ax, (role, parameter, title) in zip(axes, contexts):
        for level, color, shift in (("low_proximity", "#35618f", -.08), ("high_proximity", "#d17b20", .08)):
            part = table[(table.model == model) & (table.axis == axis) & (table.role == role) & (table.proximity_level == level)].set_index("condition").reindex(result["conditions"])
            x = np.arange(len(part))+shift
            ax.plot(x, part[parameter], "o", color=color, label=level.replace("_", " "))
            if bootstrap is not None and bootstrap["model"] == model:
                draws = bootstrap["draws"]
                draws = draws[(draws.axis == axis) & (draws.role == role) & (draws.proximity_level == level)]
                draws = draws.drop_duplicates(["bootstrap", "condition"])
                ci = draws.groupby("condition")[parameter].quantile([.025, .975]).unstack().reindex(result["conditions"])
                if not ci.empty:
                    ax.vlines(x, ci[.025], ci[.975], color=color)
        ax.set(title=title, xticks=np.arange(len(result["conditions"])), xticklabels=result["conditions"])
        ax.tick_params(axis="x", rotation=35)
        ax.axhline(0, color=".6", lw=.7)
    axes[0].legend(frameon=False)
    fig.suptitle(f"{model}, {axis}; centroid is NOT pure sensory latency")
    return fig


def plot_proximity_support(prepared):
    import matplotlib.pyplot as plt
    e = prepared["events"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    for c in _condition_order(e):
        part = e[e.condition == c]
        axes[0].hist(part.p_reference, bins=20, histtype="step", density=True, label=c)
    axes[0].set(xlabel="Pre-step reference proximity", ylabel="Density", title="Proximity support")
    axes[0].legend(fontsize=7, frameon=False)
    axes[1].scatter(e.p_reference, np.hypot(e.error_reference_x, e.error_reference_y), s=2, alpha=.12)
    axes[1].set(xlabel="Pre-step reference proximity", ylabel="Pre-step gaze error (deg)", title="Geometric confounding")
    a = prepared["input_autocorrelation"]
    means = a.groupby(["axis", "lag_steps"]).correlation.mean()
    for axis in ("x", "y"):
        part = means.loc[axis]
        axes[2].plot(part.index, part, "o-", label=axis)
    axes[2].axhline(0, color=".6", lw=.7)
    axes[2].set(xlabel="Input lag (target steps)", ylabel="Mean within-trial correlation", title="Interior motion audit")
    axes[2].legend(frameon=False)
    return fig


def save_systemid(result, path, *, saccade_result=None, bootstrap=None, prefix="systemId"):
    """Save fitted response arrays/metadata and CSV summaries, not raw eye files."""
    import joblib
    root = Path(path)
    root.mkdir(parents=True, exist_ok=True)
    destination = root/f"{prefix}.joblib"
    joblib.dump({"response_fit": result, "saccade_fit": saccade_result, "bootstrap": bootstrap}, destination, compress=3)
    for key in ("summary", "trial_scores", "fold_summary", "kernel_table", "parameter_table"):
        result[key].to_csv(root/f"{prefix}_{key}.csv", index=False)
    if saccade_result is not None:
        for key in ("fold_metrics", "trial_metrics", "parameters", "convergence"):
            saccade_result[key].to_csv(root/f"{prefix}_saccade_{key}.csv", index=False)
    if bootstrap is not None:
        proximity_contrasts(result, model=bootstrap["model"], bootstrap=bootstrap).to_csv(
            root/f"{prefix}_proximity_contrasts.csv", index=False)
    return {"fit": destination, "directory": root}
