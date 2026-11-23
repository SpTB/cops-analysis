"""Event-and-exposure analyses for reward-proximity system identification.

Detection defaults to REMoDNaV on original native eye samples. Its offline
filtering is used only for classification; response endpoints remain raw.
The historical backward-difference detector is available as detector='legacy'.
Neither backend interpolates across gaze loss or assigns targets from endpoints.
By default, two-target reference/alternative roles use confident held-out SM3
filtered probabilities strictly before the prediction time. Single-target
trials always use their sole target. The historical ``near``/``far`` column
names are retained as storage aliases for reference/alternative, respectively;
they need not be geometrically near/far. Explicit model-free selection instead
uses distance to pre-event gaze. No mode selects a target from the endpoint.
Earlier CSV timestamps are not proof of raw-data causality: existing SM3 fits
can have zero-phase filtering/interpolation/step-summary lookahead upstream.

The simple initiation model is a piecewise-constant point-process model. Its
likelihood includes all usable intersaccade exposure, rather than balancing or
subsampling no-saccade bins. Endpoint marks are modeled separately, conditional
on detection. These are effective behavioral models, not sensory-latency fits.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def _detect_saccades_legacy(time, gaze, valid=None, *, speed_threshold=10.0,
                    min_amplitude=1.0, min_duration=0.008,
                    max_sample_gap=0.02):
    """Detect sustained raw-speed excursions, retaining original sample times.

    A speed is associated with its backward sample interval. Onset is the start
    of the first above-threshold interval, not its endpoint. Runs touching a
    missing segment or recording boundary are censored and excluded. Raw-speed
    detection can fragment noisy records; thresholds need session-specific QA.
    """
    time = np.asarray(time, dtype=float)
    gaze = np.asarray(gaze, dtype=float)
    if gaze.shape != (len(time), 2):
        raise ValueError("gaze must have shape (len(time), 2)")
    if len(time) > 1 and np.any(np.diff(time) <= 0):
        raise ValueError("Native eye time must be strictly increasing")
    finite = np.all(np.isfinite(gaze), axis=1) & np.isfinite(time)
    if valid is not None:
        finite &= np.asarray(valid, dtype=bool)
    dt = np.diff(time)
    support = finite[1:] & finite[:-1] & (dt <= max_sample_gap)
    speed = np.full(len(time), np.nan)
    speed[1:] = np.divide(np.linalg.norm(np.diff(gaze, axis=0), axis=1),
                          dt, out=np.full_like(dt, np.nan), where=support)
    high = np.isfinite(speed) & (speed >= speed_threshold)
    edges = np.diff(np.r_[False, high, False].astype(int))
    rows = []
    for first, stop in zip(np.flatnonzero(edges == 1),
                           np.flatnonzero(edges == -1)):
        onset, end = first - 1, stop - 1
        if onset < 1 or end >= len(time) - 1:
            continue
        # A missing sample next to a run leaves its onset/offset uncertain.
        if not np.isfinite(speed[onset]) or not np.isfinite(speed[end + 1]):
            continue
        duration = time[end] - time[onset]
        displacement = gaze[end] - gaze[onset]
        amplitude = float(np.linalg.norm(displacement))
        if duration >= min_duration and amplitude >= min_amplitude:
            rows.append({"onset_index": onset, "end_index": end,
                         "onset": time[onset], "end": time[end],
                         "duration": duration, "amplitude": amplitude,
                         "dx": displacement[0], "dy": displacement[1],
                         "peak_speed": float(np.nanmax(speed[first:stop]))})
    columns = ["onset_index", "end_index", "onset", "end", "duration",
               "amplitude", "dx", "dy", "peak_speed"]
    return pd.DataFrame(rows, columns=columns)


def detect_saccades(time, gaze, valid=None, *, detector="remodnav", remodnav_settings=None,
                    legacy_settings=None, speed_threshold=10.0, min_amplitude=1.0,
                    min_duration=.008, max_sample_gap=.02):
    """Shared native REMoDNaV default; manual thresholds apply only to legacy.

    Returned endpoint samples and displacement/amplitude are RAW native values.
    ``legacy_settings`` overrides old threshold keywords only in legacy mode.
    REMoDNaV has no imposed 1-degree floor and uses its own 10-ms minimum event
    duration; change its parameters explicitly through ``remodnav_settings``.
    """
    from cops_saccades import canonical_detector,detect_remodnav,detector_config
    backend=canonical_detector(detector)
    if backend=="remodnav":
        return detect_remodnav(time,gaze,valid,settings=remodnav_settings,
                               max_sample_gap=max_sample_gap)["events"]
    options=dict(speed_threshold=speed_threshold,min_amplitude=min_amplitude,
                 min_duration=min_duration,max_sample_gap=max_sample_gap)
    options.update(legacy_settings or {})
    result=_detect_saccades_legacy(time,gaze,valid,**options)
    result.attrs.update(detector="legacy",detector_config=detector_config("legacy",legacy_settings=options))
    return result


def _trial_features(trial, query, motion_windows, last_saccade_end, *,
                    reference_source="auto", hard_threshold=0.9,
                    selection_audit=None):
    """Only information strictly preceding query is allowed here."""
    from systemid_states import select_pre_reference
    time = np.asarray(trial["time"], float)
    gaze = np.asarray(trial["gaze"], float)
    valid = np.asarray(trial.get("valid", np.ones(len(time), bool)), bool)
    eye_i = np.searchsorted(time, query, side="left") - 1
    step_time = np.asarray(trial["step_time"], float)
    target = np.asarray(trial["targets"], float)
    step_i = np.searchsorted(step_time, query, side="left") - 1
    if eye_i < 0 or step_i < 0 or not valid[eye_i]:
        return None
    g = gaze[eye_i]
    if not np.all(np.isfinite(g)):
        return None
    positions = target[step_i]
    available = np.all(np.isfinite(positions), axis=1)
    if not np.any(available):
        return None
    identity, selection_reason = select_pre_reference(
        trial, query, available=positions, gaze=g,
        reference_source=reference_source, hard_threshold=hard_threshold,
    )
    if selection_audit is not None:
        selection_audit[selection_reason] = selection_audit.get(selection_reason, 0) + 1
    if identity is None:
        return None
    identities = np.r_[identity, np.flatnonzero(available &
                                               (np.arange(len(available)) != identity))]
    center = np.asarray(trial["reward_center"], float)
    sigma = float(trial.get("reward_sigma", 3.5))
    if not np.all(np.isfinite(center)) or not np.isfinite(sigma) or sigma <= 0:
        return None
    delta_reward = center - g
    coh = float(trial.get("coherence", np.nan))
    bg = float(trial.get("bg", np.nan))
    f = {"coherence": coh if np.isfinite(coh) else 0.0,
         "bg": bg if np.isfinite(bg) else 0.0,
         "n_targets": int(trial.get("n_targets", int(available.sum()))),
         "elapsed": float(query-time[0]),
         "since_saccade": min(max(query-last_saccade_end, 0.0), 5.0),
         "gaze_x": g[0], "gaze_y": g[1],
         "gaze_x2": g[0]**2, "gaze_y2": g[1]**2,
         "gaze_xy": g[0]*g[1],
         "reward_dx": delta_reward[0], "reward_dy": delta_reward[1],
         "has_alternative": float(len(identities) == 2)}
    f.update(reference_source=reference_source,
             reference_identity=int(identity) + 1,
             alternative_identity=int(identities[1]) + 1 if len(identities) == 2 else 0)
    rewards = np.asarray(trial.get("reward_times", []), float)
    rewards = rewards[np.isfinite(rewards) & (rewards < query)]
    f["since_reward"] = min(query-rewards[-1], 10.0) if len(rewards) else 10.0
    for role_i, role in enumerate(("near", "far")):
        present = role_i < len(identities)
        identity = identities[role_i] if present else 0
        p = positions[identity] if present else g
        error = p-g
        distance = float(np.linalg.norm(error))
        reward_distance = float(np.linalg.norm(p-center)) if present else np.nan
        prox = np.exp(-0.5*(reward_distance/sigma)**2) if present else 0.0
        f.update({f"{role}_error_x": error[0], f"{role}_error_y": error[1],
                  f"{role}_error": distance, f"{role}_error2": distance**2,
                  f"{role}_target_x": p[0], f"{role}_target_y": p[1],
                  f"{role}_proximity": prox,
                  f"{role}_proximity_error": prox*distance,
                  f"{role}_proximity_error_x": prox*error[0],
                  f"{role}_proximity_error_y": prox*error[1]})
        for window_i, (lo, hi) in enumerate(motion_windows):
            # Step displacement becomes available only after its display onset.
            ix = np.flatnonzero((step_time > query-hi) &
                                (step_time <= query-lo) & (step_time < query))
            ix = ix[ix > 0]
            if present and len(ix):
                differences = target[ix, identity]-target[ix-1, identity]
                ok = np.all(np.isfinite(differences), axis=1)
                d = differences[ok].sum(axis=0)/(hi-lo)
            else:
                d = np.zeros(2)
            for axis, component in zip(("x", "y"), d):
                f[f"{role}_motion{window_i}_{axis}"] = component
                f[f"{role}_proximity_motion{window_i}_{axis}"] = prox*component
    f["separation"] = (float(np.linalg.norm(positions[identities[0]]-
                                             positions[identities[1]]))
                       if len(identities) == 2 else 0.0)
    return f


def build_saccade_tables(dataset, *, bin_width=0.05, speed_threshold=10.0,
                         min_amplitude=1.0, min_duration=0.008,
                         max_sample_gap=0.02,
                         motion_windows=((0.0, 0.1), (0.1, 0.2),
                                         (0.2, 0.35), (0.35, 0.5)),
                         reference_source="auto", hard_threshold=0.9,
                         detector="remodnav",remodnav_settings=None,legacy_settings=None):
    """Build all valid at-risk exposure and endpoint marks from raw trials.

    ``dataset`` is either a list of trial dictionaries or ``{'trials': [...]}``.
    Risk bins are split at saccade onset/offset and missing-data edges. Exposure
    while a detected saccade is in progress is excluded, never the preceding
    initiation event. No target choice is inferred from the endpoint. ``auto``
    requires SM3 states for two-target trials and never falls back to distance.
    Unconfident/nontracking contexts have no conditional prediction and are
    excluded with counts in ``selection_audit``. Once a reference is selected,
    subsequent target switches/loss do not censor a saccade endpoint.
    """
    from systemid_states import resolve_reference_source
    from cops_saccades import canonical_detector,detector_config,detector_signature
    backend=canonical_detector(detector)
    manual=dict(speed_threshold=speed_threshold,min_amplitude=min_amplitude,
                min_duration=min_duration,max_sample_gap=max_sample_gap)
    manual.update(legacy_settings or {})
    if backend=="legacy":
        speed_threshold,min_amplitude,min_duration,max_sample_gap=(manual[k] for k in
            ("speed_threshold","min_amplitude","min_duration","max_sample_gap"))
    config=detector_config(backend,remodnav_settings,manual)
    signature=detector_signature(backend,remodnav_settings,manual)
    trials = dataset["trials"] if isinstance(dataset, dict) else dataset
    if bin_width <= 0 or any(lo < 0 or hi <= lo for lo, hi in motion_windows):
        raise ValueError("Use positive bins and increasing nonnegative lag windows")
    if not 0.5 <= float(hard_threshold) < 1:
        raise ValueError("hard_threshold must be at least .5 and below 1")
    risk, events, detection, trial_counts, audit = [], [], [], [], []
    for trial in trials:
        source = resolve_reference_source(trial, reference_source)
        if source == "pre_filtered":
            if "state_time" not in trial or "state_probabilities" not in trial:
                raise ValueError(
                    "Two-target saccade analysis requires attached held-out SM3 "
                    "filtered states; attach states or explicitly choose model-free"
                )
            state_time = np.asarray(trial.get("state_time", []), float)
            state_probability = np.asarray(trial.get("state_probabilities", []), float)
            if state_probability.shape != (len(state_time), 3):
                raise ValueError(
                    "Two-target saccade analysis requires aligned held-out SM3 "
                    "filtered states; attach states or explicitly choose model-free"
                )
            state_age = float(trial.get("state_max_age_sec", .036))
            if not np.isfinite(state_age) or state_age <= 0:
                raise ValueError("state_max_age_sec must be finite and positive")
        else:
            state_time = np.empty(0)
            state_age = np.nan
        endpoint_audit, risk_audit = {}, {}
        time = np.asarray(trial["time"], float)
        gaze = np.asarray(trial["gaze"], float)
        valid = np.array(trial.get("valid", np.ones(len(time), bool)), dtype=bool, copy=True)
        valid &= np.all(np.isfinite(gaze), axis=1) & np.isfinite(time)
        if len(time) < 3:
            continue
        found = detect_saccades(time, gaze, valid,
                                detector=backend,remodnav_settings=remodnav_settings,legacy_settings=manual,
                                speed_threshold=speed_threshold,
                                min_amplitude=min_amplitude,
                                min_duration=min_duration,
                                max_sample_gap=max_sample_gap)
        if backend=="remodnav":
            # No initiation exposure where the native classifier had no usable
            # segment/context; losing an event must not create false no-events.
            valid &= found.attrs["valid_mask"]
            # pandas compares attrs during concat; per-trial ndarray masks
            # cannot be compared as scalar metadata and are already consumed.
            found.attrs.pop("valid_mask",None)
        sid, no = str(trial.get("session_id", "session")), int(trial["trial"])
        uid = f"{sid}::{no}"
        task_metadata = {key: str(trial.get(key, "") or "") for key in
                         ("dataset", "condition_dataset", "source_folder", "source_session_id", "date")}
        found.insert(0, "trial_uid", uid)
        for key, value in task_metadata.items():
            found[key] = value
        detection.append(found)
        starts = found["onset"].to_numpy(float)
        ends = found["end"].to_numpy(float)
        meta = {"session_id": sid, "trial": no, "trial_uid": uid, **task_metadata}
        for event in found.itertuples(index=False):
            completed = ends[ends < event.onset]
            last = completed[-1] if len(completed) else time[0]
            features = _trial_features(
                trial, event.onset, motion_windows, last,
                reference_source=source, hard_threshold=hard_threshold,
                selection_audit=endpoint_audit,
            )
            if features is not None:
                events.append({**meta, "time": event.onset, "end": event.end,
                               "duration": event.duration,
                               "amplitude": event.amplitude,
                               "dx": event.dx, "dy": event.dy, **features})
        # Include native gap edges, so usable portions are not lost to a bin
        # straddling a gap. No gaze values are synthesized across those gaps.
        bad_edge = (~valid[:-1]) | (~valid[1:]) | (np.diff(time) > max_sample_gap)
        # Split exposure when a new filtered state becomes available. The
        # nextafter boundary permits that strictly earlier timestamp without
        # treating a simultaneous-onset state as pre-saccadic evidence.
        state_edges = np.nextafter(state_time[(state_time > time[0]) &
                                              (state_time < time[-1])], np.inf)
        # A risk interval cannot carry a confident state past its allowed age.
        # Only expiries before a subsequent update (or the last expiry) matter;
        # omitting superseded expiries avoids needlessly doubling table size.
        expires_before_update = (np.r_[np.diff(state_time) > state_age, True]
                                 if len(state_time) else np.empty(0, bool))
        expiry = state_time[expires_before_update] + state_age
        expiry_edges = np.nextafter(expiry[(expiry > time[0]) &
                                           (expiry < time[-1])], np.inf)
        edges = np.unique(np.r_[np.arange(time[0], time[-1], bin_width), time[-1],
                                starts, ends, time[:-1][bad_edge], time[1:][bad_edge],
                                state_edges, expiry_edges])
        trial_risk_count = 0
        for a, b in zip(edges[:-1], edges[1:]):
            if b-a < 1e-8:
                continue
            mid = (a+b)*0.5
            if np.any((starts < mid) & (ends > mid)):
                continue
            lo = max(np.searchsorted(time, a, side="right")-1, 0)
            hi = min(np.searchsorted(time, b, side="left"), len(time)-1)
            if not np.all(valid[lo:hi+1]) or np.any(np.diff(time[lo:hi+1]) > max_sample_gap):
                continue
            completed = ends[ends <= a]
            last = completed[-1] if len(completed) else time[0]
            features = _trial_features(
                trial, a, motion_windows, last, reference_source=source,
                hard_threshold=hard_threshold, selection_audit=risk_audit,
            )
            if features is None:
                continue
            occurred = bool(np.any(np.isclose(starts, b, rtol=0, atol=1e-9)))
            risk.append({**meta, "time": a, "stop": b,
                         "exposure": b-a, "event": int(occurred), **features})
            trial_risk_count += 1
        trial_counts.append({**meta, "detected_saccades": len(found),
                             "endpoint_events": sum(e["trial_uid"] == uid for e in events),
                             "risk_intervals": trial_risk_count,
                             "valid_eye_fraction": float(valid.mean()),
                             "reference_source": source})
        for phase, counts in (("endpoint", endpoint_audit), ("risk", risk_audit)):
            audit.extend({**meta, "component": phase, "reference_source": source,
                          "selection_reason": reason, "queries": count}
                         for reason, count in counts.items())
    return {"risk": pd.DataFrame(risk), "events": pd.DataFrame(events),
            "saccade_detector_config":config,"saccade_detector_signature":signature,
            "selection": dataset.get("selection") if isinstance(dataset, dict) else None,
            "detections": pd.concat(detection, ignore_index=True) if detection else pd.DataFrame(),
            "trial_summary": pd.DataFrame(trial_counts),
            "selection_audit": pd.DataFrame(audit),
            "settings": {"bin_width": bin_width, "speed_threshold": speed_threshold,
                         "detector":backend,"remodnav_settings":dict(remodnav_settings or {}),
                         "legacy_settings":manual,"saccade_detector_config":config,
                         "saccade_detector_signature":signature,
                         "min_amplitude": min_amplitude, "min_duration": min_duration,
                         "max_sample_gap": max_sample_gap,
                         "motion_windows": tuple(motion_windows),
                         "reference_source": reference_source,
                         "hard_threshold": float(hard_threshold)},
            "notes": ["near/far column aliases mean reference/alternative, not necessarily nearest/farthest",
                      "auto uses the sole target for one-target trials and strict pre-time held-out filtered SM3 states for two-target trials",
                      "Uncertain or nontracking pre-states are excluded; future switches/loss do not censor endpoint outcomes",
                      "Native REMoDNaV default; manual native-speed detector only with explicit legacy selection; inspect detections before inference",
                      "Spatial reward proximity is confounded with geometry within fixed-center blocks",
                      "Native response gaze is not interpolated; only strictly earlier SM3 CSV timestamps are selected",
                      "Existing SM3 observation preprocessing can contain lookahead despite earlier CSV timestamps; this remains descriptive state conditioning"]}


def _feature_sets(frame, component):
    base = ["coherence", "bg", "elapsed", "since_saccade", "since_reward",
            "gaze_x", "gaze_y", "gaze_x2", "gaze_y2", "gaze_xy",
            "has_alternative", "separation"]
    # Condition offsets are shared by every nested model. Coherence is not
    # assumed to have a linear or background-independent baseline effect.
    base.extend(c for c in frame.columns if c.startswith("condition|"))
    for role in ("near", "far"):
        base.extend(f"{role}_{term}" for term in
                    ("error", "error2", "error_x", "error_y", "target_x", "target_y"))
        base.extend(c for c in frame.columns if c.startswith(f"{role}_motion"))
    additive = base + ["reward_dx", "reward_dy", "near_proximity", "far_proximity"]
    sensitivity = additive + [c for c in frame.columns
                             if "_proximity_" in c and c not in additive]
    return {"baseline": list(dict.fromkeys(base)),
            "proximity_bias": list(dict.fromkeys(additive)),
            "proximity_sensitivity": list(dict.fromkeys(sensitivity))}


def _standardize(train, test, columns):
    x, z = train[columns].to_numpy(float), test[columns].to_numpy(float)
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    return (np.column_stack([np.ones(len(x)), (x-center)/scale]),
            np.column_stack([np.ones(len(z)), (z-center)/scale]), center, scale)


def _fit_hazard(x, y, exposure, ridge, maxiter):
    """Convex log-linear point-process objective with exposure offset."""
    n_events = max(float(y.sum()), 1.0)
    penalty = np.r_[0.0, np.full(x.shape[1]-1, ridge)]
    def objective(theta):
        eta = x @ theta
        # Values beyond the floating-point safe range cannot be optima here.
        if np.any(eta > 80):
            return np.inf, np.zeros_like(theta)
        expected = exposure*np.exp(eta)
        loss = (expected.sum()-y@eta)/n_events + 0.5*np.sum(penalty*theta**2)
        gradient = x.T@(expected-y)/n_events + penalty*theta
        return float(loss), gradient
    initial = np.zeros(x.shape[1])
    initial[0] = np.log(max(y.sum(), 0.5)/exposure.sum())
    result = minimize(objective, initial, method="L-BFGS-B", jac=True,
                      options={"maxiter": int(maxiter), "ftol": 1e-10, "gtol": 1e-6})
    return result


def fit_saccade_models(tables, *, n_folds=5, seed=2026, ridge=0.001,
                       maxiter=150, n_jobs=1, verbose=True):
    """Whole-trial CV for initiation hazard and conditional endpoint marks.

    All standardization is fitted on training trials. Hazard NLL is exact for
    piecewise-constant risk intervals; its unit is total point-process NLL, not
    the NLL of Bernoulli timepoints. Endpoint RMSE is Euclidean degrees/event.
    Model comparisons must use these matched observations, not aggregate CCGs.
    """
    risk, marks = tables["risk"].copy(), tables["events"].copy()
    if risk.empty or marks.empty:
        raise ValueError("Need valid risk exposure and detected saccades; inspect detector settings")
    if ridge < 0:
        raise ValueError("ridge must be nonnegative")
    # Category vocabulary uses observed task metadata only, never outcomes.
    # Its coding is identical for initiation and endpoint components. Scaling
    # remains training-fold-only, including all indicator columns.
    for frame in (risk, marks):
        if "n_targets" not in frame:
            frame["n_targets"] = 1+(frame["has_alternative"] > 0).astype(int)
        task = (frame["condition_dataset"].fillna("").astype(str)
                if "condition_dataset" in frame else np.repeat("", len(frame)))
        frame["condition"] = [
            (f"dataset={dataset}," if dataset else "") +
            f"bg={float(bg):g},coh={float(coh):g},nT={int(nt)}"
            for dataset, bg, coh, nt in zip(task, frame["bg"], frame["coherence"], frame["n_targets"])
        ]
    levels = sorted(set(risk["condition"]) | set(marks["condition"]))
    for frame in (risk, marks):
        for level in levels:
            frame[f"condition|{level}"] = (frame["condition"] == level).astype(float)
    uids = np.asarray(sorted(risk["trial_uid"].unique()), object)
    if len(uids) < 2:
        raise ValueError("At least two usable trials are required for held-out validation")
    n_folds = min(int(n_folds), len(uids))
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")
    combined = ("condition_dataset" in risk and
                risk["condition_dataset"].fillna("").astype(str).ne("").any())
    if combined:
        # Keep each task x difficulty represented in training. Single-dataset
        # analyses retain their existing trial assignments/numerical behavior.
        from systemid import _fold_assignment
        trial_groups = risk[["trial_uid", "condition"]].drop_duplicates().rename(
            columns={"trial_uid": "group"})
        assignment, n_folds = _fold_assignment(trial_groups, n_folds, seed)
        assignments = dict(zip(trial_groups["group"], assignment+1))
    else:
        rng = np.random.default_rng(seed)
        shuffled = rng.permutation(uids)
        groups = np.array_split(shuffled, n_folds)
        assignments = {uid: fold+1 for fold, group in enumerate(groups) for uid in group}
    for frame in (risk, marks):
        frame["fold"] = frame["trial_uid"].map(assignments)
        if frame["fold"].isna().any():
            raise ValueError("Endpoint trials without at-risk exposure cannot be assigned to held-out folds; inspect the trial tables")
    if combined:
        for component, frame in (("initiation", risk), ("endpoint", marks)):
            for fold in range(1, n_folds+1):
                absent = set(frame["condition"])-set(frame.loc[frame["fold"] != fold, "condition"])
                if absent:
                    raise ValueError(f"Fold {fold} has no {component} training support for {sorted(absent)}; add trials or reduce the condition selection")
    def one_fold(fold):
        rows, predictions, parameters, diagnostics = [], [], [], []
        for component, frame in (("initiation", risk), ("endpoint", marks)):
            train = frame.loc[frame["fold"] != fold]
            test = frame.loc[frame["fold"] == fold]
            if test.empty or train.empty:
                continue
            for name, columns in _feature_sets(frame, component).items():
                x, z, center, scale = _standardize(train, test, columns)
                if component == "initiation":
                    y = train["event"].to_numpy(float)
                    if not y.sum():
                        warnings.warn(f"Fold {fold} has no training saccades; skipping hazard")
                        continue
                    result = _fit_hazard(x, y, train["exposure"].to_numpy(float), ridge, maxiter)
                    theta = result.x
                    eta = z@theta
                    hazard = np.exp(np.minimum(eta, 80.0))
                    dt = test["exposure"].to_numpy(float)
                    observed = test["event"].to_numpy(float)
                    probability = -np.expm1(-hazard*dt)
                    nll = hazard*dt-observed*eta
                    rows.append({"fold": fold, "component": component, "model": name,
                                 "n": len(test), "n_events": observed.sum(),
                                 "exposure_sec": dt.sum(), "nll": nll.sum(),
                                 "nll_per_sec": nll.sum()/dt.sum(),
                                 # Event-ending intervals have outcome-dependent
                                 # lengths. Their Bernoulli Brier is not a proper
                                 # fixed-window calibration score.
                                 "brier": np.nan,
                                 "rmse": np.nan, "optimizer_success": bool(result.success),
                                 "optimizer_message": str(result.message)})
                    p = test[["session_id", "trial", "trial_uid", "time", "stop", "event",
                              "exposure", "near_proximity", "far_proximity", "coherence"]].copy()
                    p["prediction"] = probability
                    p["hazard_per_sec"] = hazard
                    p["expected_events"] = hazard*dt
                    p["nll"] = nll
                    diagnostics.append({"fold": fold, "model": name, "component": component,
                                        "success": bool(result.success), "iterations": result.nit,
                                        "gradient_inf_norm": float(np.max(np.abs(result.jac)))})
                    coeff = theta[:, None]
                else:
                    y = train[["dx", "dy"]].to_numpy(float)
                    regularizer = np.diag(np.r_[0.0, np.full(x.shape[1]-1, ridge*len(x))])
                    coeff = np.linalg.lstsq(x.T@x+regularizer, x.T@y, rcond=None)[0]
                    prediction = z@coeff
                    observed = test[["dx", "dy"]].to_numpy(float)
                    squared = np.sum((observed-prediction)**2, axis=1)
                    rows.append({"fold": fold, "component": component, "model": name,
                                 "n": len(test), "n_events": len(test), "exposure_sec": np.nan,
                                 "nll": np.nan, "nll_per_sec": np.nan, "brier": np.nan,
                                 "rmse": float(np.sqrt(squared.mean())),
                                 "optimizer_success": True, "optimizer_message": "ridge least squares"})
                    p = test[["session_id", "trial", "trial_uid", "time", "dx", "dy",
                              "amplitude", "near_proximity", "far_proximity", "coherence"]].copy()
                    p["pred_dx"], p["pred_dy"] = prediction.T
                    p["squared_error"] = squared
                for column in ("reference_source", "reference_identity", "alternative_identity",
                               "dataset", "condition_dataset", "source_folder", "source_session_id", "date"):
                    if column in test:
                        p[column] = test[column].to_numpy()
                p["fold"], p["model"], p["component"] = fold, name, component
                predictions.append(p)
                for feature_i, feature in enumerate(["intercept"]+columns):
                    for axis_i in range(coeff.shape[1]):
                        parameters.append({"fold": fold, "component": component, "model": name,
                                           "feature": feature, "axis": "hazard" if component == "initiation" else ("x", "y")[axis_i],
                                           "coefficient_standardized": coeff[feature_i, axis_i],
                                           "training_mean": 0.0 if feature_i == 0 else center[feature_i-1],
                                           "training_sd": 1.0 if feature_i == 0 else scale[feature_i-1]})
        return rows, predictions, parameters, diagnostics
    if int(n_jobs) == 1:
        fitted = []
        for fold in range(1, n_folds+1):
            fitted.append(one_fold(fold))
            if verbose:
                print(f"Saccade CV folds finished: {fold}/{n_folds}", flush=True)
    else:
        from joblib import Parallel, delayed, parallel_config
        def run_fold(fold):
            return fold, one_fold(fold)
        with parallel_config(backend="loky", inner_max_num_threads=2):
            by_fold = {}
            jobs = Parallel(n_jobs=max(1, int(n_jobs)), return_as="generator_unordered")(
                delayed(run_fold)(fold) for fold in range(1, n_folds+1))
            for completed, (fold, result) in enumerate(jobs, 1):
                by_fold[fold] = result
                if verbose:
                    print(f"Saccade CV folds finished: {completed}/{n_folds} (fold {fold})", flush=True)
            fitted = [by_fold[fold] for fold in range(1, n_folds+1)]
    metrics = pd.DataFrame([r for part in fitted for r in part[0]])
    predicted = pd.concat([p for part in fitted for p in part[1]], ignore_index=True, sort=False)
    trial_metrics = []
    for (component, model, uid), group in predicted.groupby(["component", "model", "trial_uid"]):
        row = {"component": component, "model": model, "trial_uid": uid,
               "session_id": group["session_id"].iloc[0], "trial": group["trial"].iloc[0],
               "fold": group["fold"].iloc[0], "n": len(group)}
        for column in ("dataset", "condition_dataset", "source_folder", "source_session_id", "date"):
            if column in group:
                row[column] = group[column].iloc[0]
        if component == "initiation":
            row.update(nll=float(group["nll"].sum()), exposure_sec=float(group["exposure"].sum()),
                       observed_events=float(group["event"].sum()),
                       predicted_events=float(group["expected_events"].sum()))
        else:
            row["rmse"] = float(np.sqrt(group["squared_error"].mean()))
        trial_metrics.append(row)
    return {"fold_metrics": metrics, "predictions": predicted,
            "saccade_detector_config":tables.get("saccade_detector_config"),
            "saccade_detector_signature":tables.get("saccade_detector_signature"),
            "selection": tables.get("selection"),
            "trial_metrics": pd.DataFrame(trial_metrics),
            "parameters": pd.DataFrame([r for part in fitted for r in part[2]]),
            "convergence": pd.DataFrame([r for part in fitted for r in part[3]]),
            "fold_assignment": pd.DataFrame({"trial_uid": list(assignments), "fold": list(assignments.values())}),
            "settings": {"ridge": ridge, "n_folds": n_folds, "seed": seed,
                         "saccade_detector_config":tables.get("saccade_detector_config"),
                         "saccade_detector_signature":tables.get("saccade_detector_signature"),
                         "maxiter": maxiter, "condition_levels": levels,
                         "reference_source": tables.get("settings", {}).get("reference_source", "model-free"),
                         "hard_threshold": tables.get("settings", {}).get("hard_threshold", 0.9)},
            "selection_audit": tables.get("selection_audit", pd.DataFrame()),
            "notes": tables.get("notes", []) + [
                "Coefficient scatter across CV folds is not an independent confidence interval",
                "No Brier score is computed on outcome-dependent event/exposure intervals",
                "Initiation/endpoint models describe different conditional outcomes; do not sum their raw metrics"]}


def plot_saccade_diagnostics(result):
    """Plot aggregate held-out comparisons and proximity-dependent predictions."""
    import matplotlib.pyplot as plt
    prediction = result["predictions"]
    models = ["baseline", "proximity_bias", "proximity_sensitivity"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for i, model in enumerate(models):
        hazard = prediction.loc[(prediction["component"] == "initiation") & (prediction["model"] == model)]
        marks = prediction.loc[(prediction["component"] == "endpoint") & (prediction["model"] == model)]
        if len(hazard):
            axes[0, 0].bar(i, hazard["nll"].sum()/hazard["exposure"].sum())
        if len(marks):
            axes[0, 1].bar(i, np.sqrt(marks["squared_error"].mean()))
    for ax in axes[0]:
        ax.set_xticks(range(3), ["baseline", "+ proximity/bias", "+ sensitivity"], rotation=12)
    axes[0, 0].set(ylabel="Held-out initiation NLL / risk second", title="Initiation: lower is better")
    axes[0, 1].set(ylabel="Held-out endpoint RMSE (deg/event)", title="Endpoint: lower is better")
    hazard = prediction.loc[prediction["component"] == "initiation"]
    bin_edges = np.linspace(0, 1, 7)
    for model in models:
        selected = hazard.loc[hazard["model"] == model]
        xs, ys = [], []
        for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
            g = selected.loc[(selected["near_proximity"] >= lo) &
                             (selected["near_proximity"] < hi + (hi == 1)*1e-9)]
            if len(g):
                xs.append(float(g["near_proximity"].mean()))
                ys.append(float(g["expected_events"].sum()/g["exposure"].sum()))
        axes[1, 0].plot(xs, ys, "o-", label=model)
    selected = hazard.loc[hazard["model"] == "baseline"]
    xs, ys = [], []
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        g = selected.loc[(selected["near_proximity"] >= lo) & (selected["near_proximity"] < hi+1e-9)]
        if len(g):
            xs.append(g["near_proximity"].mean())
            ys.append(g["event"].sum()/g["exposure"].sum())
    axes[1, 0].plot(xs, ys, "ko--", label="observed")
    source = result.get("settings", {}).get("reference_source", "model-free")
    reference_label = "reference target" if source in ("auto", "pre_filtered") else "nearest-gaze target"
    axes[1, 0].set(xlabel=f"Pre-bin {reference_label} reward proximity", ylabel="Saccades / at-risk second",
                   title="Descriptive calibration, not geometry-controlled effect")
    axes[1, 0].legend(fontsize=8)
    marks = prediction.loc[(prediction["component"] == "endpoint") &
                           (prediction["model"] == "proximity_sensitivity")]
    if len(marks):
        observed = np.hypot(marks["dx"], marks["dy"])
        predicted = np.hypot(marks["pred_dx"], marks["pred_dy"])
        stride = max(len(marks)//3000, 1)
        axes[1, 1].scatter(observed.iloc[::stride], predicted.iloc[::stride], s=8, alpha=0.2)
        upper = max(observed.max(), predicted.max())
        axes[1, 1].plot([0, upper], [0, upper], "k--", lw=1)
    axes[1, 1].set(xlabel="Observed saccade amplitude (deg)", ylabel="Predicted vector magnitude (deg)",
                   title="Held-out endpoint-vector model")
    return fig


def plot_saccade_detection(trial, *, time_range=None, **detector_settings):
    """Inspect the native eye signal and detected intervals before model fitting."""
    import matplotlib.pyplot as plt
    time = np.asarray(trial["time"], float)
    gaze = np.asarray(trial["gaze"], float)
    valid = np.asarray(trial.get("valid", np.ones(len(time), bool)), bool)
    found = detect_saccades(time, gaze, valid, **detector_settings)
    keep = np.ones(len(time), bool) if time_range is None else (
        (time >= time_range[0]) & (time <= time_range[1]))
    displayed = gaze.copy()
    displayed[~valid] = np.nan
    fig, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True, constrained_layout=True)
    axes[0].plot(time[keep], displayed[keep, 0], color="tab:green", lw=0.8, label="gaze x")
    axes[0].plot(time[keep], displayed[keep, 1], color="tab:purple", lw=0.8, label="gaze y")
    axes[0].set(ylabel="Position (deg)", title="Native gaze: shaded regions are detected saccades")
    axes[0].legend()
    dt = np.diff(time)
    support = valid[:-1] & valid[1:] & (dt <= detector_settings.get("max_sample_gap", 0.02))
    speed = np.divide(np.linalg.norm(np.diff(displayed, axis=0), axis=1), dt,
                      out=np.full_like(dt, np.nan), where=support)
    axes[1].plot(time[1:][keep[1:]], speed[keep[1:]], color="0.3", lw=0.6)
    from cops_saccades import canonical_detector
    if canonical_detector(detector_settings.get("detector","remodnav"))=="legacy":
        axes[1].axhline(detector_settings.get("speed_threshold", 10.0), ls="--", color="tab:red",label="Legacy fixed threshold")
    else:
        axes[1].set_title("Raw speed shown for reference; REMoDNaV uses filtered, adaptive thresholds")
    for row in found.itertuples():
        for ax in axes:
            ax.axvspan(row.onset, row.end, color="tab:orange", alpha=0.25)
    axes[1].set(xlabel="Trial time (s)", ylabel="Backward speed (deg/s)")
    if time_range is not None:
        axes[1].set_xlim(time_range)
    return fig
