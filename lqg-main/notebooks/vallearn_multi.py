"""Across-session spatial value-learning fits.

Beliefs reset at the beginning of every experimental block.  Reward histories,
reward centers, and spatial grids remain block-specific, while learning rates
and switch-hazard coefficients are shared across blocks.  Cross-validation
holds out whole blocks (or whole dates) rather than individual trials.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import rewlearn
import sessionio
import vallearn
from cops_animals import expand_animals


MODEL_ORDER = (
    "no_learning", "ideal_observer", "rescorla_wagner",
    "positive_event_kalman",
)
ACROSS_SESSION_ARTIFACT_SCHEMA = "value-learning-across-session-fit-v1"


def _available_dates(
    data_root, animal, date_from, date_to=None, source_folder="experimental",
):
    animal = vallearn._normalize_animal(animal)
    lower, upper = sessionio.resolve_date_range(
        data_root, animal, date_from, date_to, source_folder=source_folder
    )
    start = datetime.strptime(lower[:10], "%Y.%m.%d")
    stop = datetime.strptime(upper[:10], "%Y.%m.%d")
    folder = Path(data_root).expanduser().resolve() / animal
    output = []
    for path in folder.iterdir():
        if not path.is_dir():
            continue
        try:
            current = datetime.strptime(path.name[:10], "%Y.%m.%d")
        except ValueError:
            continue
        if start <= current <= stop and (path / source_folder).is_dir():
            try:
                sessionio.list_session_files(data_root, animal, path.name[:10], source_folder=source_folder)
            except FileNotFoundError:
                continue
            output.append(path.name[:10])
    return sorted(set(output))


def _sessions_for_date(selection, date, count):
    if selection is None or (
        isinstance(selection, str) and selection.strip().lower() == "all"
    ):
        return list(range(1, count + 1))
    if isinstance(selection, dict):
        normalized = {
            sessionio.normalize_date(key): value
            for key, value in selection.items()
        }
        value = normalized.get(sessionio.normalize_date(date))
        if value is None:
            return []
    else:
        value = selection
    if np.isscalar(value):
        value = [value]
    output = sorted(set(int(item) for item in value))
    invalid = [item for item in output if item < 1 or item > count]
    if invalid:
        raise IndexError(f"Invalid sessions for {date}: {invalid}; available 1..{count}")
    return output


def load_value_sessions(
    data_root, prediction_root, animal, date_from, date_to=None, *, sessions=None,
    trial_from=None, trial_to=None, model_type="sm3",
    predictor_state_estimate="filtered", outcome_state_estimate="smoothed",
    state_estimate=None, force_gaze_export=False,
    skip_load_errors=False, minimum_sessions=2,
    source_folder="experimental", split_internal_blocks=False,
):
    """Load all selected blocks for one animal over an inclusive date range.

    The date range is inclusive and accepts standard shorthand values such as
    ``"jul01"`` and ``"sep23"``. ``date_to=None`` or an empty/whitespace string
    includes all available dates from ``date_from`` onward, re-resolved at each
    load; it never silently restricts selection to the first day. An explicit
    equal start/end date selects one day. ``sessions=None`` loads every chronological
    block on every available day. A sequence selects the same block numbers on
    each day; a dictionary can select different block numbers by normalized
    date or date shorthand. ``minimum_sessions`` defaults to two for the
    across-session notebooks; set it to one when trial-level CV is an allowed
    fallback.
    """
    animals = expand_animals(animal)
    if len(animals) > 1:
        # Expand only at the batch boundary. A raw file, SM3 prediction join,
        # reward history, and all singular loaders still belong to one animal.
        options = dict(locals())
        for key in ("data_root", "prediction_root", "animal", "date_from", "date_to", "animals"):
            options.pop(key)
        options["minimum_sessions"] = 1
        parts, errors = [], []
        for current_animal in animals:
            try:
                part = load_value_sessions(data_root, prediction_root, current_animal,
                                          date_from, date_to, **options)
                for item in part["sessions"]:
                    source_id = item["session_id"]
                    item.update(animal=current_animal, source_session_id=source_id,
                                session_id=f"{current_animal}_{source_id}")
                    for name in ("steps", "events", "trials"):
                        item[name] = item[name].copy()
                        item[name]["animal"] = current_animal
                        item[name]["session_id"] = item["session_id"]
                for name in ("summary", "failures"):
                    part[name] = pd.DataFrame(part[name]).copy()
                    if not part[name].empty:
                        part[name]["animal"] = current_animal
                        if "session_id" in part[name]:
                            part[name]["source_session_id"] = part[name]["session_id"]
                            part[name]["session_id"] = current_animal+"_"+part[name]["session_id"].astype(str)
                parts.append(part)
            except Exception as exc:
                if not skip_load_errors:
                    raise
                errors.append({"animal": current_animal, "error": f"{type(exc).__name__}: {exc}"})
        sessions_loaded = [item for part in parts for item in part["sessions"]]
        if len(sessions_loaded) < int(minimum_sessions):
            raise ValueError(f"At least {minimum_sessions} loaded sessions across the selected animals are required")
        result = dict(parts[0])
        result.update(animal="both", animals=animals, sessions=sessions_loaded,
                      date_from=min(part["date_from"] for part in parts),
                      date_to=max(part["date_to"] for part in parts))
        for name in ("summary", "failures"):
            tables = [part[name] for part in parts if not part[name].empty]
            if name == "failures" and errors:
                tables.append(pd.DataFrame(errors))
            result[name] = pd.concat(tables, ignore_index=True, sort=False) if tables else pd.DataFrame()
        return result
    animal = animals[0]
    dates = _available_dates(
        data_root, animal, date_from, date_to, source_folder=source_folder
    )
    if not dates:
        raise FileNotFoundError("No experimental dates were found in the range")
    minimum_sessions = int(minimum_sessions)
    if minimum_sessions < 1:
        raise ValueError("minimum_sessions must be at least one")
    loaded, failures = [], []
    for date in dates:
        files = sessionio.list_session_files(
            data_root, animal, date, source_folder=source_folder
        )
        if split_internal_blocks:
            jobs = []
            for raw_block, _ in enumerate(files, start=1):
                reward = rewlearn.load_reward_session(
                    data_root, animal, date, raw_block,
                    force_gaze_export=force_gaze_export,
                    source_folder=source_folder,
                )
                if "joint_block" not in reward["trials"]:
                    raise KeyError(
                        "Reward tables have no joint_block metadata; update "
                        "rewlearn and reload it before loading reward switches"
                    )
                values = pd.to_numeric(
                    reward["trials"]["joint_block"], errors="coerce"
                ).to_numpy(dtype=float)
                internal_blocks = sorted(
                    int(value) for value in np.unique(values[np.isfinite(values)])
                )
                if sessions is not None and not (
                    isinstance(sessions, str) and sessions.strip().lower() == "all"
                ):
                    requested = set(_sessions_for_date(
                        sessions, date, max(internal_blocks, default=0)
                    ))
                    internal_blocks = [
                        value for value in internal_blocks if value in requested
                    ]
                jobs.extend(
                    (raw_block, internal_block, reward)
                    for internal_block in internal_blocks
                )
        else:
            jobs = [
                (block, None, None)
                for block in _sessions_for_date(sessions, date, len(files))
            ]
        for block, internal_block, prepared_reward in jobs:
            analysis_block = block if internal_block is None else internal_block
            session_id = (
                f"{date}_b{analysis_block:02d}"
                if len(files) == 1 or internal_block is None
                else f"{date}_f{block:02d}_b{analysis_block:02d}"
            )
            try:
                current = vallearn.load_value_session(
                    data_root, prediction_root, animal, date, date,
                    session=block, trial_from=trial_from, trial_to=trial_to,
                    model_type=model_type,
                    predictor_state_estimate=predictor_state_estimate,
                    outcome_state_estimate=outcome_state_estimate,
                    state_estimate=state_estimate,
                    force_gaze_export=force_gaze_export,
                    source_folder=source_folder,
                    internal_block=internal_block,
                    prediction_block=analysis_block,
                    reward_session=prepared_reward,
                )
            except Exception as exc:
                if not skip_load_errors:
                    raise
                failures.append({
                    "session_id": session_id,
                    "error": f"{type(exc).__name__}: {exc}",
                })
                print(f"Skipping {session_id}: {type(exc).__name__}: {exc}")
                continue
            current["session_id"] = session_id
            current["animal"] = animal
            if internal_block is not None:
                current["raw_session"] = block
                current["session"] = analysis_block
            loaded.append(current)
            print(f"Loaded {session_id}: {current['summary']['n_selected_trials']} trials")
    if len(loaded) < minimum_sessions:
        raise ValueError(
            f"At least {minimum_sessions} successfully loaded block(s) are "
            "required"
        )
    summary = pd.DataFrame([
        {
            "session_id": item["session_id"],
            "animal": animal,
            "date": item["date"],
            "block": item["session"],
            "n_trials": item["summary"]["n_selected_trials"],
            "n_steps": item["summary"]["n_selected_steps"],
            "n_reward_events": item["summary"]["n_selected_reward_events"],
            "n_hmm_steps": item["summary"]["n_hmm_probability_steps"],
            "reward_duration_sec": vallearn.reward_refractory_period_sec(item),
            "raw_file": item["path"].name,
        }
        for item in loaded
    ])
    return {
        "schema": "value-learning-multisession-v1",
        "animal": animal,
        "animals": animals,
        "date_from": (dates[0] if date_from is None or str(date_from).strip() == ""
                      else sessionio.normalize_date(date_from)),
        "date_to": (dates[-1] if date_to is None or str(date_to).strip() == ""
                    else sessionio.normalize_date(date_to)),
        "predictor_state_estimate": loaded[0]["predictor_state_estimate"],
        "outcome_state_estimate": loaded[0]["outcome_state_estimate"],
        "source_folder": str(source_folder),
        "split_internal_blocks": bool(split_internal_blocks),
        "sessions": loaded,
        "summary": summary,
        "failures": pd.DataFrame(failures),
    }


def _parse_reference_bounds(value, name, default):
    if isinstance(value, str):
        if value.strip().lower().replace("-", "_") != "optimal_learner":
            raise ValueError(f"{name}_bounds must be a numeric pair or 'optimal_learner'")
        return True, tuple(map(float, default))
    bounds = tuple(map(float, value))
    if len(bounds) != 2 or not np.all(np.isfinite(bounds)) or bounds[0] > bounds[1]:
        raise ValueError(f"{name}_bounds must be a finite increasing pair")
    return False, bounds


def _session_weight_vector(table, mode):
    weights = table["transition_weight"].to_numpy(dtype=float).copy()
    mode = str(mode).strip().lower().replace("-", "_")
    if mode == "exposure":
        return weights
    if mode != "equal_session":
        raise ValueError("session_weighting must be 'equal_session' or 'exposure'")
    session = table["session_id"].to_numpy(dtype=str)
    totals = pd.Series(weights).groupby(session, sort=False).transform("sum").to_numpy()
    target = float(np.mean(pd.Series(weights).groupby(session, sort=False).sum()))
    return weights * np.divide(target, totals, out=np.ones_like(totals), where=totals > 0)


def hmm_tracking_bout_lengths(
    dataset, *, min_tracking_probability=0.5,
    hard_state_probability=0.9, max_gap_sec=0.1,
):
    """Extract contiguous, confidently assigned HMM target-tracking bouts.

    A step is assigned left/right only when total tracking probability reaches
    ``min_tracking_probability`` and its conditional target probability reaches
    ``hard_state_probability``. Missing gaze, ambiguous/non-tracking steps,
    target changes, trial boundaries, and temporal gaps break a bout.
    """
    min_tracking_probability = float(min_tracking_probability)
    hard_state_probability = float(hard_state_probability)
    max_gap_sec = float(max_gap_sec)
    if not 0 <= min_tracking_probability <= 1:
        raise ValueError("min_tracking_probability must be within [0, 1]")
    if not 0.5 <= hard_state_probability <= 1:
        raise ValueError("hard_state_probability must be within [0.5, 1]")
    if not np.isfinite(max_gap_sec) or max_gap_sec <= 0:
        raise ValueError("max_gap_sec must be positive")

    output = []
    for session in dataset["sessions"]:
        steps = session["steps"].sort_values(
            ["trial", "step_onset_abs", "step"], kind="stable"
        ).reset_index(drop=True)
        required = {
            "trial", "step", "step_onset_abs", "choice_p_left",
            "choice_p_right", "gaze_valid",
        }
        missing = sorted(required.difference(steps.columns))
        if missing:
            raise ValueError(
                f"{session['session_id']} is missing bout columns: "
                + ", ".join(missing)
            )
        if "step_duration_sec" in steps:
            step_duration = steps["step_duration_sec"].to_numpy(dtype=float)
        elif "step_offset_abs" in steps:
            step_duration = (
                steps["step_offset_abs"]-steps["step_onset_abs"]
            ).to_numpy(dtype=float)
        else:
            raise ValueError("Steps need step_duration_sec or step_offset_abs")
        left = steps["choice_p_left"].to_numpy(dtype=float)
        right = steps["choice_p_right"].to_numpy(dtype=float)
        tracking = left+right
        conditional_left = np.divide(
            left, tracking, out=np.full_like(left, np.nan), where=tracking > 0
        )
        state = np.zeros(len(steps), dtype=np.int8)
        usable = (
            steps["gaze_valid"].fillna(False).to_numpy(dtype=bool)
            & np.isfinite(tracking)
            & (tracking >= min_tracking_probability)
        )
        state[usable & (conditional_left >= hard_state_probability)] = 1
        state[usable & (conditional_left <= 1-hard_state_probability)] = 2
        onset = steps["step_onset_abs"].to_numpy(dtype=float)
        trial = steps["trial"].to_numpy()

        start = None
        previous = None
        for index in range(len(steps)+1):
            current_state = int(state[index]) if index < len(steps) else 0
            continues = False
            if start is not None and index < len(steps):
                gap = onset[index]-onset[previous]
                continues = (
                    current_state == int(state[start])
                    and trial[index] == trial[previous]
                    and np.isfinite(gap) and 0 < gap <= max_gap_sec
                )
            if start is not None and not continues:
                indices = np.arange(start, previous+1, dtype=int)
                valid_duration = (
                    np.isfinite(step_duration[indices])
                    & (step_duration[indices] > 0)
                )
                duration = float(np.sum(step_duration[indices][valid_duration]))
                if duration > 0:
                    output.append({
                        "session_id": session["session_id"],
                        "date": session["date"],
                        "block": int(session["session"]),
                        "trial": trial[start],
                        "target": "left" if state[start] == 1 else "right",
                        "bout_start_abs": float(onset[start]),
                        "bout_end_abs": float(
                            onset[previous]+step_duration[previous]
                        ),
                        "duration_sec": duration,
                        "n_steps": int(len(indices)),
                    })
                start = None
            if start is None and index < len(steps) and current_state > 0:
                start = index
            if index < len(steps):
                previous = index
    return pd.DataFrame(output)


def plot_hmm_tracking_bout_distribution(
    dataset, *, min_tracking_probability=0.5,
    hard_state_probability=0.9, max_gap_sec=0.1,
    min_bout_age_sec=None, n_bins=40, upper_quantile=0.99,
):
    """Plot the pooled hard-HMM tracking-bout duration distribution."""
    bouts = hmm_tracking_bout_lengths(
        dataset,
        min_tracking_probability=min_tracking_probability,
        hard_state_probability=hard_state_probability,
        max_gap_sec=max_gap_sec,
    )
    if bouts.empty:
        raise ValueError("No confident HMM target-tracking bouts were found")
    duration = bouts["duration_sec"].to_numpy(dtype=float)
    upper = float(np.quantile(duration, float(upper_quantile)))
    visible = duration[duration <= upper]
    figure, axes = plt.subplots(
        1, 2, figsize=(11, 4.1), constrained_layout=True
    )
    axes[0].hist(
        visible, bins=int(n_bins), color="#4C78A8", alpha=.8,
        edgecolor="white", linewidth=.35,
    )
    axes[0].set(
        xlabel="confident HMM tracking-bout duration (s)",
        ylabel="number of bouts",
        title=f"Pooled distribution (shown through q{upper_quantile:g})",
    )
    ordered = np.sort(duration)
    survival = 1.0-np.arange(len(ordered), dtype=float)/len(ordered)
    axes[1].step(ordered, survival, where="post", color="#4C78A8", lw=1.8)
    axes[1].set(
        xlabel="confident HMM tracking-bout duration (s)",
        ylabel="fraction of bouts at least this long",
        title="Survival distribution",
        xlim=(0, upper), ylim=(0, 1.02),
    )
    if min_bout_age_sec is not None:
        threshold = float(min_bout_age_sec)
        for axis in axes:
            axis.axvspan(0, threshold, color="#D55E00", alpha=.10)
            axis.axvline(
                threshold, color="#D55E00", ls="--", lw=1.4,
                label=f"MIN_BOUT_AGE_SEC = {threshold:g}",
            )
        axes[1].legend(frameon=False, fontsize=8)
    for axis in axes:
        axis.grid(alpha=.2)
    summary = pd.DataFrame({
        "n_bouts": [len(duration)],
        "median_sec": [float(np.median(duration))],
        "mean_sec": [float(np.mean(duration))],
        "q10_sec": [float(np.quantile(duration, .10))],
        "q25_sec": [float(np.quantile(duration, .25))],
        "q75_sec": [float(np.quantile(duration, .75))],
        "q90_sec": [float(np.quantile(duration, .90))],
        "fraction_below_min_bout_age": [
            float(np.mean(duration < float(min_bout_age_sec)))
            if min_bout_age_sec is not None else np.nan
        ],
    })
    return figure, axes, bouts, summary


def _concat_transition_tables(results, sessions, transition_args):
    tables = []
    for session, result in zip(sessions, results):
        table = vallearn._cost_sensory_transition_table(
            result, **transition_args
        )
        table.insert(0, "session_id", session["session_id"])
        table.insert(1, "date", session["date"])
        table.insert(2, "block", int(session["session"]))
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def _bout_age_lookup_from_fixed_results(results, sessions, max_gap_sec):
    """Recover posterior bout ages without rebuilding all switch predictors.

    Bout age only depends on the target-state marginals and pairwise HMM
    posteriors. Keeping this compatibility path separate avoids the much
    more expensive latency-alignment and geometry work used by the fitter.
    """
    output = []
    max_gap_sec = float(max_gap_sec)
    required = {
        "trial", "step", "step_onset_abs", "choice_p_left",
        "choice_p_right", "choice_xi_LL", "choice_xi_RR",
    }
    for session, result in zip(sessions, results):
        missing = sorted(required.difference(result["steps"].columns))
        if missing:
            raise ValueError(
                "Saved HMM steps cannot reconstruct bout age; missing: "
                + ", ".join(missing)
            )
        steps = result["steps"].sort_values(
            ["trial", "step_onset_abs", "step"], kind="stable"
        ).reset_index(drop=True)
        trial = steps["trial"].to_numpy()
        onset = steps["step_onset_abs"].to_numpy(dtype=float)
        p_left = steps["choice_p_left"].to_numpy(dtype=float)
        p_right = steps["choice_p_right"].to_numpy(dtype=float)
        xi_ll = steps["choice_xi_LL"].to_numpy(dtype=float)
        xi_rr = steps["choice_xi_RR"].to_numpy(dtype=float)
        n_rows = len(steps)
        valid_left = np.isfinite(xi_ll) & np.isfinite(p_left) & (p_left > 0)
        valid_right = np.isfinite(xi_rr) & np.isfinite(p_right) & (p_right > 0)
        left_stay = np.divide(
            xi_ll, p_left, out=np.zeros(n_rows, dtype=float), where=valid_left
        )
        right_stay = np.divide(
            xi_rr, p_right, out=np.zeros(n_rows, dtype=float), where=valid_right
        )
        np.clip(left_stay, 0.0, 1.0, out=left_stay)
        np.clip(right_stay, 0.0, 1.0, out=right_stay)
        left_age = np.zeros(n_rows, dtype=float)
        right_age = np.zeros(n_rows, dtype=float)
        previous_left_age = np.full(n_rows, np.nan, dtype=float)
        previous_right_age = np.full(n_rows, np.nan, dtype=float)
        for index in range(1, n_rows):
            if trial[index] != trial[index-1]:
                continue
            previous_left_age[index] = left_age[index-1]
            previous_right_age[index] = right_age[index-1]
            dt = onset[index] - onset[index-1]
            if not np.isfinite(dt) or dt <= 0 or dt > max_gap_sec:
                continue
            left_age[index] = dt + left_stay[index]*left_age[index-1]
            right_age[index] = dt + right_stay[index]*right_age[index-1]
        common = pd.DataFrame({
            "session_id": session["session_id"],
            "trial": steps["trial"].to_numpy(),
            "step": steps["step"].to_numpy(),
        })
        left = common.copy()
        left["switch_direction"] = "TLeft_to_TRight"
        left["bout_age_sec"] = previous_left_age
        right = common.copy()
        right["switch_direction"] = "TRight_to_TLeft"
        right["bout_age_sec"] = previous_right_age
        output.extend((left, right))
    return pd.concat(output, ignore_index=True)


def fit_across_session_value_models(
    dataset, *, grid_shape=41, prior_mean_px=None, prior_sd_deg=12.0,
    threshold_sd_points=40.0, reward_rate_scale=1.0,
    initial_positive_learning_rate=0.3,
    initial_negative_learning_rate=0.2,
    positive_learning_rate_bounds=(0.01, 1.0),
    negative_learning_rate_bounds=(0.01, 1.0),
    eligibility_time_constant_sec=0.9, refractory_period_sec=0.25,
    initial_reward_probability="estimate_by_threshold",
    n_folds=5, seed=2026, cv_unit="session",
    session_weighting="equal_session",
    min_tracking_probability=0.5, hard_state_probability=0.9,
    max_gap_sec=0.1, latency_spread_ms=25.0, min_bout_age_sec=0.0,
    gamma_bounds="optimal_learner",
    control_bounds=(-5.0, 5.0), value_scaling="optimal_learner",
    l2=1e-3, maxiter=80, alpha_optimizer="block-coordinate",
    alpha_optimizer_maxiter=15, alpha_block_cycles=2,
    alpha_block_xatol=1e-3, alpha_block_tol=1e-5,
    alpha_grid_size=5, rw_n_jobs=1, rw_engine="auto", n_jobs=1,
    preprocess_n_jobs=1, reuse_fixed_beliefs=True,
    initial_kalman_internal_observation_sd_deg=1.0,
    initial_kalman_process_sd_deg_sqrt_sec=0.1,
    kalman_internal_observation_sd_deg_bounds=(1e-4, 10.0),
    kalman_process_sd_deg_sqrt_sec_bounds=(1e-4, 3.0),
    kalman_optimizer="shared-grid", kalman_optimizer_maxiter=15,
    kalman_block_cycles=2, kalman_block_xatol=1e-3,
    kalman_block_tol=1e-5, kalman_grid_size=5, kalman_n_jobs=1,
):
    """Jointly fit shared learning/hazard parameters across blocks.

    Every block has an independent causal reward belief initialized from the
    same broad prior. The two RW learning rates and all symmetric value,
    sensory, and control hazard coefficients are shared. RW learning rates and positive-event Kalman
    observation/process noise are profile-fitted independently within every
    outer fold. CV holds out entire blocks or dates.
    """
    threshold_smoothness = None
    cost_bounds = (0.0, 0.0)
    sessions = list(dataset["sessions"])
    if len(sessions) < 2:
        raise ValueError("At least two sessions are required")
    min_bout_age_sec = float(min_bout_age_sec)
    if not np.isfinite(min_bout_age_sec) or min_bout_age_sec < 0:
        raise ValueError("min_bout_age_sec must be finite and nonnegative")
    grid_shape = rewlearn._square_grid_size(grid_shape)
    value_scaling = str(value_scaling).strip().lower().replace("-", "_")
    value_scaling = {"optimal": "optimal_learner", "ideal": "optimal_learner",
                     "candidate_specific": "candidate", "raw": "none"}.get(
                         value_scaling, value_scaling)
    if value_scaling not in {"optimal_learner", "candidate", "none"}:
        raise ValueError("value_scaling must be optimal_learner, candidate, or none")
    cost_from_ideal, numeric_cost_bounds = False, (0.0, 0.0)
    gamma_from_ideal, numeric_gamma_bounds = _parse_reference_bounds(
        gamma_bounds, "gamma", (0.0, 5.0))
    positive_bounds = tuple(map(float, positive_learning_rate_bounds))
    negative_bounds = tuple(map(float, negative_learning_rate_bounds))
    for name, bounds in (("positive", positive_bounds), ("negative", negative_bounds)):
        if len(bounds) != 2 or bounds[0] < 0 or bounds[1] > 1 or bounds[0] >= bounds[1]:
            raise ValueError(f"{name} learning-rate bounds must increase within [0, 1]")
    alpha_optimizer = str(alpha_optimizer).strip().lower().replace("_", "-")
    if alpha_optimizer not in {
        "shared-grid", "block-coordinate", "joint", "profile",
    }:
        raise ValueError(
            "alpha_optimizer must be shared-grid, block-coordinate, joint, or profile"
        )
    if alpha_optimizer == "profile":
        alpha_optimizer = "joint"
    alpha_grid_size = int(alpha_grid_size)
    if alpha_grid_size < 2:
        raise ValueError("alpha_grid_size must be at least two")
    rw_n_jobs = int(rw_n_jobs)
    if rw_n_jobs == 0:
        raise ValueError("rw_n_jobs cannot be zero")
    rw_engine = str(rw_engine).strip().lower()
    if rw_engine not in {"auto", "numba", "numpy"}:
        raise ValueError("rw_engine must be 'auto', 'numba', or 'numpy'")
    kalman_internal_sd_bounds = tuple(map(
        float, kalman_internal_observation_sd_deg_bounds
    ))
    kalman_process_bounds = tuple(map(
        float, kalman_process_sd_deg_sqrt_sec_bounds
    ))
    for name, bounds in (
        ("Kalman extra internal observation SD", kalman_internal_sd_bounds),
        ("kalman process SD", kalman_process_bounds),
    ):
        if (
            len(bounds) != 2 or np.any(~np.isfinite(bounds))
            or bounds[0] <= 0 or bounds[0] >= bounds[1]
        ):
            raise ValueError(f"{name} bounds must be positive and increasing")
    kalman_start_pair = (
        float(initial_kalman_internal_observation_sd_deg),
        float(initial_kalman_process_sd_deg_sqrt_sec),
    )
    if not (
        kalman_internal_sd_bounds[0] <= kalman_start_pair[0]
        <= kalman_internal_sd_bounds[1]
        and kalman_process_bounds[0] <= kalman_start_pair[1]
        <= kalman_process_bounds[1]
    ):
        raise ValueError("Initial Kalman parameters must lie within their bounds")
    kalman_optimizer = str(kalman_optimizer).strip().lower().replace("_", "-")
    if kalman_optimizer not in {
        "shared-grid", "block-coordinate", "joint", "profile",
    }:
        raise ValueError(
            "kalman_optimizer must be shared-grid, block-coordinate, joint, "
            "or profile"
        )
    if kalman_optimizer == "profile":
        kalman_optimizer = "joint"
    kalman_grid_size = int(kalman_grid_size)
    if kalman_grid_size < 2:
        raise ValueError("kalman_grid_size must be at least two")
    kalman_n_jobs = int(kalman_n_jobs)
    if kalman_n_jobs == 0:
        raise ValueError("kalman_n_jobs cannot be zero")
    preprocess_n_jobs = int(preprocess_n_jobs)
    if preprocess_n_jobs == 0:
        raise ValueError("preprocess_n_jobs cannot be zero")

    transition_args = {
        "min_tracking_probability": float(min_tracking_probability),
        "hard_state_probability": float(hard_state_probability),
        "max_gap_sec": float(max_gap_sec),
        "latency_spread_ms": float(latency_spread_ms),
    }
    fixed = {name: [] for name in MODEL_ORDER}
    prepared = {}
    kalman_prepared = {}
    cache_configuration = json.dumps(_artifact_json_value({
        "spatial_evidence": "shared-center-q-v1",
        "grid_shape": grid_shape,
        "prior_mean_px": prior_mean_px,
        "prior_sd_deg": prior_sd_deg,
        "threshold_sd_points": threshold_sd_points,
        "reward_rate_scale": reward_rate_scale,
        "initial_positive_learning_rate": initial_positive_learning_rate,
        "initial_negative_learning_rate": initial_negative_learning_rate,
        "eligibility_time_constant_sec": eligibility_time_constant_sec,
        "refractory_period_sec": refractory_period_sec,
        "initial_reward_probability": initial_reward_probability,
        "kalman_start_pair": kalman_start_pair,
    }), sort_keys=True, separators=(",", ":"))
    fixed_cache = (
        dataset.setdefault("_fixed_value_belief_cache", {})
        if bool(reuse_fixed_beliefs) else {}
    )

    def build_fixed_session(session):
        sid = session["session_id"]
        cache_key = (str(sid), cache_configuration)
        if cache_key in fixed_cache:
            return cache_key, fixed_cache[cache_key], True
        no_learning = vallearn.build_no_learning_belief(
            session["ex"], session["steps"], session["events"],
            grid_shape=grid_shape, prior_mean_px=prior_mean_px,
            prior_sd_deg=prior_sd_deg,
        )
        ideal = rewlearn.build_ideal_reward_belief(
            session["ex"], session["steps"], session["events"],
            grid_shape=grid_shape, prior_mean_px=prior_mean_px,
            prior_sd_deg=prior_sd_deg,
            threshold_sd_points=threshold_sd_points,
            reward_rate_scale=reward_rate_scale,
        )
        ideal["name"] = "ideal_observer"
        rw = vallearn.build_rescorla_wagner_belief(
            session["ex"], session["steps"], session["events"],
            grid_shape=grid_shape, prior_mean_px=prior_mean_px,
            prior_sd_deg=prior_sd_deg,
            learning_rate=initial_positive_learning_rate,
            negative_learning_rate=initial_negative_learning_rate,
            eligibility_time_constant_sec=eligibility_time_constant_sec,
            refractory_period_sec=refractory_period_sec,
            initial_reward_probability=initial_reward_probability,
            return_prepared=True,
        )
        rw_prepared = rw.pop("_rw_prepared")
        kalman = vallearn.build_positive_event_kalman_belief(
            session["ex"], session["steps"], session["events"],
            grid_shape=grid_shape, prior_mean_px=prior_mean_px,
            prior_sd_deg=prior_sd_deg,
            internal_observation_sd_deg=kalman_start_pair[0],
            process_sd_deg_sqrt_sec=kalman_start_pair[1],
            eligibility_time_constant_sec=eligibility_time_constant_sec,
            refractory_period_sec=refractory_period_sec,
            return_prepared=True,
        )
        result = {
            "no_learning": no_learning,
            "ideal_observer": ideal,
            "rescorla_wagner": rw,
            "positive_event_kalman": kalman,
            "rw_prepared": rw_prepared,
            "kalman_prepared": kalman.pop("_kalman_prepared"),
        }
        return cache_key, result, False

    print(f"Preparing fixed beliefs: 0/{len(sessions)}", end="", flush=True)
    built_by_index = {}
    if preprocess_n_jobs == 1:
        for index, session in enumerate(sessions):
            cache_key, result, reused = build_fixed_session(session)
            fixed_cache[cache_key] = result
            built_by_index[index] = result
            status = "cached" if reused else "built"
            print(
                f"\rPreparing fixed beliefs: {index+1}/{len(sessions)} "
                f"({status})", end="", flush=True,
            )
    else:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        preprocess_workers = (
            preprocess_n_jobs if preprocess_n_jobs > 0
            else max(1, int(os.cpu_count() or 1))
        )
        with ThreadPoolExecutor(max_workers=preprocess_workers) as executor:
            futures = {
                executor.submit(build_fixed_session, session): index
                for index, session in enumerate(sessions)
            }
            completed = 0
            for future in as_completed(futures):
                index = futures[future]
                cache_key, result, reused = future.result()
                fixed_cache[cache_key] = result
                built_by_index[index] = result
                completed += 1
                status = "cached" if reused else "built"
                print(
                    f"\rPreparing fixed beliefs: {completed}/{len(sessions)} "
                    f"({status})", end="", flush=True,
                )
    print()
    for index, session in enumerate(sessions):
        sid = session["session_id"]
        result = built_by_index[index]
        for name in MODEL_ORDER:
            fixed[name].append(result[name])
        prepared[sid] = result["rw_prepared"]
        kalman_prepared[sid] = result["kalman_prepared"]
    resolved_rw_engine = (
        "numba" if (
            rw_engine == "numba"
            or (rw_engine == "auto" and vallearn._rw_value_only_numba_kernel is not None)
        ) else "numpy"
    )
    if resolved_rw_engine == "numba":
        # Compile once in the main thread. Subsequent session workers reuse the
        # compiled, GIL-free kernel rather than racing on first invocation.
        session = sessions[0]
        sid = session["session_id"]
        vallearn.build_rescorla_wagner_belief(
            session["ex"], session["steps"], session["events"],
            grid_shape=grid_shape, prior_mean_px=prior_mean_px,
            prior_sd_deg=prior_sd_deg,
            learning_rate=initial_positive_learning_rate,
            negative_learning_rate=initial_negative_learning_rate,
            eligibility_time_constant_sec=eligibility_time_constant_sec,
            refractory_period_sec=refractory_period_sec,
            initial_reward_probability=initial_reward_probability,
            store_snapshot_beliefs=False, store_belief_diagnostics=False,
            value_only=True, prepared=prepared[sid], engine="numba",
        )
    print(f"RW candidate engine: {resolved_rw_engine}")

    tables = {
        name: _concat_transition_tables(results, sessions, transition_args)
        for name, results in fixed.items()
    }
    key_columns = ["session_id", "trial", "step", "step_onset_abs", "switch_direction"]
    reference_keys = pd.MultiIndex.from_frame(tables["rescorla_wagner"][key_columns])
    for name in ("no_learning", "ideal_observer", "positive_event_kalman"):
        if not pd.MultiIndex.from_frame(tables[name][key_columns]).equals(reference_keys):
            raise RuntimeError(f"{name} transition rows do not align with RW")
    base = tables["rescorla_wagner"].copy()
    all_transition_count = len(base)
    risk_eligible = (
        np.isfinite(base["bout_age_sec"].to_numpy(dtype=float))
        & (base["bout_age_sec"].to_numpy(dtype=float) >= min_bout_age_sec)
    )
    base = base.loc[risk_eligible].reset_index(drop=True)
    if base.empty:
        raise ValueError("No transitions remain after the minimum bout-age rule")
    if min_bout_age_sec > 0:
        print(
            f"Bout-age risk set >= {min_bout_age_sec:g} s: "
            f"retained {len(base):,}/{all_transition_count:,} transitions"
        )
    outcome = base["soft_switch_probability"].to_numpy(float)
    raw_weights = base["transition_weight"].to_numpy(float)
    weights = _session_weight_vector(base, session_weighting)
    duration = base["transition_duration_sec"].to_numpy(float)
    uncertainty = base["sensory_sd_other_deg"].to_numpy(float)
    controls = base.loc[:, vallearn.SWITCH_CONTROL_COLUMNS].to_numpy(float)
    fixed_advantage = {
        name: table.loc[
            risk_eligible, "value_advantage_other_minus_current"
        ].to_numpy(float)
        for name, table in tables.items()
    }

    # Candidate learning rates change only the RW value trajectory. All HMM
    # transition probabilities, sensory variables, gaze geometry, and latency
    # windows are fixed, so cache the linear latency operator and directional
    # row mapping once instead of rebuilding complete transition tables.
    rw_reference = tables["rescorla_wagner"]
    rw_fast_context = []
    for session, result in zip(sessions, fixed["rescorla_wagner"]):
        sid = session["session_id"]
        steps = result["steps"].reset_index(drop=True)
        step_keys = pd.MultiIndex.from_frame(steps[["trial", "step"]])
        if step_keys.has_duplicates:
            raise RuntimeError(f"RW step keys are duplicated in {sid}")
        selected_rows = np.flatnonzero(
            rw_reference["session_id"].astype(str).eq(str(sid)).to_numpy()
        )
        selected = rw_reference.iloc[selected_rows]
        transition_keys = pd.MultiIndex.from_frame(selected[["trial", "step"]])
        step_position = step_keys.get_indexer(transition_keys)
        if np.any(step_position < 0):
            raise RuntimeError(f"RW transition rows do not map to steps in {sid}")
        direction_sign = np.where(
            selected["switch_direction"].astype(str).eq("TLeft_to_TRight"),
            -1.0, 1.0,
        )
        rw_fast_context.append({
            "session_id": sid,
            "alignment": vallearn._build_latency_value_alignment(
                steps, latency_spread_ms
            ),
            "reference_rows": selected_rows,
            "step_position": step_position,
            "direction_sign": direction_sign,
        })

    def candidate_advantage_from_results(results):
        values = np.full(len(rw_reference), np.nan, dtype=float)
        for result, context in zip(results, rw_fast_context):
            raw = result["steps"][
                "belief_value_delta_left_minus_right"
            ].to_numpy(dtype=float)
            aligned = vallearn._apply_latency_value_alignment(
                raw, context["alignment"]
            )
            values[context["reference_rows"]] = (
                context["direction_sign"]
                * aligned[context["step_position"]]
            )
        return values

    initial_fast_advantage = candidate_advantage_from_results(
        fixed["rescorla_wagner"]
    )
    expected_initial_advantage = rw_reference[
        "value_advantage_other_minus_current"
    ].to_numpy(dtype=float)
    if not np.allclose(
        initial_fast_advantage, expected_initial_advantage,
        rtol=1e-10, atol=1e-12, equal_nan=True,
    ):
        maximum_error = float(np.nanmax(np.abs(
            initial_fast_advantage-expected_initial_advantage
        )))
        raise RuntimeError(
            "Fast RW latency path does not match the full transition path "
            f"(maximum error {maximum_error:g})"
        )

    def rate_key(pair):
        return tuple(float(np.round(value, 9)) for value in pair)

    start_pair = rate_key((
        initial_positive_learning_rate, initial_negative_learning_rate
    ))

    def build_candidate_session(session, pair):
        sid = session["session_id"]
        return vallearn.build_rescorla_wagner_belief(
            session["ex"], session["steps"], session["events"],
            grid_shape=grid_shape, prior_mean_px=prior_mean_px,
            prior_sd_deg=prior_sd_deg,
            learning_rate=pair[0], negative_learning_rate=pair[1],
            eligibility_time_constant_sec=eligibility_time_constant_sec,
            refractory_period_sec=refractory_period_sec,
            initial_reward_probability=initial_reward_probability,
            store_snapshot_beliefs=False,
            store_belief_diagnostics=False,
            value_only=True,
            prepared=prepared[sid],
            engine=rw_engine,
        )

    def build_candidate_values(pair):
        pair = rate_key(pair)
        if pair == start_pair:
            return fixed_advantage["rescorla_wagner"]
        if rw_n_jobs == 1:
            results = [
                build_candidate_session(session, pair) for session in sessions
            ]
        else:
            try:
                from joblib import Parallel, delayed
            except ImportError as exc:
                raise ImportError("Parallel RW sessions require joblib") from exc
            results = Parallel(n_jobs=rw_n_jobs, prefer="threads")(
                delayed(build_candidate_session)(session, pair)
                for session in sessions
            )
        values = candidate_advantage_from_results(results)
        return values[risk_eligible]

    def kalman_key(pair):
        return tuple(float(np.round(value, 9)) for value in pair)

    kalman_start_pair = kalman_key(kalman_start_pair)

    def build_kalman_candidate_session(session, pair):
        sid = session["session_id"]
        return vallearn.build_positive_event_kalman_belief(
            session["ex"], session["steps"], session["events"],
            grid_shape=grid_shape, prior_mean_px=prior_mean_px,
            prior_sd_deg=prior_sd_deg,
            internal_observation_sd_deg=pair[0],
            process_sd_deg_sqrt_sec=pair[1],
            eligibility_time_constant_sec=eligibility_time_constant_sec,
            refractory_period_sec=refractory_period_sec,
            store_belief_diagnostics=False, value_only=True,
            prepared=kalman_prepared[sid],
        )

    def build_kalman_candidate_values(pair):
        pair = kalman_key(pair)
        if pair == kalman_start_pair:
            return fixed_advantage["positive_event_kalman"]
        if kalman_n_jobs == 1:
            results = [
                build_kalman_candidate_session(session, pair)
                for session in sessions
            ]
        else:
            try:
                from joblib import Parallel, delayed
            except ImportError as exc:
                raise ImportError(
                    "Parallel Kalman sessions require joblib"
                ) from exc
            results = Parallel(n_jobs=kalman_n_jobs, prefer="threads")(
                delayed(build_kalman_candidate_session)(session, pair)
                for session in sessions
            )
        values = candidate_advantage_from_results(results)
        return values[risk_eligible]

    initial_fast_kalman = candidate_advantage_from_results(
        fixed["positive_event_kalman"]
    )
    expected_initial_kalman = tables["positive_event_kalman"][
        "value_advantage_other_minus_current"
    ].to_numpy(dtype=float)
    if not np.allclose(
        initial_fast_kalman, expected_initial_kalman,
        rtol=1e-10, atol=1e-12, equal_nan=True,
    ):
        maximum_error = float(np.nanmax(np.abs(
            initial_fast_kalman-expected_initial_kalman
        )))
        raise RuntimeError(
            "Fast Kalman latency path does not match the full transition path "
            f"(maximum error {maximum_error:g})"
        )

    def positive_axis(bounds, start, size):
        axis = np.geomspace(bounds[0], bounds[1], int(size))
        distance = np.abs(np.log(axis)-np.log(float(start)))
        axis[int(np.argmin(distance))] = float(start)
        return np.sort(np.unique(np.clip(axis, bounds[0], bounds[1])))

    shared_alpha_pairs = None
    shared_candidate_cache = None
    if alpha_optimizer == "shared-grid":
        positive_alpha_axis = positive_axis(
            positive_bounds, start_pair[0], alpha_grid_size
        )
        negative_alpha_axis = positive_axis(
            negative_bounds, start_pair[1], alpha_grid_size
        )
        shared_alpha_pairs = [
            rate_key((positive, negative))
            for positive in positive_alpha_axis
            for negative in negative_alpha_axis
        ]
        shared_candidate_cache = {}
        for position, pair in enumerate(shared_alpha_pairs, start=1):
            values = build_candidate_values(pair)
            # Candidate matrices can be large across a full animal. Float32
            # storage is sufficient for the value field and halves cache RAM;
            # fitting operations promote values as needed.
            shared_candidate_cache[pair] = np.asarray(values, dtype=np.float32)
            print(
                f"\rBuilding shared RW candidates: {position}/"
                f"{len(shared_alpha_pairs)}", end="", flush=True,
            )
        print()

    shared_kalman_pairs = None
    shared_kalman_candidate_cache = None
    if kalman_optimizer == "shared-grid":
        observation_axis = positive_axis(
            kalman_internal_sd_bounds, kalman_start_pair[0], kalman_grid_size
        )
        process_axis = positive_axis(
            kalman_process_bounds, kalman_start_pair[1], kalman_grid_size
        )
        shared_kalman_pairs = [
            kalman_key((observation, process))
            for observation in observation_axis for process in process_axis
        ]
        shared_kalman_candidate_cache = {}
        for position, pair in enumerate(shared_kalman_pairs, start=1):
            shared_kalman_candidate_cache[pair] = np.asarray(
                build_kalman_candidate_values(pair), dtype=np.float32
            )
            print(
                f"\rBuilding shared Kalman candidates: {position}/"
                f"{len(shared_kalman_pairs)}", end="", flush=True,
            )
        print()

    cv_unit = str(cv_unit).strip().lower()
    if cv_unit not in {"session", "date"}:
        raise ValueError("cv_unit must be 'session' or 'date'")
    group_column = "session_id" if cv_unit == "session" else "date"
    groups = np.asarray(sorted(base[group_column].astype(str).unique()))
    if len(groups) < 2:
        raise ValueError(f"At least two {cv_unit} groups are required")
    n_folds = min(int(n_folds), len(groups))
    shuffled = groups.copy()
    np.random.default_rng(int(seed)).shuffle(shuffled)
    folds = [part for part in np.array_split(shuffled, n_folds) if len(part)]

    def fit_one_fold(fold_number, heldout_groups):
        test = base[group_column].astype(str).isin(heldout_groups).to_numpy()
        train = ~test
        control_mean = np.average(controls[train], axis=0, weights=weights[train])
        control_sd = np.sqrt(np.average(
            (controls[train] - control_mean) ** 2, axis=0, weights=weights[train]
        ))
        control_sd[~np.isfinite(control_sd) | (control_sd < 1e-12)] = 1.0
        controls_z = (controls - control_mean) / control_sd
        uncertainty_reference = float(np.median(uncertainty[train]))
        uncertainty_ratio = uncertainty / uncertainty_reference

        def weighted_scale(values):
            mean = float(np.average(values[train], weights=weights[train]))
            sd = float(np.sqrt(np.average(
                (values[train] - mean) ** 2, weights=weights[train]
            )))
            return mean, (sd if np.isfinite(sd) and sd >= 1e-12 else 1.0)

        ideal_mean, ideal_sd = weighted_scale(fixed_advantage["ideal_observer"])

        def fit_hazard(values, initial_theta=None, use_reference_bounds=False):
            if value_scaling == "none":
                mean, sd = 0.0, 1.0
            elif value_scaling == "optimal_learner":
                mean, sd = ideal_mean, ideal_sd
            else:
                mean, sd = weighted_scale(values)
            values_z = (values - mean) / sd
            cb = numeric_cost_bounds
            gb = numeric_gamma_bounds
            if use_reference_bounds:
                cb = fold_cost_bounds
                gb = fold_gamma_bounds
            theta = vallearn._fit_switch_extension(
                "symmetric_sensory", values_z[train], uncertainty_ratio[train],
                outcome[train], weights[train], duration[train],
                threshold_smoothness, cb, gb, l2, maxiter,
                controls_z=controls_z[train], control_bounds=control_bounds,
                initial_theta=initial_theta,
            )
            rate = vallearn._switch_extension_rate(
                "symmetric_sensory", theta, values_z[test], uncertainty_ratio[test],
                threshold_smoothness, controls_z[test],
            )
            probability = np.clip(-np.expm1(-rate * duration[test]), 1e-9, 1-1e-9)
            training_rate = vallearn._switch_extension_rate(
                "symmetric_sensory", theta, values_z[train], uncertainty_ratio[train],
                threshold_smoothness, controls_z[train],
            )
            training_probability = np.clip(
                -np.expm1(-training_rate * duration[train]), 1e-9, 1-1e-9
            )
            training_nll = float(-np.sum(weights[train] * (
                outcome[train] * np.log(training_probability)
                + (1-outcome[train]) * np.log(1-training_probability)
            )) / np.sum(weights[train]))
            return theta, mean, sd, values_z, probability, training_nll

        # Fit the task-informed reference first. Its sensory attenuation can
        # then be held fixed for alternative learning rules within this fold.
        fold_cost_bounds = numeric_cost_bounds
        fold_gamma_bounds = numeric_gamma_bounds
        ideal_fit = fit_hazard(fixed_advantage["ideal_observer"])
        ideal_theta = ideal_fit[0]
        if gamma_from_ideal:
            fold_gamma_bounds = (float(ideal_theta[2]),) * 2
        if gamma_from_ideal:
            ideal_fit = fit_hazard(fixed_advantage["ideal_observer"], use_reference_bounds=True)
        no_fit = fit_hazard(
            fixed_advantage["no_learning"], use_reference_bounds=True
        )

        model_cache = {}
        profile_nll_cache = {}
        candidate_cache = {}

        def candidate_values(pair):
            pair = rate_key(pair)
            if shared_candidate_cache is not None:
                return shared_candidate_cache[pair]
            if pair not in candidate_cache:
                candidate_cache[pair] = build_candidate_values(pair)
            return candidate_cache[pair]

        def objective(pair):
            pair = rate_key(pair)
            if pair not in model_cache:
                warm = None
                if model_cache:
                    nearest = min(model_cache, key=lambda known:
                        (known[0]-pair[0])**2 + (known[1]-pair[1])**2)
                    warm = model_cache[nearest][0]
                model_cache[pair] = fit_hazard(
                    candidate_values(pair), initial_theta=warm,
                    use_reference_bounds=True,
                )
                profile_nll_cache[pair] = model_cache[pair][-1]
            return model_cache[pair][-1]

        if alpha_optimizer == "shared-grid":
            theta_cache = {}
            best_nll = np.inf
            best_fit = None
            selected_pair = None
            for pair in shared_alpha_pairs:
                warm = None
                if theta_cache:
                    nearest = min(theta_cache, key=lambda known:
                        (known[0]-pair[0])**2 + (known[1]-pair[1])**2)
                    warm = theta_cache[nearest]
                fitted = fit_hazard(
                    candidate_values(pair), initial_theta=warm,
                    use_reference_bounds=True,
                )
                theta_cache[pair] = fitted[0]
                profile_nll_cache[pair] = fitted[-1]
                if fitted[-1] < best_nll:
                    best_nll = fitted[-1]
                    best_fit = fitted
                    selected_pair = pair
            rw_fit = best_fit
            optimizer_success = True
        else:
            objective(start_pair)
            optimization_context = {}
            optimizer = vallearn._optimize_profile_learning_rates(
                objective, start_pair, (positive_bounds, negative_bounds),
                method=alpha_optimizer, maxiter=alpha_optimizer_maxiter,
                block_cycles=alpha_block_cycles, block_xatol=alpha_block_xatol,
                block_tol=alpha_block_tol,
                evaluation_context=optimization_context,
            )
            selected_pair = rate_key(optimizer.x)
            objective(selected_pair)
            optimizer_success = bool(optimizer.success)
            rw_fit = model_cache[selected_pair]

        kalman_model_cache = {}
        kalman_profile_nll_cache = {}
        kalman_candidate_cache = {}

        def kalman_candidate_values(pair):
            pair = kalman_key(pair)
            if shared_kalman_candidate_cache is not None:
                return shared_kalman_candidate_cache[pair]
            if pair not in kalman_candidate_cache:
                kalman_candidate_cache[pair] = build_kalman_candidate_values(pair)
            return kalman_candidate_cache[pair]

        def kalman_objective_pair(pair):
            pair = kalman_key(pair)
            if pair not in kalman_model_cache:
                warm = None
                if kalman_model_cache:
                    nearest = min(
                        kalman_model_cache,
                        key=lambda known: (
                            (np.log(known[0])-np.log(pair[0]))**2
                            +(np.log(known[1])-np.log(pair[1]))**2
                        ),
                    )
                    warm = kalman_model_cache[nearest][0]
                kalman_model_cache[pair] = fit_hazard(
                    kalman_candidate_values(pair), initial_theta=warm,
                    use_reference_bounds=True,
                )
                kalman_profile_nll_cache[pair] = kalman_model_cache[pair][-1]
            return kalman_model_cache[pair][-1]

        if kalman_optimizer == "shared-grid":
            best_kalman_nll = np.inf
            kalman_fit = None
            selected_kalman_pair = None
            for pair in shared_kalman_pairs:
                kalman_objective_pair(pair)
                fitted = kalman_model_cache[pair]
                if fitted[-1] < best_kalman_nll:
                    best_kalman_nll = fitted[-1]
                    kalman_fit = fitted
                    selected_kalman_pair = pair
            kalman_optimizer_success = True
        else:
            kalman_log_start = np.log(np.asarray(kalman_start_pair, dtype=float))
            kalman_log_bounds = tuple(
                (np.log(bounds[0]), np.log(bounds[1]))
                for bounds in (kalman_internal_sd_bounds, kalman_process_bounds)
            )

            def kalman_log_objective(log_pair):
                return kalman_objective_pair(np.exp(np.asarray(log_pair, dtype=float)))

            kalman_log_objective(kalman_log_start)
            kalman_optimizer_result = vallearn._optimize_profile_learning_rates(
                kalman_log_objective, kalman_log_start, kalman_log_bounds,
                method=kalman_optimizer, maxiter=kalman_optimizer_maxiter,
                block_cycles=kalman_block_cycles,
                block_xatol=kalman_block_xatol,
                block_tol=kalman_block_tol,
            )
            selected_kalman_pair = kalman_key(
                np.exp(np.asarray(kalman_optimizer_result.x, dtype=float))
            )
            kalman_objective_pair(selected_kalman_pair)
            kalman_fit = kalman_model_cache[selected_kalman_pair]
            kalman_optimizer_success = bool(kalman_optimizer_result.success)

        fit_by_model = {
            "no_learning": no_fit,
            "ideal_observer": ideal_fit,
            "rescorla_wagner": rw_fit,
            "positive_event_kalman": kalman_fit,
        }
        test_indices = np.flatnonzero(test)
        prediction_rows, parameter_rows = [], []
        for model_name, fitted in fit_by_model.items():
            theta, mean, sd, values_z, probability, training_nll = fitted
            current = base.loc[test, [
                "session_id", "date", "block", "trial", "step",
                "step_onset_abs", "switch_direction", "hard_switch",
                "hard_transition_available", "bout_age_sec",
                "target_visibility",
                "true_reward_closeness_advantage_other_deg",
                "sensory_sd_other_deg", "gaze_error_tracked_deg",
                "gaze_distance_other_deg",
                "latency_aligned_target_separation_deg",
                "latency_aligned_target_ambiguity",
                "latency_aligned_trial_time_sec",
            ]].copy()
            current["model"] = model_name
            current["fold"] = fold_number
            current["outcome"] = outcome[test]
            current["raw_weight"] = raw_weights[test]
            current["weight"] = weights[test]
            current["duration_sec"] = duration[test]
            current["value_advantage_z"] = values_z[test]
            current["cv_probability"] = probability
            prediction_rows.append(current)
            row = {
                "model": model_name, "fold": fold_number,
                "heldout_groups": ", ".join(map(str, heldout_groups)),
                "rw_positive_learning_rate": selected_pair[0] if model_name == "rescorla_wagner" else np.nan,
                "rw_negative_learning_rate": selected_pair[1] if model_name == "rescorla_wagner" else np.nan,
                "kalman_internal_observation_sd_deg": selected_kalman_pair[0] if model_name == "positive_event_kalman" else np.nan,
                "kalman_process_sd_deg_sqrt_sec": selected_kalman_pair[1] if model_name == "positive_event_kalman" else np.nan,
                "training_nll": training_nll,
                "advantage_mean": mean, "advantage_sd": sd,
                "value_scaling": value_scaling,
                "sensory_sd_reference_deg": uncertainty_reference,
                "baseline_rate_per_s": float(np.exp(theta[0])),
                "beta_switch_value": float(theta[1]),
                "sensory_gamma": float(theta[2]),
                "alpha_optimizer_success": optimizer_success if model_name == "rescorla_wagner" else np.nan,
                "alpha_optimizer_n_evaluations": len(profile_nll_cache) if model_name == "rescorla_wagner" else 0,
                "kalman_optimizer_success": kalman_optimizer_success if model_name == "positive_event_kalman" else np.nan,
                "kalman_optimizer_n_evaluations": len(kalman_profile_nll_cache) if model_name == "positive_event_kalman" else 0,
            }
            for column, value in zip(vallearn.SWITCH_CONTROL_COLUMNS, theta[3:]):
                row[f"beta_{column}"] = float(value)
            for column, value in zip(vallearn.SWITCH_CONTROL_COLUMNS, control_mean):
                row[f"{column}_mean"] = float(value)
            for column, value in zip(vallearn.SWITCH_CONTROL_COLUMNS, control_sd):
                row[f"{column}_sd"] = float(value)
            parameter_rows.append(row)
        profile_rows = [
            {
                "fold": fold_number,
                "rw_positive_learning_rate": pair[0],
                "rw_negative_learning_rate": pair[1],
                "training_nll": nll,
            }
            for pair, nll in profile_nll_cache.items()
        ]
        kalman_profile_rows = [
            {
                "fold": fold_number,
                "kalman_internal_observation_sd_deg": pair[0],
                "kalman_process_sd_deg_sqrt_sec": pair[1],
                "training_nll": nll,
            }
            for pair, nll in kalman_profile_nll_cache.items()
        ]
        return prediction_rows, parameter_rows, profile_rows, kalman_profile_rows

    fold_jobs = list(enumerate(folds, start=1))
    if int(n_jobs) == 1:
        fold_results = []
        for position, job in enumerate(fold_jobs, start=1):
            fold_results.append(fit_one_fold(*job))
            print(f"Across-session folds finished: {position}/{len(fold_jobs)}")
    else:
        try:
            from joblib import Parallel, delayed
        except ImportError as exc:
            raise ImportError("Parallel folds require joblib") from exc
        fold_results = Parallel(n_jobs=int(n_jobs), prefer="threads")(
            delayed(fit_one_fold)(*job) for job in fold_jobs
        )
        print(f"Across-session folds finished: {len(fold_jobs)}/{len(fold_jobs)}")

    predictions = pd.concat([
        table for result in fold_results for table in result[0]
    ], ignore_index=True)
    parameters = pd.DataFrame([
        row for result in fold_results for row in result[1]
    ])
    profile = pd.DataFrame([
        row for result in fold_results for row in result[2]
    ])
    kalman_profile = pd.DataFrame([
        row for result in fold_results for row in result[3]
    ])
    metric_rows = []
    for model_name, current in predictions.groupby("model", sort=False):
        y = current["outcome"].to_numpy(float)
        p = current["cv_probability"].to_numpy(float)
        w = current["weight"].to_numpy(float)
        nll = float(-np.sum(w * (y*np.log(p) + (1-y)*np.log(1-p))) / np.sum(w))
        brier = float(np.average((p-y)**2, weights=w))
        hard = current["hard_transition_available"].to_numpy(bool)
        ap, auc, n_switch, n_stay = vallearn._hard_transition_metrics(
            current.loc[hard, "hard_switch"], p[hard]
        )
        metric_rows.append({
            "model": model_name, "cv_nll": nll, "cv_brier": brier,
            "hard_switch_average_precision": ap,
            "hard_switch_roc_auc": auc,
            "n_hard_switch": n_switch, "n_hard_stay": n_stay,
            "n_sessions": current["session_id"].nunique(),
            "n_transitions": len(current),
        })
    metrics = pd.DataFrame(metric_rows)
    baseline = metrics.set_index("model").loc["no_learning"]
    metrics["delta_nll_vs_no_learning"] = metrics["cv_nll"] - baseline["cv_nll"]
    metrics["nll_gain_bits_vs_no_learning"] = (
        baseline["cv_nll"] - metrics["cv_nll"]
    ) / np.log(2)
    metrics["delta_brier_vs_no_learning"] = metrics["cv_brier"] - baseline["cv_brier"]
    return {
        "metrics": metrics.sort_values("cv_nll").reset_index(drop=True),
        "fold_parameters": parameters,
        "alpha_profile": profile,
        "kalman_profile": kalman_profile,
        "predictions": predictions,
        "fixed_models": fixed,
        "config": {
            "grid_shape": grid_shape, "n_folds": len(folds), "seed": int(seed),
            "cv_unit": cv_unit, "session_weighting": session_weighting,
            "value_scaling": value_scaling,
            "switch_link": "symmetric_log_hazard",
            "gamma_bounds": gamma_bounds,
            "prior_mean_px": prior_mean_px,
            "prior_sd_deg": float(prior_sd_deg),
            "threshold_sd_points": float(threshold_sd_points),
            "reward_rate_scale": float(reward_rate_scale),
            "initial_positive_learning_rate": float(
                initial_positive_learning_rate
            ),
            "initial_negative_learning_rate": float(
                initial_negative_learning_rate
            ),
            "positive_learning_rate_bounds": positive_bounds,
            "negative_learning_rate_bounds": negative_bounds,
            "eligibility_time_constant_sec": float(eligibility_time_constant_sec),
            "refractory_period_sec": float(refractory_period_sec),
            "initial_reward_probability": initial_reward_probability,
            "min_tracking_probability": float(min_tracking_probability),
            "hard_state_probability": float(hard_state_probability),
            "max_gap_sec": float(max_gap_sec),
            "latency_spread_ms": float(latency_spread_ms),
            "min_bout_age_sec": min_bout_age_sec,
            "control_bounds": tuple(map(float, control_bounds)),
            "control_columns": vallearn.SWITCH_CONTROL_COLUMNS,
            "l2": float(l2), "maxiter": int(maxiter),
            "alpha_optimizer": str(alpha_optimizer),
            "alpha_optimizer_maxiter": int(alpha_optimizer_maxiter),
            "alpha_block_cycles": int(alpha_block_cycles),
            "alpha_block_xatol": float(alpha_block_xatol),
            "alpha_block_tol": float(alpha_block_tol),
            "alpha_grid_size": int(alpha_grid_size),
            "rw_n_jobs": int(rw_n_jobs),
            "rw_engine": resolved_rw_engine,
            "n_jobs": int(n_jobs),
            "preprocess_n_jobs": int(preprocess_n_jobs),
            "reuse_fixed_beliefs": bool(reuse_fixed_beliefs),
            "initial_kalman_internal_observation_sd_deg": kalman_start_pair[0],
            "initial_kalman_process_sd_deg_sqrt_sec": kalman_start_pair[1],
            "kalman_internal_observation_sd_deg_bounds": kalman_internal_sd_bounds,
            "kalman_process_sd_deg_sqrt_sec_bounds": kalman_process_bounds,
            "kalman_optimizer": kalman_optimizer,
            "kalman_optimizer_maxiter": int(kalman_optimizer_maxiter),
            "kalman_block_cycles": int(kalman_block_cycles),
            "kalman_block_xatol": float(kalman_block_xatol),
            "kalman_block_tol": float(kalman_block_tol),
            "kalman_grid_size": int(kalman_grid_size),
            "kalman_n_jobs": int(kalman_n_jobs),
        },
    }


def across_session_artifact_path(output_root, dataset, *, tag="vl1"):
    """Return the canonical artifact path for one animal/date selection."""
    animal = str(dataset["animal"]).strip().lower()
    start = sessionio.normalize_date(dataset["date_from"])[:10]
    stop = sessionio.normalize_date(dataset["date_to"])[:10]
    tag = str(tag).strip().replace(" ", "_")
    if not tag:
        raise ValueError("tag cannot be empty")
    return (
        Path(output_root).expanduser().resolve()
        / f"value_learning_{animal}_{start}_to_{stop}_{tag}.joblib"
    )


def _artifact_json_value(value):
    if isinstance(value, dict):
        return {
            str(key): _artifact_json_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_artifact_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_artifact_json_value(item) for item in value.tolist()]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value


def _across_session_fingerprint(animal, manifest, configuration):
    payload = {
        "animal": str(animal),
        "sessions": manifest.loc[:, [
            column for column in (
                "session_id", "date", "block", "n_trials", "n_steps",
                "n_reward_events", "raw_file",
            ) if column in manifest
        ]].to_dict(orient="records"),
        "configuration": configuration,
    }
    encoded = json.dumps(
        _artifact_json_value(payload), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_across_session_fit(model_result):
    required = {
        "metrics", "fold_parameters", "alpha_profile", "predictions",
        "fixed_models", "config",
    }
    missing = sorted(required.difference(model_result))
    if missing:
        raise ValueError("Across-session fit is missing: " + ", ".join(missing))
    predictions = model_result["predictions"]
    required_prediction_columns = {
        "model", "session_id", "fold", "outcome", "weight",
        "duration_sec", "cv_probability",
    }
    missing = sorted(required_prediction_columns.difference(predictions.columns))
    if missing:
        raise ValueError("Fit predictions are missing: " + ", ".join(missing))
    probability = predictions["cv_probability"].to_numpy(dtype=float)
    if (
        len(probability) == 0 or np.any(~np.isfinite(probability))
        or np.any((probability <= 0) | (probability >= 1))
    ):
        raise ValueError("Held-out probabilities must be finite and inside (0, 1)")
    observed_models = set(predictions["model"].astype(str).unique())
    missing_models = sorted(set(MODEL_ORDER).difference(observed_models))
    if missing_models:
        raise ValueError("Fit predictions omit models: " + ", ".join(missing_models))


def save_across_session_fit(
    model_result, dataset, path, *, overwrite=False, compress=3,
):
    """Atomically save a validated across-session fit artifact."""
    _validate_across_session_fit(model_result)
    path = Path(path).expanduser().resolve()
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Artifact already exists: {path}. Set overwrite=True to replace it."
        )
    manifest = dataset["summary"].copy().reset_index(drop=True)
    fingerprint = _across_session_fingerprint(
        dataset["animal"], manifest, model_result["config"]
    )
    artifact = {
        "schema": ACROSS_SESSION_ARTIFACT_SCHEMA,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "animal": dataset["animal"],
        "date_from": dataset["date_from"],
        "date_to": dataset["date_to"],
        "session_manifest": manifest,
        "selection_failures": dataset.get("failures", pd.DataFrame()).copy(),
        "fit_fingerprint": fingerprint,
        "fit_diagnostics": model_result["metrics"].copy(),
        "model_result": model_result,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import joblib
    except ImportError as exc:
        raise ImportError("Saving the fit requires joblib") from exc
    handle, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=path.parent
    )
    os.close(handle)
    temporary_path = Path(temporary_name)
    try:
        joblib.dump(artifact, temporary_path, compress=int(compress))
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


def load_across_session_fit(path, *, expected_animal=None):
    """Load and validate an across-session fit artifact."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        import joblib
    except ImportError as exc:
        raise ImportError("Loading the fit requires joblib") from exc
    artifact = joblib.load(path)
    if artifact.get("schema") != ACROSS_SESSION_ARTIFACT_SCHEMA:
        raise ValueError(f"Unsupported artifact schema in {path}")
    if (
        expected_animal is not None
        and str(artifact.get("animal")).lower()
        != vallearn._normalize_animal(expected_animal)
    ):
        raise ValueError("Saved artifact belongs to a different animal")
    _validate_across_session_fit(artifact["model_result"])
    expected_fingerprint = _across_session_fingerprint(
        artifact["animal"], artifact["session_manifest"],
        artifact["model_result"]["config"],
    )
    if artifact.get("fit_fingerprint") != expected_fingerprint:
        raise ValueError("Artifact configuration/session fingerprint is invalid")
    artifact["path"] = path
    return artifact


def plot_across_session_fit(fit):
    """Plot pooled and block-level held-out improvement over no learning."""
    metrics = fit["metrics"].set_index("model").reindex(MODEL_ORDER)
    predictions = fit["predictions"]
    colors = {"no_learning": "#D55E00", "ideal_observer": "#0072B2",
              "rescorla_wagner": "#009E73",
              "positive_event_kalman": "#AA4499"}
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    names = list(MODEL_ORDER)
    axes[0].bar(names, metrics["cv_nll"], color=[colors[x] for x in names])
    axes[0].set_ylabel("held-out weighted NLL")
    axes[1].bar(names, metrics["cv_brier"], color=[colors[x] for x in names])
    axes[1].set_ylabel("held-out weighted Brier score")
    session_rows = []
    for (sid, model), current in predictions.groupby(["session_id", "model"]):
        y = current["outcome"].to_numpy(float)
        p = current["cv_probability"].to_numpy(float)
        w = current["weight"].to_numpy(float)
        nll = -np.sum(w*(y*np.log(p)+(1-y)*np.log(1-p))) / np.sum(w)
        session_rows.append({"session_id": sid, "model": model, "nll": nll})
    session_metrics = pd.DataFrame(session_rows).pivot(
        index="session_id", columns="model", values="nll"
    )
    for model in ("ideal_observer", "rescorla_wagner", "positive_event_kalman"):
        axes[2].scatter(
            np.repeat(model, len(session_metrics)),
            session_metrics["no_learning"] - session_metrics[model],
            color=colors[model], alpha=.65, s=28,
        )
    axes[2].axhline(0, color="black", lw=.8)
    axes[2].set_ylabel("block NLL improvement over no learning")
    for axis in axes[:2]:
        axis.tick_params(axis="x", rotation=20)
        axis.grid(axis="y", alpha=.2)
    axes[2].grid(axis="y", alpha=.2)
    return figure, axes, session_metrics


def across_session_r2_table(fit):
    """Return pooled and session-level held-out weighted Efron R-squared.

    The outcome is the soft HMM posterior switch probability.  Efron's R2 is
    one minus the weighted squared prediction error divided by the weighted
    squared error of a constant prediction equal to the corresponding observed
    mean.  Thus zero matches that constant benchmark and negative values are
    possible for genuinely held-out predictions.
    """
    predictions = fit["predictions"]
    required = {"model", "session_id", "outcome", "cv_probability", "weight"}
    missing = sorted(required.difference(predictions.columns))
    if missing:
        raise ValueError("Fit predictions are missing: " + ", ".join(missing))

    def summarize(current, scope, session_id=None):
        y = current["outcome"].to_numpy(dtype=float)
        p = current["cv_probability"].to_numpy(dtype=float)
        w = current["weight"].to_numpy(dtype=float)
        valid = (
            np.isfinite(y) & np.isfinite(p) & np.isfinite(w) & (w > 0)
        )
        y, p, w = y[valid], p[valid], w[valid]
        if len(y) == 0:
            return None
        observed_mean = float(np.average(y, weights=w))
        squared_error = float(np.sum(w * (y - p) ** 2))
        null_squared_error = float(np.sum(w * (y - observed_mean) ** 2))
        r_squared = (
            1.0 - squared_error / null_squared_error
            if null_squared_error > 0 else np.nan
        )
        return {
            "scope": scope,
            "session_id": session_id,
            "model": str(current["model"].iloc[0]),
            "weighted_r2": r_squared,
            "observed_mean": observed_mean,
            "weighted_squared_error": squared_error,
            "null_weighted_squared_error": null_squared_error,
            "exposure": float(np.sum(w)),
            "n_transitions": int(len(y)),
        }

    rows = []
    for _, current in predictions.groupby("model", sort=False):
        row = summarize(current, "pooled")
        if row is not None:
            rows.append(row)
    for (session_id, _), current in predictions.groupby(
        ["session_id", "model"], sort=False
    ):
        row = summarize(current, "session", str(session_id))
        if row is not None:
            rows.append(row)
    return pd.DataFrame(rows)


def plot_across_session_r2(fit):
    """Plot pooled and session-level held-out weighted Efron R-squared."""
    table = across_session_r2_table(fit)
    pooled = table.loc[table["scope"].eq("pooled")].set_index("model")
    sessions = table.loc[table["scope"].eq("session")].copy()
    colors = {
        "no_learning": "#D55E00", "ideal_observer": "#0072B2",
        "rescorla_wagner": "#009E73", "positive_event_kalman": "#AA4499",
    }
    names = [name for name in MODEL_ORDER if name in pooled.index]
    figure, axes = plt.subplots(
        1, 2, figsize=(10.5, 4.2), constrained_layout=True
    )
    axes[0].bar(
        names, pooled.loc[names, "weighted_r2"],
        color=[colors[name] for name in names],
    )
    axes[0].set_title("Pooled held-out fit")
    axes[0].set_ylabel(r"weighted Efron $R^2$")

    rng = np.random.default_rng(0)
    for position, name in enumerate(names):
        values = sessions.loc[
            sessions["model"].eq(name), "weighted_r2"
        ].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        jitter = rng.uniform(-0.12, 0.12, size=len(values))
        axes[1].scatter(
            position + jitter, values, color=colors[name], alpha=.55, s=24,
            edgecolors="none",
        )
        if len(values):
            axes[1].plot(
                [position - .22, position + .22],
                [np.median(values), np.median(values)],
                color="black", lw=2,
            )
    axes[1].set_xticks(range(len(names)), names)
    axes[1].set_title("Individual sessions")
    axes[1].set_ylabel(r"weighted Efron $R^2$")
    axes[1].text(
        .02, .02, "black bars: medians", transform=axes[1].transAxes,
        fontsize=9, va="bottom",
    )
    for axis in axes:
        axis.axhline(0, color="black", lw=.8, ls="--")
        axis.tick_params(axis="x", rotation=20)
        axis.grid(axis="y", alpha=.2)
    return figure, axes, table


def across_session_bout_r2_table(fit):
    """Aggregate held-out predictions within confident HMM tracking bouts.

    Bouts are contiguous intervals for which a hard TLeft or TRight previous
    state is available. A target change, trial boundary, uncertain interval,
    or temporal gap starts a new bout. Soft observed and predicted switch mass
    are summed and divided by posterior exposure time to estimate each bout's
    observed and predicted switch hazard.
    """
    cache = fit.setdefault("_diagnostic_cache", {})
    cached = cache.get("bout_r2_table_v1")
    if cached is not None:
        return cached[0].copy(), cached[1].copy()
    predictions = fit["predictions"]
    required = {
        "model", "session_id", "trial", "step", "step_onset_abs",
        "switch_direction", "hard_transition_available", "outcome",
        "cv_probability", "weight", "duration_sec",
    }
    missing = sorted(required.difference(predictions.columns))
    if missing:
        raise ValueError("Fit predictions are missing: " + ", ".join(missing))
    keys = ["session_id", "trial", "step", "switch_direction"]
    reference = predictions.loc[
        predictions["model"].astype(str).eq("no_learning")
        & predictions["hard_transition_available"].fillna(False),
        [*keys, "step_onset_abs"],
    ].copy()
    if reference.empty:
        raise ValueError("No confident hard-state intervals define HMM bouts")
    if reference.duplicated(keys).any():
        raise RuntimeError("Confident HMM transition keys are not unique")
    reference = reference.sort_values(
        ["session_id", "trial", "step_onset_abs", "step"], kind="stable"
    ).reset_index(drop=True)
    max_gap_sec = float(fit.get("config", {}).get("max_gap_sec", .1))
    same_session = reference["session_id"].eq(reference["session_id"].shift())
    same_trial = reference["trial"].eq(reference["trial"].shift())
    same_target = reference["switch_direction"].eq(
        reference["switch_direction"].shift()
    )
    gap = reference["step_onset_abs"].diff().to_numpy(dtype=float)
    step_gap = pd.to_numeric(reference["step"], errors="coerce").diff().to_numpy(
        dtype=float
    )
    continuous = (
        same_session.to_numpy() & same_trial.to_numpy()
        & same_target.to_numpy() & np.isfinite(gap)
        & (gap > 0) & (gap <= max_gap_sec)
        & np.isfinite(step_gap) & (step_gap == 1)
    )
    reference["bout_id"] = np.cumsum(~continuous).astype(int)
    lookup = reference.loc[:, [*keys, "bout_id"]]

    source_columns = [
        *keys, "outcome", "cv_probability", "weight", "duration_sec",
    ]
    bout_tables = []
    for model in MODEL_ORDER:
        current = predictions.loc[
            predictions["model"].astype(str).eq(model), source_columns
        ].merge(lookup, on=keys, how="inner", validate="many_to_one")
        valid = (
            np.isfinite(current["outcome"])
            & np.isfinite(current["cv_probability"])
            & np.isfinite(current["weight"]) & (current["weight"] > 0)
            & np.isfinite(current["duration_sec"])
            & (current["duration_sec"] > 0)
        )
        current = current.loc[valid].copy()
        current["observed_switch_mass"] = (
            current["weight"] * current["outcome"]
        )
        current["predicted_switch_mass"] = (
            current["weight"] * current["cv_probability"]
        )
        current["posterior_exposure_sec"] = (
            current["weight"] * current["duration_sec"]
        )
        group_columns = [
            "session_id", "trial", "switch_direction", "bout_id",
        ]
        grouped = current.groupby(
            group_columns, observed=True, sort=False
        ).agg(
            observed_switch_mass=("observed_switch_mass", "sum"),
            predicted_switch_mass=("predicted_switch_mass", "sum"),
            posterior_exposure=("weight", "sum"),
            posterior_exposure_sec=("posterior_exposure_sec", "sum"),
            n_intervals=("outcome", "size"),
        ).reset_index()
        grouped.insert(0, "model", model)
        bout_tables.append(grouped)
    bouts = pd.concat(bout_tables, ignore_index=True)
    bouts["observed_hazard_per_s"] = np.divide(
        bouts["observed_switch_mass"], bouts["posterior_exposure_sec"],
        out=np.full(len(bouts), np.nan),
        where=bouts["posterior_exposure_sec"].to_numpy(dtype=float) > 0,
    )
    bouts["predicted_hazard_per_s"] = np.divide(
        bouts["predicted_switch_mass"], bouts["posterior_exposure_sec"],
        out=np.full(len(bouts), np.nan),
        where=bouts["posterior_exposure_sec"].to_numpy(dtype=float) > 0,
    )

    def summarize(current, scope, session_id=None):
        y = current["observed_hazard_per_s"].to_numpy(dtype=float)
        p = current["predicted_hazard_per_s"].to_numpy(dtype=float)
        valid_values = np.isfinite(y) & np.isfinite(p)
        y, p = y[valid_values], p[valid_values]
        if len(y) == 0:
            return None
        observed_mean = float(np.mean(y))
        squared_error = float(np.sum((y - p) ** 2))
        null_squared_error = float(np.sum((y - observed_mean) ** 2))
        variance_tolerance = np.finfo(float).eps * max(
            1.0, float(np.sum(y ** 2))
        )
        return {
            "scope": scope,
            "session_id": session_id,
            "model": str(current["model"].iloc[0]),
            "bout_r2": (
                1.0 - squared_error / null_squared_error
                if null_squared_error > variance_tolerance else np.nan
            ),
            "observed_mean_hazard_per_s": observed_mean,
            "squared_error": squared_error,
            "null_squared_error": null_squared_error,
            "n_bouts": int(len(y)),
        }

    metric_rows = []
    for _, current in bouts.groupby("model", sort=False):
        row = summarize(current, "pooled")
        if row is not None:
            metric_rows.append(row)
    for (session_id, _), current in bouts.groupby(
        ["session_id", "model"], sort=False
    ):
        row = summarize(current, "session", str(session_id))
        if row is not None:
            metric_rows.append(row)
    metrics = pd.DataFrame(metric_rows)
    cache["bout_r2_table_v1"] = (metrics.copy(), bouts.copy())
    return metrics, bouts


def plot_across_session_bout_r2(fit):
    """Plot pooled and session-level R2 for switch hazard per HMM bout."""
    metrics, bouts = across_session_bout_r2_table(fit)
    pooled = metrics.loc[metrics["scope"].eq("pooled")].set_index("model")
    sessions = metrics.loc[metrics["scope"].eq("session")].copy()
    colors = {
        "no_learning": "#D55E00", "ideal_observer": "#0072B2",
        "rescorla_wagner": "#009E73", "positive_event_kalman": "#AA4499",
    }
    names = [name for name in MODEL_ORDER if name in pooled.index]
    figure, axes = plt.subplots(
        1, 2, figsize=(10.5, 4.2), constrained_layout=True
    )
    axes[0].bar(
        names, pooled.loc[names, "bout_r2"],
        color=[colors[name] for name in names],
    )
    axes[0].set_title("Pooled confident HMM bouts")
    axes[0].set_ylabel(r"bout switch-hazard $R^2$")
    rng = np.random.default_rng(0)
    for position, name in enumerate(names):
        values = sessions.loc[
            sessions["model"].eq(name), "bout_r2"
        ].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        jitter = rng.uniform(-.12, .12, size=len(values))
        axes[1].scatter(
            position + jitter, values, color=colors[name], alpha=.55, s=24,
            edgecolors="none",
        )
        if len(values):
            axes[1].plot(
                [position-.22, position+.22],
                [np.median(values), np.median(values)],
                color="black", lw=2,
            )
    axes[1].set_xticks(range(len(names)), names)
    axes[1].set_title("Individual sessions")
    axes[1].set_ylabel(r"bout switch-hazard $R^2$")
    axes[1].text(
        .02, .02, "black bars: medians", transform=axes[1].transAxes,
        fontsize=9, va="bottom",
    )
    for axis in axes:
        axis.axhline(0, color="black", lw=.8, ls="--")
        axis.tick_params(axis="x", rotation=20)
        axis.grid(axis="y", alpha=.2)
    return figure, axes, metrics, bouts


def _raw_transition_weight_lookup_from_fixed_results(results, sessions):
    """Recover unscaled directional posterior risk mass for older fits."""
    output = []
    required = {
        "trial", "step", "choice_xi_LL", "choice_xi_LR",
        "choice_xi_RL", "choice_xi_RR",
    }
    for session, result in zip(sessions, results):
        steps = result["steps"]
        missing = sorted(required.difference(steps.columns))
        if missing:
            raise ValueError(
                "Saved HMM steps cannot reconstruct raw transition weights; "
                "missing: " + ", ".join(missing)
            )
        common = pd.DataFrame({
            "session_id": session["session_id"],
            "trial": steps["trial"].to_numpy(),
            "step": steps["step"].to_numpy(),
        })
        left = common.copy()
        left["switch_direction"] = "TLeft_to_TRight"
        left["raw_weight"] = (
            steps["choice_xi_LL"].to_numpy(dtype=float)
            + steps["choice_xi_LR"].to_numpy(dtype=float)
        )
        right = common.copy()
        right["switch_direction"] = "TRight_to_TLeft"
        right["raw_weight"] = (
            steps["choice_xi_RL"].to_numpy(dtype=float)
            + steps["choice_xi_RR"].to_numpy(dtype=float)
        )
        output.extend((left, right))
    return pd.concat(output, ignore_index=True)


def _ensure_raw_prediction_weights(fit, dataset):
    predictions = fit["predictions"]
    if "raw_weight" in predictions:
        return
    if dataset is None:
        raise ValueError(
            "This fit predates saved raw transition weights. Pass "
            "dataset=value_sessions to reconstruct trial switch counts "
            "without refitting."
        )
    sessions = list(dataset["sessions"])
    fixed = fit["fixed_models"]["no_learning"]
    if len(fixed) != len(sessions):
        raise ValueError("Dataset sessions do not match the fitted beliefs")
    keys = ["session_id", "trial", "step", "switch_direction"]
    lookup = _raw_transition_weight_lookup_from_fixed_results(fixed, sessions)
    if lookup.duplicated(keys).any():
        raise RuntimeError("Raw transition-weight lookup contains duplicate keys")
    predictions["raw_weight"] = np.nan
    for model in MODEL_ORDER:
        selected = predictions["model"].astype(str).eq(model)
        current = predictions.loc[selected, keys].merge(
            lookup, on=keys, how="left", validate="many_to_one"
        )
        predictions.loc[selected, "raw_weight"] = current[
            "raw_weight"
        ].to_numpy(dtype=float)


def across_session_trial_count_r2_table(fit, *, dataset=None):
    """Aggregate soft observed and held-out predicted switch counts by trial."""
    _ensure_raw_prediction_weights(fit, dataset)
    cache = fit.setdefault("_diagnostic_cache", {})
    cached = cache.get("trial_count_r2_table_v1")
    if cached is not None:
        return cached[0].copy(), cached[1].copy()
    predictions = fit["predictions"]
    required = {
        "model", "session_id", "trial", "outcome", "cv_probability",
        "raw_weight", "fold",
    }
    missing = sorted(required.difference(predictions.columns))
    if missing:
        raise ValueError("Fit predictions are missing: " + ", ".join(missing))
    selected = predictions.loc[:, list(required)].copy()
    valid = (
        np.isfinite(selected["outcome"])
        & np.isfinite(selected["cv_probability"])
        & np.isfinite(selected["raw_weight"])
        & (selected["raw_weight"] > 0)
    )
    selected = selected.loc[valid].copy()
    selected["observed_switch_count"] = (
        selected["raw_weight"] * selected["outcome"]
    )
    selected["predicted_switch_count"] = (
        selected["raw_weight"] * selected["cv_probability"]
    )
    trials = selected.groupby(
        ["model", "session_id", "trial", "fold"],
        observed=True, sort=False
    ).agg(
        observed_switch_count=("observed_switch_count", "sum"),
        predicted_switch_count=("predicted_switch_count", "sum"),
        posterior_risk_exposure=("raw_weight", "sum"),
        n_intervals=("outcome", "size"),
    ).reset_index()

    def summarize(current, scope, session_id=None):
        y = current["observed_switch_count"].to_numpy(dtype=float)
        p = current["predicted_switch_count"].to_numpy(dtype=float)
        valid_values = np.isfinite(y) & np.isfinite(p)
        y, p = y[valid_values], p[valid_values]
        if len(y) == 0:
            return None
        observed_mean = float(np.mean(y))
        squared_error = float(np.sum((y-p)**2))
        null_squared_error = float(np.sum((y-observed_mean)**2))
        variance_tolerance = np.finfo(float).eps * max(
            1.0, float(np.sum(y**2))
        )
        return {
            "scope": scope,
            "session_id": session_id,
            "model": str(current["model"].iloc[0]),
            "trial_count_r2": (
                1.0-squared_error/null_squared_error
                if null_squared_error > variance_tolerance else np.nan
            ),
            "observed_mean_switch_count": observed_mean,
            "squared_error": squared_error,
            "null_squared_error": null_squared_error,
            "n_trials": int(len(y)),
        }

    rows = []
    for _, current in trials.groupby("model", sort=False):
        row = summarize(current, "pooled")
        if row is not None:
            rows.append(row)
    for (session_id, _), current in trials.groupby(
        ["session_id", "model"], sort=False
    ):
        row = summarize(current, "session", str(session_id))
        if row is not None:
            rows.append(row)
    metrics = pd.DataFrame(rows)
    cache["trial_count_r2_table_v1"] = (metrics.copy(), trials.copy())
    return metrics, trials


def plot_across_session_trial_count_r2(fit, *, dataset=None):
    """Plot pooled and session-level R2 for expected switch count per trial."""
    metrics, trials = across_session_trial_count_r2_table(
        fit, dataset=dataset
    )
    pooled = metrics.loc[metrics["scope"].eq("pooled")].set_index("model")
    sessions = metrics.loc[metrics["scope"].eq("session")].copy()
    colors = {
        "no_learning": "#D55E00", "ideal_observer": "#0072B2",
        "rescorla_wagner": "#009E73", "positive_event_kalman": "#AA4499",
    }
    names = [name for name in MODEL_ORDER if name in pooled.index]
    figure, axes = plt.subplots(
        1, 2, figsize=(10.5, 4.2), constrained_layout=True
    )
    axes[0].bar(
        names, pooled.loc[names, "trial_count_r2"],
        color=[colors[name] for name in names],
    )
    axes[0].set_title("Pooled held-out trials")
    axes[0].set_ylabel(r"trial switch-count $R^2$")
    rng = np.random.default_rng(0)
    for position, name in enumerate(names):
        values = sessions.loc[
            sessions["model"].eq(name), "trial_count_r2"
        ].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        jitter = rng.uniform(-.12, .12, size=len(values))
        axes[1].scatter(
            position+jitter, values, color=colors[name], alpha=.55, s=24,
            edgecolors="none",
        )
        if len(values):
            axes[1].plot(
                [position-.22, position+.22],
                [np.median(values), np.median(values)],
                color="black", lw=2,
            )
    axes[1].set_xticks(range(len(names)), names)
    axes[1].set_title("Individual sessions")
    axes[1].set_ylabel(r"trial switch-count $R^2$")
    axes[1].text(
        .02, .02, "black bars: medians", transform=axes[1].transAxes,
        fontsize=9, va="bottom",
    )
    for axis in axes:
        axis.axhline(0, color="black", lw=.8, ls="--")
        axis.tick_params(axis="x", rotation=20)
        axis.grid(axis="y", alpha=.2)
    return figure, axes, metrics, trials


ORACLE_MEASURED_COLUMNS = (
    "target_visibility",
    "true_reward_closeness_advantage_other_deg",
    "sensory_sd_other_deg",
    "gaze_error_tracked_deg",
    "gaze_distance_other_deg",
    "latency_aligned_target_separation_deg",
    "latency_aligned_target_ambiguity",
    "latency_aligned_trial_time_sec",
    "bout_age_sec",
)


def _oracle_reference_predictions(fit, dataset):
    """Return no-learning rows with all measured oracle predictors attached."""
    predictions = fit["predictions"]
    reference = predictions.loc[
        predictions["model"].astype(str).eq("no_learning")
    ].copy()
    missing = [
        column for column in ORACLE_MEASURED_COLUMNS
        if column not in reference.columns
    ]
    if not missing:
        return reference
    if dataset is None:
        raise ValueError(
            "This fit predates saved oracle predictors. Pass "
            "dataset=value_sessions to reconstruct them without refitting."
        )
    sessions = list(dataset["sessions"])
    fixed = fit["fixed_models"]["no_learning"]
    if len(fixed) != len(sessions):
        raise ValueError("Dataset sessions do not match the fitted beliefs")
    config = fit.get("config", {})
    transition_args = {
        "min_tracking_probability": float(
            config.get("min_tracking_probability", .5)
        ),
        "hard_state_probability": float(
            config.get("hard_state_probability", .9)
        ),
        "max_gap_sec": float(config.get("max_gap_sec", .1)),
        "latency_spread_ms": float(config.get("latency_spread_ms", 25.0)),
    }
    transitions = _concat_transition_tables(fixed, sessions, transition_args)
    keys = ["session_id", "trial", "step", "switch_direction"]
    absent = sorted(set(missing).difference(transitions.columns))
    if absent:
        raise ValueError(
            "Reconstructed transitions omit oracle predictors: "
            + ", ".join(absent)
        )
    lookup = transitions.loc[:, [*keys, *missing]]
    if lookup.duplicated(keys).any():
        raise RuntimeError("Oracle predictor lookup contains duplicate keys")
    return reference.merge(lookup, on=keys, how="left", validate="one_to_one")


def _legacy_session_fold_lookup(fit, reference):
    """Recover session-level CV folds from old fit artifacts."""
    sessions = reference.loc[:, ["session_id"]].drop_duplicates().copy()
    sessions["session_id"] = sessions["session_id"].astype(str)
    sessions["date"] = sessions["session_id"].str.slice(0, 10)
    sessions["fold"] = np.nan

    if "fold" in reference.columns:
        known = reference.loc[
            reference["fold"].notna(), ["session_id", "fold"]
        ].drop_duplicates()
        conflicts = known.groupby("session_id")["fold"].nunique(dropna=False)
        if (conflicts > 1).any():
            raise RuntimeError("A saved session is assigned to multiple CV folds")
        known = known.drop_duplicates("session_id").set_index("session_id")["fold"]
        sessions["fold"] = sessions["session_id"].map(known)

    parameters = fit.get("fold_parameters")
    config = fit.get("config", {})
    cv_unit = str(config.get("cv_unit", "session")).strip().lower()
    if isinstance(parameters, pd.DataFrame) and {
        "fold", "heldout_groups"
    }.issubset(parameters.columns):
        assignments = {}
        for row in parameters.loc[:, ["fold", "heldout_groups"]].drop_duplicates().itertuples(index=False):
            if pd.isna(row.fold) or pd.isna(row.heldout_groups):
                continue
            groups = {
                item.strip() for item in str(row.heldout_groups).split(",")
                if item.strip()
            }
            for group in groups:
                previous = assignments.get(group)
                if previous is not None and previous != row.fold:
                    raise RuntimeError(
                        f"Held-out group {group} is assigned to multiple folds"
                    )
                assignments[group] = row.fold
        group_values = sessions["date"] if cv_unit == "date" else sessions["session_id"]
        recovered = group_values.map(assignments)
        sessions["fold"] = sessions["fold"].fillna(recovered)

    if sessions["fold"].isna().any():
        # Earliest artifacts may not have stored heldout_groups. Recreate the
        # exact split from the saved seed and the groups represented in this fit.
        group_values = sessions["date"] if cv_unit == "date" else sessions["session_id"]
        groups = np.asarray(sorted(group_values.astype(str).unique()))
        n_folds = min(int(config.get("n_folds", 5)), len(groups))
        if n_folds < 2:
            raise ValueError("Cannot reconstruct CV folds from fewer than two groups")
        shuffled = groups.copy()
        np.random.default_rng(int(config.get("seed", 2026))).shuffle(shuffled)
        assignments = {
            str(group): fold_number
            for fold_number, part in enumerate(
                np.array_split(shuffled, n_folds), start=1
            )
            for group in part
        }
        recovered = group_values.astype(str).map(assignments)
        sessions["fold"] = sessions["fold"].fillna(recovered)
    if sessions["fold"].isna().any():
        missing = sessions.loc[sessions["fold"].isna(), "session_id"].tolist()
        raise ValueError("Could not recover CV folds for: " + ", ".join(missing))
    return sessions.loc[:, ["session_id", "fold"]]


def _fill_legacy_fold_column(table, session_folds):
    table = table.copy()
    if "fold" not in table.columns:
        return table.merge(
            session_folds, on="session_id", how="left", validate="many_to_one"
        )
    if table["fold"].isna().any():
        table = table.merge(
            session_folds.rename(columns={"fold": "_recovered_fold"}),
            on="session_id", how="left", validate="many_to_one",
        )
        table["fold"] = table["fold"].fillna(table.pop("_recovered_fold"))
    return table


def _trial_oracle_feature_table(fit, dataset, trial_counts):
    reference = _oracle_reference_predictions(fit, dataset)
    session_folds = _legacy_session_fold_lookup(fit, reference)
    reference = _fill_legacy_fold_column(reference, session_folds)
    trial_counts = _fill_legacy_fold_column(trial_counts, session_folds)
    if reference["fold"].isna().any() or trial_counts["fold"].isna().any():
        raise ValueError("Could not recover every held-out fold for oracle analysis")
    keys = ["session_id", "trial", "fold"]
    valid_weight = (
        np.isfinite(reference["raw_weight"])
        & (reference["raw_weight"] > 0)
    )
    reference = reference.loc[valid_weight].copy()
    reference["weighted_duration"] = (
        reference["raw_weight"] * reference["duration_sec"]
    )
    grouped = reference.groupby(keys, observed=True, sort=False)
    features = grouped.agg(
        posterior_risk_exposure=("raw_weight", "sum"),
        posterior_risk_exposure_sec=("weighted_duration", "sum"),
        n_intervals=("outcome", "size"),
        target_visibility=("target_visibility", "median"),
    )
    continuous = [
        column for column in ORACLE_MEASURED_COLUMNS
        if column != "target_visibility"
    ]
    for column in continuous:
        values = reference[column].to_numpy(dtype=float)
        weight = reference["raw_weight"].to_numpy(dtype=float)
        valid = np.isfinite(values) & np.isfinite(weight) & (weight > 0)
        temporary = reference.loc[valid, keys].copy()
        temporary["w"] = weight[valid]
        temporary["wx"] = weight[valid]*values[valid]
        temporary["wx2"] = weight[valid]*(values[valid]**2)
        moments = temporary.groupby(
            keys, observed=True, sort=False
        )[["w", "wx", "wx2"]].sum()
        mean = moments["wx"]/moments["w"]
        variance = np.maximum(moments["wx2"]/moments["w"]-mean**2, 0.0)
        features[f"{column}_mean"] = mean.reindex(features.index)
        features[f"{column}_sd"] = np.sqrt(variance).reindex(features.index)
    features = features.reset_index()
    observed = trial_counts.loc[
        trial_counts["model"].astype(str).eq("no_learning"),
        [*keys, "observed_switch_count"],
    ]
    output = observed.merge(features, on=keys, how="left", validate="one_to_one")
    model_counts = trial_counts.pivot(
        index=keys, columns="model", values="predicted_switch_count"
    ).rename(columns=lambda name: f"prediction_{name}").reset_index()
    return output.merge(model_counts, on=keys, how="left", validate="one_to_one")


def _weighted_r2_value(outcome, prediction, weight=None):
    outcome = np.asarray(outcome, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if weight is None:
        weight = np.ones(len(outcome), dtype=float)
    else:
        weight = np.asarray(weight, dtype=float)
    valid = (
        np.isfinite(outcome) & np.isfinite(prediction)
        & np.isfinite(weight) & (weight > 0)
    )
    outcome, prediction, weight = (
        outcome[valid], prediction[valid], weight[valid]
    )
    if len(outcome) == 0:
        return np.nan
    mean = float(np.average(outcome, weights=weight))
    residual = float(np.sum(weight*(outcome-prediction)**2))
    null = float(np.sum(weight*(outcome-mean)**2))
    tolerance = np.finfo(float).eps*max(
        1.0, float(np.sum(weight*outcome**2))
    )
    return 1.0-residual/null if null > tolerance else np.nan


def _trial_count_reliability_ceiling(table, min_repetitions):
    """Estimate single-trial repeatability with a one-way random-effects ICC."""
    min_repetitions = int(min_repetitions)
    if min_repetitions < 2:
        raise ValueError("min_repetitions must be at least two")
    current = table.loc[
        np.isfinite(table["observed_switch_count"])
        & np.isfinite(table["target_visibility"]),
        ["session_id", "target_visibility", "observed_switch_count"],
    ].copy()
    group_keys = ["session_id", "target_visibility"]
    sizes = current.groupby(group_keys, observed=True).size()
    retained = sizes.loc[sizes >= min_repetitions].index
    if len(retained) < 2:
        return {
            "reliability_ceiling": np.nan, "n_repetition_groups": len(retained),
            "n_repeated_trials": 0, "min_repetitions": min_repetitions,
            "method": "one-way random-effects ICC(1,1)",
        }
    index = pd.MultiIndex.from_frame(current[group_keys])
    current = current.loc[index.isin(retained)].copy()
    grouped = current.groupby(group_keys, observed=True)[
        "observed_switch_count"
    ]
    count = grouped.size().to_numpy(dtype=float)
    mean = grouped.mean().to_numpy(dtype=float)
    values = current["observed_switch_count"].to_numpy(dtype=float)
    grand = float(np.mean(values))
    ss_between = float(np.sum(count*(mean-grand)**2))
    group_mean = grouped.transform("mean").to_numpy(dtype=float)
    ss_within = float(np.sum((values-group_mean)**2))
    n_groups = len(count)
    n_total = int(np.sum(count))
    df_between = n_groups-1
    df_within = n_total-n_groups
    if df_between <= 0 or df_within <= 0:
        ceiling = np.nan
    else:
        ms_between = ss_between/df_between
        ms_within = ss_within/df_within
        effective_n = (
            n_total-np.sum(count**2)/n_total
        )/df_between
        denominator = ms_between+(effective_n-1)*ms_within
        ceiling = (
            (ms_between-ms_within)/denominator
            if denominator > 0 else np.nan
        )
        if np.isfinite(ceiling):
            ceiling = float(np.clip(ceiling, 0.0, 1.0))
    return {
        "reliability_ceiling": ceiling,
        "n_repetition_groups": int(n_groups),
        "n_repeated_trials": int(n_total),
        "min_repetitions": min_repetitions,
        "method": "one-way random-effects ICC(1,1)",
    }


def across_session_trial_oracle_analysis(
    fit, *, dataset=None, max_iter=150, max_leaf_nodes=31,
    min_samples_leaf=20, l2_regularization=1.0,
    min_repetitions=6, random_state=2026,
):
    """Compare trial-count models with a flexible measured-information oracle."""
    cache_key = (
        "trial_oracle_v3", int(max_iter), int(max_leaf_nodes),
        int(min_samples_leaf), float(l2_regularization),
        int(min_repetitions), int(random_state),
    )
    cache = fit.setdefault("_diagnostic_cache", {})
    cached = cache.get(cache_key)
    if cached is not None:
        return tuple(item.copy() if hasattr(item, "copy") else dict(item)
                     for item in cached)
    _, trial_counts = across_session_trial_count_r2_table(
        fit, dataset=dataset
    )
    table = _trial_oracle_feature_table(fit, dataset, trial_counts)
    outcome = table["observed_switch_count"].to_numpy(dtype=float)
    folds = table["fold"].to_numpy()
    excluded = {
        "session_id", "trial", "fold", "observed_switch_count",
        *[f"prediction_{name}" for name in MODEL_ORDER],
    }
    feature_columns = [
        column for column in table.columns if column not in excluded
    ]
    features = table.loc[:, feature_columns].to_numpy(dtype=float)
    constant_prediction = np.full(len(table), np.nan, dtype=float)
    oracle_prediction = np.full(len(table), np.nan, dtype=float)
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor
    except ImportError as exc:
        raise ImportError(
            "The flexible oracle requires scikit-learn"
        ) from exc
    oracle_fit_rows = []
    for fold in pd.unique(folds):
        test = folds == fold
        train = ~test & np.isfinite(outcome)
        if np.sum(train) < 20 or not np.any(test):
            continue
        constant_prediction[test] = float(np.mean(outcome[train]))
        estimator = HistGradientBoostingRegressor(
            loss="poisson", learning_rate=.05, max_iter=int(max_iter),
            max_leaf_nodes=int(max_leaf_nodes),
            min_samples_leaf=int(min_samples_leaf),
            l2_regularization=float(l2_regularization),
            early_stopping=True, validation_fraction=.15,
            random_state=int(random_state),
        )
        estimator.fit(features[train], outcome[train])
        oracle_prediction[test] = np.maximum(
            estimator.predict(features[test]), 0.0
        )
        oracle_fit_rows.append({
            "fold": fold, "n_iterations": int(estimator.n_iter_),
            "early_stopping": bool(estimator.do_early_stopping_),
            "n_features": int(estimator.n_features_in_),
        })
    table["prediction_constant_rate"] = constant_prediction
    table["prediction_flexible_oracle"] = oracle_prediction
    comparison_rows = [{
        "model": "constant_rate",
        "trial_count_r2": _weighted_r2_value(outcome, constant_prediction),
        "kind": "baseline",
    }]
    for model in MODEL_ORDER:
        comparison_rows.append({
            "model": model,
            "trial_count_r2": _weighted_r2_value(
                outcome, table[f"prediction_{model}"]
            ),
            "kind": "learning_model",
        })
    comparison_rows.append({
        "model": "flexible_oracle",
        "trial_count_r2": _weighted_r2_value(outcome, oracle_prediction),
        "kind": "oracle",
    })
    comparison = pd.DataFrame(comparison_rows)
    reliability = _trial_count_reliability_ceiling(
        table, min_repetitions
    )
    feature_table = pd.DataFrame({"feature": feature_columns})
    oracle_fit_table = pd.DataFrame(oracle_fit_rows)
    result = (
        comparison, table, pd.DataFrame([reliability]), feature_table,
        oracle_fit_table,
    )
    cache[cache_key] = tuple(item.copy() for item in result)
    return result


def plot_across_session_trial_oracle(
    fit, *, dataset=None, max_iter=150, max_leaf_nodes=31,
    min_samples_leaf=20, l2_regularization=1.0,
    min_repetitions=6, random_state=2026, n_bins=10,
):
    """Plot trial-count R2 benchmarks and held-out count calibration."""
    comparison, table, reliability, features, oracle_fits = (
        across_session_trial_oracle_analysis(
            fit, dataset=dataset, max_iter=max_iter,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_regularization,
            min_repetitions=min_repetitions,
            random_state=random_state,
        )
    )
    colors = {
        "constant_rate": "#777777", "no_learning": "#D55E00",
        "ideal_observer": "#0072B2", "rescorla_wagner": "#009E73",
        "positive_event_kalman": "#AA4499",
        "flexible_oracle": "#CC79A7",
    }
    labels = {
        "constant_rate": "constant rate", "no_learning": "no learning",
        "ideal_observer": "ideal observer",
        "rescorla_wagner": "Rescorla-Wagner",
        "positive_event_kalman": "positive-event Kalman",
        "flexible_oracle": "flexible oracle",
    }
    names = comparison["model"].tolist()
    figure, axes = plt.subplots(
        1, 2, figsize=(13, 4.6), constrained_layout=True
    )
    axes[0].bar(
        range(len(names)), comparison["trial_count_r2"],
        color=[colors[name] for name in names],
    )
    axes[0].set_xticks(
        range(len(names)), [labels[name] for name in names], rotation=25,
        ha="right",
    )
    axes[0].axhline(0, color="black", lw=.8, ls="--")
    ceiling = float(reliability["reliability_ceiling"].iloc[0])
    if np.isfinite(ceiling):
        axes[0].axhline(
            ceiling, color="#6A3D9A", lw=2, ls=":",
            label=f"repeatability ceiling (ICC) = {ceiling:.3f}",
        )
        axes[0].legend(frameon=False, fontsize=9)
    axes[0].set_ylabel(r"held-out trial switch-count $R^2$")
    axes[0].set_title("Predictive benchmark")
    axes[0].grid(axis="y", alpha=.2)

    outcome = table["observed_switch_count"].to_numpy(dtype=float)
    plotted = [*MODEL_ORDER, "flexible_oracle"]
    extent = [0.0]
    for name in plotted:
        prediction = table[f"prediction_{name}"].to_numpy(dtype=float)
        valid = np.isfinite(outcome) & np.isfinite(prediction)
        if np.sum(valid) < int(n_bins):
            continue
        ranked = pd.Series(prediction[valid]).rank(method="first")
        bins = pd.qcut(ranked, q=min(int(n_bins), np.sum(valid)), labels=False)
        frame = pd.DataFrame({
            "observed": outcome[valid], "predicted": prediction[valid],
            "bin": bins,
        })
        summary = frame.groupby("bin", observed=True).mean()
        axes[1].plot(
            summary["predicted"], summary["observed"], marker="o", ms=4,
            lw=1.7, color=colors[name], label=labels[name],
        )
        extent.extend(summary[["predicted", "observed"]].to_numpy().ravel())
    maximum = float(np.nanmax(extent)) if len(extent) else 1.0
    axes[1].plot([0, maximum], [0, maximum], color="black", ls="--", lw=.9)
    axes[1].set_xlabel("held-out predicted switches per trial")
    axes[1].set_ylabel("observed posterior switches per trial")
    axes[1].set_title("Trial-count calibration")
    axes[1].grid(alpha=.2)
    axes[1].legend(frameon=False, fontsize=9)
    return (
        figure, axes, comparison, reliability, table, features, oracle_fits,
    )


def _interval_group_icc(table, min_repetitions):
    """Descriptive interval ICC within session/coherence/direction groups."""
    min_repetitions = int(min_repetitions)
    columns = [
        "session_id", "target_visibility", "switch_direction", "outcome",
    ]
    current = table.loc[:, columns].copy()
    current = current.loc[
        np.isfinite(current["target_visibility"])
        & np.isfinite(current["outcome"])
    ]
    group_keys = ["session_id", "target_visibility", "switch_direction"]
    sizes = current.groupby(group_keys, observed=True).size()
    retained = sizes.loc[sizes >= min_repetitions].index
    if len(retained) < 2:
        return {
            "interval_group_icc": np.nan,
            "n_repetition_groups": int(len(retained)),
            "n_intervals": 0, "min_repetitions": min_repetitions,
            "method": "one-way random-effects ICC(1,1)",
        }
    index = pd.MultiIndex.from_frame(current[group_keys])
    current = current.loc[index.isin(retained)].copy()
    grouped = current.groupby(group_keys, observed=True)["outcome"]
    count = grouped.size().to_numpy(dtype=float)
    mean = grouped.mean().to_numpy(dtype=float)
    values = current["outcome"].to_numpy(dtype=float)
    grand = float(np.mean(values))
    ss_between = float(np.sum(count*(mean-grand)**2))
    group_mean = grouped.transform("mean").to_numpy(dtype=float)
    ss_within = float(np.sum((values-group_mean)**2))
    n_groups, n_total = len(count), int(np.sum(count))
    df_between, df_within = n_groups-1, n_total-n_groups
    if df_between <= 0 or df_within <= 0:
        icc = np.nan
    else:
        ms_between = ss_between/df_between
        ms_within = ss_within/df_within
        effective_n = (
            n_total-np.sum(count**2)/n_total
        )/df_between
        denominator = ms_between+(effective_n-1)*ms_within
        icc = (
            (ms_between-ms_within)/denominator
            if denominator > 0 else np.nan
        )
        if np.isfinite(icc):
            icc = float(np.clip(icc, 0.0, 1.0))
    return {
        "interval_group_icc": icc,
        "n_repetition_groups": int(n_groups),
        "n_intervals": n_total, "min_repetitions": min_repetitions,
        "method": "one-way random-effects ICC(1,1)",
    }


def across_session_interval_oracle_analysis(
    fit, *, dataset=None, max_iter=150, max_leaf_nodes=31,
    min_samples_leaf=40, l2_regularization=1.0,
    min_repetitions=6, max_training_rows=250_000,
    random_state=2026,
):
    """Cross-fit a flexible oracle on unaggregated directional intervals."""
    cache_key = (
        "interval_oracle_v1", int(max_iter), int(max_leaf_nodes),
        int(min_samples_leaf), float(l2_regularization),
        int(min_repetitions), int(max_training_rows), int(random_state),
    )
    cache = fit.setdefault("_diagnostic_cache", {})
    cached = cache.get(cache_key)
    if cached is not None:
        return tuple(
            item.copy() if hasattr(item, "copy") else dict(item)
            for item in cached
        )
    _ensure_raw_prediction_weights(fit, dataset)
    reference = _oracle_reference_predictions(fit, dataset)
    session_folds = _legacy_session_fold_lookup(fit, reference)
    reference = _fill_legacy_fold_column(reference, session_folds)
    keys = ["session_id", "trial", "step", "switch_direction"]
    table = reference.loc[:, [
        *keys, "fold", "outcome", "weight", "raw_weight", "duration_sec",
        "cv_probability",
        *ORACLE_MEASURED_COLUMNS,
    ]].copy()
    table = table.rename(columns={"cv_probability": "prediction_no_learning"})
    predictions = fit["predictions"]
    for model in ("ideal_observer", "rescorla_wagner", "positive_event_kalman"):
        lookup = predictions.loc[
            predictions["model"].astype(str).eq(model),
            [*keys, "cv_probability"],
        ].rename(columns={"cv_probability": f"prediction_{model}"})
        if lookup.duplicated(keys).any():
            raise RuntimeError(f"{model} interval predictions contain duplicate keys")
        table = table.merge(lookup, on=keys, how="left", validate="one_to_one")
    table["switch_direction_rightward"] = table[
        "switch_direction"
    ].astype(str).eq("TLeft_to_TRight").astype(float)
    feature_columns = [
        "raw_weight", "duration_sec", "switch_direction_rightward",
        *ORACLE_MEASURED_COLUMNS,
    ]
    outcome = table["outcome"].to_numpy(dtype=float)
    weight = table["weight"].to_numpy(dtype=float)
    folds = table["fold"].to_numpy()
    features = table.loc[:, feature_columns].to_numpy(dtype=float)
    # HistGradientBoosting treats NaNs as missing values, but rejects +/-inf.
    # Preserve such rows and let the estimator use its native missing-value
    # routing instead of silently dropping intervals from the comparison.
    features[~np.isfinite(features)] = np.nan
    valid_base = (
        np.isfinite(outcome) & np.isfinite(weight) & (weight > 0)
        & np.isfinite(folds)
    )
    constant_prediction = np.full(len(table), np.nan)
    oracle_prediction = np.full(len(table), np.nan)
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor
    except ImportError as exc:
        raise ImportError(
            "The flexible interval oracle requires scikit-learn"
        ) from exc
    rng = np.random.default_rng(int(random_state))
    fit_rows = []
    for fold in pd.unique(folds[np.isfinite(folds)]):
        test = valid_base & (folds == fold)
        train = valid_base & (folds != fold)
        train_indices = np.flatnonzero(train)
        if len(train_indices) < 20 or not np.any(test):
            continue
        constant_prediction[test] = float(np.average(
            outcome[train], weights=weight[train]
        ))
        if len(train_indices) > int(max_training_rows):
            fitted_indices = rng.choice(
                train_indices, size=int(max_training_rows), replace=False
            )
        else:
            fitted_indices = train_indices
        estimator = HistGradientBoostingRegressor(
            loss="squared_error", learning_rate=.05, max_iter=int(max_iter),
            max_leaf_nodes=int(max_leaf_nodes),
            min_samples_leaf=int(min_samples_leaf),
            l2_regularization=float(l2_regularization),
            early_stopping=True, validation_fraction=.15,
            random_state=int(random_state)+int(fold),
        )
        estimator.fit(
            features[fitted_indices], outcome[fitted_indices],
            sample_weight=weight[fitted_indices],
        )
        oracle_prediction[test] = np.clip(
            estimator.predict(features[test]), 0.0, 1.0
        )
        fit_rows.append({
            "fold": fold, "n_training_rows_available": len(train_indices),
            "n_training_rows_used": len(fitted_indices),
            "n_heldout_rows": int(np.sum(test)),
            "n_iterations": int(estimator.n_iter_),
            "early_stopping": bool(estimator.do_early_stopping_),
            "n_features": int(estimator.n_features_in_),
        })
    table["prediction_constant_rate"] = constant_prediction
    table["prediction_flexible_oracle"] = oracle_prediction
    comparison_rows = [{
        "model": "constant_rate",
        "weighted_r2": _weighted_r2_value(
            outcome, constant_prediction, weight
        ),
        "kind": "baseline",
    }]
    for model in MODEL_ORDER:
        comparison_rows.append({
            "model": model,
            "weighted_r2": _weighted_r2_value(
                outcome, table[f"prediction_{model}"], weight
            ),
            "kind": "learning_model",
        })
    comparison_rows.append({
        "model": "flexible_oracle",
        "weighted_r2": _weighted_r2_value(
            outcome, oracle_prediction, weight
        ),
        "kind": "oracle",
    })
    comparison = pd.DataFrame(comparison_rows)
    reliability = pd.DataFrame([_interval_group_icc(
        table, min_repetitions
    )])
    result = (
        comparison, table, reliability,
        pd.DataFrame({"feature": feature_columns}), pd.DataFrame(fit_rows),
    )
    cache[cache_key] = tuple(item.copy() for item in result)
    return result


def plot_across_session_interval_oracle(
    fit, *, dataset=None, max_iter=150, max_leaf_nodes=31,
    min_samples_leaf=40, l2_regularization=1.0,
    min_repetitions=6, max_training_rows=250_000,
    random_state=2026, n_bins=10,
):
    """Plot unaggregated interval oracle R2 and probability calibration."""
    comparison, table, reliability, features, oracle_fits = (
        across_session_interval_oracle_analysis(
            fit, dataset=dataset, max_iter=max_iter,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_regularization,
            min_repetitions=min_repetitions,
            max_training_rows=max_training_rows,
            random_state=random_state,
        )
    )
    colors = {
        "constant_rate": "#777777", "no_learning": "#D55E00",
        "ideal_observer": "#0072B2", "rescorla_wagner": "#009E73",
        "positive_event_kalman": "#AA4499",
        "flexible_oracle": "#CC79A7",
    }
    labels = {
        "constant_rate": "constant rate", "no_learning": "no learning",
        "ideal_observer": "ideal observer",
        "rescorla_wagner": "Rescorla-Wagner",
        "positive_event_kalman": "positive-event Kalman",
        "flexible_oracle": "flexible oracle",
    }
    names = comparison["model"].tolist()
    figure, axes = plt.subplots(
        1, 2, figsize=(13, 4.6), constrained_layout=True
    )
    axes[0].bar(
        range(len(names)), comparison["weighted_r2"],
        color=[colors[name] for name in names],
    )
    axes[0].set_xticks(
        range(len(names)), [labels[name] for name in names],
        rotation=25, ha="right",
    )
    axes[0].axhline(0, color="black", lw=.8, ls="--")
    icc = float(reliability["interval_group_icc"].iloc[0])
    if np.isfinite(icc):
        axes[0].axhline(
            icc, color="#6A3D9A", lw=2, ls=":",
            label=f"session × coherence × direction ICC = {icc:.3f}",
        )
        axes[0].legend(frameon=False, fontsize=9)
    axes[0].set(
        ylabel=r"held-out interval weighted Efron $R^2$",
        title="Unaggregated predictive benchmark",
    )
    axes[0].grid(axis="y", alpha=.2)

    outcome = table["outcome"].to_numpy(dtype=float)
    weight = table["weight"].to_numpy(dtype=float)
    extent = [0.0]
    for name in [*MODEL_ORDER, "flexible_oracle"]:
        prediction = table[f"prediction_{name}"].to_numpy(dtype=float)
        valid = (
            np.isfinite(outcome) & np.isfinite(prediction)
            & np.isfinite(weight) & (weight > 0)
        )
        ranked = pd.Series(prediction[valid]).rank(method="first")
        bins = pd.qcut(
            ranked, q=min(int(n_bins), np.sum(valid)), labels=False
        )
        frame = pd.DataFrame({
            "observed": outcome[valid], "predicted": prediction[valid],
            "weight": weight[valid], "bin": bins,
        })
        rows = []
        for _, current in frame.groupby("bin", observed=True):
            rows.append({
                "predicted": float(np.average(
                    current["predicted"], weights=current["weight"]
                )),
                "observed": float(np.average(
                    current["observed"], weights=current["weight"]
                )),
            })
        summary = pd.DataFrame(rows)
        axes[1].plot(
            summary["predicted"], summary["observed"], marker="o", ms=4,
            lw=1.7, color=colors[name], label=labels[name],
        )
        extent.extend(summary.to_numpy().ravel())
    maximum = float(np.nanmax(extent)) if len(extent) else 1.0
    axes[1].plot([0, maximum], [0, maximum], color="black", ls="--", lw=.9)
    axes[1].set(
        xlabel="held-out predicted switch probability",
        ylabel="observed posterior switch probability",
        title="Interval-probability calibration",
    )
    axes[1].grid(alpha=.2)
    axes[1].legend(frameon=False, fontsize=9)
    return figure, axes, comparison, reliability, table, features, oracle_fits


def _attach_prediction_step_column(fit, dataset, column):
    """Attach one step-level column to predictions from saved fixed results."""
    predictions = fit["predictions"]
    if column in predictions:
        return
    if dataset is None:
        raise ValueError(
            f"Predictions omit {column!r}; pass dataset=value_sessions to "
            "recover it without refitting."
        )
    sessions = list(dataset["sessions"])
    fixed = fit["fixed_models"]["no_learning"]
    if len(fixed) != len(sessions):
        raise ValueError("Dataset sessions do not match the fitted beliefs")
    pieces = []
    for session, result in zip(sessions, fixed):
        steps = result["steps"]
        if column not in steps:
            raise ValueError(f"Saved steps omit required column {column!r}")
        piece = steps.loc[:, ["trial", "step", column]].copy()
        piece.insert(0, "session_id", session["session_id"])
        pieces.append(piece)
    lookup = pd.concat(pieces, ignore_index=True)
    keys = ["session_id", "trial", "step"]
    if lookup.duplicated(keys).any():
        conflicting = lookup.groupby(keys, sort=False)[column].nunique(dropna=False)
        if (conflicting > 1).any():
            raise RuntimeError(f"Conflicting {column!r} values for prediction keys")
        lookup = lookup.drop_duplicates(keys, keep="first")
    predictions[column] = np.nan
    for model in MODEL_ORDER:
        selected = predictions["model"].astype(str).eq(model)
        current = predictions.loc[selected, keys].merge(
            lookup, on=keys, how="left", validate="many_to_one"
        )
        predictions.loc[selected, column] = current[column].to_numpy()


def _reward_closeness_lookup_from_fixed_results(
    results, sessions, latency_spread_ms,
):
    """Vectorized latency-aligned true reward-distance advantage lookup."""
    spread_s = float(latency_spread_ms)/1000.0
    if not np.isfinite(spread_s) or spread_s <= 0:
        raise ValueError("latency_spread_ms must be finite and positive")
    gaussian_sd_s = spread_s/2.0
    required = {
        "trial", "step", "step_onset_abs", "sm3_sensorimotor_latency_ms",
        "t_left_x_px", "t_left_y_px", "t_right_x_px", "t_right_y_px",
        "reward_center_x_px", "reward_center_y_px",
    }
    output = []
    for session, result in zip(sessions, results):
        missing = sorted(required.difference(result["steps"].columns))
        if missing:
            raise ValueError(
                "Saved steps cannot reconstruct true reward geometry; missing: "
                + ", ".join(missing)
            )
        steps = result["steps"].sort_values(
            ["trial", "step_onset_abs", "step"], kind="stable"
        ).reset_index(drop=True)
        px_per_degree = float(vallearn._px_per_degree(result))
        left = steps[["t_left_x_px", "t_left_y_px"]].to_numpy(dtype=float)
        right = steps[["t_right_x_px", "t_right_y_px"]].to_numpy(dtype=float)
        center = steps[
            ["reward_center_x_px", "reward_center_y_px"]
        ].to_numpy(dtype=float)
        left_distance = np.linalg.norm(left-center, axis=1)/px_per_degree
        right_distance = np.linalg.norm(right-center, axis=1)/px_per_degree
        aligned_left = np.full(len(steps), np.nan)
        aligned_right = np.full(len(steps), np.nan)
        for _, group in steps.groupby("trial", sort=False):
            indices = group.index.to_numpy(dtype=int)
            time = group["step_onset_abs"].to_numpy(dtype=float)
            latency = group[
                "sm3_sensorimotor_latency_ms"
            ].to_numpy(dtype=float)
            query = time-latency/1000.0
            valid_query = np.isfinite(time) & np.isfinite(query)
            starts = np.zeros(len(indices), dtype=int)
            stops = np.zeros(len(indices), dtype=int)
            starts[valid_query] = np.searchsorted(
                time, query[valid_query]-spread_s, side="left"
            )
            stops[valid_query] = np.searchsorted(
                time,
                np.minimum(query[valid_query]+spread_s, time[valid_query]),
                side="right",
            )
            counts = np.maximum(stops-starts, 0)
            total = int(np.sum(counts))
            if total == 0:
                continue
            row_index = np.repeat(np.arange(len(indices)), counts)
            block_start = np.repeat(np.cumsum(counts)-counts, counts)
            candidate = (
                np.repeat(starts, counts)
                + np.arange(total, dtype=int)-block_start
            )
            weight = np.exp(-.5*((time[candidate]-query[row_index]) /
                                  gaussian_sd_s)**2)

            def aligned_average(source):
                selected = source[indices[candidate]]
                valid = np.isfinite(selected) & np.isfinite(weight)
                numerator = np.bincount(
                    row_index[valid], weights=weight[valid]*selected[valid],
                    minlength=len(indices),
                )
                denominator = np.bincount(
                    row_index[valid], weights=weight[valid],
                    minlength=len(indices),
                )
                return np.divide(
                    numerator, denominator,
                    out=np.full(len(indices), np.nan), where=denominator > 0,
                )

            aligned_left[indices] = aligned_average(left_distance)
            aligned_right[indices] = aligned_average(right_distance)
        common = pd.DataFrame({
            "session_id": session["session_id"],
            "trial": steps["trial"].to_numpy(),
            "step": steps["step"].to_numpy(),
        })
        left_rows = common.copy()
        left_rows["switch_direction"] = "TLeft_to_TRight"
        left_rows["true_reward_closeness_advantage_other_deg"] = (
            aligned_left-aligned_right
        )
        right_rows = common.copy()
        right_rows["switch_direction"] = "TRight_to_TLeft"
        right_rows["true_reward_closeness_advantage_other_deg"] = (
            aligned_right-aligned_left
        )
        output.extend((left_rows, right_rows))
    return pd.concat(output, ignore_index=True)


def _gaze_distance_other_lookup_from_fixed_results(
    results, sessions, latency_spread_ms,
):
    """Vectorized latency-aligned gaze distance to the alternative target."""
    spread_s = float(latency_spread_ms)/1000.0
    if not np.isfinite(spread_s) or spread_s <= 0:
        raise ValueError("latency_spread_ms must be finite and positive")
    gaussian_sd_s = spread_s/2.0
    required = {
        "trial", "step", "step_onset_abs", "sm3_sensorimotor_latency_ms",
        "gaze_x_px", "gaze_y_px", "gaze_valid",
        "t_left_x_px", "t_left_y_px", "t_right_x_px", "t_right_y_px",
    }
    output = []
    for session, result in zip(sessions, results):
        missing = sorted(required.difference(result["steps"].columns))
        if missing:
            raise ValueError(
                "Saved steps cannot reconstruct gaze geometry; missing: "
                + ", ".join(missing)
            )
        steps = result["steps"].sort_values(
            ["trial", "step_onset_abs", "step"], kind="stable"
        ).reset_index(drop=True)
        px_per_degree = float(vallearn._px_per_degree(result))
        gaze = steps[["gaze_x_px", "gaze_y_px"]].to_numpy(dtype=float)
        left = steps[["t_left_x_px", "t_left_y_px"]].to_numpy(dtype=float)
        right = steps[["t_right_x_px", "t_right_y_px"]].to_numpy(dtype=float)
        left_distance = np.linalg.norm(gaze-left, axis=1)/px_per_degree
        right_distance = np.linalg.norm(gaze-right, axis=1)/px_per_degree
        invalid_gaze = ~steps["gaze_valid"].fillna(False).to_numpy(dtype=bool)
        left_distance[invalid_gaze] = np.nan
        right_distance[invalid_gaze] = np.nan
        aligned_left = np.full(len(steps), np.nan)
        aligned_right = np.full(len(steps), np.nan)
        for _, group in steps.groupby("trial", sort=False):
            indices = group.index.to_numpy(dtype=int)
            time = group["step_onset_abs"].to_numpy(dtype=float)
            latency = group[
                "sm3_sensorimotor_latency_ms"
            ].to_numpy(dtype=float)
            query = time-latency/1000.0
            valid_query = np.isfinite(time) & np.isfinite(query)
            starts = np.zeros(len(indices), dtype=int)
            stops = np.zeros(len(indices), dtype=int)
            starts[valid_query] = np.searchsorted(
                time, query[valid_query]-spread_s, side="left"
            )
            stops[valid_query] = np.searchsorted(
                time,
                np.minimum(query[valid_query]+spread_s, time[valid_query]),
                side="right",
            )
            counts = np.maximum(stops-starts, 0)
            total = int(np.sum(counts))
            if total == 0:
                continue
            row_index = np.repeat(np.arange(len(indices)), counts)
            block_start = np.repeat(np.cumsum(counts)-counts, counts)
            candidate = (
                np.repeat(starts, counts)
                + np.arange(total, dtype=int)-block_start
            )
            weight = np.exp(-.5*((time[candidate]-query[row_index]) /
                                  gaussian_sd_s)**2)

            def aligned_average(source):
                selected = source[indices[candidate]]
                valid = np.isfinite(selected) & np.isfinite(weight)
                numerator = np.bincount(
                    row_index[valid], weights=weight[valid]*selected[valid],
                    minlength=len(indices),
                )
                denominator = np.bincount(
                    row_index[valid], weights=weight[valid],
                    minlength=len(indices),
                )
                return np.divide(
                    numerator, denominator,
                    out=np.full(len(indices), np.nan), where=denominator > 0,
                )

            aligned_left[indices] = aligned_average(left_distance)
            aligned_right[indices] = aligned_average(right_distance)
        common = pd.DataFrame({
            "session_id": session["session_id"],
            "trial": steps["trial"].to_numpy(),
            "step": steps["step"].to_numpy(),
        })
        left_rows = common.copy()
        left_rows["switch_direction"] = "TLeft_to_TRight"
        left_rows["gaze_distance_other_deg"] = aligned_right
        right_rows = common.copy()
        right_rows["switch_direction"] = "TRight_to_TLeft"
        right_rows["gaze_distance_other_deg"] = aligned_left
        output.extend((left_rows, right_rows))
    return pd.concat(output, ignore_index=True)


def _attach_prediction_transition_column(fit, dataset, column):
    """Recover a derived directional-transition column for an older fit."""
    predictions = fit["predictions"]
    if column in predictions:
        return
    if dataset is None:
        raise ValueError(
            f"Predictions omit {column!r}; pass dataset=value_sessions to "
            "recover it without refitting."
        )
    sessions = list(dataset["sessions"])
    fixed = fit["fixed_models"]["no_learning"]
    config = fit.get("config", {})
    transition_args = {
        "min_tracking_probability": float(
            config.get("min_tracking_probability", .5)
        ),
        "hard_state_probability": float(
            config.get("hard_state_probability", .9)
        ),
        "max_gap_sec": float(config.get("max_gap_sec", .1)),
        "latency_spread_ms": float(config.get("latency_spread_ms", 25.0)),
    }
    keys = ["session_id", "trial", "step", "switch_direction"]
    if column == "true_reward_closeness_advantage_other_deg":
        lookup = _reward_closeness_lookup_from_fixed_results(
            fixed, sessions, transition_args["latency_spread_ms"]
        )
    elif column == "gaze_distance_other_deg":
        lookup = _gaze_distance_other_lookup_from_fixed_results(
            fixed, sessions, transition_args["latency_spread_ms"]
        )
    else:
        transitions = _concat_transition_tables(
            fixed, sessions, transition_args
        )
        if column not in transitions:
            raise ValueError(f"Reconstructed transitions omit {column!r}")
        lookup = transitions.loc[:, [*keys, column]]
    if lookup.duplicated(keys).any():
        raise RuntimeError(f"Transition lookup for {column!r} has duplicate keys")
    predictions[column] = np.nan
    for model in MODEL_ORDER:
        selected = predictions["model"].astype(str).eq(model)
        current = predictions.loc[selected, keys].merge(
            lookup, on=keys, how="left", validate="many_to_one"
        )
        predictions.loc[selected, column] = current[column].to_numpy(dtype=float)


def across_session_bout_hazard_table(
    fit, *, dataset=None, n_bins=12, upper_quantile=.99,
    first_bin_min_sec=.1, stratify_by=None,
):
    """Aggregate soft observed and held-out hazards over posterior bout age.

    Older fit objects did not copy ``bout_age_sec`` into their prediction
    table. Supplying the matching multi-session ``dataset`` reconstructs it
    from the already-saved fixed beliefs without refitting any model.
    """
    n_bins = int(n_bins)
    upper_quantile = float(upper_quantile)
    first_bin_min_sec = float(first_bin_min_sec)
    if n_bins < 2:
        raise ValueError("n_bins must be at least two")
    if not 0.5 < upper_quantile <= 1:
        raise ValueError("upper_quantile must be in (0.5, 1]")
    if not np.isfinite(first_bin_min_sec) or first_bin_min_sec < 0:
        raise ValueError("first_bin_min_sec must be finite and nonnegative")
    if stratify_by is not None:
        stratify_by = str(stratify_by)
        _attach_prediction_step_column(fit, dataset, stratify_by)
    risk_start_sec = float(fit.get("config", {}).get("min_bout_age_sec", 0.0))
    first_bin_upper_sec = risk_start_sec + first_bin_min_sec
    cache = fit.setdefault("_diagnostic_cache", {})
    table_cache_key = (
        "bout_hazard_table_v4", n_bins, upper_quantile, first_bin_min_sec,
        risk_start_sec, stratify_by,
    )
    cached_table = cache.get(table_cache_key)
    if cached_table is not None:
        return cached_table.copy()
    predictions = fit["predictions"]
    columns = [
        "model", "session_id", "trial", "step", "switch_direction",
        "outcome", "weight", "duration_sec", "cv_probability",
    ]
    if stratify_by is not None:
        columns.append(stratify_by)
    lookup = None
    if "bout_age_sec" not in predictions:
        if dataset is None:
            raise ValueError(
                "This fit predates saved bout ages. Pass dataset=value_sessions "
                "to reconstruct them without refitting."
            )
        config = fit.get("config", {})
        transition_args = {
            "min_tracking_probability": float(
                config.get("min_tracking_probability", .5)
            ),
            "hard_state_probability": float(
                config.get("hard_state_probability", .9)
            ),
            "max_gap_sec": float(config.get("max_gap_sec", .1)),
            "latency_spread_ms": float(
                config.get("latency_spread_ms", 25.0)
            ),
        }
        sessions = list(dataset["sessions"])
        fixed = fit["fixed_models"]["no_learning"]
        if len(fixed) != len(sessions):
            raise ValueError("Dataset sessions do not match the fitted beliefs")
        keys = ["session_id", "trial", "step", "switch_direction"]
        lookup = _bout_age_lookup_from_fixed_results(
            fixed, sessions, transition_args["max_gap_sec"]
        )
        if lookup.duplicated(keys).any():
            raise RuntimeError("Bout-age lookup contains duplicate transition keys")

    def model_frame(model):
        selected = predictions["model"].astype(str).eq(model)
        current = predictions.loc[selected, columns].copy()
        if lookup is None:
            current["bout_age_sec"] = predictions.loc[
                selected, "bout_age_sec"
            ].to_numpy(float)
        else:
            current = current.merge(
                lookup, on=keys, how="left", validate="many_to_one"
            )
            # Upgrade an older in-memory fit after the one-time lookup. This
            # makes subsequent changes to binning parameters inexpensive and
            # ensures a later save contains bout age like newly fitted models.
            predictions.loc[selected, "bout_age_sec"] = current[
                "bout_age_sec"
            ].to_numpy(dtype=float)
        valid = (
            np.isfinite(current["bout_age_sec"])
            & (current["bout_age_sec"] >= 0)
            & np.isfinite(current["outcome"])
            & np.isfinite(current["cv_probability"])
            & np.isfinite(current["weight"]) & (current["weight"] > 0)
            & np.isfinite(current["duration_sec"])
            & (current["duration_sec"] > 0)
        )
        if stratify_by is not None:
            valid &= current[stratify_by].notna().to_numpy()
        return current.loc[valid].copy()

    reference = model_frame("no_learning")
    if reference.empty:
        raise ValueError("No no-learning prediction rows are available")
    upper = float(reference["bout_age_sec"].quantile(upper_quantile))
    reference = reference.loc[reference["bout_age_sec"] <= upper].copy()
    sorted_age = np.sort(reference["bout_age_sec"].to_numpy(dtype=float))
    if (
        first_bin_min_sec > 0 and upper > first_bin_upper_sec
        and np.any(sorted_age > first_bin_upper_sec)
    ):
        # A concentration of posterior ages at/near zero can otherwise make
        # the first quantile interval visually and scientifically unhelpful.
        # Reserve one bin for the requested onset interval and divide later
        # ages into the remaining approximately equal-count bins.
        later_age = sorted_age[sorted_age > first_bin_upper_sec]
        later_edges = np.quantile(
            later_age, np.linspace(0, 1, n_bins)[1:]
        )
        age_edges = np.unique(np.concatenate((
            [-np.inf, first_bin_upper_sec], later_edges,
        )))
    else:
        age_edges = np.unique(np.quantile(
            sorted_age, np.linspace(0, 1, n_bins+1)
        ))
    if len(age_edges) < 3:
        raise ValueError("Bout ages have too little variation for binning")
    age_edges[0] = -np.inf
    age_edges[-1] = np.inf
    display_edges = age_edges.copy()
    display_edges[0] = max(0.0, risk_start_sec)
    display_edges[-1] = upper
    model_tables = []
    for model in MODEL_ORDER:
        frame = reference if model == "no_learning" else model_frame(model)
        frame = frame.loc[frame["bout_age_sec"] <= upper].copy()
        frame["bout_bin"] = pd.cut(
            frame["bout_age_sec"], bins=age_edges,
            labels=False, include_lowest=True,
        )
        frame["weighted_exposure"] = (
            frame["weight"] * frame["duration_sec"]
        )
        frame["weighted_age"] = (
            frame["weighted_exposure"] * frame["bout_age_sec"]
        )
        frame["observed_mass"] = frame["weight"] * frame["outcome"]
        frame["predicted_mass"] = (
            frame["weight"] * frame["cv_probability"]
        )
        group_columns = (
            [stratify_by, "bout_bin"]
            if stratify_by is not None else ["bout_bin"]
        )
        grouped = frame.groupby(group_columns, observed=True, sort=True)
        current = grouped.agg(
            n_transitions=("outcome", "size"),
            posterior_exposure_sec=("weighted_exposure", "sum"),
            weighted_age_sum=("weighted_age", "sum"),
            observed_switch_mass=("observed_mass", "sum"),
            predicted_switch_mass=("predicted_mass", "sum"),
        ).reset_index()
        bin_number = current["bout_bin"].to_numpy(dtype=int)
        current["bin_lower_sec"] = display_edges[bin_number]
        current["bin_upper_sec"] = display_edges[bin_number+1]
        current.insert(0, "model", model)
        model_tables.append(current)
    table = pd.concat(model_tables, ignore_index=True)
    table["mean_bout_age_sec"] = (
        table["weighted_age_sum"] / table["posterior_exposure_sec"]
    )
    table["observed_hazard_per_s"] = (
        table["observed_switch_mass"] / table["posterior_exposure_sec"]
    )
    table["predicted_hazard_per_s"] = (
        table["predicted_switch_mass"] / table["posterior_exposure_sec"]
    )
    table["prediction_error_per_s"] = (
        table["predicted_hazard_per_s"] - table["observed_hazard_per_s"]
    )
    table = table.drop(columns="weighted_age_sum")
    cache[table_cache_key] = table
    return table.copy()


def plot_across_session_bout_hazard(
    fit, *, dataset=None, n_bins=12, upper_quantile=.99,
    first_bin_min_sec=.1,
):
    """Plot held-out predicted and soft observed hazard by bout age."""
    table = across_session_bout_hazard_table(
        fit, dataset=dataset, n_bins=n_bins,
        upper_quantile=upper_quantile,
        first_bin_min_sec=first_bin_min_sec,
    )
    colors = {
        "no_learning": "#D55E00", "ideal_observer": "#0072B2",
        "rescorla_wagner": "#009E73", "positive_event_kalman": "#AA4499",
    }
    figure, axes = plt.subplots(
        1, 3, figsize=(15, 4.3), constrained_layout=True
    )
    observed = table.loc[
        table["model"] == "no_learning"
    ].sort_values("bout_bin")
    axes[0].plot(
        observed["mean_bout_age_sec"], observed["observed_hazard_per_s"],
        "o-", color="black", lw=2.2, ms=5,
        label="HMM posterior switch hazard",
    )
    for model in MODEL_ORDER:
        current = table.loc[table["model"] == model].sort_values("bout_bin")
        label = model.replace("_", " ")
        axes[0].plot(
            current["mean_bout_age_sec"],
            current["predicted_hazard_per_s"],
            "o-", color=colors[model], lw=1.7, ms=4, label=label,
        )
        axes[1].plot(
            current["mean_bout_age_sec"],
            current["prediction_error_per_s"],
            "o-", color=colors[model], lw=1.7, ms=4, label=label,
        )
    axes[1].axhline(0, color="black", lw=.8)
    lower = observed["bin_lower_sec"].to_numpy(dtype=float)
    upper = observed["bin_upper_sec"].to_numpy(dtype=float)
    axes[2].bar(
        lower, observed["posterior_exposure_sec"],
        width=upper-lower, align="edge", color="0.55", alpha=.78,
        edgecolor="white", linewidth=.8,
    )
    axes[0].set_ylabel("switch mass / posterior exposure (s$^{-1}$)")
    axes[1].set_ylabel("predicted minus observed hazard (s$^{-1}$)")
    axes[2].set_ylabel("posterior target exposure (s)")
    for axis in axes:
        axis.set_xlabel("posterior expected bout age (s)")
        axis.grid(alpha=.2)
    axes[0].set_title("Held-out bout hazard")
    axes[1].set_title("Calibration residual")
    axes[2].set_title("Data supporting each bin")
    axes[2].set_xlim(float(lower[0]), float(upper[-1]))
    axes[0].legend(frameon=False, fontsize=8)
    first_lower = float(observed["bin_lower_sec"].iloc[0])
    first_upper = float(observed["bin_upper_sec"].iloc[0])
    figure.suptitle(
        f"Bout-age diagnostic (first bin {first_lower:g}–{first_upper:g} s; "
        f"up to the {100*upper_quantile:g}th percentile)"
    )
    return figure, axes, table


def plot_across_session_bout_hazard_by_coherence(
    fit, *, dataset=None, n_bins=12, upper_quantile=.99,
    first_bin_min_sec=.1, easiest_first=True, panel_by="coherence",
):
    """Plot bout-hazard calibration with coherence- or model-based panels."""
    panel_by = str(panel_by).strip().lower().replace("-", "_")
    if panel_by not in {"coherence", "model"}:
        raise ValueError("panel_by must be 'coherence' or 'model'")
    table = across_session_bout_hazard_table(
        fit, dataset=dataset, n_bins=n_bins,
        upper_quantile=upper_quantile,
        first_bin_min_sec=first_bin_min_sec,
        stratify_by="target_visibility",
    )
    conditions = sorted(
        table["target_visibility"].dropna().unique(),
        reverse=bool(easiest_first),
    )
    if not conditions:
        raise ValueError("No target-visibility conditions are available")
    model_colors = {
        "no_learning": "#D55E00", "ideal_observer": "#0072B2",
        "rescorla_wagner": "#009E73", "positive_event_kalman": "#AA4499",
    }
    if panel_by == "model":
        from matplotlib.lines import Line2D

        coherence_colors = dict(zip(
            conditions,
            plt.get_cmap("viridis")(np.linspace(.08, .9, len(conditions))),
        ))
        figure, axes = plt.subplots(
            len(MODEL_ORDER), 2, figsize=(12, 3.0*len(MODEL_ORDER)),
            sharex="col", squeeze=False, constrained_layout=True,
        )
        for row, model in enumerate(MODEL_ORDER):
            model_table = table.loc[table["model"] == model]
            for condition in conditions:
                observed = table.loc[
                    (table["model"] == "no_learning")
                    & (table["target_visibility"] == condition)
                ].sort_values("bout_bin")
                current = model_table.loc[
                    model_table["target_visibility"] == condition
                ].sort_values("bout_bin")
                color = coherence_colors[condition]
                axes[row, 0].plot(
                    observed["mean_bout_age_sec"],
                    observed["observed_hazard_per_s"],
                    "--", color=color, lw=1.3, alpha=.75,
                )
                axes[row, 0].plot(
                    current["mean_bout_age_sec"],
                    current["predicted_hazard_per_s"],
                    "o-", color=color, lw=1.7, ms=3.5,
                )
                axes[row, 1].plot(
                    current["mean_bout_age_sec"],
                    current["prediction_error_per_s"],
                    "o-", color=color, lw=1.7, ms=3.5,
                )
            axes[row, 1].axhline(0, color="black", lw=.8)
            axes[row, 0].annotate(
                model.replace("_", " "), xy=(-.16, .5),
                xycoords="axes fraction", rotation=90,
                ha="center", va="center", fontweight="bold",
            )
            axes[row, 0].set_ylabel("hazard (s$^{-1}$)")
            axes[row, 1].set_ylabel("predicted − observed (s$^{-1}$)")
            for axis in axes[row]:
                axis.grid(alpha=.2)
        condition_handles = []
        for condition in conditions:
            try:
                label = f"coherence {float(condition):g}"
            except (TypeError, ValueError):
                label = f"coherence {condition}"
            condition_handles.append(Line2D(
                [0], [0], color=coherence_colors[condition], lw=2,
                label=label,
            ))
        style_handles = [
            Line2D([0], [0], color="black", lw=1.5, linestyle="--",
                   label="HMM posterior observed"),
            Line2D([0], [0], color="black", lw=1.8, linestyle="-",
                   marker="o", ms=3.5, label="held-out predicted"),
        ]
        axes[0, 0].legend(
            handles=[*condition_handles, *style_handles], frameon=False,
            fontsize=8, ncol=2,
        )
        panel_title = "model"
    else:
        figure, axes = plt.subplots(
            len(conditions), 2, figsize=(12, 2.6*len(conditions)),
            sharex="col", squeeze=False, constrained_layout=True,
        )
        for row, condition in enumerate(conditions):
            condition_table = table.loc[
                table["target_visibility"] == condition
            ]
            observed = condition_table.loc[
                condition_table["model"] == "no_learning"
            ].sort_values("bout_bin")
            axes[row, 0].plot(
                observed["mean_bout_age_sec"],
                observed["observed_hazard_per_s"],
                "o-", color="black", lw=2.1, ms=4,
                label="HMM posterior switch hazard",
            )
            for model in MODEL_ORDER:
                current = condition_table.loc[
                    condition_table["model"] == model
                ].sort_values("bout_bin")
                label = model.replace("_", " ")
                axes[row, 0].plot(
                    current["mean_bout_age_sec"],
                    current["predicted_hazard_per_s"],
                    "o-", color=model_colors[model], lw=1.6, ms=3.5,
                    label=label,
                )
                axes[row, 1].plot(
                    current["mean_bout_age_sec"],
                    current["prediction_error_per_s"],
                    "o-", color=model_colors[model], lw=1.6, ms=3.5,
                    label=label,
                )
            axes[row, 1].axhline(0, color="black", lw=.8)
            try:
                condition_label = f"{float(condition):g}"
            except (TypeError, ValueError):
                condition_label = str(condition)
            axes[row, 0].annotate(
                f"coherence = {condition_label}", xy=(-.16, .5),
                xycoords="axes fraction", rotation=90,
                ha="center", va="center", fontweight="bold",
            )
            axes[row, 0].set_ylabel("hazard (s$^{-1}$)")
            axes[row, 1].set_ylabel("predicted − observed (s$^{-1}$)")
            for axis in axes[row]:
                axis.grid(alpha=.2)
        axes[0, 0].legend(frameon=False, fontsize=8, ncol=2)
        panel_title = "target coherence"
    axes[0, 0].set_title("Held-out bout hazard")
    axes[0, 1].set_title("Calibration residual")
    axes[-1, 0].set_xlabel("posterior expected bout age (s)")
    axes[-1, 1].set_xlabel("posterior expected bout age (s)")
    first_row = table.loc[table["bout_bin"] == table["bout_bin"].min()].iloc[0]
    first_lower = float(first_row["bin_lower_sec"])
    first_upper = float(first_row["bin_upper_sec"])
    figure.suptitle(
        f"Bout-age diagnostic paneled by {panel_title} "
        f"(first bin {first_lower:g}–{first_upper:g} s)"
    )
    return figure, axes, table


def switch_probability_by_true_closeness_table(
    fit, *, dataset=None, n_bins=12, upper_quantile=.99,
    stratify_by=None,
):
    """Aggregate switching by signed alternative-target reward advantage."""
    column = "true_reward_closeness_advantage_other_deg"
    _attach_prediction_transition_column(fit, dataset, column)
    if stratify_by is not None:
        stratify_by = str(stratify_by)
        _attach_prediction_step_column(fit, dataset, stratify_by)
    n_bins = int(n_bins)
    upper_quantile = float(upper_quantile)
    if n_bins < 2:
        raise ValueError("n_bins must be at least two")
    if not .5 < upper_quantile <= 1:
        raise ValueError("upper_quantile must be in (0.5, 1]")
    predictions = fit["predictions"]
    columns = ["model", column, "outcome", "cv_probability", "weight"]
    if stratify_by is not None:
        columns.append(stratify_by)

    def model_frame(model):
        current = predictions.loc[
            predictions["model"].astype(str).eq(model), columns
        ].copy()
        valid = (
            np.isfinite(current[column])
            & np.isfinite(current["outcome"])
            & np.isfinite(current["cv_probability"])
            & np.isfinite(current["weight"]) & (current["weight"] > 0)
        )
        if stratify_by is not None:
            valid &= current[stratify_by].notna().to_numpy()
        return current.loc[valid].copy()

    reference = model_frame("no_learning")
    if reference.empty:
        raise ValueError("No intervals have valid true reward geometry")
    lower = float(reference[column].quantile(1.0-upper_quantile))
    upper = float(reference[column].quantile(upper_quantile))
    reference = reference.loc[
        (reference[column] >= lower) & (reference[column] <= upper)
    ].copy()
    values = np.sort(reference[column].to_numpy(dtype=float))
    edges = np.unique(np.quantile(values, np.linspace(0, 1, n_bins+1)))
    if len(edges) < 3:
        raise ValueError("Reward-distance advantages have too little variation")
    display_edges = edges.copy()
    edges[0] = -np.inf
    edges[-1] = np.inf
    model_tables = []
    for model in MODEL_ORDER:
        frame = reference if model == "no_learning" else model_frame(model)
        frame = frame.loc[
            (frame[column] >= lower) & (frame[column] <= upper)
        ].copy()
        frame["distance_bin"] = pd.cut(
            frame[column], bins=edges, labels=False, include_lowest=True,
        )
        frame["weighted_distance"] = frame["weight"]*frame[column]
        frame["observed_mass"] = frame["weight"]*frame["outcome"]
        frame["predicted_mass"] = frame["weight"]*frame["cv_probability"]
        group_columns = (
            [stratify_by, "distance_bin"]
            if stratify_by is not None else ["distance_bin"]
        )
        grouped = frame.groupby(group_columns, observed=True, sort=True)
        current = grouped.agg(
            n_intervals=("outcome", "size"),
            posterior_risk_weight=("weight", "sum"),
            weighted_distance_sum=("weighted_distance", "sum"),
            observed_switch_mass=("observed_mass", "sum"),
            predicted_switch_mass=("predicted_mass", "sum"),
        ).reset_index()
        bins = current["distance_bin"].to_numpy(dtype=int)
        current["bin_lower_deg"] = display_edges[bins]
        current["bin_upper_deg"] = display_edges[bins+1]
        current.insert(0, "model", model)
        model_tables.append(current)
    table = pd.concat(model_tables, ignore_index=True)
    denominator = table["posterior_risk_weight"]
    table["mean_distance_advantage_deg"] = (
        table["weighted_distance_sum"]/denominator
    )
    table["observed_switch_probability"] = (
        table["observed_switch_mass"]/denominator
    )
    table["predicted_switch_probability"] = (
        table["predicted_switch_mass"]/denominator
    )
    table["prediction_error"] = (
        table["predicted_switch_probability"]
        - table["observed_switch_probability"]
    )
    return table.drop(columns="weighted_distance_sum")


def plot_switch_probability_by_true_closeness(
    fit, *, dataset=None, n_bins=12, upper_quantile=.99,
):
    """Plot held-out P(switch to alternative) by physical advantage."""
    table = switch_probability_by_true_closeness_table(
        fit, dataset=dataset, n_bins=n_bins,
        upper_quantile=upper_quantile,
    )
    colors = {
        "no_learning": "#D55E00", "ideal_observer": "#0072B2",
        "rescorla_wagner": "#009E73", "positive_event_kalman": "#AA4499",
    }
    figure, axes = plt.subplots(
        1, 2, figsize=(11.5, 4.2), constrained_layout=True
    )
    observed = table.loc[
        table["model"] == "no_learning"
    ].sort_values("distance_bin")
    axes[0].plot(
        observed["mean_distance_advantage_deg"],
        observed["observed_switch_probability"],
        "o-", color="black", lw=2.2, ms=5,
        label="HMM posterior observed",
    )
    for model in MODEL_ORDER:
        current = table.loc[table["model"] == model].sort_values("distance_bin")
        label = model.replace("_", " ")
        axes[0].plot(
            current["mean_distance_advantage_deg"],
            current["predicted_switch_probability"],
            "o-", color=colors[model], lw=1.7, ms=4, label=label,
        )
        axes[1].plot(
            current["mean_distance_advantage_deg"],
            current["prediction_error"],
            "o-", color=colors[model], lw=1.7, ms=4, label=label,
        )
    axes[1].axhline(0, color="black", lw=.8)
    for axis in axes:
        axis.axvline(0, color="0.55", lw=.8, linestyle="--")
    axes[0].set(
        title="Switching by true reward-distance advantage",
        ylabel="P(switch to alternative | current target tracked)",
    )
    axes[1].set(
        title="Calibration residual",
        ylabel="predicted − observed probability",
    )
    for axis in axes:
        axis.set_xlabel(
            "closeness advantage of alternative, "
            r"$d_{current}-d_{other}$ (deg)"
        )
        axis.grid(alpha=.2)
    axes[0].legend(frameon=False, fontsize=8)
    figure.suptitle(
        "Held-out directional switch calibration against true reward geometry"
    )
    return figure, axes, table


def plot_switch_probability_by_true_closeness_by_coherence(
    fit, *, dataset=None, n_bins=12, upper_quantile=.99,
    easiest_first=True,
):
    """Panel signed reward-closeness calibration by target coherence."""
    table = switch_probability_by_true_closeness_table(
        fit, dataset=dataset, n_bins=n_bins,
        upper_quantile=upper_quantile,
        stratify_by="target_visibility",
    )
    conditions = sorted(
        table["target_visibility"].dropna().unique(),
        reverse=bool(easiest_first),
    )
    if not conditions:
        raise ValueError("No target-visibility conditions are available")
    colors = {
        "no_learning": "#D55E00", "ideal_observer": "#0072B2",
        "rescorla_wagner": "#009E73", "positive_event_kalman": "#AA4499",
    }
    figure, axes = plt.subplots(
        len(conditions), 2, figsize=(12, 2.7*len(conditions)),
        sharex="col", squeeze=False, constrained_layout=True,
    )
    for row, condition in enumerate(conditions):
        condition_table = table.loc[
            table["target_visibility"] == condition
        ]
        observed = condition_table.loc[
            condition_table["model"] == "no_learning"
        ].sort_values("distance_bin")
        axes[row, 0].plot(
            observed["mean_distance_advantage_deg"],
            observed["observed_switch_probability"],
            "o-", color="black", lw=2.1, ms=4,
            label="HMM posterior observed",
        )
        for model in MODEL_ORDER:
            current = condition_table.loc[
                condition_table["model"] == model
            ].sort_values("distance_bin")
            label = model.replace("_", " ")
            axes[row, 0].plot(
                current["mean_distance_advantage_deg"],
                current["predicted_switch_probability"],
                "o-", color=colors[model], lw=1.6, ms=3.5,
                label=label,
            )
            axes[row, 1].plot(
                current["mean_distance_advantage_deg"],
                current["prediction_error"],
                "o-", color=colors[model], lw=1.6, ms=3.5,
                label=label,
            )
        axes[row, 1].axhline(0, color="black", lw=.8)
        for axis in axes[row]:
            axis.axvline(0, color="0.55", lw=.8, linestyle="--")
            axis.grid(alpha=.2)
        try:
            condition_label = f"{float(condition):g}"
        except (TypeError, ValueError):
            condition_label = str(condition)
        axes[row, 0].annotate(
            f"coherence = {condition_label}", xy=(-.16, .5),
            xycoords="axes fraction", rotation=90,
            ha="center", va="center", fontweight="bold",
        )
        axes[row, 0].set_ylabel("P(switch to alternative)")
        axes[row, 1].set_ylabel("predicted − observed")
        row_lower = min(
            axes[row, 0].get_ylim()[0], axes[row, 1].get_ylim()[0]
        )
        row_upper = max(
            axes[row, 0].get_ylim()[1], axes[row, 1].get_ylim()[1]
        )
        axes[row, 0].set_ylim(row_lower, row_upper)
        axes[row, 1].set_ylim(row_lower, row_upper)
    axes[0, 0].set_title("Observed and held-out predicted probability")
    axes[0, 1].set_title("Calibration residual")
    for axis in axes[-1]:
        axis.set_xlabel(
            "closeness advantage of alternative, "
            r"$d_{current}-d_{other}$ (deg)"
        )
    axes[0, 0].legend(frameon=False, fontsize=8, ncol=2)
    figure.suptitle(
        "Directional switch calibration by true reward geometry and coherence"
    )
    return figure, axes, table


def switch_probability_by_value_and_true_direction_table(
    fit, *, dataset=None, n_bins=10, upper_quantile=.99,
):
    """Bin switching by model value and objective reward direction."""
    geometry_column = "true_reward_closeness_advantage_other_deg"
    _attach_prediction_transition_column(fit, dataset, geometry_column)
    n_bins = int(n_bins)
    upper_quantile = float(upper_quantile)
    if n_bins < 2:
        raise ValueError("n_bins must be at least two")
    if not .5 < upper_quantile <= 1:
        raise ValueError("upper_quantile must be in (0.5, 1]")
    predictions = fit["predictions"]
    rows = []
    for model in MODEL_ORDER:
        current = predictions.loc[
            predictions["model"].astype(str).eq(model), [
                "value_advantage_z", geometry_column, "outcome",
                "cv_probability", "weight",
            ]
        ].copy()
        valid = (
            np.isfinite(current["value_advantage_z"])
            & np.isfinite(current[geometry_column])
            & (current[geometry_column] != 0)
            & np.isfinite(current["outcome"])
            & np.isfinite(current["cv_probability"])
            & np.isfinite(current["weight"]) & (current["weight"] > 0)
        )
        current = current.loc[valid].copy()
        if current.empty:
            continue
        lower = float(current["value_advantage_z"].quantile(
            1.0-upper_quantile
        ))
        upper = float(current["value_advantage_z"].quantile(upper_quantile))
        current = current.loc[
            current["value_advantage_z"].between(lower, upper)
        ].copy()
        values = np.sort(current["value_advantage_z"].to_numpy(dtype=float))
        edges = np.unique(np.quantile(values, np.linspace(0, 1, n_bins+1)))
        if len(edges) < 3:
            continue
        display_edges = edges.copy()
        edges[0] = -np.inf
        edges[-1] = np.inf
        current["objective_direction"] = np.where(
            current[geometry_column] > 0,
            "alternative closer", "alternative farther",
        )
        current["value_bin"] = pd.cut(
            current["value_advantage_z"], bins=edges,
            labels=False, include_lowest=True,
        )
        current["weighted_value"] = (
            current["weight"]*current["value_advantage_z"]
        )
        current["observed_mass"] = current["weight"]*current["outcome"]
        current["predicted_mass"] = (
            current["weight"]*current["cv_probability"]
        )
        grouped = current.groupby(
            ["objective_direction", "value_bin"],
            observed=True, sort=True,
        )
        summary = grouped.agg(
            n_intervals=("outcome", "size"),
            posterior_risk_weight=("weight", "sum"),
            weighted_value_sum=("weighted_value", "sum"),
            observed_switch_mass=("observed_mass", "sum"),
            predicted_switch_mass=("predicted_mass", "sum"),
        ).reset_index()
        bins = summary["value_bin"].to_numpy(dtype=int)
        summary["bin_lower_value_z"] = display_edges[bins]
        summary["bin_upper_value_z"] = display_edges[bins+1]
        summary.insert(0, "model", model)
        rows.append(summary)
    if not rows:
        raise ValueError("No valid value-by-direction observations are available")
    table = pd.concat(rows, ignore_index=True)
    denominator = table["posterior_risk_weight"]
    table["mean_value_advantage_z"] = (
        table["weighted_value_sum"]/denominator
    )
    table["observed_switch_probability"] = (
        table["observed_switch_mass"]/denominator
    )
    table["predicted_switch_probability"] = (
        table["predicted_switch_mass"]/denominator
    )
    table["prediction_error"] = (
        table["predicted_switch_probability"]
        - table["observed_switch_probability"]
    )
    return table.drop(columns="weighted_value_sum")


def plot_switch_probability_by_value_and_true_direction(
    fit, *, dataset=None, n_bins=10, upper_quantile=.99,
):
    """Compare closer/farther switch calibration against model value."""
    table = switch_probability_by_value_and_true_direction_table(
        fit, dataset=dataset, n_bins=n_bins,
        upper_quantile=upper_quantile,
    )
    direction_colors = {
        "alternative closer": "#0072B2",
        "alternative farther": "#D55E00",
    }
    figure, axes = plt.subplots(
        1, len(MODEL_ORDER), figsize=(14, 4.3), sharey=False,
        constrained_layout=True,
    )
    for axis, model in zip(axes, MODEL_ORDER):
        for direction in ("alternative closer", "alternative farther"):
            current = table.loc[
                table["model"].eq(model)
                & table["objective_direction"].eq(direction)
            ].sort_values("value_bin")
            if current.empty:
                continue
            color = direction_colors[direction]
            axis.plot(
                current["mean_value_advantage_z"],
                current["observed_switch_probability"],
                "o--", color=color, lw=1.3, ms=3.5, alpha=.75,
            )
            axis.plot(
                current["mean_value_advantage_z"],
                current["predicted_switch_probability"],
                "o-", color=color, lw=1.8, ms=3.5,
            )
        axis.axvline(0, color=".65", lw=.8, linestyle="--")
        axis.set_title(model.replace("_", " "))
        axis.set_xlabel("alternative value advantage (training-fold scale)")
        axis.grid(alpha=.2)
    for axis in axes:
        axis.set_ylabel("P(switch to alternative | current target tracked)")
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color=color, lw=2, label=direction)
        for direction, color in direction_colors.items()
    ]
    handles.extend([
        Line2D([0], [0], color="black", lw=1.3, linestyle="--",
               marker="o", ms=3, label="HMM posterior observed"),
        Line2D([0], [0], color="black", lw=1.8, linestyle="-",
               marker="o", ms=3, label="held-out predicted"),
    ])
    axes[-1].legend(handles=handles, frameon=False, fontsize=8)
    figure.suptitle(
        "Does model value explain switching beyond true reward geometry?"
    )
    return figure, axes, table


def switch_probability_by_value_and_gaze_distance_table(
    fit, *, dataset=None, n_value_bins=10, n_gaze_bins=3,
    upper_quantile=.99,
):
    """Bin switching jointly by model value and gaze-to-other distance."""
    gaze_column = "gaze_distance_other_deg"
    _attach_prediction_transition_column(fit, dataset, gaze_column)
    n_value_bins = int(n_value_bins)
    n_gaze_bins = int(n_gaze_bins)
    upper_quantile = float(upper_quantile)
    if n_value_bins < 2 or n_gaze_bins < 2:
        raise ValueError("n_value_bins and n_gaze_bins must be at least two")
    if not .5 < upper_quantile <= 1:
        raise ValueError("upper_quantile must be in (0.5, 1]")
    predictions = fit["predictions"]
    reference = predictions.loc[
        predictions["model"].astype(str).eq("no_learning")
        & np.isfinite(predictions[gaze_column])
    ]
    if reference.empty:
        raise ValueError("No valid latency-aligned gaze distances are available")
    gaze_upper = float(reference[gaze_column].quantile(upper_quantile))
    gaze_values = np.sort(reference.loc[
        reference[gaze_column] <= gaze_upper, gaze_column
    ].to_numpy(dtype=float))
    gaze_edges = np.unique(np.quantile(
        gaze_values, np.linspace(0, 1, n_gaze_bins+1)
    ))
    if len(gaze_edges) < 3:
        raise ValueError("Gaze-to-alternative distances have too little variation")
    gaze_display_edges = gaze_edges.copy()
    gaze_edges[0] = -np.inf
    gaze_edges[-1] = np.inf
    rows = []
    for model in MODEL_ORDER:
        current = predictions.loc[
            predictions["model"].astype(str).eq(model), [
                "value_advantage_z", gaze_column, "outcome",
                "cv_probability", "weight",
            ]
        ].copy()
        valid = (
            np.isfinite(current["value_advantage_z"])
            & np.isfinite(current[gaze_column])
            & (current[gaze_column] <= gaze_upper)
            & np.isfinite(current["outcome"])
            & np.isfinite(current["cv_probability"])
            & np.isfinite(current["weight"]) & (current["weight"] > 0)
        )
        current = current.loc[valid].copy()
        if current.empty:
            continue
        lower = float(current["value_advantage_z"].quantile(
            1.0-upper_quantile
        ))
        upper = float(current["value_advantage_z"].quantile(upper_quantile))
        current = current.loc[
            current["value_advantage_z"].between(lower, upper)
        ].copy()
        value_values = np.sort(
            current["value_advantage_z"].to_numpy(dtype=float)
        )
        value_edges = np.unique(np.quantile(
            value_values, np.linspace(0, 1, n_value_bins+1)
        ))
        if len(value_edges) < 3:
            continue
        value_display_edges = value_edges.copy()
        value_edges[0] = -np.inf
        value_edges[-1] = np.inf
        current["gaze_bin"] = pd.cut(
            current[gaze_column], bins=gaze_edges,
            labels=False, include_lowest=True,
        )
        current["value_bin"] = pd.cut(
            current["value_advantage_z"], bins=value_edges,
            labels=False, include_lowest=True,
        )
        current["weighted_value"] = (
            current["weight"]*current["value_advantage_z"]
        )
        current["weighted_gaze_distance"] = (
            current["weight"]*current[gaze_column]
        )
        current["observed_mass"] = current["weight"]*current["outcome"]
        current["predicted_mass"] = (
            current["weight"]*current["cv_probability"]
        )
        summary = current.groupby(
            ["gaze_bin", "value_bin"], observed=True, sort=True,
        ).agg(
            n_intervals=("outcome", "size"),
            posterior_risk_weight=("weight", "sum"),
            weighted_value_sum=("weighted_value", "sum"),
            weighted_gaze_distance_sum=("weighted_gaze_distance", "sum"),
            observed_switch_mass=("observed_mass", "sum"),
            predicted_switch_mass=("predicted_mass", "sum"),
        ).reset_index()
        value_bin = summary["value_bin"].to_numpy(dtype=int)
        gaze_bin = summary["gaze_bin"].to_numpy(dtype=int)
        summary["value_bin_lower_z"] = value_display_edges[value_bin]
        summary["value_bin_upper_z"] = value_display_edges[value_bin+1]
        summary["gaze_bin_lower_deg"] = gaze_display_edges[gaze_bin]
        summary["gaze_bin_upper_deg"] = gaze_display_edges[gaze_bin+1]
        summary.insert(0, "model", model)
        rows.append(summary)
    if not rows:
        raise ValueError("No valid value-by-gaze observations are available")
    table = pd.concat(rows, ignore_index=True)
    denominator = table["posterior_risk_weight"]
    table["mean_value_advantage_z"] = (
        table["weighted_value_sum"]/denominator
    )
    table["mean_gaze_distance_other_deg"] = (
        table["weighted_gaze_distance_sum"]/denominator
    )
    table["observed_switch_probability"] = (
        table["observed_switch_mass"]/denominator
    )
    table["predicted_switch_probability"] = (
        table["predicted_switch_mass"]/denominator
    )
    table["prediction_error"] = (
        table["predicted_switch_probability"]
        - table["observed_switch_probability"]
    )
    return table.drop(columns=[
        "weighted_value_sum", "weighted_gaze_distance_sum",
    ])


def plot_switch_probability_by_value_and_gaze_distance(
    fit, *, dataset=None, n_value_bins=10, n_gaze_bins=3,
    upper_quantile=.99,
):
    """Plot value calibration within gaze-to-alternative distance bins."""
    table = switch_probability_by_value_and_gaze_distance_table(
        fit, dataset=dataset, n_value_bins=n_value_bins,
        n_gaze_bins=n_gaze_bins, upper_quantile=upper_quantile,
    )
    gaze_bins = sorted(table["gaze_bin"].astype(int).unique())
    colors = dict(zip(
        gaze_bins,
        plt.get_cmap("viridis")(np.linspace(.12, .88, len(gaze_bins))),
    ))
    figure, axes = plt.subplots(
        1, len(MODEL_ORDER), figsize=(14, 4.3), sharey=False,
        constrained_layout=True,
    )
    for axis, model in zip(axes, MODEL_ORDER):
        for gaze_bin in gaze_bins:
            current = table.loc[
                table["model"].eq(model)
                & table["gaze_bin"].eq(gaze_bin)
            ].sort_values("value_bin")
            if current.empty:
                continue
            color = colors[gaze_bin]
            axis.plot(
                current["mean_value_advantage_z"],
                current["observed_switch_probability"],
                "o--", color=color, lw=1.3, ms=3.5, alpha=.75,
            )
            axis.plot(
                current["mean_value_advantage_z"],
                current["predicted_switch_probability"],
                "o-", color=color, lw=1.8, ms=3.5,
            )
        axis.axvline(0, color=".65", lw=.8, linestyle="--")
        axis.set_title(model.replace("_", " "))
        axis.set_xlabel("alternative value advantage (training-fold scale)")
        axis.set_ylabel("P(switch to alternative | current target tracked)")
        axis.grid(alpha=.2)
    from matplotlib.lines import Line2D
    bin_handles = []
    reference = table.loc[table["model"].eq("no_learning")]
    for gaze_bin in gaze_bins:
        row = reference.loc[reference["gaze_bin"].eq(gaze_bin)].iloc[0]
        label = (
            f"gaze–other {row['gaze_bin_lower_deg']:.2g}–"
            f"{row['gaze_bin_upper_deg']:.2g}°"
        )
        bin_handles.append(Line2D(
            [0], [0], color=colors[gaze_bin], lw=2, label=label,
        ))
    bin_handles.extend([
        Line2D([0], [0], color="black", lw=1.3, linestyle="--",
               marker="o", ms=3, label="HMM posterior observed"),
        Line2D([0], [0], color="black", lw=1.8, linestyle="-",
               marker="o", ms=3, label="held-out predicted"),
    ])
    axes[-1].legend(handles=bin_handles, frameon=False, fontsize=8)
    figure.suptitle(
        "Does the gaze-to-alternative control explain switch probability?"
    )
    return figure, axes, table


def plot_across_session_parameters(fit):
    """Plot fold-specific RW, Kalman, and RW-hazard parameters."""
    parameters = fit["fold_parameters"]
    rw = parameters.loc[parameters["model"] == "rescorla_wagner"].copy()
    kalman = parameters.loc[
        parameters["model"] == "positive_event_kalman"
    ].copy()
    specs = (
        (rw, "rw_positive_learning_rate", r"RW $\alpha_+$", (0, 1), "#009E73"),
        (rw, "rw_negative_learning_rate", r"RW $\alpha_-$", (0, 1), "#009E73"),
        (kalman, "kalman_internal_observation_sd_deg",
         "Kalman extra internal observation SD (deg)", None, "#AA4499"),
        (kalman, "kalman_process_sd_deg_sqrt_sec", r"Kalman process SD (deg/$\sqrt{s}$)", None, "#AA4499"),
        (rw, "baseline_rate_per_s", "RW baseline rate / s", None, "#009E73"),
        (rw, "beta_switch_value", "RW directional value coefficient", None, "#009E73"),
        (rw, "sensory_gamma", "RW sensory attenuation", None, "#009E73"),
        (rw, "beta_gaze_error_tracked_deg", "RW gaze-error control", None, "#009E73"),
    )
    figure, axes = plt.subplots(2, 4, figsize=(15, 7), constrained_layout=True)
    for axis, (source, column, title, limits, color) in zip(axes.flat, specs):
        values = source[column].to_numpy(float)
        x = np.ones(len(values)) + np.linspace(-.05, .05, len(values))
        axis.scatter(x, values, color=color, alpha=.65)
        mean = float(np.mean(values)); sd = float(np.std(values, ddof=1)) if len(values)>1 else 0
        axis.errorbar(1, mean, yerr=sd, fmt="o", color="black", capsize=4)
        axis.set(title=title, xticks=[])
        if limits is not None:
            axis.set_ylim(*limits)
        axis.grid(axis="y", alpha=.2)
    figure.suptitle("Shared across-session parameters: fold dots, mean +/- SD")
    return figure, axes


def plot_across_session_calibration(fit, n_bins=8):
    """Plot observed and held-out switch mass against fitted value advantage."""
    predictions = fit["predictions"].copy()
    figure, axes = plt.subplots(
        1, len(MODEL_ORDER), figsize=(4.4*len(MODEL_ORDER), 4.2),
        sharey=True, constrained_layout=True,
    )
    rows = []
    for axis, model in zip(axes, MODEL_ORDER):
        current = predictions.loc[predictions["model"] == model].copy()
        current["bin"] = pd.qcut(
            current["value_advantage_z"].rank(method="first"),
            min(int(n_bins), len(current)), labels=False,
        )
        for bin_number, group in current.groupby("bin", sort=True):
            exposure = float(np.sum(group["weight"] * group["duration_sec"]))
            observed = float(np.sum(group["weight"] * group["outcome"])) / exposure
            predicted = float(np.sum(group["weight"] * group["cv_probability"])) / exposure
            x = float(np.average(group["value_advantage_z"], weights=group["weight"]*group["duration_sec"]))
            rows.append({"model": model, "bin": int(bin_number),
                         "value_advantage_z": x, "observed_rate": observed,
                         "predicted_rate": predicted})
        plot = pd.DataFrame(rows)
        plot = plot.loc[plot["model"] == model]
        axis.plot(plot["value_advantage_z"], plot["observed_rate"], "o-",
                  color="black", label="observed posterior switch rate")
        axis.plot(plot["value_advantage_z"], plot["predicted_rate"], "o-",
                  color="#7B3294", label="held-out prediction")
        axis.axvline(0, color=".75", lw=.8)
        axis.set(title=model.replace("_", " "), xlabel="value advantage (ideal scale)")
        axis.grid(alpha=.2)
    axes[0].set_ylabel("switch mass / target exposure (s$^{-1}$)")
    axes[-1].legend(frameon=False, fontsize=8)
    return figure, axes, pd.DataFrame(rows)


def plot_across_session_calibration_by_coherence(
    fit, *, dataset=None, n_bins=8, easiest_first=True,
):
    """Panel held-out value calibration by target coherence."""
    _attach_prediction_step_column(fit, dataset, "target_visibility")
    predictions = fit["predictions"]
    conditions = sorted(
        predictions["target_visibility"].dropna().unique(),
        reverse=bool(easiest_first),
    )
    if not conditions:
        raise ValueError("No target-visibility conditions are available")
    colors = {
        "no_learning": "#D55E00", "ideal_observer": "#0072B2",
        "rescorla_wagner": "#009E73", "positive_event_kalman": "#AA4499",
    }
    rows = []
    for model in MODEL_ORDER:
        for condition in conditions:
            current = predictions.loc[
                predictions["model"].astype(str).eq(model)
                & predictions["target_visibility"].eq(condition)
            ].copy()
            valid = (
                np.isfinite(current["value_advantage_z"])
                & np.isfinite(current["outcome"])
                & np.isfinite(current["cv_probability"])
                & np.isfinite(current["weight"]) & (current["weight"] > 0)
                & np.isfinite(current["duration_sec"])
                & (current["duration_sec"] > 0)
            )
            current = current.loc[valid].copy()
            if current.empty:
                continue
            current["bin"] = pd.qcut(
                current["value_advantage_z"].rank(method="first"),
                min(int(n_bins), len(current)), labels=False,
            )
            for bin_number, group in current.groupby("bin", sort=True):
                exposure = float(np.sum(
                    group["weight"]*group["duration_sec"]
                ))
                if not np.isfinite(exposure) or exposure <= 0:
                    continue
                row = {
                    "target_visibility": condition,
                    "model": model, "bin": int(bin_number),
                    "value_advantage_z": float(np.average(
                        group["value_advantage_z"],
                        weights=group["weight"]*group["duration_sec"],
                    )),
                    "observed_rate": float(np.sum(
                        group["weight"]*group["outcome"]
                    ))/exposure,
                    "predicted_rate": float(np.sum(
                        group["weight"]*group["cv_probability"]
                    ))/exposure,
                    "posterior_exposure_sec": exposure,
                    "n_intervals": len(group),
                }
                rows.append(row)
    calibration = pd.DataFrame(rows)
    figure, axes = plt.subplots(
        len(MODEL_ORDER), len(conditions),
        figsize=(3.8*len(conditions), 2.9*len(MODEL_ORDER)),
        sharex=False, sharey=True, squeeze=False,
        constrained_layout=True,
    )
    for row, model in enumerate(MODEL_ORDER):
        for column, condition in enumerate(conditions):
            axis = axes[row, column]
            plot = calibration.loc[
                calibration["model"].eq(model)
                & calibration["target_visibility"].eq(condition)
            ].sort_values("bin")
            if not plot.empty:
                axis.plot(
                    plot["value_advantage_z"], plot["observed_rate"],
                    "o--", color="black", lw=1.3, ms=3.2,
                    label="HMM posterior observed",
                )
                axis.plot(
                    plot["value_advantage_z"], plot["predicted_rate"],
                    "o-", color=colors[model], lw=1.8, ms=3.5,
                    label="held-out predicted",
                )
            axis.axvline(0, color=".75", lw=.8)
            axis.grid(alpha=.2)
            if row == 0:
                try:
                    condition_label = f"{float(condition):g}"
                except (TypeError, ValueError):
                    condition_label = str(condition)
                axis.set_title(f"coherence = {condition_label}")
            if row == len(MODEL_ORDER)-1:
                axis.set_xlabel("value advantage (training-fold scale)")
            if column == 0:
                axis.set_ylabel(
                    model.replace("_", " ")
                    + "\nswitch rate (s$^{-1}$)"
                )
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color="black", lw=1.3, linestyle="--",
               marker="o", ms=3, label="HMM posterior observed"),
        Line2D([0], [0], color="black", lw=1.8, linestyle="-",
               marker="o", ms=3, label="held-out predicted"),
    ]
    axes[0, -1].legend(handles=handles, frameon=False, fontsize=8)
    figure.suptitle("Held-out value calibration: model x coherence")
    return figure, axes, calibration

