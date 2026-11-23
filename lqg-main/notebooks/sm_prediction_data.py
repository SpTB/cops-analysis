"""Shared discovery and preparation of held-out SM/SM3 state predictions."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

import cops_eye
import sessionio
import tid
from cops_animals import single_animal
from cops_artifacts import load_joblib_portable




@lru_cache(maxsize=64)
def _fitted_latency_from_prediction_file(prediction_file):
    """Resolve the SM/SM3 day latency paired with a prediction CSV."""
    prediction_file = Path(prediction_file).expanduser().resolve()
    # Newer/externally generated CSVs may carry the scalar directly.
    try:
        latency_column = pd.read_csv(
            prediction_file, usecols=lambda name: name == "sensorimotor_latency_ms"
        )
        if "sensorimotor_latency_ms" in latency_column:
            values = pd.to_numeric(
                latency_column["sensorimotor_latency_ms"], errors="coerce"
            ).dropna().unique()
            if len(values) == 1:
                return float(values[0])
    except (OSError, ValueError):
        pass
    suffix = "_predictions.csv"
    if not prediction_file.name.endswith(suffix):
        raise ValueError(
            f"Cannot infer the fit artifact from prediction file {prediction_file.name!r}"
        )
    fit_name = prediction_file.name[:-len(suffix)] + ".joblib"
    fit_path = prediction_file.parent.parent / "fits" / fit_name
    if not fit_path.is_file():
        raise FileNotFoundError(
            "The fitted SM/SM3 latency is not in the prediction CSV and its "
            f"matching artifact was not found: {fit_path}"
        )
    try:
        import joblib
    except ImportError as exc:
        raise ImportError("Reading fitted SM/SM3 latency requires joblib") from exc
    artifact = load_joblib_portable(fit_path)
    candidates = []
    for top_name in ("independent", "two_stage"):
        top = artifact.get(top_name, {}) if isinstance(artifact, dict) else {}
        calibration = top.get("calibration", {}) if isinstance(top, dict) else {}
        if isinstance(calibration, dict):
            candidates.append(calibration.get("sensorimotor_latency_ms"))
    candidates.extend([
        artifact.get("sensorimotor_latency_ms") if isinstance(artifact, dict) else None,
        artifact.get("day_sensorimotor_latency_ms") if isinstance(artifact, dict) else None,
    ])
    for value in candidates:
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(value) and value > 0:
            return value
    raise KeyError(f"No fitted sensorimotor latency was found in {fit_path}")


def resolve_prepared_latency_ms(prepared, value):
    if isinstance(value, str):
        if value.strip().lower() != "fitted":
            raise ValueError("sensorimotor_latency_ms must be numeric or 'fitted'")
        value = prepared.get("fitted_sensorimotor_latency_ms")
        if value is None:
            prediction_file = prepared.get("predictions_file")
            if prediction_file is None:
                raise ValueError(
                    "No fitted latency or prediction artifact is attached to these data"
                )
            value = _fitted_latency_from_prediction_file(prediction_file)
            prepared["fitted_sensorimotor_latency_ms"] = float(value)
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError("sensorimotor_latency_ms must be finite and nonnegative")
    return value


def find_state_predictions(prediction_root, animal, date, model="auto"):
    """Resolve the saved day-level SM or SM3 held-out prediction CSV."""
    root = Path(prediction_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Prediction folder does not exist: {root}")
    animal_name = single_animal(animal)
    date_name = sessionio.normalize_date(date)
    model = str(model).strip().lower()
    patterns = {
        "sm": f"{animal_name}_{date_name}_targetidsens_random_effect_cv*_predictions.csv",
        "sm3": f"{animal_name}_{date_name}_targetidsens3_distance_gated_random_effect_cv*_predictions.csv",
    }
    if model not in {"auto", "sm", "sm3"}:
        raise ValueError("model must be auto, sm, or sm3")
    order = ("sm3", "sm") if model == "auto" else (model,)
    matches = []
    for kind in order:
        candidates = sorted(
            root.glob(patterns[kind]),
            key=lambda path: (path.stat().st_mtime, path.name),
            reverse=True,
        )
        if candidates:
            matches.append((kind, candidates[0]))
            if model == "auto":
                break
    if not matches:
        searched = ", ".join(patterns[kind] for kind in order)
        raise FileNotFoundError(
            f"No {model.upper()} prediction CSV for {animal_name} {date_name} "
            f"in {root}. Searched: {searched}"
        )
    kind, path = matches[0]
    print(f"Using {kind.upper()} predictions: {path.name}")
    return path


def prepare_state_data(
    ex_path,
    predictions_file,
    *,
    block=1,
    modeling_export=None,
    save_modeling_export=False,
    modeling_output_root=None,
    include_pre_trials=True,
    background_noise_gt=0.0,
):
    """Load one raw ex session and align its step data to held-out HMM states.

    The raw file is passed through the authoritative MATLAB modeling export so
    gaze calibration, target canonicalization, and trial/step alignment match
    the SM/SM3 fits. ``predictions_file`` is the CSV saved with the CV model.
    """
    ex_path = Path(ex_path).expanduser().resolve()
    if modeling_export is None:
        modeling_export = sessionio.ensure_modeling_export(
            ex_path,
            output_root=modeling_output_root,
            block_num=int(block) if modeling_output_root is not None else None,
            include_pre_trials=bool(include_pre_trials),
            save=bool(save_modeling_export),
        )
    modeling_export = Path(modeling_export).expanduser().resolve()
    data = tid.load_tid_data(
        modeling_export,
        background_noise_gt=background_noise_gt,
        convert_to_degrees=True,
    )
    if data["position_unit"] != "deg":
        raise ValueError("The modeling export needs valid geometry for degree conversion")
    if data.get("reward_center") is None:
        raise ValueError("The modeling export has no trialMeta.rewardCenterPx")

    predictions_file = Path(predictions_file).expanduser().resolve()
    predictions = pd.read_csv(predictions_file)
    required = {"trial_no", "step"}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Prediction CSV is missing columns: {sorted(missing)}")
    if "block" in predictions.columns:
        predictions = predictions.loc[
            pd.to_numeric(predictions["block"], errors="coerce") == int(block)
        ].copy()
    if predictions.empty:
        raise ValueError(f"No prediction rows remain for block={block}")

    shape = data["mask"].shape
    probability_names = [
        "predictive_pTLeft", "predictive_pTRight", "predictive_pNonTracking",
        "filtered_pTLeft", "filtered_pTRight", "filtered_pNonTracking",
        "smoothed_pTLeft", "smoothed_pTRight", "smoothed_pNonTracking",
    ]
    probabilities = {
        name: np.full(shape, np.nan, dtype=float)
        for name in probability_names if name in predictions.columns
    }
    row_for_trial = {
        int(trial_no): row for row, trial_no in enumerate(data["trial_idx"])
    }
    step_lookup = []
    for row in range(shape[0]):
        step_lookup.append({
            int(step): index
            for index, step in enumerate(data["step"][row])
            if np.isfinite(step)
        })
    matched = 0
    for record in predictions.itertuples(index=False):
        trial_no = int(getattr(record, "trial_no"))
        step = getattr(record, "step")
        if not np.isfinite(step) or trial_no not in row_for_trial:
            continue
        row = row_for_trial[trial_no]
        index = step_lookup[row].get(int(step))
        if index is None:
            continue
        for name, values in probabilities.items():
            value = getattr(record, name)
            values[row, index] = float(value) if np.isfinite(value) else np.nan
        matched += 1
    if matched == 0:
        raise ValueError("No prediction trial/step rows matched the selected ex session")
    raw_ex = loadmat(ex_path, simplify_cells=True, variable_names=["ex"])["ex"]
    raw_trials = cops_eye.as_trials(raw_ex["Trials"])
    native_eye = {}
    center_px = np.asarray(raw_ex["fix"]["PCtr"], float).reshape(-1)[:2]
    for trial_no in data["trial_idx"]:
        trial_no = int(trial_no)
        if trial_no < 1 or trial_no > len(raw_trials):
            continue
        trial = raw_trials[trial_no - 1]
        if "Eye" not in trial or "v" not in trial["Eye"]:
            continue
        eye = cops_eye.native_trial_eye(raw_ex, trial, screen_only=True)
        scale = eye["pixels_per_degree"]
        native_eye[trial_no] = {
            "time": eye["time"], "valid": eye["valid"],
            "gaze_deg": np.column_stack([
                (eye["x_px"] - center_px[0]) / scale,
                (eye["y_px"] - center_px[1]) / scale,
            ]),
        }
    return {
        "schema": "attractor-step-data-v1",
        "ex_path": str(ex_path),
        "modeling_export": str(modeling_export),
        "predictions_file": str(predictions_file),
        "block": int(block),
        "data": data,
        "probabilities": probabilities,
        "native_eye": native_eye,
        "matched_prediction_rows": int(matched),
    }


def prepare_state_day(
    data_root,
    animal,
    date,
    predictions_file,
    *,
    save_modeling_exports=False,
    modeling_output_root=None,
    include_pre_trials=True,
    background_noise_gt=0.0,
):
    """Prepare every chronological ex session in a day against one CV CSV."""
    animal = single_animal(animal)
    sessions = sessionio.list_session_files(data_root, animal, date)
    prediction_header = pd.read_csv(
        Path(predictions_file).expanduser().resolve(), usecols=lambda name: name == "block"
    )
    available_blocks = None
    if "block" in prediction_header.columns:
        available_blocks = set(
            pd.to_numeric(prediction_header["block"], errors="coerce")
            .dropna().astype(int).tolist()
        )
    prepared = []
    for block, ex_path in enumerate(sessions, start=1):
        if available_blocks is not None and block not in available_blocks:
            print(f"Skipping block {block}: no rows in the prediction CSV")
            continue
        print(f"Preparing block {block}/{len(sessions)}: {ex_path.name}")
        prepared.append(prepare_state_data(
            ex_path,
            predictions_file,
            block=block,
            save_modeling_export=save_modeling_exports,
            modeling_output_root=modeling_output_root,
            include_pre_trials=include_pre_trials,
            background_noise_gt=background_noise_gt,
        ))
    if not prepared:
        raise ValueError("None of the raw day blocks matched prediction CSV blocks")
    return {
        "schema": "attractor-step-day-v1",
        "animal": str(animal), "date": str(date),
        "blocks": prepared,
        "predictions_file": str(Path(predictions_file).expanduser().resolve()),
    }


def state_arrays(prepared, estimate):
    estimate = str(estimate).strip().lower()
    if estimate not in {"predictive", "filtered", "smoothed"}:
        raise ValueError("state_estimate must be predictive, filtered, or smoothed")
    probabilities = prepared["probabilities"]
    left_name = f"{estimate}_pTLeft"
    if left_name not in probabilities:
        raise ValueError(f"Prediction CSV has no {left_name}")
    left = probabilities[left_name]
    right_name = f"{estimate}_pTRight"
    right = probabilities.get(right_name, 1.0 - left)
    nontracking = probabilities.get(
        f"{estimate}_pNonTracking", np.full_like(left, np.nan)
    )
    is_three_state = np.any(np.isfinite(nontracking))
    if not is_three_state:
        nontracking = np.zeros_like(left)
    stack = np.stack([left, right, nontracking], axis=2)
    finite = np.all(np.isfinite(stack), axis=2)
    state = np.full(left.shape, np.nan)
    state[finite] = np.argmax(stack[finite], axis=1) + 1
    confidence = np.full(left.shape, np.nan)
    confidence[finite] = np.max(stack[finite], axis=1)
    # State 3 is N. The event detector retains only states 1 and 2.
    return state, confidence, is_three_state


def resolve_date_range(date_from, date_to, *, default_from="Jul02"):
    """Apply the shared notebook date-range defaults.

    An empty start uses July 2 of the default/session year.  An empty end is
    deliberately left as ``None`` so ``discover_sm_days`` selects the newest
    available date, matching the batch-notebook convention.
    """
    if date_from is None or str(date_from).strip() == "":
        date_from = default_from
    if date_to is not None and str(date_to).strip() == "":
        date_to = None
    return date_from, date_to



# Compatibility names for notebooks written before this shared extraction.
_resolve_prepared_latency_ms = resolve_prepared_latency_ms
find_attractor_predictions = find_state_predictions
prepare_attractor_data = prepare_state_data
prepare_attractor_day = prepare_state_day
_state_arrays = state_arrays
_resolve_attractor_date_range = resolve_date_range

