"""Session loading and reward-event auditing for reward-learning models."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.io import loadmat
from scipy.optimize import least_squares
from scipy.special import log_ndtr, logsumexp


_SESSION_TIME = re.compile(r"^[A-Za-z]+_(\d{1,2})\.(\d{2})")
MAP_MARKER_COLOR = "#00E5FF"


def _plot_map_marker(axis, x, y, *, markersize=11, label="MAP center"):
    """Draw a cyan MAP '+' with a black halo for contrast on heatmaps."""
    line, = axis.plot(
        x, y, "+", color=MAP_MARKER_COLOR, ms=markersize, mew=2.2,
        linestyle="none", label=label, zorder=8,
    )
    line.set_path_effects([
        path_effects.Stroke(linewidth=4.2, foreground="black"),
        path_effects.Normal(),
    ])
    return line


def _reward_sigma_px(source):
    """Return the session reward-field SD in pixels when available."""
    if isinstance(source, dict):
        try:
            direct = float(source.get("reward_sigma_px", np.nan))
        except (TypeError, ValueError):
            direct = np.nan
        if np.isfinite(direct) and direct > 0:
            return direct
        source = source.get("steps")
    if not isinstance(source, pd.DataFrame) or "reward_sigma_px" not in source:
        return np.nan
    values = source["reward_sigma_px"].to_numpy(dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    return float(np.median(values)) if values.size else np.nan


def _plot_reward_marker(axis, center, *, radius_px=np.nan, label="true center"):
    """Draw the reward center and its dashed one-SD reward-field circle."""
    center = np.asarray(center, dtype=float).reshape(-1)
    if center.size < 2 or not np.all(np.isfinite(center[:2])):
        return
    axis.plot(
        center[0], center[1], "+", color="#00A65A", ms=12, mew=2.5,
        linestyle="none", label=label, zorder=7,
    )
    if np.isfinite(radius_px) and radius_px > 0:
        axis.add_patch(plt.Circle(
            center[:2], radius_px, fill=False, edgecolor="#00A65A",
            linestyle="--", linewidth=1.6, alpha=0.95,
            label="reward field (1 SD)", zorder=6,
        ))


def _field(value, name, default=None):
    return getattr(value, name, default)


def _scalar(value, default=np.nan):
    if value is None:
        return default
    array = np.asarray(value)
    if array.size == 0:
        return default
    try:
        result = float(array.reshape(-1)[0])
    except (TypeError, ValueError):
        return default
    return result if np.isfinite(result) else default


def _text(value, default=""):
    if value is None:
        return default
    array = np.asarray(value)
    if array.size == 0:
        return default
    return str(array.reshape(-1)[0])


def _session_sort_key(path):
    match = _SESSION_TIME.match(path.name)
    if match:
        hour, minute = (int(part) for part in match.groups())
        return (0, hour * 60 + minute, path.name.lower())
    return (1, path.stat().st_mtime, path.name.lower())


def normalize_date(date):
    """Normalize YYYY-MM-DD, YYYY_MM_DD, or YYYY.MM.DD to the folder format."""
    value = str(date).strip().replace("-", ".").replace("_", ".")
    if not re.fullmatch(r"\d{4}\.\d{2}\.\d{2}(?:.*)?", value):
        raise ValueError(
            f"Could not interpret date {date!r}; use a value such as '2026.07.29'"
        )
    return value


def list_session_files(base_path, monkey, date, source_folder="experimental"):
    """List task MAT files in chronological filename-time order."""
    base_path = Path(base_path)
    monkey = str(monkey).strip().lower()
    if monkey not in {"kaki", "lychee"}:
        raise ValueError("monkey must be 'kaki' or 'lychee'")
    date = normalize_date(date)
    source_folder = str(source_folder).strip()
    if not source_folder or Path(source_folder).name != source_folder:
        raise ValueError("source_folder must be a single folder name")
    folder = base_path / monkey / date / source_folder
    if not folder.is_dir():
        raise FileNotFoundError(f"Experimental folder does not exist: {folder}")
    files = [
        path
        for path in folder.glob("*.mat")
        if not path.name.startswith("dailyLog")
        and "EyeCal" not in path.name
        and not path.name.endswith("_modelling_processed.mat")
        and "hmm_predictions" not in path.name
    ]
    files.sort(key=_session_sort_key)
    if not files:
        raise FileNotFoundError(f"No experimental MAT files found in {folder}")
    return files


def session_file_table(base_path, monkey, date, source_folder="experimental"):
    files = list_session_files(base_path, monkey, date, source_folder=source_folder)
    rows = []
    for index, path in enumerate(files, start=1):
        match = _SESSION_TIME.match(path.name)
        encoded_time = (
            f"{int(match.group(1)):02d}:{int(match.group(2)):02d}"
            if match
            else ""
        )
        rows.append(
            {
                "session": index,
                "encoded_time": encoded_time,
                "file_name": path.name,
                "size_mb": path.stat().st_size / (1024**2),
                "path": path,
            }
        )
    return pd.DataFrame(rows)


def select_session_file(
    base_path, monkey, date, session, source_folder="experimental",
):
    """Select a one-based session after sorting by time encoded in filename."""
    files = list_session_files(base_path, monkey, date, source_folder=source_folder)
    session = int(session)
    if session < 1 or session > len(files):
        raise IndexError(
            f"session={session} is outside 1..{len(files)} for "
            f"{monkey}/{normalize_date(date)}"
        )
    return files[session - 1]


def load_ex(path):
    """Load the original MATLAB ``ex`` structure from a v5/v7.3 MAT file.

    SciPy cannot read MATLAB v7.3 (HDF5) structs.  For those files, create a
    cached, compact v7 export containing only the fields used by the reward
    learning code.  This also avoids decoding multi-gigabyte raw eye arrays in
    Python.
    """
    path = Path(path)
    try:
        loaded = loadmat(
            path,
            variable_names=["ex"],
            squeeze_me=True,
            struct_as_record=False,
        )
    except NotImplementedError as error:
        if "v7.3" not in str(error):
            raise
        compact_path = ensure_reward_learning_ex_export(path)
        loaded = loadmat(
            compact_path,
            variable_names=["ex"],
            squeeze_me=True,
            struct_as_record=False,
        )
    if "ex" not in loaded:
        raise KeyError(f"{path} does not contain an 'ex' variable")
    ex = loaded["ex"]
    if _field(ex, "Trials") is None:
        raise ValueError(f"The ex structure in {path} has no Trials field")
    return ex


def ensure_reward_learning_ex_export(source_path, output_path=None, force=False):
    """Create/reuse a compact classic-MAT copy of a MATLAB v7.3 ``ex``.

    The raw reward-switch files can be several GB.  MATLAB reads their HDF5
    representation and writes only the modest subset required downstream.
    The result is cached beside the other reward-learning exports.
    """
    source_path = Path(source_path).expanduser().resolve()
    if output_path is None:
        date_label = source_path.parent.parent.name
        monkey_label = source_path.parent.parent.parent.name
        output_path = (
            Path(__file__).resolve().parent
            / "exports"
            / "rewlearn"
            / f"{monkey_label}_{date_label}_{source_path.stem}_reward_ex.mat"
        )
    output_path = Path(output_path).expanduser().resolve()
    if (
        not force
        and output_path.is_file()
        and output_path.stat().st_mtime >= source_path.stat().st_mtime
    ):
        return output_path

    from cops_matlab import run_matlab_export
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_matlab_export("exportCoPsRewardLearningEx", source_path, output_path,
                      timeout_seconds=1800)
    return output_path


def _matlab_quote(path):
    return str(Path(path)).replace("\\", "/").replace("'", "''")


def ensure_step_gaze_export(source_path, output_path=None, force=False):
    """Create or reuse the authoritative MATLAB step-wise gaze export."""
    source_path = Path(source_path).expanduser().resolve()
    if output_path is None:
        date_label = source_path.parent.parent.name
        monkey_label = source_path.parent.parent.parent.name
        output_path = (
            Path(__file__).resolve().parent
            / "exports"
            / "rewlearn"
            / f"{monkey_label}_{date_label}_{source_path.stem}_step.mat"
        )
    output_path = Path(output_path).expanduser().resolve()
    if (
        not force
        and output_path.is_file()
        and output_path.stat().st_mtime >= source_path.stat().st_mtime
    ):
        return output_path

    from cops_matlab import run_matlab_export
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_matlab_export(
        "exportCoPsTwoTargetLqg", source_path, output_path,
        options=dict(timebase="step", modelType="mixed", useEyeTime=True,
                     onlyGoState=True, mainOnly=False, canonicalizeTargets=True,
                     minFiniteFrac=0), timeout_seconds=600,
    )
    return output_path


def attach_step_gaze(reward_steps, export_path):
    """Attach calibrated gaze and canonical target positions by trial and step."""
    loaded = loadmat(
        export_path,
        variable_names=[
            "gaze", "x1", "x2", "mask", "tRelSec", "step", "trialMeta"
        ],
        squeeze_me=True,
        struct_as_record=False,
    )
    trial_meta = loaded["trialMeta"]
    trial_index = np.asarray(trial_meta.trialIdx, dtype=int).reshape(-1)
    gaze = np.asarray(loaded["gaze"], dtype=float)
    x1 = np.asarray(loaded["x1"], dtype=float)
    x2 = np.asarray(loaded["x2"], dtype=float)
    mask = np.asarray(loaded["mask"], dtype=bool)
    t_rel = np.asarray(loaded["tRelSec"], dtype=float)
    step = np.asarray(loaded["step"], dtype=int)
    if gaze.ndim != 3 or gaze.shape[2] != 2:
        raise ValueError(f"Unexpected gaze export shape: {gaze.shape}")
    n_trial, n_step = step.shape
    flat = pd.DataFrame(
        {
            "trial": np.repeat(trial_index, n_step),
            "step": step.reshape(-1),
            "gaze_x_px": gaze[:, :, 0].reshape(-1),
            "gaze_y_px": gaze[:, :, 1].reshape(-1),
            "gaze_valid": np.all(np.isfinite(gaze), axis=2).reshape(-1),
            "model_mask": mask.reshape(-1),
            "gaze_t_rel_sec": t_rel.reshape(-1),
            "export_t_left_x_px": x1[:, :, 0].reshape(-1),
            "export_t_left_y_px": x1[:, :, 1].reshape(-1),
            "export_t_right_x_px": x2[:, :, 0].reshape(-1),
            "export_t_right_y_px": x2[:, :, 1].reshape(-1),
        }
    )
    flat = flat.loc[flat["step"] >= 1]
    if flat.duplicated(["trial", "step"]).any():
        raise ValueError("Gaze export has duplicate trial/step rows")
    merged = reward_steps.merge(
        flat,
        on=["trial", "step"],
        how="left",
        validate="one_to_one",
    )
    if merged["gaze_t_rel_sec"].isna().all():
        raise ValueError("No reward steps matched the calibrated gaze export")
    for axis in ("x", "y"):
        left_delta = np.abs(
            merged[f"t_left_{axis}_px"]
            - merged[f"export_t_left_{axis}_px"]
        )
        right_delta = np.abs(
            merged[f"t_right_{axis}_px"]
            - merged[f"export_t_right_{axis}_px"]
        )
        if np.nanmax(left_delta.to_numpy()) > 1e-3:
            raise ValueError("TLeft identity differs between reward and gaze exports")
        finite_right = np.isfinite(right_delta)
        if np.any(finite_right) and np.nanmax(right_delta[finite_right]) > 1e-3:
            raise ValueError("TRight identity differs between reward and gaze exports")
    return merged


_GAZE_LEARNING_EXPOSURES = {
    "trial": ("exposure_trial", "trials"),
    "time": ("exposure_time_sec", "seconds"),
    "reward": ("exposure_reward", "reward events"),
}


def build_gaze_reward_learning_table(reward_steps):
    """Build causal step-level gaze-distance learning variables.

    The controlled response is the same signed difference used by
    ``plotGazeRewDist(..., opts.diff=true)``::

        gaze-to-reward distance - closer-target-to-reward distance

    Distances are evaluated for each displayed target step.  Exposure is
    measured at step onset as completed trials, elapsed seconds, or the
    number of reward releases in earlier steps.  Thus the response is never
    used to define its own learning exposure.
    """
    required = {
        "trial", "step", "step_onset_abs", "reward_event_count_in_step",
        "gaze_x_px", "gaze_y_px", "t_left_x_px", "t_left_y_px",
        "t_right_x_px", "t_right_y_px", "reward_center_x_px",
        "reward_center_y_px", "reward_sigma_px", "reward_sigma_deg",
    }
    missing = required.difference(reward_steps.columns)
    if missing:
        raise ValueError(
            "reward_steps is missing gaze-learning fields: "
            + ", ".join(sorted(missing))
        )
    if reward_steps.empty:
        raise ValueError("reward_steps is empty")

    table = reward_steps.copy()
    table["_input_order"] = np.arange(len(table))
    table = table.sort_values(
        ["trial", "step_onset_abs", "step", "_input_order"], kind="stable"
    ).reset_index(drop=True)

    px_per_deg = (
        table["reward_sigma_px"].to_numpy(dtype=float)
        / table["reward_sigma_deg"].to_numpy(dtype=float)
    )
    valid_scale = np.isfinite(px_per_deg) & (px_per_deg > 0)
    if not np.any(valid_scale):
        raise ValueError("No finite positive pixel-per-degree scale is available")
    # A session should have one calibration scale.  Retaining the row-wise
    # value also handles legacy exports with harmless floating-point drift.
    table["px_per_deg"] = px_per_deg

    reward_xy = table[
        ["reward_center_x_px", "reward_center_y_px"]
    ].to_numpy(dtype=float)
    gaze_xy = table[["gaze_x_px", "gaze_y_px"]].to_numpy(dtype=float)
    left_xy = table[["t_left_x_px", "t_left_y_px"]].to_numpy(dtype=float)
    right_xy = table[["t_right_x_px", "t_right_y_px"]].to_numpy(dtype=float)

    gaze_px = np.linalg.norm(gaze_xy - reward_xy, axis=1)
    left_px = np.linalg.norm(left_xy - reward_xy, axis=1)
    right_px = np.linalg.norm(right_xy - reward_xy, axis=1)
    target_distances = np.column_stack([left_px, right_px])
    target_distances[~np.isfinite(target_distances)] = np.inf
    closer_px = np.min(target_distances, axis=1)
    closer_px[~np.isfinite(closer_px)] = np.nan

    table["gaze_reward_distance_deg"] = gaze_px / px_per_deg
    table["closer_target_reward_distance_deg"] = closer_px / px_per_deg
    table["excess_gaze_reward_distance_deg"] = (
        table["gaze_reward_distance_deg"]
        - table["closer_target_reward_distance_deg"]
    )

    first_trial = int(table["trial"].min())
    first_onset = float(table["step_onset_abs"].min())
    table["exposure_trial"] = table["trial"].to_numpy(dtype=float) - first_trial
    table["exposure_time_sec"] = (
        table["step_onset_abs"].to_numpy(dtype=float) - first_onset
    )
    event_count = table["reward_event_count_in_step"].to_numpy(dtype=float)
    if np.any(~np.isfinite(event_count)) or np.any(event_count < 0):
        raise ValueError("reward_event_count_in_step must be finite and nonnegative")
    table["exposure_reward"] = np.r_[0.0, np.cumsum(event_count[:-1])]

    valid = valid_scale & np.isfinite(
        table[
            [
                "gaze_reward_distance_deg",
                "closer_target_reward_distance_deg",
                "excess_gaze_reward_distance_deg",
                "exposure_trial",
                "exposure_time_sec",
                "exposure_reward",
            ]
        ].to_numpy(dtype=float)
    ).all(axis=1)
    if "gaze_valid" in table:
        valid &= table["gaze_valid"].fillna(False).to_numpy(dtype=bool)
    if "model_mask" in table:
        valid &= table["model_mask"].fillna(False).to_numpy(dtype=bool)
    table["gaze_learning_valid"] = valid
    return table.drop(columns="_input_order")


def attach_hmm_target_probabilities(
    reward_steps,
    predictions,
    block=None,
    probability="smoothed",
):
    """Attach HMM target/nontracking probabilities by trial and target step."""
    prediction_table = (
        pd.read_csv(predictions) if isinstance(predictions, (str, Path))
        else predictions.copy()
    )
    if block is not None and "block" in prediction_table:
        prediction_table = prediction_table.loc[
            prediction_table["block"] == int(block)
        ].copy()
    trial_column = "trial_no" if "trial_no" in prediction_table else "trial"
    required = {trial_column, "step"}
    missing = required.difference(prediction_table.columns)
    if missing:
        raise ValueError(
            "HMM predictions are missing alignment fields: "
            + ", ".join(sorted(missing))
        )

    probability = str(probability).strip()
    left_candidates = [f"{probability}_pTLeft", "pTLeft"]
    right_candidates = [f"{probability}_pTRight", "pTRight"]
    nontracking_candidates = [
        f"{probability}_pNonTracking", "pNonTracking"
    ]

    def first_available(candidates):
        return next((column for column in candidates if column in prediction_table), None)

    left_column = first_available(left_candidates)
    right_column = first_available(right_candidates)
    nontracking_column = first_available(nontracking_candidates)
    if left_column is None:
        raise ValueError("HMM predictions contain no target-left probability")

    aligned = prediction_table[[trial_column, "step", left_column]].copy()
    aligned = aligned.rename(
        columns={trial_column: "trial", left_column: "choice_p_left"}
    )
    if right_column is None:
        if nontracking_column is not None:
            aligned["choice_p_right"] = (
                1.0
                - prediction_table[left_column].to_numpy(dtype=float)
                - prediction_table[nontracking_column].to_numpy(dtype=float)
            )
        else:
            aligned["choice_p_right"] = (
                1.0 - prediction_table[left_column].to_numpy(dtype=float)
            )
    else:
        aligned["choice_p_right"] = prediction_table[
            right_column
        ].to_numpy(dtype=float)
    aligned["choice_p_nontracking"] = (
        prediction_table[nontracking_column].to_numpy(dtype=float)
        if nontracking_column is not None
        else 0.0
    )
    aligned["trial"] = np.rint(aligned["trial"]).astype(int)
    aligned["step"] = np.rint(aligned["step"]).astype(int)
    if aligned.duplicated(["trial", "step"]).any():
        raise ValueError(
            "HMM predictions have duplicate trial/step rows; select one block first"
        )

    merged = reward_steps.merge(
        aligned,
        on=["trial", "step"],
        how="left",
        validate="one_to_one",
    )
    return merged


def build_reward_regret_table(
    reward_steps,
    min_tracking_probability=0.5,
):
    """Compute choice regret and total target-oracle reward regret.

    Choice regret conditions on the HMM being in either target-tracking state.
    Total regret compares reconstructed gaze-dependent reward points with the
    benchmark obtained by placing gaze exactly on the better target.  Because
    biased gaze can occasionally outperform that restricted benchmark, the
    signed gap and an explicit oracle-exceeded flag are retained in addition
    to nonnegative regret.
    """
    required = {
        "choice_p_left", "choice_p_right", "gauss_scalar",
        "reward_radius_px", "reward_sigma_px", "gaze_x_px", "gaze_y_px",
        "t_left_x_px", "t_left_y_px", "t_right_x_px", "t_right_y_px",
        "reward_center_x_px", "reward_center_y_px",
    }
    missing = required.difference(reward_steps.columns)
    if missing:
        raise ValueError(
            "reward_steps is missing regret fields: "
            + ", ".join(sorted(missing))
        )
    table = build_gaze_reward_learning_table(reward_steps)

    reward_xy = table[
        ["reward_center_x_px", "reward_center_y_px"]
    ].to_numpy(dtype=float)
    gaze_xy = table[["gaze_x_px", "gaze_y_px"]].to_numpy(dtype=float)
    left_xy = table[["t_left_x_px", "t_left_y_px"]].to_numpy(dtype=float)
    right_xy = table[["t_right_x_px", "t_right_y_px"]].to_numpy(dtype=float)
    sigma = table["reward_sigma_px"].to_numpy(dtype=float)
    scalar = table["gauss_scalar"].to_numpy(dtype=float)
    radius = table["reward_radius_px"].to_numpy(dtype=float)

    def spatial_value(position):
        squared_distance = np.sum(np.square(position - reward_xy), axis=1)
        return 1.0 + (scalar - 1.0) * np.exp(
            -squared_distance / (2.0 * np.square(sigma))
        )

    left_value = spatial_value(left_xy)
    right_value = spatial_value(right_xy)
    gaze_value = spatial_value(gaze_xy)
    oracle_value = np.maximum(left_value, right_value)
    worse_value = np.minimum(left_value, right_value)

    p_left = table["choice_p_left"].to_numpy(dtype=float)
    p_right = table["choice_p_right"].to_numpy(dtype=float)
    tracking_probability = p_left + p_right
    p_left_conditional = np.divide(
        p_left,
        tracking_probability,
        out=np.full_like(p_left, np.nan),
        where=tracking_probability > 0,
    )
    p_right_conditional = np.divide(
        p_right,
        tracking_probability,
        out=np.full_like(p_right, np.nan),
        where=tracking_probability > 0,
    )
    selected_value = (
        p_left_conditional * left_value + p_right_conditional * right_value
    )

    gaze_left_distance = np.linalg.norm(gaze_xy - left_xy, axis=1)
    gaze_right_distance = np.linalg.norm(gaze_xy - right_xy, axis=1)
    gaze_target_distance = np.minimum(gaze_left_distance, gaze_right_distance)
    tracking_closeness = np.clip(1.0 - gaze_target_distance / radius, 0.0, 1.0)
    actual_value = tracking_closeness * gaze_value
    signed_total_gap = oracle_value - actual_value

    table["target_left_reward_points"] = left_value
    table["target_right_reward_points"] = right_value
    table["target_oracle_reward_points"] = oracle_value
    table["target_worse_reward_points"] = worse_value
    table["target_reward_advantage_points"] = oracle_value - worse_value
    table["choice_tracking_probability"] = tracking_probability
    table["choice_selected_reward_points"] = selected_value
    table["choice_regret_reward_points"] = oracle_value - selected_value
    table["tracking_closeness"] = tracking_closeness
    table["actual_gaze_reward_points"] = actual_value
    table["total_reward_gap_points"] = signed_total_gap
    table["total_regret_reward_points"] = np.maximum(signed_total_gap, 0.0)
    table["target_oracle_exceeded"] = signed_total_gap < 0

    common_valid = (
        table["gaze_learning_valid"].to_numpy(dtype=bool)
        & np.isfinite(sigma) & (sigma > 0)
        & np.isfinite(radius) & (radius > 0)
        & np.isfinite(scalar)
    )
    probabilities_valid = (
        np.isfinite(p_left) & np.isfinite(p_right)
        & (p_left >= 0) & (p_right >= 0)
        & (tracking_probability <= 1 + 1e-6)
    )
    table["choice_regret_valid"] = (
        common_valid
        & probabilities_valid
        & (tracking_probability >= float(min_tracking_probability))
        & np.isfinite(table["choice_regret_reward_points"])
    )
    table["total_regret_valid"] = (
        common_valid & np.isfinite(table["total_regret_reward_points"])
    )
    return table


def fit_reward_regret_learning(
    regret_table,
    regret="choice",
    exposure="trial",
    n_bootstrap=500,
    random_state=0,
):
    """Fit a declining exponential to choice or total reward regret."""
    regret = str(regret).strip().lower()
    columns = {
        "choice": ("choice_regret_reward_points", "choice_regret_valid"),
        "total": ("total_regret_reward_points", "total_regret_valid"),
    }
    if regret not in columns:
        raise ValueError("regret must be 'choice' or 'total'")
    response_column, valid_column = columns[regret]
    adapted = regret_table.copy()
    adapted["excess_gaze_reward_distance_deg"] = adapted[response_column]
    adapted["gaze_learning_valid"] = adapted[valid_column]
    result = fit_gaze_reward_learning(
        adapted,
        exposure=exposure,
        n_bootstrap=n_bootstrap,
        random_state=random_state,
    )
    for old, new in {
        "asymptote_deg": "asymptote_reward_points",
        "initial_deg": "initial_reward_points",
        "improvement_deg": "improvement_reward_points",
        "rmse_deg": "rmse_reward_points",
    }.items():
        result[new] = result.pop(old)
    result["regret"] = regret
    result["response_column"] = response_column
    return result


def fit_reward_regret_axes(
    regret_table,
    regret="choice",
    exposures=("trial", "time", "reward"),
    n_bootstrap=500,
    random_state=0,
):
    """Fit one regret measure on each requested exposure axis."""
    return {
        exposure: fit_reward_regret_learning(
            regret_table,
            regret=regret,
            exposure=exposure,
            n_bootstrap=n_bootstrap,
            random_state=random_state,
        )
        for exposure in exposures
    }


def plot_reward_regret_learning(fits, max_points=2500):
    """Plot step regret and its fitted learning curve for each exposure."""
    names = list(fits)
    figure, axes = plt.subplots(
        1, len(names), figsize=(5 * len(names), 4), squeeze=False
    )
    axes = axes.ravel()
    rng = np.random.default_rng(0)
    for axis, name in zip(axes, names):
        result = fits[name]
        data = result["data"]
        x = data[result["exposure_column"]].to_numpy(dtype=float)
        y = data[result["response_column"]].to_numpy(dtype=float)
        keep = (
            np.sort(rng.choice(len(x), max_points, replace=False))
            if len(x) > max_points else np.arange(len(x))
        )
        axis.scatter(x[keep], y[keep], s=8, alpha=0.12, color="0.25", rasterized=True)
        grid = np.linspace(np.nanmin(x), np.nanmax(x), 300)
        prediction = result["asymptote_reward_points"] + result[
            "improvement_reward_points"
        ] * np.exp(-(grid - np.nanmin(x)) / result["tau"])
        axis.plot(grid, prediction, color="tab:purple", linewidth=2.2)
        ci = ""
        if np.isfinite(result["tau_ci_low"]):
            ci = f" [{result['tau_ci_low']:.2g}, {result['tau_ci_high']:.2g}]"
        status = "" if result["tau_identifiable"] else " (weakly identified)"
        axis.set_title(
            f"tau = {result['tau']:.2g}{ci} {result['unit']}{status}"
        )
        axis.set_xlabel(result["unit"] + " before step")
        axis.set_ylabel(result["regret"] + " regret (reward points)")
        axis.axhline(0, color="0.5", linestyle=":", linewidth=1)
    figure.tight_layout()
    return figure, axes


def _fit_gaze_learning_once(x, y, weight):
    """Fit asymptote + improvement * exp(-exposure / tau)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    weight = np.asarray(weight, dtype=float)
    keep = (
        np.isfinite(x) & np.isfinite(y) & np.isfinite(weight) & (weight > 0)
    )
    x, y, weight = x[keep], y[keep], weight[keep]
    if x.size < 8 or np.unique(x).size < 4:
        raise ValueError("At least 8 observations across 4 exposures are required")
    x = x - np.min(x)
    span = float(np.max(x))
    if not np.isfinite(span) or span <= 0:
        raise ValueError("Learning exposure has no positive range")

    early = y[x <= np.quantile(x, 0.2)]
    late = y[x >= np.quantile(x, 0.8)]
    early_level = float(np.nanmedian(early))
    late_level = float(np.nanmedian(late))
    spread = max(float(np.nanpercentile(y, 95) - np.nanpercentile(y, 5)), 1e-3)
    initial = np.asarray(
        [late_level, max(early_level - late_level, spread * 0.05), span / 3]
    )
    lower = np.asarray([np.nanmin(y) - 2 * spread, 0.0, span * 1e-5])
    upper = np.asarray([np.nanmax(y) + 2 * spread, 5 * spread, span * 100])

    sqrt_weight = np.sqrt(weight / np.mean(weight))

    def residual(parameters):
        asymptote, improvement, tau = parameters
        prediction = asymptote + improvement * np.exp(-x / tau)
        return sqrt_weight * (y - prediction)

    fit = least_squares(
        residual,
        np.clip(initial, lower + 1e-12, upper - 1e-12),
        bounds=(lower, upper),
        loss="soft_l1",
        f_scale=max(float(np.nanmedian(np.abs(y - np.nanmedian(y)))), 1e-3),
        max_nfev=5000,
    )
    asymptote, improvement, tau = fit.x
    prediction = asymptote + improvement * np.exp(-x / tau)
    weighted_mean = np.average(y, weights=weight)
    sse = float(np.sum(weight * np.square(y - prediction)))
    sst = float(np.sum(weight * np.square(y - weighted_mean)))
    return {
        "asymptote_deg": float(asymptote),
        "initial_deg": float(asymptote + improvement),
        "improvement_deg": float(improvement),
        "tau": float(tau),
        "half_life": float(tau * np.log(2)),
        "r_squared": float(1 - sse / sst) if sst > 0 else np.nan,
        "rmse_deg": float(np.sqrt(sse / np.sum(weight))),
        "exposure_span": span,
        "success": bool(fit.success),
        "tau_at_upper_bound": bool(tau >= 0.99 * upper[2]),
        "tau_within_observed_span": bool(tau <= span),
        "improvement_at_zero_bound": bool(improvement <= spread * 1e-2),
        "tau_identifiable": bool(
            fit.success
            and tau < 0.99 * upper[2]
            and tau <= span
            and improvement > spread * 1e-2
            and sst > 0
            and sse < sst
        ),
        "prediction": prediction,
        "x_zeroed": x,
    }


def fit_gaze_reward_learning(
    learning_table,
    exposure="trial",
    n_bootstrap=500,
    random_state=0,
):
    """Estimate a gaze-to-reward learning time constant.

    Each target step is an observation, with trials weighted equally so that
    longer trials do not dominate the fit.  Percentile confidence intervals
    resample whole trials and therefore preserve within-trial dependence.
    """
    exposure = str(exposure).strip().lower()
    if exposure not in _GAZE_LEARNING_EXPOSURES:
        raise ValueError("exposure must be 'trial', 'time', or 'reward'")
    exposure_column, unit = _GAZE_LEARNING_EXPOSURES[exposure]
    required = {
        "trial", exposure_column, "excess_gaze_reward_distance_deg",
        "gaze_learning_valid",
    }
    missing = required.difference(learning_table.columns)
    if missing:
        raise ValueError(
            "learning_table is missing fields: " + ", ".join(sorted(missing))
        )

    data = learning_table.loc[learning_table["gaze_learning_valid"]].copy()
    data = data.loc[
        np.isfinite(data[exposure_column])
        & np.isfinite(data["excess_gaze_reward_distance_deg"])
    ]
    if data.empty:
        raise ValueError("No valid gaze-learning rows are available")
    counts = data.groupby("trial")["trial"].transform("size").to_numpy(dtype=float)
    weight = 1.0 / counts
    x = data[exposure_column].to_numpy(dtype=float)
    y = data["excess_gaze_reward_distance_deg"].to_numpy(dtype=float)
    estimate = _fit_gaze_learning_once(x, y, weight)

    n_bootstrap = int(n_bootstrap)
    bootstrap_tau = []
    bootstrap_half_life = []
    if n_bootstrap > 0:
        rng = np.random.default_rng(random_state)
        trial_groups = [group for _, group in data.groupby("trial", sort=False)]
        for _ in range(n_bootstrap):
            sampled = [trial_groups[i] for i in rng.integers(0, len(trial_groups), len(trial_groups))]
            boot = pd.concat(sampled, ignore_index=True)
            # Repeated clusters retain their original exposure coordinates;
            # each sampled trial contributes one unit of total weight.
            cluster_id = np.concatenate(
                [np.full(len(group), i) for i, group in enumerate(sampled)]
            )
            cluster_size = pd.Series(cluster_id).groupby(cluster_id).transform("size")
            try:
                boot_fit = _fit_gaze_learning_once(
                    boot[exposure_column].to_numpy(dtype=float),
                    boot["excess_gaze_reward_distance_deg"].to_numpy(dtype=float),
                    1.0 / cluster_size.to_numpy(dtype=float),
                )
            except (ValueError, RuntimeError):
                continue
            if boot_fit["success"]:
                bootstrap_tau.append(boot_fit["tau"])
                bootstrap_half_life.append(boot_fit["half_life"])

    result = {key: value for key, value in estimate.items() if key not in {"prediction", "x_zeroed"}}
    result.update(
        {
            "exposure": exposure,
            "exposure_column": exposure_column,
            "unit": unit,
            "n_steps": int(len(data)),
            "n_trials": int(data["trial"].nunique()),
            "n_bootstrap_requested": n_bootstrap,
            "n_bootstrap_successful": len(bootstrap_tau),
            "tau_ci_low": np.nan,
            "tau_ci_high": np.nan,
            "half_life_ci_low": np.nan,
            "half_life_ci_high": np.nan,
            "data": data,
        }
    )
    if bootstrap_tau:
        result["tau_ci_low"], result["tau_ci_high"] = np.percentile(
            bootstrap_tau, [2.5, 97.5]
        )
        result["half_life_ci_low"], result["half_life_ci_high"] = np.percentile(
            bootstrap_half_life, [2.5, 97.5]
        )
    return result


def fit_gaze_reward_learning_axes(
    learning_table,
    exposures=("trial", "time", "reward"),
    n_bootstrap=500,
    random_state=0,
):
    """Fit and return time constants for each requested exposure axis."""
    return {
        exposure: fit_gaze_reward_learning(
            learning_table,
            exposure=exposure,
            n_bootstrap=n_bootstrap,
            random_state=random_state,
        )
        for exposure in exposures
    }


def plot_gaze_reward_learning(fits, max_points=2500):
    """Plot step observations and fitted controlled learning curves."""
    names = list(fits)
    figure, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4), squeeze=False)
    axes = axes.ravel()
    rng = np.random.default_rng(0)
    for axis, name in zip(axes, names):
        result = fits[name]
        data = result["data"]
        x = data[result["exposure_column"]].to_numpy(dtype=float)
        y = data["excess_gaze_reward_distance_deg"].to_numpy(dtype=float)
        if len(x) > max_points:
            keep = np.sort(rng.choice(len(x), max_points, replace=False))
        else:
            keep = np.arange(len(x))
        axis.scatter(x[keep], y[keep], s=8, alpha=0.12, color="0.25", rasterized=True)
        grid = np.linspace(np.nanmin(x), np.nanmax(x), 300)
        prediction = result["asymptote_deg"] + result["improvement_deg"] * np.exp(
            -(grid - np.nanmin(x)) / result["tau"]
        )
        axis.plot(grid, prediction, color="tab:blue", linewidth=2.2)
        ci = ""
        if np.isfinite(result["tau_ci_low"]):
            ci = f" [{result['tau_ci_low']:.2g}, {result['tau_ci_high']:.2g}]"
        status = "" if result["tau_identifiable"] else " (weakly identified)"
        axis.set_title(
            f"tau = {result['tau']:.2g}{ci} {result['unit']}{status}"
        )
        axis.set_xlabel(result["unit"] + " before step")
        axis.set_ylabel("gaze distance - closer-target distance (deg)")
        axis.axhline(0, color="0.5", linestyle=":", linewidth=1)
    figure.tight_layout()
    return figure, axes


def _absolute_or_relative(raw_times, trial_start, trial_end, tolerance=1.0):
    """Resolve trial timestamps while retaining an explicit clock label."""
    raw = np.asarray(raw_times, dtype=float).reshape(-1)
    raw = raw[np.isfinite(raw)]
    if raw.size == 0:
        return raw, raw, "none"
    if not np.isfinite(trial_start):
        raise ValueError("Cannot resolve reward clock without a finite TrialStart")

    if np.isfinite(trial_end):
        absolute_score = np.mean(
            (raw >= trial_start - tolerance) & (raw <= trial_end + tolerance)
        )
        shifted = raw + trial_start
        relative_score = np.mean(
            (shifted >= trial_start - tolerance)
            & (shifted <= trial_end + tolerance)
        )
    else:
        absolute_score = float(np.nanmedian(raw) > 60)
        relative_score = float(np.nanmedian(raw) <= 60)

    if absolute_score >= relative_score and absolute_score >= 0.5:
        absolute = raw
        clock = "absolute"
    elif relative_score > absolute_score and relative_score >= 0.5:
        absolute = raw + trial_start
        clock = "trial-relative"
    else:
        raise ValueError(
            "Reward timestamps could not be classified as absolute or "
            "trial-relative"
        )
    return absolute, absolute - trial_start, clock


def _relative_trial_time(raw_time, trial_start):
    value = _scalar(raw_time)
    if not np.isfinite(value) or not np.isfinite(trial_start):
        return np.nan
    if abs(value - trial_start) < 120:
        return value - trial_start
    if -1 <= value <= 120:
        return value
    return np.nan


def _trial_reward_center(ex, trial):
    """Return the Gaussian center in absolute display pixels.

    Saved ``gaussRewardCenterPx`` is texture-map-local in these sessions, so
    the centered texture offset must be added exactly as in the task code.
    """
    graph = _field(_field(_field(ex, "exp"), "CoPs"), "graph")
    texture_dims = np.asarray(
        _field(graph, "texture_dims", []), dtype=float
    ).reshape(-1)
    size_mult = _scalar(_field(graph, "size_mult"))
    screen = _screen_rect(ex)
    gauss_dim = (
        float(texture_dims[0] * size_mult)
        if texture_dims.size and np.isfinite(size_mult)
        else np.nan
    )
    if np.isfinite(gauss_dim):
        offset = np.asarray(
            [
                (screen[2] - gauss_dim) / 2,
                (screen[3] - gauss_dim) / 2,
            ]
        )
        center = np.asarray(
            _field(trial, "gaussRewardCenterPx", []), dtype=float
        ).reshape(-1)
        if center.size >= 2 and np.all(np.isfinite(center[:2])):
            return tuple((offset + center[:2]).astype(float))
    return np.nan, np.nan


def _session_reward_duration(ex):
    cops = _field(_field(ex, "exp"), "CoPs")
    rew = _field(cops, "rew")
    return _scalar(_field(rew, "duration"))


def build_reward_tables(ex):
    """Create trial and event tables while auditing reward timestamp clocks."""
    trials = np.atleast_1d(ex.Trials)
    reward_duration = _session_reward_duration(ex)
    trial_rows = []
    event_rows = []

    for trial_index, trial in enumerate(trials, start=1):
        trial_start = _scalar(_field(trial, "TrialStart"))
        trial_end = _scalar(_field(trial, "TrialEnd"))
        times = _field(trial, "times")
        stim_on_rel = _relative_trial_time(_field(times, "stimOn"), trial_start)
        raw_reward_times = _field(times, "reward", np.asarray([], dtype=float))
        reward_abs, reward_rel, clock = _absolute_or_relative(
            raw_reward_times, trial_start, trial_end
        )
        duration = (
            trial_end - trial_start
            if np.isfinite(trial_start) and np.isfinite(trial_end)
            else np.nan
        )
        in_trial = (
            (reward_rel >= -1e-6)
            & (reward_rel <= duration + 1e-6)
            if np.isfinite(duration)
            else np.ones(reward_rel.size, dtype=bool)
        )
        center_x, center_y = _trial_reward_center(ex, trial)
        direct_reward = np.asarray(
            _field(trial, "reward", np.asarray([], dtype=float)), dtype=float
        ).reshape(-1)
        scaled_reward = np.asarray(
            _field(trial, "scaledReward", np.asarray([], dtype=float)), dtype=float
        ).reshape(-1)
        finite_direct = direct_reward[np.isfinite(direct_reward)]
        finite_scaled = scaled_reward[np.isfinite(scaled_reward)]
        condition = {
            "background_noise": _scalar(_field(trial, "background_noise_lvl")),
            "target_visibility": _scalar(_field(trial, "target_visibility")),
            "target_num": _scalar(_field(trial, "target_num")),
            "run_phase": _text(_field(trial, "runPhase")),
            "joint_block": _scalar(_field(trial, "jointBlockIdx")),
            "joint_block_trial": _scalar(_field(trial, "jointBlockTrialIdx")),
        }
        valid_rel = reward_rel[in_trial]
        valid_abs = reward_abs[in_trial]
        event_iri = np.r_[np.nan, np.diff(valid_rel)] if valid_rel.size else []

        for event_index, (absolute, relative, iri) in enumerate(
            zip(valid_abs, valid_rel, event_iri), start=1
        ):
            event_rows.append(
                {
                    "trial": trial_index,
                    "event": event_index,
                    "reward_time_abs": absolute,
                    "reward_time_trial_sec": relative,
                    "reward_time_stim_sec": (
                        relative - stim_on_rel
                        if np.isfinite(stim_on_rel)
                        else np.nan
                    ),
                    "iri_sec": iri,
                    "clock_mode": clock,
                    **condition,
                }
            )

        analysis_duration = (
            max(duration - stim_on_rel, 0)
            if np.isfinite(duration) and np.isfinite(stim_on_rel)
            else duration
        )
        n_post_stim = int(
            np.sum(valid_rel >= stim_on_rel)
            if np.isfinite(stim_on_rel)
            else valid_rel.size
        )
        trial_rows.append(
            {
                "trial": trial_index,
                "trial_id": _scalar(_field(trial, "ID"), default=trial_index),
                "trial_start_abs": trial_start,
                "trial_end_abs": trial_end,
                "trial_duration_sec": duration,
                "stim_on_trial_sec": stim_on_rel,
                "analysis_duration_sec": analysis_duration,
                "reward_clock_mode": clock,
                "n_reward_events": int(valid_rel.size),
                "n_reward_events_post_stim": n_post_stim,
                "n_reward_events_outside_trial": int(np.sum(~in_trial)),
                "first_reward_stim_sec": (
                    float(valid_rel[0] - stim_on_rel)
                    if valid_rel.size and np.isfinite(stim_on_rel)
                    else np.nan
                ),
                "mean_iri_sec": (
                    float(np.mean(np.diff(valid_rel)))
                    if valid_rel.size >= 2
                    else np.nan
                ),
                "reward_rate_hz": (
                    n_post_stim / analysis_duration
                    if np.isfinite(analysis_duration) and analysis_duration > 0
                    else np.nan
                ),
                "reward_duration_sec": reward_duration,
                "reward_threshold": _scalar(
                    _field(
                        trial,
                        "rewardThreshold",
                        _field(trial, "reward_threshold"),
                    )
                ),
                "reward_center_x_px": center_x,
                "reward_center_y_px": center_y,
                "reward_sigma_px": _scalar(_field(trial, "gaussSigmaPx")),
                "reward_sigma_deg": _scalar(_field(trial, "gaussSigmaDeg")),
                "n_dense_reward_samples": int(finite_direct.size),
                "dense_reward_mean": (
                    float(np.mean(finite_direct)) if finite_direct.size else np.nan
                ),
                "dense_scaled_reward_mean": (
                    float(np.mean(finite_scaled)) if finite_scaled.size else np.nan
                ),
                "reward_accumulated": _scalar(
                    _field(trial, "rewardAccumulated")
                ),
                **condition,
            }
        )

    trial_table = pd.DataFrame(trial_rows)
    event_table = pd.DataFrame(event_rows)
    return trial_table, event_table


def _target_pair_for_step(trial, step):
    positions = np.asarray(
        _field(trial, "targetPositions", np.asarray([], dtype=object))
    ).reshape(-1)
    index = int(step) - 1
    if index < 0 or index >= positions.size:
        return np.full(2, np.nan), np.full(2, np.nan)
    record = positions[index]

    def position(name):
        target = _field(record, name)
        value = np.asarray(_field(target, "pos_abs", []), dtype=float).reshape(-1)
        if value.size >= 2 and np.all(np.isfinite(value[:2])):
            return value[:2].astype(float)
        return np.full(2, np.nan)

    return position("targ1"), position("targ2")


def build_reward_step_table(ex, reward_events):
    """Align releases and target positions to displayed target steps.

    A release occurring during a displayed step is counted in that step. Causal
    history columns are evaluated at step onset, so a release affects the next
    step unless it occurred before the current onset.
    """
    trials = np.atleast_1d(ex.Trials)
    go_state = _scalar(_field(_field(ex, "states"), "GO"), default=6.0)
    rows = []
    assigned_event_rows = []

    for trial_index, trial in enumerate(trials, start=1):
        trial_start = _scalar(_field(trial, "TrialStart"))
        trial_end = _scalar(_field(trial, "TrialEnd"))
        times = _field(trial, "times")
        stim_on_rel = _relative_trial_time(_field(times, "stimOn"), trial_start)
        flip_info = np.asarray(
            _field(trial, "flip_info", np.empty((0, 4))), dtype=float
        )
        frame_step = np.asarray(
            _field(trial, "frameStep", np.asarray([])), dtype=float
        ).reshape(-1)
        frame_state = np.asarray(
            _field(trial, "frameState", np.asarray([])), dtype=float
        ).reshape(-1)
        if flip_info.ndim != 2 or flip_info.shape[1] < 1:
            continue
        n = min(flip_info.shape[0], frame_step.size, frame_state.size)
        frame_time = flip_info[:n, 0]
        frame_step = frame_step[:n]
        frame_state = frame_state[:n]
        valid = (
            np.isfinite(frame_time)
            & np.isfinite(frame_step)
            & (frame_step >= 1)
            & np.isclose(frame_state, go_state)
        )
        frame_time = frame_time[valid]
        frame_step = np.rint(frame_step[valid]).astype(int)
        if frame_time.size == 0:
            continue
        order = np.argsort(frame_time)
        frame_time = frame_time[order]
        frame_step = frame_step[order]

        # First actual display flip for every step, preserving chronological order.
        changes = np.r_[True, frame_step[1:] != frame_step[:-1]]
        displayed_step = frame_step[changes]
        displayed_onset = frame_time[changes]
        keep = np.r_[True, np.diff(displayed_step) > 0]
        displayed_step = displayed_step[keep]
        displayed_onset = displayed_onset[keep]
        if displayed_step.size == 0:
            continue

        first_t1, first_t2 = _target_pair_for_step(trial, displayed_step[0])
        reward_center_x, reward_center_y = _trial_reward_center(ex, trial)
        go_duration = trial_end - (trial_start + stim_on_rel)
        dense_reward = np.asarray(
            _field(trial, "scaledReward", np.asarray([])), dtype=float
        ).reshape(-1)
        dense_reward_rate = (
            np.sum(np.isfinite(dense_reward)) / go_duration
            if np.isfinite(go_duration) and go_duration > 0
            else np.nan
        )
        swap_order = bool(
            np.all(np.isfinite(first_t1))
            and np.all(np.isfinite(first_t2))
            and first_t1[0] > first_t2[0]
        )
        event_subset = (
            reward_events.loc[reward_events["trial"] == trial_index].copy()
            if not reward_events.empty
            else pd.DataFrame()
        )
        event_times = (
            np.sort(event_subset["reward_time_abs"].to_numpy(dtype=float))
            if not event_subset.empty
            else np.asarray([], dtype=float)
        )
        next_onset = np.r_[displayed_onset[1:], trial_end]

        for local_index, (step, onset, offset) in enumerate(
            zip(displayed_step, displayed_onset, next_onset)
        ):
            t1, t2 = _target_pair_for_step(trial, step)
            if swap_order:
                t_left, t_right = t2, t1
            else:
                t_left, t_right = t1, t2
            before = event_times < onset
            during = (event_times >= onset) & (
                event_times < offset if np.isfinite(offset) else True
            )
            prior_count = int(np.sum(before))
            last_reward = event_times[before][-1] if prior_count else np.nan
            rows.append(
                {
                    "trial": trial_index,
                    "step": int(step),
                    "step_onset_abs": float(onset),
                    "step_offset_abs": float(offset),
                    "step_onset_trial_sec": float(onset - trial_start),
                    "step_onset_stim_sec": float(
                        onset - trial_start - stim_on_rel
                    ),
                    "step_duration_sec": float(offset - onset),
                    "reward_count_before_step": prior_count,
                    "time_since_last_reward_sec": (
                        float(onset - last_reward)
                        if np.isfinite(last_reward)
                        else np.nan
                    ),
                    "reward_event_count_in_step": int(np.sum(during)),
                    "reward_event_in_step": bool(np.any(during)),
                    "t_left_x_px": float(t_left[0]),
                    "t_left_y_px": float(t_left[1]),
                    "t_right_x_px": float(t_right[0]),
                    "t_right_y_px": float(t_right[1]),
                    "reward_center_x_px": reward_center_x,
                    "reward_center_y_px": reward_center_y,
                    "reward_sigma_px": _scalar(
                        _field(trial, "gaussSigmaPx")
                    ),
                    "reward_sigma_deg": _scalar(
                        _field(trial, "gaussSigmaDeg")
                    ),
                    "reward_radius_px": _scalar(
                        _field(
                            trial,
                            "rewardRadiusPx",
                            _field(trial, "mainRewardRadiusPx"),
                        )
                    ),
                    "reward_threshold": _scalar(
                        _field(
                            trial,
                            "rewardThreshold",
                            _field(trial, "reward_threshold"),
                        )
                    ),
                    "gauss_scalar": _scalar(_field(trial, "gauss_scalar")),
                    "dense_reward_sample_rate_hz": dense_reward_rate,
                    "target_order_swapped_at_start": swap_order,
                    "background_noise": _scalar(
                        _field(trial, "background_noise_lvl")
                    ),
                    "target_visibility": _scalar(
                        _field(trial, "target_visibility")
                    ),
                    "target_num": _scalar(_field(trial, "target_num")),
                    "run_phase": _text(_field(trial, "runPhase")),
                    "joint_block": _scalar(_field(trial, "jointBlockIdx")),
                    "joint_block_trial": _scalar(
                        _field(trial, "jointBlockTrialIdx")
                    ),
                }
            )
            for absolute in event_times[during]:
                assigned_event_rows.append(
                    {
                        "trial": trial_index,
                        "reward_time_abs": float(absolute),
                        "step": int(step),
                        "step_onset_abs": float(onset),
                        "reward_offset_from_step_sec": float(absolute - onset),
                        "t_left_x_px": float(t_left[0]),
                        "t_left_y_px": float(t_left[1]),
                        "t_right_x_px": float(t_right[0]),
                        "t_right_y_px": float(t_right[1]),
                    }
                )

    step_table = pd.DataFrame(rows)
    assignment_table = pd.DataFrame(assigned_event_rows)
    events = reward_events.copy()
    if not events.empty:
        if assignment_table.empty:
            raise ValueError("No reward releases could be aligned to display steps")
        events = events.merge(
            assignment_table,
            on=["trial", "reward_time_abs"],
            how="left",
            validate="one_to_one",
        )
        missing = events["step"].isna()
        if np.any(missing):
            bad = events.loc[
                missing, ["trial", "event", "reward_time_trial_sec"]
            ]
            raise ValueError(
                f"{int(np.sum(missing))} reward releases could not be aligned "
                f"to a displayed target step:\n{bad.head()}"
            )
        events["step"] = events["step"].astype(int)
    return step_table, events


def _screen_rect(ex):
    setup = _field(ex, "setup")
    rect = np.asarray(_field(setup, "screenRect", []), dtype=float).reshape(-1)
    if rect.size < 4 or not np.all(np.isfinite(rect[:4])):
        raise ValueError("ex.setup.screenRect is required for the belief grid")
    return rect[:4]


def _reward_map_rect(ex):
    screen = _screen_rect(ex)
    graph = _field(_field(_field(ex, "exp"), "CoPs"), "graph")
    texture_dims = np.asarray(
        _field(graph, "texture_dims", []), dtype=float
    ).reshape(-1)
    size_mult = _scalar(_field(graph, "size_mult"))
    if not texture_dims.size or not np.isfinite(size_mult):
        return screen
    gauss_dim = float(texture_dims[0] * size_mult)
    x_offset = (screen[2] - gauss_dim) / 2
    y_offset = (screen[3] - gauss_dim) / 2
    return np.asarray(
        [x_offset, y_offset, x_offset + gauss_dim, y_offset + gauss_dim]
    )


def _square_grid_size(grid_shape, minimum=3):
    """Normalize a scalar (or legacy square pair) to one grid-side size."""
    try:
        values = np.asarray(grid_shape, dtype=float).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError("grid_shape must be one integer") from exc
    if (
        values.size not in (1, 2) or np.any(~np.isfinite(values))
        or np.any(~np.isclose(values, np.round(values)))
    ):
        raise ValueError("grid_shape must be one integer")
    integers = np.round(values).astype(int)
    if integers.size == 2 and integers[0] != integers[1]:
        raise ValueError(
            "grid_shape must be one integer (legacy square pairs are accepted)"
        )
    size = int(integers[0])
    if size < int(minimum):
        raise ValueError(f"grid_shape must be an integer >= {int(minimum)}")
    return size


def _grid_kernel(grid_x, grid_y, position, sigma):
    position = np.asarray(position, dtype=float)
    if position.size < 2 or not np.all(np.isfinite(position[:2])):
        return None
    sigma = float(sigma)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Reward-kernel sigma must be finite and positive")
    return np.exp(
        -(
            (grid_x - position[0]) ** 2
            + (grid_y - position[1]) ** 2
        )
        / (2 * sigma**2)
    )


def _belief_moments(belief, grid_x, grid_y):
    mean_x = float(np.sum(belief * grid_x))
    mean_y = float(np.sum(belief * grid_y))
    var_x = float(np.sum(belief * (grid_x - mean_x) ** 2))
    var_y = float(np.sum(belief * (grid_y - mean_y) ** 2))
    covariance = float(
        np.sum(belief * (grid_x - mean_x) * (grid_y - mean_y))
    )
    entropy = float(-np.sum(belief * np.log(np.clip(belief, 1e-300, None))))
    return mean_x, mean_y, np.sqrt(var_x), np.sqrt(var_y), covariance, entropy


def recover_reward_center(
    ex,
    reward_steps,
    reward_events,
    *,
    grid_shape=101,
    threshold_noise_points=40.0,
    profile_global_scale=True,
):
    """Recover a fixed session reward center from observed release timing.

    Each grid point is treated as a candidate reward center. Calibrated gaze
    and target trajectories determine the reward points that candidate would
    have generated. Points accumulate until every observed release, then reset.
    The score is a Gaussian threshold-crossing likelihood.

    The saved/true reward center is not used while scoring candidates; it is
    attached afterward solely for the recovery diagnostic.
    """
    required = {
        "gaze_x_px", "gaze_y_px", "reward_sigma_px", "reward_radius_px",
        "reward_threshold", "gauss_scalar", "dense_reward_sample_rate_hz",
        "step_onset_abs", "step_offset_abs",
    }
    missing = required.difference(reward_steps.columns)
    if missing:
        raise ValueError(
            "reward_steps is missing recovery fields: "
            + ", ".join(sorted(missing))
        )
    if reward_events.empty:
        raise ValueError("No reward releases are available for recovery")
    threshold_noise_points = float(threshold_noise_points)
    if not np.isfinite(threshold_noise_points) or threshold_noise_points <= 0:
        raise ValueError("threshold_noise_points must be positive")

    ctl = _field(_field(_field(ex, "exp"), "CoPs"), "ctl")
    reward_type = _text(_field(ctl, "reward_type"), default="mult").lower()
    if reward_type != "mult":
        raise NotImplementedError(
            "The recovery test currently supports reward_type='mult'; "
            f"this session uses {reward_type!r}"
        )
    independent = bool(
        round(_scalar(_field(ctl, "independent_accumulation"), default=0))
    )
    if independent:
        raise NotImplementedError(
            "Independent per-target reward accumulation needs a separate "
            "threshold-crossing likelihood"
        )

    n_grid = _square_grid_size(grid_shape)
    reward_rect = _reward_map_rect(ex)
    x_axis = np.linspace(reward_rect[0], reward_rect[2], n_grid)
    y_axis = np.linspace(reward_rect[1], reward_rect[3], n_grid)
    grid_x, grid_y = np.meshgrid(x_axis, y_axis)
    event_lookup = {
        (int(trial), int(step)): np.sort(
            group["reward_time_abs"].to_numpy(dtype=float)
        )
        for (trial, step), group in reward_events.groupby(["trial", "step"])
    }

    sum_predicted_squared = np.zeros_like(grid_x)
    sum_predicted_threshold = np.zeros_like(grid_x)
    sum_threshold_squared = 0.0
    n_scored_events = 0
    ordered = reward_steps.sort_values(
        ["trial", "step_onset_abs", "step"], kind="stable"
    )
    for _, trial_steps in ordered.groupby("trial", sort=True):
        accumulator = np.zeros_like(grid_x)
        for row in trial_steps.itertuples(index=False):
            gaze = np.asarray((row.gaze_x_px, row.gaze_y_px), dtype=float)
            target_positions = [
                np.asarray(
                    (row.t_left_x_px, row.t_left_y_px), dtype=float
                ),
                np.asarray(
                    (row.t_right_x_px, row.t_right_y_px), dtype=float
                ),
            ]
            distances = [
                np.linalg.norm(gaze - position)
                for position in target_positions
                if np.all(np.isfinite(gaze))
                and np.all(np.isfinite(position))
            ]
            radius = float(row.reward_radius_px)
            closeness = (
                max(0.0, 1.0 - min(distances) / radius)
                if distances and np.isfinite(radius) and radius > 0
                else 0.0
            )
            gaze_in_reward_map = (
                np.all(np.isfinite(gaze))
                and reward_rect[0] <= gaze[0] <= reward_rect[2]
                and reward_rect[1] <= gaze[1] <= reward_rect[3]
            )
            if gaze_in_reward_map:
                spatial_kernel = _grid_kernel(
                    grid_x,
                    grid_y,
                    gaze,
                    float(row.reward_sigma_px),
                )
            else:
                spatial_kernel = np.zeros_like(grid_x)
            spatial_reward = 1.0 + (
                float(row.gauss_scalar) - 1.0
            ) * spatial_kernel
            point_rate = (
                float(row.dense_reward_sample_rate_hz)
                * closeness
                * spatial_reward
            )

            onset = float(row.step_onset_abs)
            offset = float(row.step_offset_abs)
            segment_start = onset
            events = event_lookup.get((int(row.trial), int(row.step)), [])
            for event_time in events:
                duration = max(
                    0.0, min(float(event_time), offset) - segment_start
                )
                accumulator += point_rate * duration
                threshold = float(row.reward_threshold)
                sum_predicted_squared += accumulator**2
                sum_predicted_threshold += accumulator * threshold
                sum_threshold_squared += threshold**2
                n_scored_events += 1
                accumulator.fill(0.0)
                segment_start = float(event_time)
            if np.isfinite(offset) and offset > segment_start:
                accumulator += point_rate * (offset - segment_start)

    if n_scored_events != len(reward_events):
        raise RuntimeError(
            f"Scored {n_scored_events} releases but expected "
            f"{len(reward_events)}"
        )
    if profile_global_scale:
        scale = np.divide(
            sum_predicted_threshold,
            sum_predicted_squared,
            out=np.ones_like(sum_predicted_threshold),
            where=sum_predicted_squared > 0,
        )
    else:
        scale = np.ones_like(grid_x)
    residual_sum_squares = (
        scale**2 * sum_predicted_squared
        - 2 * scale * sum_predicted_threshold
        + sum_threshold_squared
    )
    residual_sum_squares = np.maximum(residual_sum_squares, 0)
    log_likelihood = -0.5 * (
        residual_sum_squares / threshold_noise_points**2
    )
    relative_log_likelihood = log_likelihood - np.max(log_likelihood)
    posterior = np.exp(
        np.clip(relative_log_likelihood, -745, 0)
    )
    posterior /= np.sum(posterior)
    maximum = np.unravel_index(np.argmax(log_likelihood), log_likelihood.shape)
    recovered_center = np.asarray(
        [x_axis[maximum[1]], y_axis[maximum[0]]], dtype=float
    )

    true_centers = reward_steps[
        ["reward_center_x_px", "reward_center_y_px"]
    ].dropna().drop_duplicates().to_numpy(dtype=float)
    if true_centers.shape[0] != 1:
        raise ValueError(
            "This recovery test expects one fixed reward center per session; "
            f"found {true_centers.shape[0]}"
        )
    true_center = true_centers[0]
    error_px = float(np.linalg.norm(recovered_center - true_center))
    px_per_degree = np.nanmedian(
        reward_steps["reward_sigma_px"].to_numpy(dtype=float)
        / reward_steps["reward_sigma_deg"].to_numpy(dtype=float)
    )
    error_deg = (
        error_px / px_per_degree
        if np.isfinite(px_per_degree) and px_per_degree > 0
        else np.nan
    )
    true_grid_index = (
        int(np.argmin(np.abs(y_axis - true_center[1]))),
        int(np.argmin(np.abs(x_axis - true_center[0]))),
    )
    return {
        "schema": "reward-center-recovery-v1",
        "x_axis_px": x_axis,
        "y_axis_px": y_axis,
        "log_likelihood": log_likelihood,
        "relative_log_likelihood": relative_log_likelihood,
        "posterior": posterior,
        "profiled_scale": scale,
        "recovered_scale": float(scale[maximum]),
        "recovered_center_px": recovered_center,
        "true_center_px": true_center,
        "reward_sigma_px": float(np.nanmedian(
            reward_steps["reward_sigma_px"].to_numpy(dtype=float)
        )),
        "recovery_error_px": error_px,
        "recovery_error_deg": float(error_deg),
        "true_grid_relative_log_likelihood": float(
            relative_log_likelihood[true_grid_index]
        ),
        "n_reward_events": int(n_scored_events),
        "threshold_noise_points": threshold_noise_points,
        "profile_global_scale": bool(profile_global_scale),
    }


def plot_reward_center_recovery(result, clip_delta_log_likelihood=-50.0):
    """Plot the spatial recovery surface with true and recovered centers."""
    relative = np.maximum(
        result["relative_log_likelihood"],
        float(clip_delta_log_likelihood),
    )
    extent = [
        result["x_axis_px"][0],
        result["x_axis_px"][-1],
        result["y_axis_px"][-1],
        result["y_axis_px"][0],
    ]
    figure, axis = plt.subplots(figsize=(7.5, 6), constrained_layout=True)
    image = axis.imshow(
        relative,
        extent=extent,
        origin="upper",
        aspect="equal",
        cmap="viridis",
    )
    true_center = result["true_center_px"]
    recovered = result["recovered_center_px"]
    _plot_reward_marker(
        axis, true_center, radius_px=_reward_sigma_px(result),
    )
    _plot_map_marker(
        axis, recovered[0], recovered[1], markersize=13,
        label="maximum likelihood",
    )
    axis.set(
        xlabel="Candidate reward-center x (px)",
        ylabel="Candidate reward-center y (px)",
        title=(
            "Reward-center recovery from release timing\n"
            f"error = {result['recovery_error_px']:.1f} px "
            f"({result['recovery_error_deg']:.2f} deg)"
        ),
    )
    axis.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    colorbar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    colorbar.set_label("Relative log likelihood")
    return figure, axis


def _bilinear_grid_value(field, x_axis, y_axis, position):
    x, y = (float(value) for value in position)
    if (
        not np.isfinite(x)
        or not np.isfinite(y)
        or x < x_axis[0]
        or x > x_axis[-1]
        or y < y_axis[0]
        or y > y_axis[-1]
    ):
        return np.nan
    x_fraction = (x - x_axis[0]) / (x_axis[1] - x_axis[0])
    y_fraction = (y - y_axis[0]) / (y_axis[1] - y_axis[0])
    x0 = min(int(np.floor(x_fraction)), len(x_axis) - 2)
    y0 = min(int(np.floor(y_fraction)), len(y_axis) - 2)
    wx = x_fraction - x0
    wy = y_fraction - y0
    return float(
        (1 - wx) * (1 - wy) * field[y0, x0]
        + wx * (1 - wy) * field[y0, x0 + 1]
        + (1 - wx) * wy * field[y0 + 1, x0]
        + wx * wy * field[y0 + 1, x0 + 1]
    )


def build_causal_reward_belief(
    ex,
    reward_steps,
    reward_events,
    *,
    grid_shape=61,
    prior_mean_px=None,
    prior_sd_deg=12.0,
    threshold_noise_points=40.0,
    reward_rate_scale=1.0,
    likelihood_weight=1.0,
):
    """Sequential Bayesian belief over a fixed spatial reward center.

    The prior is a Gaussian evaluated only on the square reward-texture grid
    and renormalized, making it a texture-truncated Gaussian. Belief is saved before each target
    step and updated only after observed reward releases. Candidate reward
    accumulators reset at each release and at each trial boundary.
    """
    required = {
        "gaze_x_px", "gaze_y_px", "reward_sigma_px", "reward_sigma_deg",
        "reward_radius_px", "reward_threshold", "gauss_scalar",
        "dense_reward_sample_rate_hz", "step_onset_abs", "step_offset_abs",
    }
    missing = required.difference(reward_steps.columns)
    if missing:
        raise ValueError(
            "reward_steps is missing causal-belief fields: "
            + ", ".join(sorted(missing))
        )
    threshold_noise_points = float(threshold_noise_points)
    reward_rate_scale = float(reward_rate_scale)
    likelihood_weight = float(likelihood_weight)
    if threshold_noise_points <= 0 or not np.isfinite(threshold_noise_points):
        raise ValueError("threshold_noise_points must be positive")
    if reward_rate_scale <= 0 or not np.isfinite(reward_rate_scale):
        raise ValueError("reward_rate_scale must be positive")
    if likelihood_weight <= 0 or not np.isfinite(likelihood_weight):
        raise ValueError("likelihood_weight must be positive")

    ctl = _field(_field(_field(ex, "exp"), "CoPs"), "ctl")
    reward_type = _text(_field(ctl, "reward_type"), default="mult").lower()
    if reward_type != "mult":
        raise NotImplementedError(
            "The causal belief currently supports reward_type='mult'; "
            f"this session uses {reward_type!r}"
        )
    independent = bool(
        round(_scalar(_field(ctl, "independent_accumulation"), default=0))
    )
    if independent:
        raise NotImplementedError(
            "Independent per-target accumulation requires a separate observer"
        )

    reward_rect = _reward_map_rect(ex)
    n_grid = _square_grid_size(grid_shape)
    x_axis = np.linspace(reward_rect[0], reward_rect[2], n_grid)
    y_axis = np.linspace(reward_rect[1], reward_rect[3], n_grid)
    grid_x, grid_y = np.meshgrid(x_axis, y_axis)
    if prior_mean_px is None:
        prior_mean_px = np.asarray(
            [(reward_rect[0] + reward_rect[2]) / 2,
             (reward_rect[1] + reward_rect[3]) / 2],
            dtype=float,
        )
    else:
        prior_mean_px = np.asarray(prior_mean_px, dtype=float).reshape(-1)
        if prior_mean_px.size != 2 or not np.all(np.isfinite(prior_mean_px)):
            raise ValueError("prior_mean_px must contain finite [x, y]")
    px_per_degree = float(
        np.nanmedian(
            reward_steps["reward_sigma_px"].to_numpy(dtype=float)
            / reward_steps["reward_sigma_deg"].to_numpy(dtype=float)
        )
    )
    prior_sd_px = float(prior_sd_deg) * px_per_degree
    if not np.isfinite(prior_sd_px) or prior_sd_px <= 0:
        raise ValueError("prior_sd_deg must resolve to a positive pixel SD")
    prior = np.exp(
        -0.5
        * (
            ((grid_x - prior_mean_px[0]) / prior_sd_px) ** 2
            + ((grid_y - prior_mean_px[1]) / prior_sd_px) ** 2
        )
    )
    prior /= np.sum(prior)
    belief = prior.copy()

    event_lookup = {
        (int(trial), int(step)): np.sort(
            group["reward_time_abs"].to_numpy(dtype=float)
        )
        for (trial, step), group in reward_events.groupby(["trial", "step"])
    }
    output_rows = []
    event_rows = []
    snapshot_rows = []
    snapshot_beliefs = []
    cumulative_events = 0
    current_moments = _belief_moments(belief, grid_x, grid_y)
    current_map = (np.nan, np.nan)
    cached_sigma_px = np.nan
    value_field = None

    def update_value_field(sigma_px):
        nonlocal value_field, cached_sigma_px
        if (
            value_field is not None
            and np.isfinite(cached_sigma_px)
            and abs(cached_sigma_px - sigma_px) < 1e-9
        ):
            return
        dx = x_axis[1] - x_axis[0]
        dy = y_axis[1] - y_axis[0]
        sigma_grid = (sigma_px / dy, sigma_px / dx)
        value_field = gaussian_filter(
            belief,
            sigma=sigma_grid,
            mode="constant",
            cval=0.0,
            truncate=4.0,
        )
        value_field *= 2 * np.pi * sigma_grid[0] * sigma_grid[1]
        cached_sigma_px = sigma_px

    def refresh_belief_summaries(sigma_px):
        nonlocal current_moments, current_map, value_field, cached_sigma_px
        current_moments = _belief_moments(belief, grid_x, grid_y)
        map_index = int(np.nanargmax(belief))
        current_map = (
            float(grid_x.ravel()[map_index]),
            float(grid_y.ravel()[map_index]),
        )
        value_field = None
        cached_sigma_px = np.nan
        update_value_field(sigma_px)

    def save_snapshot(trial, phase):
        snapshot_rows.append(
            {
                "trial": int(trial),
                "phase": phase,
                "cumulative_reward_events": cumulative_events,
                "belief_mean_x_px": current_moments[0],
                "belief_mean_y_px": current_moments[1],
                "belief_map_x_px": current_map[0],
                "belief_map_y_px": current_map[1],
                "belief_sd_x_px": current_moments[2],
                "belief_sd_y_px": current_moments[3],
                "belief_cov_xy_px2": current_moments[4],
                "belief_entropy": current_moments[5],
            }
        )
        snapshot_beliefs.append(belief.copy())

    ordered = reward_steps.sort_values(
        ["trial", "step_onset_abs", "step"], kind="stable"
    )
    first_sigma = float(ordered["reward_sigma_px"].iloc[0])
    refresh_belief_summaries(first_sigma)
    save_snapshot(int(ordered["trial"].iloc[0]), "initial")

    for trial, trial_steps in ordered.groupby("trial", sort=True):
        accumulator = np.zeros_like(belief)
        for row in trial_steps.itertuples(index=False):
            sigma_px = float(row.reward_sigma_px)
            update_value_field(sigma_px)
            value_left = _bilinear_grid_value(
                value_field,
                x_axis,
                y_axis,
                (row.t_left_x_px, row.t_left_y_px),
            )
            value_right = _bilinear_grid_value(
                value_field,
                x_axis,
                y_axis,
                (row.t_right_x_px, row.t_right_y_px),
            )
            output_rows.append(
                {
                    **row._asdict(),
                    "belief_value_left": value_left,
                    "belief_value_right": value_right,
                    "belief_value_delta_left_minus_right": (
                        value_left - value_right
                        if np.isfinite(value_left) and np.isfinite(value_right)
                        else np.nan
                    ),
                    "belief_mean_x_px": current_moments[0],
                    "belief_mean_y_px": current_moments[1],
                    "belief_map_x_px": current_map[0],
                    "belief_map_y_px": current_map[1],
                    "belief_sd_x_px": current_moments[2],
                    "belief_sd_y_px": current_moments[3],
                    "belief_cov_xy_px2": current_moments[4],
                    "belief_entropy": current_moments[5],
                    "cumulative_reward_events_before_step": cumulative_events,
                }
            )

            gaze = np.asarray((row.gaze_x_px, row.gaze_y_px), dtype=float)
            targets = [
                np.asarray(
                    (row.t_left_x_px, row.t_left_y_px), dtype=float
                ),
                np.asarray(
                    (row.t_right_x_px, row.t_right_y_px), dtype=float
                ),
            ]
            distances = [
                np.linalg.norm(gaze - target)
                for target in targets
                if np.all(np.isfinite(gaze))
                and np.all(np.isfinite(target))
            ]
            radius = float(row.reward_radius_px)
            closeness = (
                max(0.0, 1.0 - min(distances) / radius)
                if distances and np.isfinite(radius) and radius > 0
                else 0.0
            )
            spatial_kernel = (
                _grid_kernel(grid_x, grid_y, gaze, sigma_px)
                if np.all(np.isfinite(gaze))
                else np.zeros_like(belief)
            )
            spatial_reward = 1.0 + (
                float(row.gauss_scalar) - 1.0
            ) * spatial_kernel
            point_rate = (
                reward_rate_scale
                * float(row.dense_reward_sample_rate_hz)
                * closeness
                * spatial_reward
            )

            onset = float(row.step_onset_abs)
            offset = float(row.step_offset_abs)
            segment_start = onset
            events = event_lookup.get((int(row.trial), int(row.step)), [])
            for event_time in events:
                duration = max(
                    0.0, min(float(event_time), offset) - segment_start
                )
                accumulator += point_rate * duration
                threshold = float(row.reward_threshold)
                log_likelihood = -0.5 * (
                    (accumulator - threshold) / threshold_noise_points
                ) ** 2
                log_posterior = (
                    np.log(np.clip(belief, 1e-300, None))
                    + likelihood_weight * log_likelihood
                )
                log_posterior -= np.max(log_posterior)
                belief = np.exp(log_posterior)
                belief /= np.sum(belief)
                accumulator_at_max = float(
                    accumulator[np.unravel_index(
                        np.argmax(belief), belief.shape
                    )]
                )
                accumulator.fill(0.0)
                cumulative_events += 1
                refresh_belief_summaries(sigma_px)
                event_rows.append(
                    {
                        "trial": int(row.trial),
                        "step": int(row.step),
                        "event_in_session": cumulative_events,
                        "reward_time_abs": float(event_time),
                        "belief_mean_x_px_after": current_moments[0],
                        "belief_mean_y_px_after": current_moments[1],
                        "belief_sd_x_px_after": current_moments[2],
                        "belief_sd_y_px_after": current_moments[3],
                        "belief_entropy_after": current_moments[5],
                        "accumulator_at_map_center": accumulator_at_max,
                    }
                )
                segment_start = float(event_time)
            if np.isfinite(offset) and offset > segment_start:
                accumulator += point_rate * (offset - segment_start)
        save_snapshot(trial, "trial_end")

    true_centers = reward_steps[
        ["reward_center_x_px", "reward_center_y_px"]
    ].dropna().drop_duplicates().to_numpy(dtype=float)
    true_center = true_centers[0] if true_centers.shape[0] == 1 else None
    snapshots = pd.DataFrame(snapshot_rows)
    if true_center is not None:
        snapshots["belief_error_px"] = np.hypot(
            snapshots["belief_mean_x_px"] - true_center[0],
            snapshots["belief_mean_y_px"] - true_center[1],
        )
        snapshots["belief_error_deg"] = (
            snapshots["belief_error_px"] / px_per_degree
        )
        snapshots["belief_map_error_px"] = np.hypot(
            snapshots["belief_map_x_px"] - true_center[0],
            snapshots["belief_map_y_px"] - true_center[1],
        )
        snapshots["belief_map_error_deg"] = (
            snapshots["belief_map_error_px"] / px_per_degree
        )
    return {
        "schema": "causal-reward-belief-v1",
        "steps": pd.DataFrame(output_rows),
        "events": pd.DataFrame(event_rows),
        "snapshots": snapshots,
        "snapshot_beliefs": np.asarray(snapshot_beliefs),
        "x_axis_px": x_axis,
        "y_axis_px": y_axis,
        "prior": prior,
        "true_center_px": true_center,
        "reward_sigma_px": float(np.nanmedian(
            reward_steps["reward_sigma_px"].to_numpy(dtype=float)
        )),
        "parameters": {
            "grid_shape": n_grid,
            "prior_mean_px": prior_mean_px,
            "prior_sd_deg": float(prior_sd_deg),
            "prior_sd_px": prior_sd_px,
            "threshold_noise_points": threshold_noise_points,
            "reward_rate_scale": reward_rate_scale,
            "likelihood_weight": likelihood_weight,
        },
    }


def build_ideal_reward_belief(
    ex,
    reward_steps,
    reward_events,
    *,
    grid_shape=61,
    prior_mean_px=None,
    prior_sd_deg=12.0,
    threshold_sd_points=40.0,
    reward_rate_scale=1.0,
    store_reward_event_snapshots=False,
    step_belief_consumer=None,
    grid_axes_px=None,
    store_step_rows=True,
    belief_observer=None,
):
    """Causal task-informed observer using reward and no-reward evidence.

    For every candidate reward center, this observer applies the programmed
    tracking, spatial reward, accumulation, threshold, and reset rules. A
    positive truncated-normal threshold distribution absorbs finite sampling
    and reward-delivery timing uncertainty. Between releases, survival
    P(threshold > accumulated points) supplies negative evidence. At a release,
    the threshold density at the candidate accumulator supplies event evidence.

    Beliefs and target values saved for a step use only observations strictly
    before that step. The reward center recorded in the experiment is used only
    after filtering for recovery diagnostics. There is no forgetting.

    Optional analysis hooks do not change the observer equations. A consumer
    receives ``(row, pre_step_center_posterior)`` without retaining a T x grid
    tensor; it must not mutate the posterior. ``grid_axes_px`` selects explicit
    increasing x/y grid centers, and ``store_step_rows=False`` omits the legacy
    per-step dictionaries when a streaming consumer supplies its own values.
    """
    required = {
        "gaze_x_px", "gaze_y_px", "reward_sigma_px", "reward_sigma_deg",
        "reward_radius_px", "reward_threshold", "gauss_scalar",
        "dense_reward_sample_rate_hz", "step_onset_abs", "step_offset_abs",
    }
    missing = required.difference(reward_steps.columns)
    if missing:
        raise ValueError(
            "reward_steps is missing ideal-observer fields: "
            + ", ".join(sorted(missing))
        )
    if reward_steps.empty:
        raise ValueError("reward_steps is empty")

    threshold_sd_points = float(threshold_sd_points)
    reward_rate_scale = float(reward_rate_scale)
    if threshold_sd_points <= 0 or not np.isfinite(threshold_sd_points):
        raise ValueError("threshold_sd_points must be positive")
    if reward_rate_scale <= 0 or not np.isfinite(reward_rate_scale):
        raise ValueError("reward_rate_scale must be positive")

    ctl = _field(_field(_field(ex, "exp"), "CoPs"), "ctl")
    reward_type = _text(_field(ctl, "reward_type"), default="mult").lower()
    if reward_type != "mult":
        raise NotImplementedError(
            "The ideal observer currently supports reward_type='mult'; "
            f"this session uses {reward_type!r}"
        )
    independent = bool(
        round(_scalar(_field(ctl, "independent_accumulation"), default=0))
    )
    if independent:
        raise NotImplementedError(
            "Independent per-target accumulation requires a separate observer"
        )

    reward_rect = _reward_map_rect(ex)
    n_grid = _square_grid_size(grid_shape)
    if grid_axes_px is None:
        x_axis = np.linspace(reward_rect[0], reward_rect[2], n_grid)
        y_axis = np.linspace(reward_rect[1], reward_rect[3], n_grid)
    else:
        x_axis, y_axis = (np.asarray(axis, float).reshape(-1) for axis in grid_axes_px)
        if (len(x_axis) != n_grid or len(y_axis) != n_grid
                or not np.isfinite(x_axis).all() or not np.isfinite(y_axis).all()
                or np.any(np.diff(x_axis) <= 0) or np.any(np.diff(y_axis) <= 0)):
            raise ValueError("grid_axes_px must contain increasing finite x/y grid centers")
    grid_x, grid_y = np.meshgrid(x_axis, y_axis)

    if prior_mean_px is None:
        prior_mean_px = np.asarray(
            [(reward_rect[0] + reward_rect[2]) / 2,
             (reward_rect[1] + reward_rect[3]) / 2],
            dtype=float,
        )
    else:
        prior_mean_px = np.asarray(prior_mean_px, dtype=float).reshape(-1)
        if prior_mean_px.size != 2 or not np.all(np.isfinite(prior_mean_px)):
            raise ValueError("prior_mean_px must contain finite [x, y]")
    px_per_degree = float(
        np.nanmedian(
            reward_steps["reward_sigma_px"].to_numpy(dtype=float)
            / reward_steps["reward_sigma_deg"].to_numpy(dtype=float)
        )
    )
    prior_sd_px = None if prior_sd_deg is None else float(prior_sd_deg) * px_per_degree
    if prior_sd_px is None:
        prior = np.ones_like(grid_x)
    else:
        if not np.isfinite(prior_sd_px) or prior_sd_px <= 0:
            raise ValueError("prior_sd_deg must resolve to a positive pixel SD")
        prior = np.exp(
            -0.5
            * (
                ((grid_x - prior_mean_px[0]) / prior_sd_px) ** 2
                + ((grid_y - prior_mean_px[1]) / prior_sd_px) ** 2
            )
        )
    prior /= np.sum(prior)
    cycle_log_belief = np.log(np.clip(prior, 1e-300, None))

    event_lookup = {
        (int(trial), int(step)): np.sort(
            group["reward_time_abs"].to_numpy(dtype=float)
        )
        for (trial, step), group in reward_events.groupby(["trial", "step"])
    }
    output_rows = []
    event_rows = []
    snapshot_rows = []
    snapshot_beliefs = []
    reward_snapshot_rows = []
    reward_snapshot_beliefs = []
    cumulative_events = 0
    session_log_evidence = 0.0
    missing_gaze_steps = 0
    zero_tracking_event_steps = 0

    def normalize_log_weights(log_weights):
        log_normalizer = float(logsumexp(log_weights))
        if not np.isfinite(log_normalizer):
            raise FloatingPointError("Ideal-observer belief became degenerate")
        normalized = np.exp(log_weights - log_normalizer)
        normalized /= np.sum(normalized)
        return normalized, log_normalizer

    def log_threshold_survival(accumulator, threshold):
        # H ~ Normal(threshold, threshold_sd_points), conditional on H > 0.
        z = (threshold - accumulator) / threshold_sd_points
        log_positive_mass = float(log_ndtr(threshold / threshold_sd_points))
        return log_ndtr(z) - log_positive_mass

    def log_threshold_density(accumulator, threshold):
        z = (accumulator - threshold) / threshold_sd_points
        log_positive_mass = float(log_ndtr(threshold / threshold_sd_points))
        return (
            -0.5 * z**2
            - np.log(threshold_sd_points * np.sqrt(2 * np.pi))
            - log_positive_mass
        )

    def belief_with_survival(accumulator, threshold):
        return normalize_log_weights(
            cycle_log_belief
            + log_threshold_survival(accumulator, threshold)
        )

    def publish_belief(phase, row, at, belief=None, event_index=-1):
        if belief_observer is not None:
            # Borrowed arrays: observers retaining a state must copy them.
            # A lazy getter avoids an extra CDF over the grid at every step.
            belief_observer(dict(schema="vl2-ideal-observation-v1", phase=phase,
                trial=int(row.trial), step=int(row.step), time_abs=float(at),
                event_index=int(event_index), center_posterior=belief,
                posterior_factory=lambda: belief_with_survival(accumulator, float(row.reward_threshold))[0],
                cycle_log_belief=cycle_log_belief, accumulator=accumulator,
                threshold=float(row.reward_threshold)))

    def target_value(belief, target, sigma_px):
        kernel = _grid_kernel(grid_x, grid_y, target, sigma_px)
        return (
            float(np.sum(belief * kernel))
            if kernel is not None
            else np.nan
        )

    def save_snapshot(trial, phase, belief):
        moments = _belief_moments(belief, grid_x, grid_y)
        map_index = int(np.nanargmax(belief))
        snapshot_rows.append(
            {
                "trial": int(trial),
                "phase": phase,
                "cumulative_reward_events": cumulative_events,
                "belief_mean_x_px": moments[0],
                "belief_mean_y_px": moments[1],
                "belief_map_x_px": float(grid_x.ravel()[map_index]),
                "belief_map_y_px": float(grid_y.ravel()[map_index]),
                "belief_sd_x_px": moments[2],
                "belief_sd_y_px": moments[3],
                "belief_cov_xy_px2": moments[4],
                "belief_entropy": moments[5],
            }
        )
        snapshot_beliefs.append(belief.copy())

    ordered = reward_steps.sort_values(
        ["trial", "step_onset_abs", "step"], kind="stable"
    )
    first_trial = int(ordered["trial"].iloc[0])
    initial_belief = prior.copy()
    save_snapshot(first_trial, "initial", initial_belief)

    for trial, trial_steps in ordered.groupby("trial", sort=True):
        accumulator = np.zeros_like(prior)
        last_threshold = float(trial_steps["reward_threshold"].iloc[0])
        last_belief = None
        event_in_trial = 0
        if bool(store_reward_event_snapshots):
            trial_start_belief, _ = normalize_log_weights(cycle_log_belief)
            first = trial_steps.iloc[0]
            for phase in ("pre_reward", "post_reward"):
                reward_snapshot_rows.append({
                    "trial": int(trial), "step": int(first["step"]),
                    "event_in_trial": 0,
                    "event_in_session": int(cumulative_events),
                    "reward_time_abs": float(first["step_onset_abs"]),
                    "phase": phase,
                })
                reward_snapshot_beliefs.append(trial_start_belief.copy())

        for row in trial_steps.itertuples(index=False):
            threshold = float(row.reward_threshold)
            last_threshold = threshold
            belief, _ = belief_with_survival(accumulator, threshold)
            last_belief = belief
            sigma_px = float(row.reward_sigma_px)
            if step_belief_consumer is not None:
                step_belief_consumer(row, belief)
            publish_belief("pre_step", row, row.step_onset_abs, belief)
            if bool(store_step_rows):
                value_left = target_value(
                    belief, (row.t_left_x_px, row.t_left_y_px), sigma_px,
                )
                value_right = target_value(
                    belief, (row.t_right_x_px, row.t_right_y_px), sigma_px,
                )
                moments = _belief_moments(belief, grid_x, grid_y)
                map_index = int(np.nanargmax(belief))
                output_rows.append(
                    {
                        **row._asdict(),
                        "belief_value_left": value_left,
                        "belief_value_right": value_right,
                        "belief_value_delta_left_minus_right": (
                            value_left - value_right
                            if np.isfinite(value_left) and np.isfinite(value_right)
                            else np.nan
                        ),
                        "belief_mean_x_px": moments[0],
                        "belief_mean_y_px": moments[1],
                        "belief_map_x_px": float(grid_x.ravel()[map_index]),
                        "belief_map_y_px": float(grid_y.ravel()[map_index]),
                        "belief_sd_x_px": moments[2],
                        "belief_sd_y_px": moments[3],
                        "belief_cov_xy_px2": moments[4],
                        "belief_entropy": moments[5],
                        "cumulative_reward_events_before_step": cumulative_events,
                    }
                )

            gaze = np.asarray((row.gaze_x_px, row.gaze_y_px), dtype=float)
            targets = [
                np.asarray(
                    (row.t_left_x_px, row.t_left_y_px), dtype=float
                ),
                np.asarray(
                    (row.t_right_x_px, row.t_right_y_px), dtype=float
                ),
            ]
            gaze_is_valid = np.all(np.isfinite(gaze))
            distances = [
                np.linalg.norm(gaze - target)
                for target in targets
                if gaze_is_valid and np.all(np.isfinite(target))
            ]
            radius = float(row.reward_radius_px)
            closeness = (
                max(0.0, 1.0 - min(distances) / radius)
                if distances and np.isfinite(radius) and radius > 0
                else 0.0
            )
            if not gaze_is_valid:
                missing_gaze_steps += 1
            spatial_kernel = (
                _grid_kernel(grid_x, grid_y, gaze, sigma_px)
                if gaze_is_valid
                else np.zeros_like(prior)
            )
            spatial_reward = 1.0 + (
                float(row.gauss_scalar) - 1.0
            ) * spatial_kernel
            point_rate = (
                reward_rate_scale
                * float(row.dense_reward_sample_rate_hz)
                * closeness
                * spatial_reward
            )

            onset = float(row.step_onset_abs)
            offset = float(row.step_offset_abs)
            segment_start = onset
            events = event_lookup.get((int(row.trial), int(row.step)), [])
            if len(events) and closeness <= 0:
                zero_tracking_event_steps += 1

            for event_index, event_time in enumerate(events):
                duration = max(
                    0.0, min(float(event_time), offset) - segment_start
                )
                accumulator += point_rate * duration

                event_in_trial += 1
                if bool(store_reward_event_snapshots) or belief_observer is not None:
                    pre_event_belief, _ = belief_with_survival(
                        accumulator, threshold
                    )
                    publish_belief("pre_reward", row, event_time, pre_event_belief, event_index)
                if bool(store_reward_event_snapshots):
                    reward_snapshot_rows.append({
                        "trial": int(row.trial), "step": int(row.step),
                        "event_in_trial": int(event_in_trial),
                        "event_in_session": int(cumulative_events + 1),
                        "reward_time_abs": float(event_time),
                        "phase": "pre_reward",
                    })
                    reward_snapshot_beliefs.append(pre_event_belief.copy())

                event_log_weights = (
                    cycle_log_belief
                    + log_threshold_density(accumulator, threshold)
                )
                event_belief, event_log_evidence = normalize_log_weights(
                    event_log_weights
                )
                session_log_evidence += event_log_evidence
                cumulative_events += 1
                if bool(store_reward_event_snapshots):
                    reward_snapshot_rows.append({
                        "trial": int(row.trial), "step": int(row.step),
                        "event_in_trial": int(event_in_trial),
                        "event_in_session": int(cumulative_events),
                        "reward_time_abs": float(event_time),
                        "phase": "post_reward",
                    })
                    reward_snapshot_beliefs.append(event_belief.copy())
                moments_after = _belief_moments(
                    event_belief, grid_x, grid_y
                )
                map_index = np.unravel_index(
                    np.argmax(event_belief), event_belief.shape
                )
                event_rows.append(
                    {
                        "trial": int(row.trial),
                        "step": int(row.step),
                        "event_in_session": cumulative_events,
                        "reward_time_abs": float(event_time),
                        "belief_mean_x_px_after": moments_after[0],
                        "belief_mean_y_px_after": moments_after[1],
                        "belief_sd_x_px_after": moments_after[2],
                        "belief_sd_y_px_after": moments_after[3],
                        "belief_entropy_after": moments_after[5],
                        "accumulator_at_map_center": float(
                            accumulator[map_index]
                        ),
                        "threshold_points": threshold,
                        "log_predictive_threshold_density": (
                            event_log_evidence
                        ),
                    }
                )
                cycle_log_belief = np.log(
                    np.clip(event_belief, 1e-300, None)
                )
                accumulator.fill(0.0)
                last_belief = event_belief
                segment_start = float(event_time)
                publish_belief("post_reward", row, event_time, event_belief, event_index)

            if np.isfinite(offset) and offset > segment_start:
                accumulator += point_rate * (offset - segment_start)
            publish_belief("post_step", row, offset)

        # No-reward evidence through trial end is retained before the task
        # accumulator resets at the next trial.
        trial_end_belief, end_log_evidence = belief_with_survival(
            accumulator, last_threshold
        )
        session_log_evidence += end_log_evidence
        cycle_log_belief = np.log(
            np.clip(trial_end_belief, 1e-300, None)
        )
        save_snapshot(trial, "trial_end", trial_end_belief)

    true_centers = reward_steps[
        ["reward_center_x_px", "reward_center_y_px"]
    ].dropna().drop_duplicates().to_numpy(dtype=float)
    true_center = true_centers[0] if true_centers.shape[0] == 1 else None
    snapshots = pd.DataFrame(snapshot_rows)
    if true_center is not None:
        snapshots["belief_error_px"] = np.hypot(
            snapshots["belief_mean_x_px"] - true_center[0],
            snapshots["belief_mean_y_px"] - true_center[1],
        )
        snapshots["belief_error_deg"] = (
            snapshots["belief_error_px"] / px_per_degree
        )
        snapshots["belief_map_error_px"] = np.hypot(
            snapshots["belief_map_x_px"] - true_center[0],
            snapshots["belief_map_y_px"] - true_center[1],
        )
        snapshots["belief_map_error_deg"] = (
            snapshots["belief_map_error_px"] / px_per_degree
        )

    return {
        "schema": "ideal-reward-belief-v1",
        "steps": pd.DataFrame(output_rows),
        "events": pd.DataFrame(event_rows),
        "snapshots": snapshots,
        "snapshot_beliefs": np.asarray(snapshot_beliefs),
        "reward_event_snapshots": pd.DataFrame(reward_snapshot_rows),
        "reward_event_snapshot_beliefs": np.asarray(
            reward_snapshot_beliefs
        ),
        "x_axis_px": x_axis,
        "y_axis_px": y_axis,
        "prior": prior,
        "true_center_px": true_center,
        "reward_sigma_px": float(np.nanmedian(
            reward_steps["reward_sigma_px"].to_numpy(dtype=float)
        )),
        "parameters": {
            "grid_shape": n_grid,
            "prior_mean_px": prior_mean_px,
            "prior_sd_deg": None if prior_sd_deg is None else float(prior_sd_deg),
            "prior_sd_px": prior_sd_px,
            "threshold_sd_points": threshold_sd_points,
            "reward_rate_scale": reward_rate_scale,
            "forgetting": 0.0,
        },
        "diagnostics": {
            "reward_events_used": cumulative_events,
            "session_log_evidence": session_log_evidence,
            "missing_gaze_steps": missing_gaze_steps,
            "zero_tracking_event_steps": zero_tracking_event_steps,
        },
    }


def plot_causal_belief_progression(result, trials=None):
    """Plot the prior and selected trial-end posterior distributions."""
    snapshots = result["snapshots"]
    distributions = result["snapshot_beliefs"]
    trial_end = snapshots.loc[snapshots["phase"] == "trial_end", "trial"]
    available = trial_end.to_numpy(dtype=int)
    if trials is None:
        requested = [1, 5, 20, int(available[-1])]
        trials = [trial for trial in requested if trial in set(available)]
        trials = list(dict.fromkeys(trials))
    indices = [int(snapshots.index[snapshots["phase"] == "initial"][0])]
    labels = ["initial prior"]
    for trial in trials:
        match = snapshots.index[
            (snapshots["phase"] == "trial_end")
            & (snapshots["trial"] == int(trial))
        ].to_numpy()
        if match.size:
            indices.append(int(match[-1]))
            labels.append(f"after trial {int(trial)}")

    figure, axes = plt.subplots(
        1,
        len(indices),
        figsize=(3.7 * len(indices), 3.5),
        constrained_layout=True,
    )
    axes = np.atleast_1d(axes)
    extent = [
        result["x_axis_px"][0],
        result["x_axis_px"][-1],
        result["y_axis_px"][-1],
        result["y_axis_px"][0],
    ]
    for axis, index, label in zip(axes, indices, labels):
        display_belief = distributions[index] / np.max(distributions[index])
        image = axis.imshow(
            display_belief,
            extent=extent,
            origin="upper",
            aspect="equal",
            cmap="magma",
            vmin=0,
            vmax=1,
        )
        if result["true_center_px"] is not None:
            _plot_reward_marker(
                axis, result["true_center_px"],
                radius_px=_reward_sigma_px(result),
            )
        map_index = int(np.nanargmax(distributions[index]))
        map_row, map_column = np.unravel_index(
            map_index, distributions[index].shape
        )
        _plot_map_marker(
            axis, result["x_axis_px"][map_column],
            result["y_axis_px"][map_row], markersize=10,
        )
        axis.set(title=label, xlabel="x (px)", ylabel="y (px)")
    colorbar = figure.colorbar(image, ax=axes, fraction=0.025, pad=0.02)
    colorbar.set_label("Belief relative to snapshot maximum")
    return figure, axes


def plot_causal_belief_diagnostics(result):
    """Plot posterior error and uncertainty across completed trials."""
    snapshots = result["snapshots"]
    trial_end = snapshots[snapshots["phase"] == "trial_end"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    if "belief_map_error_deg" in trial_end:
        axes[0].plot(
            trial_end["trial"],
            trial_end["belief_map_error_deg"],
            color="tab:blue",
            linewidth=1.5,
        )
        axes[0].set(ylabel="MAP center error (deg)")
    axes[0].set(xlabel="Trial", title="Causal spatial learning")

    axes[1].plot(
        trial_end["trial"],
        trial_end["belief_entropy"],
        color="tab:purple",
        linewidth=1.5,
        label="entropy",
    )
    axes[1].set(
        xlabel="Trial",
        ylabel="Belief entropy",
        title="Posterior uncertainty",
    )
    return figure, axes


def _build_positive_event_belief_prototype(
    ex,
    reward_steps,
    *,
    grid_shape=31,
    event_learning_rate=0.25,
    event_lapse=0.02,
    trial_hazard=0.0,
    event_location="gaze",
):
    """Experimental causal 2D belief using positive release events.

    By default, a release supplies a likelihood centered on calibrated gaze in
    its displayed step. If gaze is unavailable, the likelihood falls back to a
    mixture over visible targets. The true reward center is never used for
    updating.
    Values and moments for a step are computed before releases in that step.

    This intentionally remains private: positive events alone fail the spatial
    recovery sanity check because baseline target tracking also earns reward.
    """
    if reward_steps.empty:
        raise ValueError("reward_steps is empty")
    n_grid = _square_grid_size(grid_shape)
    event_learning_rate = float(event_learning_rate)
    event_lapse = float(event_lapse)
    trial_hazard = float(trial_hazard)
    event_location = str(event_location).strip().lower()
    if not 0 < event_learning_rate <= 1:
        raise ValueError("event_learning_rate must be in (0, 1]")
    if not 0 <= event_lapse < 1:
        raise ValueError("event_lapse must be in [0, 1)")
    if not 0 <= trial_hazard < 1:
        raise ValueError("trial_hazard must be in [0, 1)")
    if event_location not in {"gaze", "targets"}:
        raise ValueError("event_location must be 'gaze' or 'targets'")

    x_min, y_min, x_max, y_max = _reward_map_rect(ex)
    x_axis = np.linspace(x_min, x_max, n_grid)
    y_axis = np.linspace(y_min, y_max, n_grid)
    grid_x, grid_y = np.meshgrid(x_axis, y_axis)
    uniform = np.full(grid_x.shape, 1.0 / grid_x.size)
    belief = uniform.copy()
    cumulative_events = 0
    gaze_evidence_events = 0
    target_fallback_events = 0
    output_rows = []
    snapshot_rows = []
    snapshot_beliefs = []

    def save_snapshot(trial, phase):
        moments = _belief_moments(belief, grid_x, grid_y)
        snapshot_rows.append(
            {
                "trial": int(trial),
                "phase": phase,
                "cumulative_reward_events": cumulative_events,
                "belief_mean_x_px": moments[0],
                "belief_mean_y_px": moments[1],
                "belief_sd_x_px": moments[2],
                "belief_sd_y_px": moments[3],
                "belief_cov_xy_px2": moments[4],
                "belief_entropy": moments[5],
            }
        )
        snapshot_beliefs.append(belief.copy())

    ordered = reward_steps.sort_values(
        ["trial", "step_onset_abs", "step"], kind="stable"
    )
    first_trial = int(ordered["trial"].iloc[0])
    save_snapshot(first_trial, "initial")
    for trial, trial_steps in ordered.groupby("trial", sort=True):
        if trial_hazard:
            belief = (1 - trial_hazard) * belief + trial_hazard * uniform
            belief /= np.sum(belief)

        for row in trial_steps.itertuples(index=False):
            sigma = float(row.reward_sigma_px)
            left_kernel = _grid_kernel(
                grid_x, grid_y, (row.t_left_x_px, row.t_left_y_px), sigma
            )
            right_kernel = _grid_kernel(
                grid_x, grid_y, (row.t_right_x_px, row.t_right_y_px), sigma
            )
            kernels = [
                kernel for kernel in (left_kernel, right_kernel)
                if kernel is not None
            ]
            if not kernels:
                value_left = np.nan
                value_right = np.nan
            else:
                value_left = (
                    float(np.sum(belief * left_kernel))
                    if left_kernel is not None
                    else np.nan
                )
                value_right = (
                    float(np.sum(belief * right_kernel))
                    if right_kernel is not None
                    else np.nan
                )
            moments = _belief_moments(belief, grid_x, grid_y)
            output_rows.append(
                {
                    **row._asdict(),
                    "belief_value_left": value_left,
                    "belief_value_right": value_right,
                    "belief_value_delta_left_minus_right": (
                        value_left - value_right
                        if np.isfinite(value_left) and np.isfinite(value_right)
                        else np.nan
                    ),
                    "belief_mean_x_px": moments[0],
                    "belief_mean_y_px": moments[1],
                    "belief_sd_x_px": moments[2],
                    "belief_sd_y_px": moments[3],
                    "belief_cov_xy_px2": moments[4],
                    "belief_entropy": moments[5],
                    "cumulative_reward_events_before_step": cumulative_events,
                }
            )

            n_events = int(row.reward_event_count_in_step)
            if n_events:
                evidence_kernel = None
                if event_location == "gaze":
                    gaze_position = (
                        getattr(row, "gaze_x_px", np.nan),
                        getattr(row, "gaze_y_px", np.nan),
                    )
                    evidence_kernel = _grid_kernel(
                        grid_x, grid_y, gaze_position, sigma
                    )
                if evidence_kernel is not None:
                    likelihood = evidence_kernel
                    gaze_evidence_events += n_events
                else:
                    likelihood = np.mean(kernels, axis=0)
                    target_fallback_events += n_events
                likelihood = (
                    (1 - event_lapse) * likelihood + event_lapse
                )
                likelihood = np.clip(likelihood, 1e-300, None)
                for _ in range(n_events):
                    belief *= likelihood**event_learning_rate
                    total = float(np.sum(belief))
                    if not np.isfinite(total) or total <= 0:
                        raise FloatingPointError("Belief update became degenerate")
                    belief /= total
                    cumulative_events += 1
        save_snapshot(trial, "trial_end")

    return {
        "schema": "positive-event-spatial-belief-v1",
        "steps": pd.DataFrame(output_rows),
        "snapshots": pd.DataFrame(snapshot_rows),
        "snapshot_beliefs": np.asarray(snapshot_beliefs),
        "x_axis_px": x_axis,
        "y_axis_px": y_axis,
        "parameters": {
            "grid_shape": n_grid,
            "event_learning_rate": event_learning_rate,
            "event_lapse": event_lapse,
            "trial_hazard": trial_hazard,
            "event_location": event_location,
        },
        "diagnostics": {
            "gaze_evidence_events": gaze_evidence_events,
            "target_fallback_events": target_fallback_events,
        },
    }


def _build_accumulator_belief_prototype(
    ex,
    reward_steps,
    reward_events,
    *,
    grid_shape=31,
    threshold_noise_points=40.0,
    event_learning_rate=0.25,
    event_lapse=0.01,
    trial_hazard=0.0,
):
    """Experimental grid belief using a step-approximated accumulator.

    For every candidate reward center, predicted reward points are integrated
    along calibrated gaze. At each observed release, the likelihood favors
    candidates whose accumulator is near the saved reward threshold. The
    accumulator resets after a release, matching the task implementation.
    This remains private until reward-loop timing, rather than step medians,
    passes spatial parameter recovery.
    """
    required = {
        "gaze_x_px", "gaze_y_px", "reward_sigma_px", "reward_radius_px",
        "reward_threshold", "gauss_scalar", "dense_reward_sample_rate_hz",
    }
    missing = required.difference(reward_steps.columns)
    if missing:
        raise ValueError(
            "reward_steps is missing calibrated preprocessing fields: "
            + ", ".join(sorted(missing))
        )
    threshold_noise_points = float(threshold_noise_points)
    event_learning_rate = float(event_learning_rate)
    event_lapse = float(event_lapse)
    trial_hazard = float(trial_hazard)
    if threshold_noise_points <= 0:
        raise ValueError("threshold_noise_points must be positive")
    if not 0 < event_learning_rate <= 1:
        raise ValueError("event_learning_rate must be in (0, 1]")
    if not 0 <= event_lapse < 1:
        raise ValueError("event_lapse must be in [0, 1)")
    if not 0 <= trial_hazard < 1:
        raise ValueError("trial_hazard must be in [0, 1)")

    n_grid = _square_grid_size(grid_shape)
    x_min, y_min, x_max, y_max = _reward_map_rect(ex)
    x_axis = np.linspace(x_min, x_max, n_grid)
    y_axis = np.linspace(y_min, y_max, n_grid)
    grid_x, grid_y = np.meshgrid(x_axis, y_axis)
    uniform = np.full(grid_x.shape, 1.0 / grid_x.size)
    belief = uniform.copy()
    cumulative_events = 0
    output_rows = []
    snapshot_rows = []
    snapshot_beliefs = []

    event_lookup = {
        (int(trial), int(step)): np.sort(
            group["reward_time_abs"].to_numpy(dtype=float)
        )
        for (trial, step), group in reward_events.groupby(["trial", "step"])
    }

    def save_snapshot(trial, phase):
        moments = _belief_moments(belief, grid_x, grid_y)
        snapshot_rows.append(
            {
                "trial": int(trial),
                "phase": phase,
                "cumulative_reward_events": cumulative_events,
                "belief_mean_x_px": moments[0],
                "belief_mean_y_px": moments[1],
                "belief_sd_x_px": moments[2],
                "belief_sd_y_px": moments[3],
                "belief_cov_xy_px2": moments[4],
                "belief_entropy": moments[5],
            }
        )
        snapshot_beliefs.append(belief.copy())

    ordered = reward_steps.sort_values(
        ["trial", "step_onset_abs", "step"], kind="stable"
    )
    save_snapshot(int(ordered["trial"].iloc[0]), "initial")
    for trial, trial_steps in ordered.groupby("trial", sort=True):
        if trial_hazard:
            belief = (1 - trial_hazard) * belief + trial_hazard * uniform
            belief /= np.sum(belief)
        accumulator = np.zeros_like(belief)

        for row in trial_steps.itertuples(index=False):
            sigma = float(row.reward_sigma_px)
            left_kernel = _grid_kernel(
                grid_x, grid_y, (row.t_left_x_px, row.t_left_y_px), sigma
            )
            right_kernel = _grid_kernel(
                grid_x, grid_y, (row.t_right_x_px, row.t_right_y_px), sigma
            )
            value_left = (
                float(np.sum(belief * left_kernel))
                if left_kernel is not None
                else np.nan
            )
            value_right = (
                float(np.sum(belief * right_kernel))
                if right_kernel is not None
                else np.nan
            )
            moments = _belief_moments(belief, grid_x, grid_y)
            output_rows.append(
                {
                    **row._asdict(),
                    "belief_value_left": value_left,
                    "belief_value_right": value_right,
                    "belief_value_delta_left_minus_right": (
                        value_left - value_right
                        if np.isfinite(value_left) and np.isfinite(value_right)
                        else np.nan
                    ),
                    "belief_mean_x_px": moments[0],
                    "belief_mean_y_px": moments[1],
                    "belief_sd_x_px": moments[2],
                    "belief_sd_y_px": moments[3],
                    "belief_cov_xy_px2": moments[4],
                    "belief_entropy": moments[5],
                    "cumulative_reward_events_before_step": cumulative_events,
                }
            )

            gaze = np.asarray((row.gaze_x_px, row.gaze_y_px), dtype=float)
            positions = [
                np.asarray((row.t_left_x_px, row.t_left_y_px), dtype=float),
                np.asarray((row.t_right_x_px, row.t_right_y_px), dtype=float),
            ]
            distances = [
                np.linalg.norm(gaze - position)
                for position in positions
                if np.all(np.isfinite(gaze)) and np.all(np.isfinite(position))
            ]
            radius = float(row.reward_radius_px)
            closeness = (
                max(0.0, 1.0 - min(distances) / radius)
                if distances and np.isfinite(radius) and radius > 0
                else 0.0
            )
            gaze_kernel = _grid_kernel(grid_x, grid_y, gaze, sigma)
            if gaze_kernel is None or closeness <= 0:
                point_rate = np.zeros_like(belief)
            else:
                spatial_reward = 1.0 + (
                    float(row.gauss_scalar) - 1.0
                ) * gaze_kernel
                point_rate = (
                    float(row.dense_reward_sample_rate_hz)
                    * closeness
                    * spatial_reward
                )

            onset = float(row.step_onset_abs)
            offset = float(row.step_offset_abs)
            segment_start = onset
            events = event_lookup.get((int(row.trial), int(row.step)), [])
            for event_time in events:
                duration = max(0.0, min(float(event_time), offset) - segment_start)
                accumulator += point_rate * duration
                threshold = float(row.reward_threshold)
                residual = (accumulator - threshold) / threshold_noise_points
                likelihood = np.exp(-0.5 * residual**2)
                likelihood = (
                    (1 - event_lapse) * likelihood + event_lapse
                )
                belief *= np.clip(
                    likelihood, 1e-300, None
                ) ** event_learning_rate
                total = float(np.sum(belief))
                if not np.isfinite(total) or total <= 0:
                    raise FloatingPointError("Accumulator belief became degenerate")
                belief /= total
                accumulator.fill(0.0)
                cumulative_events += 1
                segment_start = float(event_time)
            if np.isfinite(offset) and offset > segment_start:
                accumulator += point_rate * (offset - segment_start)
        save_snapshot(trial, "trial_end")

    return {
        "schema": "reward-accumulator-spatial-belief-v1",
        "steps": pd.DataFrame(output_rows),
        "snapshots": pd.DataFrame(snapshot_rows),
        "snapshot_beliefs": np.asarray(snapshot_beliefs),
        "x_axis_px": x_axis,
        "y_axis_px": y_axis,
        "parameters": {
            "grid_shape": n_grid,
            "threshold_noise_points": threshold_noise_points,
            "event_learning_rate": event_learning_rate,
            "event_lapse": event_lapse,
            "trial_hazard": trial_hazard,
        },
        "diagnostics": {
            "reward_events_used": cumulative_events,
        },
    }


def plot_belief_progression(belief_result, reward_steps, trials=None):
    """Plot initial and selected trial-end spatial belief snapshots."""
    snapshots = belief_result["snapshots"]
    distributions = belief_result["snapshot_beliefs"]
    trial_ends = snapshots.index[snapshots["phase"] == "trial_end"].to_numpy()
    if trial_ends.size == 0:
        raise ValueError("No trial-end belief snapshots are available")
    if trials is None:
        available_trials = snapshots.loc[trial_ends, "trial"].to_numpy()
        positions = np.unique(
            np.rint(
                np.linspace(0, len(available_trials) - 1, 3)
            ).astype(int)
        )
        trials = available_trials[positions].tolist()

    chosen = [0]
    labels = ["initial"]
    for trial in trials:
        matches = snapshots.index[
            (snapshots["phase"] == "trial_end")
            & (snapshots["trial"] == int(trial))
        ].to_numpy()
        if matches.size:
            chosen.append(int(matches[-1]))
            labels.append(f"after trial {int(trial)}")

    figure, axes = plt.subplots(
        1, len(chosen), figsize=(4 * len(chosen), 3.6), constrained_layout=True
    )
    axes = np.atleast_1d(axes)
    extent = [
        belief_result["x_axis_px"][0],
        belief_result["x_axis_px"][-1],
        belief_result["y_axis_px"][-1],
        belief_result["y_axis_px"][0],
    ]
    centers = reward_steps[
        ["reward_center_x_px", "reward_center_y_px"]
    ].dropna()
    center = centers.iloc[0].to_numpy(dtype=float) if len(centers) else None
    for axis, index, label in zip(axes, chosen, labels):
        image = axis.imshow(
            distributions[index],
            extent=extent,
            aspect="equal",
            cmap="magma",
        )
        if center is not None:
            _plot_reward_marker(
                axis, center, radius_px=_reward_sigma_px(reward_steps),
                label="true center (diagnostic)",
            )
        map_index = int(np.nanargmax(distributions[index]))
        map_row, map_column = np.unravel_index(
            map_index, distributions[index].shape
        )
        _plot_map_marker(
            axis, belief_result["x_axis_px"][map_column],
            belief_result["y_axis_px"][map_row], markersize=9,
        )
        axis.set(title=label, xlabel="x (px)", ylabel="y (px)")
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    if center is not None:
        axes[-1].legend(loc="upper left", bbox_to_anchor=(1.2, 1))
    return figure, axes


def load_reward_session(
    base_path,
    monkey,
    date,
    session,
    *,
    align_gaze=True,
    gaze_export_path=None,
    force_gaze_export=False,
    source_folder="experimental",
):
    """Select, load, validate, and preprocess one reward-learning session."""
    path = select_session_file(
        base_path, monkey, date, session, source_folder=source_folder
    )
    ex = load_ex(path)
    trial_table, event_table = build_reward_tables(ex)
    outside = int(trial_table["n_reward_events_outside_trial"].sum())
    if outside:
        raise ValueError(
            f"{outside} reward releases fell outside resolved trial windows"
        )
    step_table, event_table = build_reward_step_table(ex, event_table)
    if int(step_table["reward_event_count_in_step"].sum()) != len(event_table):
        raise RuntimeError("Step-level reward counts do not match the event table")
    resolved_gaze_export = None
    if align_gaze:
        resolved_gaze_export = ensure_step_gaze_export(
            path,
            output_path=gaze_export_path,
            force=force_gaze_export,
        )
        step_table = attach_step_gaze(step_table, resolved_gaze_export)
        event_table = event_table.merge(
            step_table[
                [
                    "trial", "step", "gaze_x_px", "gaze_y_px",
                    "gaze_valid", "model_mask", "gaze_t_rel_sec",
                ]
            ],
            on=["trial", "step"],
            how="left",
            validate="many_to_one",
        )
    return {
        "path": path,
        "gaze_export_path": resolved_gaze_export,
        "ex": ex,
        "trials": trial_table,
        "events": event_table,
        "steps": step_table,
        "summary": {
            "n_trials": len(trial_table),
            "n_steps": len(step_table),
            "n_reward_events": len(event_table),
            "n_valid_gaze_steps": (
                int(step_table["gaze_valid"].sum()) if align_gaze else None
            ),
            "reward_duration_sec": _session_reward_duration(ex),
        },
    }


def print_reward_audit(ex, trial_table, event_table):
    clocks = trial_table["reward_clock_mode"].value_counts(dropna=False)
    print(f"Trials loaded: {len(trial_table)}")
    print(f"Reward releases: {len(event_table)}")
    print(f"Fixed release duration: {_session_reward_duration(ex):g} sec")
    print("Reward timestamp clock classification:")
    for clock, count in clocks.items():
        print(f"  {clock}: {count} trials")
    outside = int(trial_table["n_reward_events_outside_trial"].sum())
    print(f"Events outside resolved trial windows: {outside}")
    if outside:
        raise ValueError(
            "Some reward events fell outside their resolved trial windows; "
            "inspect timing before building a learning model"
        )
    nonempty = trial_table["n_reward_events"] > 0
    print(
        "Events/trial: "
        f"{trial_table['n_reward_events'].mean():.2f} mean; "
        f"{trial_table['n_reward_events'].median():.1f} median; "
        f"{int(nonempty.sum())}/{len(trial_table)} trials with >=1"
    )


def plot_reward_audit(trial_table, event_table):
    """Plot event raster, per-trial counts, and cumulative release history."""
    figure, axes = plt.subplots(
        3,
        1,
        figsize=(11, 8),
        constrained_layout=True,
        gridspec_kw={"height_ratios": [1.5, 1.0, 1.0]},
    )

    if not event_table.empty:
        axes[0].scatter(
            event_table["reward_time_stim_sec"],
            event_table["trial"],
            s=8,
            color="tab:blue",
            alpha=0.7,
            linewidths=0,
        )
    axes[0].axvline(0, color="black", linewidth=1, linestyle=":")
    axes[0].set(
        xlabel="Time from stimulus onset (sec)",
        ylabel="Trial",
        title="Reward-release raster",
    )
    axes[0].invert_yaxis()

    axes[1].plot(
        trial_table["trial"],
        trial_table["n_reward_events_post_stim"],
        color="tab:blue",
        linewidth=1,
        marker=".",
        markersize=3,
    )
    axes[1].set(
        xlabel="Trial",
        ylabel="Release count",
        title="Reward releases per trial",
    )

    axes[2].plot(
        trial_table["trial"],
        np.cumsum(trial_table["n_reward_events_post_stim"]),
        color="tab:green",
        linewidth=1.5,
    )
    axes[2].set(
        xlabel="Trial",
        ylabel="Cumulative releases",
        title="Cumulative reward-feedback history",
    )
    return figure, axes
