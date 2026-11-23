"""Loading and visualization helpers for saved day-level SM/SM3 fits."""

from __future__ import annotations

import re
from datetime import date as calendar_date
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import t as student_t

import sm_day
import sm3_day
from cops_animals import expand_animals


DEFAULT_HMM_ROOT = Path(
    r"C:\Users\zajkowskiwk\OneDrive - National Institutes of Health"
) / "cops_project" / "output" / "exp1" / "hmm"


def _despine_axes(axes):
    """Use an open scientific-figure frame by default."""
    for axis in np.asarray(axes, dtype=object).ravel():
        if hasattr(axis, "spines"):
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)

_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2,
    "mar": 3, "march": 3, "apr": 4, "april": 4, "may": 5,
    "jun": 6, "june": 6, "jul": 7, "july": 7, "aug": 8,
    "august": 8, "sep": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12,
    "december": 12,
}


def _model_spec(model):
    model = str(model).strip().lower()
    if model == "sm":
        return model, "tidSM", "targetidsens_random_effect_cv"
    if model == "sm3":
        return model, "tidSM3", "targetidsens3_distance_gated_random_effect_cv"
    raise ValueError("model must be 'sm' or 'sm3'")


def _animal_name(animal):
    key = str(animal).strip().lower()
    if key in {"ka", "kaki"}:
        return "kaki"
    if key in {"ly", "lychee"}:
        return "lychee"
    raise ValueError("animal must be ka/kaki or ly/lychee")


def _fit_candidates(fit_dir, animal, stem):
    expression = re.compile(
        rf"^{re.escape(animal)}_(\d{{4}}\.\d{{2}}\.\d{{2}})_"
        rf"{re.escape(stem)}(?:_v\d+)?\.joblib$"
    )
    output = []
    for path in fit_dir.glob("*.joblib"):
        match = expression.match(path.name)
        if match:
            output.append((path, match.group(1)))
    return output


def _resolve_date(value, candidates):
    text = str(value).strip()
    normalized = text.replace("-", ".").replace("_", ".")
    if re.fullmatch(r"\d{4}\.\d{1,2}\.\d{1,2}", normalized):
        year, month, day = map(int, normalized.split("."))
        return f"{year:04d}.{month:02d}.{day:02d}"
    match = re.fullmatch(r"([A-Za-z]+)\s*(\d{1,2})", text)
    if not match or match.group(1).lower() not in _MONTHS:
        raise ValueError("date must look like 'jul17' or '2026.07.17'")
    month = _MONTHS[match.group(1).lower()]
    day = int(match.group(2))
    matches = sorted({
        date for _, date in candidates
        if int(date[5:7]) == month and int(date[8:10]) == day
    })
    if not matches:
        raise FileNotFoundError(
            f"No saved fit matches {text!r} for the selected animal/model"
        )
    if len(matches) > 1:
        raise ValueError(
            f"{text!r} matches multiple years: {matches}; specify YYYY.MM.DD"
        )
    return matches[0]


def load_sm_fit(animal, date, model="sm3", *, hmm_root=None, fit_path=None):
    """Load the newest saved CV random-effects fit for one animal-day."""
    model, folder, stem = _model_spec(model)
    animal = _animal_name(animal)
    if fit_path is None:
        root = DEFAULT_HMM_ROOT if hmm_root is None else Path(hmm_root)
        fit_dir = Path(root).expanduser().resolve() / folder / "fits"
        candidates = _fit_candidates(fit_dir, animal, stem)
        resolved_date = _resolve_date(date, candidates)
        matches = [path for path, saved_date in candidates
                   if saved_date == resolved_date]
        if not matches:
            raise FileNotFoundError(
                f"No {model.upper()} fit found for {animal} {resolved_date} "
                f"under {fit_dir}"
            )
        path = max(matches, key=lambda value: value.stat().st_mtime)
    else:
        path = Path(fit_path).expanduser().resolve()
        resolved_date = None
        if not path.is_file():
            raise FileNotFoundError(path)
    artifact = (sm_day.load_sm_day_fit(path) if model == "sm"
                else sm3_day.load_sm3_day_fit(path))
    if resolved_date is not None and str(artifact.get("date")) != resolved_date:
        raise RuntimeError("The saved artifact date does not match its filename")
    artifact["_explore_model"] = model
    artifact["_explore_fit_path"] = path
    return artifact


def describe_sm_fit(artifact):
    """Return a one-row summary of a loaded SM/SM3 artifact."""
    model = artifact.get("_explore_model") or (
        "sm3" if "targetidsens3" in str(artifact.get("schema", "")) else "sm"
    )
    independent = (artifact["two_stage"] if model == "sm"
                   else artifact["independent"])
    random_cv = artifact["random_cv"]
    aggregate = random_cv["comparison_aggregate"].iloc[0]
    day_data = independent["day_data"]
    return pd.DataFrame([{
        "model": model,
        "animal": artifact.get("animal", day_data.get("animal")),
        "date": artifact.get("date", day_data.get("date")),
        "blocks": len(independent["block_results"]),
        "folds": len(random_cv["fold_results"]),
        "converged_folds": int(random_cv["convergence"].converged.sum()),
        "independent_cv_nll": float(aggregate.independent_cv_nll_per_obs),
        "random_effect_cv_nll": float(aggregate.random_effect_cv_nll_per_obs),
        "random_effect_advantage": float(aggregate.random_effect_nll_advantage),
        "fit_path": str(artifact.get("_explore_fit_path", "")),
    }])


def _fold_parameter_table(artifact):
    pieces = []
    for result in artifact["random_cv"]["fold_results"]:
        table = result["block_parameter_table"].copy()
        # Legacy SM fits parameterized sensory uncertainty at zero speed.
        # Present them on the current, better-identified typical-speed scale
        # without changing the saved artifact or its fitted predictions.
        if (
            "sensory_sd_typical_speed" not in table
            and "sensory_sd_zero_speed" in table
        ):
            if "beta_velocity" not in table:
                raise KeyError(
                    "Legacy sensory_sd_zero_speed estimates require a "
                    "beta_velocity column for typical-speed conversion"
                )
            table["sensory_sd_typical_speed"] = (
                table["sensory_sd_zero_speed"].astype(float)
                * np.exp(
                    0.5
                    * table["beta_velocity"].astype(float)
                    * sm_day.SENSORY_REFERENCE_SPEED_NORMALIZED
                )
            )
        table["fold"] = int(result["fold"])
        pieces.append(table)
    if not pieces:
        raise ValueError("The saved fit contains no CV fold parameter tables")
    table = pd.concat(pieces, ignore_index=True)

    # p_switch is a probability per target-update step. Express it as the
    # equivalent continuous-time hazard so it is directly comparable with
    # the acquisition and loss rates (both already reported in 1/s).
    model = artifact.get("_explore_model") or (
        "sm3" if "targetidsens3" in str(artifact.get("schema", "")) else "sm"
    )
    independent = artifact["two_stage"] if model == "sm" else artifact["independent"]
    dt_by_block = {}
    for result in independent.get("block_results", []):
        block = int(result["block"])
        median_dt = float(result["model"]["config"]["median_dt"])
        if np.isfinite(median_dt) and median_dt > 0:
            dt_by_block[block] = median_dt
    median_dt = table["block"].astype(int).map(dt_by_block).astype(float)
    if median_dt.isna().any():
        missing = sorted(table.loc[median_dt.isna(), "block"].astype(int).unique())
        raise KeyError(f"Could not resolve median_dt for block(s) {missing}")
    probability = np.clip(table["p_switch"].astype(float), 0.0, 1.0 - 1e-12)
    table["switch_rate_per_s"] = -np.log1p(-probability) / median_dt
    table["switch_probability_1s"] = -np.expm1(
        -table["switch_rate_per_s"].astype(float)
    )
    for rate_name, probability_name in (
        ("acquisition_rate_per_s", "acquisition_probability_1s"),
        ("loss_rate_per_s", "loss_probability_1s"),
    ):
        if rate_name in table:
            rate = np.clip(table[rate_name].astype(float), 0.0, np.inf)
            table[probability_name] = -np.expm1(-rate)
    return table


def _condition_key(pair):
    return float(pair[0]), -float(pair[1])


def _condition_panel(axis, table, parameter, label, colors, condition_x):
    folds = sorted(table.fold.unique())
    offsets = dict(zip(folds, np.linspace(-0.10, 0.10, len(folds))))
    for block, group in table.groupby("block"):
        block = int(block)
        means, sds = [], []
        for pair in condition_x:
            selected = group[
                np.isclose(group.backgroundNoiseLvl, pair[0])
                & np.isclose(group.targetVisibility, pair[1])
            ]
            means.append(selected[parameter].mean())
            sds.append(selected[parameter].std(ddof=1))
            for _, row in selected.iterrows():
                axis.scatter(
                    condition_x[pair] + offsets[int(row.fold)], row[parameter],
                    s=18, alpha=.35, color=colors[block], linewidth=0,
                )
        x = np.asarray(list(condition_x.values()), dtype=float)
        axis.errorbar(
            x, means, yerr=np.nan_to_num(sds, nan=0.0), marker="o", lw=1.5,
            capsize=2, color=colors[block], label=f"block {block}",
        )
    pairs = list(condition_x)
    axis.set_xticks(
        list(condition_x.values()),
        [f"bg={bg:g}\nvis={vis:g}" for bg, vis in pairs],
    )
    axis.set(xlabel="difficulty (easiest to hardest)", ylabel=label)
    axis.grid(alpha=.2)


def _block_panel(axis, table, parameter, label, colors):
    collapsed = table.groupby(["fold", "block"], as_index=False)[parameter].first()
    blocks = sorted(collapsed.block.unique())
    folds = sorted(collapsed.fold.unique())
    offsets = dict(zip(folds, np.linspace(-0.10, 0.10, len(folds))))
    means = []
    for block in blocks:
        selected = collapsed[collapsed.block == block]
        means.append(selected[parameter].mean())
        for _, row in selected.iterrows():
            axis.scatter(
                int(block) + offsets[int(row.fold)], row[parameter], s=28,
                alpha=.4, color=colors[int(block)], linewidth=0,
            )
    axis.plot(blocks, means, "o-", color="0.35", lw=1.4)
    axis.set(xticks=blocks, xlabel="block", ylabel=label)
    axis.grid(alpha=.2)


def _shared_panel(axis, table, parameter, label):
    values = table.groupby("fold")[parameter].mean().astype(float)
    offsets = np.linspace(-.08, .08, len(values))
    axis.scatter(offsets, values, color="#4c78a8", alpha=.55, s=32)
    mean = values.mean()
    sd = values.std(ddof=1)
    axis.errorbar([0], [mean], yerr=[[0 if np.isnan(sd) else sd],
                                    [0 if np.isnan(sd) else sd]],
                  fmt="o", color="black", capsize=5, lw=1.5)
    axis.set(xticks=[0], xticklabels=["shared"], xlim=(-.35, .35), ylabel=label)
    axis.grid(axis="y", alpha=.2)


def plot_sm_parameters(artifact, transition_scale="rate"):
    """Plot CV random-effect parameter estimates.

    Parameters
    ----------
    artifact : dict
        Saved SM or SM3 fit loaded by :func:`load_sm_fit`.
    transition_scale : {"rate", "probability"}, default "rate"
        Display target switching, acquisition, and loss as continuous-time
        rates in 1/s, or as probabilities of occurring within one second.
    """
    transition_scale = str(transition_scale).strip().lower()
    if transition_scale not in {"rate", "probability"}:
        raise ValueError(
            "transition_scale must be 'rate' or 'probability'"
        )
    model = artifact.get("_explore_model") or (
        "sm3" if "targetidsens3" in str(artifact.get("schema", "")) else "sm"
    )
    table = _fold_parameter_table(artifact)
    blocks = sorted(int(value) for value in table.block.unique())
    colors = dict(zip(blocks, plt.cm.viridis(np.linspace(.12, .88, len(blocks)))))
    pairs = sorted({
        (float(bg), float(vis)) for bg, vis in zip(
            table.backgroundNoiseLvl, table.targetVisibility
        )
    }, key=_condition_key)
    condition_x = {pair: index for index, pair in enumerate(pairs)}
    condition_specs = [(
        "sensory_sd_typical_speed",
        "average-speed sensory uncertainty (deg SD)",
    )]
    if transition_scale == "rate":
        condition_specs.append(("switch_rate_per_s", "switch rate (1/s)"))
    else:
        condition_specs.append((
            "switch_probability_1s", "switch probability within 1 s"
        ))
    if model == "sm3":
        if transition_scale == "rate":
            condition_specs += [
                ("acquisition_rate_per_s", "acquisition rate (1/s)"),
                ("loss_rate_per_s", "loss rate (1/s)"),
            ]
        else:
            condition_specs += [
                (
                    "acquisition_probability_1s",
                    "acquisition probability within 1 s",
                ),
                ("loss_probability_1s", "loss probability within 1 s"),
            ]
    specs = [("condition", *value) for value in condition_specs]
    ncols = 2
    nrows = int(np.ceil(len(specs) / ncols))
    figure, axes = plt.subplots(
        nrows, ncols, figsize=(4.5*ncols, 4.1*nrows),
        constrained_layout=True, squeeze=False,
    )
    for axis, (kind, parameter, label) in zip(axes.ravel(), specs):
        if kind == "condition":
            _condition_panel(
                axis, table, parameter, label, colors, condition_x
            )
        elif kind == "block":
            _block_panel(axis, table, parameter, label, colors)
        else:
            _shared_panel(axis, table, parameter, label)
        titles = {
            "sensory_sd_typical_speed": "Average-speed sensory uncertainty",
            "switch_rate_per_s": "Switch rate",
            "switch_probability_1s": "Switch probability",
            "acquisition_rate_per_s": "Acquisition rate",
            "acquisition_probability_1s": "Acquisition probability",
            "loss_rate_per_s": "Loss rate",
            "loss_probability_1s": "Loss probability",
        }
        axis.set_title(titles.get(parameter, parameter))
        if parameter.endswith("_probability_1s"):
            axis.set_ylim(-.02, 1.02)
    for axis in axes.ravel()[len(specs):]:
        axis.axis("off")
    axes.ravel()[0].legend(frameon=False, fontsize=8)
    figure.suptitle(
        f"{model.upper()} CV random-effect parameters: "
        f"{artifact.get('animal')} {artifact.get('date')}\n"
        "points = folds; lines/error bars = fold mean ± SD",
        fontsize=13,
    )
    _despine_axes(axes)
    return figure, axes


_EXPORTED_FIT_PARAMETERS = (
    "sensory_sd_typical_speed",
    "p_switch",
    "beta_velocity",
    "sigma_motor",
    "sensorimotor_latency_ms",
    "acquisition_rate_per_s",
    "loss_rate_per_s",
)


def _parameter_is_constant(values):
    values = pd.to_numeric(values, errors="coerce").dropna().to_numpy(float)
    return len(values) <= 1 or bool(np.allclose(
        values, values[0], rtol=1e-9, atol=1e-12
    ))


def _blank_repeated_parameter_values(table, parameter_columns):
    """Show day-, block-, or condition-shared values only once."""
    output = table.copy()
    for date, date_rows in output.groupby("date", sort=False):
        date_index = date_rows.index
        for parameter in parameter_columns:
            if parameter not in output:
                continue
            if _parameter_is_constant(output.loc[date_index, parameter]):
                output.loc[date_index[1:], parameter] = np.nan
                continue
            block_groups = list(date_rows.groupby("block", sort=False))
            if block_groups and all(
                _parameter_is_constant(group[parameter])
                for _, group in block_groups
            ):
                for _, group in block_groups:
                    output.loc[group.index[1:], parameter] = np.nan
                continue
            condition_groups = list(date_rows.groupby("condition", sort=False))
            if condition_groups and all(
                _parameter_is_constant(group[parameter])
                for _, group in condition_groups
            ):
                for _, group in condition_groups:
                    output.loc[group.index[1:], parameter] = np.nan
    return output


def _artifact_parameter_table(artifact, monkey, date):
    """Collapse CV-fold estimates to one row per block and condition."""
    fold_table = _fold_parameter_table(artifact)
    keys = ["block", "backgroundNoiseLvl", "targetVisibility"]
    parameters = [
        parameter for parameter in _EXPORTED_FIT_PARAMETERS
        if parameter in fold_table
    ]
    table = fold_table.groupby(keys, as_index=False)[parameters].mean()

    # Random-effect SDs are fitted hyperparameters. Average their CV-fold
    # estimates, then place each day-level value on the first row only below.
    random_sd = {}
    for result in artifact["random_cv"]["fold_results"]:
        for name, value in result.get("random_effect_sd", {}).items():
            if np.isfinite(value):
                random_sd.setdefault(name, []).append(float(value))
    for name, values in random_sd.items():
        table[f"random_sd_{name}"] = float(np.mean(values))

    table.insert(0, "date", str(date))
    table.insert(0, "monkey", str(monkey))
    table["condition"] = [
        f"bg={float(bg):g}, vis={float(vis):g}"
        for bg, vis in zip(
            table.backgroundNoiseLvl, table.targetVisibility
        )
    ]
    table["_condition_order"] = [
        _condition_key((bg, vis)) for bg, vis in zip(
            table.backgroundNoiseLvl, table.targetVisibility
        )
    ]
    table = table.sort_values(
        ["date", "block", "_condition_order"], kind="stable"
    ).drop(columns="_condition_order").reset_index(drop=True)
    id_columns = ["monkey", "date", "block", "condition"]
    detail_columns = ["backgroundNoiseLvl", "targetVisibility"]
    value_columns = [
        column for column in table.columns
        if column not in id_columns + detail_columns
    ]
    return table[id_columns + detail_columns + value_columns], value_columns


def extract_sm_parameter_dataframes(
    *, hmm_root=None, model="sm3", save=False, save_dir=None
):
    """Extract all saved animal-day CV fits into one dataframe per monkey.

    CV-fold parameter estimates are averaged. Parameters shared at the day,
    block, or condition level are written on the first applicable row and
    replaced by NaN on subsequent rows to avoid misleading duplication. With
    ``save=True``, CSV files are written under ``fits/params`` by default.
    """
    model, folder, stem = _model_spec(model)
    root = DEFAULT_HMM_ROOT if hmm_root is None else Path(hmm_root)
    fit_dir = Path(root).expanduser().resolve() / folder / "fits"
    outputs = {}
    for monkey in ("kaki", "lychee"):
        candidates = _fit_candidates(fit_dir, monkey, stem)
        newest_by_date = {}
        for path, date in candidates:
            current = newest_by_date.get(date)
            if current is None or path.stat().st_mtime > current.stat().st_mtime:
                newest_by_date[date] = path
        pieces, parameter_columns = [], set()
        for date, path in sorted(newest_by_date.items()):
            artifact = load_sm_fit(
                monkey, date, model=model, fit_path=path
            )
            table, local_parameters = _artifact_parameter_table(
                artifact, monkey, date
            )
            pieces.append(table)
            parameter_columns.update(local_parameters)
        if pieces:
            table = pd.concat(pieces, ignore_index=True, sort=False)
            table = _blank_repeated_parameter_values(
                table, sorted(parameter_columns)
            )
        else:
            table = pd.DataFrame(columns=[
                "monkey", "date", "block", "condition",
                "backgroundNoiseLvl", "targetVisibility",
            ])
        table.attrs["model"] = model
        table.attrs["fit_directory"] = str(fit_dir)
        table.attrs["cv_fold_reduction"] = "mean"
        outputs[monkey] = table
    if save:
        output_dir = (
            fit_dir / "params" if save_dir is None
            else Path(save_dir).expanduser().resolve()
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        for monkey, table in outputs.items():
            output_path = output_dir / f"{monkey}_{model}_fitted_parameters.csv"
            table.to_csv(output_path, index=False)
            table.attrs["saved_path"] = str(output_path)
        print(f"Saved fitted parameter tables to {output_dir}")
    return outputs["kaki"], outputs["lychee"]


def explore_sm_trial(artifact, *, block=None, trial_no=None, show_reward_peak=False):
    """Launch the held-out viewer, optionally marking the true reward centre.

    The viewer also exposes this option as a checkbox. Position-versus-time
    panels show the reward coordinates as dashed horizontal reference lines.
    """
    model = artifact.get("_explore_model") or (
        "sm3" if "targetidsens3" in str(artifact.get("schema", "")) else "sm"
    )
    if model == "sm":
        return sm_day.explore_sm_day_random_effect_cv_trial(
            artifact["two_stage"], artifact["random_cv"],
            block=block, trial_no=trial_no, show_reward_peak=show_reward_peak,
        )
    return sm3_day.explore_sm3_day_random_effect_cv_trial(
        artifact["independent"], artifact["random_cv"],
        block=block, trial_no=trial_no, show_reward_peak=show_reward_peak,
    )


def replay_sm_trial(artifact, *, block=None, trial_no=None, fps=30, speed=1.,
                    repeat=False, width=760, reward_events=None, reward_cache_root=None,
                    include_all_trials=True):
    """Display abstract playback of saved trial positions and real releases.

    The separate replay uses circles for targets, a black gaze square and a
    green reward-peak cross. Playback never refits models or exports raw data.
    """
    from IPython.display import display
    from sm_replay import build_sm_trial_replay
    replay = build_sm_trial_replay(
        artifact, block=block, trial_no=trial_no, fps=fps, speed=speed,
        repeat=repeat, width=width, reward_events=reward_events,
        reward_cache_root=reward_cache_root, include_all_trials=include_all_trials,
    )
    display(replay)
    return replay


def _sm3_cv_goodness_rows(artifact):
    """Re-evaluate every held-out SM3 fold and retain predictive diagnostics."""
    independent = artifact["independent"]
    random_cv = artifact["random_cv"]
    pooled = float(independent["two_stage"]["pooled_speed_scale"])
    rows_out = []
    coverage_levels = (0.50, 0.80, 0.95)

    for block_result in independent["block_results"]:
        block = int(block_result["block"])
        model = block_result["model"]
        base = model["sensory_model"]
        data = base["_data"]
        evaluation_data = dict(data)
        ratio = float(base["config"]["speed_scale"]) / pooled
        for name in ("sensory_speed_normalized_1", "sensory_speed_normalized_2"):
            evaluation_data[name] = np.asarray(data[name]) * ratio

        bounds = np.asarray(data.get("screen_bounds", np.full(4, np.nan)), float)
        if bounds.size >= 4 and np.all(np.isfinite(bounds[:4])):
            n_mean = np.array([(bounds[0] + bounds[2]) / 2,
                               (bounds[1] + bounds[3]) / 2])
            n_var = np.array([(bounds[2] - bounds[0]) ** 2 / 12,
                              (bounds[3] - bounds[1]) ** 2 / 12])
        else:
            n_mean = np.zeros(2)
            side = np.sqrt(float(model["config"]["screen_area"]))
            n_var = np.repeat(side ** 2 / 12, 2)

        for independent_fold in model["fold_results"]:
            fold = int(independent_fold["fold"])
            random_fold = next(
                value for value in random_cv["fold_results"]
                if int(value["fold"]) == fold
            )
            for independent_fit in independent_fold["condition_fits"]:
                bg = float(independent_fit["backgroundNoiseLvl"])
                vis = float(independent_fit["targetVisibility"])
                selected = random_fold["block_parameter_table"]
                selected = selected[
                    (selected.block.astype(int) == block)
                    & np.isclose(selected.backgroundNoiseLvl, bg)
                    & np.isclose(selected.targetVisibility, vis)
                ]
                if len(selected) != 1:
                    raise ValueError(
                        f"Expected one SM3 parameter row for block {block}, "
                        f"fold {fold}, bg={bg}, vis={vis}; found {len(selected)}"
                    )
                fit = selected.iloc[0]
                test_rows = np.asarray(independent_fit["test_rows"], int)
                train_rows = np.asarray(independent_fit["train_rows"], int)
                subset = sm3_day.tid._targetidsens_subset(evaluation_data, test_rows)
                config = dict(model["config"])
                config["current_latency_seconds"] = (
                    float(fit.sensorimotor_latency_ms) / 1000
                )
                evaluated = sm3_day._evaluate_typical_sm3(
                    subset, fit.sensory_sd_typical_speed, fit.beta_velocity,
                    fit.sigma_motor, fit.p_switch,
                    fit.acquisition_rate_per_s, fit.loss_rate_per_s,
                    config, model["nontracking_emission_model"],
                    return_posterior=True,
                )
                valid = np.asarray(evaluated["score_mask"], bool)
                gaze = np.asarray(subset["gaze"], float)
                weights = np.asarray(evaluated["predictive"], float)
                means_t = np.asarray(evaluated["mu"], float)
                variances_t = np.asarray(evaluated["total_variance"], float)
                log_emission = np.asarray(evaluated["log_emission"], float)

                # Proper one-step log score: the state prior precedes gaze_t.
                log_density = logsumexp(
                    np.log(np.clip(weights, 1e-300, 1.0)) + log_emission,
                    axis=2,
                )

                # The N-state density is not Gaussian. Its uniform-screen moments
                # are used only for coordinate predictions and ellipse calibration;
                # the NLL above uses the exact fitted distance-gated density.
                component_means = np.concatenate([
                    means_t,
                    np.broadcast_to(n_mean, (*valid.shape, 1, 2)),
                ], axis=2)
                component_var = np.concatenate([
                    np.repeat(variances_t[:, :, :, None], 2, axis=3),
                    np.broadcast_to(n_var, (*valid.shape, 1, 2)),
                ], axis=2)
                pred_mean = np.sum(weights[:, :, :, None] * component_means, axis=2)
                pred_var = np.sum(
                    weights[:, :, :, None]
                    * (component_var + (component_means - pred_mean[:, :, None, :]) ** 2),
                    axis=2,
                )

                # Target-blind condition-by-time baseline, estimated on training trials.
                train_gaze = np.asarray(data["gaze"], float)[train_rows]
                train_mask = np.asarray(data["mask"], bool)[train_rows]
                masked_train = np.where(train_mask[:, :, None], train_gaze, np.nan)
                with np.errstate(invalid="ignore"):
                    null_mean = np.nanmean(masked_train, axis=0)
                global_mean = np.nanmean(masked_train.reshape(-1, 2), axis=0)
                null_mean = np.where(np.isfinite(null_mean), null_mean, global_mean)
                residual_train = masked_train - null_mean[None, :, :]
                null_var = np.nanmean(residual_train ** 2, axis=(0, 1))
                null_var = np.maximum(null_var, 1e-6)
                null_pred = np.broadcast_to(null_mean, gaze.shape)
                null_log_density = -(
                    np.log(2 * np.pi) + .5 * np.log(np.prod(null_var))
                    + .5 * np.sum((gaze - null_pred) ** 2 / null_var, axis=2)
                )

                sq_error = np.sum((gaze - pred_mean) ** 2, axis=2)
                null_sq_error = np.sum((gaze - null_pred) ** 2, axis=2)
                mahalanobis2 = np.sum(
                    (gaze - pred_mean) ** 2 / np.maximum(pred_var, 1e-9), axis=2
                )
                condition = int(independent_fit["condition_index"])
                for local_trial, time_index in zip(*np.where(valid)):
                    item = {
                        "block": block, "fold": fold, "condition": condition,
                        "backgroundNoiseLvl": bg, "targetVisibility": vis,
                        "trial_no": int(data["trial_idx"][test_rows[local_trial]]),
                        "model_log_density": log_density[local_trial, time_index],
                        "null_log_density": null_log_density[local_trial, time_index],
                        "squared_error_deg2": sq_error[local_trial, time_index],
                        "null_squared_error_deg2": null_sq_error[local_trial, time_index],
                        "mahalanobis2": mahalanobis2[local_trial, time_index],
                    }
                    for level in coverage_levels:
                        item[f"covered_{int(level * 100)}"] = (
                            item["mahalanobis2"] <= -2 * np.log(1 - level)
                        )
                    rows_out.append(item)
    return pd.DataFrame(rows_out)


def sm_predictive_goodness_of_fit(artifact):
    """Compute observation-weighted, held-out predictive fit metrics for SM3.

    NLL uses the exact one-step state-mixture density. R-squared compares the
    predictive coordinate mean with a leakage-free condition-by-time gaze-mean
    baseline estimated from each training fold. Coverage uses moment-matched
    predictive ellipses and is therefore approximate for the SM3 N state.
    """
    model = artifact.get("_explore_model") or (
        "sm3" if "targetidsens3" in str(artifact.get("schema", "")) else "sm"
    )
    if model != "sm3":
        raise NotImplementedError(
            "These spatial-density diagnostics currently require an SM3 artifact."
        )
    rows = _sm3_cv_goodness_rows(artifact)
    if rows.empty:
        raise ValueError("The artifact produced no held-out scored observations")

    def summarize(group):
        n = len(group)
        model_nll = -group.model_log_density.mean()
        null_nll = -group.null_log_density.mean()
        model_sse = group.squared_error_deg2.sum()
        null_sse = group.null_squared_error_deg2.sum()
        result = {
            "n_obs": n,
            "predictive_nll_per_obs": model_nll,
            "null_nll_per_obs": null_nll,
            "information_gain_bits_per_obs": (null_nll - model_nll) / np.log(2),
            "predictive_rmse_deg": np.sqrt(model_sse / n),
            "null_rmse_deg": np.sqrt(null_sse / n),
            "predictive_r2": 1 - model_sse / null_sse,
        }
        for level in (50, 80, 95):
            result[f"coverage_{level}"] = group[f"covered_{level}"].mean()
            result[f"coverage_error_{level}"] = result[f"coverage_{level}"] - level / 100
        return pd.Series(result)

    overall = summarize(rows).to_frame().T
    by_condition = (
        rows.groupby(["condition", "backgroundNoiseLvl", "targetVisibility"],
                     sort=True, observed=True)
        .apply(summarize, include_groups=False).reset_index()
    )
    return {"overall": overall, "by_condition": by_condition, "rows": rows}


def plot_sm_predictive_goodness_of_fit(result):
    """Plot held-out RMSE, information gain, R2, and spatial coverage."""
    table = result["by_condition"].copy()
    labels = [f"bg={b:g}, vis={v:g}" for b, v in zip(
        table.backgroundNoiseLvl, table.targetVisibility
    )]
    x = np.arange(len(table))
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), constrained_layout=True)
    axes[0, 0].plot(x, table.predictive_rmse_deg, "o-", label="SM3")
    axes[0, 0].plot(x, table.null_rmse_deg, "o--", label="train-fold mean")
    axes[0, 0].set_ylabel("Held-out 2D RMSE (deg)"); axes[0, 0].legend(frameon=False)
    axes[0, 1].bar(x, table.information_gain_bits_per_obs)
    axes[0, 1].axhline(0, color="0.3", lw=1); axes[0, 1].set_ylabel("Information gain (bits / observation)")
    axes[1, 0].bar(x, table.predictive_r2)
    axes[1, 0].axhline(0, color="0.3", lw=1); axes[1, 0].set_ylabel("Predictive R²")
    for level, color in zip((50, 80, 95), ("#0072B2", "#009E73", "#D55E00")):
        axes[1, 1].plot(x, table[f"coverage_{level}"], "o-", color=color, label=f"{level}%")
        axes[1, 1].axhline(level / 100, color=color, ls=":", alpha=.55)
    axes[1, 1].set_ylim(0, 1); axes[1, 1].set_ylabel("Observed ellipse coverage")
    axes[1, 1].legend(frameon=False, ncol=3)
    for axis in axes.ravel():
        axis.set_xticks(x, labels, rotation=35, ha="right")
        axis.grid(alpha=.2, axis="y")
    _despine_axes(axes)
    return fig, axes


def sm_train_fold_mean_gaze_trajectories(artifact):
    """Return the target-blind training-mean trajectories used by SM3 GOF.

    There is one trajectory for every block, condition, and CV fold.  Each is
    estimated only from that fold's training trials, exactly as in
    ``_sm3_cv_goodness_rows``.  Samples without any usable training gaze are
    left as NaN rather than filled with the global fallback used for scoring.
    """
    model = artifact.get("_explore_model") or (
        "sm3" if "targetidsens3" in str(artifact.get("schema", "")) else "sm"
    )
    if model != "sm3":
        raise NotImplementedError(
            "Training-fold mean gaze trajectories currently require an SM3 artifact."
        )

    records = []
    for block_result in artifact["independent"]["block_results"]:
        block = int(block_result["block"])
        fitted = block_result["model"]
        data = fitted["sensory_model"]["_data"]
        gaze = np.asarray(data["gaze"], float)
        mask = np.asarray(data["mask"], bool)
        for fold_result in fitted["fold_results"]:
            fold = int(fold_result["fold"])
            for condition_fit in fold_result["condition_fits"]:
                train_rows = np.asarray(condition_fit["train_rows"], int)
                train_gaze = gaze[train_rows]
                train_mask = mask[train_rows] & np.all(
                    np.isfinite(train_gaze), axis=2
                )
                n_train = np.sum(train_mask, axis=0)
                summed_gaze = np.sum(
                    np.where(train_mask[:, :, None], train_gaze, 0.0), axis=0
                )
                mean_gaze = np.full_like(summed_gaze, np.nan, dtype=float)
                np.divide(
                    summed_gaze, n_train[:, None], out=mean_gaze,
                    where=n_train[:, None] > 0,
                )
                bg = float(condition_fit["backgroundNoiseLvl"])
                vis = float(condition_fit["targetVisibility"])
                condition = int(condition_fit["condition_index"])
                for time_index, ((x_deg, y_deg), count) in enumerate(
                    zip(mean_gaze, n_train)
                ):
                    records.append({
                        "block": block,
                        "fold": fold,
                        "condition": condition,
                        "backgroundNoiseLvl": bg,
                        "targetVisibility": vis,
                        "time_index": time_index,
                        "time_s": time_index / 30.0,
                        "mean_gaze_x_deg": x_deg,
                        "mean_gaze_y_deg": y_deg,
                        "n_training_observations": int(count),
                    })
    result = pd.DataFrame.from_records(records)
    if result.empty:
        raise ValueError("The artifact contains no SM3 training-fold trajectories")
    return result


def plot_sm_train_fold_mean_gaze_trajectories(
    artifact, *, show_fold_trajectories=True
):
    """Plot the condition-specific target-blind baselines used in GOF plot 1."""
    trajectories = sm_train_fold_mean_gaze_trajectories(artifact)
    conditions = sorted(
        set(zip(trajectories.backgroundNoiseLvl,
                trajectories.targetVisibility)),
        key=_condition_key,
    )
    n_columns = min(3, len(conditions))
    n_rows = int(np.ceil(len(conditions) / n_columns))
    figure, axes = plt.subplots(
        n_rows, n_columns, figsize=(4.0 * n_columns, 3.8 * n_rows),
        squeeze=False, constrained_layout=True,
    )
    colors = plt.cm.viridis(np.linspace(0.12, 0.88, len(conditions)))
    for axis, pair, color in zip(axes.ravel(), conditions, colors):
        selected = trajectories[
            np.isclose(trajectories.backgroundNoiseLvl, pair[0])
            & np.isclose(trajectories.targetVisibility, pair[1])
        ]
        if show_fold_trajectories:
            for _, path in selected.groupby(["block", "fold"], sort=False):
                axis.plot(
                    path.mean_gaze_x_deg, path.mean_gaze_y_deg,
                    color=color, alpha=.16, lw=.8,
                )
        average = (
            selected.groupby("time_index", observed=True)
            .agg(mean_gaze_x_deg=("mean_gaze_x_deg", "mean"),
                 mean_gaze_y_deg=("mean_gaze_y_deg", "mean"))
            .reset_index()
        )
        valid = np.isfinite(average.mean_gaze_x_deg) & np.isfinite(
            average.mean_gaze_y_deg
        )
        average = average.loc[valid]
        axis.plot(
            average.mean_gaze_x_deg, average.mean_gaze_y_deg,
            color=color, lw=2.3, label="mean across train folds",
        )
        if not average.empty:
            axis.scatter(
                average.mean_gaze_x_deg.iloc[0],
                average.mean_gaze_y_deg.iloc[0],
                color="black", s=28, marker="o", zorder=4, label="start",
            )
            axis.scatter(
                average.mean_gaze_x_deg.iloc[-1],
                average.mean_gaze_y_deg.iloc[-1],
                color="black", s=36, marker="x", zorder=4, label="end",
            )
        axis.axhline(0, color=".8", lw=.7)
        axis.axvline(0, color=".8", lw=.7)
        axis.set(
            title=f"bg={pair[0]:g}, vis={pair[1]:g}",
            xlabel="Mean gaze x (deg)", ylabel="Mean gaze y (deg)",
            aspect="equal",
        )
        axis.grid(alpha=.15)
    for axis in axes.ravel()[len(conditions):]:
        axis.set_visible(False)
    axes.ravel()[0].legend(frameon=False, fontsize=8)
    figure.suptitle("Target-blind training-fold mean gaze trajectories")
    _despine_axes(axes)
    return figure, axes, trajectories


def _gof_date_boundary(value, candidates, *, lower):
    if value is None or str(value).strip() == "":
        dates = sorted({saved_date for _, saved_date in candidates})
        return dates[0] if lower else dates[-1]
    text = str(value).strip()
    if text.lower() == "today":
        return calendar_date.today().strftime("%Y.%m.%d")
    normalized = text.replace("-", ".").replace("_", ".")
    if re.fullmatch(r"\d{4}\.\d{1,2}\.\d{1,2}", normalized):
        year, month, day = map(int, normalized.split("."))
        return f"{year:04d}.{month:02d}.{day:02d}"
    match = re.fullmatch(r"([A-Za-z]+)\s*(\d{1,2})", text)
    if not match or match.group(1).lower() not in _MONTHS:
        raise ValueError(
            "date boundary must look like 'Jul02', '2026.07.02', or 'today'"
        )
    years = sorted({int(saved_date[:4]) for _, saved_date in candidates})
    if len(years) != 1:
        raise ValueError(
            f"{text!r} is ambiguous because saved fits span years {years}; "
            "specify YYYY.MM.DD"
        )
    month = _MONTHS[match.group(1).lower()]
    day = int(match.group(2))
    try:
        parsed = calendar_date(years[0], month, day)
    except ValueError as exc:
        raise ValueError(f"Invalid date boundary {text!r}") from exc
    return parsed.strftime("%Y.%m.%d")


def collect_sm3_predictive_goodness_of_fit(
    *, animals=("kaki", "lychee"), date_from=None, date_to=None,
    hmm_root=None, use_cache=True, force=False,
):
    """Evaluate all selected saved SM3 fits and cache day-level GOF tables.

    Each animal-day remains one independent aggregation unit. Cached tables are
    reused only when they are newer than their source joblib artifact.
    """
    root = DEFAULT_HMM_ROOT if hmm_root is None else Path(hmm_root)
    fit_dir = Path(root).expanduser().resolve() / "tidSM3" / "fits"
    if not fit_dir.is_dir():
        raise FileNotFoundError(fit_dir)
    animal_names = expand_animals(animals)
    candidates = []
    by_animal = {}
    for animal in animal_names:
        found = _fit_candidates(
            fit_dir, animal, "targetidsens3_distance_gated_random_effect_cv"
        )
        by_date = {}
        for path, saved_date in found:
            previous = by_date.get(saved_date)
            if previous is None or path.stat().st_mtime > previous.stat().st_mtime:
                by_date[saved_date] = path
        by_animal[animal] = by_date
        candidates.extend((path, saved_date) for saved_date, path in by_date.items())
    if not candidates:
        raise FileNotFoundError(f"No saved SM3 fits were found under {fit_dir}")
    start = _gof_date_boundary(date_from, candidates, lower=True)
    stop = _gof_date_boundary(date_to, candidates, lower=False)
    if start > stop:
        raise ValueError("date_from must not be later than date_to")
    jobs = [
        (animal, saved_date, path)
        for animal in animal_names
        for saved_date, path in sorted(by_animal[animal].items())
        if start <= saved_date <= stop
    ]
    if not jobs:
        raise ValueError("No saved SM3 fits fall in the requested date range")

    cache_dir = fit_dir / "gof"
    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
    condition_tables, overall_tables, report = [], [], []
    for index, (animal, saved_date, fit_path) in enumerate(jobs, start=1):
        cache_path = cache_dir / f"{fit_path.stem}_gof.csv"
        cached = (
            use_cache and not force and cache_path.is_file()
            and cache_path.stat().st_mtime >= fit_path.stat().st_mtime
        )
        print(
            f"[GOF {index}/{len(jobs)}] {animal} {saved_date}: "
            f"{'cache' if cached else 'evaluating'}"
        )
        if cached:
            stored = pd.read_csv(cache_path)
        else:
            artifact = load_sm_fit(
                animal, saved_date, model="sm3", fit_path=fit_path
            )
            goodness = sm_predictive_goodness_of_fit(artifact)
            condition = goodness["by_condition"].copy()
            condition.insert(0, "level", "condition")
            overall = goodness["overall"].copy()
            overall.insert(0, "level", "overall")
            overall["condition"] = np.nan
            overall["backgroundNoiseLvl"] = np.nan
            overall["targetVisibility"] = np.nan
            stored = pd.concat([overall, condition], ignore_index=True, sort=False)
            stored.insert(0, "date", saved_date)
            stored.insert(0, "animal", animal)
            stored["fit_path"] = str(fit_path)
            if use_cache:
                stored.to_csv(cache_path, index=False)
        stored["animal"] = animal
        stored["date"] = saved_date
        condition_tables.append(stored.loc[stored.level.eq("condition")].copy())
        overall_tables.append(stored.loc[stored.level.eq("overall")].copy())
        report.append({
            "animal": animal, "date": saved_date,
            "source": "cache" if cached else "evaluated",
            "fit_path": str(fit_path),
            "cache_path": str(cache_path) if use_cache else None,
        })
    return {
        "schema": "sm3-predictive-gof-range-v1",
        "by_day_condition": pd.concat(condition_tables, ignore_index=True),
        "overall_by_day": pd.concat(overall_tables, ignore_index=True),
        "report": pd.DataFrame(report),
        "date_from": start, "date_to": stop,
        "aggregation_unit": "animal-day",
    }


def _gof_across_day_summary(table, metric_columns):
    group_columns = ["animal", "condition", "backgroundNoiseLvl",
                     "targetVisibility"]
    records = []
    for keys, group in table.groupby(group_columns, observed=True, sort=False):
        for metric in metric_columns:
            values = group[metric].dropna().to_numpy(float)
            count = len(values)
            mean = float(np.mean(values)) if count else np.nan
            sd = float(np.std(values, ddof=1)) if count > 1 else np.nan
            se = sd / np.sqrt(count) if count > 1 else np.nan
            critical = float(student_t.ppf(.975, count - 1)) if count > 1 else np.nan
            records.append({
                **dict(zip(group_columns, keys)), "metric": metric,
                "n_days": count, "mean": mean, "sd_across_days": sd,
                "se": se, "ci95": critical * se if count > 1 else np.nan,
            })
    return pd.DataFrame(records)


def plot_sm3_predictive_goodness_of_fit_range(
    result, *, rmse_style="pointrange", information_gain_style="bar",
    r2_style="bar", coverage_style="pointrange",
):
    """Plot SM3 GOF across days using point-ranges, bars, or boxplots.

    Point-ranges and bars show equal-day means with 95% t-based confidence
    intervals. Boxplots show the distribution of the underlying daily values.
    Plot style is selected independently for each of the four panels.
    """
    styles = {
        "rmse": str(rmse_style).lower(),
        "information_gain": str(information_gain_style).lower(),
        "r2": str(r2_style).lower(),
        "coverage": str(coverage_style).lower(),
    }
    aliases = {"point": "pointrange", "points": "pointrange",
               "box": "boxplot", "bars": "bar"}
    styles = {name: aliases.get(value, value) for name, value in styles.items()}
    invalid = {name: value for name, value in styles.items()
               if value not in {"pointrange", "bar", "boxplot"}}
    if invalid:
        raise ValueError(
            "Plot styles must be 'pointrange', 'bar', or 'boxplot'; "
            f"received {invalid}"
        )
    data = result["by_day_condition"].copy()
    metrics = (
        "predictive_rmse_deg", "null_rmse_deg",
        "information_gain_bits_per_obs", "predictive_r2",
        "coverage_50", "coverage_80", "coverage_95",
    )
    summary = _gof_across_day_summary(data, metrics)
    figures, axes_out = {}, {}
    for animal, animal_data in data.groupby("animal", sort=False):
        conditions = sorted(
            set(zip(animal_data.backgroundNoiseLvl,
                    animal_data.targetVisibility)), key=_condition_key
        )
        one_background = len({float(bg) for bg, _ in conditions}) == 1
        labels = [
            f"vis={vis:g}" if one_background else f"bg={bg:g}, vis={vis:g}"
            for bg, vis in conditions
        ]
        x = np.arange(len(conditions))
        figure, axes = plt.subplots(
            2, 2, figsize=(10, 7.5), constrained_layout=True
        )
        selected = summary.loc[summary.animal.eq(animal)]

        def series(metric):
            rows = []
            for bg, vis in conditions:
                value = selected[
                    selected.metric.eq(metric)
                    & np.isclose(selected.backgroundNoiseLvl, bg)
                    & np.isclose(selected.targetVisibility, vis)
                ]
                rows.append((np.nan, np.nan) if value.empty else
                            (value["mean"].iloc[0], value.ci95.iloc[0]))
            return np.asarray(rows, float).T

        def daily_values(metric):
            values = []
            for bg, vis in conditions:
                values.append(animal_data.loc[
                    np.isclose(animal_data.backgroundNoiseLvl, bg)
                    & np.isclose(animal_data.targetVisibility, vis), metric
                ].dropna().to_numpy(float))
            return values

        def draw(axis, specifications, style, *, nominal_lines=False):
            """Draw one or more metrics with conditions on the x axis."""
            count = len(specifications)
            offsets = np.linspace(-.24, .24, count) if count > 1 else np.zeros(1)
            width = .72 / max(count, 1)
            for offset, (metric, label, color, line_style, nominal) in zip(
                offsets, specifications
            ):
                mean, ci = series(metric)
                if style == "pointrange":
                    # Overlay series at the exact condition coordinate so their
                    # points and connecting lines remain vertically aligned.
                    position = x
                    axis.errorbar(
                        position, mean, yerr=ci, fmt="o", ls=line_style,
                        color=color, capsize=3, label=label,
                    )
                elif style == "bar":
                    position = x + offset
                    axis.bar(
                        position, mean, width=width, yerr=ci, color=color,
                        alpha=.82, capsize=3, label=label,
                    )
                else:
                    position = x + offset
                    box = axis.boxplot(
                        daily_values(metric), positions=position, widths=width*.88,
                        patch_artist=True, manage_ticks=False, showfliers=False,
                        medianprops={"color": "black", "linewidth": 1.2},
                        whiskerprops={"color": color}, capprops={"color": color},
                    )
                    for patch in box["boxes"]:
                        patch.set_facecolor(color); patch.set_alpha(.55)
                    # Boxplot has no automatic legend artist.
                    axis.plot([], [], color=color, lw=7, alpha=.55, label=label)
                if nominal_lines and nominal is not None:
                    axis.axhline(nominal, color=color, ls=":", alpha=.5)

        draw(axes[0, 0], (
            ("predictive_rmse_deg", "SM3", "#0072B2", "-", None),
            ("null_rmse_deg", "train-fold mean", "#777777", "--", None),
        ), styles["rmse"])
        axes[0, 0].set_ylabel("Held-out 2D RMSE (deg)")
        axes[0, 0].legend(frameon=False)

        draw(axes[0, 1], (
            ("information_gain_bits_per_obs", "information gain",
             "#009E73", "-", None),
        ), styles["information_gain"])
        axes[0, 1].axhline(0, color="black", lw=.8)
        axes[0, 1].set_ylabel("Information gain (bits / observation)")

        draw(axes[1, 0], (
            ("predictive_r2", "predictive $R^2$", "#D55E00", "-", None),
        ), styles["r2"])
        axes[1, 0].axhline(0, color="black", lw=.8)
        axes[1, 0].set_ylabel("Held-out predictive $R^2$")

        draw(axes[1, 1], (
            ("coverage_50", "50%", "#56B4E9", "-", .50),
            ("coverage_80", "80%", "#0072B2", "-", .80),
            ("coverage_95", "95%", "#332288", "-", .95),
        ), styles["coverage"], nominal_lines=True)
        axes[1, 1].set_ylim(0, 1)
        axes[1, 1].set_ylabel("Observed ellipse coverage")
        axes[1, 1].legend(frameon=False, ncol=3)
        for axis in axes.ravel():
            axis.set_xticks(x, labels, rotation=35, ha="right")
            axis.grid(alpha=.2, axis="y")
        animal_label = {"kaki": "M1", "lychee": "M2"}.get(animal, animal)
        figure.suptitle(
            f"{animal_label} SM3 held-out goodness of fit "
            f"(animal-days are the aggregation units)"
        )
        _despine_axes(axes)
        figures[animal] = figure
        axes_out[animal] = axes
    return figures, axes_out, summary


def plot_sm3_predictive_goodness_of_fit_selected(
    result, *, plots=("rmse", "r2"), rmse_style="pointrange",
    information_gain_style="bar", r2_style="bar",
    coverage_style="pointrange", fig_width=7.0, fig_height=4.5,
    font_size=18.0,
):
    """Create one vector-ready figure containing selected GOF panels.

    Rows are monkeys and columns are requested metrics. Point-ranges and bars
    show equal-day means with 95% t confidence intervals; boxplots show daily
    distributions.
    """
    valid_plots = ("rmse", "information_gain", "r2", "coverage")
    plots = tuple(str(value).lower() for value in plots)
    unknown = set(plots).difference(valid_plots)
    if unknown or not plots:
        raise ValueError(
            f"plots must be a nonempty subset of {valid_plots}; got {plots}"
        )
    aliases = {"point": "pointrange", "points": "pointrange",
               "box": "boxplot", "bars": "bar"}
    style_by_plot = {
        "rmse": rmse_style, "information_gain": information_gain_style,
        "r2": r2_style, "coverage": coverage_style,
    }
    style_by_plot = {
        name: aliases.get(str(value).lower(), str(value).lower())
        for name, value in style_by_plot.items()
    }
    if any(value not in {"pointrange", "bar", "boxplot"}
           for value in style_by_plot.values()):
        raise ValueError("styles must be 'pointrange', 'bar', or 'boxplot'")

    data = result["by_day_condition"].copy()
    metric_names = (
        "predictive_rmse_deg", "null_rmse_deg",
        "information_gain_bits_per_obs", "predictive_r2",
        "coverage_50", "coverage_80", "coverage_95",
    )
    summary = _gof_across_day_summary(data, metric_names)
    animals = list(data.animal.drop_duplicates())
    figure, axes = plt.subplots(
        len(animals), len(plots),
        figsize=(float(fig_width), float(fig_height)),
        squeeze=False, constrained_layout=True,
    )
    specifications = {
        "rmse": (
            ("predictive_rmse_deg", "SM3", "#0072B2", "-", None),
            ("null_rmse_deg", "train-fold mean", "#777777", "--", None),
        ),
        "information_gain": (
            ("information_gain_bits_per_obs", "information gain",
             "#009E73", "-", None),
        ),
        "r2": (
            ("predictive_r2", "predictive $R^2$", "#D55E00", "-", None),
        ),
        "coverage": (
            ("coverage_50", "50%", "#56B4E9", "-", .50),
            ("coverage_80", "80%", "#0072B2", "-", .80),
            ("coverage_95", "95%", "#332288", "-", .95),
        ),
    }
    ylabels = {
        "rmse": "2D RMSE (deg)",
        "information_gain": "Information gain (bits / observation)",
        "r2": "Predictive $R^2$",
        "coverage": "Observed ellipse coverage",
    }
    titles = {
        "rmse": "Predictive error", "information_gain": "Information gain",
        "r2": "Predictive $R^2$", "coverage": "Spatial calibration",
    }

    for row, animal in enumerate(animals):
        animal_data = data.loc[data.animal.eq(animal)]
        selected = summary.loc[summary.animal.eq(animal)]
        conditions = sorted(
            set(zip(animal_data.backgroundNoiseLvl,
                    animal_data.targetVisibility)), key=_condition_key
        )
        labels = [f"{vis:g}" for _, vis in conditions]
        x = np.arange(len(conditions))

        def values(metric):
            mean_ci, raw = [], []
            for bg, vis in conditions:
                condition_mask = (
                    np.isclose(animal_data.backgroundNoiseLvl, bg)
                    & np.isclose(animal_data.targetVisibility, vis)
                )
                chosen = selected[
                    selected.metric.eq(metric)
                    & np.isclose(selected.backgroundNoiseLvl, bg)
                    & np.isclose(selected.targetVisibility, vis)
                ]
                mean_ci.append((np.nan, np.nan) if chosen.empty else
                               (chosen["mean"].iloc[0], chosen.ci95.iloc[0]))
                raw.append(animal_data.loc[condition_mask, metric]
                           .dropna().to_numpy(float))
            return np.asarray(mean_ci, float).T, raw

        for column, plot_name in enumerate(plots):
            axis = axes[row, column]
            specs = specifications[plot_name]
            style = style_by_plot[plot_name]
            offsets = (np.linspace(-.24, .24, len(specs))
                       if len(specs) > 1 else np.zeros(1))
            width = .72 / len(specs)
            for offset, (metric, label, color, line_style, nominal) in zip(
                offsets, specs
            ):
                (mean, ci), raw = values(metric)
                position = x if style == "pointrange" else x + offset
                if style == "pointrange":
                    axis.errorbar(position, mean, yerr=ci, fmt="o",
                                  ls=line_style, color=color, capsize=3,
                                  label=label)
                elif style == "bar":
                    axis.bar(position, mean, width=width, yerr=ci, color=color,
                             alpha=.82, capsize=3, label=label)
                else:
                    box = axis.boxplot(
                        raw, positions=position, widths=width*.88,
                        patch_artist=True, manage_ticks=False, showfliers=False,
                        medianprops={"color": "black", "linewidth": 1.2},
                        whiskerprops={"color": color},
                        capprops={"color": color},
                    )
                    for patch in box["boxes"]:
                        patch.set_facecolor(color)
                        patch.set_alpha(.55)
                    axis.plot([], [], color=color, lw=7, alpha=.55, label=label)
                if nominal is not None:
                    axis.axhline(nominal, color=color, ls=":", alpha=.5)
            if plot_name in {"information_gain", "r2"}:
                axis.axhline(0, color="black", lw=.8)
            if plot_name == "coverage":
                axis.set_ylim(0, 1)
            elif plot_name == "r2":
                axis.set_ylim(top=1)
            axis.set_xticks(
                x, labels, rotation=0, ha="center", fontsize=float(font_size)
            )
            if row < len(animals) - 1:
                axis.tick_params(axis="x", labelbottom=False)
            axis.tick_params(axis="y", labelsize=float(font_size))
            axis.grid(alpha=.2, axis="y")
            if len(specs) > 1:
                axis.legend(frameon=False, fontsize=float(font_size) * .72)
    figure.supxlabel("Target visibility", fontsize=float(font_size))
    _despine_axes(axes)
    return figure, axes, summary


_SM3_PARAMETER_LABELS = {
    "sensory_sd_typical_speed": "Sensory uncertainty (deg SD)",
    "switch_rate_per_s": "Switch rate (1/s)",
    "acquisition_rate_per_s": "Acquisition rate (1/s)",
    "loss_rate_per_s": "Loss rate (1/s)",
    "beta_velocity": "Velocity sensitivity",
    "sigma_motor": "Motor noise (deg SD)",
    "sensorimotor_latency_ms": "Sensorimotor latency (ms)",
}


def collect_sm3_parameter_summaries(gof_range):
    """Extract fold-averaged parameters from the fits selected for GOF."""
    pieces = []
    for item in gof_range["report"].itertuples(index=False):
        artifact = load_sm_fit(
            item.animal, item.date, model="sm3", fit_path=item.fit_path
        )
        table = _fold_parameter_table(artifact)
        parameters = [name for name in _SM3_PARAMETER_LABELS if name in table]
        keys = ["block", "backgroundNoiseLvl", "targetVisibility"]
        table = table.groupby(keys, as_index=False)[parameters].mean()
        table.insert(0, "date", str(item.date))
        table.insert(0, "animal", str(item.animal))
        pieces.append(table)
    if not pieces:
        raise ValueError("The GOF range contains no saved fit paths")
    return {
        "schema": "sm3-parameter-summary-range-v1",
        "parameters": pd.concat(pieces, ignore_index=True, sort=False),
        "date_from": gof_range.get("date_from"),
        "date_to": gof_range.get("date_to"),
    }


def _sm3_parameter_daily_table(result, by, parameters):
    table = result["parameters"].copy()
    by = str(by).lower()
    if by in {"visibility", "coherence", "vis"}:
        group = ["animal", "date", "targetVisibility"]
        x_name = "targetVisibility"
    elif by in {"block", "session"}:
        group = ["animal", "date", "block"]
        x_name = "block"
    else:
        raise ValueError("by must be 'visibility'/'coherence' or 'block'")
    missing = set(parameters).difference(table.columns)
    if missing:
        raise KeyError(f"Unavailable SM3 parameters: {sorted(missing)}")
    daily = table.groupby(group, as_index=False)[list(parameters)].mean()
    long = daily.melt(
        id_vars=group, value_vars=list(parameters),
        var_name="parameter", value_name="value",
    ).dropna(subset=["value"])
    records = []
    for keys, values in long.groupby(
        ["animal", x_name, "parameter"], observed=True, sort=False
    ):
        raw = values.value.to_numpy(float)
        n = len(raw); mean = float(np.mean(raw))
        sd = float(np.std(raw, ddof=1)) if n > 1 else np.nan
        se = sd / np.sqrt(n) if n > 1 else np.nan
        critical = float(student_t.ppf(.975, n - 1)) if n > 1 else np.nan
        records.append({
            "animal": keys[0], x_name: keys[1], "parameter": keys[2],
            "n_days": n, "mean": mean, "sd_across_days": sd, "se": se,
            "ci95": critical * se if n > 1 else np.nan,
        })
    return daily, long, pd.DataFrame(records), x_name


def plot_sm3_parameter_summaries(
    result, *, by="visibility", parameters=None, style="pointrange",
    combined=False, monkey_layout="separate", fig_width=None,
    fig_height=None, font_size=12, show_parameter_labels=False,
    show_x_label=False,
):
    """Summarize SM3 parameters by visibility or block across animal-days.

    ``monkey_layout='separate'`` retains separate monkey figures (or rows when
    ``combined=True``). ``monkey_layout='same'`` overlays monkeys in each panel.
    """
    if parameters is None:
        parameters = (
            "sensory_sd_typical_speed", "switch_rate_per_s",
            "acquisition_rate_per_s", "loss_rate_per_s",
        )
    parameters = tuple(parameters)
    style = {"point": "pointrange", "box": "boxplot", "bars": "bar"}.get(
        str(style).lower(), str(style).lower()
    )
    if style not in {"pointrange", "bar", "boxplot"}:
        raise ValueError("style must be 'pointrange', 'bar', or 'boxplot'")
    daily, long, summary, x_name = _sm3_parameter_daily_table(
        result, by, parameters
    )
    animals = list(daily.animal.drop_duplicates())
    monkey_layout = str(monkey_layout).strip().lower()
    if monkey_layout not in {"separate", "same"}:
        raise ValueError("monkey_layout must be 'separate' or 'same'")
    if monkey_layout == "same":
        ncols = min(2, len(parameters))
        nrows = int(np.ceil(len(parameters) / ncols))
        figure, axes = plt.subplots(
            nrows, ncols, squeeze=False,
            figsize=(fig_width or 4.5*ncols, fig_height or 3.8*nrows),
            constrained_layout=True,
        )
        target_axes = axes.ravel()
        x_values = sorted(
            daily[x_name].dropna().unique(),
            reverse=x_name == "targetVisibility",
        )
        x = np.arange(len(x_values), dtype=float)
        colors = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")
        width = min(.7 / max(len(animals), 1), .32)
        for parameter_index, parameter in enumerate(parameters):
            axis = target_axes[parameter_index]
            for animal_index, animal in enumerate(animals):
                selected = summary.loc[
                    summary.animal.eq(animal)
                    & summary.parameter.eq(parameter)
                ]
                animal_long = long.loc[
                    long.animal.eq(animal) & long.parameter.eq(parameter)
                ]
                means, cis, raw = [], [], []
                for value in x_values:
                    row = selected.loc[np.isclose(
                        selected[x_name].astype(float), float(value)
                    )]
                    means.append(np.nan if row.empty else row["mean"].iloc[0])
                    cis.append(np.nan if row.empty else row.ci95.iloc[0])
                    raw.append(animal_long.loc[np.isclose(
                        animal_long[x_name].astype(float), float(value)
                    ), "value"].to_numpy(float))
                color = colors[animal_index % len(colors)]
                label = {"kaki": "M1", "lychee": "M2"}.get(animal, animal)
                if style == "pointrange":
                    # Small horizontal dodge keeps coincident monkey estimates
                    # and confidence intervals visible without changing the
                    # category represented by the centered tick.
                    offset = (animal_index - (len(animals)-1)/2) * .12
                    axis.errorbar(
                        x + offset, means, yerr=cis, fmt="o-", capsize=3,
                        color=color, label=label,
                    )
                elif style == "bar":
                    offset = (animal_index - (len(animals)-1)/2) * width
                    axis.bar(
                        x + offset, means, width=width, yerr=cis, capsize=3,
                        color=color, alpha=.82, label=label,
                    )
                else:
                    offset = (animal_index - (len(animals)-1)/2) * width
                    box = axis.boxplot(
                        raw, positions=x + offset, widths=width*.85,
                        showfliers=False, patch_artist=True, manage_ticks=False,
                    )
                    for patch in box["boxes"]:
                        patch.set_facecolor(color); patch.set_alpha(.5)
                    axis.plot([], [], color=color, lw=7, alpha=.5, label=label)
            labels = [
                f"{value:g}" if x_name == "targetVisibility" else str(int(value))
                for value in x_values
            ]
            axis.set_xticks(x, labels, rotation=0, fontsize=font_size)
            if parameter_index + ncols < len(parameters):
                axis.tick_params(axis="x", labelbottom=False)
            axis.tick_params(axis="y", labelsize=font_size)
            axis.set_ylabel(
                _SM3_PARAMETER_LABELS.get(parameter, parameter)
                if show_parameter_labels else "",
                fontsize=font_size,
            )
            axis.grid(alpha=.2, axis="y")
            if parameter_index == 0:
                axis.legend(frameon=False, fontsize=font_size*.8)
        for axis in target_axes[len(parameters):]:
            axis.set_visible(False)
        # Apply shared-label and single-legend styling only after all artists
        # have been added; errorbar can otherwise trigger a later axis refresh.
        for parameter_index, axis in enumerate(target_axes[:len(parameters)]):
            axis.set_xlabel("")
            axis.tick_params(
                axis="x",
                labelbottom=(parameter_index + ncols >= len(parameters)),
            )
            if parameter_index > 0 and axis.get_legend() is not None:
                axis.get_legend().remove()
        if show_x_label:
            figure.supxlabel(
                "Target visibility" if x_name == "targetVisibility" else "Block",
                fontsize=font_size,
            )
        _despine_axes(target_axes)
        return {"combined": figure}, {"combined": axes}, summary, daily
    if combined:
        figure, axes = plt.subplots(
            len(animals), len(parameters), squeeze=False,
            figsize=(fig_width or 3.8*len(parameters),
                     fig_height or 3.3*len(animals)),
            constrained_layout=True,
        )
        figures = {"combined": figure}; axes_out = {"combined": axes}
    else:
        figures, axes_out = {}, {}
        for animal in animals:
            ncols = min(2, len(parameters)); nrows = int(np.ceil(len(parameters)/ncols))
            figure, axes = plt.subplots(
                nrows, ncols, squeeze=False,
                figsize=(fig_width or 4.5*ncols, fig_height or 3.8*nrows),
                constrained_layout=True,
            )
            figures[animal] = figure; axes_out[animal] = axes

    for animal_index, animal in enumerate(animals):
        target_axes = (axes_out["combined"][animal_index]
                       if combined else axes_out[animal].ravel())
        animal_daily = daily.loc[daily.animal.eq(animal)]
        animal_long = long.loc[long.animal.eq(animal)]
        animal_summary = summary.loc[summary.animal.eq(animal)]
        x_values = sorted(animal_daily[x_name].dropna().unique(), reverse=x_name=="targetVisibility")
        x = np.arange(len(x_values))
        for parameter_index, parameter in enumerate(parameters):
            axis = target_axes[parameter_index]
            selected = animal_summary.loc[animal_summary.parameter.eq(parameter)]
            means, cis, raw = [], [], []
            for value in x_values:
                row = selected.loc[np.isclose(selected[x_name].astype(float), float(value))]
                means.append(np.nan if row.empty else row["mean"].iloc[0])
                cis.append(np.nan if row.empty else row.ci95.iloc[0])
                raw.append(animal_long.loc[
                    animal_long.parameter.eq(parameter)
                    & np.isclose(animal_long[x_name].astype(float), float(value)),
                    "value",
                ].to_numpy(float))
            if style == "pointrange":
                axis.errorbar(x, means, yerr=cis, fmt="o-", capsize=3,
                              color="#0072B2")
            elif style == "bar":
                axis.bar(x, means, yerr=cis, capsize=3, color="#0072B2", alpha=.82)
            else:
                axis.boxplot(raw, positions=x, widths=.55, showfliers=False,
                             patch_artist=True,
                             boxprops={"facecolor": "#0072B2", "alpha": .5})
            labels = [f"{value:g}" if x_name=="targetVisibility" else str(int(value))
                      for value in x_values]
            axis.set_xticks(x, labels, rotation=0, fontsize=font_size)
            if not combined and parameter_index + ncols < len(parameters):
                axis.tick_params(axis="x", labelbottom=False)
            axis.tick_params(axis="y", labelsize=font_size)
            axis.set_ylabel(
                _SM3_PARAMETER_LABELS.get(parameter, parameter)
                if show_parameter_labels else "",
                fontsize=font_size,
            )
            if combined and animal_index > 0:
                axis.set_ylabel("")
            axis.grid(alpha=.2, axis="y")
        if not combined:
            for axis in target_axes[len(parameters):]: axis.set_visible(False)
            if show_x_label:
                figures[animal].supxlabel(
                    "Target visibility" if x_name=="targetVisibility" else "Block",
                    fontsize=font_size,
                )
        _despine_axes(target_axes)
    if combined:
        if show_x_label:
            figures["combined"].supxlabel(
                "Target visibility" if x_name=="targetVisibility" else "Block",
                fontsize=font_size,
            )
    return figures, axes_out, summary, daily

