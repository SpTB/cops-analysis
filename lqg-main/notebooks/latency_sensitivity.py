"""Sensory-latency sensitivity analysis for dynamic gain models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import attract_lm
import gain_recovery


def make_latency_specifications(
    offsets_ms=(-25, 0, 25, 50), spreads_ms=(0, 25, 50, 75, 100),
):
    """Return four point-latency and eight centered-spread specifications."""
    offsets_ms = tuple(float(value) for value in offsets_ms)
    spreads_ms = tuple(float(value) for value in spreads_ms)
    if 0.0 not in offsets_ms or 0.0 not in spreads_ms:
        raise ValueError("offsets_ms and spreads_ms must both contain zero")
    if any(value < 0 for value in spreads_ms):
        raise ValueError("spreads_ms must be nonnegative")
    rows = []
    for offset in offsets_ms:
        label = f"point_{offset:+g}ms".replace("+", "p").replace("-", "m")
        rows.append({
            "specification": label, "family": "offset",
            "latency_offset_ms": offset, "latency_spread_ms": 0.0,
            "spread_weighting": "point",
            "label": f"point {offset:+g} ms",
        })
    for spread in spreads_ms:
        if spread == 0:
            continue
        for weighting in ("uniform", "gaussian"):
            rows.append({
                "specification": f"spread_{spread:g}ms_{weighting}",
                "family": "spread", "latency_offset_ms": 0.0,
                "latency_spread_ms": spread,
                "spread_weighting": weighting,
                "label": f"{spread:g} ms {weighting}",
            })
    specifications = pd.DataFrame(rows)
    if len(specifications) != len(offsets_ms) + 2 * (len(spreads_ms) - 1):
        raise RuntimeError("Latency specification construction was inconsistent")
    return specifications


def prepare_latency_sensitivity_events(
    data_root, prediction_root, animal, date_from, date_to=None, *,
    specifications=None, model="sm3", modeling_output_root=None,
    save_modeling_exports=True, include_pre_trials=True,
    background_noise_gt=0.0, transition_types=("maintain",),
    session=None, trial_from=None, trial_to=None, fail_fast=False,
    detection_options=None,
):
    """Load each day once and redetect events for every latency specification."""
    import batch_sm

    specifications = (
        make_latency_specifications() if specifications is None
        else pd.DataFrame(specifications).copy()
    )
    required = {
        "specification", "latency_offset_ms", "latency_spread_ms",
        "spread_weighting",
    }
    missing = required.difference(specifications.columns)
    if missing:
        raise ValueError(
            "Latency specifications lack columns: " + ", ".join(sorted(missing))
        )
    aliases = {"ka": "kaki", "kaki": "kaki", "ly": "lychee", "lychee": "lychee"}
    animal_key = str(animal).strip().lower()
    if animal_key not in aliases:
        raise ValueError("animal must be ka/kaki or ly/lychee")
    animal_name = aliases[animal_key]
    date_from, date_to = attract_lm._resolve_attractor_date_range(
        date_from, date_to
    )
    jobs = batch_sm.discover_sm_days(
        data_root, animals=(animal_name,), date_from=date_from, date_to=date_to
    )
    if jobs.empty:
        raise ValueError("No experimental days were found")
    if session is not None and len(jobs) != 1:
        raise ValueError(
            "session selects one chronological block from one day; use a "
            "single-day date range"
        )
    if trial_from is not None and int(trial_from) < 1:
        raise ValueError("trial_from must be at least 1")
    if trial_to is not None and int(trial_to) < 1:
        raise ValueError("trial_to must be at least 1")
    if (
        trial_from is not None and trial_to is not None
        and int(trial_from) > int(trial_to)
    ):
        raise ValueError("trial_from cannot exceed trial_to")
    event_tables = {name: [] for name in specifications["specification"]}
    report_rows = []
    allowed = set(transition_types) if transition_types is not None else None
    base_options = dict(detection_options or {})
    for day_index, job in jobs.iterrows():
        date = str(job.date)
        print(f"[latency {day_index + 1}/{len(jobs)}] {animal_name} {date}")
        try:
            prediction_file = attract_lm.find_attractor_predictions(
                prediction_root, animal_name, date, model=model
            )
            if session is None:
                prepared_blocks = attract_lm.prepare_attractor_day(
                    data_root, animal_name, date, prediction_file,
                    save_modeling_exports=save_modeling_exports,
                    modeling_output_root=modeling_output_root,
                    include_pre_trials=include_pre_trials,
                    background_noise_gt=background_noise_gt,
                )["blocks"]
            else:
                session_number = int(session)
                ex_path = attract_lm.sessionio.select_session_file(
                    data_root, animal_name, date, session_number
                )
                prepared_blocks = [attract_lm.prepare_attractor_data(
                    ex_path, prediction_file, block=session_number,
                    save_modeling_export=save_modeling_exports,
                    modeling_output_root=modeling_output_root,
                    include_pre_trials=include_pre_trials,
                    background_noise_gt=background_noise_gt,
                )]
        except Exception as error:
            for spec in specifications.itertuples(index=False):
                report_rows.append({
                    "animal": animal_name, "date": date,
                    "specification": spec.specification, "status": "failed_load",
                    "n_saccades": 0,
                    "error": f"{type(error).__name__}: {error}",
                })
            if fail_fast:
                raise
            continue
        for spec in specifications.itertuples(index=False):
            try:
                options = dict(base_options)
                options.update({
                    "sensorimotor_latency_ms": "fitted",
                    "sensorimotor_latency_offset_ms": spec.latency_offset_ms,
                    "sensorimotor_latency_spread_ms": spec.latency_spread_ms,
                    "sensorimotor_latency_spread_weighting": (
                        "uniform" if spec.spread_weighting == "point"
                        else spec.spread_weighting
                    ),
                })
                events = pd.concat([
                    attract_lm.detect_attractor_saccades(block, **options)
                    for block in prepared_blocks
                ], ignore_index=True)
                events["animal"] = animal_name
                events["date"] = date
                if allowed is not None:
                    events = events.loc[
                        events["transition_type"].isin(allowed)
                    ].copy()
                if trial_from is not None:
                    events = events.loc[events["trial"] >= int(trial_from)].copy()
                if trial_to is not None:
                    events = events.loc[events["trial"] <= int(trial_to)].copy()
                if events.empty:
                    raise ValueError("No events passed the requested filters")
                events["day_id"] = f"{animal_name}_{date}"
                events["latency_specification"] = spec.specification
                event_tables[spec.specification].append(events)
                report_rows.append({
                    "animal": animal_name, "date": date,
                    "specification": spec.specification, "status": "loaded",
                    "n_saccades": int(len(events)), "error": "",
                })
            except Exception as error:
                report_rows.append({
                    "animal": animal_name, "date": date,
                    "specification": spec.specification, "status": "failed",
                    "n_saccades": 0,
                    "error": f"{type(error).__name__}: {error}",
                })
                if fail_fast:
                    raise
    events_by_specification = {}
    for specification, tables in event_tables.items():
        if not tables:
            raise ValueError(f"No usable events for {specification}")
        events = pd.concat(tables, ignore_index=True)
        events["range_event_id"] = np.arange(1, len(events) + 1)
        events_by_specification[specification] = events
    return {
        "schema": "dynamic-latency-sensitivity-events-v1",
        "animal": animal_name, "specifications": specifications,
        "events": events_by_specification,
        "report": pd.DataFrame(report_rows),
    }


def _aggregate_unit_parameters(units):
    rows = []
    for parameter, group in units.groupby("parameter", sort=False):
        rows.append({
            "parameter": parameter,
            "estimate": float(np.average(
                group["estimate"], weights=group["n_saccades"]
            )),
            "n_units": int(group["unit_id"].nunique()),
            "n_saccades": int(group["n_saccades"].sum()),
            "convergence_rate": float(group["converged"].mean()),
            "boundary_rate": float(group["at_boundary"].mean()),
        })
    aggregate = pd.DataFrame(rows)
    # Stage 2 averages the fitted log-gain coefficient. Report gain on its
    # natural scale from that same aggregate, rather than averaging raw gains
    # separately (which would describe a subtly different model).
    log_gain = aggregate.loc[
        aggregate["parameter"].eq("log_gain"), "estimate"
    ]
    if len(log_gain) == 1 and aggregate["parameter"].eq("gain").any():
        aggregate.loc[
            aggregate["parameter"].eq("gain"), "estimate"
        ] = np.exp(float(log_gain.iloc[0]))
    return aggregate


def fit_latency_sensitivity_models(
    prepared, *, model_name="linear_gain_coherence", stage_one_unit="day",
    weighting="saccade", gain_bounds=(0.1, 2.5),
    min_saccades_per_unit=100, min_trials_per_unit=10,
    baseline_specification="spread_100ms_uniform", n_jobs=1, verbose=10,
):
    """Fit one two-stage parameter model for each latency specification."""
    if prepared.get("schema") != "dynamic-latency-sensitivity-events-v1":
        raise ValueError("Expected prepared latency-sensitivity events")
    specifications = prepared["specifications"].copy()
    if baseline_specification not in set(specifications["specification"]):
        raise KeyError(f"Unknown baseline specification {baseline_specification!r}")
    jobs = list(specifications["specification"])

    def fit_one(specification):
        events = prepared["events"][specification]
        units, excluded, template = gain_recovery._fit_stage_one_units(
            events, model_name=model_name, stage_one_unit=stage_one_unit,
            weighting=weighting, gain_bounds=gain_bounds,
            min_saccades=min_saccades_per_unit,
            min_trials=min_trials_per_unit,
        )
        aggregate = _aggregate_unit_parameters(units)
        lookup = aggregate.set_index("parameter")["estimate"].to_dict()
        overrides = {
            parameter: lookup[parameter]
            for parameter in template["parameters"]["parameter"]
        }
        fitted = gain_recovery._copy_fit_with_overrides(template, overrides)
        native_weights = gain_recovery.mean_attractor_weights(
            events, fitted, model_name=model_name, weighting=weighting
        )
        return specification, fitted, units, aggregate, excluded, native_weights

    workers = min(int(n_jobs), len(jobs)) if int(n_jobs) > 0 else int(n_jobs)
    outputs = (
        [fit_one(specification) for specification in jobs]
        if workers == 1 else Parallel(
            n_jobs=workers, prefer="threads", verbose=int(verbose)
        )(delayed(fit_one)(specification) for specification in jobs)
    )
    baseline_events = prepared["events"][baseline_specification]
    fits = {}
    parameter_parts = []
    unit_parts = []
    weight_rows = []
    excluded_parts = []
    metadata = specifications.set_index("specification")
    for specification, fitted, units, aggregate, excluded, native in outputs:
        fits[specification] = fitted
        common = metadata.loc[specification].to_dict()
        common["specification"] = specification
        aggregate = aggregate.assign(**common)
        units = units.assign(**common)
        parameter_parts.append(aggregate)
        unit_parts.append(units)
        if not excluded.empty:
            excluded_parts.append(excluded.assign(**common))
        common_weights = gain_recovery.mean_attractor_weights(
            baseline_events, fitted, model_name=model_name,
            weighting=weighting,
        )
        for attractor in fitted["active_attractors"]:
            weight_rows.append({
                **common, "attractor": attractor,
                "native_weight": float(native[attractor]),
                "common_design_weight": float(common_weights[attractor]),
            })
    parameters = pd.concat(parameter_parts, ignore_index=True)
    baseline_parameters = parameters.loc[
        parameters["specification"].eq(baseline_specification),
        ["parameter", "estimate"],
    ].set_index("parameter")["estimate"]
    parameters["baseline_estimate"] = parameters["parameter"].map(
        baseline_parameters
    )
    parameters["difference_from_baseline"] = (
        parameters["estimate"] - parameters["baseline_estimate"]
    )
    weights = pd.DataFrame(weight_rows)
    baseline_weights = weights.loc[
        weights["specification"].eq(baseline_specification),
        ["attractor", "native_weight"],
    ].set_index("attractor")["native_weight"]
    weights["baseline_weight"] = weights["attractor"].map(baseline_weights)
    weights["native_difference_from_baseline"] = (
        weights["native_weight"] - weights["baseline_weight"]
    )
    weights["common_difference_from_baseline"] = (
        weights["common_design_weight"] - weights["baseline_weight"]
    )
    return {
        "schema": "dynamic-latency-sensitivity-fit-v1",
        "animal": prepared["animal"], "fits": fits,
        "parameters": parameters,
        "unit_parameters": pd.concat(unit_parts, ignore_index=True),
        "weights": weights, "specifications": specifications,
        "excluded_units": (
            pd.concat(excluded_parts, ignore_index=True)
            if excluded_parts else pd.DataFrame()
        ),
        "config": {
            "model_name": model_name, "stage_one_unit": stage_one_unit,
            "weighting": weighting, "gain_bounds": tuple(gain_bounds),
            "baseline_specification": baseline_specification,
            "common_geometry_specification": baseline_specification,
            "min_saccades_per_unit": int(min_saccades_per_unit),
            "min_trials_per_unit": int(min_trials_per_unit),
        },
    }


def set_common_geometry_baseline(
    fitted, prepared, baseline_specification,
):
    """Re-evaluate every fitted model on one common event geometry.

    This changes no fitted coefficient and therefore requires no refitting.
    The returned result has an updated common-design column and baseline
    metadata; native weights are preserved exactly.
    """
    if fitted.get("schema") != "dynamic-latency-sensitivity-fit-v1":
        raise ValueError("Expected a fitted latency-sensitivity result")
    if prepared.get("schema") != "dynamic-latency-sensitivity-events-v1":
        raise ValueError("Expected prepared latency-sensitivity events")
    if fitted.get("animal") != prepared.get("animal"):
        raise ValueError("Fitted and prepared results belong to different animals")
    baseline_specification = str(baseline_specification)
    if baseline_specification not in prepared["events"]:
        raise KeyError(
            f"Unknown common-geometry baseline {baseline_specification!r}"
        )
    baseline_events = prepared["events"][baseline_specification]
    weighting = fitted.get("config", {}).get("weighting", "saccade")
    model_name = fitted.get("config", {}).get(
        "model_name", "linear_gain_coherence"
    )
    weights = fitted["weights"].copy()
    for specification, model_fit in fitted["fits"].items():
        common = gain_recovery.mean_attractor_weights(
            baseline_events, model_fit, model_name=model_name,
            weighting=weighting,
        )
        selected = weights["specification"].eq(specification)
        weights.loc[selected, "common_design_weight"] = (
            weights.loc[selected, "attractor"].map(common)
        )
    baseline_weights = weights.loc[
        weights["specification"].eq(baseline_specification),
        ["attractor", "native_weight"],
    ].set_index("attractor")["native_weight"]
    weights["baseline_weight"] = weights["attractor"].map(baseline_weights)
    weights["native_difference_from_baseline"] = (
        weights["native_weight"] - weights["baseline_weight"]
    )
    weights["common_difference_from_baseline"] = (
        weights["common_design_weight"] - weights["baseline_weight"]
    )
    updated = dict(fitted)
    updated["weights"] = weights
    updated["config"] = dict(fitted.get("config", {}))
    updated["config"]["baseline_specification"] = baseline_specification
    updated["config"]["common_geometry_specification"] = (
        baseline_specification
    )
    return updated


def compare_latency_fit_quality(
    fitted, prepared, *,
    specifications=("spread_25ms_uniform", "spread_25ms_gaussian"),
    confidence=0.95, n_bootstrap=10000, random_state=2026,
):
    """Compare existing latency fits on paired native-geometry saccades.

    Stage-one unit coefficients are reconstructed without refitting. Scores
    are in-sample fit diagnostics because the sensitivity fit does not retain
    fold-specific held-out models. The candidates have matched complexity and
    are evaluated on the intersection of detected saccades.
    """
    if fitted.get("schema") != "dynamic-latency-sensitivity-fit-v1":
        raise ValueError("Expected a fitted latency-sensitivity result")
    if prepared.get("schema") != "dynamic-latency-sensitivity-events-v1":
        raise ValueError("Expected prepared latency-sensitivity events")
    specifications = tuple(specifications)
    if len(specifications) != 2 or len(set(specifications)) != 2:
        raise ValueError("specifications must contain exactly two unique names")
    missing = set(specifications).difference(fitted["fits"])
    if missing:
        raise KeyError(f"Unknown latency specifications: {sorted(missing)}")
    if not 0 < float(confidence) < 1:
        raise ValueError("confidence must be between zero and one")
    if int(n_bootstrap) < 1:
        raise ValueError("n_bootstrap must be positive")

    events_by_specification = {
        name: prepared["events"][name].copy() for name in specifications
    }
    key_columns = [
        column for column in ("day_id", "block", "trial", "start_index")
        if all(column in frame for frame in events_by_specification.values())
    ]
    if len(key_columns) < 4:
        raise ValueError(
            "Paired latency comparison requires day_id, block, trial, and "
            "start_index event identifiers"
        )
    common_keys = None
    for frame in events_by_specification.values():
        keys = set(map(tuple, frame[key_columns].to_numpy()))
        common_keys = keys if common_keys is None else common_keys & keys
    if not common_keys:
        raise ValueError("The requested specifications share no detected events")
    common_index = pd.MultiIndex.from_tuples(
        sorted(common_keys), names=key_columns
    )
    for name, frame in events_by_specification.items():
        index = pd.MultiIndex.from_frame(frame[key_columns])
        events_by_specification[name] = frame.loc[
            index.isin(common_index)
        ].reset_index(drop=True)

    unit_kind = fitted.get("config", {}).get("stage_one_unit", "day")
    weighting = fitted.get("config", {}).get("weighting", "saccade")
    model_name = fitted.get("config", {}).get(
        "model_name", "linear_gain_coherence"
    )
    rows = []
    for specification in specifications:
        template = fitted["fits"][specification]
        parameter_names = template["parameters"]["parameter"].tolist()
        unit_parameters = fitted["unit_parameters"].loc[
            lambda frame: frame["specification"].eq(specification)
        ]
        events = events_by_specification[specification]
        labels = events["day_id"].astype(str)
        if unit_kind == "block":
            labels += "|block=" + events["block"].astype(str)
        for unit_id, parameters in unit_parameters.groupby("unit_id", sort=False):
            frame = events.loc[labels.eq(str(unit_id))].reset_index(drop=True)
            if frame.empty:
                continue
            lookup = parameters.set_index("parameter")["estimate"]
            if not set(parameter_names).issubset(lookup.index):
                continue
            unit_fit = gain_recovery._copy_fit_with_overrides(
                template, lookup.reindex(parameter_names).to_dict()
            )
            squared, _, sample_weight = (
                attract_lm._predict_dynamic_linear_gain(
                    frame, unit_fit, weighting
                )
            )
            sigma2 = max(
                float(np.average(squared, weights=sample_weight) / 2.0),
                1e-12,
            )
            nll = np.log(2.0 * np.pi * sigma2) + squared / (2.0 * sigma2)
            rows.append({
                "specification": specification, "unit_id": str(unit_id),
                "n_saccades": int(len(frame)),
                "rmse_2d_deg": float(np.sqrt(np.average(
                    squared, weights=sample_weight
                ))),
                "nll_per_saccade": float(np.average(
                    nll, weights=sample_weight
                )),
                "sigma_deg": float(np.sqrt(sigma2)),
            })
    unit_scores = pd.DataFrame(rows)
    paired_nll = unit_scores.pivot(
        index="unit_id", columns="specification", values="nll_per_saccade"
    ).dropna(subset=list(specifications))
    paired_rmse = unit_scores.pivot(
        index="unit_id", columns="specification", values="rmse_2d_deg"
    ).reindex(paired_nll.index)
    if len(paired_nll) < 2:
        raise ValueError("Fit-quality comparison requires at least two paired units")
    counts = unit_scores.drop_duplicates("unit_id").set_index(
        "unit_id"
    )["n_saccades"].reindex(paired_nll.index).to_numpy(float)
    first, second = specifications
    difference = (paired_nll[first] - paired_nll[second]).to_numpy(float)
    estimate = float(np.average(difference, weights=counts))
    rng = np.random.default_rng(random_state)
    sampled = rng.integers(0, len(difference), size=(int(n_bootstrap), len(difference)))
    draws = np.sum(
        difference[sampled] * counts[sampled], axis=1
    ) / np.sum(counts[sampled], axis=1)
    alpha = 1.0 - float(confidence)
    lower, upper = np.quantile(draws, [alpha / 2.0, 1.0 - alpha / 2.0])
    summary_rows = []
    for specification in specifications:
        selected = unit_scores.loc[
            unit_scores["specification"].eq(specification)
            & unit_scores["unit_id"].isin(paired_nll.index)
        ]
        summary_rows.append({
            "specification": specification,
            "n_units": int(len(selected)),
            "n_saccades": int(selected["n_saccades"].sum()),
            "weighted_nll_per_saccade": float(np.average(
                selected["nll_per_saccade"], weights=selected["n_saccades"]
            )),
            "weighted_rmse_2d_deg": float(np.sqrt(np.average(
                selected["rmse_2d_deg"] ** 2,
                weights=selected["n_saccades"],
            ))),
        })
    preferred = (
        first if upper < 0 else second if lower > 0 else "inconclusive"
    )
    contrast = pd.DataFrame([{
        "contrast": f"{first} minus {second}",
        "delta_nll_per_saccade": estimate,
        "ci_lower": float(lower), "ci_upper": float(upper),
        "confidence": float(confidence),
        "n_paired_units": int(len(paired_nll)),
        "preferred_specification": preferred,
    }])
    return {
        "schema": "dynamic-latency-fit-quality-v1",
        "summary": pd.DataFrame(summary_rows).sort_values(
            "weighted_nll_per_saccade"
        ).reset_index(drop=True),
        "contrast": contrast, "unit_scores": unit_scores,
        "paired_nll": paired_nll.reset_index(),
        "paired_rmse": paired_rmse.reset_index(),
        "config": {
            "specifications": specifications, "score": "training NLL",
            "paired_events": True, "confidence": float(confidence),
            "n_bootstrap": int(n_bootstrap), "random_state": int(random_state),
        },
    }


def plot_latency_fit_quality_comparison(comparison):
    """Plot paired unit NLL and RMSE for two latency specifications."""
    import matplotlib.pyplot as plt

    if comparison.get("schema") != "dynamic-latency-fit-quality-v1":
        raise ValueError("Expected a latency fit-quality comparison")
    specifications = tuple(comparison["config"]["specifications"])
    labels = [name.replace("spread_25ms_", "") for name in specifications]
    figure, axes = plt.subplots(
        1, 2, figsize=(9.5, 4.2), constrained_layout=True
    )
    for axis, key, ylabel in (
        (axes[0], "paired_nll", "Training NLL per saccade"),
        (axes[1], "paired_rmse", "Training RMSE (deg)"),
    ):
        paired = comparison[key].set_index("unit_id")
        values = paired.loc[:, list(specifications)].to_numpy(float)
        for row in values:
            axis.plot((0, 1), row, color="#BBBBBB", lw=1, alpha=0.65)
        axis.plot(
            (0, 1), np.nanmean(values, axis=0), "o-",
            color="#0072B2", lw=2.2, ms=8,
        )
        axis.set_xticks((0, 1), labels)
        axis.set_ylabel(ylabel)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.grid(axis="y", alpha=0.2)
    axes[0].set_title("Paired stage-one fit")
    axes[1].set_title("Endpoint error")
    return figure, axes


def plot_latency_sensitivity_weights(
    fitted, *, weight_type="native", attractors=("reward", "center"),
):
    """Plot offset and spread sensitivity of mean attractor weights."""
    import matplotlib.pyplot as plt

    value_column = {
        "native": "native_weight", "common": "common_design_weight",
    }.get(weight_type)
    if value_column is None:
        raise ValueError("weight_type must be 'native' or 'common'")
    data = fitted["weights"]
    figure, axes = plt.subplots(
        len(attractors), 2, figsize=(10.5, 3.8 * len(attractors)),
        constrained_layout=True, squeeze=False,
    )
    colors = {"uniform": "#0072B2", "gaussian": "#D55E00"}
    for row, attractor in enumerate(attractors):
        selected = data.loc[data["attractor"].eq(attractor)]
        offset = selected.loc[selected["family"].eq("offset")].sort_values(
            "latency_offset_ms"
        )
        axes[row, 0].plot(
            offset["latency_offset_ms"], offset[value_column], "o-",
            color="#7B3294", lw=2,
        )
        point_zero = offset.loc[offset["latency_offset_ms"].eq(0)]
        spread = selected.loc[selected["family"].eq("spread")]
        for weighting in ("uniform", "gaussian"):
            group = spread.loc[
                spread["spread_weighting"].eq(weighting)
            ].sort_values("latency_spread_ms")
            x = np.r_[0.0, group["latency_spread_ms"].to_numpy(float)]
            y = np.r_[point_zero[value_column].iloc[0],
                      group[value_column].to_numpy(float)]
            axes[row, 1].plot(
                x, y, "o-", color=colors[weighting], lw=2,
                label=weighting,
            )
        axes[row, 0].set(
            xlabel="Latency offset from fitted value (ms)",
            ylabel="Mean attractor weight", title=f"{attractor}: point latency",
        )
        axes[row, 1].set(
            xlabel="Latency spread ± ms", ylabel="Mean attractor weight",
            title=f"{attractor}: temporal averaging",
        )
    axes[0, 1].legend(frameon=False)
    for axis in axes.ravel():
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.grid(axis="y", alpha=0.2)
    return figure, axes


def plot_latency_sensitivity_parameters(fitted, *, parameters=None):
    """Plot aggregate and unit parameter estimates across all 12 models."""
    import matplotlib.pyplot as plt

    if parameters is None:
        parameters = (
            "beta_linear_per_deg_tracked", "beta_linear_per_deg_other",
            "beta_linear_per_deg_reward", "beta_linear_per_deg_center",
            "gamma_coherence_sd_other", "gamma_coherence_sd_reward",
            "gamma_coherence_sd_center", "gain",
        )
    parameters = tuple(parameters)
    aggregate = fitted["parameters"]
    units = fitted["unit_parameters"]
    order = list(fitted["specifications"]["specification"])
    labels = fitted["specifications"].set_index("specification")["label"]
    n_columns = 3
    n_rows = int(np.ceil(len(parameters) / n_columns))
    figure, axes = plt.subplots(
        n_rows, n_columns, figsize=(5.2 * n_columns, 4.0 * n_rows),
        constrained_layout=True, squeeze=False,
    )
    axes = axes.ravel()
    for axis, parameter in zip(axes, parameters):
        selected = aggregate.loc[
            aggregate["parameter"].eq(parameter)
        ].set_index("specification").reindex(order)
        unit_selected = units.loc[units["parameter"].eq(parameter)]
        for x, specification in enumerate(order):
            values = unit_selected.loc[
                unit_selected["specification"].eq(specification), "estimate"
            ]
            axis.scatter(
                np.repeat(x, len(values)), values, s=14,
                color="#AAAAAA", alpha=0.45,
            )
        axis.plot(
            np.arange(len(order)), selected["estimate"], "o-",
            color="#0072B2", lw=1.8,
        )
        axis.axhline(
            selected.loc[fitted["config"]["baseline_specification"], "estimate"],
            color="black", ls="--", lw=1,
        )
        axis.set_xticks(
            np.arange(len(order)), labels.reindex(order), rotation=55, ha="right"
        )
        axis.set_title(parameter)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.grid(axis="y", alpha=0.2)
    for axis in axes[len(parameters):]:
        axis.set_visible(False)
    return figure, axes[:len(parameters)]
