"""Batch fitting for day-level two- and three-state sensory-motor HMMs."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from time import perf_counter
import traceback

import pandas as pd

import sessionio
import sm_day
import sm3_day
import no_background
from cops_animals import expand_animals


def _date_value(value):
    if value is None or str(value).strip() == "":
        return None
    normalized = sessionio.normalize_date(value)[:10]
    return datetime.strptime(normalized, "%Y.%m.%d").date()


def discover_sm_days(data_root, animals=("kaki", "lychee"),
                     date_from=None, date_to=None,
                     source_folder="experimental"):
    """Find raw session days within inclusive, optionally open date bounds.

    A valid range with no matching dates returns an empty discovery table.
    In particular, an inactive dataset must not abort discovery of another
    dataset just because its newest date precedes an open-ended request.
    """
    root = Path(data_root).expanduser()
    animals = expand_animals(animals)
    lower, upper = _date_value(date_from), _date_value(date_to)
    if lower is not None and upper is not None and lower > upper:
        raise ValueError("date_from must be earlier than or equal to date_to")

    candidates = []
    for animal in animals:
        animal_dir = root / animal
        if not animal_dir.is_dir():
            continue
        for date_dir in animal_dir.iterdir():
            if not date_dir.is_dir():
                continue
            try:
                date_value = _date_value(date_dir.name)
            except ValueError:
                continue
            try:
                files = sessionio.list_session_files(
                    root, animal, date_dir.name, source_folder=source_folder
                )
            except (FileNotFoundError, ValueError):
                continue
            candidates.append({
                "animal": animal,
                "date": date_dir.name[:10],
                "date_value": date_value,
                "n_session_files": len(files),
            })
    if not candidates:
        raise FileNotFoundError(
            f"No CoPs session days were found beneath {root} for {animals}"
        )

    selected = [row for row in candidates
                if (lower is None or lower <= row["date_value"])
                and (upper is None or row["date_value"] <= upper)]
    selected.sort(key=lambda row: (row["date_value"], row["animal"]))
    output = pd.DataFrame(selected)
    if output.empty:
        return pd.DataFrame(columns=["animal", "date", "n_session_files"])
    return output.drop(columns="date_value").reset_index(drop=True)


def _stem(animal, date, model):
    suffix = "targetidsens" if model == "SM" else "targetidsens3_distance_gated"
    return f"{animal}_{date}_{suffix}_random_effect_cv"


def _saved_paths(save_root, animal, date, model):
    root = Path(save_root).expanduser().resolve()
    stem = _stem(animal, date, model)
    # Both models must use the selected paired version. In particular an SM
    # inclusion-policy refit may create v02; SM3 must not initialize from the
    # old canonical SM file simply because its original filename still exists.
    pairs = [(root/"fits"/(p.name[:-len("_predictions.csv")]+".joblib"), p)
             for p in (root/"preds").glob(stem+"*_predictions.csv")]
    pairs = [pair for pair in pairs if pair[0].is_file()]
    if pairs:
        return max(pairs, key=lambda pair: (pair[1].stat().st_mtime, pair[1].name))
    return root / "fits" / f"{stem}.joblib", root / "preds" / f"{stem}_predictions.csv"


def _day_inclusion_signature(day):
    """Retained source/block/condition/trial membership, not policy labels.

    Changing the fraction denominator does not require refitting if the data
    actually retained are unchanged. Ignore drive mappings and analysis-block
    renumbering; retain physical file and internal reward-block identities.
    Missing legacy provenance is not proof of compatibility.
    """
    if not isinstance(day, dict) or not day.get("blocks"):
        return None
    signature = []
    try:
        for block in day["blocks"]:
            raw_paths = block.get("raw_paths") or (block["raw_path"],)
            sources = tuple(sorted(
                str(path).replace("\\", "/").rsplit("/", 1)[-1]
                for path in raw_paths
            ))
            internal = tuple(int(value) for value in block["internal_blocks"])
            data = block["data"]
            trials, background, visibility = (
                data["trial_idx"], data["background"], data["visibility"]
            )
            if not (len(trials) == len(background) == len(visibility)):
                return None
            members = tuple(sorted(
                (int(trial), float(bg), float(vis))
                for trial, bg, vis in zip(trials, background, visibility)
            ))
            signature.append((sources, internal, members))
    except (KeyError, TypeError, ValueError):
        return None
    return tuple(sorted(signature))


def _same_day_inclusion(current, saved):
    current_signature = _day_inclusion_signature(current)
    return current_signature is not None and current_signature == _day_inclusion_signature(saved)


def _require_day_blocks(day, config):
    print("Block inclusion audit:")
    print(day["block_table"].to_string(index=False))
    if len(day["blocks"]) < int(config["min_blocks"]):
        raise ValueError(
            f"Only {len(day['blocks'])} eligible block(s); "
            f"min_blocks={config['min_blocks']}"
        )


def _prepare_day(data_root, modeling_data_root, animal, date, config):
    return sm_day.prepare_sm_day(
        data_root, animal, date,
        min_per_condition_trials=config["min_per_condition_trials"],
        include_one_target_trials=False,
        include_pre_trials=config["include_pre_trials"],
        background_noise_gt=config["background_noise_gt"],
        min_block_trials=config["min_block_trials"],
        min_usable_block_fraction=config["min_usable_block_fraction"],
        pooled_condition_support=config.get("pooled_condition_support", False),
        source_folder=config["source_folder"],
        split_internal_blocks=config["split_internal_blocks"],
        merge_short_blocks=config["merge_short_blocks"],
        n_folds=config["n_folds"],
        modeling_output_root=modeling_data_root,
        save_exports=config["save_exports"],
        force_export=config["force_export"],
    )


def _prepare_no_background_day(
    data_root, modeling_data_root, animal, date, config,
):
    return sm_day.prepare_sm_day(
        data_root, animal, date,
        # Eligibility is assessed after pooling across the day.  Keeping every
        # physical block here ensures that sparse no-background trials are not
        # discarded before the isolated day-level CV split.
        min_per_condition_trials=1,
        include_one_target_trials=False,
        include_pre_trials=config["include_pre_trials"],
        background_noise_gt=None,
        background_values=(config["no_background_value"],),
        # These fits pool state dynamics across the day and do not estimate
        # background-model block effects, so a block-length threshold is not
        # needed here.
        min_block_trials=0,
        min_usable_block_fraction=0.0,
        source_folder=config["source_folder"],
        split_internal_blocks=config["split_internal_blocks"],
        merge_short_blocks=False,
        n_folds=1,
        modeling_output_root=modeling_data_root,
        save_exports=config["save_exports"],
        force_export=config["force_export"],
    )


def _fit_no_background_sm(
    data_root, modeling_data_root, animal, date, two_stage, config,
):
    if not config["include_no_background"]:
        return None
    try:
        day = _prepare_no_background_day(
            data_root, modeling_data_root, animal, date, config
        )
        result = no_background.fit_sm(
            day, two_stage["calibration"], n_folds=config["n_folds"],
            maxiter=config["maxiter"],
            block_cycles=config["independent_block_cycles"],
            n_jobs=config["block_n_jobs"],
        )
        print("Fitted isolated two-target no-background transition model.")
        return result
    except ValueError as exc:
        print(f"No-background SM unavailable: {exc}")
        return {
            "schema": "isolated-no-background-unavailable-v1",
            "animal": animal, "date": date, "error": str(exc),
        }


def _fit_no_background_sm3(sm_result, config, *, exclusion_radius,
                           transition_width, near_target_floor,
                           integration_step):
    if not config["include_no_background"] or sm_result is None:
        return None
    if not sm_result.get("condition_results"):
        return {
            "schema": "isolated-no-background-sm3-unavailable-v1",
            "animal": sm_result.get("animal"), "date": sm_result.get("date"),
            "error": sm_result.get("error", "No no-background SM fit"),
        }
    result = no_background.fit_sm3(
        sm_result, exclusion_radius=exclusion_radius,
        transition_width=transition_width,
        near_target_floor=near_target_floor,
        integration_step=integration_step,
        maxiter=config["maxiter"],
        block_cycles=config["independent_block_cycles"],
        n_jobs=config["block_n_jobs"],
    )
    print("Fitted isolated two-target no-background SM3 transition model.")
    return result


def _fit_two_state_initialization(day, config):
    calibration = sm_day.fit_sm_day_one_target_calibration(
        day,
        maxiter=config["calibration_maxiter"],
        sensorimotor_latency_bounds_ms=config["latency_bounds_ms"],
    )
    return sm_day.fit_sm_day_two_stage(
        day,
        n_folds=config["n_folds"],
        n_jobs=config["block_n_jobs"],
        maxiter=config["maxiter"],
        block_cycles=config["independent_block_cycles"],
        fit_p_switch=True,
        calibration=calibration,
        fit_independent=config["fit_independent"],
    )


def _base_config(**overrides):
    config = {
        "min_per_condition_trials": 10,
        "min_block_trials": 80,
        "min_usable_block_fraction": 0.0,
        "pooled_condition_support": False,
        "source_folder": "experimental",
        "split_internal_blocks": False,
        "merge_short_blocks": True,
        "min_blocks": 2,
        "include_pre_trials": True,
        "background_noise_gt": 0.0,
        "n_folds": 5,
        "save_exports": True,
        "force_export": False,
        "calibration_maxiter": 120,
        "latency_bounds_ms": (60.0, 200.0),
        "maxiter": 80,
        "independent_block_cycles": 4,
        "joint_block_cycles": 25,
        "joint_block_tol": 1e-3,
        "block_n_jobs": 1,
        "cv_n_jobs": -1,
        "hard_threshold": 0.9,
        "fit_independent": True,
        "include_no_background": True,
        "no_background_value": -1.0,
        "export_learning_history": None,
    }
    config.update(overrides)
    if config["export_learning_history"] is None:
        config["export_learning_history"] = config["source_folder"] == "rewSwitches"
    if config["split_internal_blocks"]:
        # Reward-switch blocks are deliberately variable/short. These are
        # task defaults, not forced overrides of an explicit analysis choice.
        for name, value in (
            ("min_block_trials", 0), ("min_usable_block_fraction", 0.50),
            ("min_per_condition_trials", 5),
            ("pooled_condition_support", True),
        ):
            if name not in overrides:
                config[name] = value
    if config["pooled_condition_support"]:
        if "min_per_condition_trials" not in overrides:
            config["min_per_condition_trials"] = 1
        config["independent_comparison_requested"] = bool(config["fit_independent"])
        config["fit_independent"] = False
    return config


def _result_row(model, animal, date, status, started, **values):
    row = {
        "model": model, "animal": animal, "date": date, "status": status,
        "elapsed_min": (perf_counter() - started) / 60.0,
        "n_blocks": values.pop("n_blocks", None),
        "fit_path": values.pop("fit_path", None),
        "predictions_path": values.pop("predictions_path", None),
        "error": values.pop("error", ""),
    }
    row.update(values)
    return row


def _handle_failure(rows, model, animal, date, started, exc, fail_fast):
    message = f"{type(exc).__name__}: {exc}"
    print(f"[{model}] {animal} {date}: FAILED - {message}")
    rows.append(_result_row(
        model, animal, date, "failed", started, error=message,
        traceback=traceback.format_exc(),
    ))
    if fail_fast:
        raise exc


def _ensure_sm3_learning_history(predictions_path, config):
    """Sidecar inference only; never change block inclusion or saved CV rows."""
    if not config.get("export_learning_history", False):
        return {"learning_history_status": "disabled"}
    from sm3_exports import load_learning_history_predictions
    table, provenance = load_learning_history_predictions(predictions_path)
    return {"learning_history_status": "reused" if provenance["reused"] else "created",
            "learning_history_rows": len(table),
            "learning_history_predictions_path": provenance["predictions_path"],
            "learning_history_manifest_path": provenance["manifest_path"],
            "learning_history_fingerprint": provenance["fingerprint"]}


def fit_sm_batch(data_root, modeling_data_root, save_root, *,
                 animals=("kaki", "lychee"), date_from=None, date_to=None,
                 skip_existing=True, fail_fast=False,
                 retain_initializations=False, **fit_options):
    """Fit and save matched-CV two-state random-effects models by day."""
    config = _base_config(**fit_options)
    days = discover_sm_days(
        data_root, animals, date_from, date_to,
        source_folder=config["source_folder"],
    )
    rows, initializations = [], {}
    print(f"SM batch: {len(days)} animal-days selected")
    for job_no, job in days.iterrows():
        animal, date = job.animal, job.date
        started = perf_counter()
        fit_path, pred_path = _saved_paths(save_root, animal, date, "SM")
        print(f"\n[SM {job_no + 1}/{len(days)}] {animal} {date}")
        try:
            day = None
            if config["split_internal_blocks"]:
                day = _prepare_day(data_root, modeling_data_root, animal, date, config)
                _require_day_blocks(day, config)
            can_reuse = False
            if skip_existing and fit_path.exists() and pred_path.exists():
                artifact = sm_day.load_sm_day_fit(fit_path)
                can_reuse = day is None or _same_day_inclusion(
                    day, artifact["two_stage"].get("day_data")
                )
                if not can_reuse:
                    print("Retained reward-switch trials changed; saving a new SM version.")
            if can_reuse:
                n_blocks = len(artifact["two_stage"]["block_results"])
                no_bg = artifact.get("no_background")
                status = "skipped-existing"
                if config["include_no_background"] and no_bg is None:
                    no_bg = _fit_no_background_sm(
                        data_root, modeling_data_root, animal, date,
                        artifact["two_stage"], config,
                    )
                    no_background.augment_saved_artifact(
                        fit_path, pred_path, no_bg, model="SM",
                        hard_threshold=config["hard_threshold"],
                    )
                    status = "augmented-no-background"
                if retain_initializations:
                    initializations[(animal, date)] = artifact["two_stage"]
                rows.append(_result_row(
                    "SM", animal, date, status, started,
                    n_blocks=n_blocks,
                    fit_path=str(fit_path), predictions_path=str(pred_path),
                    no_background_status=(
                        "fitted" if no_bg and no_bg.get("condition_results")
                        else "unavailable"
                    ),
                ))
                print("Existing background fit and predictions reused.")
                continue
            if day is None:
                day = _prepare_day(data_root, modeling_data_root, animal, date, config)
                _require_day_blocks(day, config)
            two_stage = _fit_two_state_initialization(day, config)
            random_cv = sm_day.fit_sm_day_random_effect_cv(
                two_stage,
                block_cycles=config["joint_block_cycles"],
                block_tol=config["joint_block_tol"],
                maxiter=config["maxiter"],
                n_jobs=config["cv_n_jobs"],
                compare_independent=config["fit_independent"],
            )
            no_bg = _fit_no_background_sm(
                data_root, modeling_data_root, animal, date, two_stage, config
            )
            saved = sm_day.save_sm_day_random_effect_cv(
                two_stage, random_cv, save_root,
                hard_threshold=config["hard_threshold"], overwrite=False,
                no_background_result=no_bg,
            )
            if retain_initializations:
                initializations[(animal, date)] = two_stage
            rows.append(_result_row(
                "SM", animal, date, "saved", started,
                n_blocks=len(day["blocks"]), fit_path=str(saved["fit"]),
                predictions_path=str(saved["predictions"]),
                no_background_status=(
                    "fitted" if no_bg and no_bg.get("condition_results")
                    else "unavailable"
                ),
            ))
        except Exception as exc:
            _handle_failure(rows, "SM", animal, date, started, exc, fail_fast)
    return {
        "model": "SM", "days": days, "summary": pd.DataFrame(rows),
        "two_stage_initializations": initializations, "config": config,
    }


def fit_sm3_batch(data_root, modeling_data_root, save_root, *,
                  animals=("kaki", "lychee"), date_from=None, date_to=None,
                  two_stage_initializations=None, sm_save_root=None,
                  skip_existing=True, fail_fast=False,
                  retain_initializations=False,
                  exclusion_radius=4.0, transition_width=0.5,
                  near_target_floor=0.01, integration_step=0.2,
                  **fit_options):
    """Fit and save distance-gated three-state random-effects models by day."""
    config = _base_config(**fit_options)
    days = discover_sm_days(
        data_root, animals, date_from, date_to,
        source_folder=config["source_folder"],
    )
    initializations = {} if two_stage_initializations is None else two_stage_initializations
    sm_root = Path(save_root if sm_save_root is None else sm_save_root)
    rows = []
    print(f"SM3 batch: {len(days)} animal-days selected")
    for job_no, job in days.iterrows():
        animal, date = job.animal, job.date
        started = perf_counter()
        fit_path, pred_path = _saved_paths(save_root, animal, date, "SM3")
        print(f"\n[SM3 {job_no + 1}/{len(days)}] {animal} {date}")
        try:
            day = None
            if config["split_internal_blocks"]:
                day = _prepare_day(data_root, modeling_data_root, animal, date, config)
                _require_day_blocks(day, config)
            can_reuse = False
            if skip_existing and fit_path.exists() and pred_path.exists():
                artifact = sm3_day.load_sm3_day_fit(fit_path)
                can_reuse = day is None or _same_day_inclusion(
                    day, artifact["independent"].get("day_data")
                )
                if not can_reuse:
                    print("Retained reward-switch trials changed; saving a new SM3 version.")
            if can_reuse:
                no_bg = artifact.get("no_background")
                status = "skipped-existing"
                if config["include_no_background"] and no_bg is None:
                    from sm3_exports import inherit_saved_controls
                    recovered = inherit_saved_controls(artifact, Path(save_root)/"fits")
                    no_bg = recovered.get("no_background")
                    sm_result = None
                    sm_fit_path, _ = _saved_paths(
                        sm_root, animal, date, "SM"
                    )
                    if sm_fit_path.exists():
                        sm_artifact = sm_day.load_sm_day_fit(sm_fit_path)
                        if day is None or _same_day_inclusion(
                            day, sm_artifact["two_stage"].get("day_data")
                        ):
                            sm_result = sm_artifact.get("no_background")
                    if sm_result is None and no_bg is None:
                        sm_result = _fit_no_background_sm(
                            data_root, modeling_data_root, animal, date,
                            artifact["independent"]["two_stage"], config,
                        )
                    if no_bg is None:
                        no_bg = _fit_no_background_sm3(
                            sm_result, config, exclusion_radius=exclusion_radius,
                            transition_width=transition_width,
                            near_target_floor=near_target_floor,
                            integration_step=integration_step,
                        )
                    no_background.augment_saved_artifact(
                        fit_path, pred_path, no_bg, model="SM3",
                        hard_threshold=config["hard_threshold"],
                        provenance=recovered.get("no_background_provenance"),
                    )
                    status = "augmented-no-background"
                learning_history = _ensure_sm3_learning_history(pred_path, config)
                rows.append(_result_row(
                    "SM3", animal, date, status, started,
                    fit_path=str(fit_path), predictions_path=str(pred_path),
                    no_background_status=(
                        "fitted" if no_bg and no_bg.get("condition_results")
                        else "unavailable"
                    ),
                    **learning_history,
                ))
                print("Existing background fit and predictions reused.")
                continue
            key = (animal, date)
            two_stage = initializations.get(key)
            if (two_stage is not None and day is not None
                    and not _same_day_inclusion(day, two_stage.get("day_data"))):
                print("Ignoring provided SM initialization with different retained trials.")
                two_stage = None
            if two_stage is None:
                sm_fit_path, sm_pred_path = _saved_paths(sm_root, animal, date, "SM")
                if sm_fit_path.exists():
                    saved_two_stage = sm_day.load_sm_day_fit(sm_fit_path)["two_stage"]
                    if day is None or _same_day_inclusion(day, saved_two_stage.get("day_data")):
                        print(f"Loading SM initialization from {sm_fit_path.name}")
                        two_stage = saved_two_stage
                    else:
                        print("Saved SM initialization has different retained trials; rebuilding it.")
                if two_stage is None:
                    print("No SM artifact found; fitting the required two-state initialization.")
                    if day is None:
                        day = _prepare_day(
                            data_root, modeling_data_root, animal, date, config
                        )
                        _require_day_blocks(day, config)
                    two_stage = _fit_two_state_initialization(day, config)
                if retain_initializations:
                    initializations[key] = two_stage
            independent = sm3_day.fit_sm3_day_independent(
                two_stage,
                exclusion_radius=exclusion_radius,
                transition_width=transition_width,
                near_target_floor=near_target_floor,
                integration_step=integration_step,
                initial_tracking_probability=0.99,
                maxiter=config["maxiter"],
                block_cycles=config["independent_block_cycles"],
                n_jobs=config["block_n_jobs"],
                fit_independent=config["fit_independent"],
            )
            random_cv = sm3_day.fit_sm3_day_random_effect_cv(
                independent,
                block_cycles=config["joint_block_cycles"],
                block_tol=config["joint_block_tol"],
                maxiter=config["maxiter"],
                n_jobs=config["cv_n_jobs"],
                compare_independent=config["fit_independent"],
            )
            sm_no_bg = None
            sm_fit_path, _ = _saved_paths(sm_root, animal, date, "SM")
            if sm_fit_path.exists():
                sm_artifact = sm_day.load_sm_day_fit(sm_fit_path)
                if day is None or _same_day_inclusion(
                    day, sm_artifact["two_stage"].get("day_data")
                ):
                    sm_no_bg = sm_artifact.get("no_background")
            if sm_no_bg is None:
                sm_no_bg = _fit_no_background_sm(
                    data_root, modeling_data_root, animal, date,
                    two_stage, config,
                )
            no_bg = _fit_no_background_sm3(
                sm_no_bg, config, exclusion_radius=exclusion_radius,
                transition_width=transition_width,
                near_target_floor=near_target_floor,
                integration_step=integration_step,
            )
            saved = sm3_day.save_sm3_day_random_effect_cv(
                independent, random_cv, save_root,
                hard_threshold=config["hard_threshold"], overwrite=False,
                no_background_result=no_bg,
            )
            learning_history = _ensure_sm3_learning_history(saved["predictions"], config)
            rows.append(_result_row(
                "SM3", animal, date, "saved", started,
                n_blocks=len(two_stage["block_results"]),
                fit_path=str(saved["fit"]),
                predictions_path=str(saved["predictions"]),
                no_background_status=(
                    "fitted" if no_bg and no_bg.get("condition_results")
                    else "unavailable"
                ),
                **learning_history,
            ))
        except Exception as exc:
            _handle_failure(rows, "SM3", animal, date, started, exc, fail_fast)
    return {
        "model": "SM3", "days": days, "summary": pd.DataFrame(rows),
        "two_stage_initializations": initializations, "config": config,
    }

