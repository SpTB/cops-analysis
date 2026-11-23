"""Task-aware empirical VL2 inputs, with one learner history per raw file.

This module only loads existing SM3 predictions. It never fits SM3 or value
models. Experimental files and rewSwitches files have separate prediction
roots and namespaced physical-session IDs. Reward-switch blocks are used to
join the saved states, then recombined into the original physical session so
the learner does not restart when the reward center changes.

Filtered SM3 states supply reward-evidence predictors; smoothed pairwise
posteriors supply retrospective transition outcomes by default. "Filtered"
does not guarantee strictly causal raw-gaze preprocessing in older exports.
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path, PureWindowsPath
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import sessionio
from cops_animals import expand_animals
from cops_artifacts import load_joblib_portable


DATASETS = {"exp1": "experimental", "rewSwitches": "rewSwitches"}


def _modules():
    multi = importlib.import_module("vallearn_multi")
    return SimpleNamespace(multi=multi, vallearn=multi.vallearn,
                           rewlearn=multi.rewlearn, sessionio=multi.sessionio)


def _path(value):
    raw = str(value)
    if os.name != "nt" and re.match(r"^[A-Za-z]:[\\/]", raw):
        raw = f"/mnt/{raw[0].lower()}/"+raw[3:].replace("\\", "/")
    return Path(raw).expanduser()


def _datasets(value):
    if value is None or str(value).strip().lower() in {"both", "all"}:
        return tuple(DATASETS)
    key = str(value).strip().lower()
    aliases = {"exp1": "exp1", "experimental": "exp1", "rewswitches": "rewSwitches"}
    if key not in aliases:
        raise ValueError("dataset must be 'exp1', 'rewSwitches', 'both', or None")
    return (aliases[key],)


def _prediction_root(output_root, dataset, overrides):
    value = overrides.get(dataset) if overrides is not None else None
    root = _path(value) if value is not None else output_root/dataset/"hmm"/"tidSM3"/"preds"
    return root/"preds" if (root/"preds").is_dir() else root


def _basename(value):
    return PureWindowsPath(str(value).replace("/", "\\")).name.lower()


def _failure_record(error, dataset, animal):
    """Keep failure provenance unambiguous after task/animal aggregation."""
    record = {**error, "dataset": dataset, "animal": animal,
              "source_folder": DATASETS[dataset]}
    source_id = error.get("session_id")
    if source_id is not None:
        record["source_session_id"] = source_id
        match = re.fullmatch(r"(\d{4}\.\d{2}\.\d{2})_b(\d+)", str(source_id))
        if match:
            record.setdefault("date", match.group(1))
            record.setdefault("session", int(match.group(2)))
        else:
            record["session_id"] = f"{dataset}_{animal}_{source_id}"
    if record.get("date") is not None and record.get("session") is not None:
        record["session_id"] = f"{dataset}_{animal}_{record['date']}_s{int(record['session']):02d}"
    return record


def _internal_prediction_mapping(predictions_path):
    """Read exact SM3 block identifiers and actual retained-block eligibility.

    The physical table describes all raw blocks, including excluded ones.
    Eligibility comes from the blocks actually used by the background fit,
    not from the separately fitted no-background control predictions.
    """
    path = Path(predictions_path)
    stem = path.stem.removesuffix("_predictions")
    fit_path = path.parent.parent/"fits"/(stem+".joblib")
    if not fit_path.is_file():
        raise FileNotFoundError(f"Reward-switch SM3 block provenance needs the paired fit: {fit_path}")
    artifact = load_joblib_portable(fit_path)
    day = artifact.get("independent", {}).get("day_data", {})
    physical = day.get("physical_block_table")
    if physical is None:
        raise ValueError("Saved rewSwitches SM3 fit has no physical_block_table; cannot guess block linkage")
    physical = pd.DataFrame(physical)
    required = {"block", "source_file_block", "internal_block", "raw_path"}
    if not required.issubset(physical):
        raise ValueError("Saved rewSwitches SM3 provenance lacks original file/internal block identifiers")
    if "blocks" not in day:
        raise ValueError("Saved rewSwitches SM3 provenance lacks retained-block eligibility")
    retained = {
        int(source)
        for block in day["blocks"]
        for source in block.get("source_blocks", (block["block"],))
    }
    mapping = {}
    for row in physical.itertuples(index=False):
        ids = np.asarray([row.block, row.source_file_block, row.internal_block], float)
        if np.any(~np.isfinite(ids)) or np.any(ids < 1) or np.any(ids != np.floor(ids)):
            raise ValueError("Invalid SM3 physical-file/internal-block identifiers")
        analysis, physical_file, internal = ids.astype(int)
        key = (int(physical_file), int(internal))
        if key in mapping:
            raise ValueError("Ambiguous SM3 physical-file/internal-block mapping")
        mapping[key] = {"prediction_block": int(analysis), "raw_path": str(row.raw_path),
                        "fit_path": str(fit_path), "included": int(analysis) in retained}
    return mapping


def _filter_trials(table, first, last):
    """Preserve history; score only the requested trials in retained SM3 blocks."""
    table = table.copy()
    mask = np.ones(len(table), dtype=bool)
    if first is not None:
        mask &= table.trial.to_numpy() >= first
    if last is not None:
        mask &= table.trial.to_numpy() <= last
    if "sm3_block_included" in table:
        mask &= table.sm3_block_included.fillna(False).to_numpy(bool)
    if "sm3_history_only" in table:
        mask &= ~table.sm3_history_only.fillna(False).to_numpy(bool)
    table["vl_score_mask"] = mask
    return table.reset_index(drop=True)


def merge_internal_sessions(parts, *, physical_session, trial_from=None, trial_to=None):
    """Restore global trial IDs and concatenate a physical file's whole history.

    Calling a learner separately for each input part would reset its prior at
    every reward jump. Instead this function returns ONE standard session.
    Per-step/per-trial reward-center columns and absolute clocks are untouched.
    """
    if not parts:
        raise ValueError("Cannot merge an empty set of internal reward blocks")
    paths = {str(item["path"]) for item in parts}
    if len(paths) != 1:
        raise ValueError("Internal histories from different physical raw files must never be merged")
    estimate_pairs = {(item["predictor_state_estimate"], item["outcome_state_estimate"]) for item in parts}
    if len(estimate_pairs) != 1:
        raise ValueError("Inconsistent SM3 predictor/outcome state estimates")
    output = dict(parts[0])
    for name in ("trials", "events", "steps"):
        tables = []
        for item in parts:
            table = item[name].copy()
            if "source_trial" not in table:
                if table.empty:
                    table["source_trial"] = pd.Series(dtype=int)
                else:
                    raise KeyError("Internal-block loading must preserve source_trial before restoring global trial IDs")
            table["trial"] = pd.to_numeric(table["source_trial"], errors="raise").astype(int)
            table["sm3_prediction_block"] = int(item["prediction_block"])
            table["prediction_block"] = int(item["prediction_block"])
            table["prediction_trial"] = table["trial"].to_numpy(copy=True)
            table["source_file_session"] = int(physical_session)
            tables.append(table)
        merged = pd.concat(tables, ignore_index=True, sort=False)
        merged = _filter_trials(merged, trial_from, trial_to)
        sort = [key for key in ("trial", "step_onset_abs", "reward_time_abs", "step", "event") if key in merged]
        if sort:
            merged = merged.sort_values(sort, kind="stable").reset_index(drop=True)
        keys = (["trial", "step"] if name == "steps" else ["trial"] if name == "trials"
                else ["trial", "event"] if "event" in merged else ["trial", "reward_time_abs"])
        if not merged.empty and merged.duplicated(keys).any():
            raise ValueError(f"Duplicate original {name} rows while combining reward-switch blocks")
        output[name] = merged
    if output["steps"].empty:
        raise ValueError("No reward-switch target steps were loaded")
    if "reward_event_count_in_step" in output["steps"]:
        if int(output["steps"].reward_event_count_in_step.sum()) != len(output["events"]):
            raise ValueError("Merged step reward counts do not equal the retained reward releases")
    output.update(session=int(physical_session), raw_session=int(physical_session),
                  internal_block=None, prediction_block=None,
                  internal_blocks=tuple(sorted(int(item["internal_block"]) for item in parts)),
                  prediction_blocks=tuple(int(item["prediction_block"]) for item in parts),
                  belief_reset_unit="physical_source_file",
                  selection={"trial_from": trial_from, "trial_to": trial_to,
                             "trial_indexing": "original whole-file trial number",
                             "history_preserved": True})
    summary = dict(output["summary"])
    available = output["steps"].get("hmm_probability_available", pd.Series(False, index=output["steps"].index))
    summary.update(n_selected_trials=int(output["steps"].trial.nunique()),
                   n_selected_steps=len(output["steps"]),
                   n_selected_reward_events=len(output["events"]),
                   n_hmm_probability_steps=int(available.fillna(False).sum()),
                   n_history_only_steps=int(output["steps"].get("sm3_history_only", pd.Series(False, index=output["steps"].index)).fillna(False).sum()))
    output["summary"] = summary
    return output


def _score_selection(item, first, last):
    """Mark scores without removing preceding learning/reward history."""
    result = dict(item)
    for name in ("trials", "events", "steps"):
        result[name] = _filter_trials(item[name], first, last)
    scored = result["steps"].loc[result["steps"].vl_score_mask]
    if scored.empty:
        raise ValueError("No target steps fall within the requested ORIGINAL trial scoring range and retained SM3 blocks")
    result["selection"] = {"trial_from": first, "trial_to": last,
                           "trial_indexing": "original whole-file trial number",
                           "history_preserved": True, "score_mask_column": "vl_score_mask"}
    summary = dict(item["summary"])
    summary.update(n_scored_trials=int(scored.trial.nunique()), n_scored_steps=len(scored),
                   n_scored_reward_events=int(result["events"].vl_score_mask.sum()))
    result["summary"] = summary
    return result


def _load_reward_switches(modules, data_root, prediction_root, animal, start, stop,
                          sessions, trial_from, trial_to, common, skip_load_errors):
    """Select physical sessions, use internal blocks only for existing CV joins."""
    dates = modules.multi._available_dates(data_root, animal, start, stop,
                                            source_folder="rewSwitches")
    if not dates:
        raise FileNotFoundError("No rewSwitches dates were found in the requested range")
    loaded, failures = [], []
    for date in dates:
        files = modules.sessionio.list_session_files(data_root, animal, date,
                                                       source_folder="rewSwitches")
        selected = modules.multi._sessions_for_date(sessions, date, len(files))
        if not selected:
            continue
        try:
            predictions = modules.vallearn.find_state_predictions(prediction_root, animal, date, model=common["model_type"])
            mapping = _internal_prediction_mapping(predictions)
        except Exception as exc:
            if not skip_load_errors:
                raise
            failures.append({"date": date, "stage": "resolve_existing_sm3_date",
                             "error": f"{type(exc).__name__}: {exc}"})
            continue
        for number in selected:
            try:
                reward = modules.rewlearn.load_reward_session(
                    data_root, animal, date, number, source_folder="rewSwitches",
                    force_gaze_export=common["force_gaze_export"])
                if "joint_block" not in reward["steps"]:
                    raise KeyError("Raw reward steps need joint_block metadata for existing rewSwitches state joins")
                values = pd.to_numeric(reward["steps"].joint_block, errors="coerce").to_numpy(float)
                if np.any(~np.isfinite(values)) or np.any(values < 1) or np.any(values != np.floor(values)):
                    raise ValueError("Raw reward-switch steps have missing/invalid joint_block values")
                parts = []
                for internal in sorted(np.unique(values).astype(int)):
                    linked = mapping.get((int(number), int(internal)))
                    if linked is None:
                        raise FileNotFoundError(f"No existing SM3 mapping for physical file {number}, internal block {internal}")
                    if _basename(reward["path"]) != _basename(linked["raw_path"]):
                        raise ValueError("rewSwitches SM3 provenance refers to a different original physical file")
                    current = modules.vallearn.load_value_session(
                        data_root, prediction_root, animal, date, date, session=number,
                        trial_from=None, trial_to=None, source_folder="rewSwitches",
                        internal_block=int(internal), prediction_block=linked["prediction_block"],
                        reward_session=reward, **common)
                    # A rejected reward block must not re-enter the VL2
                    # likelihood through its isolated no-background controls.
                    # Keep its history: a later retained block may depend on it.
                    for name in ("trials", "events", "steps"):
                        current[name] = current[name].copy()
                        current[name]["sm3_block_included"] = bool(linked["included"])
                    parts.append(current)
                merged = merge_internal_sessions(parts, physical_session=number,
                                                  trial_from=trial_from, trial_to=trial_to)
                loaded.append(merged)
                print(f"Loaded rewSwitches {date} source {number}: {len(parts)} internal blocks, ONE continuous learner history", flush=True)
            except Exception as exc:
                if not skip_load_errors:
                    raise
                failures.append({"date": date, "session": int(number),
                                 "stage": "load_physical_reward_switch_session",
                                 "error": f"{type(exc).__name__}: {exc}"})
    return loaded, failures


def load_value_sessions(data_root, output_root, animal, date_from, date_to=None, *,
                        dataset="exp1", sessions=None, trial_from=None, trial_to=None,
                        prediction_roots=None, model_type="sm3",
                        predictor_state_estimate="filtered", outcome_state_estimate="smoothed",
                        force_gaze_export=False, skip_load_errors=False, minimum_sessions=1):
    """Load exp1, rewSwitches, or both, with physical-file learning resets.

    ``output_root`` is the common .../cops_project/output directory. Prediction
    roots default to output/<dataset>/hmm/tidSM3/preds; optional overrides are a
    dictionary keyed by dataset. ``sessions=None`` selects all chronological
    PHYSICAL files, a list selects the same files each date, and the existing
    date-keyed dictionary convention is also accepted. Date aliases use the
    shared sessionio parser. Trial bounds refer to original whole-file IDs.
    ``date_to=None``, an empty string, or whitespace means latest available
    raw-session date across the selected tasks, re-resolved on every load.

    No internal block is a separate learner/CV session. Unavailable source
    files can be excluded explicitly with skip_load_errors=True and remain in
    failures; an unjoinable internal block excludes its WHOLE physical file,
    never silently drops part of the learning history. Trial ranges mark
    vl_score_mask for the likelihood; all prior history is retained, and the
    learner always starts at physical-file start. animal='both' combines two
    separately loaded animals with unambiguous physical-session identities.
    """
    from vlfitting_runtime import validate_data_root
    validate_data_root(_path(data_root), animal=animal)
    modules = _modules()
    animals = expand_animals(animal)
    if len(animals) > 1:
        components, errors = [], []
        for name in animals:
            overrides = prediction_roots.get(name, prediction_roots) if isinstance(prediction_roots, dict) else prediction_roots
            try:
                components.append(load_value_sessions(
                    data_root, output_root, name, date_from, date_to, dataset=dataset,
                    sessions=sessions, trial_from=trial_from, trial_to=trial_to,
                    prediction_roots=overrides, model_type=model_type,
                    predictor_state_estimate=predictor_state_estimate, outcome_state_estimate=outcome_state_estimate,
                    force_gaze_export=force_gaze_export, skip_load_errors=skip_load_errors,
                    minimum_sessions=1))
            except Exception as exc:
                if not skip_load_errors:
                    raise
                errors.append({"animal": name, "stage": "load_animal_component",
                               "error": f"{type(exc).__name__}: {exc}"})
        result = dict(components[0]) if components else {}
        result.update(animal="both", animals=animals,
                      sessions=[item for component in components for item in component["sessions"]])
        for key in ("summary", "sources", "failures"):
            frames = [component[key] for component in components if not component[key].empty]
            if key == "failures" and errors:
                frames.append(pd.DataFrame(errors))
            result[key] = pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()
        if len(result["sessions"]) < int(minimum_sessions):
            raise ValueError(f"At least {minimum_sessions} physical sessions across the selected animals are required")
        if components:
            result["date_from"] = min(c["date_from"] for c in components)
            result["date_to"] = max(c["date_to"] for c in components)
        return result
    animal = animals[0]
    start, stop = sessionio.resolve_date_range(_path(data_root), animal, date_from, date_to,
        source_folder=tuple(DATASETS[name] for name in _datasets(dataset)))
    for name, value in (("trial_from", trial_from), ("trial_to", trial_to)):
        if value is not None and (int(value) != value or int(value) < 1):
            raise ValueError(f"{name} must be a positive original trial index or None")
    if trial_from is not None and trial_to is not None and trial_to < trial_from:
        raise ValueError("trial_to must not precede trial_from")
    if int(minimum_sessions) != minimum_sessions or minimum_sessions < 1:
        raise ValueError("minimum_sessions must be a positive integer")
    if str(model_type).lower() != "sm3":
        raise ValueError("The empirical VL2 wrapper currently requires existing model_type='sm3' predictions")
    estimates = {"predictive", "filtered", "smoothed"}
    if predictor_state_estimate not in estimates or outcome_state_estimate not in estimates:
        raise ValueError("State estimates must be predictive, filtered, or smoothed")
    data_root, output_root = _path(data_root), _path(output_root)
    common = dict(model_type="sm3", predictor_state_estimate=predictor_state_estimate,
                  outcome_state_estimate=outcome_state_estimate,
                  force_gaze_export=bool(force_gaze_export))
    loaded, failures, provenance = [], [], []
    for task in _datasets(dataset):
        predictions = _prediction_root(output_root, task, prediction_roots)
        try:
            if task == "exp1":
                current = modules.multi.load_value_sessions(
                    data_root, predictions, animal, start, stop, sessions=sessions,
                    trial_from=None, trial_to=None, source_folder="experimental",
                    split_internal_blocks=False, skip_load_errors=skip_load_errors,
                    minimum_sessions=1, **common)
                selected = current["sessions"]
                errors = current.get("failures", pd.DataFrame()).to_dict("records")
            else:
                selected, errors = _load_reward_switches(
                    modules, data_root, predictions, animal, start, stop,
                    sessions, trial_from, trial_to, common, skip_load_errors)
            failures.extend(_failure_record(error, task, animal) for error in errors)
            for value in selected:
                try:
                    item = _score_selection(value, trial_from, trial_to)
                except Exception as exc:
                    if not skip_load_errors:
                        raise
                    failures.append(_failure_record(
                        {"date": value["date"], "session": int(value["session"]),
                         "stage": "select_score_range", "error": f"{type(exc).__name__}: {exc}"}, task, animal))
                    continue
                physical = int(item.get("raw_session", item["session"]))
                item.update(session_id=f"{task}_{animal}_{item['date']}_s{physical:02d}",
                            animal=animal, dataset=task, source_folder=DATASETS[task], session=physical,
                            raw_session=physical, belief_reset_unit="physical_source_file")
                for name in ("trials", "events", "steps"):
                    item[name] = item[name].copy()
                    item[name]["dataset"] = task
                    item[name]["animal"] = animal
                    item[name]["session_id"] = item["session_id"]
                    if "prediction_trial" not in item[name]:
                        item[name]["prediction_trial"] = item[name]["trial"].to_numpy(copy=True)
                    if "prediction_block" not in item[name]:
                        item[name]["prediction_block"] = int(item.get("prediction_block") or physical)
                loaded.append(item)
            provenance.append({"dataset": task, "animal": animal, "source_folder": DATASETS[task],
                               "prediction_root": str(predictions), "n_physical_sessions": len(selected),
                               "belief_reset_unit": "physical_source_file"})
        except Exception as exc:
            if not skip_load_errors:
                raise
            failures.append(_failure_record(
                {"stage": "load_dataset_component", "error": f"{type(exc).__name__}: {exc}"}, task, animal))
            print(f"Skipping {task}: {type(exc).__name__}: {exc}", flush=True)
    if len(loaded) < int(minimum_sessions):
        detail = "; ".join(row["error"] for row in failures[-3:])
        raise ValueError(f"At least {minimum_sessions} successfully loaded PHYSICAL sessions are required. {detail}")
    summary = pd.DataFrame([
        {"session_id": item["session_id"], "animal": animal, "dataset": item["dataset"], "date": item["date"],
         "block": item["session"], "n_internal_blocks": len(item.get("internal_blocks", (1,))),
         "n_trials": item["summary"]["n_selected_trials"],
         "n_steps": item["summary"]["n_selected_steps"],
         "n_reward_events": item["summary"]["n_selected_reward_events"],
         "n_hmm_steps": item["summary"]["n_hmm_probability_steps"],
         "n_scored_trials": item["summary"]["n_scored_trials"],
         "n_scored_steps": item["summary"]["n_scored_steps"],
         "reward_duration_sec": modules.vallearn.reward_refractory_period_sec(item),
         "raw_file": Path(item["path"]).name, "belief_reset_unit": "physical_source_file"}
        for item in loaded])
    if summary.session_id.duplicated().any():
        raise ValueError("Duplicate namespaced physical session IDs")
    return {"schema": "value-learning-multisession-v1", "animal": animal, "animals": animals,
            "date_from": start, "date_to": stop, "dataset": dataset,
            "date_to_open_ended": sessionio.empty_date(date_to),
            "predictor_state_estimate": predictor_state_estimate,
            "outcome_state_estimate": outcome_state_estimate,
            "source_folder": "both" if len(_datasets(dataset)) > 1 else DATASETS[_datasets(dataset)[0]],
            "split_internal_blocks": False, "belief_reset_unit": "physical_source_file",
            "sessions": loaded, "summary": summary, "failures": pd.DataFrame(failures),
            "sources": pd.DataFrame(provenance)}


load_sessions = load_value_sessions
platform_path = _path
host_path = _path
