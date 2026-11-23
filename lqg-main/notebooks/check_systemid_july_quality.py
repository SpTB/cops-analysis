"""Prespecified missingness sensitivity for the completed July analysis.

Keep trials with at least 80% valid native gaze, without changing positions,
interpolating gaps, or choosing the threshold based on the effect estimate.
Refit the same response models under trial and day cross-validation.
"""
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import systemid as sid
from run_systemid_july_lychee import DEFAULT_ROOT


def run(root=DEFAULT_ROOT, minimum_valid=0.8):
    root = Path(root)/"results"
    started = time.perf_counter()
    trial_info = pd.read_csv(root/"trial_inventory.csv")
    fit = joblib.load(root/"response_trial_cv.joblib")["result"]
    prepared = fit["prepared"]
    good = trial_info.loc[trial_info.eye_valid_fraction >= minimum_valid]
    groups = {f"{r.session_id}::trial={r.trial}" for r in good.itertuples()}
    selected = prepared["events"].group.isin(groups).to_numpy()
    subset = {**prepared, "events": prepared["events"].loc[selected].reset_index(drop=True),
              "response_velocity": prepared["response_velocity"][selected]}
    date_map = trial_info.drop_duplicates("session_id").set_index("session_id").date.to_dict()
    with threadpool_limits(limits=2):
        trials = sid.fit_response_kernels(subset, n_folds=5, seed=2026, ridge=.001)
        by_day = {**subset, "events": subset["events"].copy()}
        by_day["events"]["group"] = by_day["events"].session_id.map(date_map)
        days = sid.fit_response_kernels(by_day, n_folds=5, seed=2026, ridge=.001)
    scores = pd.concat([trials["summary"].assign(cv_unit="trial"),
                        days["summary"].assign(cv_unit="day")], ignore_index=True)
    scores["n_cv_groups"] = scores.n_trials
    scores["n_trials"] = subset["events"].group.nunique()
    scores.to_csv(root/"quality80_response_comparison.csv", index=False)
    contrasts = sid.proximity_contrasts(trials)
    contrasts.to_csv(root/"quality80_proximity_contrasts.csv", index=False)
    info = {"minimum_trial_eye_valid_fraction": minimum_valid,
            "original_loaded_trials": len(trial_info), "quality_passing_trials": len(good),
            "retained_response_trials": int(subset["events"].group.nunique()),
            "days": int(good.date.nunique()), "inputs": int(selected.sum()),
            "seconds": time.perf_counter()-started,
            "note": "Exploratory missingness sensitivity; no gaze values changed. Contrast intervals not refit here."}
    (root/"quality80_metadata.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    joblib.dump({"trial_cv": trials, "day_cv_summary": days["summary"], "metadata": info},
                root/"quality80_fits.joblib", compress=3)
    print(json.dumps(info, indent=2), flush=True)
    print(scores.to_string(index=False), flush=True)
    print(contrasts.to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
