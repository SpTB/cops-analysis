"""Analyze the native exports from exportSystemIdJulyLychee.m.

This runner leaves systemId.ipynb and raw experiment files unchanged. It
reports both the notebook's trial CV and a stricter held-out-day comparison.
Bootstrap uncertainty resamples whole days (only five days are available).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import systemid as sid
import systemid_data as sid_data
import systemid_saccades as sid_sac
import cops_saccades as shared_saccades

SACCADE_DETECTOR = "remodnav"  # use "legacy" for historical raw-speed detection
REMODNAV_SETTINGS = {}


DEFAULT_ROOT = Path(
    r"C:\Users\zajkowskiwk\OneDrive - National Institutes of Health\cops_project"
) / "output" / "exp1" / "systemId" / "lychee_2026_07_single_target"


def _write_json(value, path):
    Path(path).write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def load_exports(root):
    manifest_path = root / "export_summary.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Native exports are not ready: {manifest_path}. "
            "Run exportSystemIdJulyLychee in the working MATLAB first."
        )
    manifest = pd.read_csv(manifest_path)
    trials, failures, sessions = [], [], []
    for record in manifest.to_dict("records"):
        date, number = str(record["date"]), int(record["session"])
        if not date.startswith("2026.07."):
            raise ValueError("This analysis is restricted to July 2026")
        if record["status"] == "no_single_target_trials":
            continue
        if record["status"] not in {"exported", "reused"}:
            raise RuntimeError(f"Export failed for {date} session {number}: {record.get('error', '')}")
        cache = record.get("cache", "")
        if not isinstance(cache, str) or not Path(cache).is_file():
            raise FileNotFoundError(f"Missing export for {date} session {number}: {cache}")
        sid_name = f"lychee_{date}_s{number:02d}"
        loaded = sid_data.load_systemid_export(
            cache, session_id=sid_name, date=date, session_number=number,
            source_path=record["source"],
        )
        selected = [t for t in loaded["trials"] if t["n_targets"] == 1]
        failures.extend(loaded["failures"].to_dict("records"))
        if selected:
            trials.extend(selected)
            sessions.append({
                "session_id": sid_name, "date": date, "session": number,
                "raw_single_target_trials": record["single_target_trials"],
                "loaded_trials": len(selected),
                "eye_samples": sum(len(t["time"]) for t in selected),
                "eye_valid_fraction": sum(np.sum(t["valid"]) for t in selected)
                                      /sum(len(t["time"]) for t in selected),
                "reward_center_x_deg": selected[0]["reward_center"][0],
                "reward_center_y_deg": selected[0]["reward_center"][1],
                "median_step_ms": 1000*np.median(np.concatenate([
                    np.diff(t["step_time"]) for t in selected])),
                "timing_sources": ", ".join(sorted({t["timing_source"] for t in selected})),
                "source": record["source"], "cache": cache,
            })
        print(f"Loaded {sid_name}: {len(selected)} single-target trials", flush=True)
    if not trials:
        raise ValueError("No usable single-target trials were exported")
    return {"trials": trials, "summary": pd.DataFrame(sessions),
            "failures": pd.DataFrame(failures), "manifest": manifest}


def _checkpoint(path, signature, compute):
    if path.is_file():
        saved = joblib.load(path)
        if saved.get("signature") == signature:
            print(f"Reusing {path.name}", flush=True)
            return saved["result"]
    result = compute()
    joblib.dump({"signature": signature, "result": result}, path, compress=3)
    return result


def _score_saccades(result):
    rows = []
    for (component, model), group in result["predictions"].groupby(["component", "model"]):
        row = {"component": component, "model": model, "observations": len(group)}
        if component == "initiation":
            row.update(nll_per_risk_second=group.nll.sum()/group.exposure.sum(),
                       events=int(group.event.sum()), risk_seconds=group.exposure.sum(),
                       observed_events_per_second=group.event.sum()/group.exposure.sum(),
                       predicted_events_per_second=group.expected_events.sum()/group.exposure.sum())
        else:
            row["endpoint_rmse_deg"] = np.sqrt(group.squared_error.mean())
        rows.append(row)
    return pd.DataFrame(rows)


def _plot_cv(trial_fit, day_fit):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for row, (title, fit) in enumerate((("Held-out trials", trial_fit), ("Held-out days", day_fit))):
        table = fit["summary"]
        labels = table.model.str.replace("proximity_", "+ ", regex=False)
        axes[row, 0].bar(labels, table.rmse_deg_per_s, color="#557c99")
        axes[row, 1].bar(labels, table.sse_improvement_percent_vs_first, color="#b67c32")
        axes[row, 0].set(title=title, ylabel="Future-bin velocity RMSE (deg/s)")
        axes[row, 1].set(title=title, ylabel="SSE improvement vs baseline (%)")
        axes[row, 1].axhline(0, color="k", lw=.7)
    fig.suptitle("Lychee July 2026: single-target control trials")
    return fig


def _plot_kernels(fit, bootstrap):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    table, intervals = fit["kernel_table"], bootstrap["intervals"]
    for ax, axis in zip(axes, ("x", "y")):
        for level, color in (("low_proximity", "#35618f"), ("high_proximity", "#d17b20")):
            selected = table[(table.model == "proximity_shape") & (table.axis == axis)
                             & (table.role == "reference") & (table.proximity_level == level)]
            for condition, part in selected.groupby("condition"):
                ax.plot(part.lag_sec*1000, part.kernel_per_sec, color=color,
                        label=f"{level.replace('_', ' ')}; {condition}")
                ci = intervals[(intervals.axis == axis) & (intervals.role == "reference")
                               & (intervals.condition == condition)
                               & (intervals.proximity_level == level)].sort_values("lag_sec")
                ax.fill_between(ci.lag_sec*1000, ci.lower, ci.upper, color=color, alpha=.17)
        ax.set(title=axis, xlabel="Time after target step (ms)", ylabel="Response (1/s)")
        ax.axhline(0, color=".7", lw=.7)
        ax.legend(fontsize=7)
    fig.suptitle("Conditional response kernels; pointwise whole-day bootstrap intervals")
    return fig


def run(root, n_bootstrap=48, n_jobs=4):
    root = Path(root)
    started = time.perf_counter()
    dataset = load_exports(root)
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    dataset["summary"].to_csv(results_dir/"session_inventory.csv", index=False)
    dataset["failures"].to_csv(results_dir/"trial_export_failures.csv", index=False)
    trial_info = pd.DataFrame([
        {"session_id": t["session_id"], "date": t["date"], "trial": t["trial"],
         "bg": t["bg"], "coherence": t["coherence"], "n_targets": t["n_targets"],
         "eye_valid_fraction": float(np.mean(t["valid"])),
         "reward_sigma_deg": t["reward_sigma"], "timing_source": t["timing_source"]}
        for t in dataset["trials"]
    ])
    trial_info.to_csv(results_dir/"trial_inventory.csv", index=False)
    config = {"animal": "lychee", "date_from": "2026.07.01", "date_to": "2026.07.31",
              "n_targets": 1, "seed": 2026, "folds": 5, "ridge": .001,
              "lag_window_sec": .8, "lag_bin_sec": .05, "boundary_margin_deg": 2.,
              "max_eye_gap_sec": .01, "minimum_bin_coverage": .95,
              "bootstrap_unit": "day", "n_bootstrap": int(n_bootstrap),
              "saccade_speed_deg_sec": 10., "saccade_min_amplitude_deg": 1.,
              "saccade_min_duration_sec": .008, "saccade_maxiter": 150,
              "saccade_n_jobs": int(n_jobs),
              "saccade_detector": SACCADE_DETECTOR,
              "saccade_detector_config": shared_saccades.detector_config(SACCADE_DETECTOR, REMODNAV_SETTINGS)}
    code_hashes = {Path(m.__file__).name: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
                   for m in (sid, sid_data, sid_sac, shared_saccades)}
    code_hashes[Path(__file__).name] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    signature = hashlib.sha256(json.dumps({"config": config, "code": code_hashes,
        "exports": [{"path": str(p), "size": p.stat().st_size, "mtime": p.stat().st_mtime_ns}
                    for p in map(Path, dataset["summary"].cache)]}, sort_keys=True).encode()).hexdigest()
    _write_json({"config": config, "code_hashes": code_hashes, "signature": signature,
                 "created_utc": datetime.now(timezone.utc).isoformat()}, results_dir/"run_metadata.json")
    timing = []
    def timed(stage, fn):
        begin = time.perf_counter(); value = fn()
        timing.append({"stage": stage, "seconds": time.perf_counter()-begin})
        pd.DataFrame(timing).to_csv(results_dir/"timings.csv", index=False)
        print(f"{stage}: {timing[-1]['seconds']:.1f} seconds", flush=True)
        return value
    with threadpool_limits(limits=2):
        prepared = timed("prepare_responses", lambda: sid.prepare_response_data(
            dataset, reference_source="identity", boundary_margin_deg=2.,
            lag_window_sec=.8, lag_bin_sec=.05, max_eye_gap_sec=.01,
            minimum_bin_coverage=.95))
        prepared["audit"].to_csv(results_dir/"response_exclusions.csv", index=False)
        prepared["input_autocorrelation"].to_csv(results_dir/"input_autocorrelation.csv", index=False)
        trial_fit = timed("trial_cv", lambda: _checkpoint(results_dir/"response_trial_cv.joblib", signature,
            lambda: sid.fit_response_kernels(prepared, n_folds=5, seed=2026, ridge=.001)))
        # Change only resampling groups, not any responses or predictors.
        # In the generic API, columns labeled '*trials' now count DAY groups;
        # actual trial counts are reported separately in trial_inventory.csv.
        day_prepared = {**prepared, "events": prepared["events"].copy()}
        date_map = dataset["summary"].set_index("session_id").date.to_dict()
        day_prepared["events"]["original_trial_group"] = day_prepared["events"].group
        day_prepared["events"]["group"] = day_prepared["events"].session_id.map(date_map)
        if day_prepared["events"].groupby("group").condition.nunique().max() > 1:
            raise ValueError("This runner's held-out-day split requires one condition per day; inspect trial_inventory.csv")
        day_fit = timed("day_cv", lambda: _checkpoint(results_dir/"response_day_cv.joblib", signature,
            lambda: sid.fit_response_kernels(day_prepared, n_folds=5, seed=2026, ridge=.001)))
        bootstrap = timed("day_bootstrap", lambda: _checkpoint(results_dir/"day_bootstrap.joblib", signature,
            lambda: sid.bootstrap_kernels(day_fit, n_bootstrap=n_bootstrap, seed=2027)))
        contrasts = sid.proximity_contrasts(day_fit, bootstrap=bootstrap)
        contrasts.to_csv(results_dir/"proximity_contrasts.csv", index=False)
        trial_fit["kernel_table"].to_csv(results_dir/"kernel_table.csv", index=False)
        trial_fit["parameter_table"].to_csv(results_dir/"parameter_table.csv", index=False)
        scores = pd.concat([trial_fit["summary"].assign(cv_unit="trial"),
                            day_fit["summary"].assign(cv_unit="day")], ignore_index=True)
        scores["n_cv_groups"] = scores["n_trials"]
        scores["n_trials"] = len(prepared["events"][["session_id", "trial"]].drop_duplicates())
        scores.to_csv(results_dir/"response_model_comparison.csv", index=False)
        # Retain per-session held-out contributions without falsely treating
        # trials or overlapping windows as independent session replications.
        per_session = trial_fit["trial_scores"].groupby(["session_id", "model"])[["sse", "null_sse", "n"]].sum().reset_index()
        base = per_session.loc[per_session.model == "baseline"].set_index("session_id").sse
        per_session["sse_improvement_percent"] = [100*(base[s]-v)/base[s] for s,v in zip(per_session.session_id, per_session.sse)]
        per_session.to_csv(results_dir/"heldout_scores_by_session.csv", index=False)
        saccade_tables = timed("prepare_saccades", lambda: sid_sac.build_saccade_tables(
            dataset, detector=SACCADE_DETECTOR, remodnav_settings=REMODNAV_SETTINGS,
            bin_width=.05, speed_threshold=10., min_amplitude=1.,
            min_duration=.008, max_sample_gap=.01))
        saccade_tables["trial_summary"].to_csv(results_dir/"saccade_detection_summary.csv", index=False)
        saccade_fit = timed("saccade_cv", lambda: _checkpoint(results_dir/"saccade_cv.joblib", signature,
            lambda: sid_sac.fit_saccade_models(saccade_tables, n_folds=5, seed=2026,
                                              ridge=.001, maxiter=150, n_jobs=n_jobs)))
    saccade_scores = _score_saccades(saccade_fit)
    saccade_scores.to_csv(results_dir/"saccade_model_comparison.csv", index=False)
    saccade_fit["convergence"].to_csv(results_dir/"saccade_convergence.csv", index=False)
    for name, figure in (
        ("01_cv_comparison", _plot_cv(trial_fit, day_fit)),
        ("02_reference_kernels", _plot_kernels(trial_fit, bootstrap)),
        ("03_proximity_support", sid.plot_proximity_support(prepared)),
        ("04_saccade_diagnostics", sid_sac.plot_saccade_diagnostics(saccade_fit)),
        ("05_example_detections", sid_sac.plot_saccade_detection(dataset["trials"][0])),
    ):
        figure.savefig(results_dir/f"{name}.png", dpi=150)
        plt.close(figure)
    conditions = trial_info.groupby(["bg", "coherence", "n_targets"]).size().rename("trials")
    lines = ["Lychee, July 2026: single-target system identification", "",
        f"Raw sessions inventoried: {len(dataset['manifest'])}",
        f"Sessions with usable single-target data: {len(dataset['summary'])}",
        f"Days: {trial_info.date.nunique()}", f"Trials: {len(trial_info)}",
        "", "Trial conditions:", conditions.to_string(),
        "", "Response model comparison (positive SSE improvement is better):", scores.to_string(index=False),
        "", "High-minus-low proximity contrasts, with whole-day bootstrap intervals:", contrasts.to_string(index=False),
        "", "Saccade comparisons (lower NLL/RMSE is better):", saccade_scores.to_string(index=False),
        "", "Saccade optimizer diagnostics:", saccade_fit['convergence'].to_string(index=False),
        "", "Interpretation limits:",
        "These are single-target control trials, not a randomized coherence comparison.",
        "Proximity is to the true physical reward center, not inferred subjective value.",
        "High/low kernel curves use observed proximity P90/P10, not fixed distance bins.",
        "The positive-response centroid is effective timing, not pure sensory latency.",
        "Five independent days limit uncertainty estimates; bootstrap intervals are exploratory.",
        "Proximity/spatial-geometry confounding and day differences prevent a causal value claim.",
        "All usable gaze is included; SM3 tracking/nontracking labels are not used.",
        "Session-level scores are contributions of the pooled fit, not independent session fits.",
        "Saccade validation holds out trials, not whole days; interpret its generalization separately.",
        "Native saccade detection uses the recorded detector configuration; REMoDNaV applies offline filtering for classification while observed endpoints remain raw. No gap interpolation.",
        "CSV comparison separates actual retained n_trials from n_cv_groups (days or trials).",
        "The generic held-out-day joblib object's '*trials' fields count day groups internally.",
        "", f"Elapsed seconds: {time.perf_counter()-started:.1f}"]
    (results_dir/"report.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"RESULTS_READY: {results_dir}", flush=True)
    return results_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--bootstrap", type=int, default=48)
    parser.add_argument("--n-jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.root, n_bootstrap=args.bootstrap, n_jobs=args.n_jobs)
