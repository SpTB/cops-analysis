"""Lychee two-target system identification using existing held-out SM3 states.

Run exportSystemIdJulyLychee([], [], 2) in the working MATLAB first. This
runner never changes raw sessions, prediction CSVs, or notebook settings.
Only filtered states timestamped strictly before an input select its tracked
target. This is prior-timestamp selection, not a fully causal raw-gaze label:
the saved SM3 inputs used step-median gaze, a zero-phase low-pass filter and
blink interpolation. Subsequent switches and losses remain in the response.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import uuid

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import systemid as sid
import systemid_fast as sid_fast
import systemid_data as sid_data
import systemid_saccades as sid_sac
import cops_saccades as shared_saccades

SACCADE_DETECTOR = "remodnav"  # use "legacy" for historical raw-speed detection
REMODNAV_SETTINGS = {}
import systemid_states as sid_states
from run_systemid_july_lychee import _write_json, _score_saccades


PROJECT = Path(
    r"C:\Users\zajkowskiwk\OneDrive - National Institutes of Health\cops_project"
)
DEFAULT_ROOT = PROJECT / "output" / "exp1" / "systemId" / "lychee_2026_07_two_target_sm3"
DEFAULT_PREDICTION_ROOT = PROJECT / "output" / "exp1" / "hmm" / "tidSM3"


def load_exports(root, *, manifest_paths=None, date_from="2026.07.03", date_to="2026.08.31"):
    """Load all selected raw trials, retaining original session/trial IDs."""
    root = Path(root)
    paths = [root/"export_summary.csv"] if manifest_paths is None else [Path(p) for p in manifest_paths]
    parts = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Native exports are not ready: {path}. Run the prepared MATLAB export helper first.")
        part = pd.read_csv(path)
        part["export_manifest"] = str(path.resolve())
        parts.append(part)
    manifest = pd.concat(parts, ignore_index=True)
    required = {"selected_n_targets", "selected_target_trials", "cache", "status"}
    if not required.issubset(manifest):
        raise ValueError("Use the updated exportSystemIdJulyLychee([], [], 2) manifest")
    if not np.all(manifest.selected_n_targets == 2):
        raise ValueError("The export manifest must select only two-target trials")
    start, stop = sid_data.normalize_date(date_from), sid_data.normalize_date(date_to)
    if stop < start:
        raise ValueError("date_to must not precede date_from")
    manifest["date"] = manifest.date.map(sid_data.normalize_date)
    manifest = manifest.loc[manifest.date.between(start, stop)].copy()
    if manifest.empty:
        raise ValueError(f"No exported sessions in {start} through {stop}")
    for _, duplicates in manifest.groupby(["date", "session"]):
        if duplicates.source.nunique() > 1:
            raise ValueError("Conflicting raw sources for the same date/session in the supplied manifests")
    # A repeated manifest is not a repeated independent session.
    manifest = manifest.drop_duplicates(["date", "session"], keep="last").sort_values(["date", "session"]).reset_index(drop=True)
    trials, failures, sessions = [], [], []
    for record in manifest.to_dict("records"):
        date, number = str(record["date"]), int(record["session"])
        if record["status"] == "no_two_target_trials":
            continue
        if record["status"] not in {"exported", "reused"}:
            raise RuntimeError(f"Export failed for {date} session {number}: {record.get('error', '')}")
        cache = record.get("cache", "")
        if not isinstance(cache, str) or not Path(cache).is_file():
            raise FileNotFoundError(f"Missing export for {date} session {number}: {cache}")
        name = f"lychee_{date}_s{number:02d}"
        loaded = sid_data.load_systemid_export(
            cache, session_id=name, date=date, session_number=number,
            source_path=record["source"],
        )
        selected = [t for t in loaded["trials"] if t["n_targets"] == 2]
        failures.extend(loaded["failures"].to_dict("records"))
        if selected:
            trials.extend(selected)
            n_eye = sum(len(t["time"]) for t in selected)
            sessions.append({
                "session_id": name, "date": date, "session": number,
                "raw_selected_target_trials": record["selected_target_trials"],
                "loaded_trials": len(selected), "eye_samples": n_eye,
                "eye_valid_fraction": sum(np.sum(t["valid"]) for t in selected)/n_eye,
                "reward_center_x_deg": selected[0]["reward_center"][0],
                "reward_center_y_deg": selected[0]["reward_center"][1],
                "median_step_ms": 1000*np.median(np.concatenate([
                    np.diff(t["step_time"]) for t in selected])),
                "timing_sources": ", ".join(sorted({t["timing_source"] for t in selected})),
                "source": record["source"], "cache": cache,
            })
        print(f"Loaded {name}: {len(selected)} two-target trials", flush=True)
    if not trials:
        raise ValueError("No usable two-target trials were exported")
    return {"trials": trials, "summary": pd.DataFrame(sessions),
            "failures": pd.DataFrame(failures), "manifest": manifest}


def _inventory(trials):
    rows = []
    for trial in trials:
        t, gaze = np.asarray(trial["time"]), np.asarray(trial["gaze"])
        valid = np.asarray(trial["valid"], bool)
        dt = np.diff(t)
        keep = valid[1:] & valid[:-1] & (dt > 0) & (dt <= .01)
        speed = np.linalg.norm(np.diff(gaze, axis=0)[keep], axis=1)/dt[keep]
        rows.append({
            "session_id": trial["session_id"], "date": trial["date"], "trial": trial["trial"],
            "bg": trial["bg"], "coherence": trial["coherence"], "n_targets": trial["n_targets"],
            "eye_valid_fraction": float(valid.mean()), "native_eye_samples": len(t),
            "target_step_inputs": max(len(trial["step_time"])-1, 0),
            "speed_p99_deg_per_s": float(np.quantile(speed, .99)) if len(speed) else np.nan,
            "max_native_speed_deg_per_s": float(np.max(speed)) if len(speed) else np.nan,
            "reward_sigma_deg": trial["reward_sigma"], "timing_source": trial["timing_source"],
        })
    return pd.DataFrame(rows)


def _file_record(path):
    path = Path(path)
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _checkpoint(path, signature, compute, *, prepared=None):
    """Do not duplicate the same large response arrays in every CV checkpoint."""
    if path.is_file():
        saved = joblib.load(path)
        if saved.get("signature") == signature:
            print(f"Reusing {path.name}", flush=True)
            result = saved["result"]
            if prepared is not None:
                result["prepared"] = prepared
            return result
    result = compute()
    frozen = {k: v for k, v in result.items() if k != "prepared"} if prepared is not None else result
    pending = path.with_name(f".{path.name}.{uuid.uuid4().hex}.pending")
    try:
        joblib.dump({"signature": signature, "result": frozen}, pending, compress=3)
        pending.replace(path)
    finally:
        if pending.exists():
            pending.unlink()
    return result


def _score_groups(result, group_columns):
    columns = list(group_columns)
    scores = result["trial_scores"].groupby(columns+["model"], dropna=False)[["sse", "null_sse", "n"]].sum().reset_index()
    baseline = scores.loc[scores.model == "baseline", columns+["sse"]].rename(columns={"sse": "baseline_sse"})
    scores = scores.merge(baseline, on=columns, how="left", validate="many_to_one")
    scores["rmse_deg_per_s"] = np.sqrt(scores.sse/scores.n)
    scores["predictive_r2_vs_training_mean"] = 1-scores.sse/scores.null_sse
    scores["sse_improvement_percent"] = 100*(scores.baseline_sse-scores.sse)/scores.baseline_sse
    return scores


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
    fig.suptitle("Lychee: two targets, prior-timestamp held-out SM3 reference")
    return fig


def _plot_condition_cv(table):
    conditions = list(table.condition.unique())
    fig, axes = plt.subplots(len(conditions), 2, figsize=(12, max(3, 2.5*len(conditions))),
                             squeeze=False, layout="constrained")
    for row, condition in enumerate(conditions):
        for cv, color in (("trial", "#35618f"), ("day", "#d17b20")):
            group = table[(table.condition == condition) & (table.cv_unit == cv)]
            x = np.arange(len(group))
            labels = group.model.str.replace("proximity_", "+ ", regex=False)
            for col, metric in enumerate(("rmse_deg_per_s", "sse_improvement_percent")):
                axes[row, col].plot(x, group[metric], "o-", color=color, label=f"Held-out {cv}")
                axes[row, col].set_xticks(x, labels, rotation=15, fontsize=8)
                axes[row, col].set_title(condition, fontsize=9)
        axes[row, 0].set_ylabel("RMSE (deg/s)")
        axes[row, 1].set_ylabel("SSE improvement (%)")
        axes[row, 1].axhline(0, color=".5", lw=.6)
    axes[0, 0].legend(fontsize=8)
    return fig


def _plot_kernels(fit, bootstrap, axis):
    figure = sid.plot_kernel_comparison(fit, model="proximity_shape", axis=axis, bootstrap=bootstrap)
    for index, ax in enumerate(figure.axes):
        title = ax.get_title().replace("reference", "pre-tracked").replace("alternative", "pre-untracked")
        ax.set_title(title, fontsize=9)
    figure.suptitle(f"{axis}: SM3-selected kernels; whole-day pointwise bootstrap intervals", fontsize=11)
    return figure


def run(root, prediction_root=DEFAULT_PREDICTION_ROOT, *, n_bootstrap=48, n_jobs=4,
        hard_threshold=.9, manifest_paths=None, date_from="2026.07.03", date_to="2026.08.31"):
    root, prediction_root = Path(root), Path(prediction_root)
    started = time.perf_counter()
    date_from, date_to = sid_data.normalize_date(date_from), sid_data.normalize_date(date_to)
    dataset = load_exports(root, manifest_paths=manifest_paths, date_from=date_from, date_to=date_to)
    raw_inventory = _inventory(dataset["trials"])
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    dataset["summary"].to_csv(results_dir/"session_inventory.csv", index=False)
    dataset["failures"].to_csv(results_dir/"trial_export_failures.csv", index=False)
    raw_inventory.to_csv(results_dir/"raw_trial_inventory.csv", index=False)
    # Missing fitted dates are explicitly excluded and reported, never replaced
    # with geometric reference selection. Missing trials retain NaN states.
    dataset = sid_states.attach_sm3_states(
        dataset, prediction_root, "lychee", missing_source="exclude",
    )
    for key in ("state_sources", "state_coverage", "state_summary"):
        dataset[key].to_csv(results_dir/f"{key}.csv", index=False)
    trial_info = _inventory(dataset["trials"])
    trial_info.to_csv(results_dir/"trial_inventory.csv", index=False)
    config = {
        "animal": "lychee", "date_from": date_from, "date_to": date_to,
        "n_targets": 2, "reference_source": "auto", "hard_threshold": float(hard_threshold),
        "state_estimate": "filtered", "state_timing": "CSV timestamp strictly before the input",
        "state_causal_qualification": "Saved SM3 preprocessing uses step-median gaze, zero-phase low-pass and blink interpolation; prior CSV time is not a fully causal raw-gaze guarantee",
        "missing_prediction_source": "exclude and report", "seed": 2026, "folds": 5,
        "ridge": .001, "lag_window_sec": .8, "lag_bin_sec": .05,
        "boundary_margin_deg": 2., "max_eye_gap_sec": .01, "minimum_bin_coverage": .95,
        "bootstrap_unit": "day", "n_bootstrap": int(n_bootstrap),
        "response_n_jobs": int(n_jobs),
        "kernel_solver": "exact_sufficient_statistics",
        "saccade_speed_deg_sec": 10., "saccade_min_amplitude_deg": 1.,
        "saccade_min_duration_sec": .008, "saccade_maxiter": 150, "saccade_n_jobs": int(n_jobs),
        "saccade_detector": SACCADE_DETECTOR,
        "saccade_detector_config": shared_saccades.detector_config(SACCADE_DETECTOR, REMODNAV_SETTINGS),
    }
    code_hashes = {Path(m.__file__).name: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
                   for m in (sid, sid_fast, sid_data, sid_sac, sid_states, shared_saccades)}
    code_hashes[Path(__file__).name] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    source_paths = set(dataset["summary"].cache.astype(str))
    # Source paths are saved explicitly by the loader, rather than inferred
    # from a guessed filename/version or inherited from an earlier run.
    for value in dataset["state_sources"].to_numpy().ravel():
        if isinstance(value, str) and value.lower().endswith((".csv", ".joblib")) and Path(value).is_file():
            source_paths.add(value)
    signature = hashlib.sha256(json.dumps({"config": config, "code": code_hashes,
        "inputs": [_file_record(p) for p in sorted(source_paths)]}, sort_keys=True).encode()).hexdigest()
    _write_json({"config": config, "code_hashes": code_hashes, "signature": signature,
                 "inputs": [_file_record(p) for p in sorted(source_paths)],
                 "created_utc": datetime.now(timezone.utc).isoformat()}, results_dir/"run_metadata.json")
    timing = []
    def timed(stage, compute):
        print(f"Starting stage: {stage}", flush=True)
        begin = time.perf_counter()
        value = compute()
        timing.append({"stage": stage, "seconds": time.perf_counter()-begin})
        pd.DataFrame(timing).to_csv(results_dir/"timings.csv", index=False)
        print(f"{stage}: {timing[-1]['seconds']:.1f} seconds", flush=True)
        return value
    with threadpool_limits(limits=2):
        prepared = timed("prepare_responses", lambda: _checkpoint(
            results_dir/"prepared_responses.joblib", signature,
            lambda: sid.prepare_response_data(dataset, reference_source="auto",
                hard_threshold=hard_threshold, boundary_margin_deg=2.,
                lag_window_sec=.8, lag_bin_sec=.05, max_eye_gap_sec=.01,
                minimum_bin_coverage=.95)))
        # Older exports omit date in their event rows; all dates are mapped
        # from the immutable session inventory, never inferred from outcomes.
        if "date" not in prepared["events"]:
            prepared["events"]["date"] = prepared["events"].session_id.map(
                dataset["summary"].set_index("session_id").date.to_dict())
        prepared["audit"].to_csv(results_dir/"response_exclusions.csv", index=False)
        prepared["input_autocorrelation"].to_csv(results_dir/"input_autocorrelation.csv", index=False)
        audit_counts = [name for name in (
            "inputs", "retained_inputs", "pre_gaze_missing", "boundary", "ambiguous_reference",
            "target_missing", "no_response", "nontracking", "ambiguous", "before_first_state",
            "state_gap", "missing_probability", "target_unavailable") if name in prepared["audit"]]
        condition_support = prepared["audit"].groupby("condition")[audit_counts].sum()
        condition_support["raw_trials_with_source"] = prepared["audit"].groupby("condition").size()
        condition_support["retained_input_fraction"] = condition_support.retained_inputs/condition_support.inputs
        condition_support.to_csv(results_dir/"condition_sample_support.csv")
        trial_fit = timed("trial_cv", lambda: _checkpoint(results_dir/"response_trial_cv.joblib", signature,
            lambda: sid.fit_response_kernels(prepared, cv_unit="trial", n_folds=5, seed=2026, ridge=.001, n_jobs=n_jobs),
            prepared=prepared))
        day_fit = timed("day_cv", lambda: _checkpoint(results_dir/"response_day_cv.joblib", signature,
            lambda: sid.fit_response_kernels(prepared, cv_unit="day", n_folds=5, seed=2026, ridge=.001, n_jobs=n_jobs),
            prepared=prepared))
        bootstrap = timed("day_bootstrap", lambda: _checkpoint(results_dir/"day_bootstrap.joblib", signature,
            lambda: sid.bootstrap_kernels(day_fit, resample_unit="day", n_bootstrap=n_bootstrap, seed=2027)))
        contrasts = sid.proximity_contrasts(day_fit, bootstrap=bootstrap)
        if "condition_coverage" in bootstrap:
            bootstrap["condition_coverage"].to_csv(results_dir/"bootstrap_condition_coverage.csv", index=False)
            effective_draws = bootstrap["condition_coverage"].groupby("condition").estimated.sum()
            contrasts["effective_bootstrap_draws"] = contrasts.condition.map(effective_draws)
        contrasts.to_csv(results_dir/"proximity_contrasts.csv", index=False)
        trial_fit["kernel_table"].to_csv(results_dir/"kernel_table.csv", index=False)
        trial_fit["parameter_table"].to_csv(results_dir/"parameter_table.csv", index=False)
        scores = pd.concat([trial_fit["summary"].assign(cv_unit="trial"),
                            day_fit["summary"].assign(cv_unit="day")], ignore_index=True)
        scores.to_csv(results_dir/"response_model_comparison.csv", index=False)
        condition_scores = pd.concat([
            _score_groups(trial_fit, ("condition",)).assign(cv_unit="trial"),
            _score_groups(day_fit, ("condition",)).assign(cv_unit="day")], ignore_index=True)
        condition_scores.to_csv(results_dir/"heldout_scores_by_condition.csv", index=False)
        for label, fit in (("trial", trial_fit), ("day", day_fit)):
            _score_groups(fit, ("session_id",)).to_csv(results_dir/f"heldout_{label}_scores_by_session.csv", index=False)
        saccade_tables = timed("prepare_saccades", lambda: sid_sac.build_saccade_tables(
            dataset, detector=SACCADE_DETECTOR, remodnav_settings=REMODNAV_SETTINGS,
            reference_source="auto", hard_threshold=hard_threshold,
            bin_width=.05, speed_threshold=10., min_amplitude=1.,
            min_duration=.008, max_sample_gap=.01))
        saccade_tables["trial_summary"].to_csv(results_dir/"saccade_detection_summary.csv", index=False)
        if "selection_audit" in saccade_tables:
            saccade_tables["selection_audit"].to_csv(results_dir/"saccade_state_exclusions.csv", index=False)
        saccade_fit = timed("saccade_cv", lambda: _checkpoint(results_dir/"saccade_cv.joblib", signature,
            lambda: sid_sac.fit_saccade_models(saccade_tables, n_folds=5, seed=2026,
                ridge=.001, maxiter=150, n_jobs=n_jobs)))
    saccade_scores = _score_saccades(saccade_fit)
    saccade_scores.to_csv(results_dir/"saccade_model_comparison.csv", index=False)
    saccade_fit["convergence"].to_csv(results_dir/"saccade_convergence.csv", index=False)
    figures = [
        ("01_cv_comparison", _plot_cv(trial_fit, day_fit)),
        ("02_kernels_x", _plot_kernels(trial_fit, bootstrap, "x")),
        ("03_kernels_y", _plot_kernels(trial_fit, bootstrap, "y")),
        ("04_condition_cv", _plot_condition_cv(condition_scores)),
        ("05_proximity_support", sid.plot_proximity_support(prepared)),
        ("06_saccade_diagnostics", sid_sac.plot_saccade_diagnostics(saccade_fit)),
        ("07_example_detections", sid_sac.plot_saccade_detection(dataset["trials"][0])),
    ]
    for name, figure in figures:
        figure.savefig(results_dir/f"{name}.png", dpi=150)
        plt.close(figure)
    conditions = trial_info.groupby(["bg", "coherence", "n_targets"]).size().rename("raw_trials_with_available_day_source")
    retained = prepared["events"].groupby("condition").agg(
        inputs=("group", "size"), trials=("group", "nunique"), days=("date", "nunique"))
    lines = [
        f"Lychee, {date_from} through {date_to}: two-target SM3-linked system identification", "",
        f"Raw sessions inventoried: {len(dataset['manifest'])}",
        f"Native exported trials: {len(raw_inventory)}",
        f"Raw trials on dates with a matched SM3 source: {len(trial_info)}",
        f"Days with a matched source: {trial_info.date.nunique()}",
        f"Trials contributing response windows: {prepared['events'].group.nunique()}",
        "", "SM3 source availability:", dataset["state_sources"].to_string(index=False),
        "", "SM3 coverage by session:", dataset["state_summary"].to_string(index=False),
        "", "Raw conditions with an available source:", conditions.to_string(),
        "", "Conditions retained after pre-input state/gaze/boundary/response exclusions:", retained.to_string(),
        "", "Sample support and exclusions by condition:", condition_support.to_string(),
        "", "Response model comparison (positive SSE improvement is better):", scores.to_string(index=False),
        "", "Comparison by condition:", condition_scores.to_string(index=False),
        "", "High-minus-low proximity contrasts; exploratory whole-day bootstrap intervals:", contrasts.to_string(index=False),
        "", "Saccade comparisons (lower NLL/RMSE is better):", saccade_scores.to_string(index=False),
        "", "Saccade optimizer diagnostics:", saccade_fit["convergence"].to_string(index=False),
        "", "Interpretation limits:",
        "Tracked/untracked uses held-out SM3 filtered probabilities with a CSV timestamp strictly BEFORE each input.",
        "IMPORTANT: inspected saved SM3 inputs use step-median gaze, a 5-Hz zero-phase low-pass and blink interpolation up to 150 ms. Thus these prior-timestamp labels can indirectly contain later raw gaze.",
        "This is not a fully causal raw-gaze state assignment or independent ground truth; label/outcome measurement dependence can bias the estimated response kernels.",
        f"Only pre-input P(T1) or P(T2) > {hard_threshold:g} is eligible; N/ambiguous/missing states are excluded.",
        "There is no geometric fallback for a two-target trial without usable SM3 states.",
        "Future switches/losses are retained, so kernels describe the total response after a pre-tracking input.",
        "SM3 labels are estimates derived from gaze, not independently observed attention states.",
        "Proximity is to the physical reward center, not an inferred subjective learned value.",
        "High/low kernels are observed within-condition proximity P90/P10, not matched fixed-distance bins.",
        "The positive-response centroid is effective timing, not pure sensory latency.",
        "Few independent days limit bootstrap uncertainty; intervals are exploratory and pointwise.",
        "Proximity/spatial geometry and day differences prevent causal identification of reward effects.",
        "Held-out trial and held-out day comparisons use identical eligible input/response windows.",
        "Held-out day CV concerns the response readout only: SM3 labels use their own within-day trial CV, not an end-to-end held-out-day SM3 fit.",
        "Saccade validation holds out trials, not whole days; native detector needs qualitative QA.",
        "The native-gaze response pipeline adds no eye interpolation/filtering, and CSV states are not interpolated. Saved SM3 preprocessing is a separate limitation noted above.",
        "Native speed QA columns identify finite eye glitches; these are not silently repaired.",
        "", f"Elapsed seconds: {time.perf_counter()-started:.1f}",
    ]
    (results_dir/"report.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"RESULTS_READY: {results_dir}", flush=True)
    return results_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--prediction-root", type=Path, default=DEFAULT_PREDICTION_ROOT)
    parser.add_argument("--bootstrap", type=int, default=48)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--hard-threshold", type=float, default=.9)
    parser.add_argument("--manifest", type=Path, action="append", default=None,
                        help="Native export summary CSV; repeat to combine July and later exports")
    parser.add_argument("--date-from", default="2026.07.03")
    parser.add_argument("--date-to", default="2026.08.31")
    args = parser.parse_args()
    run(args.root, args.prediction_root, n_bootstrap=args.bootstrap,
        n_jobs=args.n_jobs, hard_threshold=args.hard_threshold,
        manifest_paths=args.manifest, date_from=args.date_from, date_to=args.date_to)
