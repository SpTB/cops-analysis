"""Batch invariants; these tests do not require MATLAB or Y: access."""
import joblib
import numpy as np
import pandas as pd
import pytest

import run_systemid_july_lychee_sm3 as batch


def test_condition_comparison_aggregates_error_not_trial_rmse():
    fit = {"trial_scores": pd.DataFrame([
        {"condition": "a", "model": "baseline", "sse": 9., "null_sse": 20., "n": 1},
        {"condition": "a", "model": "baseline", "sse": 1., "null_sse": 20., "n": 9},
        {"condition": "a", "model": "proximity_shape", "sse": 2., "null_sse": 20., "n": 1},
        {"condition": "a", "model": "proximity_shape", "sse": 3., "null_sse": 20., "n": 9},
    ])}
    table = batch._score_groups(fit, ("condition",)).set_index("model")
    assert table.loc["baseline", "rmse_deg_per_s"] == pytest.approx(1.)
    assert table.loc["proximity_shape", "sse_improvement_percent"] == pytest.approx(50.)


def test_response_checkpoint_does_not_duplicate_prepared_arrays(tmp_path):
    prepared = {"events": "large event table", "response_velocity": np.ones((20, 4, 2))}
    fit = {"summary": "metrics", "prepared": prepared}
    path = tmp_path / "fit.joblib"
    returned = batch._checkpoint(path, "signature", lambda: fit, prepared=prepared)
    assert returned["prepared"] is prepared
    assert "prepared" not in joblib.load(path)["result"]
    reloaded = batch._checkpoint(path, "signature", lambda: pytest.fail("Unexpected refit"), prepared=prepared)
    assert reloaded["prepared"] is prepared


def test_manifest_rejects_accidental_single_target_exports(tmp_path):
    pd.DataFrame([{"selected_n_targets": 1, "selected_target_trials": 2,
                   "cache": "irrelevant", "status": "exported"}]).to_csv(tmp_path/"export_summary.csv", index=False)
    with pytest.raises(ValueError, match="only two-target"):
        batch.load_exports(tmp_path)


def test_manifest_preserves_original_trial_and_session_ids(tmp_path, monkeypatch):
    cache = tmp_path / "raw.mat"
    cache.touch()
    pd.DataFrame([{"date": "2026.07.06", "session": 2,
                   "selected_n_targets": 2, "selected_target_trials": 1,
                   "cache": str(cache), "status": "exported", "source": "original.mat"}]).to_csv(
                       tmp_path/"export_summary.csv", index=False)
    def fake_load(path, **metadata):
        return {"trials": [{**metadata, "trial": 71, "n_targets": 2,
            "time": np.arange(4)*.002, "valid": np.ones(4, bool),
            "reward_center": np.array([2., 3.]), "step_time": np.arange(4)/30,
            "timing_source": "native"}], "failures": pd.DataFrame()}
    monkeypatch.setattr(batch.sid_data, "load_systemid_export", fake_load)
    loaded = batch.load_exports(tmp_path)
    assert loaded["trials"][0]["trial"] == 71
    assert loaded["trials"][0]["session_id"] == "lychee_2026.07.06_s02"


def test_condition_plot_facets_and_matches_common_models():
    rows = []
    for condition in ("bg=1, coh=.6, nT=2", "bg=1, coh=1, nT=2"):
        for cv in ("trial", "day"):
            for index, model in enumerate(batch.sid.MODELS):
                rows.append({"condition": condition, "cv_unit": cv, "model": model,
                             "rmse_deg_per_s": 10-index*.01,
                             "sse_improvement_percent": index*.05})
    figure = batch._plot_condition_cv(pd.DataFrame(rows))
    assert len(figure.axes) == 4
    batch.plt.close(figure)


def test_combined_manifests_do_not_duplicate_sessions(tmp_path, monkeypatch):
    cache = tmp_path / "raw.mat"
    cache.touch()
    row = {"date": "2026.08.05", "session": 2, "selected_n_targets": 2,
           "selected_target_trials": 1, "cache": str(cache), "status": "reused", "source": "original.mat"}
    paths = [tmp_path/"one.csv", tmp_path/"two.csv"]
    for path in paths:
        pd.DataFrame([row]).to_csv(path, index=False)
    def fake_load(path, **metadata):
        return {"trials": [{**metadata, "trial": 71, "n_targets": 2,
            "time": np.arange(4)*.002, "valid": np.ones(4, bool),
            "reward_center": np.array([2., 3.]), "step_time": np.arange(4)/30,
            "timing_source": "native"}], "failures": pd.DataFrame()}
    monkeypatch.setattr(batch.sid_data, "load_systemid_export", fake_load)
    loaded = batch.load_exports(tmp_path, manifest_paths=paths, date_from="jul03", date_to="aug31")
    assert len(loaded["trials"]) == 1
    assert len(loaded["manifest"]) == 1
    with pytest.raises(ValueError, match="No exported sessions"):
        batch.load_exports(tmp_path, manifest_paths=paths, date_from="jul03", date_to="jul31")


def test_multicondition_days_stay_intact_in_cv_and_bootstrap():
    from test_systemid import synthetic_prepared
    prepared, _ = synthetic_prepared("gain", n_trials=12, events_per_trial=12)
    events = prepared["events"]
    events["date"] = [f"2026.07.{6+int(t)//4:02d}" for t in events.trial]
    events["condition"] = np.where(events.trial % 2, "bg=1, coh=.8, nT=2", "bg=1, coh=1, nT=2")
    events["coherence"] = np.where(events.trial % 2, .8, 1.)
    fit = batch.sid.fit_response_kernels(prepared, cv_unit="day", n_folds=3,
        models=("baseline", "proximity_shape"), verbose=False)
    assignment = pd.DataFrame({"date": events.date, "fold": fit["fold_assignment"]})
    assert assignment.groupby("date").fold.nunique().eq(1).all()
    assert fit["trial_scores"].condition.nunique() == 2
    bootstrap = batch.sid.bootstrap_kernels(fit, n_bootstrap=2, resample_unit="day", verbose=False)
    assert bootstrap["intervals"].condition.nunique() == 2
