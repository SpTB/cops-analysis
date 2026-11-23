from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib
from matplotlib.collections import LineCollection, PathCollection


matplotlib.use("Agg")


NOTEBOOK_DIR = Path(__file__).resolve().parents[1] / "notebooks"
sys.path.insert(0, str(NOTEBOOK_DIR))

import switch_lm


def _risk_rows():
    common = {
        "day_id": "kaki_2026.01.01",
        "block": 1,
        "elapsed_s": 0.2,
        "exposure_s": 0.02,
        "target_left_reward_distance_deg": 1.0,
        "target_right_reward_distance_deg": 4.0,
        "target_left_gaze_distance_deg": 2.0,
        "target_right_gaze_distance_deg": 5.0,
        "target_left_speed_deg_s": 3.0,
        "target_right_speed_deg_s": 6.0,
        "target_separation_deg": 7.0,
        "target_visibility": 1.0,
        "trial_time_s": 2.0,
        "trial_progress": 0.4,
        "reward_history_ewm": 2.0,
        "lagged_tracking_error_deg": 1.5,
        "accumulated_tracking_error_deg": 1.2,
        "other_gaze_distance_deg": 5.0,
        "tracked_speed_deg_s": 3.0,
        "focal_target_speed_deg_s": 3.0,
        "other_target_speed_deg_s": 6.0,
        "focal_target_reward_distance_deg": 1.0,
        "tracked_target_reward_distance_deg": 1.0,
        "other_target_reward_distance_deg": 4.0,
        "focal_reward_distance_x_history": 2.0,
        "other_reward_distance_x_history": 8.0,
        "switch_event": 0,
        "loss_event": 0,
    }
    tracked = {**common, "current_state": 1, "next_state": 1, "acquire_event": 0}
    no_acquisition = {
        **common, "current_state": 3, "next_state": 3, "acquire_event": 0,
    }
    acquire_right = {
        **common, "current_state": 3, "next_state": 2, "acquire_event": 1,
        "elapsed_s": 0.4,
    }
    return pd.DataFrame([tracked, no_acquisition, acquire_right])


def test_transition_predictors_average_over_latency_window(monkeypatch):
    time = np.arange(9, dtype=float) / 10.0
    target_left = np.zeros((len(time), 2), float)
    target_left[3, 0] = 10.0
    target_right = np.c_[np.full(len(time), 20.0), np.zeros(len(time))]
    gaze = np.zeros((len(time), 2), float)
    states = np.asarray([[1, 1, 1, 1, 1, 1, 1, 2, 2]])
    prepared = {
        "block": 1,
        "ex_path": "unused.mat",
        "data": {
            "trial_idx": np.asarray([1]),
            "t_rel": [time],
            "gaze": [gaze],
            "x1": [target_left],
            "x2": [target_right],
            "reward_center": [np.asarray([0.0, 0.0])],
            "gaze_available": [np.ones(len(time), bool)],
            "target_available": [np.ones(len(time), bool)],
            "visibility": np.asarray([1.0]),
        },
    }
    monkeypatch.setattr(
        switch_lm.sm_prediction_data, "resolve_prepared_latency_ms",
        lambda prepared, lag_ms: float(lag_ms),
    )
    monkeypatch.setattr(
        switch_lm.sm_prediction_data, "state_arrays",
        lambda prepared, estimate: (
            states, np.ones(states.shape, float), True,
        ),
    )
    monkeypatch.setattr(
        switch_lm, "_trial_reward_history",
        lambda path, tau_trials: (
            pd.DataFrame({"reward_history_ewm": [0.0]}, index=[1]),
            {1: np.empty(0)},
        ),
    )

    exact = switch_lm.build_transition_risk_set(
        prepared, animal="kaki", date="2026.01.01", lag_ms=200,
        latency_spread_s=0, destination_stability_ms=0,
    )
    averaged = switch_lm.build_transition_risk_set(
        prepared, animal="kaki", date="2026.01.01", lag_ms=200,
        latency_spread_s=0.2, destination_stability_ms=0,
    )
    exact_row = exact.loc[np.isclose(exact.time_s, 0.6)].iloc[0]
    averaged_row = averaged.loc[np.isclose(averaged.time_s, 0.6)].iloc[0]
    assert exact_row.focal_target_reward_distance_deg == 10
    assert 0 < averaged_row.focal_target_reward_distance_deg < 10
    assert averaged_row.latency_window_n_samples > 1
    assert averaged_row.latency_spread_s == 0.2


def test_candidate_risk_uses_current_candidate_geometry_without_future_label():
    candidate = switch_lm.build_acquisition_candidate_risk_set(_risk_rows())
    assert len(candidate) == 4
    assert candidate.groupby("acquisition_risk_row_id").size().eq(2).all()

    no_event = candidate.loc[candidate.acquisition_risk_row_id.eq(0)]
    assert no_event.candidate_acquire_event.sum() == 0
    assert set(no_event.focal_target_reward_distance_deg) == {1.0, 4.0}

    event = candidate.loc[candidate.acquisition_risk_row_id.eq(1)]
    assert event.candidate_acquire_event.sum() == 1
    assert event.loc[event.candidate_acquire_event.eq(1), "candidate_target"].item() == "right"


def test_transition_models_use_absolute_reward_distances(monkeypatch):
    def fake_fit(
        table, *, predictors, baseline,
        estimate_hessian_uncertainty=False, **kwargs,
    ):
        fitted = {
            "baseline": baseline,
            "predictors": tuple(predictors),
            "parameters": np.zeros(3 + len(predictors)),
            "predictor_center": np.zeros(len(predictors)),
            "predictor_scale": np.ones(len(predictors)),
            "converged": True,
            "n_events": int(table.event.sum()),
            "n_rows": len(table),
            "train_nll": 0.0,
        }
        if estimate_hessian_uncertainty:
            fitted.update(
                predictor_standard_error=np.full(len(predictors), 0.1),
                predictor_covariance=np.eye(len(predictors)) * 0.01,
                hessian_uncertainty_method="L-BFGS inverse-Hessian approximation",
            )
        return fitted

    monkeypatch.setattr(switch_lm.hazard_lm, "fit_discrete_time_hazard", fake_fit)
    result = switch_lm.fit_transition_models(
        {"risk_set": _risk_rows()}, baseline="weibull", n_jobs=1,
        model_type="pooled", estimate_hessian_uncertainty=True,
    )

    for process in ("switch", "loss", "acquisition"):
        predictors = result["fits"][process]["predictors"]
        assert "focal_target_reward_distance_deg" in predictors
        assert "other_target_reward_distance_deg" in predictors
        assert "reward_advantage_other_deg" not in predictors
        assert "reward_distance_gap_deg" not in predictors
    for process in ("switch", "loss"):
        predictors = result["fits"][process]["predictors"]
        assert "target_separation_deg" not in predictors
        assert "tracked_speed_deg_s" not in predictors
        assert "focal_reward_distance_x_history" not in predictors
        assert "other_reward_distance_x_history" not in predictors
        assert "accumulated_tracking_error_deg" not in predictors
        assert "reward_history_ewm" in predictors
    assert result["fits"]["acquisition"]["predictors"] == (
        "focal_target_reward_distance_deg",
        "other_target_reward_distance_deg",
        "target_visibility",
        "trial_time_s",
        "trial_progress",
        "reward_history_ewm",
    )
    assert result["fits"]["acquisition"]["n_rows"] == 4
    assert result["fits"]["acquisition"]["n_events"] == 1

    parameters = switch_lm.transition_parameter_table(result)
    assert parameters["standard_error"].eq(0.1).all()
    assert parameters[["ci_lower", "ci_upper"]].notna().all().all()
    groups = parameters.drop_duplicates("predictor").set_index("predictor")[
        "predictor_group"
    ]
    assert groups["focal_target_reward_distance_deg"] == "Reward-peak related"
    assert groups["lagged_tracking_error_deg"] == "Gaze related"
    assert groups["reward_history_ewm"] == "Other"

    aliases = parameters.drop_duplicates("predictor").set_index("predictor")[
        "predictor_label"
    ]
    expected_aliases = {
        "focal_target_reward_distance_deg": "Tracked<->RewPeak",
        "other_target_reward_distance_deg": "Untracked<->RewPeak",
        "lagged_tracking_error_deg": "lag_track_err",
        "other_gaze_distance_deg": "untracked<->gaze",
        "target_visibility": "coherence",
        "trial_time_s": "trial_time",
        "reward_history_ewm": "reward_history",
    }
    for predictor, label in expected_aliases.items():
        assert aliases[predictor] == label

    figure, axes, _ = switch_lm.plot_transition_parameters(result)
    assert len(axes.ravel()) == 3
    from matplotlib.collections import LineCollection, PathCollection
    assert all(
        any(isinstance(artist, LineCollection) for artist in axis.collections)
        for axis in axes.ravel()
    )
    plotted_labels = {
        tick.get_text() for axis in axes.ravel() for tick in axis.get_yticklabels()
    }
    assert set(expected_aliases.values()).issubset(plotted_labels)
    import matplotlib.pyplot as plt
    plt.close(figure)


def test_transition_gate_artifact_round_trip(tmp_path, monkeypatch):
    def fake_fit(table, *, predictors, baseline, **kwargs):
        return {
            "baseline": baseline,
            "predictors": tuple(predictors),
            "parameters": np.zeros(3 + len(predictors)),
            "predictor_center": np.zeros(len(predictors)),
            "predictor_scale": np.ones(len(predictors)),
            "converged": True,
            "n_events": int(table.event.sum()),
            "n_rows": len(table),
            "train_nll": 1.0,
        }

    monkeypatch.setattr(
        switch_lm.hazard_lm, "fit_discrete_time_hazard", fake_fit,
    )
    monkeypatch.setattr(
        switch_lm.hazard_lm, "predict_discrete_time_hazard",
        lambda model, table: (
            table.index.to_numpy(), np.full(len(table), 0.1),
        ),
    )
    result = switch_lm.fit_transition_models(
        {"risk_set": _risk_rows()}, baseline="weibull", n_jobs=1,
    )
    configuration = {
        "model_type": "pooled",
        "effect_group": ("day_id", "block"),
    }
    path = tmp_path / "transition_gate_kaki.joblib"
    switch_lm.save_transition_gate_artifact(
        result, path, animal="kaki", configuration=configuration,
    )

    loaded = switch_lm.load_transition_gate_artifact(
        path, expected_animal="kaki",
        expected_configuration=configuration,
    )
    assert loaded["schema"] == switch_lm.TRANSITION_GATE_ARTIFACT_SCHEMA
    assert loaded["risk_fingerprint"] == (
        switch_lm.transition_model_fingerprint(result)
    )
    assert set(loaded["fit_diagnostics"]["process"]) == {
        "switch", "loss", "acquisition",
    }
    assert loaded["fit_diagnostics"]["mean_probability"].eq(0.1).all()


def test_partial_acquisition_refit_preserves_other_models(monkeypatch):
    fit_calls = []

    def fake_fit(table, *, predictors, baseline, **kwargs):
        fit_calls.append(tuple(predictors))
        return {
            "baseline": baseline,
            "predictors": tuple(predictors),
            "parameters": np.zeros(3 + len(predictors)),
            "predictor_center": np.zeros(len(predictors)),
            "predictor_scale": np.ones(len(predictors)),
            "converged": True,
            "n_events": int(table.event.sum()),
            "n_rows": len(table),
            "train_nll": 0.0,
            "fit_call": len(fit_calls),
        }

    monkeypatch.setattr(switch_lm.hazard_lm, "fit_discrete_time_hazard", fake_fit)
    prepared = {"risk_set": _risk_rows()}
    original = switch_lm.fit_transition_models(
        prepared, baseline="weibull", n_jobs=1, model_type="pooled",
    )
    old_switch = original["fits"]["switch"]
    old_loss = original["fits"]["loss"]
    old_acquisition = original["fits"]["acquisition"]

    updated = switch_lm.fit_transition_models(
        prepared, baseline="weibull", n_jobs=1, model_type="pooled",
        processes=("acquisition",), existing_result=original,
    )

    assert len(fit_calls) == 4
    assert updated["last_refit_processes"] == ("acquisition",)
    assert set(updated["fits"]) == {"switch", "loss", "acquisition"}
    assert updated["fits"]["switch"] is old_switch
    assert updated["fits"]["loss"] is old_loss
    assert updated["fits"]["acquisition"] is not old_acquisition

    figure, axes, parameters = switch_lm.plot_transition_parameters(updated)
    assert len(axes.ravel()) == 3
    assert set(parameters.process) == {"switch", "loss", "acquisition"}
    import matplotlib.pyplot as plt
    plt.close(figure)


def test_two_stage_models_use_common_scaling_and_combine_days(monkeypatch):
    calls = []

    def fake_fit(
        table, *, predictors, baseline, predictor_center=None,
        predictor_scale=None, model_type=None, effect_group=None, **kwargs,
    ):
        day_number = int(str(table["day_id"].iloc[0])[-1])
        calls.append({
            "predictors": tuple(predictors),
            "center": np.asarray(predictor_center),
            "scale": np.asarray(predictor_scale),
            "model_type": model_type,
            "effect_group": effect_group,
        })
        return {
            "baseline": baseline,
            "predictors": tuple(predictors),
            "parameters": np.r_[
                np.zeros(3), np.full(len(predictors), 0.05 * day_number)
            ],
            "predictor_center": np.asarray(predictor_center),
            "predictor_scale": np.asarray(predictor_scale),
            "predictor_standard_error": np.full(len(predictors), 0.1),
            "hessian_uncertainty_method": "test Hessian",
            "converged": True,
            "n_events": int(table.event.sum()),
            "n_rows": len(table),
            "train_nll": 0.0,
        }

    monkeypatch.setattr(
        switch_lm.hazard_lm, "fit_discrete_time_hazard", fake_fit,
    )
    days = []
    for day_number in (1, 2, 3):
        day = _risk_rows().assign(day_id=f"kaki_2026.01.0{day_number}")
        day.loc[day.current_state.isin([1, 2]), ["switch_event", "loss_event"]] = 1
        days.append(day)
    days.append(
        _risk_rows().assign(
            day_id="kaki_2026.01.04", switch_event=0, loss_event=0,
            acquire_event=0, next_state=lambda table: table.current_state,
        )
    )
    prepared = {"kaki": {"risk_set": pd.concat(days, ignore_index=True)}}
    fitted = switch_lm.fit_two_stage_transition_models_by_animal(
        prepared,
        baseline={
            "switch": "weibull", "loss": "weibull",
            "acquisition": "loglogistic",
        },
        n_jobs=1, min_events_per_day=1, show_progress=False,
    )

    assert len(calls) == 9
    assert all(call["model_type"] == "random" for call in calls)
    assert all(call["effect_group"] == "block" for call in calls)
    assert all(call["center"].shape == call["scale"].shape for call in calls)
    summary = fitted["kaki"]["summary"]
    assert summary["n_days"].eq(3).all()
    assert summary["n_days_total"].eq(4).all()
    assert summary[["estimate_per_sd", "ci_lower", "ci_upper"]].notna().all().all()

    figure, axes, plotted = switch_lm.plot_two_stage_transition_parameters(
        fitted["kaki"]
    )
    assert len(axes.ravel()) == 3
    assert plotted["n_days"].eq(3).all()
    import matplotlib.pyplot as plt
    plt.close(figure)

    calls.clear()
    linear_fitted = switch_lm.fit_two_stage_transition_models_by_animal(
        prepared,
        baseline={
            "switch": "weibull", "loss": "weibull",
            "acquisition": "loglogistic",
        },
        n_jobs=1, min_events_per_day=1, show_progress=False,
        stage1_block_effect="linear",
    )
    assert len(calls) == 9
    assert all(call["model_type"] == "pooled" for call in calls)
    assert all(
        call["predictors"][-1] == "_two_stage_block_linear"
        for call in calls
    )
    assert (
        "_two_stage_block_linear"
        not in set(linear_fitted["kaki"]["summary"]["predictor"])
    )
    assert linear_fitted["kaki"]["stage1_block_effect"] == "linear"

    calls.clear()
    block_units = []
    for day_number in (1, 2):
        for block_number in (1, 2):
            focal_distance = float(2 * day_number + block_number)
            block = _risk_rows().assign(
                day_id=f"kaki_2026.02.0{day_number}", block=block_number,
                target_left_reward_distance_deg=focal_distance,
                focal_target_reward_distance_deg=focal_distance,
                tracked_target_reward_distance_deg=focal_distance,
            )
            block.loc[
                block.current_state.isin([1, 2]),
                ["switch_event", "loss_event"],
            ] = 1
            block_units.append(block)
    block_fitted = switch_lm.fit_two_stage_transition_models_by_block(
        {"kaki": {"risk_set": pd.concat(block_units, ignore_index=True)}},
        baseline={
            "switch": "weibull", "loss": "weibull",
            "acquisition": "loglogistic",
        },
        n_jobs=1, min_events_per_block=1, show_progress=False,
    )
    assert len(calls) == 12
    assert all(call["model_type"] == "pooled" for call in calls)
    assert all(
        "_two_stage_block_linear" not in call["predictors"]
        for call in calls
    )
    block_result = block_fitted["kaki"]
    assert block_result["inference_unit"] == "block"
    assert block_result["stage1_block_effect"] == "none"
    assert len(block_result["block_models"]) == 4
    assert block_result["summary"]["n_blocks"].eq(4).all()

    monkeypatch.setattr(
        switch_lm.hazard_lm, "predict_discrete_time_hazard",
        lambda fit, table: (
            table.index.to_numpy(), np.full(len(table), 0.01),
        ),
    )
    prediction_check = switch_lm.two_stage_block_prediction_table(
        block_result, n_elapsed_bins=2, confidence=0.90,
        n_bootstrap=50, random_state=1,
    )
    assert set(prediction_check["process"]) == {
        "switch", "loss", "acquisition",
    }
    assert prediction_check["n_blocks"].eq(4).all()
    assert prediction_check[[
        "prediction_ci_lower", "predicted_hazard_per_s",
        "prediction_ci_upper",
    ]].notna().all().all()
    prediction_figure, prediction_axes, _ = (
        switch_lm.plot_two_stage_block_predictions(
            block_result, n_elapsed_bins=2, confidence=0.90,
            n_bootstrap=50, random_state=1,
        )
    )
    assert len(prediction_axes.ravel()) == 3
    plt.close(prediction_figure)

    distance_check = (
        switch_lm.two_stage_block_reward_distance_prediction_table(
            block_result, n_distance_bins=2, confidence=0.90,
            n_bootstrap=50, random_state=1,
        )
    )
    assert set(distance_check["process"]) == {
        "switch", "loss", "acquisition",
    }
    assert distance_check[[
        "distance_deg", "prediction_ci_lower",
        "predicted_hazard_per_s", "prediction_ci_upper",
    ]].notna().all().all()
    distance_figure, distance_axes, _ = (
        switch_lm.plot_two_stage_block_reward_distance_predictions(
            block_result, n_distance_bins=2, confidence=0.90,
            n_bootstrap=50, random_state=1,
        )
    )
    assert len(distance_axes.ravel()) == 3
    plt.close(distance_figure)

    partial_check = (
        switch_lm.two_stage_block_reward_distance_partial_effect_table(
            block_result, n_points=5, distance_quantiles=(0, 1),
            confidence=0.90, n_bootstrap=50, random_state=1,
        )
    )
    assert partial_check.groupby("process").size().eq(5).all()
    assert partial_check[[
        "distance_deg", "prediction_ci_lower",
        "predicted_hazard_per_s", "prediction_ci_upper",
    ]].notna().all().all()
    partial_figure, partial_axes, _ = (
        switch_lm.plot_two_stage_block_reward_distance_partial_effects(
            block_result, n_points=5, distance_quantiles=(0, 1),
            confidence=0.90, n_bootstrap=50, random_state=1,
        )
    )
    assert len(partial_axes.ravel()) == 3
    plt.close(partial_figure)

    assisted_check = (
        switch_lm.two_stage_block_reward_distance_assisted_data_table(
            block_result, n_distance_bins=2, confidence=0.90,
            n_bootstrap=50, random_state=1,
        )
    )
    assert set(assisted_check["process"]) == {
        "switch", "loss", "acquisition",
    }
    assert assisted_check[[
        "raw_observed_hazard_per_s", "adjusted_observed_hazard_per_s",
        "adjusted_ci_lower", "adjusted_ci_upper",
    ]].notna().all().all()
    assisted_figure, assisted_axes, assisted_table = (
        switch_lm.plot_two_stage_block_reward_distance_assisted_partial_effects(
            block_result, n_distance_bins=2, n_points=5,
            distance_quantiles=(0, 1), confidence=0.90,
            n_bootstrap=50, random_state=1, show_raw=False,
            adjusted_color="0.45", show_titles=False, show_legend=False,
            remove_top_right_spines=True, middle_xlabel_only=True,
        )
    )
    assert len(assisted_axes.ravel()) == 3
    assert not assisted_figure.legends
    assert all(not axis.get_title() for axis in assisted_axes.ravel())
    assert [axis.get_xlabel() for axis in assisted_axes.ravel()] == [
        "", "Focal target <-> reward peak (deg)", "",
    ]
    assert all(
        not axis.spines[side].get_visible()
        for axis in assisted_axes.ravel() for side in ("top", "right")
    )
    assert set(assisted_table["table_kind"]) == {
        "empirical_points", "partial_curve",
    }
    plt.close(assisted_figure)

    figure, axes, plotted = switch_lm.plot_two_stage_transition_parameters(
        block_result
    )
    assert len(axes.ravel()) == 3
    assert plotted["n_units"].eq(4).all()
    plt.close(figure)

    with matplotlib.rc_context({"font.size": 18}):
        export_figure, export_axes, export_table = (
            switch_lm.plot_selected_animals(
                switch_lm.plot_two_stage_transition_parameters,
                {"kaki": block_result, "lychee": block_result},
                animals=("kaki", "lychee"), layout="overlay",
                overlay_y_separation=0.3, confidence=0.90,
                show_sample_sizes=False, show_legend=False,
                predictor_labels={
                    "focal_target_reward_distance_deg": "TT <-> Rew",
                },
                group_labels={"Reward-peak related": "Reward-peak"},
            )
        )
    assert export_table["confidence"].eq(0.90).all()
    assert all(axis.get_legend() is None for axis in export_axes.ravel())
    assert all(
        "(n=" not in label.get_text()
        for label in export_axes.ravel()[0].get_yticklabels()
    )
    export_tick_labels = export_axes.ravel()[0].get_yticklabels()
    assert export_tick_labels[0].get_text() == "REWARD-PEAK"
    assert export_tick_labels[0].get_fontsize() == 18
    assert any(label.get_text() == "TT <-> Rew" for label in export_tick_labels)
    scatter_y = np.concatenate([
        np.asarray(collection.get_offsets())[:, 1]
        for collection in export_axes.ravel()[0].collections
        if hasattr(collection, "get_offsets")
        and len(collection.get_offsets())
    ])
    assert np.any(~np.isclose(scatter_y, np.round(scatter_y)))
    for axis in export_axes.ravel():
        for collection in axis.collections:
            if isinstance(collection, LineCollection):
                assert collection.get_transform() == axis.transData
            elif isinstance(collection, PathCollection):
                assert collection.get_offset_transform() == axis.transData
    plt.close(export_figure)

    shared_figure, shared_axes, shared_table = (
        switch_lm.plot_two_stage_transition_parameters(
            block_result,
            show_sample_sizes=False,
            show_legend=False,
            predictor_groups=("Reward-peak related", "Gaze related"),
            show_group_labels=False,
            shared_predictor_labels=True,
        )
    )
    shared_axes = shared_axes.ravel()
    assert set(shared_table["predictor_group"]) == {
        "Reward-peak related", "Gaze related",
    }
    first_labels = [
        label.get_text() for label in shared_axes[0].get_yticklabels()
        if label.get_visible()
    ]
    assert first_labels == [
        "Tracked<->RewPeak", "Untracked<->RewPeak",
        "lag_track_err", "untracked<->gaze",
    ]
    assert all(
        not any(label.get_visible() for label in axis.get_yticklabels())
        for axis in shared_axes[1:]
    )
    plt.close(shared_figure)


def test_multi_animal_fitter_flattens_tasks_and_warm_starts_partial_refits(
    monkeypatch,
):
    fit_calls = []

    def fake_fit(table, *, predictors, baseline, initial_fit=None, **kwargs):
        fit_calls.append((tuple(predictors), initial_fit))
        return {
            "baseline": baseline,
            "predictors": tuple(predictors),
            "parameters": np.zeros(3 + len(predictors)),
            "predictor_center": np.zeros(len(predictors)),
            "predictor_scale": np.ones(len(predictors)),
            "converged": True,
            "n_events": int(table.event.sum()),
            "n_rows": len(table),
            "train_nll": 0.0,
            "warm_started": initial_fit is not None,
        }

    monkeypatch.setattr(switch_lm.hazard_lm, "fit_discrete_time_hazard", fake_fit)
    prepared = {
        "kaki": {"risk_set": _risk_rows()},
        "lychee": {"risk_set": _risk_rows()},
    }
    original = switch_lm.fit_transition_models_by_animal(
        prepared, baseline="weibull", n_jobs=6, model_type="pooled",
    )
    assert len(fit_calls) == 6
    assert all(initial_fit is None for _, initial_fit in fit_calls)
    old_switch = {animal: model["fits"]["switch"] for animal, model in original.items()}
    old_loss = {animal: model["fits"]["loss"] for animal, model in original.items()}

    fit_calls.clear()
    updated = switch_lm.fit_transition_models_by_animal(
        prepared, baseline="weibull", n_jobs=6, model_type="pooled",
        processes=("acquisition",), existing_results=original,
    )
    assert len(fit_calls) == 2
    assert all(initial_fit is not None for _, initial_fit in fit_calls)
    for animal, model in updated.items():
        assert model["fits"]["switch"] is old_switch[animal]
        assert model["fits"]["loss"] is old_loss[animal]
        assert model["fits"]["acquisition"]["warm_started"]
        assert model["last_refit_processes"] == ("acquisition",)


def test_partial_refit_rejects_a_changed_risk_set(monkeypatch):
    def fake_fit(table, *, predictors, baseline, **kwargs):
        return {
            "baseline": baseline,
            "predictors": tuple(predictors),
            "parameters": np.zeros(3 + len(predictors)),
            "predictor_center": np.zeros(len(predictors)),
            "predictor_scale": np.ones(len(predictors)),
            "converged": True,
            "n_events": int(table.event.sum()),
            "n_rows": len(table),
            "train_nll": 0.0,
        }

    monkeypatch.setattr(switch_lm.hazard_lm, "fit_discrete_time_hazard", fake_fit)
    original = switch_lm.fit_transition_models(
        {"risk_set": _risk_rows()}, baseline="weibull", n_jobs=1,
        model_type="pooled",
    )
    changed = _risk_rows().iloc[:-1].copy()

    import pytest
    with pytest.raises(ValueError, match="different transition risk set"):
        switch_lm.fit_transition_models(
            {"risk_set": changed}, baseline="weibull", n_jobs=1,
            model_type="pooled", processes=("acquisition",),
            existing_result=original,
        )


def test_partial_refit_accepts_legacy_bundle_without_warm_start(monkeypatch):
    received_initial_fits = []

    def fake_fit(table, *, predictors, baseline, initial_fit=None, **kwargs):
        received_initial_fits.append(initial_fit)
        return {
            "baseline": baseline,
            "predictors": tuple(predictors),
            "parameters": np.zeros(3 + len(predictors)),
            "predictor_center": np.zeros(len(predictors)),
            "predictor_scale": np.ones(len(predictors)),
            "converged": True,
            "n_events": int(table.event.sum()),
            "n_rows": len(table),
            "train_nll": 0.0,
            "warm_started": initial_fit is not None,
        }

    monkeypatch.setattr(switch_lm.hazard_lm, "fit_discrete_time_hazard", fake_fit)
    original = switch_lm.fit_transition_models(
        {"risk_set": _risk_rows()}, baseline="weibull", n_jobs=1,
        model_type="pooled",
    )
    legacy = dict(original)
    legacy["schema"] = "sm3-transition-models-v2"
    legacy.pop("acquisition_risk_set")
    preserved_switch = legacy["fits"]["switch"]

    updated = switch_lm.fit_transition_models(
        {"risk_set": _risk_rows()}, baseline="weibull", n_jobs=1,
        model_type="pooled", processes=("acquisition",),
        existing_result=legacy,
    )
    assert updated["schema"] == "sm3-transition-models-v3"
    assert updated["fits"]["switch"] is preserved_switch
    assert received_initial_fits[-1] is None
    assert not updated["fits"]["acquisition"]["warm_started"]


def test_day_bootstrap_caches_replicates_and_plots_intervals(monkeypatch, tmp_path):
    fit_calls = []

    def fake_fit(table, *, predictors, baseline, initial_fit=None, **kwargs):
        fit_calls.append((len(table), initial_fit))
        offset = 0.01 * len(fit_calls)
        return {
            "baseline": baseline,
            "predictors": tuple(predictors),
            "parameters": np.r_[np.zeros(3), np.full(len(predictors), offset)],
            "predictor_center": np.zeros(len(predictors)),
            "predictor_scale": np.ones(len(predictors)),
            "converged": True,
            "n_events": int(table.event.sum()),
            "n_rows": len(table),
            "train_nll": 0.0,
            "warm_started": initial_fit is not None,
        }

    monkeypatch.setattr(
        switch_lm.hazard_lm, "fit_discrete_time_hazard", fake_fit,
    )
    day_one = _risk_rows()
    day_two = _risk_rows().assign(day_id="kaki_2026.01.02")
    risk = pd.concat([day_one, day_two], ignore_index=True)
    prepared = {
        "kaki": {"risk_set": risk},
        "lychee": {"risk_set": risk.assign(
            day_id=lambda table: table.day_id.str.replace("kaki", "lychee")
        )},
    }
    original = switch_lm.fit_transition_models_by_animal(
        prepared, baseline="weibull", n_jobs=2, model_type="pooled",
    )
    fit_calls.clear()
    bootstrap = switch_lm.bootstrap_transition_parameters_by_animal(
        prepared, original, n_bootstrap=3, n_jobs=2, random_state=7,
        cache_dir=tmp_path,
    )
    assert bootstrap.bootstrap.nunique() == 3
    assert set(bootstrap.animal) == {"kaki", "lychee"}
    assert len(fit_calls) == 18
    assert all(initial_fit is not None for _, initial_fit in fit_calls)

    fit_calls.clear()
    resumed = switch_lm.bootstrap_transition_parameters_by_animal(
        prepared, original, n_bootstrap=3, n_jobs=2, random_state=7,
        cache_dir=tmp_path,
    )
    assert fit_calls == []
    assert len(resumed) == len(bootstrap)

    kaki_bootstrap = bootstrap.loc[bootstrap.animal.eq("kaki")]
    figure, axes, summary = switch_lm.plot_transition_parameter_bootstrap(
        original["kaki"], kaki_bootstrap,
    )
    assert len(axes.ravel()) == 3
    assert summary[["ci_lower", "ci_upper"]].notna().all().all()
    import matplotlib.pyplot as plt
    plt.close(figure)

    by_animal = {
        animal: bootstrap.loc[bootstrap.animal.eq(animal)].copy()
        for animal in prepared
    }
    figure, axes, summary = switch_lm.plot_selected_animals(
        switch_lm.plot_transition_parameter_bootstrap,
        original, by_animal, animals=("kaki", "lychee"), layout="overlay",
    )
    assert len(axes.ravel()) == 3
    assert set(summary.animal) == {"kaki", "lychee"}
    plt.close(figure)


def test_candidate_predictions_preserve_one_exposure_per_interval():
    table = pd.DataFrame({
        "acquisition_risk_row_id": [0, 0],
        "plot_group": ["all", "all"],
        "elapsed_s": [0.2, 0.2],
        "exposure_s": [0.02, 0.02],
        "event": [0, 1],
        "predicted_probability": [0.1, 0.2],
    })
    collapsed = switch_lm._collapse_acquisition_candidate_predictions(table)
    assert len(collapsed) == 1
    assert np.isclose(collapsed.exposure_s.item(), 0.02)
    assert collapsed.event.item() == 1
    assert np.isclose(collapsed.predicted_probability.item(), 1 - 0.9 * 0.8)


def test_animal_overlay_keeps_one_reference_line_and_unions_axis_limits():
    import matplotlib.pyplot as plt

    def plotter(value):
        figure, axis = plt.subplots()
        axis.axvline(0, color="0.25")
        axis.scatter([value], [1.0])
        return figure, axis, pd.DataFrame({"value": [value]})

    figure, axis, _ = switch_lm.plot_selected_animals(
        plotter,
        {"kaki": 1.0, "lychee": 10.0},
        animals=("kaki", "lychee"),
        layout="overlay",
    )
    assert len(axis.lines) == 1
    assert np.allclose(axis.lines[0].get_xdata(), [0, 0])
    assert axis.get_xlim()[0] <= 1.0
    assert axis.get_xlim()[1] >= 10.0
    plt.close(figure)
