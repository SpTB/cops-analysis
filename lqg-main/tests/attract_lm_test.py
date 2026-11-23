from pathlib import Path
import sys

import pytest
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba


NOTEBOOK_DIR = Path(__file__).resolve().parents[1] / "notebooks"
sys.path.insert(0, str(NOTEBOOK_DIR))

import attract_lm
import gain_recovery
import latency_sensitivity
import pup_trans


def test_latency_sensitivity_grid_has_four_points_and_eight_windows():
    specifications = latency_sensitivity.make_latency_specifications(
        offsets_ms=(-25, 0, 25, 50),
        spreads_ms=(0, 25, 50, 75, 100),
    )
    assert len(specifications) == 12
    points = specifications.loc[specifications["family"].eq("offset")]
    windows = specifications.loc[specifications["family"].eq("spread")]
    assert points["latency_offset_ms"].tolist() == [-25, 0, 25, 50]
    assert set(windows["latency_spread_ms"]) == {25, 50, 75, 100}
    assert set(windows["spread_weighting"]) == {"uniform", "gaussian"}
    assert not windows.duplicated(
        ["latency_spread_ms", "spread_weighting"]
    ).any()


def test_linear_gain_coherence_uses_tracked_as_reference(tmp_path):
    n_events = 72
    angle = np.linspace(0, 2 * np.pi, n_events, endpoint=False)
    coherence = np.tile((0.2, 0.5, 0.8), n_events // 3)
    locations = {
        "tracked": np.c_[1.2 + 0.1 * np.sin(angle), 0.2 * np.cos(angle)],
        "other": np.c_[-0.9 + 0.1 * np.cos(angle), 0.5 + 0.1 * np.sin(angle)],
        "reward": np.c_[0.3 + 0.1 * np.sin(angle), 1.1 + 0.1 * np.cos(angle)],
        "center": np.zeros((n_events, 2)),
    }
    coherence_z = (coherence - coherence.mean()) / coherence.std()
    logits = np.c_[
        np.zeros(n_events),
        -0.4 - 0.5 * coherence_z,
        -0.2 + 0.7 * coherence_z,
        -0.8 - 0.3 * coherence_z,
    ]
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    endpoints = np.einsum(
        "nk,nkd->nd", weights,
        np.stack([locations[name] for name in attract_lm._DYNAMIC_ATTRACTORS], axis=1),
    )
    events = pd.DataFrame({
        "start_x": np.zeros(n_events), "start_y": np.zeros(n_events),
        "end_x": endpoints[:, 0] + 0.005 * np.sin(3 * angle),
        "end_y": endpoints[:, 1] + 0.005 * np.cos(3 * angle),
        "targetVisibility": coherence,
        "transition_type": "maintain",
        "day_id": np.repeat(("day_1", "day_2", "day_3"), n_events // 3),
        "animal": "kaki",
        "date": np.repeat(("day_1", "day_2", "day_3"), n_events // 3),
        "block": np.tile(np.repeat((1, 2), 12), 3),
        "trial": np.tile(np.repeat(np.arange(1, 13), 2), 3),
        "event_id": np.arange(n_events),
        "start_time_s": np.tile(np.arange(n_events // 3) * 0.1, 3),
        "end_time_s": np.tile(np.arange(n_events // 3) * 0.1 + 0.02, 3),
        "start_state": 1,
        "start_index": np.arange(n_events),
    })
    for name, values in locations.items():
        events[f"{name}_x"] = values[:, 0]
        events[f"{name}_y"] = values[:, 1]
        events[f"dynamic_distance_{name}_deg"] = np.linalg.norm(values, axis=1)

    fit = attract_lm._fit_dynamic_linear_gain_one(
        events, coherence_moderation=True,
    )
    assert fit["endpoint_model"] == "linear_gain_coherence"
    assert fit["reference_attractor"] == "tracked"
    assert fit["n_parameters"] == 11
    gamma_names = {
        name for name in fit["parameter_lookup"]
        if name.startswith("gamma_coherence_sd_")
    }
    assert gamma_names == {
        "gamma_coherence_sd_other", "gamma_coherence_sd_reward",
        "gamma_coherence_sd_center",
    }
    assert "gamma_coherence_sd_tracked" not in fit["parameter_lookup"]
    squared, nll, sample_weight = attract_lm._predict_dynamic_linear_gain(
        events, fit, "saccade",
    )
    assert np.isfinite(squared).all()
    assert np.isfinite(nll).all()
    assert np.isfinite(sample_weight).all()
    comparison = attract_lm.fit_dynamic_stay_gain_comparison(
        events, models=("linear_gain_coherence",), n_jobs=1,
    )
    assert list(comparison["comparison"]["model"]) == [
        "linear_gain_coherence"
    ]
    assert set(comparison["cv_fits"]["linear_gain_coherence"]) == {
        "day_1", "day_2", "day_3",
    }
    figure, axes = attract_lm.plot_dynamic_stay_gain_parameters(
        comparison, model_name="linear_gain_coherence",
    )
    assert len(axes) == 4
    assert axes[2].get_title() == "Coherence moderation vs tracked"
    assert [tick.get_text() for tick in axes[2].get_xticklabels()] == [
        "other", "reward", "center",
    ]
    plt.close(figure)

    two_stage = attract_lm.fit_dynamic_stay_gain_comparison(
        events, models=("linear_gain_coherence",), model_type="2-stage",
        within_unit_folds=2, min_saccades_per_unit=20,
        min_trials_per_unit=5, n_jobs=1,
    )
    assert two_stage["config"]["model_type"] == "2-stage"
    assert two_stage["config"]["stage_one_unit"] == "day"
    assert two_stage["parameter_summary"]["n_units"].eq(3).all()
    assert len(two_stage["unit_fits"]["linear_gain_coherence"]) == 3
    saved_path = tmp_path / "dynamic_stay_gain_kaki_test.joblib"
    joblib.dump(two_stage, saved_path)
    saved, references, saved_events, manifest = (
        gain_recovery.load_two_stage_reference_models(
            tmp_path, ("kaki",), model_name="linear_gain_coherence",
        )
    )
    assert saved["kaki"]["config"]["stage_one_unit"] == "day"
    assert references["kaki"]["coefficient_source"].startswith(
        "sample-weighted day"
    )
    assert len(saved_events["kaki"]) == len(two_stage["events"])
    assert manifest.loc[0, "n_stage_one_units"] == 3
    figure, axes = attract_lm.plot_dynamic_stay_gain_parameters(
        two_stage, model_name="linear_gain_coherence",
    )
    assert len(axes) == 4
    plt.close(figure)
    gain_specifications = {
        "constant_full": {
            "form": "constant",
            "active_attractors": attract_lm._DYNAMIC_ATTRACTORS,
            "coherence_moderation": True,
        },
        "constant_no_reward": {
            "form": "constant",
            "active_attractors": ("tracked", "other", "center"),
            "coherence_moderation": True,
        },
        "linear_full": {
            "form": "linear",
            "active_attractors": attract_lm._DYNAMIC_ATTRACTORS,
            "coherence_moderation": True,
        },
        "linear_no_reward": {
            "form": "linear",
            "active_attractors": ("tracked", "other", "center"),
            "coherence_moderation": True,
        },
    }
    gain_models = attract_lm.fit_two_stage_dynamic_gain_models(
        events, model_specifications=gain_specifications,
        within_unit_folds=2, min_saccades_per_unit=20,
        min_trials_per_unit=5, n_jobs=1,
    )
    assert gain_models["schema"] == "two-stage-dynamic-gain-v1"
    assert set(gain_models["fits"]) == set(gain_specifications)
    assert "beta_linear_per_deg_reward" not in set(
        gain_models["fits"]["constant_full"]["parameter_lookup"]
    )
    assert "alpha_reward" not in set(
        gain_models["fits"]["linear_no_reward"]["parameter_lookup"]
    )
    extended_gain_models = attract_lm.fit_two_stage_dynamic_gain_models(
        gain_models["events"],
        model_specifications={
            **gain_specifications,
            "constant_full_gaussian_mixture": {
                "form": "constant",
                "active_attractors": attract_lm._DYNAMIC_ATTRACTORS,
                "coherence_moderation": True,
                "error_model": "gaussian_mixture",
            },
        },
        within_unit_folds=2, min_saccades_per_unit=20,
        min_trials_per_unit=5, n_jobs=1,
        existing_result=gain_models,
    )
    assert set(extended_gain_models["fits"]) == {
        *gain_specifications, "constant_full_gaussian_mixture",
    }
    mixture_fit = extended_gain_models["fits"][
        "constant_full_gaussian_mixture"
    ]
    assert mixture_fit["error_model"] == "gaussian_mixture"
    assert mixture_fit["sigma_tail_deg"] > mixture_fit["sigma_core_deg"]
    assert extended_gain_models["unit_scores"].groupby("model").size().eq(3).all()
    assert extended_gain_models["comparison"]["model"].nunique() == 5
    mixture_bias_check = attract_lm.dynamic_tracking_bias_posterior_predictive(
        extended_gain_models,
        model_name="constant_full_gaussian_mixture",
        n_simulations=2, n_distance_bins=3, n_coherence_bins=3,
        cross_validated=False, two_stage_prediction="integrated",
    )
    mixture_events = mixture_bias_check["event_predictions"]
    assert mixture_events["predictive_tail_probability"].gt(0).all()
    assert (
        mixture_events["predictive_sigma_tail_deg"]
        > mixture_events["predictive_sigma_core_deg"]
    ).all()
    gain_bias_check = attract_lm.dynamic_tracking_bias_posterior_predictive(
        gain_models, model_name="constant_full", n_simulations=5,
        n_distance_bins=3, n_coherence_bins=3, cross_validated=False,
        two_stage_prediction="integrated",
    )
    assert gain_bias_check["prediction_mode"] == (
        "stage-two-integrated-predictions"
    )
    assert gain_bias_check["event_predictions"][
        "prediction_source"
    ].eq("stage-two:integrated-unit-predictions").all()
    assert gain_bias_check["binned_by_coherence"][
        "coherence_bin"
    ].nunique() == 3
    assert {
        "observed_tracking_error_deg",
        "deterministic_tracking_error_deg",
        "simulated_mean_tracking_error_deg",
        "tracking_error_ci_lower", "tracking_error_ci_upper",
    }.issubset(gain_bias_check["binned_by_coherence"].columns)
    figure, axes = (
        attract_lm.plot_dynamic_tracking_error_posterior_predictive(
            gain_bias_check, stratify_by_coherence=True,
        )
    )
    assert len(axes) == 4
    assert axes[1].get_ylabel() == "Tracking error (deg)"
    assert axes[1].get_title() == "All coherence levels"
    assert axes[2].get_title() == "Conditioned on coherence"
    plt.close(figure)
    figure, axes, residual_result = (
        attract_lm.plot_dynamic_tracking_residual_distributions(
            gain_bias_check, bins=12,
        )
    )
    assert len(axes) == 2
    assert residual_result["summary"]["component"].tolist() == [
        "radial", "tangential",
    ]
    assert residual_result["summary"][
        "model_implied_sd_deg"
    ].gt(0).all()
    assert {
        "radial_residual_deg", "tangential_residual_deg",
        "predictive_sigma_deg",
    }.issubset(residual_result["components"].columns)
    plt.close(figure)
    for condition in ("coherence", "reward_distance"):
        figure, axes, conditional_result = (
            attract_lm.plot_dynamic_tracking_residuals_by_condition(
                gain_bias_check, condition=condition, n_distance_bins=3,
            )
        )
        assert axes.shape == (2, 2)
        assert conditional_result["condition"] == condition
        assert set(conditional_result["summary"]["component"]) == {
            "radial", "tangential",
        }
        assert conditional_result["summary"][
            "model_implied_sd_deg"
        ].gt(0).all()
        plt.close(figure)
    figure, axes, animal_residuals = (
        attract_lm.plot_animals_dynamic_tracking_residuals_by_condition(
            {"kaki": gain_bias_check, "lychee": gain_bias_check},
            animals=("kaki", "lychee"), condition="coherence",
        )
    )
    assert axes.shape == (2, 2)
    assert set(animal_residuals) == {"kaki", "lychee"}
    assert len(axes[0, 0].lines) >= 3  # two animals plus zero expectation
    assert len(axes[1, 0].lines) == 4  # observed/model for both animals
    plt.close(figure)
    generator_comparison = (
        attract_lm.compare_dynamic_tracking_error_residual_generators(
            gain_bias_check, n_draws=2000, random_state=9,
        )
    )
    assert generator_comparison["summary"]["generator"].tolist() == [
        "observed", "gaussian", "empirical",
    ]
    assert set(generator_comparison["binned"].columns).issuperset({
        "observed_error_deg", "gaussian_error_deg", "empirical_error_deg",
    })
    figure, axes = (
        attract_lm.plot_dynamic_tracking_error_residual_generators(
            generator_comparison, bins=12,
        )
    )
    assert len(axes) == 4
    assert axes[3].get_title() == "Mean error by reward distance"
    plt.close(figure)
    mixture_fit = attract_lm.fit_two_stage_dynamic_gain_gaussian_mixture(
        gain_models, model_name="constant_full", n_jobs=1,
    )
    assert mixture_fit["schema"] == (
        "two-stage-dynamic-gain-gaussian-mixture-v1"
    )
    assert mixture_fit["unit_scores"]["sigma_tail_deg"].gt(
        mixture_fit["unit_scores"]["sigma_core_deg"]
    ).all()
    assert mixture_fit["unit_scores"]["tail_probability"].between(
        0, 0.5
    ).all()
    assert len(mixture_fit["unit_fits"][
        "constant_full_gaussian_mixture"
    ]) == 3
    mixture_comparison = (
        attract_lm.compare_dynamic_tracking_error_gaussian_mixture(
            gain_models, mixture_fit, model_name="constant_full",
            n_draws=2000, n_distance_bins=3, random_state=10,
        )
    )
    assert mixture_comparison["summary"]["generator"].tolist() == [
        "observed", "gaussian", "gaussian_mixture",
    ]
    figure, axes = (
        attract_lm.plot_dynamic_tracking_error_residual_generators(
            mixture_comparison, bins=12,
        )
    )
    assert len(axes) == 4
    plt.close(figure)
    figure, axes = attract_lm.plot_dynamic_tracking_bias_decomposition(
        gain_bias_check, stratify_by_coherence=True,
    )
    assert len(axes) == 3
    plt.close(figure)
    tracking_quality = attract_lm.summarize_two_stage_dynamic_gain_fit(
        gain_models, "constant_full",
    )
    assert tracking_quality["summary"].loc[0, "model"] == "constant_full"
    assert tracking_quality["summary"].loc[0, "n_complete_cv_units"] == 3
    assert np.isfinite(tracking_quality["summary"].loc[0, "cv_r2_2d"])
    assert np.isfinite(
        tracking_quality["summary"].loc[0, "cv_rmse_2d_deg"]
    )
    assert tracking_quality["units"]["complete_cv_coverage"].all()
    tracking_predictions = attract_lm.two_stage_gain_prediction_table(
        gain_models, "constant_full", prediction_mode="heldout",
        show_progress=False,
    )
    figure, axes, prediction_summary = (
        attract_lm.plot_gain_predictions_vs_observed(
            tracking_predictions, gridsize=8,
        )
    )
    assert len(axes) == 3
    assert prediction_summary.loc[0, "r2_2d"] == pytest.approx(
        tracking_quality["summary"].loc[0, "cv_r2_2d"]
    )
    plt.close(figure)
    mean_comparison = attract_lm.gain_mean_prediction_comparison(
        tracking_predictions, confidence=0.90, n_bootstrap=30,
        random_state=4,
    )
    assert set(mean_comparison["differences"]["variable"]) == {
        "horizontal", "vertical", "amplitude",
    }
    assert mean_comparison["config"]["bootstrap_unit"] == "unit_id"
    figure, axis, mean_differences = (
        attract_lm.plot_gain_mean_prediction_comparison(mean_comparison)
    )
    assert len(axis.lines) >= 3
    assert len(mean_differences) == 3
    plt.close(figure)
    assert attract_lm.resolve_selected_animals(
        "both", {"kaki": None, "lychee": None}
    ) == ("kaki", "lychee")
    assert attract_lm.resolve_selected_animals(
        ("lychee", "kaki"), {"kaki": None, "lychee": None}
    ) == ("lychee", "kaki")
    figure, axes, animal_differences = (
        attract_lm.plot_animal_gain_mean_prediction_comparisons({
            "kaki": mean_comparison, "lychee": mean_comparison,
        })
    )
    assert len(axes) == 3
    assert [axis.get_title() for axis in axes] == [
        "Horizontal displacement", "Vertical displacement", "Expected amplitude",
    ]
    assert animal_differences["animal"].tolist() == [
        "kaki", "kaki", "kaki", "lychee", "lychee", "lychee",
    ]
    plt.close(figure)
    correlations = attract_lm.gain_prediction_correlations(
        tracking_predictions, confidence=0.90, n_bootstrap=30,
        random_state=5,
    )
    assert set(correlations["correlations"]["variable"]) == {
        "horizontal", "vertical", "amplitude",
    }
    assert correlations["correlations"]["pearson_r"].between(-1, 1).all()
    assert len(correlations["unit_correlations"]) == 9
    assert correlations["correlations"]["n_units"].eq(3).all()
    figure, axes, correlation_table = (
        attract_lm.plot_animal_gain_prediction_correlations({
            "kaki": correlations, "lychee": correlations,
        })
    )
    assert len(axes) == 3
    assert [axis.get_title() for axis in axes] == [
        "Horizontal displacement", "Vertical displacement", "Expected amplitude",
    ]
    assert all(len(axis.patches) == 0 for axis in axes)
    assert all(axis.collections for axis in axes)
    assert len(correlation_table) == 6
    plt.close(figure)
    assert attract_lm._rice_mean_amplitude(
        np.array([0.0]), np.array([0.0]), np.array([2.0])
    )[0] == pytest.approx(2.0 * np.sqrt(np.pi / 2.0))
    assert np.isfinite(tracking_predictions["residual_sigma_deg"]).all()
    predictive_check = attract_lm.gain_posterior_predictive_quantiles(
        tracking_predictions, n_simulations=20, confidence=0.90,
        random_state=7,
        quantile_probabilities=np.linspace(0.1, 0.9, 9),
    )
    assert set(predictive_check["dispersion"]["variable"]) == {
        "horizontal", "vertical", "amplitude",
    }
    assert np.isfinite(
        predictive_check["dispersion"][
            "sd_ratio_predicted_to_observed"
        ]
    ).all()
    figure, axes, dispersion = (
        attract_lm.plot_gain_posterior_predictive_quantiles(
            predictive_check
        )
    )
    assert len(axes) == 3
    assert len(dispersion) == 3
    plt.close(figure)
    figure, axes, selected_trial = (
        attract_lm.plot_gain_single_trial_predictions(
            tracking_predictions=tracking_predictions,
            episode_type="tracking", random_state=3,
        )
    )
    assert len(axes) == 3
    assert selected_trial["trial"].nunique() == 1
    assert selected_trial["prediction_source"].eq("tracking").all()
    plt.close(figure)
    gain_comparison = attract_lm.compare_two_stage_dynamic_attractor_models(
        gain_models, n_bootstrap=20,
    )
    assert len(gain_comparison["pairwise"]) == 6
    figure, axis = attract_lm.plot_dynamic_gain_model_comparison(gain_models)
    assert len(axis.patches) == 3
    assert axis.get_ylabel().startswith("Δ held-out NLL")
    reference = gain_models["comparison"].sort_values(
        "weighted_nll_per_saccade"
    ).iloc[0]["model"]
    assert reference not in {
        tick.get_text().replace("\n", "_") for tick in axis.get_xticklabels()
    }
    plt.close(figure)
    figure, axes = attract_lm.plot_dynamic_gain_parameters(
        gain_models, "linear_full",
    )
    assert len(axes) == 4
    np.testing.assert_allclose(axes[0].collections[-1].get_facecolors(), [
        to_rgba("#56B4E9"), to_rgba("#D55E00"),
        to_rgba("#00A651"), to_rgba("#EC008C"),
    ])
    plt.close(figure)
    figure, axes = attract_lm.plot_dynamic_gain_parameters(
        gain_models, "linear_full", strength_scale="pull_deg",
        strength_style="bars", panels=("weights",),
    )
    assert axes[0].get_title() == "Absolute pull"
    assert axes[0].get_ylabel() == "Model-attributed pull (deg per saccade)"
    assert len(axes[0].patches) == 4
    assert [patch.get_facecolor() for patch in axes[0].patches] == pytest.approx([
        to_rgba("#56B4E9", alpha=0.8),
        to_rgba("#D55E00", alpha=0.8),
        to_rgba("#00A651", alpha=0.8),
        to_rgba("#EC008C", alpha=0.8),
    ])
    assert any(
        getattr(container, "errorbar", None) is not None
        for container in axes[0].containers
    )
    plt.close(figure)
    baseline_fit = gain_models["fits"]["linear_full"]
    native = gain_recovery.mean_attractor_weights(
        events, baseline_fit, model_name="linear_gain_coherence",
    )
    fake_weights = pd.DataFrame([
        {
            "specification": specification, "attractor": attractor,
            "native_weight": value, "common_design_weight": np.nan,
        }
        for specification in ("geometry_a", "geometry_b")
        for attractor, value in native.items()
    ])
    rebased = latency_sensitivity.set_common_geometry_baseline(
        {
            "schema": "dynamic-latency-sensitivity-fit-v1",
            "animal": "kaki",
            "fits": {
                "geometry_a": baseline_fit, "geometry_b": baseline_fit,
            },
            "weights": fake_weights,
            "config": {
                "model_name": "linear_gain_coherence",
                "weighting": "saccade",
            },
        },
        {
            "schema": "dynamic-latency-sensitivity-events-v1",
            "animal": "kaki",
            "events": {"geometry_a": events, "geometry_b": events},
        },
        "geometry_b",
    )
    assert rebased["config"]["common_geometry_specification"] == "geometry_b"
    assert np.allclose(
        rebased["weights"]["native_weight"],
        rebased["weights"]["common_design_weight"],
    )
    base_units = gain_models["unit_parameters"].loc[
        lambda frame: frame["model"].eq("linear_full")
    ].copy()
    latency_units = pd.concat([
        base_units.assign(specification=specification)
        for specification in (
            "spread_25ms_uniform", "spread_25ms_gaussian",
        )
    ], ignore_index=True)
    fit_quality = latency_sensitivity.compare_latency_fit_quality(
        {
            "schema": "dynamic-latency-sensitivity-fit-v1",
            "animal": "kaki",
            "fits": {
                "spread_25ms_uniform": baseline_fit,
                "spread_25ms_gaussian": baseline_fit,
            },
            "unit_parameters": latency_units,
            "config": {
                "model_name": "linear_gain_coherence",
                "stage_one_unit": "day", "weighting": "saccade",
            },
        },
        {
            "schema": "dynamic-latency-sensitivity-events-v1",
            "animal": "kaki",
            "events": {
                "spread_25ms_uniform": events,
                "spread_25ms_gaussian": events,
            },
        },
        n_bootstrap=20,
    )
    assert fit_quality["contrast"].loc[
        0, "delta_nll_per_saccade"
    ] == pytest.approx(0)
    figure, axes = latency_sensitivity.plot_latency_fit_quality_comparison(
        fit_quality
    )
    assert len(axes) == 2
    plt.close(figure)
    predictive = attract_lm.dynamic_tracking_bias_posterior_predictive(
        two_stage, model_name="linear_gain_coherence", n_simulations=5,
        n_distance_bins=3, cross_validated=False,
    )
    assert predictive["prediction_mode"] == "stage-two-aggregate"
    reconstructed = attract_lm.dynamic_tracking_bias_posterior_predictive(
        two_stage, model_name="linear_gain_coherence", n_simulations=5,
        n_distance_bins=3, cross_validated=False,
        two_stage_prediction="stage-one",
    )
    assert reconstructed["prediction_mode"] == "stage-one-reconstruction"
    assert reconstructed["event_predictions"][
        "prediction_source"
    ].str.startswith("stage-one:").all()
    integrated = attract_lm.dynamic_tracking_bias_posterior_predictive(
        two_stage, model_name="linear_gain_coherence", n_simulations=5,
        n_distance_bins=3, cross_validated=False,
        n_coherence_bins=3, two_stage_prediction="integrated",
    )
    assert integrated["prediction_mode"] == "stage-two-integrated-predictions"
    assert integrated["event_predictions"][
        "prediction_source"
    ].eq("stage-two:integrated-unit-predictions").all()
    assert integrated["event_predictions"][
        "predictive_sigma_deg"
    ].gt(0).all()
    assert integrated["binned_by_coherence"]["coherence_bin"].nunique() == 3
    figure, axes = attract_lm.plot_dynamic_tracking_bias_posterior_predictive(
        integrated, stratify_by_coherence=True,
    )
    assert len(axes) == 4
    assert len(axes[2].lines) >= 7  # three model lines, data points, and zero line
    assert len(axes[3].lines) >= 4  # three strata and zero line
    plt.close(figure)
    figure, axes = attract_lm.plot_dynamic_tracking_bias_decomposition(
        integrated, stratify_by_coherence=True,
    )
    assert len(axes) == 3
    assert all(len(axis.lines) >= 6 for axis in axes)
    assert all("coherence" in axis.get_title() for axis in axes)
    plt.close(figure)

    # Unequally frequent experimental levels must remain five distinct
    # strata; qcut would collapse boundaries that fall within repeated values.
    five_level = dict(two_stage)
    five_level_events = events.copy()
    five_level_events["targetVisibility"] = np.repeat(
        (0.1, 0.3, 0.5, 0.7, 0.9), (35, 15, 10, 7, 5)
    )
    five_level["events"] = five_level_events
    five_level_predictive = (
        attract_lm.dynamic_tracking_bias_posterior_predictive(
            five_level, model_name="linear_gain_coherence", n_simulations=2,
            n_distance_bins=3, n_coherence_bins=5,
            cross_validated=False, two_stage_prediction="integrated",
        )
    )
    assert (
        five_level_predictive["binned_by_coherence"]["coherence_bin"].nunique()
        == 5
    )
    figure, _ = attract_lm.plot_dynamic_tracking_bias_posterior_predictive(
        five_level_predictive, stratify_by_coherence=True,
        coherence_colors=(
            "#0072BD", "#D95319", "#EDB120", "#7E2F8E", "#77AC30",
        ),
    )
    plt.close(figure)
    figure, axes = (
        attract_lm.plot_dynamic_tracking_bias_decomposition_by_component(
            five_level_predictive,
            components=("reward", "center", "other"),
            coherence_colors=(
                "#0072BD", "#D95319", "#EDB120", "#7E2F8E", "#77AC30",
            ),
        )
    )
    assert len(axes) == 3
    assert [axis.get_title() for axis in axes] == [
        "Reward", "Screen center", "Untracked target",
    ]
    assert all(len(axis.lines) == 6 for axis in axes)  # five levels + zero
    plt.close(figure)

    scenario_fits, truth = gain_recovery.make_truth_scenarios(
        fit, scenarios=("fitted", "reward_and_center_zero"),
    )
    zero_truth = truth.loc[
        truth["scenario"].eq("reward_and_center_zero")
        & truth["parameter"].str.endswith(("_reward", "_center"))
    ]
    assert zero_truth["true_value"].eq(0).all()
    weight_fits, _, weight_truth = gain_recovery.make_weight_truth_scenarios(
        fit, events, reward_weight_levels=(0.05, 0.10),
        center_weight_levels=(0.05, 0.10),
        model_name="linear_gain_coherence",
    )
    assert len(weight_fits) == 4
    assert weight_truth["calibration_error"].abs().max() < 1e-7
    assert set(weight_truth["target_weight"]) == {0.05, 0.10}
    simulated = gain_recovery.simulate_endpoints(
        events, scenario_fits["fitted"],
        model_name="linear_gain_coherence", noise_mode="parametric",
        random_state=1,
    )
    assert np.allclose(simulated["start_x"], events["start_x"])
    assert not np.allclose(simulated["end_x"], events["end_x"])
    recovery = gain_recovery.run_parameter_recovery(
        events, reference_fit=fit, model_name="linear_gain_coherence",
        scenarios=("fitted",), noise_modes=("parametric",),
        n_repetitions=1, stage_one_units=("day", "block"),
        min_saccades_per_unit=10, min_trials_per_unit=2,
        n_bootstrap=10, random_state=2, n_jobs=1, verbose=0,
    )
    assert recovery["schema"] == "dynamic-gain-parameter-recovery-v1"
    assert set(recovery["aggregate_estimates"]["method"]) == {"day", "block"}
    assert set(recovery["unit_estimates"]["method"]) == {"day", "block"}
    assert not recovery["summary"].empty
    figure, axes = gain_recovery.plot_parameter_recovery(recovery)
    assert len(axes) == 6
    plt.close(figure)
    figure, axes = gain_recovery.plot_recovery_metrics(recovery)
    assert len(axes) == 3
    plt.close(figure)
    figure, axes = gain_recovery.plot_reward_center_error_tradeoff(
        recovery, level="unit",
    )
    assert len(axes) == 3
    plt.close(figure)
    figure, axes = gain_recovery.plot_weight_parameter_recovery(recovery)
    assert len(axes) == 2
    plt.close(figure)
    figure, axes = gain_recovery.plot_weight_recovery_grid(recovery)
    assert axes.shape == (2, 2)
    plt.close(figure)
    figure, axis = gain_recovery.plot_weight_error_tradeoff(recovery)
    assert axis.get_xlabel() == "Reward-weight recovery error"
    plt.close(figure)


def test_animal_helpers_support_one_or_multiple_animals():
    assert attract_lm.normalize_animals("kaki") == ("kaki",)
    assert attract_lm.normalize_animals(("kaki", "lychee")) == (
        "kaki", "lychee",
    )
    mapped = attract_lm.map_animals(
        ("kaki", "lychee"), lambda animal: animal.upper()
    )
    assert mapped == {"kaki": "KAKI", "lychee": "LYCHEE"}
    doubled = attract_lm.map_animal_data(
        {"kaki": 2, "lychee": 3}, lambda value: 2 * value
    )
    assert doubled == {"kaki": 4, "lychee": 6}
    assert pup_trans.normalize_animals("lychee") == ("lychee",)
    assert pup_trans.select_animal({"lychee": 3}) == 3


def test_select_animal_requires_an_explicit_choice_for_multiple_results():
    results = {"kaki": 1, "lychee": 2}
    assert attract_lm.select_animal(results, "lychee") == 2
    assert attract_lm.select_animal({"kaki": 1}) == 1
    with pytest.raises(ValueError, match="explicitly"):
        attract_lm.select_animal(results)
    with pytest.raises(KeyError):
        attract_lm.select_animal(results, "unknown")
    with pytest.raises(TypeError):
        attract_lm.map_animal_data([1, 2], lambda value: value)


def test_dynamic_model_comparison_uses_paired_held_out_units():
    rows = []
    values = {
        "linear_distance": [1.00, 1.02, 0.98, 1.01],
        "constant": [1.20, 1.22, 1.18, 1.21],
        "linear_distance_no_center": [1.10, 1.12, 1.08, 1.11],
    }
    for model, scores in values.items():
        rows.extend({
            "model": model,
            "held_out_day": f"day_{day}",
            "nll_per_saccade": score,
        } for day, score in enumerate(scores))
    comparison = attract_lm.compare_dynamic_attractor_models(
        {"daily_cv": pd.DataFrame(rows)}, confidence=0.90,
        n_bootstrap=200, random_state=1,
    )
    assert list(comparison["summary"]["model"]) == [
        "Full linear", "Linear, no center", "Full constant",
    ]
    assert list(comparison["decisions"]["comparison"]) == [
        "Distance effect", "Screen-center contribution",
    ]
    assert comparison["decisions"]["complex_model_supported"].all()
    assert comparison["decisions"]["ci_upper"].lt(0).all()
    assert comparison["paired_daily_nll"].shape == (4, 4)


def test_dynamic_fit_can_omit_center():
    n_events = 20
    events = pd.DataFrame({
        "start_x": np.zeros(n_events),
        "start_y": np.zeros(n_events),
        "end_x": np.linspace(0.2, 1.0, n_events),
        "end_y": np.linspace(0.1, 0.5, n_events),
        "tracked_x": np.full(n_events, 1.0),
        "tracked_y": np.full(n_events, 0.5),
        "other_x": np.full(n_events, -1.0),
        "other_y": np.full(n_events, 0.5),
        "reward_x": np.full(n_events, 0.25),
        "reward_y": np.full(n_events, 1.0),
        "center_x": np.zeros(n_events),
        "center_y": np.zeros(n_events),
        "dynamic_distance_tracked_deg": np.linspace(0.8, 1.2, n_events),
        "dynamic_distance_other_deg": np.linspace(1.2, 0.8, n_events),
        "dynamic_distance_reward_deg": np.linspace(0.9, 1.1, n_events),
        "dynamic_distance_center_deg": np.linspace(0.1, 0.3, n_events),
        "day_id": ["day_1"] * n_events,
    })
    fit = attract_lm._fit_dynamic_attractor_one(
        events, fit_distance=True,
        active_attractors=("tracked", "other", "reward"),
    )
    assert fit["active_attractors"] == ("tracked", "other", "reward")
    center_weight = fit["typical_weights"].set_index("attractor").loc[
        "center", "weight"
    ]
    assert center_weight == 0

    fold_parameters = pd.concat([
        fit["parameters"].assign(
            model="linear_distance", held_out_day=f"day_{day}"
        )
        for day in (1, 2)
    ], ignore_index=True)
    plot_model = {
        "fits": {"linear_distance": fit},
        "fold_parameters": fold_parameters,
        "comparison": pd.DataFrame({
            "model": [
                "constant_no_center", "linear_distance_no_center",
                "constant", "linear_distance",
            ],
            "day_cv_nll_per_saccade": [1.3, 1.2, 1.1, 1.0],
        }),
    }
    figure, axes = attract_lm.plot_dynamic_distance_attractor_model(
        plot_model, distance_style="points", weight_style="bars",
        bar_variability="sd",
    )
    assert len(axes) == 3
    assert axes[0].collections and axes[1].patches
    assert axes[1].collections  # bar uncertainty plus gray held-out-day points
    plt.close(figure)
    box_figure, box_axes = attract_lm.plot_dynamic_distance_attractor_model(
        plot_model, distance_style="boxplot", weight_style="boxplot"
    )
    assert box_axes[0].patches and box_axes[1].patches
    plt.close(box_figure)
    export_figure, export_axes = (
        attract_lm.plot_dynamic_distance_attractor_model(
            plot_model, panels=("weights", "distance"),
            distance_attractors=("tracked", "other", "reward"),
            remove_top_right_spines=True,
        )
    )
    assert [axis.get_title() for axis in export_axes] == [
        "Weights at typical distances", "Distance moderation",
    ]
    assert [tick.get_text() for tick in export_axes[1].get_xticklabels()] == [
        "tracked", "other", "reward",
    ]
    assert [tick.get_text() for tick in export_axes[0].get_xticklabels()] == [
        "stay", "tracked", "other", "reward",
    ]
    assert all(
        not axis.spines[side].get_visible()
        for axis in export_axes for side in ("top", "right")
    )
    plt.close(export_figure)

    saturating_parameters = pd.DataFrame({
        "parameter": [
            *(f"alpha_{name}" for name in (
                "tracked", "other", "reward", "center"
            )),
            *(f"beta_saturating_{name}" for name in (
                "tracked", "other", "reward", "center"
            )),
        ],
        "estimate": [-0.2, -0.4, 0.1, -0.3, -0.1, -0.1, -0.2, 0.0],
    })
    saturating_fit = {
        "form": "saturating", "learning_form": "none",
        "parameters": saturating_parameters,
        "basis_info": {
            "form": "saturating",
            "center": np.ones(4), "scale": np.ones(4),
            "feature_center": np.zeros(4),
        },
        "model_type": "pooled",
    }
    reward_figure, reward_axis, reward_data = (
        attract_lm.plot_dynamic_reward_pull_vs_distance(
            {
                "events": events,
                "fits": {"saturating": saturating_fit},
                "config": {"weighting": "saccade"},
            },
            n_bins=4, grid_points=12, n_bootstrap=20,
        )
    )
    assert len(reward_data) == 4
    assert reward_axis.get_xlabel().startswith("Reward distance")
    assert len(reward_axis.lines) >= 1
    attract_lm.clean_figure_for_export(reward_figure, reward_axis)
    assert reward_axis.get_title() == ""
    assert reward_axis.get_legend() is None
    plt.close(reward_figure)


def test_two_stage_dynamic_fit_aggregates_blocks_and_compares_models():
    n_per_block = 30
    n_events = 2 * n_per_block
    index = np.arange(n_events)
    block = np.repeat((1, 2), n_per_block)
    events = pd.DataFrame({
        "start_x": np.zeros(n_events),
        "start_y": np.zeros(n_events),
        "end_x": 0.45 + 0.03 * np.sin(index),
        "end_y": 0.10 + 0.02 * np.cos(index),
        "tracked_x": np.full(n_events, 1.0),
        "tracked_y": np.full(n_events, 0.2),
        "other_x": np.full(n_events, -1.0),
        "other_y": np.full(n_events, 0.4),
        "reward_x": np.full(n_events, 0.4),
        "reward_y": np.full(n_events, 0.8),
        "center_x": np.zeros(n_events),
        "center_y": np.zeros(n_events),
        "dynamic_distance_tracked_deg": 1.0 + 0.1 * np.sin(index),
        "dynamic_distance_other_deg": 1.0 + 0.1 * np.cos(index),
        "dynamic_distance_reward_deg": np.linspace(0.5, 1.5, n_events),
        "dynamic_distance_center_deg": np.linspace(0.1, 0.3, n_events),
        "day_id": np.where(block == 1, "day_1", "day_2"),
        "block": block,
        "trial": np.tile(np.repeat((1, 2, 3), 10), 2),
    })
    specifications = {
        "constant_no_center": {
            "form": "constant",
            "active_attractors": ("tracked", "other", "reward"),
        },
        "constant": {
            "form": "constant",
            "active_attractors": ("tracked", "other", "reward", "center"),
        },
    }
    fitted = attract_lm.fit_two_stage_block_dynamic_attractor_models(
        events, model_specifications=specifications,
        within_block_folds=2, min_saccades_per_block=20,
        min_trials_per_block=3, n_jobs=1,
    )
    assert fitted["config"]["stage_two_weighting"] == "n_saccades"
    assert fitted["config"]["stage_one_unit"] == "block"
    assert set(fitted["fits"]) == set(specifications)
    assert fitted["unit_scores"]["unit_id"].nunique() == 2
    assert fitted["parameter_summary"]["n_units"].eq(2).all()
    assert fitted["comparison"]["weighted_nll_per_saccade"].notna().all()
    assert "alpha_center" not in set(
        fitted["unit_parameters"].loc[
            lambda frame: frame["model"].eq("constant_no_center"),
            "parameter",
        ]
    )
    comparison = attract_lm.compare_two_stage_block_dynamic_attractor_models(
        fitted, confidence=0.90, n_bootstrap=50, random_state=2,
    )
    assert len(comparison["summary"]) == 2
    assert comparison["paired_unit_nll"].shape[0] == 2
    assert isinstance(comparison["decision"], str)
    figure, axes = (
        attract_lm.plot_two_stage_block_dynamic_attractor_parameters(
            fitted, "constant_no_center", weight_style="bars",
            bar_show_points=True,
        )
    )
    assert len(axes) == 3
    assert [tick.get_text() for tick in axes[1].get_xticklabels()] == [
        "stay", "tracked", "other", "reward",
    ]
    assert axes[1].collections  # gray stage-one block points
    plt.close(figure)
    explorer_fit = attract_lm.two_stage_dynamic_attractor_explorer_fit(
        fitted, "constant_no_center"
    )
    assert explorer_fit["active_attractors"] == (
        "tracked", "other", "reward",
    )
    assert explorer_fit["form"] == "constant"
    assert set(explorer_fit["parameter_lookup"]) == {
        "alpha_tracked", "alpha_other", "alpha_reward",
    }

    day_fitted = attract_lm.fit_two_stage_day_dynamic_attractor_models(
        events, model_specifications=specifications,
        within_day_folds=2, min_saccades_per_day=20,
        min_trials_per_day=3, n_jobs=1,
    )
    assert day_fitted["config"]["stage_one_unit"] == "day"
    assert day_fitted["unit_scores"]["unit_id"].nunique() == 2
    day_comparison = (
        attract_lm.compare_two_stage_day_dynamic_attractor_models(
            day_fitted, confidence=0.90, n_bootstrap=50, random_state=2,
        )
    )
    assert day_comparison["paired_unit_nll"].shape[0] == 2
    legacy_block_fitted = {
        **fitted,
        "schema": "two-stage-block-dynamic-attractor-v1",
        "config": {
            key: value for key, value in fitted["config"].items()
            if key != "stage_one_unit"
        },
    }
    for result, unit_type in (
        (fitted, "block"), (legacy_block_fitted, "block"),
        (day_fitted, "day"),
    ):
        reward_figure, reward_axis, reward_result = (
            attract_lm.plot_two_stage_dynamic_reward_pull_vs_distance(
                result, "constant_no_center", n_bins=3, grid_points=12,
                confidence=0.90, n_bootstrap=20, random_state=3,
            )
        )
        assert reward_result["config"]["unit_type"] == unit_type
        assert reward_result["prediction"][
            ["ci_lower", "ci_upper"]
        ].notna().all().all()
        assert reward_axis.collections  # prediction band and empirical points
        plt.close(reward_figure)


def test_nontracking_models_share_target_parameters_and_compare_days():
    n_per_day = 24
    index = np.arange(2 * n_per_day)
    events = pd.DataFrame({
        "transition_type": "nontracking",
        "day_id": np.repeat(("day_1", "day_2"), n_per_day),
        "block": np.tile(np.repeat((1, 2), n_per_day // 2), 2),
        "trial": np.tile(np.repeat(np.arange(1, 13), 2), 2),
        "targetVisibility": np.tile((0.2, 0.5, 0.8), len(index) // 3),
        "start_x": np.zeros(len(index)),
        "start_y": np.zeros(len(index)),
        "dx": 0.35 + 0.01 * np.sin(index),
        "dy": 0.05 * np.cos(index),
        "target1_dx": 1.0 + 0.1 * np.sin(index),
        "target1_dy": np.zeros(len(index)),
        "target2_dx": -1.0 + 0.1 * np.cos(index),
        "target2_dy": np.zeros(len(index)),
        "reward_dx": np.linspace(0.25, 0.75, len(index)),
        "reward_dy": np.full(len(index), 0.75),
        "center_dx": np.full(len(index), -0.1),
        "center_dy": np.full(len(index), -0.1),
    })
    result = attract_lm.fit_nontracking_attractor_models(
        events, n_jobs=1
    )
    assert set(result["fits"]) == {
        "no_target", "symmetric_constant_target",
        "symmetric_linear_target",
    }
    fit = result["fits"]["symmetric_linear_target"]
    typical = fit["typical_weights"].set_index("component")["weight"]
    assert typical["target1"] == pytest.approx(typical["target2"])
    assert "alpha_target_shared" in fit["parameter_lookup"]
    assert "beta_distance_target_shared_per_deg" in fit["parameter_lookup"]
    comparison = attract_lm.compare_nontracking_attractor_models(
        result, confidence=0.90, n_bootstrap=100, random_state=1
    )
    assert list(comparison["decisions"]["comparison"]) == [
        "Target pull", "Target-distance moderation",
    ]
    figure, axes = attract_lm.plot_nontracking_attractor_parameters(
        result, distance_components=("target_shared", "reward", "center"),
        remove_top_right_spines=True,
    )
    assert [axis.get_title() for axis in axes] == [
        "Weights at typical distances", "Distance moderation",
    ]
    assert [tick.get_text() for tick in axes[0].get_xticklabels()] == [
        "stay", "target1", "target2", "reward", "center",
    ]
    assert [tick.get_text() for tick in axes[1].get_xticklabels()] == [
        "target", "reward", "center",
    ]
    assert all(
        not axis.spines[side].get_visible()
        for axis in axes for side in ("top", "right")
    )
    plt.close(figure)

    form_comparison = attract_lm.fit_nontracking_distance_form_comparison(
        events, forms=("linear", "log", "saturating", "spline"), n_jobs=1
    )
    assert set(form_comparison["fits"]) == {
        "linear", "log", "saturating", "spline",
    }
    saturating_names = set(
        form_comparison["fits"]["saturating"]["parameter_lookup"]
    )
    assert "beta_saturating_target_shared" in saturating_names
    assert "beta_saturating_target1" not in saturating_names
    assert "beta_saturating_target2" not in saturating_names
    comparison_figure, comparison_axes = (
        attract_lm.plot_nontracking_distance_form_comparison(form_comparison)
    )
    assert len(comparison_axes) == 2
    plt.close(comparison_figure)
    parameter_figure, parameter_axes = (
        attract_lm.plot_nontracking_distance_form_parameters(
            form_comparison, model="saturating"
        )
    )
    assert len(parameter_axes) == 2
    plt.close(parameter_figure)
    formal = attract_lm.compare_distance_form_models(
        form_comparison, models=("log", "saturating", "spline"),
        confidence=0.90, n_bootstrap=100, random_state=1,
    )
    assert list(formal["summary"]["rank"]) == [1, 2, 3]
    assert len(formal["pairwise"]) == 3
    assert formal["config"]["validation"] == "leave-one-day-out"
    assert isinstance(formal["decision"], str)
    reward_figure, reward_axis, reward_data = (
        attract_lm.plot_nontracking_reward_pull_vs_distance(
            form_comparison, model="saturating", n_bins=4,
            grid_points=12, n_bootstrap=20,
        )
    )
    assert len(reward_data) == 4
    assert reward_axis.get_title().startswith("Nontracking reward pull")
    plt.close(reward_figure)

    gain_specifications = {
        "constant_full": {
            "form": "constant", "coherence_moderation": True,
        },
        "linear_full": {
            "form": "linear", "coherence_moderation": True,
        },
    }
    gain_models = attract_lm.fit_two_stage_nontracking_gain_models(
        events, model_specifications=gain_specifications,
        within_unit_folds=2, min_saccades_per_unit=20,
        min_trials_per_unit=5, n_jobs=1,
    )
    assert gain_models["schema"] == "two-stage-nontracking-gain-v1"
    assert set(gain_models["fits"]) == set(gain_specifications)
    assert gain_models["config"]["transition_types"] == ("nontracking",)
    linear = gain_models["fits"]["linear_full"]
    typical = linear["typical_weights"].set_index("component")["weight"]
    assert typical["target1"] == pytest.approx(typical["target2"])
    assert "beta_linear_per_deg_target_shared" in linear["parameter_lookup"]
    assert "beta_linear_per_deg_target1" not in linear["parameter_lookup"]
    quality = attract_lm.summarize_two_stage_nontracking_gain_fit(
        gain_models, "constant_full",
    )
    assert quality["summary"].loc[0, "model"] == "constant_full"
    assert quality["summary"].loc[0, "n_complete_cv_units"] == 2
    assert np.isfinite(quality["summary"].loc[0, "cv_r2_2d"])
    assert np.isfinite(quality["summary"].loc[0, "cv_rmse_2d_deg"])
    assert np.isfinite(quality["summary"].loc[0, "cv_nll_per_saccade"])
    assert quality["units"]["complete_cv_coverage"].all()
    nontracking_predictions = attract_lm.two_stage_gain_prediction_table(
        gain_models, "constant_full", prediction_mode="heldout",
        show_progress=False,
    )
    figure, axes, prediction_summary = (
        attract_lm.plot_gain_predictions_vs_observed(
            nontracking_predictions, gridsize=8,
        )
    )
    assert len(axes) == 3
    assert prediction_summary.loc[0, "r2_2d"] == pytest.approx(
        quality["summary"].loc[0, "cv_r2_2d"]
    )
    assert np.isfinite(nontracking_predictions["residual_sigma_deg"]).all()
    plt.close(figure)
    formal_gain = attract_lm.compare_two_stage_dynamic_attractor_models(
        gain_models, confidence=0.90, n_bootstrap=20, random_state=2,
    )
    assert len(formal_gain["pairwise"]) == 1
    figure, axis = attract_lm.plot_dynamic_gain_model_comparison(gain_models)
    assert len(axis.patches) == 1
    plt.close(figure)
    figure, axes = attract_lm.plot_nontracking_gain_parameters(
        gain_models, "linear_full",
    )
    assert len(axes) == 4
    assert axes[2].get_title() == "Coherence moderation vs targets"
    np.testing.assert_allclose(axes[0].collections[-1].get_facecolors(), [
        to_rgba("#56B4E9"), to_rgba("#56B4E9"),
        to_rgba("#00A651"), to_rgba("#EC008C"),
    ])
    plt.close(figure)
    figure, axes = attract_lm.plot_nontracking_gain_parameters(
        gain_models, "linear_full", strength_scale="pull_deg",
        strength_style="bars", panels=("weights",),
    )
    assert axes[0].get_title() == "Absolute pull"
    assert axes[0].get_ylabel() == "Model-attributed pull (deg per saccade)"
    assert len(axes[0].patches) == 4
    assert [patch.get_facecolor() for patch in axes[0].patches] == pytest.approx([
        to_rgba("#56B4E9", alpha=0.8),
        to_rgba("#56B4E9", alpha=0.8),
        to_rgba("#00A651", alpha=0.8),
        to_rgba("#EC008C", alpha=0.8),
    ])
    assert any(
        getattr(container, "errorbar", None) is not None
        for container in axes[0].containers
    )
    plt.close(figure)
