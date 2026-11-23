"""Exploratory-six-family orchestration does not replace model equations."""
import copy

import numpy as np
import pandas as pd
import pytest

import vlfitting as core
import vlfitting_explore as explore
from test_vlfitting import dataset


def kwargs():
    return dict(n_folds=2, grid_shape=5, engine="numpy", jax_precision="float64",
        sensory_representation="provided", max_gap_sec=.101, min_bout_age_sec=0,
        readout_backend="numpy", n_starts=1, block_cycles=1, maxiter=2,
        learner_maxiter=1)


def stub_reference(session, history, **settings):
    n = len(session["steps"])
    values = np.column_stack((np.linspace(.2, 1.4, n), np.linspace(1.6, .4, n)))
    return dict(values=values, inspector_model=None)


def test_modern_six_model_selection_and_legacy_names_rejected():
    assert explore.normalize_models() == explore.MODELS
    assert explore.normalize_models(("no-learning", "perfect", "pe", "rw", "ph", "dt")) == explore.MODELS
    assert explore.normalize_models(("double-learning",)) == ("dual_timescale",)
    with pytest.raises(ValueError):
        explore.normalize_models(("positive_event_kalman",))
    with pytest.raises(ValueError):
        explore.normalize_models(("rescorla_wagner_model_free",))


@pytest.mark.parametrize("value", [0, -1, np.nan])
def test_invalid_common_prior_is_rejected_before_preprocessing(value):
    with pytest.raises(ValueError, match="prior_sd_deg"):
        explore.fit_models(dataset(), prior_sd_deg=value, **kwargs())


def test_flat_prior_no_learning_is_exactly_the_unchanged_core_result():
    inputs = dataset()
    actual = explore.fit_models(inputs, models=("no_learning",), prior_sd_deg=None, **kwargs())
    expected = core.fit_models(inputs, models=("no_learning",), **kwargs())
    pd.testing.assert_frame_equal(actual["predictions"], expected["predictions"])
    assert actual["config"]["extension_schema"] == explore.EXTENSION_SCHEMA
    assert actual["config"]["prior_type"] == "uniform"


def test_fixed_reference_has_no_free_learning_parameters_and_is_causal_aligned(monkeypatch):
    import vlfitting_beliefs as beliefs
    monkeypatch.setattr(beliefs, "prepare_ideal_reference", stub_reference)
    inputs = dataset()
    fit = explore.fit_models(inputs, models=("no_learning", "ideal_observer"),
        prior_sd_deg=None, **kwargs())
    ideal = fit["fold_parameters"].loc[fit["fold_parameters"].model.eq("ideal_observer")]
    assert ideal["selected_start"].eq("fixed_reference").all()
    assert ideal["learner_cycles"].eq(0).all()
    assert ideal["alpha"].isna().all()
    assert fit["config"]["ideal_observer_kind"] == "causal_task_informed_unknown_center"
    prepared = core.prepare_dataset(inputs, grid_shape=5, engine="numpy",
        sensory_representation="provided", max_gap_sec=.101, min_bout_age_sec=0,
        jax_precision="float64")
    expected = core._alignment_values(stub_reference(inputs["sessions"][0], None)["values"],
                                     *prepared["operators"][0])
    actual = fit["predictions"].loc[fit["predictions"].model.eq("ideal_observer")].sort_values(["trial", "step"])
    np.testing.assert_allclose(actual[["value_left_z", "value_right_z"]].to_numpy(), expected)
    observed = fit["predictions"].filter(regex="^observed_xi_")
    assert np.isfinite(observed.to_numpy()).all()


def test_all_six_families_use_current_core_fit_family_and_checkpoint_roundtrip(monkeypatch, tmp_path):
    import vlfitting_beliefs as beliefs
    monkeypatch.setattr(beliefs, "prepare_ideal_reference", stub_reference)
    original = core._fit_family
    calls = []
    def recorded(model, *args, **settings):
        calls.append(model)
        return original(model, *args, **settings)
    monkeypatch.setattr(core, "_fit_family", recorded)
    arguments = dict(**kwargs(), checkpoint_dir=tmp_path/"checkpoints")
    fit = explore.fit_models(dataset(), **arguments)
    assert set(fit["predictions"].model) == set(explore.MODELS)
    assert set(calls) == set(core.MODELS)
    assert len(fit["fold_parameters"]) == 12
    assert fit["config"]["prior_type"] == "gaussian"
    assert fit["config"]["prior_sd_deg"] == 12.
    assert len(list((tmp_path/"checkpoints").glob("*/*.joblib"))) == 12
    path = explore.save_fit(fit, tmp_path/"fit.joblib")
    restored = explore.load_fit(path)
    pd.testing.assert_frame_equal(restored["predictions"], fit["predictions"])
    calls.clear()
    resumed = explore.fit_models(dataset(), **arguments)
    assert not calls
    pd.testing.assert_frame_equal(resumed["predictions"], fit["predictions"])


def test_one_fold_retains_the_original_split_and_separate_checkpoint_identity(monkeypatch, tmp_path):
    import vlfitting_beliefs as beliefs
    monkeypatch.setattr(beliefs, "prepare_ideal_reference", stub_reference)
    arguments = dict(**kwargs(), models=("ideal_observer",), prior_sd_deg=None,
                     checkpoint_dir=tmp_path)
    full = explore.fit_models(dataset(), **arguments)
    partial = explore.fit_models(dataset(), fold_numbers=(2,), **arguments)
    expected = full["predictions"].loc[full["predictions"].fold.eq(2)].reset_index(drop=True)
    pd.testing.assert_frame_equal(partial["predictions"], expected)
    assert partial["config"]["n_folds"] == 2
    assert partial["config"]["partial_cv"] is True
    assert partial["config"]["fitted_fold_numbers"] == [2]
    assert partial["checkpoint_dir"] != full["checkpoint_dir"]


def test_reference_changes_invalidate_checkpoint_identity(monkeypatch):
    import vlfitting_beliefs as beliefs
    monkeypatch.setattr(beliefs, "prepare_ideal_reference", stub_reference)
    arguments = dict(**kwargs(), models=("ideal_observer",), prior_sd_deg=None)
    first = explore.fit_models(dataset(), **arguments)
    def changed(*args, **settings):
        result = stub_reference(*args, **settings)
        result["values"] *= 2
        return result
    monkeypatch.setattr(beliefs, "prepare_ideal_reference", changed)
    second = explore.fit_models(dataset(), **arguments)
    assert first["fingerprint"] != second["fingerprint"]


def test_both_animals_remain_independently_fitted(monkeypatch):
    import vlfitting_beliefs as beliefs
    monkeypatch.setattr(beliefs, "prepare_ideal_reference", stub_reference)
    inputs = dataset()
    second = copy.deepcopy(inputs["sessions"][0])
    second.update(animal="kaki", session_id="exp1_kaki_fixture_s01")
    inputs["sessions"].append(second)
    inputs["animal"] = "both"
    fit = explore.fit_models(inputs, models=("no_learning", "ideal_observer"),
        fold_numbers=(1,), **kwargs())
    assert fit["animal"] == "both"
    assert len(fit["animal_fits"]) == 2
    assert set(fit["predictions"].animal) == {"lychee", "kaki"}
    assert fit["fold_parameters"].fold.eq(1).all()
    assert all(len(result["fold_parameters"]) == 2 for result in fit["animal_fits"])
    assert fit["timing"]["total_seconds"] > 0
