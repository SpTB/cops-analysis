"""Readout, validation, nesting and end-to-end empirical fitter contracts."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pytest

import vlfitting as fit
import vltransition_likelihood as likelihood
from test_vlfitting_learners import fixture


def arrays(count=12):
    return dict(sensory_left=np.ones(count), sensory_right=np.ones(count),
        gaze_left_z=np.zeros(count), gaze_right_z=np.zeros(count), ambiguity=np.zeros(count),
        switch_lr_controls=np.zeros((count, 5)), switch_rl_controls=np.zeros((count, 5)),
        duration=np.full(count, .033), xi=np.tile(np.eye(3)[None]/3, (count, 1, 1)))


def dataset():
    session = fixture()
    steps = session["steps"]
    steps["gaze_x_px"], steps["gaze_y_px"] = steps.t_left_x_px+.1, steps.t_left_y_px+.1
    steps["gaze_valid"] = True
    steps["reward_center_x_px"], steps["reward_center_y_px"] = 5., 0.
    steps["sensory_sd_TLeft_deg"], steps["sensory_sd_TRight_deg"] = .7, .7
    steps["sm3_sensorimotor_latency_ms"] = 200.
    steps["target_visibility"] = .9
    steps["vl_score_mask"] = True
    steps.loc[steps.index[:8], "vl_score_mask"] = False
    xi = (np.eye(3)*.94+(1-np.eye(3))*.03)/3
    for j, name in enumerate(fit.XI):
        steps[name] = xi.ravel()[j]
    session.update(animal="lychee", dataset="exp1", session_id="exp1_lychee_fixture_s01",
                   date="2026.07.29", session=1, block=1)
    return dict(sessions=[session], animal="lychee")


def test_directional_values_do_not_change_total_acquisition_or_pair_loss():
    a = arrays()
    theta = np.zeros(17)
    theta[[1, 5, 10]] = 3
    values = np.column_stack((np.ones(12)*.2, np.ones(12)*2.))
    rates = fit.transition_rates(theta, a, values)
    np.testing.assert_allclose(rates[:, 2, :].sum(axis=1), 1)
    np.testing.assert_allclose(rates[:, 0, 2]+rates[:, 1, 2], 2)
    assert np.all(rates[:, 2, 1] > rates[:, 2, 0])
    assert np.all(rates[:, 0, 2] > rates[:, 1, 2])
    assert np.max(rates[:, 0, 1]) <= 5
    assert np.all(rates[:, 0, 1] > rates[:, 1, 0])


def test_fixed_readout_is_target_exchange_equivariant():
    a = arrays()
    theta = np.linspace(.05, .5, 17)
    values = np.column_stack((np.linspace(.2, 2, 12), np.linspace(2, .2, 12)))
    swapped = fit.transition_rates(theta, a, values[:, ::-1])
    original = fit.transition_rates(theta, a, values)
    np.testing.assert_allclose(swapped, original[:, [1, 0, 2]][:, :, [1, 0, 2]])


def test_likelihoods_are_exactly_equivalent():
    a = arrays()
    theta = np.zeros(17)
    rates = fit.transition_rates(theta, a, np.zeros((12, 2)))
    left = likelihood.transition_nll(rates, a["xi"], a["duration"], likelihood="discrete")
    right = likelihood.transition_nll(rates, a["xi"], a["duration"], likelihood="event_exposure")
    np.testing.assert_allclose(left, right, atol=1e-15)


def test_dt_transform_enforces_physical_bounds_everywhere():
    for slow in np.linspace(.2, 4, 13):
        for gap_fraction in np.linspace(0, 1, 11):
            p = fit.decode_parameters("dual_timescale", [slow, gap_fraction, .5])
            assert p["alpha_fast"] >= p["alpha_slow"]+1-1e-12
            assert 1.5-1e-12 <= p["alpha_fast"] <= 5


def test_gaussian_history_is_not_truncated_by_trial_score_mask():
    prepared = fit.prepare_dataset(dataset(), grid_shape=7, engine="numpy",
        sensory_representation="provided", max_gap_sec=.101, min_bout_age_sec=0)
    assert prepared["histories"][0]["n_steps"] == 80
    assert prepared["frame"]["vl_score_mask"].all()
    assert prepared["frame"]["_source_row"].min() >= 8
    values = fit.replay_aligned(prepared, "no_learning", {"alpha": 0})
    np.testing.assert_allclose(values, 1, atol=1e-14)


def test_session_folds_do_not_split_same_session():
    frame = pd.DataFrame(dict(session_id=np.repeat(["a", "b", "c"], 10), trial=np.tile(np.arange(10), 3)))
    folds, unit = fit.make_folds(frame, n_folds=2)
    assert unit == "session"
    for _, train, test, _ in folds:
        assert not set(frame.session_id[train]) & set(frame.session_id[test])


def test_smoke_cv_checkpoint_roundtrip():
    with TemporaryDirectory() as root:
        kwargs = dict(models=("no_learning",), n_folds=2, grid_shape=7, engine="numpy",
            sensory_representation="provided", max_gap_sec=.101, min_bout_age_sec=0,
            readout_backend="numpy", n_starts=1, maxiter=5, block_cycles=1,
            checkpoint_dir=Path(root)/"checkpoints")
        result = fit.fit_models(dataset(), **kwargs)
        assert len(result["fold_parameters"]) == 2
        assert result["config"]["actual_cv_unit"] == "trial"
        assert set(result["predictions"].model) == {"no_learning"}
        assert result["predictions"]["observed_xi_LR"].notna().all()
        path = fit.save_fit(result, Path(root)/"fitted.joblib")
        restored = fit.load_fit(path)
        pd.testing.assert_frame_equal(restored["predictions"], result["predictions"])
        resumed = fit.fit_models(dataset(), **kwargs)
        pd.testing.assert_frame_equal(resumed["predictions"], result["predictions"])
        with pytest.raises(FileExistsError):
            fit.save_fit(result, path)


def test_forward_learner_gradient_matches_float64_difference():
    pytest.importorskip("jax")
    prepared = fit.prepare_dataset(dataset(), grid_shape=5, engine="jax", jax_precision="float64",
        sensory_representation="provided", max_gap_sec=.101, min_bout_age_sec=0)
    a, _ = fit.static_arrays(prepared["frame"], np.ones(len(prepared["frame"]), bool))
    weights = np.ones(len(a["duration"]))
    bounds = dict(gain_bounds=(0., 5.), fast_min=1.5, min_gap=1.)
    fn = fit._forward_learner_objective("pearce_hall", prepared, a, weights, bounds, "event_exposure", 0)
    theta = np.zeros(17)
    theta[[1, 5, 10]] = 1
    x = np.array([1.2, .4])
    _, gradient = fn(x, theta)
    expected = []
    for i in range(2):
        step = np.eye(2)[i]*1e-4
        expected.append((fn(x+step, theta)[0]-fn(x-step, theta)[0])/.0002)
    np.testing.assert_allclose(gradient, expected, rtol=2e-4, atol=1e-8)


def test_all_families_end_to_end_and_ph_nesting():
    result = fit.fit_models(dataset(), models=fit.MODELS, n_folds=2, grid_shape=5,
        engine="numpy", sensory_representation="provided", max_gap_sec=.101,
        min_bout_age_sec=0, readout_backend="numpy", n_starts=1, maxiter=3,
        learner_maxiter=2, block_cycles=1)
    assert set(result["predictions"].model) == set(fit.MODELS)
    assert len(result["fold_parameters"]) == 10
    for _, frame in result["fold_parameters"].groupby("fold"):
        table = frame.set_index("model")
        assert table.at["pearce_hall", "penalized_objective"] <= table.at["rescorla_wagner", "penalized_objective"]+1e-12


def test_both_animals_remain_independent():
    data = dataset()
    import copy
    second = copy.deepcopy(data["sessions"][0])
    second["animal"] = "kaki"
    second["session_id"] = "exp1_kaki_fixture_s01"
    data["sessions"].append(second)
    data["animal"] = "both"
    result = fit.fit_models(data, models=("no_learning",), n_folds=2, grid_shape=5,
        engine="numpy", sensory_representation="provided", max_gap_sec=.101,
        min_bout_age_sec=0, readout_backend="numpy", n_starts=1, maxiter=3,
        block_cycles=1, n_jobs=2)
    assert set(result["fold_parameters"].animal) == {"kaki", "lychee"}
    assert len(result["fold_parameters"]) == 4


def test_reward_timing_changes_checkpoint_signature():
    data = dataset()
    original = fit._fingerprint(data, {"test": True})
    data["sessions"][0]["events"].loc[0, "reward_time_abs"] += .001
    assert fit._fingerprint(data, {"test": True}) != original


def test_missing_reward_history_errors_unless_explicitly_paused():
    data = dataset()
    data["sessions"][0]["steps"].loc[:39, ["choice_p_left", "choice_p_right"]] = np.nan
    audit = fit.audit_inputs(data)
    assert audit.loc[audit.trial == 1, "state_coverage"].iloc[0] == 0
    with pytest.raises(ValueError, match="fully uncovered"):
        fit.prepare_dataset(data, grid_shape=5, engine="numpy", sensory_representation="provided",
                            max_gap_sec=.101, min_bout_age_sec=0)
    with pytest.warns(RuntimeWarning, match="PAUSED"):
        prepared = fit.prepare_dataset(data, grid_shape=5, engine="numpy", sensory_representation="provided",
            max_gap_sec=.101, min_bout_age_sec=0, missing_history_policy="pause")
    assert not np.any(prepared["histories"][0]["learning_interval_observed"][:40])
    assert prepared["histories"][0]["event_count"].sum() == len(data["sessions"][0]["events"])
    assert np.any(prepared["histories"][0]["event_count"][40:])


def test_excluded_terminal_block_cannot_score_controls_or_block_prior_fit():
    import copy
    data = dataset()
    session = data["sessions"][0]
    steps = session["steps"]
    steps["sm3_block_included"] = steps.trial.eq(1)
    # The terminal block has covered control outcomes, but no spatial state
    # evidence for its rewards. Block exclusion applies to the controls too.
    steps.loc[steps.trial.eq(2), ["choice_p_left", "choice_p_right"]] = np.nan
    full = fit.prepare_dataset(data, grid_shape=5, engine="numpy", sensory_representation="provided",
        max_gap_sec=.101, min_bout_age_sec=0)
    assert set(full["frame"].trial) == {1}
    audit = full["history_coverage"].iloc[0]
    assert audit.missing_history_trials == []
    assert audit.unscored_tail_missing_history_trials == [2]
    assert audit.unscored_tail_rewards_without_trial_evidence == 4
    assert full["histories"][0]["event_count"].sum() == len(session["events"])
    assert len(full["histories"][0]["onset"]) == len(steps)  # Full raw history is retained.
    truncated = copy.deepcopy(data)
    item = truncated["sessions"][0]
    item["steps"] = item["steps"].iloc[:40].copy()
    item["events"] = item["events"].loc[item["events"].trial.eq(1)].copy()
    item["sensory_mean_deg"] = item["sensory_mean_deg"][:40]
    item["sensory_sd_deg"] = item["sensory_sd_deg"][:40]
    short = fit.prepare_dataset(truncated, grid_shape=5, engine="numpy", sensory_representation="provided",
        max_gap_sec=.101, min_bout_age_sec=0)
    for model, parameters in (("no_learning", {}), ("positive_evidence", {"alpha": 1.}),
            ("rescorla_wagner", {"alpha": 1.}), ("pearce_hall", {"alpha": 1., "eta": .5}),
            ("dual_timescale", {"alpha_fast": 2., "alpha_slow": .5, "weight": .5})):
        np.testing.assert_array_equal(fit.replay_aligned(full, model, parameters),
                                      fit.replay_aligned(short, model, parameters))


def test_excluded_middle_history_still_errors_before_later_retained_outcomes():
    data = dataset()
    steps = data["sessions"][0]["steps"]
    steps["sm3_block_included"] = steps.trial.eq(2)
    steps.loc[steps.trial.eq(1), ["choice_p_left", "choice_p_right"]] = np.nan
    with pytest.raises(ValueError, match="BEFORE later retained outcomes"):
        fit.prepare_dataset(data, grid_shape=5, engine="numpy", sensory_representation="provided",
                            max_gap_sec=.101, min_bout_age_sec=0)


def test_history_coverage_keeps_all_gaussian_latency_dependencies():
    import vlfitting_learners as learners
    session = dataset()["sessions"][0]
    session["steps"].loc[session["steps"].trial.eq(2), ["choice_p_left", "choice_p_right"]] = np.nan
    history = learners.prepare_history(session, grid_shape=5, sensory_representation="provided")
    frame = pd.DataFrame({"_source_row": [1]})
    alignment = dict(destination_rows=np.array([1]), source_rows=np.array([79]), weights=np.ones(1))
    with pytest.raises(ValueError, match="fully uncovered"):
        fit._validate_history_coverage(session, history, frame, (alignment,), "error")


def test_no_scored_outcomes_reports_no_usable_rows_not_missing_history_error():
    data = dataset()
    steps = data["sessions"][0]["steps"]
    steps["sm3_block_included"] = False
    steps[["choice_p_left", "choice_p_right"]] = np.nan
    with pytest.warns(UserWarning, match="no eligible transition intervals"):
        with pytest.raises(ValueError, match="No usable two-target"):
            fit.prepare_dataset(data, grid_shape=5, engine="numpy", sensory_representation="provided",
                                max_gap_sec=.101, min_bout_age_sec=0)


def test_single_target_rewards_remain_in_history_but_not_transition_likelihood():
    data = dataset()
    steps = data["sessions"][0]["steps"]
    steps["target_num"] = np.where(steps.trial.eq(1), 1, 2)
    steps["target_order_swapped_at_start"] = False
    steps.loc[:39, ["choice_p_left", "choice_p_right"]] = np.nan
    audit = fit.audit_inputs(data).set_index("trial")
    assert audit.loc[1, "state_coverage"] == 1.
    assert audit.loc[1, "n_steps_with_assumed_single_target_tracking"] == 40
    prepared = fit.prepare_dataset(data, grid_shape=5, engine="numpy", sensory_representation="provided",
        max_gap_sec=.101, min_bout_age_sec=0)
    history = prepared["histories"][0]
    assert history["event_count"].sum() == len(data["sessions"][0]["events"])
    assert np.any(history["event_count"][:40])
    assert set(prepared["frame"].target_num) == {2}
    assert set(prepared["frame"].trial) == {2}
    assert prepared["history_coverage"].iloc[0].assumed_single_target_tracking_steps == 40
    assert steps.loc[:39, "choice_p_left"].isna().all()


def test_fully_censored_single_target_trial_does_not_trigger_missing_sm3_error():
    data = dataset()
    steps = data["sessions"][0]["steps"]
    steps["target_num"] = np.where(steps.trial.eq(1), 1, 2)
    steps["target_order_swapped_at_start"] = False
    steps.loc[:39, "gaze_valid"] = False
    steps.loc[:39, ["choice_p_left", "choice_p_right"]] = np.nan
    prepared = fit.prepare_dataset(data, grid_shape=5, engine="numpy", sensory_representation="provided",
        max_gap_sec=.101, min_bout_age_sec=0)
    audit = fit.audit_inputs(data).set_index("trial")
    assert audit.loc[1, "n_steps_censored_single_target_gaze"] == 40
    assert audit.loc[1, "n_steps_with_assumed_single_target_tracking"] == 0
    assert not prepared["history_coverage"].iloc[0].missing_history_trials
    assert prepared["history_coverage"].iloc[0].reward_events_censored_single_target_gaze == 4
    assert prepared["histories"][0]["event_count"].sum() == len(data["sessions"][0]["events"])
