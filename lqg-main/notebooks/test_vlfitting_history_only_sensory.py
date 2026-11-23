"""History-only canonical sensory inputs and unobserved-exposure contracts."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import vlfitting_learners as learners
from test_vlfitting_learners import fixture


def canonical_history_fixture(tmp_path):
    session = fixture()
    steps = session["steps"]
    steps["target_num"] = 2
    steps["prediction_block"] = np.where(steps.trial.eq(1), 7, 8)
    steps["sm3_history_only"] = steps.trial.eq(2)
    steps["sm3_history_observed"] = steps.trial.eq(2)
    target = np.asarray(session["sensory_mean_deg"])
    for column, values in zip(learners.HISTORY_MEAN_COLUMNS, (target+.2).reshape(-1, 4).T):
        steps[column] = values
    for column in learners.HISTORY_SD_COLUMNS:
        steps[column] = .9
    for column, values in zip(learners.HISTORY_TARGET_COLUMNS, target.reshape(-1, 4).T):
        steps[column] = values
    # Bogus history-sidecar payload on retained rows MUST be ignored.
    steps.loc[steps.trial.eq(1), list(learners.HISTORY_MEAN_COLUMNS)] = 999.
    steps.loc[steps.trial.eq(1), list(learners.HISTORY_SD_COLUMNS)] = 999.
    steps.loc[steps.trial.eq(1), list(learners.HISTORY_TARGET_COLUMNS)] = 999.
    steps["sensory_sd_TLeft_deg"], steps["sensory_sd_TRight_deg"] = 9., 9.
    means = target[:40]+.1
    table = pd.DataFrame(dict(block=7, trial=1, step=np.arange(1, 41),
        mx0=means[:, 0, 0], my0=means[:, 0, 1], mx1=means[:, 1, 0], my1=means[:, 1, 1],
        sd0=.6, sd1=.6, tx0=target[:40, 0, 0], ty0=target[:40, 0, 1],
        tx1=target[:40, 1, 0], ty1=target[:40, 1, 1]))
    path = tmp_path/"paired_sm3_fit.joblib"
    path.touch()
    session["sm3_fit_path"] = path
    return session, target, table


def test_history_sidecar_supplies_unshifted_inputs_without_changing_retained_rows(tmp_path, monkeypatch):
    session, target, table = canonical_history_fixture(tmp_path)
    monkeypatch.setattr(learners, "_saved_sensory_table", lambda *args:table)
    history = learners.prepare_history(session, grid_shape=7)
    np.testing.assert_array_equal(history["sensory_means_deg"][:40], target[:40]+.1)
    np.testing.assert_array_equal(history["sensory_sd_deg"][:40], np.full((40, 2), .6))
    np.testing.assert_array_equal(history["sensory_means_deg"][40:], target[40:]+.2)
    np.testing.assert_array_equal(history["sensory_sd_deg"][40:], np.full((40, 2), .9))
    assert history["sensory_provenance"]["history_only_inferred_steps"] == 40
    assert not history["sensory_provenance"]["latency_shifted"]
    assert history["learning_interval_observed"].all()
    assert history["coverage"].n_steps_history_only_inferred.sum() == 40
    # History-only is NOT a likelihood selection; no original rows are dropped.
    assert history["n_steps"] == len(session["steps"]) == 80


def test_unobserved_history_sidecar_row_stays_missing(tmp_path, monkeypatch):
    session, target, table = canonical_history_fixture(tmp_path)
    session["steps"].loc[45, "sm3_history_observed"] = False
    monkeypatch.setattr(learners, "_saved_sensory_table", lambda *args:table)
    history = learners.prepare_history(session, grid_shape=7)
    assert np.isnan(history["sensory_means_deg"][45]).all()
    assert np.isnan(history["sensory_sd_deg"][45]).all()
    assert not history["learning_input_available"][45]
    assert not history["learning_interval_observed"][45]
    assert history["coverage"].unobserved_learning_exposure_sec.sum() == pytest.approx(.1)


def test_history_sidecar_rejects_coordinate_or_payload_mismatch(tmp_path, monkeypatch):
    session, target, table = canonical_history_fixture(tmp_path)
    monkeypatch.setattr(learners, "_saved_sensory_table", lambda *args:table)
    session["steps"].loc[45, learners.HISTORY_TARGET_COLUMNS[0]] += .5
    with pytest.raises(ValueError, match="identities/coordinates"):
        learners.prepare_history(session, grid_shape=7)
    session["steps"].loc[45, learners.HISTORY_TARGET_COLUMNS[0]] -= .5
    session["steps"] = session["steps"].drop(columns=learners.HISTORY_MEAN_COLUMNS[0])
    with pytest.raises(ValueError, match="missing canonical undelayed"):
        learners.prepare_history(session, grid_shape=7)


@pytest.mark.parametrize("family,parameters",[
    ("positive_evidence", {"alpha":2.}),
    ("rescorla_wagner", {"alpha":2.}),
    ("pearce_hall", {"alpha":2., "eta":1.}),
    ("dual_timescale", {"alpha_slow":.5, "alpha_fast":2., "fast_weight":.5}),
])
def test_missing_two_target_inputs_freeze_fields_without_discarding_physical_rewards(family, parameters):
    session = fixture()
    gap = np.arange(9, 16)
    session["steps"].loc[gap, ["choice_p_left", "choice_p_right"]] = np.nan
    history = learners.prepare_history(session, grid_shape=7, sensory_representation="provided")
    assert not history["learning_interval_observed"][gap].any()
    assert history["event_count"].sum() == len(session["events"])
    assert history["n_reward_events_censored_missing_inputs"] == 1
    assert history["n_reward_events_censored_single_target_gaze"] == 0
    _, maps = learners.replay_values(family, parameters, history, snapshot_indices=[9, 15, 16])
    np.testing.assert_array_equal(maps[9], maps[15])
    np.testing.assert_array_equal(maps[9], maps[16])
    assert history["coverage"].unobserved_learning_exposure_sec.sum() == pytest.approx(.7)


def test_unknown_two_target_gap_does_not_update_ph_associability_at_reward():
    session = fixture()
    session["steps"].loc[:15, ["choice_p_left", "choice_p_right"]] = np.nan
    session["events"] = session["events"].loc[
        session["events"].step.isin([13, 22]) & session["events"].trial.eq(1)].copy()
    history = learners.prepare_history(session, grid_shape=7, sensory_representation="provided")
    eta0 = learners.replay_values("ph", {"alpha":2., "eta":0.}, history)
    eta1 = learners.replay_values("ph", {"alpha":2., "eta":1.}, history)
    np.testing.assert_array_equal(eta0, eta1)
    assert history["event_count"].sum() == 2


def test_stale_states_do_not_make_invalid_gaze_observed_and_nontracking_is_not_missing():
    session = fixture()
    session["steps"].loc[12, "gaze_valid"] = False
    session["steps"].loc[20, ["choice_p_left", "choice_p_right"]] = 0.
    history = learners.prepare_history(session, grid_shape=7, sensory_representation="provided")
    assert history["state_probability_available"].all()
    assert not history["learning_input_available"][12]
    assert history["learning_input_available"][20]
    assert history["n_reward_events_censored_missing_inputs"] == 1
    assert history["coverage"].n_steps_with_learning_inputs.sum() == 79


def test_missing_required_target_kernel_is_not_partial_observed_exposure():
    session = fixture()
    session["steps"].loc[10:11, ["choice_p_left", "choice_p_right"]] = [.5, .5]
    session["sensory_sd_deg"][10, 1] = np.nan
    # A known zero-probability alternative need not contribute a kernel.
    session["steps"].loc[11, ["choice_p_left", "choice_p_right"]] = [1., 0.]
    session["sensory_sd_deg"][11, 1] = np.nan
    history = learners.prepare_history(session, grid_shape=7, sensory_representation="provided")
    assert not history["learning_input_available"][10]
    assert history["learning_input_available"][11]


def test_censored_two_target_gaps_match_numpy_and_jax_on_cpu(monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "true")
    pytest.importorskip("jax")
    session = fixture()
    session["steps"].loc[9:15, ["choice_p_left", "choice_p_right"]] = np.nan
    history = learners.prepare_history(session, grid_shape=5, sensory_representation="provided")
    for family, parameters in (("rw", {"alpha":2.}), ("ph", {"alpha":2., "eta":.7}),
            ("dt", {"alpha_slow":.5, "alpha_fast":2., "fast_weight":.5})):
        expected = learners.replay_values(family, parameters, history, engine="numpy")
        actual = learners.replay_values(family, parameters, history, engine="jax")
        np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)
