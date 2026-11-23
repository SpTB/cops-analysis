from pathlib import Path
import sys

import numpy as np
import pandas as pd


NOTEBOOK_DIR = Path(__file__).resolve().parents[1] / "notebooks"
sys.path.insert(0, str(NOTEBOOK_DIR))

import rewlearn


def _synthetic_reward_steps(n_trials=50, steps_per_trial=4, tau=12.0):
    rng = np.random.default_rng(4)
    rows = []
    for trial in range(1, n_trials + 1):
        excess = 0.75 + 4.0 * np.exp(-(trial - 1) / tau)
        for step in range(1, steps_per_trial + 1):
            observed = excess + rng.normal(0, 0.08)
            rows.append(
                {
                    "trial": trial,
                    "step": step,
                    "step_onset_abs": (trial - 1) * 10 + step,
                    "reward_event_count_in_step": int(step == steps_per_trial),
                    "gaze_x_px": (1.0 + observed) * 10,
                    "gaze_y_px": 0.0,
                    "gaze_valid": True,
                    "model_mask": True,
                    "t_left_x_px": 10.0,
                    "t_left_y_px": 0.0,
                    "t_right_x_px": 30.0,
                    "t_right_y_px": 0.0,
                    "reward_center_x_px": 0.0,
                    "reward_center_y_px": 0.0,
                    "reward_sigma_px": 10.0,
                    "reward_sigma_deg": 1.0,
                    "reward_radius_px": 20.0,
                    "gauss_scalar": 5.0,
                }
            )
    return pd.DataFrame(rows)


def test_control_matches_gaze_minus_closer_target_distance():
    table = rewlearn.build_gaze_reward_learning_table(
        _synthetic_reward_steps(n_trials=1, steps_per_trial=1)
    )
    row = table.iloc[0]
    assert np.isclose(row.closer_target_reward_distance_deg, 1.0)
    assert np.isclose(
        row.excess_gaze_reward_distance_deg,
        row.gaze_reward_distance_deg - row.closer_target_reward_distance_deg,
    )
    assert row.exposure_trial == 0
    assert row.exposure_time_sec == 0
    assert row.exposure_reward == 0


def test_trial_time_constant_recovery():
    true_tau = 12.0
    table = rewlearn.build_gaze_reward_learning_table(
        _synthetic_reward_steps(tau=true_tau)
    )
    result = rewlearn.fit_gaze_reward_learning(
        table, exposure="trial", n_bootstrap=0
    )
    assert result["success"]
    assert abs(result["tau"] - true_tau) < 2.0
    assert result["improvement_deg"] > 0


def test_reward_exposure_is_strictly_prior_to_step():
    table = rewlearn.build_gaze_reward_learning_table(
        _synthetic_reward_steps(n_trials=3, steps_per_trial=2)
    )
    assert table.exposure_reward.tolist() == [0, 0, 1, 1, 2, 2]


def test_hmm_choice_and_total_regret_decomposition():
    steps = _synthetic_reward_steps(n_trials=2, steps_per_trial=2)
    predictions = steps[["trial", "step"]].rename(columns={"trial": "trial_no"})
    predictions["smoothed_pTLeft"] = 0.75
    predictions["smoothed_pTRight"] = 0.20
    predictions["smoothed_pNonTracking"] = 0.05
    attached = rewlearn.attach_hmm_target_probabilities(steps, predictions)
    table = rewlearn.build_reward_regret_table(attached)

    first = table.iloc[0]
    conditional_left = 0.75 / 0.95
    expected_selected = (
        conditional_left * first.target_left_reward_points
        + (1 - conditional_left) * first.target_right_reward_points
    )
    assert np.isclose(first.choice_selected_reward_points, expected_selected)
    assert np.isclose(
        first.choice_regret_reward_points,
        first.target_oracle_reward_points - expected_selected,
    )
    assert first.choice_regret_valid
    assert first.total_regret_valid


def test_regret_time_constant_fit_runs():
    steps = _synthetic_reward_steps()
    steps["choice_p_left"] = 0.5 + 0.45 * (
        1 - np.exp(-(steps["trial"] - 1) / 12.0)
    )
    steps["choice_p_right"] = 1 - steps["choice_p_left"]
    steps["choice_p_nontracking"] = 0.0
    table = rewlearn.build_reward_regret_table(steps)
    result = rewlearn.fit_reward_regret_learning(
        table, regret="choice", exposure="trial", n_bootstrap=0
    )
    assert result["success"]
    assert result["improvement_reward_points"] > 0
