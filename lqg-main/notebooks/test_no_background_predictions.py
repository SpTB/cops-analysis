"""Control exports must carry the same held-out quantities as SM3 background rows."""
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import pytest

import no_background as nb


def fixture():
    valid = np.array([[True, False, True], [True, True, True]])
    data = dict(mask=valid, x1=np.zeros((2, 3, 2)), x2=np.ones((2, 3, 2)),
        reward_center=np.zeros((2, 2)), source_block=np.array([3, 7]),
        trial_idx=np.array([101, 202]), step=np.tile(np.arange(1, 4), (2, 1)),
        t_rel=np.tile(np.arange(3)*.1, (2, 1)), background=np.full(2, -1.),
        visibility=np.ones(2), position_unit="deg")
    def fit(row, latency):
        return dict(test_rows=[row], sensorimotor_latency_ms=latency,
            sensory_sd_zero_speed=.7, beta_velocity=.2, sigma_motor=.5,
            p_switch=.1, acquisition_rate_per_s=2., loss_rate_per_s=.1)
    model = dict(sensory_model=dict(_data=data), config={},
        nontracking_emission_model={"test_gate": True}, fold_for_row=np.array([2, 1]),
        condition_for_row=np.zeros(2, int), cv_observation_mask=valid,
        fold_results=[dict(fold=1, condition_fits=[fit(1, 225.)]),
                      dict(fold=2, condition_fits=[fit(0, 150.)])])
    result = dict(animal="lychee", date="2026.07.29", condition_results=[dict(model=model)])
    estimates = {}
    for k, estimate in enumerate(("predictive", "filtered", "smoothed")):
        estimates[estimate] = np.broadcast_to(np.roll([.6, .3, .1], k), (2, 3, 3)).copy()
        xi = np.broadcast_to(np.roll(np.arange(1., 10.).reshape(3, 3)/45., k, axis=0), (2, 3, 3, 3)).copy()
        xi[:, 0] = np.nan  # no previous interval at trial start
        estimates[estimate+"_pairwise"] = xi
    estimates.update(score_mask=valid, gain=np.full((2, 3, 2), .4),
        sensory_variance=np.broadcast_to([1., 4.], (2, 3, 2)).copy(),
        total_variance=np.broadcast_to([1.25, 4.25], (2, 3, 2)).copy())
    return result, estimates


def export(result, estimates):
    def evaluate(subset, *args, **kwargs):
        assert kwargs["return_posterior"] is True
        return {k: v[subset["rows"]].copy() for k, v in estimates.items()}
    with patch.object(nb.tid, "_targetidsens_subset", side_effect=lambda data, rows: {"rows": rows}), \
         patch.object(nb.tid, "_evaluate_targetidsens3", side_effect=evaluate):
        return nb.sm3_prediction_rows(result)


def test_all_derived_columns_and_provenance_survive_control_export():
    result, estimates = fixture()
    frame = export(result, estimates)
    assert len(frame) == 5
    assert set(frame.fit_scope) == {"no_background_isolated"}
    assert set(zip(frame.block, frame.trial_no, frame.fold)) == {(3, 101, 2), (7, 202, 1)}
    assert frame.backgroundNoiseLvl.eq(-1.).all()
    assert frame.condition.eq(1).all()
    assert frame.loc[frame.block.eq(3), "sensorimotor_latency_ms"].eq(150.).all()
    assert frame.loc[frame.block.eq(7), "sensorimotor_latency_ms"].eq(225.).all()
    np.testing.assert_array_equal(frame.sensory_sd_TLeft_deg, 1.)
    np.testing.assert_array_equal(frame.sensory_sd_TRight_deg, 2.)
    valid = estimates["score_mask"]
    names = ("TLeft", "TRight", "NonTracking")
    for estimate in ("predictive", "filtered", "smoothed"):
        for state, name in enumerate(names):
            np.testing.assert_allclose(frame[f"{estimate}_p{name}"], estimates[estimate][..., state][valid])
        for origin, origin_name in enumerate(names):
            for dest, dest_name in enumerate(names):
                np.testing.assert_allclose(frame[f"{estimate}_xi{origin_name}{dest_name}"],
                    estimates[estimate+"_pairwise"][..., origin, dest][valid], equal_nan=True)
        xi = estimates[estimate+"_pairwise"]
        denominator = xi[..., :2, :2].sum(axis=(-2, -1))
        expected = (xi[..., 0, 1]+xi[..., 1, 0])/denominator
        np.testing.assert_allclose(frame[f"{estimate}_pSwitchGivenTracking"], expected[valid], equal_nan=True)
    # Initial xi is genuinely undefined, not a manufactured no-switch event.
    assert frame.loc[frame.step.eq(1), "smoothed_xiTLeftTLeft"].isna().all()


def test_old_evaluator_variance_fallback_is_motor_noise_subtracted():
    result, estimates = fixture()
    del estimates["sensory_variance"]
    frame = export(result, estimates)
    np.testing.assert_array_equal(frame.sensory_sd_TLeft_deg, 1.)
    np.testing.assert_array_equal(frame.sensory_sd_TRight_deg, 2.)


def test_duplicate_or_missing_heldout_rows_are_rejected():
    result, estimates = fixture()
    duplicate = deepcopy(result)
    duplicate["condition_results"][0]["model"]["fold_results"].append(
        deepcopy(result["condition_results"][0]["model"]["fold_results"][0]))
    with pytest.raises(ValueError, match="duplicated"):
        export(duplicate, estimates)
    missing = deepcopy(result)
    missing["condition_results"][0]["model"]["fold_results"].pop()
    with pytest.raises(ValueError, match="lack a held-out fold"):
        export(missing, estimates)


def test_zero_tracking_pair_mass_keeps_switch_probability_undefined():
    result, estimates = fixture()
    for estimate in ("predictive", "filtered", "smoothed"):
        estimates[estimate+"_pairwise"][:, 2, :2, :2] = 0.
    frame = export(result, estimates)
    for estimate in ("predictive", "filtered", "smoothed"):
        assert frame.loc[frame.step.eq(3), f"{estimate}_pSwitchGivenTracking"].isna().all()
