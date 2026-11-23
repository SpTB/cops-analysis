import numpy as np
import pytest

import systemid as sid
_ENTRYPOINT_BEFORE_FAST_IMPORT = sid._fit_models
import systemid_fast as fast
from test_systemid import synthetic_prepared


@pytest.mark.parametrize("kind", ["gain", "timing", "bias", "null"])
def test_models_and_gain_updates_match_reference(kind):
    prepared, _ = synthetic_prepared(kind, n_trials=12, events_per_trial=25)
    e, y = prepared["events"], prepared["response_velocity"]
    e["condition"] = np.where(e.trial % 2, "first", "second")
    y[::11, 2:5] = np.nan
    conditions = sid._condition_order(e)
    expected = fast._REFERENCE(e, y, conditions, .001, sid.MODELS)
    actual = fast.fit_models(e, y, conditions, .001, sid.MODELS)
    for model in sid.MODELS:
        np.testing.assert_allclose(sid._predict(actual[model], e), sid._predict(expected[model], e), atol=1e-8, rtol=1e-8)
        assert actual[model]["names"] == expected[model]["names"]
    np.testing.assert_allclose(actual["proximity_gain"]["gain_slope"], expected["proximity_gain"]["gain_slope"], atol=1e-9)
    assert actual["proximity_gain"]["alternating_cycles"] == expected["proximity_gain"]["alternating_cycles"]


def test_sparse_and_dense_missing_lag_cases_match():
    prepared, _ = synthetic_prepared("gain", n_trials=8, events_per_trial=20)
    e, y = prepared["events"], prepared["response_velocity"]
    y[20:, 2] = np.nan
    y[::5, 1] = np.nan
    expected = fast._REFERENCE(e, y, ["condition"], .001, sid.MODELS)
    actual = fast.fit_models(e, y, ["condition"], .001, sid.MODELS)
    for model in sid.MODELS:
        np.testing.assert_allclose(sid._predict(actual[model], e), sid._predict(expected[model], e), atol=1e-8, rtol=1e-8)


def test_import_does_not_install_or_change_original_fitter():
    assert sid._fit_models is _ENTRYPOINT_BEFORE_FAST_IMPORT


def test_nonfinite_added_predictor_preserves_model_specific_masks():
    prepared, _ = synthetic_prepared("gain", n_trials=6, events_per_trial=12)
    e, y = prepared["events"], prepared["response_velocity"]
    e.loc[::7, "p_reference"] = np.nan
    expected = fast._REFERENCE(e, y, ["condition"], .001, ("baseline",))
    actual = fast.fit_models(e, y, ["condition"], .001, ("baseline",))
    np.testing.assert_allclose(actual["baseline"]["coef"], expected["baseline"]["coef"])


def test_constant_and_near_constant_columns_preserve_predictions():
    prepared, _ = synthetic_prepared("gain", n_trials=8, events_per_trial=20)
    e, y = prepared["events"], prepared["response_velocity"]
    e["previous_velocity_x"] = 2.
    e["previous_velocity_y"] = 1e-12*np.arange(len(e))
    e["separation"] = .123456789
    e["p_alternative"] = .4+1e-14*np.arange(len(e))
    expected = fast._REFERENCE(e, y, ["condition"], .001, sid.MODELS)
    actual = fast.fit_models(e, y, ["condition"], .001, sid.MODELS)
    for model in sid.MODELS:
        np.testing.assert_allclose(sid._predict(actual[model], e), sid._predict(expected[model], e), atol=1e-8, rtol=1e-8)
