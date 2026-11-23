"""Complete SM3 re-export contracts: no refit and no silent control loss."""
from copy import deepcopy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

import sm3_exports as exports


def artifact():
    calibration = dict(condition_fits=[dict(backgroundNoiseLvl=-1., targetVisibility=1., sensory_sd_zero_speed=.7)])
    model = dict(config=dict(initial_tracking_probability=.99, screen_area=100.),
                 nontracking_emission_model=dict(kind="distance-gated", exclusion_radius=4.))
    return dict(animal="lychee", date="2026.07.29", hard_threshold=.9,
        independent=dict(calibration=calibration, day_data=dict(animal="lychee", date="2026.07.29", source="same physical file",
                         blocks=[dict(block=1, data=dict(trial_idx=np.array([1]), source_block=np.array([1])))]),
                         block_results=[dict(model=deepcopy(model))]),
        random_cv=dict(schema="new-shared-beta", beta=1.4),
        no_background=dict(schema="isolated-no-background-targetidsens3-cv-v1",
            animal="lychee", date="2026.07.29", fixed_parameter_source="one-target calibration",
            condition_results=[dict(condition_pair=(-1., 1.),
                one_target_sensory_fit=deepcopy(calibration["condition_fits"][0]), model=model)]))


def test_compatibility_allows_metadata_and_new_random_cv_but_not_different_fits():
    old = artifact()
    new = deepcopy(old)
    new.pop("no_background")
    new["independent"]["config"] = dict(optimize_independent=True)
    old["independent"]["config"] = {}
    new["random_cv"] = dict(schema="different genuine fit", beta=2.)
    assert exports.control_compatibility(new, old)[0]
    new["independent"]["config"]["optimize_independent"] = False
    assert not exports.control_compatibility(new, old)[0]
    new["independent"] = deepcopy(old["independent"])
    new["independent"]["calibration"]["condition_fits"][0]["sensory_sd_zero_speed"] = 2.
    assert not exports.control_compatibility(new, old)[0]


def test_control_wrong_geometry_or_calibration_rejected():
    old = artifact()
    new = deepcopy(old)
    new.pop("no_background")
    old["no_background"]["condition_results"][0]["model"]["nontracking_emission_model"]["exclusion_radius"] = 7.
    assert not exports.control_compatibility(new, old)[0]
    old = artifact()
    old["no_background"]["condition_results"][0]["one_target_sensory_fit"]["sensory_sd_zero_speed"] = 2.
    assert not exports.control_compatibility(new, old)[0]


def test_inheritance_retains_new_core_and_records_donor(tmp_path):
    old = artifact()
    path = tmp_path/"lychee_2026.07.29_targetidsens3_distance_gated_random_effect_cv.joblib"
    joblib.dump(old, path)
    new = deepcopy(old)
    new.pop("no_background")
    new["random_cv"]["beta"] = 3.
    result = exports.inherit_saved_controls(new, tmp_path, required=True)
    assert result["random_cv"] is new["random_cv"]
    assert result["random_cv"]["beta"] == 3.
    assert joblib.hash(result["no_background"]) == joblib.hash(old["no_background"])
    assert result["no_background_provenance"]["donor_sha256"] == exports.file_sha256(path)
    assert "no_background" not in new


def test_complete_prediction_export_appends_controls_and_rejects_duplicate_keys(monkeypatch):
    import sm3_day
    import no_background
    main = pd.DataFrame(dict(block=[1], trial_no=[1], step=[1], backgroundNoiseLvl=[1.]))
    controls = pd.DataFrame(dict(block=[1], trial_no=[2], step=[1], backgroundNoiseLvl=[-1.], sensory_sd_TLeft_deg=[.4]))
    monkeypatch.setattr(sm3_day, "_prediction_rows", lambda *a: main.copy())
    monkeypatch.setattr(no_background, "sm3_prediction_rows", lambda *a: controls.copy())
    combined = exports.complete_prediction_rows(artifact())
    assert combined.trial_no.tolist() == [1, 2]
    controls["trial_no"] = 1
    with pytest.raises(ValueError, match="duplicate"):
        exports.complete_prediction_rows(artifact())


def test_legacy_control_nan_columns_trigger_rebuild_not_trial_start_xi():
    columns = ["sensory_sd_TLeft_deg", "sensory_sd_TRight_deg", "sensorimotor_latency_ms", "smoothed_xiTLeftTLeft"]
    table = pd.DataFrame([[.4, .4, 150., np.nan], [.4, .4, 150., .8]], columns=columns)
    assert not exports.derived_columns_missing(table, columns)
    table.loc[1, columns[:3]] = np.nan
    assert exports.derived_columns_missing(table, columns)


def test_saver_preserves_existing_controls_and_new_background_model(tmp_path, monkeypatch):
    import sm3_day
    old = artifact()
    (tmp_path/"fits").mkdir()
    joblib.dump(old, tmp_path/"fits/lychee_2026.07.29_targetidsens3_distance_gated_random_effect_cv.joblib")
    new = deepcopy(old)
    new["random_cv"]["beta"] = 3.
    table = pd.DataFrame(dict(block=[1, 1], trial_no=[1, 2], step=[1, 1], backgroundNoiseLvl=[1., -1.]))
    monkeypatch.setattr(exports, "complete_prediction_rows", lambda saved: table)
    paths = sm3_day.save_sm3_day_random_effect_cv(new["independent"], new["random_cv"], tmp_path)
    restored = joblib.load(paths["fit"])
    assert restored["random_cv"]["beta"] == 3.
    assert restored["no_background"]["condition_results"]
    assert set(pd.read_csv(paths["predictions"]).backgroundNoiseLvl) == {-1., 1.}


def test_legacy_loader_reconstructs_control_derived_rows(tmp_path, monkeypatch):
    import vallearn
    root = tmp_path
    (root/"fits").mkdir()
    (root/"preds").mkdir()
    prediction = root/"preds/test_predictions.csv"
    pd.DataFrame(dict(block=[1], trial_no=[7], step=[1])).to_csv(prediction, index=False)
    joblib.dump({}, root/"fits/test.joblib")
    names = ("TLeft", "TRight", "NonTracking")
    row = dict(block=1, trial_no=7, step=1, sensory_sd_TLeft_deg=.4,
        sensory_sd_TRight_deg=.5, sensorimotor_latency_ms=150., smoothed_pSwitchGivenTracking=.2)
    row.update({f"smoothed_xi{a}{b}": .1 for a in names for b in names})
    monkeypatch.setattr(exports, "complete_prediction_rows", lambda *a: pd.DataFrame([row]))
    joined = vallearn._attach_sm3_derived_predictions(pd.DataFrame(dict(trial=[7], step=[1])), prediction, 1, "smoothed")
    assert joined.choice_xi_LR.iloc[0] == .1
    assert joined.sensory_sd_TLeft_deg.iloc[0] == .4


def test_batch_resolves_selected_paired_version(tmp_path):
    import batch_sm
    (tmp_path/"preds").mkdir()
    (tmp_path/"fits").mkdir()
    stem = "lychee_2026.07.29_targetidsens3_distance_gated_random_effect_cv"
    for version in ("", "_v03"):
        (tmp_path/"fits"/(stem+version+".joblib")).touch()
        (tmp_path/"preds"/(stem+version+"_predictions.csv")).touch()
    fit, pred = batch_sm._saved_paths(tmp_path, "lychee", "2026.07.29", "SM3")
    assert "_v03" in fit.name and "_v03" in pred.name


def test_precomputed_export_cannot_silently_drop_part_of_controls(monkeypatch):
    import no_background
    expected = pd.DataFrame(dict(block=[1, 1], trial_no=[7, 8], step=[1, 1], backgroundNoiseLvl=[-1., -1.]))
    monkeypatch.setattr(no_background, "sm3_prediction_rows", lambda *a: expected)
    with pytest.raises(ValueError, match="incomplete"):
        exports.validate_precomputed_controls(artifact(), expected.iloc[:1])
    exports.validate_precomputed_controls(artifact(), expected.copy())
