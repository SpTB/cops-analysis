"""No future leakage, block borrowing, or dynamic target relabeling."""

import numpy as np
import pandas as pd
import pytest

import systemid_states as states


def trial(number=1, session=1, n_targets=2):
    return {"date": "2026.07.06", "session_id": f"lychee_2026.07.06_s{session:02d}",
            "session_number": session, "trial": number, "n_targets": n_targets,
            "bg": 1., "coherence": .8, "time": np.arange(0, .501, .002),
            "step_time": np.array([0., .1, .2, .3, .4]),
            "targets": np.tile([[-4., 0.], [4., 0.]], (5, 1, 1))}


def prediction_table():
    return pd.DataFrame({
        "animal": ["lychee"]*3, "date": ["2026.07.06"]*3,
        "block": [1]*3, "trial_no": [1]*3, "fold": [2]*3,
        "time_sec": [.05, .075, .3], "backgroundNoiseLvl": [1.]*3,
        "targetVisibility": [.8]*3, "filtered_pTLeft": [.95, .01, .01],
        "filtered_pTRight": [.01, .95, .01], "filtered_pNonTracking": [.04, .04, .98],
    })


def write_predictions(tmp_path, frame=None, suffix=""):
    path = tmp_path/f"lychee_2026.07.06_targetidsens3_distance_gated_random_effect_cv{suffix}_predictions.csv"
    (prediction_table() if frame is None else frame).to_csv(path, index=False)
    return path


def test_strict_prior_and_gap():
    raw = trial()
    raw.update(state_time=np.array([.1, .125, .3]),
               state_probabilities=np.array([[.95, .01, .04], [.01, .95, .04], [.01, .01, .98]]),
               state_max_age_sec=.0375)
    p, time, reason = states.lookup_pre_states(raw, [.1, .125, .13, .2, .31])
    assert np.isnan(p[0]).all()
    assert time[1] == .1 and p[1, 0] == .95
    assert p[2, 1] == .95
    assert reason[3] == "state_gap" and np.isnan(p[3]).all()
    assert states.select_pre_reference(raw, .31) == (None, "nontracking")


def test_one_target_always_model_free_and_two_target_strict():
    assert states.resolve_reference_source(trial(n_targets=1), "pre_filtered") == "model-free"
    assert states.select_pre_reference(trial(n_targets=1), .1) == (0, "single_target")
    with pytest.raises(ValueError, match="not attached"):
        states.select_pre_reference(trial(), .1)
    assert states.resolve_reference_source(trial()) == "pre_filtered"


def test_attach_latest_revision_and_missing_trial(tmp_path):
    write_predictions(tmp_path)
    latest = write_predictions(tmp_path, suffix="_v03")
    dataset = {"trials": [trial(), trial(number=2), trial(n_targets=1)]}
    result = states.attach_sm3_states(dataset, tmp_path, "lychee", verify_identity=False,
                                      max_state_age_sec=.04)
    assert result["state_sources"].prediction_path.iloc[0] == str(latest)
    assert "state_time" not in dataset["trials"][0]  # no mutation
    assert result["state_coverage"].status.tolist() == ["attached", "missing_trial"]
    assert result["trials"][0]["state_is_held_out"]
    assert result["trials"][1]["state_time"].size == 0
    assert states.select_pre_reference(result["trials"][1], .1)[0] is None
    assert "state_time" not in result["trials"][2]


def test_no_other_block_borrowing(tmp_path):
    write_predictions(tmp_path)
    with pytest.raises(FileNotFoundError, match="block 2"):
        states.attach_sm3_states({"trials": [trial(session=2)]}, tmp_path, "lychee",
                                 verify_identity=False)


def test_validate_heldout_fold_and_condition(tmp_path):
    table = prediction_table()
    table.loc[1, "fold"] = 3
    path = write_predictions(tmp_path, table)
    with pytest.raises(ValueError, match="multiple CV folds"):
        states.attach_sm3_states({"trials": [trial()]}, tmp_path, "lychee", verify_identity=False)
    table = prediction_table()
    table["targetVisibility"] = .9
    table.to_csv(path, index=False)
    with pytest.raises(ValueError, match="visibility mismatch"):
        states.attach_sm3_states({"trials": [trial()]}, tmp_path, "lychee", verify_identity=False)


def test_identity_verified_and_once_swapped(tmp_path):
    import joblib
    root = tmp_path/"preds"
    root.mkdir()
    write_predictions(root)
    raw = trial()
    data = {"trial_idx": [1], "t_rel": np.array([np.arange(0, .401, .1)]),
            "x1": raw["targets"][None, :, 1], "x2": raw["targets"][None, :, 0],
            "position_unit": "deg"}
    artifact = {"independent": {"block_results": [
        {"block": 1, "model": {"sensory_model": {"_data": data}}}]}}
    (tmp_path/"fits").mkdir()
    path = tmp_path/"fits"/"lychee_2026.07.06_targetidsens3_distance_gated_random_effect_cv.joblib"
    joblib.dump(artifact, path)
    result = states.attach_sm3_states({"trials": [raw]}, tmp_path, "lychee")
    linked = result["trials"][0]
    assert linked["state_identity_verified"] and linked["state_identity_swapped"]
    np.testing.assert_allclose(linked["state_probabilities"][0], [.01, .95, .04])
    assert result["state_coverage"].identity_position_error_deg.iloc[0] == 0


def test_numeric_identity_does_not_relabel_crossings():
    raw = trial()
    raw["targets"] = np.array([[[x, 0.], [-x, 0.]] for x in [-4, -2, 1, 3, 4]])
    record = {"time": raw["step_time"], "targets": raw["targets"][:, ::-1]}
    swapped, error, margin, _ = states._verify_identity(raw, record)
    assert swapped and error == 0 and margin > 1


def test_missing_numeric_fit_is_not_silently_ignored(tmp_path):
    write_predictions(tmp_path)
    with pytest.raises(FileNotFoundError, match="Matched SM3 fit"):
        states.attach_sm3_states({"trials": [trial()]}, tmp_path, "lychee")


def test_saved_preprocessing_options_are_reported_not_assumed_causal(tmp_path):
    from scipy.io import savemat
    path = tmp_path/"paired_export.mat"
    savemat(path, {"opts": {"gazeAgg": "median", "lowpassHz": 5.,
                            "interpBlinkSec": .15}})
    metadata = states._preprocessing_metadata([str(path), str(path)])
    assert metadata["gaze_lowpass_hz"] == 5.
    assert metadata["gaze_interp_blink_sec"] == .15
    assert metadata["gaze_aggregation"] == "median"
    assert not metadata["state_preprocessing_causal"]
    assert metadata["preprocessing_metadata_status"] == "verified_saved_opts"


def test_identity_qa_ignores_nominal_padding_and_uses_physical_source(tmp_path):
    import joblib
    raw = trial(session=3)
    raw["source_path"] = "raw_source_3.mat"
    times = np.r_[raw["step_time"], [.6, .7, .8, .9, 1.]]
    positions = np.concatenate((raw["targets"], np.full((5, 2, 2), 99.)))
    data = {"trial_idx": [1], "t_rel": times[None],
            "x1": positions[None, :, 0], "x2": positions[None, :, 1],
            "mask": np.array([[True]*5+[False]*5]), "source_block": [3],
            "position_unit": "deg"}
    artifact = {"independent": {"block_results": [
        {"block": 1, "raw_path": "raw_source_1.mat",
         "model": {"sensory_model": {"_data": data}}}],
        "day_data": {"physical_block_table": pd.DataFrame({
            "block": [1, 3], "raw_path": ["raw_source_1.mat", "raw_source_3.mat"]})}}}
    (tmp_path/"fits").mkdir()
    (tmp_path/"preds").mkdir()
    fit = tmp_path/"fits"/"lychee_2026.07.06_targetidsens3_distance_gated_random_effect_cv.joblib"
    joblib.dump(artifact, fit)
    prediction = tmp_path/"preds"/(fit.stem+"_predictions.csv")
    records, _, _ = states._identity_records(prediction)
    record = records[(3, 1)]
    assert record["source_path"] == "raw_source_3.mat"
    assert len(record["time"]) == 5
    assert states._verify_identity(raw, record)[1] == 0


def internal_artifact(tmp_path, mappings, trial_ids):
    """Small saved CV artifact with day-wide internal CSV block identifiers."""
    import joblib
    root = tmp_path/"preds"
    root.mkdir()
    rows, fitted = [], []
    for mapping, original_trial in zip(mappings, trial_ids):
        csv_block, physical_file, joint, source = mapping
        raw = trial(number=original_trial, session=physical_file)
        data = {"trial_idx": [original_trial], "t_rel": raw["step_time"][None],
                "x1": raw["targets"][None, :, 0], "x2": raw["targets"][None, :, 1],
                "mask": np.ones((1, 5), bool), "source_block": [csv_block],
                "joint_block": [joint], "position_unit": "deg"}
        fitted.append({"block": csv_block, "raw_path": source,
                       "model": {"sensory_model": {"_data": data}}})
        table = prediction_table()
        table["block"] = csv_block
        table["trial_no"] = original_trial
        rows.append(table)
    prediction = write_predictions(root, pd.concat(rows, ignore_index=True))
    physical = pd.DataFrame(mappings, columns=["block", "source_file_block", "internal_block", "raw_path"])
    artifact = {"independent": {"block_results": fitted,
                               "day_data": {"config": {"source_folder": "rewSwitches",
                                                        "split_internal_blocks": True},
                                            "physical_block_table": physical}}}
    (tmp_path/"fits").mkdir()
    fit = tmp_path/"fits"/(prediction.stem.removesuffix("_predictions")+".joblib")
    joblib.dump(artifact, fit)
    return prediction


def test_rewswitches_maps_internal_blocks_and_retains_original_trial_ids(tmp_path):
    internal_artifact(tmp_path, [(1, 1, 1, "source1.mat"), (2, 1, 2, "source1.mat")], [1, 61])
    raw = trial(number=61)
    raw.update(joint_block=2, source_path="source1.mat", source_folder="rewSwitches")
    result = states.attach_sm3_states({"trials": [raw]}, tmp_path, "lychee")
    linked = result["trials"][0]
    assert linked["session_number"] == 1 and linked["trial"] == 61
    assert linked["state_prediction_block"] == 2 and linked["state_identity_verified"]
    assert result["state_coverage"].prediction_block.iloc[0] == 2
    assert result["state_sources"].prediction_blocks_are_internal.iloc[0]
    assert "_prediction_block_lookup" not in result["state_sources"].columns


def test_rewswitches_two_files_can_have_the_same_original_trial_number(tmp_path):
    internal_artifact(tmp_path, [(1, 1, 1, "source1.mat"), (7, 2, 1, "source2.mat")], [1, 1])
    raw = trial(session=2)
    raw.update(joint_block=1, source_path="source2.mat", dataset="rewSwitches")
    # Even with numeric position QA off, internal-block provenance must be
    # loaded. Physical source-file 2 is NOT prediction/internal block 2.
    result = states.attach_sm3_states({"trials": [raw]}, tmp_path, "lychee", verify_identity=False)
    assert result["trials"][0]["state_prediction_block"] == 7
    assert len(result["trials"][0]["state_time"]) == 3


def test_rewswitches_missing_joint_or_wrong_physical_source_never_guesses(tmp_path):
    internal_artifact(tmp_path, [(1, 1, 1, "source1.mat")], [1])
    raw = trial()
    raw.update(source_path="source1.mat", dataset="rewSwitches")
    with pytest.raises(ValueError, match="joint_block"):
        states.attach_sm3_states({"trials": [raw]}, tmp_path, "lychee")
    raw.update(joint_block=1, source_path="wrong_source.mat")
    with pytest.raises(ValueError, match="physical source-file mismatch"):
        states.attach_sm3_states({"trials": [raw]}, tmp_path, "lychee")


def test_rewswitches_wrong_joint_block_does_not_silently_drop_real_trial(tmp_path):
    internal_artifact(tmp_path, [(1, 1, 1, "source1.mat"), (2, 1, 2, "source1.mat")], [1, 61])
    raw = trial(number=61)
    raw.update(joint_block=1, source_path="source1.mat", dataset="rewSwitches")
    with pytest.raises(ValueError, match="joint_block disagrees"):
        states.attach_sm3_states({"trials": [raw]}, tmp_path, "lychee")


def test_explicit_exclude_can_return_single_target_only_or_empty_with_audit(tmp_path):
    write_predictions(tmp_path)
    two = trial(session=2)
    one = trial(n_targets=1)
    result = states.attach_sm3_states({"trials": [two, one]}, tmp_path, "lychee",
                                      verify_identity=False, missing_source="exclude")
    assert len(result["trials"]) == 1 and result["trials"][0]["n_targets"] == 1
    assert result["state_coverage"].status.tolist() == ["excluded_missing_source"]
    empty = states.attach_sm3_states({"trials": [two]}, tmp_path, "lychee",
                                     verify_identity=False, missing_source="exclude")
    assert not empty["trials"] and len(empty["state_coverage"]) == 1
    # Explicit exclusion also permits an unfitted date without borrowing the
    # preceding day's CSV or discarding the requested source audit.
    two["date"] = "2026.07.07"
    missing = states.attach_sm3_states({"trials": [two]}, tmp_path, "lychee",
                                       verify_identity=False, missing_source="exclude")
    assert not missing["trials"] and missing["state_sources"].empty


def test_source_folder_provenance_cannot_borrow_same_named_file_from_other_task():
    with pytest.raises(ValueError, match="physical source-file mismatch"):
        states._check_source_path("Y:/data/lychee/date/rewSwitches/session.mat",
                                  "Y:/data/lychee/date/experimental/session.mat")
    states._check_source_path("/mnt/y/data/lychee/date/rewSwitches/session.mat",
                              "Y:/data/lychee/date/rewSwitches/session.mat")
