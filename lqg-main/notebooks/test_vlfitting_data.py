"""Task/animal provenance and continuous physical-session history regressions."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import vlfitting_data as data
from cops_animals import expand_animals


def session(number=1, *, internal=None, prediction_block=None, path=None):
    original = np.array([1, 2]) if internal in (None, 1) else np.array([3, 4])
    trial_id = np.arange(1, 3) if internal is not None else original
    center = -5. if internal in (None, 1) else 5.
    trials = pd.DataFrame({"trial": trial_id, "reward_duration_sec": .25,
                           "reward_center_x_px": center})
    steps = pd.DataFrame({"trial": trial_id, "step": 1,
                          "step_onset_abs": 100.+original*20,
                          "reward_center_x_px": center, "reward_center_y_px": 0.,
                          "reward_event_count_in_step": 1,
                          "hmm_probability_available": True,
                          "choice_p_left": .8, "choice_p_right": .1,
                          "choice_p_nontracking": .1,
                          "choice_xi_LL": .7, "choice_xi_LR": .1})
    events = pd.DataFrame({"trial": trial_id, "event": 1,
                           "reward_time_abs": 100.5+original*20})
    if internal is not None:
        for table in (trials, steps, events):
            table["source_trial"] = original
            table["joint_block"] = internal
            table["joint_block_trial"] = trial_id
    return {"schema": "value-learning-session-v1", "animal": "lychee",
            "date": "2026.09.24", "session": number,
            "internal_block": internal, "prediction_block": prediction_block,
            "predictor_state_estimate": "filtered", "outcome_state_estimate": "smoothed",
            "path": path or Path(f"physical{number}.mat"), "predictions_path": Path("preds.csv"),
            "ex": {"original_whole_file": True}, "gaze_export_path": Path("gaze.mat"),
            "trials": trials, "events": events, "steps": steps,
            "summary": {"n_selected_trials": 2, "n_selected_steps": 2,
                        "n_selected_reward_events": 2, "n_hmm_probability_steps": 2}}


def mock_modules(monkeypatch, tmp_path):
    calls = []
    def normalize_date(value):
        return {"sep24": "2026.09.24", "sep30": "2026.09.30"}.get(value, value)
    def files(root, animal, date, source_folder):
        return [tmp_path/animal/source_folder/f"physical{i}.mat" for i in (1, 2)]
    def select(values, date, count):
        return list(range(1, count+1)) if values is None else list(np.atleast_1d(values))
    def exp1(root, preds, animal, start, stop, **kwargs):
        calls.append(("exp1", animal, kwargs))
        current = session(path=files(root, animal, start, "experimental")[0])
        current["animal"] = animal
        return {"sessions": [current], "failures": pd.DataFrame()}
    def reward(root, animal, date, number, **kwargs):
        calls.append(("reward", animal, number, kwargs))
        return {"path": files(root, animal, date, "rewSwitches")[number-1],
                "steps": pd.DataFrame({"joint_block": [1, 2]})}
    def value(root, preds, animal, start, stop, **kwargs):
        calls.append(("internal", animal, kwargs))
        return session(kwargs["session"], internal=kwargs["internal_block"],
                       prediction_block=kwargs["prediction_block"],
                       path=kwargs["reward_session"]["path"])
    backend = SimpleNamespace(
        multi=SimpleNamespace(load_value_sessions=exp1,
                              _available_dates=lambda *a, **k: ["2026.09.24"],
                              _sessions_for_date=select),
        sessionio=SimpleNamespace(normalize_date=normalize_date, list_session_files=files),
        vallearn=SimpleNamespace(load_value_session=value,
                                 find_state_predictions=lambda *a, **k: tmp_path/"preds.csv",
                                 reward_refractory_period_sec=lambda item: .25),
        rewlearn=SimpleNamespace(load_reward_session=reward))
    monkeypatch.setattr(data, "_modules", lambda: backend)
    mapping = {(physical, joint): {"prediction_block": 5+physical*2+joint,
                                  "raw_path": files(None, "lychee", "2026.09.24", "rewSwitches")[physical-1],
                                  "included": True}
               for physical in (1, 2) for joint in (1, 2)}
    monkeypatch.setattr(data, "_internal_prediction_mapping", lambda path: mapping)
    return backend, calls


@pytest.mark.parametrize("end", [None, "", "  "])
def test_open_upper_bound_in_modern_loader_uses_latest_raw_date(monkeypatch, tmp_path, end):
    backend, calls = mock_modules(monkeypatch, tmp_path)
    for date in ("2026.09.24", "2026.09.30"):
        folder = tmp_path/"lychee"/date/"experimental"
        folder.mkdir(parents=True)
        (folder/"ly_10.00.mat").touch()
    result = data.load_sessions(tmp_path, tmp_path/"output", "lychee", "2026.09.24", end)
    assert result["date_from"] == "2026.09.24"
    assert result["date_to"] == "2026.09.30"
    assert result["date_to_open_ended"] is True


def test_open_upper_bound_unions_selected_task_dates(monkeypatch, tmp_path):
    backend, calls = mock_modules(monkeypatch, tmp_path)
    for date, task in (("2026.09.24", "experimental"), ("2026.09.30", "rewSwitches")):
        folder = tmp_path/"lychee"/date/task
        folder.mkdir(parents=True)
        (folder/"ly_10.00.mat").touch()
    result = data.load_sessions(tmp_path, tmp_path/"output", "lychee", "2026.09.24", None, dataset="both")
    assert result["date_to"] == "2026.09.30"


def test_merge_reward_blocks_restores_original_ids_centers_and_continuity():
    first, second = session(internal=1, prediction_block=7), session(internal=2, prediction_block=8)
    result = data.merge_internal_sessions([first, second], physical_session=1,
                                          trial_from=3, trial_to=3)
    assert result["steps"].trial.tolist() == [1, 2, 3, 4]
    assert result["steps"].vl_score_mask.tolist() == [False, False, True, False]
    assert result["steps"].reward_center_x_px.tolist() == [-5., -5., 5., 5.]
    assert result["steps"].sm3_prediction_block.tolist() == [7, 7, 8, 8]
    assert result["internal_block"] is None and result["session"] == 1
    assert result["belief_reset_unit"] == "physical_source_file"
    assert result["ex"] is first["ex"]
    assert len(result["events"]) == result["steps"].reward_event_count_in_step.sum()
    assert first["steps"].trial.tolist() == [1, 2]  # inputs not modified


def test_exp1_trial_bounds_are_scoring_only_and_states_are_distinct(monkeypatch, tmp_path):
    _, calls = mock_modules(monkeypatch, tmp_path)
    loaded = data.load_sessions(tmp_path, tmp_path/"output", "ly", "sep24", "sep24", dataset="exp1",
                                trial_from=2, trial_to=2)
    kwargs = calls[0][2]
    assert kwargs["trial_from"] is None and kwargs["trial_to"] is None
    assert kwargs["predictor_state_estimate"] == "filtered"
    assert kwargs["outcome_state_estimate"] == "smoothed"
    item = loaded["sessions"][0]
    assert item["steps"].trial.tolist() == [1, 2]
    assert item["steps"].vl_score_mask.tolist() == [False, True]
    assert item["summary"]["n_scored_trials"] == 1
    assert loaded["summary"].reward_duration_sec.iloc[0] == .25


def test_reward_switch_sessions_select_physical_file_not_internal_id(monkeypatch, tmp_path):
    _, calls = mock_modules(monkeypatch, tmp_path)
    loaded = data.load_sessions(tmp_path, tmp_path/"output", "lychee", "sep24", "sep24",
                                dataset="rewSwitches", sessions=[2])
    internals = [call[2] for call in calls if call[0] == "internal"]
    assert len(internals) == 2
    assert all(item["session"] == 2 for item in internals)
    assert [item["internal_block"] for item in internals] == [1, 2]
    assert [item["prediction_block"] for item in internals] == [10, 11]
    assert len({id(item["reward_session"]) for item in internals}) == 1
    assert len(loaded["sessions"]) == 1
    assert loaded["sessions"][0]["steps"].trial.tolist() == [1, 2, 3, 4]


def test_animals_and_tasks_have_separate_roots_and_unambiguous_ids(monkeypatch, tmp_path):
    _, calls = mock_modules(monkeypatch, tmp_path)
    loaded = data.load_sessions(tmp_path, tmp_path/"output", "both", "sep24", "sep24",
                                dataset=None, sessions=[1])
    assert len(loaded["sessions"]) == 4
    assert len({item["session_id"] for item in loaded["sessions"]}) == 4
    assert set(loaded["summary"].animal) == {"kaki", "lychee"}
    assert set(loaded["summary"].dataset) == {"exp1", "rewSwitches"}
    assert len(set(loaded["sources"].prediction_root)) == 2
    for item in loaded["sessions"]:
        assert item["steps"].session_id.nunique() == 1
        assert item["steps"].animal.eq(item["animal"]).all()


def test_continuity_never_combines_two_raw_files():
    with pytest.raises(ValueError, match="different physical"):
        data.merge_internal_sessions([session(internal=1), session(number=2, internal=2)], physical_session=1)


def test_retained_block_mapping_does_not_trust_physical_table_or_control_rows(monkeypatch, tmp_path):
    prediction = tmp_path/"preds"/"day_predictions.csv"
    fit = tmp_path/"fits"/"day.joblib"
    fit.parent.mkdir()
    fit.touch()
    physical = pd.DataFrame(dict(block=[1, 2, 3], source_file_block=[1, 1, 1],
        internal_block=[1, 2, 3], raw_path=["raw.mat"]*3, included=[True]*3))
    saved = {"independent": {"day_data": {"physical_block_table": physical,
        "blocks": [{"block": 1, "source_blocks": (1,)}, {"block": 3, "source_blocks": (3,)}]}}}
    monkeypatch.setattr(data, "load_joblib_portable", lambda path: saved)
    mapping = data._internal_prediction_mapping(prediction)
    assert [mapping[(1, b)]["included"] for b in (1, 2, 3)] == [True, False, True]


def test_excluded_reward_block_keeps_history_but_cannot_score_controls(monkeypatch, tmp_path):
    mock_modules(monkeypatch, tmp_path)
    source = tmp_path/"lychee"/"rewSwitches"/"physical1.mat"
    mapping = {(1, b): {"prediction_block": b, "raw_path": source, "included": b == 1}
               for b in (1, 2)}
    monkeypatch.setattr(data, "_internal_prediction_mapping", lambda path: mapping)
    loaded = data.load_sessions(tmp_path, tmp_path/"output", "lychee", "sep24", "sep24",
                                dataset="rewSwitches", sessions=[1])
    item = loaded["sessions"][0]
    for name in ("steps", "events", "trials"):
        assert item[name].trial.tolist() == [1, 2, 3, 4]
        assert item[name].sm3_block_included.tolist() == [True, True, False, False]
        assert item[name].vl_score_mask.tolist() == [True, True, False, False]
    # Even reselecting the excluded trials cannot bypass the block mask.
    with pytest.raises(ValueError, match="retained SM3 blocks"):
        data._score_selection(item, 3, 4)


def test_shared_animal_aliases_and_validation():
    assert expand_animals("both") == ("kaki", "lychee")
    assert expand_animals(("ka", "ly", "kaki")) == ("kaki", "lychee")
    with pytest.raises(ValueError):
        expand_animals("unknown")


def test_both_skip_missing_animal_keeps_other_animal_and_reports_failure(monkeypatch, tmp_path):
    backend, _ = mock_modules(monkeypatch, tmp_path)
    original = backend.multi.load_value_sessions
    def loader(root, preds, animal, *args, **kwargs):
        if animal == "kaki":
            raise FileNotFoundError("No kaki sessions in requested range")
        return original(root, preds, animal, *args, **kwargs)
    backend.multi.load_value_sessions = loader
    loaded = data.load_sessions(tmp_path, tmp_path/"output", "both", "sep24", "sep24",
                                dataset="exp1", skip_load_errors=True)
    assert loaded["summary"].animal.tolist() == ["lychee"]
    assert loaded["summary"].session_id.tolist() == ["exp1_lychee_2026.09.24_s01"]
    assert loaded["failures"].animal.tolist() == ["kaki"]
    assert "No kaki sessions" in loaded["failures"].error.iloc[0]
    assert loaded["sessions"][0]["steps"].animal.eq("lychee").all()
    assert loaded["sources"].animal.tolist() == ["lychee"]


def test_partial_session_failures_are_animal_task_and_session_namespaced(monkeypatch, tmp_path):
    backend, _ = mock_modules(monkeypatch, tmp_path)
    original = backend.multi.load_value_sessions
    def loader(*args, **kwargs):
        result = original(*args, **kwargs)
        result["failures"] = pd.DataFrame([{"session_id": "2026.09.24_b02", "error": "missing block2"}])
        return result
    backend.multi.load_value_sessions = loader
    loaded = data.load_sessions(tmp_path, tmp_path/"output", "both", "sep24", "sep24",
                                dataset="exp1", skip_load_errors=True)
    assert loaded["failures"].animal.tolist() == ["kaki", "lychee"]
    assert loaded["failures"].dataset.eq("exp1").all()
    assert loaded["failures"].source_session_id.eq("2026.09.24_b02").all()
    assert loaded["failures"].session_id.tolist() == ["exp1_kaki_2026.09.24_s02", "exp1_lychee_2026.09.24_s02"]
