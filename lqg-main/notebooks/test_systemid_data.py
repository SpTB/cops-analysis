"""Fast raw-loader tests; no MATLAB license or experiment files required."""
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

import systemid_data as data


def _trial(number=1, two=True):
    time = np.arange(20, dtype=float) * .001
    gaze = np.c_[time, -time]
    gaze[4:7] = np.nan
    targets = np.zeros((3, 2, 2))
    targets[:, 0, :] = [[-2, 1], [-1, 2], [1, 3]]
    targets[:, 1, :] = [[2, 1], [1, 2], [-1, 3]] if two else np.nan
    return {
        "trial": number, "time": time, "gaze": gaze,
        "valid": np.all(np.isfinite(gaze), axis=1),
        "step_time": np.array([0, .007, .014]), "targets": targets,
        "n_targets": 2 if two else 1, "reward_center": np.array([5., 2.]),
        "reward_sigma": 3.5, "reward_times": np.array([.01]),
        "bounds": np.array([-10., 10., -10., 10.]), "coherence": .8,
        "bg": 1., "timing_source": "frameStep_flip_info",
    }


def _export(path, trials):
    savemat(path, {
        "format": "CoPsSystemIdRaw", "formatVersion": 1,
        "trials": np.array(trials, dtype=object),
        "source_path": "synthetic.mat", "gaze_filter": "none",
        "interpolation": "none",
    })


def test_export_preserves_gaps_and_fixed_crossing_identities(tmp_path):
    path = tmp_path / "raw.mat"
    _export(path, [_trial()])
    loaded = data.load_systemid_export(path, session_id="example")
    assert len(loaded["trials"]) == 1
    assert loaded["failures"].empty
    trial = loaded["trials"][0]
    assert trial["targets"].shape == (3, 2, 2)
    np.testing.assert_array_equal(trial["targets"][:, 0, 0], [-2, -1, 1])
    assert np.all(np.isnan(trial["gaze"][4:7]))
    assert trial["missing_gaze_fraction"] == pytest.approx(.15)
    assert trial["coordinate_system"] == "centered_display_degrees_y_down"
    assert trial["filtered_probs"] is None


def test_one_target_unavailable_second_stays_nan(tmp_path):
    path = tmp_path / "raw.mat"
    _export(path, [_trial(two=False)])
    trial = data.load_systemid_export(path)["trials"][0]
    assert trial["n_targets"] == 1
    assert np.isnan(trial["targets"][:, 1]).all()


def test_bad_clock_excluded_with_reason(tmp_path):
    path = tmp_path / "raw.mat"
    bad = _trial(number=2)
    bad["time"][4] = bad["time"][3]
    _export(path, [_trial(), bad])
    loaded = data.load_systemid_export(path)
    assert len(loaded["trials"]) == 1
    assert "strictly increasing" in loaded["failures"].iloc[0]["error"]


def test_missing_reward_center_does_not_silently_guess(tmp_path):
    path = tmp_path / "raw.mat"
    bad = _trial()
    bad["reward_center"][:] = np.nan
    _export(path, [bad])
    loaded = data.load_systemid_export(path)
    assert not loaded["trials"]
    assert "reward center" in loaded["failures"].iloc[0]["error"]


def test_standard_session_ordering(tmp_path):
    folder = tmp_path / "kaki" / "2026.08.18" / "experimental"
    folder.mkdir(parents=True)
    for filename in ["ka_12.55.mat", "ka_9.01.mat", "dailyLog.mat", "ka_8.00_modelling_processed.mat"]:
        (folder / filename).touch()
    paths = data.list_session_files(tmp_path, "kaki", "2026.08.18")
    assert [p.name for p in paths] == ["ka_9.01.mat", "ka_12.55.mat"]


def test_multi_session_selection_and_summary(tmp_path, monkeypatch):
    files = [tmp_path / f"session{i}.mat" for i in (1, 2)]
    exports = {}
    for i, path in enumerate(files, 1):
        export = tmp_path / f"cache{i}.mat"
        _export(export, [_trial(number=i)])
        exports[path] = export
    monkeypatch.setattr(data, "list_session_files", lambda *args: files)
    monkeypatch.setattr(data, "ensure_systemid_export", lambda path, *args, **kwargs: exports[path])
    loaded = data.load_systemid_sessions(
        tmp_path, "kaki", "2026.08.18", "2026.08.18", sessions=None, cache_root=tmp_path / "cache",
        reference_source="pre_gaze_nearest"
    )
    assert len(loaded["trials"]) == 2
    assert len(loaded["summary"]) == 2
    assert loaded["summary"]["gaze_filter"].tolist() == ["none", "none"]
    assert len(loaded["trial_summary"]) == 2
    selected = data.load_systemid_sessions(
        tmp_path, "kaki", "2026.08.18", "2026.08.18", sessions=[2], cache_root=tmp_path / "cache",
        reference_source="pre_gaze_nearest"
    )
    assert selected["trials"][0]["session_number"] == 2


def test_bad_selections_rejected(tmp_path):
    with pytest.raises(ValueError, match="one-based"):
        data.load_systemid_sessions(tmp_path, "kaki", "2026.08.18", sessions=[0])
    with pytest.raises(ValueError, match="must not precede"):
        data.load_systemid_sessions(tmp_path, "kaki", "2026.08.18", "2026.08.17")
    with pytest.raises(ValueError, match="cache_root"):
        data.load_systemid_sessions(tmp_path, "kaki", "2026.08.18")


def test_fingerprint_changes_with_source_options_and_helpers(tmp_path):
    source = tmp_path / "raw.mat"
    source.touch()
    analysis_root = tmp_path / "analysis"
    helper_dir = analysis_root / "helpers"
    helper_dir.mkdir(parents=True)
    for name in ("reconstructEyePx.m", "computeStepIndices.m", "mapTargetsByStep.m",
                 "inferFs.m", "px2deg.m", "safeDeltaField.m", "resolveCoPsWaitSecs.m",
                 "getfieldOrNaN.m"):
        (helper_dir / name).touch()
    signature, _ = data._fingerprint(source, {"eye_selection": "mean"}, analysis_root)
    other, _ = data._fingerprint(source, {"eye_selection": "right"}, analysis_root)
    assert signature != other
    (helper_dir / "computeStepIndices.m").write_text("% new timing", encoding="utf-8")
    changed, _ = data._fingerprint(source, {"eye_selection": "mean"}, analysis_root)
    assert signature != changed


def test_root_timing_resolver_is_fingerprinted_and_on_matlab_path(tmp_path):
    source = tmp_path / "raw.mat"
    source.touch()
    analysis_root = tmp_path / "cops_analysis"
    helpers = analysis_root / "helpers"
    helpers.mkdir(parents=True)
    for name in ("reconstructEyePx.m", "computeStepIndices.m", "mapTargetsByStep.m",
                 "inferFs.m", "px2deg.m", "safeDeltaField.m", "getfieldOrNaN.m"):
        (helpers / name).touch()
    resolver = tmp_path / "resolveCoPsWaitSecs.m"
    resolver.write_text("% real project-root layout", encoding="utf-8")
    signature, metadata = data._fingerprint(source, {}, analysis_root)
    assert metadata["code_paths"][resolver.name] == str(resolver.resolve())
    command = data._matlab_export_path(analysis_root, "matlab")
    root_command = f"addpath('{data._matlab_path(tmp_path, 'matlab')}');"
    helper_command = f"addpath('{data._matlab_path(helpers, 'matlab')}');"
    assert root_command in command
    assert command.index(root_command) < command.index(helper_command)
    resolver.write_text("% changed root timing resolver", encoding="utf-8")
    changed, _ = data._fingerprint(source, {}, analysis_root)
    assert signature != changed


def test_missing_timing_resolver_lists_searched_locations(tmp_path):
    analysis_root = tmp_path / "cops_analysis"
    helpers = analysis_root / "helpers"
    helpers.mkdir(parents=True)
    for name in ("reconstructEyePx.m", "computeStepIndices.m", "mapTargetsByStep.m",
                 "inferFs.m", "px2deg.m", "safeDeltaField.m", "getfieldOrNaN.m"):
        (helpers / name).touch()
    with pytest.raises(FileNotFoundError, match="resolveCoPsWaitSecs.m.*Searched"):
        data._export_dependencies(analysis_root)


def test_checked_out_matlab_dependencies_are_resolvable():
    # Integration smoke test against actual folders, not a fabricated fixture
    # with every dependency incorrectly placed inside helpers/.
    analysis_root = Path(data.__file__).resolve().parents[2]
    resolved = data._export_dependencies(analysis_root)
    assert all(path.is_file() for path in resolved)
    assert next(p for p in resolved if p.name == "resolveCoPsWaitSecs.m").parent == analysis_root
    command = data._matlab_export_path(analysis_root, "matlab")
    assert f"addpath('{data._matlab_path(analysis_root.parent, 'matlab')}');" not in command


def test_dataset_selection_aliases_and_validation():
    assert data.normalize_datasets(None) == ("exp1", "rewSwitches")
    assert data.normalize_datasets("both") == ("exp1", "rewSwitches")
    assert data.normalize_datasets("rewSwitches") == ("rewSwitches",)
    assert data.normalize_datasets(("experimental", "rewswitches", "exp1")) == ("exp1", "rewSwitches")
    with pytest.raises(ValueError, match="datasets"):
        data.normalize_datasets("unknown")
    with pytest.raises(ValueError, match="at least one"):
        data.normalize_datasets(())


def test_combined_datasets_separate_sessions_predictions_and_reward_centers(tmp_path, monkeypatch):
    exports = {}
    for name, folder in data.DATASET_FOLDERS.items():
        source = tmp_path / folder / "same_name.mat"
        source.parent.mkdir()
        source.touch()
        first, second = _trial(number=1), _trial(number=2)
        first["joint_block"], second["joint_block"] = 1, 2
        if name == "rewSwitches":
            second["reward_center"] = np.array([-5., -2.])
        export = tmp_path / (name+".mat")
        _export(export, [first, second])
        exports[folder] = (source, export)
    monkeypatch.setattr(data, "list_session_files", lambda root, animal, date, folder: [exports[folder][0]])
    cache_calls = []
    def export_file(source, cache, **kwargs):
        cache_calls.append(Path(cache))
        return exports[source.parent.name][1]
    monkeypatch.setattr(data, "ensure_systemid_export", export_file)
    import systemid_states
    state_calls = []
    def attach(part, root, animal, **kwargs):
        state_calls.append((part["trials"][0]["dataset"], Path(root)))
        return part
    monkeypatch.setattr(systemid_states, "attach_sm3_states", attach)
    loaded = data.load_systemid_datasets(
        tmp_path, "lychee", "2026.09.24", "2026.09.24", datasets="both", output_root=tmp_path/"output")
    assert len(loaded["trials"]) == 4
    assert {t["session_id"] for t in loaded["trials"]} == {
        "exp1::lychee_2026.09.24_s01", "rewSwitches::lychee_2026.09.24_s01"}
    assert {t["date"] for t in loaded["trials"]} == {"2026.09.24"}
    assert [name for name, _ in state_calls] == ["exp1", "rewSwitches"]
    assert state_calls[0][1] != state_calls[1][1]
    assert cache_calls[0] != cache_calls[1]
    rs = [t for t in loaded["trials"] if t["dataset"] == "rewSwitches"]
    assert rs[0]["session_id"] == rs[1]["session_id"]
    assert [t["joint_block"] for t in rs] == [1, 2]
    np.testing.assert_array_equal(rs[1]["reward_center"], [-5., -2.])
    assert loaded["summary"].dataset.tolist() == ["exp1", "rewSwitches"]
    assert loaded["selection"]["datasets"] == ["exp1", "rewSwitches"]


def test_single_dataset_preserves_legacy_session_id(tmp_path, monkeypatch):
    source = tmp_path/"raw.mat"
    export = tmp_path/"cache.mat"
    _export(export, [_trial(two=False)])
    monkeypatch.setattr(data, "list_session_files", lambda *args: [source])
    monkeypatch.setattr(data, "ensure_systemid_export", lambda *args, **kwargs: export)
    loaded = data.load_systemid_datasets(
        tmp_path, "kaki", "2026.09.24", "2026.09.24", datasets="rewSwitches", output_root=tmp_path/"output")
    trial = loaded["trials"][0]
    assert trial["session_id"] == "kaki_2026.09.24_s01"
    assert trial["condition_dataset"] == ""
    assert trial["dataset"] == "rewSwitches"


def test_combined_allows_absent_task_on_one_day_with_audit(tmp_path, monkeypatch):
    source, export = tmp_path/"raw.mat", tmp_path/"cache.mat"
    _export(export, [_trial(two=False)])
    def files(root, animal, date, folder):
        if folder == "rewSwitches":
            raise FileNotFoundError("No reward-switch source folder for this date")
        return [source]
    monkeypatch.setattr(data, "list_session_files", files)
    monkeypatch.setattr(data, "ensure_systemid_export", lambda *args, **kwargs: export)
    loaded = data.load_systemid_datasets(
        tmp_path, "kaki", "2026.08.18", "2026.08.18", datasets=None, output_root=tmp_path/"output")
    assert len(loaded["trials"]) == 1
    assert loaded["dataset_summary"].set_index("dataset").loc["rewSwitches", "retained_trials"] == 0
    assert loaded["failures"].iloc[0]["dataset"] == "rewSwitches"
    with pytest.raises(FileNotFoundError, match="source folder"):
        data.load_systemid_datasets(
            tmp_path, "kaki", "2026.08.18", "2026.08.18", datasets="rewSwitches", output_root=tmp_path/"output")


def test_selection_guard_rejects_previous_animal_or_task(tmp_path):
    previous = data.systemid_selection(tmp_path, "kaki", "2026.08.18", datasets="exp1")
    current = data.systemid_selection(tmp_path, "lychee", "2026.08.18", datasets="rewSwitches")
    data.assert_systemid_selection({"selection": previous}, previous)
    data.assert_systemid_selection({"prepared": {"selection": previous}}, previous)
    with pytest.raises(ValueError, match="animal, datasets"):
        data.assert_systemid_selection({"selection": previous}, current)
    with pytest.raises(ValueError, match="Rerun session loading"):
        data.assert_systemid_selection({}, current)
