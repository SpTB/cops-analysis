"""Open-end behavior without MATLAB, real raw data, or model fitting."""
from pathlib import Path

import pytest

import sessionio
import systemid_data as data
from test_systemid_data import _export, _trial


def _raw_day(root, animal, date, folder="experimental"):
    directory = root/animal/date/folder
    directory.mkdir(parents=True)
    source = directory/("ka_10.00.mat" if animal == "kaki" else "ly_10.00.mat")
    source.touch()
    return source


@pytest.mark.parametrize("upper", [None, "", "   "])
def test_systemid_empty_end_loads_later_dates_and_refreshes_when_rerun(tmp_path, monkeypatch, upper):
    export = tmp_path/"raw_cache.mat"
    _export(export, [_trial(two=False)])
    for day in ("2026.07.17", "2026.07.29", "2026.08.05"):
        _raw_day(tmp_path, "kaki", day)
    monkeypatch.setattr(data, "ensure_systemid_export", lambda *a, **k: export)
    def load():
        return data.load_systemid_sessions(tmp_path, "kaki", "2026.07.29", upper,
            sessions=None, cache_root=tmp_path/"cache")
    result = load()
    assert result["summary"].date.tolist() == ["2026.07.29", "2026.08.05"]
    assert result["selection"]["date_to"] is None
    _raw_day(tmp_path, "kaki", "2026.08.12")
    assert load()["summary"].date.tolist() == ["2026.07.29", "2026.08.05", "2026.08.12"]


def test_systemid_open_range_keeps_missing_task_empty_not_single_day_fallback(tmp_path, monkeypatch):
    _raw_day(tmp_path, "kaki", "2026.07.29")
    export = tmp_path/"raw_cache.mat"
    _export(export, [_trial(two=False)])
    monkeypatch.setattr(data, "ensure_systemid_export", lambda *a, **k: export)
    result = data.load_systemid_datasets(tmp_path, "kaki", "2026.07.17", None,
        datasets="both", output_root=tmp_path/"output")
    assert result["summary"].date.tolist() == ["2026.07.29"]
    assert result["dataset_summary"].set_index("dataset").loc["rewSwitches", "retained_trials"] == 0
    assert "discover_dates" in result["failures"].stage.tolist()


def test_systemid_both_animals_resolve_independent_latest_dates(tmp_path, monkeypatch):
    _raw_day(tmp_path, "kaki", "2026.07.29")
    _raw_day(tmp_path, "lychee", "2026.08.12")
    export = tmp_path/"raw_cache.mat"
    _export(export, [_trial(two=False)])
    monkeypatch.setattr(data, "ensure_systemid_export", lambda *a, **k: export)
    result = data.load_systemid_sessions(tmp_path, "both", "2026.07.17", None,
        sessions=None, cache_root=tmp_path/"cache")
    assert set(zip(result["summary"].animal, result["summary"].date)) == {
        ("kaki", "2026.07.29"), ("lychee", "2026.08.12")}


def test_pupil_range_uses_shared_open_end_resolution(tmp_path, monkeypatch):
    import pup_trans
    calls = []
    class StopAfterResolution(Exception):
        pass
    def resolve(root, animal, start, stop, **kwargs):
        calls.append((root, animal, start, stop, kwargs))
        raise StopAfterResolution
    monkeypatch.setattr(sessionio, "resolve_date_range", resolve)
    with pytest.raises(StopAfterResolution):
        pup_trans.fit_pupil_deconvolution_range(tmp_path, tmp_path/"preds", "kaki", "jul17", None)
    assert calls == [(tmp_path, "kaki", "jul17", None, {"source_folder": "experimental"})]


def test_existing_range_utilities_keep_empty_end_open():
    import sm_prediction_data
    import batch_sm
    import explore_sm
    for value in (None, "", "   "):
        assert sm_prediction_data.resolve_date_range("jul17", value)[1] is None
        assert batch_sm._date_value(value) is None
        assert explore_sm._gof_date_boundary(value, [("kaki", "2026.07.17"), ("kaki", "2026.08.12")], lower=False) == "2026.08.12"
