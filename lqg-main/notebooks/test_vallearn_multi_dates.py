"""Open-ended range selection without importing learners or launching MATLAB."""
import ast
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import sessionio
from cops_animals import expand_animals, single_animal


def loader_namespace():
    path = Path(__file__).with_name("vallearn_multi.py")
    names = {"_available_dates", "_sessions_for_date", "load_value_sessions"}
    functions = [node for node in ast.parse(path.read_text(encoding="utf8")).body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
    calls = []

    def value(root, predictions, animal, start, stop, **kwargs):
        assert start == stop  # Only the outer loader handles a date range.
        calls.append((animal, start))
        frames = {name: pd.DataFrame({"trial": [1]}) for name in ("steps", "events", "trials")}
        return {"date": start, "session": kwargs["session"], "path": Path("raw.mat"),
                "predictor_state_estimate": "filtered", "outcome_state_estimate": "smoothed",
                "summary": {"n_selected_trials": 1, "n_selected_steps": 1,
                            "n_selected_reward_events": 1, "n_hmm_probability_steps": 1}, **frames}

    namespace = dict(np=np, pd=pd, datetime=datetime, Path=Path, expand_animals=expand_animals,
        sessionio=sessionio, vallearn=SimpleNamespace(_normalize_animal=single_animal,
            load_value_session=value, reward_refractory_period_sec=lambda item: .25))
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    return namespace, calls


def make_session(root, animal, date, task="experimental"):
    folder = root/animal/date/task
    folder.mkdir(parents=True, exist_ok=True)
    (folder/"ly_10.00_t.mat").touch()


@pytest.mark.parametrize("stop", [None, "", "   "])
def test_empty_upper_loads_all_future_available_days(tmp_path, stop):
    for date in ("2026.07.10", "2026.07.29", "2026.08.05"):
        make_session(tmp_path, "lychee", date)
    namespace, calls = loader_namespace()
    result = namespace["load_value_sessions"](tmp_path, tmp_path/"preds", "lychee", "jul29", stop)
    assert calls == [("lychee", "2026.07.29"), ("lychee", "2026.08.05")]
    assert result["date_from"] == "2026.07.29"
    assert result["date_to"] == "2026.08.05"


def test_omitted_upper_is_open_and_re_resolved_on_next_load(tmp_path):
    make_session(tmp_path, "lychee", "2026.07.29")
    namespace, calls = loader_namespace()
    first = namespace["load_value_sessions"](tmp_path, tmp_path/"preds", "lychee", "jul29", minimum_sessions=1)
    make_session(tmp_path, "lychee", "2026.08.05")
    second = namespace["load_value_sessions"](tmp_path, tmp_path/"preds", "lychee", "jul29", minimum_sessions=1)
    assert first["date_to"] == "2026.07.29"
    assert second["date_to"] == "2026.08.05"
    assert len(second["sessions"]) == 2


def test_explicit_equal_bounds_still_select_one_day(tmp_path):
    make_session(tmp_path, "lychee", "2026.07.29")
    make_session(tmp_path, "lychee", "2026.08.05")
    namespace, calls = loader_namespace()
    result = namespace["load_value_sessions"](tmp_path, tmp_path/"preds", "lychee", "jul29", "jul29", minimum_sessions=1)
    assert calls == [("lychee", "2026.07.29")]
    assert result["date_to"] == result["date_from"] == "2026.07.29"


def test_both_animals_resolve_their_own_latest_day(tmp_path):
    for animal, dates in {"lychee": ("2026.07.29", "2026.08.05"), "kaki": ("2026.07.29", "2026.09.10")}.items():
        for date in dates:
            make_session(tmp_path, animal, date)
    namespace, calls = loader_namespace()
    result = namespace["load_value_sessions"](tmp_path, tmp_path/"preds", "both", "jul29")
    assert set(calls) == {("lychee", "2026.07.29"), ("lychee", "2026.08.05"),
                          ("kaki", "2026.07.29"), ("kaki", "2026.09.10")}
    assert result["date_to"] == "2026.09.10"
    assert result["date_from"] == "2026.07.29"


def test_open_range_ignores_other_task_dates_and_empty_folders(tmp_path):
    make_session(tmp_path, "lychee", "2026.07.29")
    make_session(tmp_path, "lychee", "2026.08.05")
    make_session(tmp_path, "lychee", "2026.09.30", "rewSwitches")
    (tmp_path/"lychee/2026.08.01/experimental").mkdir(parents=True)
    namespace, calls = loader_namespace()
    result = namespace["load_value_sessions"](tmp_path, tmp_path/"preds", "lychee", "jul29")
    assert len(result["sessions"]) == 2
    assert result["date_to"] == "2026.08.05"
