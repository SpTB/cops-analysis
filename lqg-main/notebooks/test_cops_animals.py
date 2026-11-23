"""Shared batch animal selection, without importing the numerical fit engine."""
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cops_animals import expand_animals, single_animal
import sessionio


def _functions(path, names, namespace):
    tree = ast.parse(path.read_text(encoding="utf8"))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def test_aliases_and_singular_guards():
    assert expand_animals("both") == ("kaki", "lychee")
    assert expand_animals("ka") == ("kaki",)
    assert expand_animals(("ly", "ka", "lychee")) == ("lychee", "kaki")
    assert single_animal("ly") == "lychee"
    with pytest.raises(ValueError, match="batch loader"):
        single_animal("both")


def test_sessionio_both_listing_preserves_per_animal_session_numbers(tmp_path):
    for animal in ("kaki", "lychee"):
        folder = tmp_path/animal/"2026.09.24"/"experimental"
        folder.mkdir(parents=True)
        (folder/f"{animal[:2]}_12.01.mat").touch()
    files = sessionio.list_session_files(tmp_path, "both", "2026.09.24")
    assert len(files) == 2
    table = sessionio.session_file_table(tmp_path, "both", "2026.09.24")
    assert [(row["animal"], row["session"]) for row in table] == [("kaki", 1), ("lychee", 1)]
    with pytest.raises(ValueError, match="single-file"):
        sessionio.select_session_file(tmp_path, "both", "2026.09.24", 1)


def test_vallearn_multi_both_batch_expands_before_singular_joins(tmp_path):
    # Execute the actual shared loader's AST in a small dependency namespace.
    # This covers recursion/argument forwarding without loading JAX or touching
    # a MATLAB file just to test the batch-selector control flow.
    path = Path(__file__).with_name("vallearn_multi.py")
    function = next(node for node in ast.parse(path.read_text(encoding="utf8")).body
                    if isinstance(node, ast.FunctionDef) and node.name == "load_value_sessions")
    calls = []
    def value(root, predictions, animal, first, last, **kwargs):
        calls.append((animal, kwargs))
        frames = {name: pd.DataFrame({"trial": [1]}) for name in ("steps", "events", "trials")}
        return {"date": first, "session": kwargs["session"], "path": Path("raw.mat"),
                "predictor_state_estimate": "filtered", "outcome_state_estimate": "smoothed",
                "summary": {"n_selected_trials": 1, "n_selected_steps": 1,
                            "n_selected_reward_events": 1, "n_hmm_probability_steps": 1}, **frames}
    for animal in ("kaki", "lychee"):
        folder = tmp_path/animal/"2026.09.24"/"experimental"
        folder.mkdir(parents=True)
        (folder/"session.mat").touch()
    namespace = {"np": np, "pd": pd, "expand_animals": expand_animals,
                 "sessionio": sessionio,
                 "vallearn": SimpleNamespace(load_value_session=value,
                                             reward_refractory_period_sec=lambda item: .25),
                 "_available_dates": lambda *args, **kwargs: ["2026.09.24"],
                 "_sessions_for_date": lambda selection, date, count: [1]}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    result = namespace["load_value_sessions"](tmp_path, tmp_path/"preds", "both", "sep24", "sep24")
    assert [animal for animal, _ in calls] == ["kaki", "lychee"]
    assert set(result["summary"].animal) == {"kaki", "lychee"}
    assert len({item["session_id"] for item in result["sessions"]}) == 2
    assert all(item["steps"].animal.eq(item["animal"]).all() for item in result["sessions"])
    assert all(call[1]["predictor_state_estimate"] == "filtered" for call in calls)


def test_vallearn_multi_both_skip_missing_animal_preserves_survivor_and_failure(tmp_path):
    path = Path(__file__).with_name("vallearn_multi.py")
    function = next(node for node in ast.parse(path.read_text(encoding="utf8")).body
                    if isinstance(node, ast.FunctionDef) and node.name == "load_value_sessions")
    folder = tmp_path/"lychee"/"2026.09.24"/"experimental"
    folder.mkdir(parents=True)
    (folder/"session.mat").touch()
    def available(root, animal, *args, **kwargs):
        if animal == "kaki":
            raise FileNotFoundError("No kaki data")
        return ["2026.09.24"]
    def value(root, predictions, animal, first, last, **kwargs):
        assert animal == "lychee"
        frames = {name: pd.DataFrame({"trial": [1]}) for name in ("steps", "events", "trials")}
        return {"date": first, "session": 1, "path": Path("raw.mat"),
                "predictor_state_estimate": "filtered", "outcome_state_estimate": "smoothed",
                "summary": {"n_selected_trials": 1, "n_selected_steps": 1,
                            "n_selected_reward_events": 1, "n_hmm_probability_steps": 1}, **frames}
    namespace = {"np": np, "pd": pd, "expand_animals": expand_animals,
                 "sessionio": sessionio,
                 "vallearn": SimpleNamespace(load_value_session=value,
                                             reward_refractory_period_sec=lambda item: .25),
                 "_available_dates": available,
                 "_sessions_for_date": lambda selection, date, count: [1]}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    result = namespace["load_value_sessions"](
        tmp_path, tmp_path/"preds", "both", "sep24", "sep24",
        skip_load_errors=True, minimum_sessions=1)
    assert result["summary"].animal.tolist() == ["lychee"]
    assert result["summary"].session_id.tolist() == ["lychee_2026.09.24_b01"]
    assert result["failures"].animal.tolist() == ["kaki"]
    assert "No kaki data" in result["failures"].error.iloc[0]
    assert result["sessions"][0]["steps"].animal.eq("lychee").all()


def test_sm_batch_discovery_accepts_both_and_aliases_without_mixing_days(tmp_path):
    from datetime import datetime
    for animal in ("kaki", "lychee"):
        folder = tmp_path/animal/"2026.09.24"/"experimental"
        folder.mkdir(parents=True)
        (folder/"session.mat").touch()
    namespace = {"datetime": datetime, "Path": Path, "pd": pd,
                 "sessionio": sessionio, "expand_animals": expand_animals}
    _functions(Path(__file__).with_name("batch_sm.py"),
               {"_date_value", "discover_sm_days"}, namespace)
    both = namespace["discover_sm_days"](tmp_path, "both", "sep24", "sep24")
    assert both.animal.tolist() == ["kaki", "lychee"]
    assert both.n_session_files.tolist() == [1, 1]
    only = namespace["discover_sm_days"](tmp_path, "ly", "sep24", "sep24")
    assert only.animal.tolist() == ["lychee"]


@pytest.mark.parametrize("module,function,args", [
    ("sm_day.py", "prepare_sm_day", ("raw", "both", "sep24")),
    ("sm_prediction_data.py", "prepare_state_day", ("raw", "both", "sep24", "preds.csv")),
])
def test_single_animal_day_preparation_refuses_silent_pooling(module, function, args):
    namespace = {"single_animal": single_animal}
    _functions(Path(__file__).with_name(module), {function}, namespace)
    with pytest.raises(ValueError, match="single-file/day API"):
        namespace[function](*args)


def test_generic_animal_results_supports_both_without_breaking_custom_labels():
    from animal_results import normalize_animals, map_animals
    assert normalize_animals("both") == ("kaki", "lychee")
    assert normalize_animals(None) == ("kaki", "lychee")
    assert normalize_animals(("animal_A", "animal_B")) == ("animal_A", "animal_B")
    assert map_animals("both", lambda name: name.upper()) == {"kaki": "KAKI", "lychee": "LYCHEE"}
    with pytest.raises(ValueError, match="unique"):
        normalize_animals(("kaki", "kaki"))


def test_spatial_bias_range_loaders_expand_both_before_day_discovery():
    calls = []
    def discover(root, animals, **kwargs):
        calls.append(animals)
        return pd.DataFrame({"animal": list(animals), "date": "2026.09.24"})
    def selected(root, preds, selections, **kwargs):
        return {"selections": selections}
    namespace = {"expand_animals": expand_animals, "sessionio": sessionio,
                 "sm_prediction_data": SimpleNamespace(resolve_date_range=lambda first, last: ("2026.09.24", "2026.09.24")),
                 "batch_sm": SimpleNamespace(discover_sm_days=discover),
                 "load_selected_sessions": selected}
    _functions(Path(__file__).with_name("spa_bias.py"),
               {"range_selections", "load_session_range"}, namespace)
    result = namespace["load_session_range"]("raw", "preds", "both", "sep24")
    assert calls == [("kaki", "lychee")]
    assert result["animals"] == ("kaki", "lychee")
    assert [row["animal"] for row in result["selections"]] == ["kaki", "lychee"]


def test_saved_sm3_batch_collection_expands_both_before_artifact_lookup(tmp_path):
    (tmp_path/"tidSM3"/"fits").mkdir(parents=True)
    calls = []
    def candidates(folder, animal, stem):
        calls.append(animal)
        return []
    namespace = {"Path": Path, "expand_animals": expand_animals,
                 "_fit_candidates": candidates}
    _functions(Path(__file__).with_name("explore_sm.py"),
               {"collect_sm3_predictive_goodness_of_fit"}, namespace)
    with pytest.raises(FileNotFoundError, match="No saved SM3 fits"):
        namespace["collect_sm3_predictive_goodness_of_fit"](animals="both", hmm_root=tmp_path)
    assert calls == ["kaki", "lychee"]
