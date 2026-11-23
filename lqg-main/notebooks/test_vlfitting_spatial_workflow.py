"""Saved spatial workflow coverage, lean caches, and exact-fold provenance."""
import copy
import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import vlfitting_results as saved
import vlfitting_spatial_workflow as workflow
from test_vlfitting_spatial import fixture

SID1 = "rewSwitches_lychee_2026.10.22_s01"
SID2 = "rewSwitches_lychee_2026.10.29_s01"


def fitted():
    return dict(config=dict(models=["rescorla_wagner", "pearce_hall"],
            actual_cv_unit="session"), animal="lychee",
        inspection_source=dict(kind="notebook"),
        fold_parameters=pd.DataFrame([
            dict(animal="lychee", model="rescorla_wagner", fold=1, alpha=.2),
            dict(animal="lychee", model="rescorla_wagner", fold=2, alpha=.8),
            dict(animal="lychee", model="pearce_hall", fold=2, alpha=2., eta=.3)]),
        predictions=pd.DataFrame(dict(session_id=[SID1, SID2], animal="lychee",
            dataset="rewSwitches", date=["2026.10.22", "2026.10.29"], fold=[1, 2])),
        history_coverage=pd.DataFrame())


def session(identity):
    data, _ = fixture()
    data["session_id"] = identity
    return data


def payload(result, identity, *, fold=None, models=None, **kwargs):
    selected = saved.select_fold_for_session(result, identity, fold=fold)
    names = selected["config"]["models"] if models is None else models
    banks = {}
    for name in names:
        _, model = fixture()
        model["name"] = name
        banks[{"rescorla_wagner": "RW", "pearce_hall": "PH"}[name]] = model
    return dict(session_id=identity, session=session(identity), fit=selected,
        models=banks, history=None, selection=selected["inspection_source"]["selection"])


@pytest.fixture
def loaders():
    with patch.object(saved, "load_local_session", side_effect=lambda fit, sid, **kw: session(sid)) as load, \
         patch.object(saved, "reconstruct_session_models", side_effect=payload) as reconstruct:
        yield load, reconstruct


def test_common_coverage_excludes_entire_missing_model_sessions(loaders):
    before = fitted()
    fit = copy.deepcopy(before)
    output = workflow.analyze_saved_spatial(fit, progress=False)
    assert output["metadata"]["session_ids"] == [SID2]
    assert set(output["trials"].session_id) == {SID2}
    assert set(output["trials"].model) == {"rescorla_wagner", "pearce_hall"}
    assert set(output["trials"].model_label) == {"RW", "PH"}
    excluded = output["coverage"].loc[output["coverage"].session_id.eq(SID1)]
    assert not excluded.included.any()
    assert "missing_selected_fit" in set(excluded.reason)
    assert any("excluded_common_cohort_missing" in reason for reason in excluded.reason)
    assert output["metadata"]["whole_sessions_held_out"]
    assert loaders[1].call_args.kwargs["fold"] == 2
    assert loaders[1].call_args.kwargs["store_reward_event_snapshots"] is False
    pd.testing.assert_frame_equal(fit["fold_parameters"], before["fold_parameters"])


def test_available_coverage_is_explicitly_unequal_and_warns(loaders):
    with pytest.warns(UserWarning, match="different sessions"):
        output = workflow.analyze_saved_spatial(fitted(), coverage="available", progress=False)
    assert output["metadata"]["n_included_sessions"] == 2
    assert output["summary"].set_index("model").n_sessions.to_dict() == {
        "rescorla_wagner": 2, "pearce_hall": 1}
    assert output["coverage"].groupby("model").included.sum().to_dict() == {
        "rescorla_wagner": 2, "pearce_hall": 1}


def test_selecting_five_complete_models_equivalent_includes_all_sessions(loaders):
    output = workflow.analyze_saved_spatial(fitted(), models="rescorla_wagner", progress=False)
    assert output["metadata"]["n_included_sessions"] == 2
    assert len(output["summary"]) == 1
    assert output["summary"].n_sessions.iloc[0] == 2


def test_animals_have_separate_summary_rows(loaders):
    fit = fitted()
    other = copy.deepcopy(fit)
    other["fold_parameters"]["animal"] = "kaki"
    other["predictions"]["animal"] = "kaki"
    other["predictions"]["session_id"] = other["predictions"].session_id.str.replace("lychee", "kaki")
    for key in ("fold_parameters", "predictions"):
        fit[key] = pd.concat([fit[key], other[key]], ignore_index=True)
    fit["animal"] = "both"
    output = workflow.analyze_saved_spatial(fit, animal="both", progress=False)
    assert len(output["summary"]) == 4
    assert set(output["summary"].animal) == {"lychee", "kaki"}
    assert (output["summary"].n_sessions == 1).all()


def test_scalar_json_cache_reuses_metrics_without_replaying(loaders, tmp_path):
    first = workflow.analyze_saved_spatial(fitted(), progress=False, cache_dir=tmp_path)
    assert loaders[1].call_count == 1
    second = workflow.analyze_saved_spatial(fitted(), progress=False, cache_dir=tmp_path)
    assert loaders[1].call_count == 1
    assert second["metadata"]["cache_records"][0]["status"] == "cache"
    pd.testing.assert_frame_equal(first["trials"], second["trials"], check_exact=False, rtol=1e-14)
    pd.testing.assert_frame_equal(first["blocks"], second["blocks"], check_exact=False, rtol=1e-14)
    path, = tmp_path.glob("*.json")
    document = json.loads(path.read_text())
    assert document["schema"] == workflow.CACHE_SCHEMA
    assert set(document["content"]) == {"session_id", "models", "trials", "blocks", "metadata"}
    assert "snapshot_beliefs" not in path.read_text()
    assert "factor_x" not in path.read_text()
    assert path.stat().st_size < 100000
    # Local history is revalidated even on a metric cache hit.
    assert loaders[0].call_count == 2


def test_cache_key_changes_for_options_parameters_and_current_history(loaders, tmp_path):
    fit = fitted()
    workflow.analyze_saved_spatial(fit, progress=False, cache_dir=tmp_path)
    workflow.analyze_saved_spatial(fit, progress=False, cache_dir=tmp_path, adaptation_sd=2.)
    workflow.analyze_saved_spatial(fit, progress=False, cache_dir=tmp_path,
        reference_kind="gaussian_readout")
    changed = copy.deepcopy(fit)
    changed["fold_parameters"].loc[changed["fold_parameters"].model.eq("pearce_hall"), "eta"] = .7
    workflow.analyze_saved_spatial(changed, progress=False, cache_dir=tmp_path)
    changed_history = session(SID2)
    changed_history["steps"].loc[0, "gauss_scalar"] = 3.
    loaders[0].side_effect = lambda *args, **kwargs: copy.deepcopy(changed_history)
    workflow.analyze_saved_spatial(fit, progress=False, cache_dir=tmp_path)
    assert loaders[1].call_count == 5
    assert len(list(tmp_path.glob("*.json"))) == 5


def test_corrupt_cache_is_recomputed_not_silently_used(loaders, tmp_path):
    workflow.analyze_saved_spatial(fitted(), progress=False, cache_dir=tmp_path)
    path, = tmp_path.glob("*.json")
    record = json.loads(path.read_text())
    record["content"]["models"] = ["unfitted"]
    path.write_text(json.dumps(record))
    with pytest.warns(UserWarning, match="invalid spatial metric cache"):
        output = workflow.analyze_saved_spatial(fitted(), progress=False, cache_dir=tmp_path)
    assert loaders[1].call_count == 2
    assert output["metadata"]["cache_records"][0]["status"] == "built"


def test_reuse_viewer_payload_requires_exact_session_fold_and_parameters(loaders):
    fit = fitted()
    reused = payload(fit, SID2, models=("rescorla_wagner", "pearce_hall"))
    output = workflow.analyze_saved_spatial(fit, progress=False, reuse_payloads={SID2: reused})
    loaders[1].assert_not_called()
    assert len(output["trials"]) == 14
    reused["selection"]["fold"] = 1
    with pytest.raises(ValueError, match="different session/fold"):
        workflow.analyze_saved_spatial(fit, progress=False, reuse_payloads={SID2: reused})
    reused = payload(fit, SID2, models=("rescorla_wagner", "pearce_hall"))
    reused["fit"]["fold_parameters"].loc[:, "alpha"] += .1
    with pytest.raises(ValueError, match="different fitted parameters"):
        workflow.analyze_saved_spatial(fit, progress=False, reuse_payloads={SID2: reused})


def test_incomplete_viewer_payload_falls_back_to_complete_replay(loaders):
    fit = fitted()
    reused = payload(fit, SID2, models=("rescorla_wagner",))
    workflow.analyze_saved_spatial(fit, progress=False, reuse_payloads={SID2: reused})
    assert loaders[1].call_count == 1


def test_session_cv_training_fold_is_rejected_but_trial_cv_qualified(loaders):
    with pytest.raises(ValueError, match="held-out fold"):
        workflow.analyze_saved_spatial(fitted(), models="rescorla_wagner", fold=1, progress=False)
    fit = fitted()
    fit["config"]["actual_cv_unit"] = "trial"
    with pytest.warns(UserWarning, match="not wholly held out"):
        output = workflow.analyze_saved_spatial(fit, progress=False)
    assert output["metadata"]["whole_sessions_held_out"] is False


@pytest.mark.parametrize("options", [dict(coverage="other"), dict(reference_kind="other"),
    dict(adaptation_sd=0), dict(session_ids=["not recorded"])])
def test_invalid_measurement_or_session_settings_fail_before_replay(loaders, options):
    with pytest.raises((ValueError, KeyError)):
        workflow.analyze_saved_spatial(fitted(), progress=False, **options)
    loaders[1].assert_not_called()
