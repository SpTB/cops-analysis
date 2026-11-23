"""Saved-fit loading/fold selection never fits or silently averages models."""
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pytest

import vlfitting_results as results

SID1 = "rewSwitches_lychee_2026.10.22_s01"
SID2 = "rewSwitches_lychee_2026.10.29_s01"


def notebook_fit():
    return dict(schema=results.SCHEMA, animal="lychee",
        config=dict(models=["rescorla_wagner"], actual_cv_unit="trial"),
        fold_parameters=pd.DataFrame([dict(animal="lychee", model="rescorla_wagner", fold=1, alpha=.2),
                                      dict(animal="lychee", model="rescorla_wagner", fold=2, alpha=.8)]),
        predictions=pd.DataFrame(dict(session_id=[SID1, SID1], animal="lychee",
            dataset="rewSwitches", date="2026.10.22", fold=[1,2])),
        history_coverage=pd.DataFrame())


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf8")


def batch_fixture(root):
    run = root / "run"
    code = run / "code"
    code.mkdir(parents=True)
    stub = '''CALLS = []
def load_bundle(path, **kwargs):
    CALLS.append((str(path), kwargs))
    sid = kwargs['session_ids'][0]
    return {'sessions': [{'session_id': sid, 'animal': 'lychee'}],
            'prepared': {'histories': [{'n_steps': 3, 'from_archive': True}]}}
'''
    (code / "vl2_inputs.py").write_text(stub, encoding="utf8")
    (code / "src").mkdir()
    (code / "src/vlfitting_learners.py").write_text("TOKEN = 'frozen equations'\n", encoding="utf8")
    source_hashes = {name: hashlib.sha256((code / name).read_bytes()).hexdigest()
                     for name in ("vl2_inputs.py", "src/vlfitting_learners.py")}
    design = dict(schema="vl2-empirical-cluster-v1", bundle_fingerprint="same-inputs",
        bundle=dict(path="/remote-only/inputs"), source_hashes=source_hashes,
        study=dict(models=["no_learning", "rescorla_wagner"], cv_unit="session"),
        folds=dict(lychee=[dict(fold=1, heldout_groups=[SID1]), dict(fold=2, heldout_groups=[SID2])]))
    write_json(run / "design.json", design)
    write_json(run / "input_manifest.json", dict(sessions=[dict(session_id=SID1, animal="lychee"),
                                                          dict(session_id=SID2, animal="lychee")]))
    for role, model in (("fixed", "no_learning"), ("selected", "rescorla_wagner")):
        write_json(run / role / "lychee" / model / "fold_01/result.json",
            dict(status="completed", animal="lychee", model=model, fold=1,
                 bundle_id="same-inputs", parameters={"alpha": 0. if model == "no_learning" else .6},
                 heldout_groups=[SID1], training_nll=.05, joint_gradient_converged=False,
                 review_flags=["joint_gradient_tolerance_not_reached"]))
    write_json(run / "starts/lychee/rescorla_wagner/fold_02/start_01/result.json",
               dict(status="completed", parameters={"alpha":4.8}))
    bundle = root / "vl2_empirical_inputs_matching"
    write_json(bundle / "bundle.json", dict(bundle_id="same-inputs"))
    return run, bundle


def test_latest_fit_is_top_level_and_animal_specific(tmp_path):
    for name, clock in (("lychee_old.joblib", 1), ("lychee_new.joblib", 2), ("kaki_newer.joblib", 9)):
        (tmp_path / name).write_bytes(b"fixture")
        os.utime(tmp_path / name, (clock, clock))
    background = tmp_path / "background/lychee_latest.joblib"
    background.parent.mkdir()
    background.write_bytes(b"not a top-level saved fit")
    assert results.find_latest_notebook_fit(tmp_path).name == "lychee_new.joblib"
    assert results.find_latest_notebook_fit(tmp_path, animal="kaki").name == "kaki_newer.joblib"


def test_notebook_joblib_load_and_latest_default(tmp_path):
    path = tmp_path / "lychee_fixture.joblib"
    joblib.dump(notebook_fit(), path)
    actual = results.load_saved_result(fit_root=tmp_path)
    pd.testing.assert_frame_equal(actual["fold_parameters"], notebook_fit()["fold_parameters"])
    assert actual["inspection_source"]["kind"] == "notebook"
    assert Path(actual["inspection_source"]["path"]) == path


@pytest.mark.parametrize("settings", [dict(source="other"), dict(source="batch"),
    dict(source="notebook", run_dir="somewhere"), dict(fit_path="a", run_dir="b")])
def test_ambiguous_or_invalid_source_rejected(settings):
    with pytest.raises(ValueError):
        results.load_saved_result(**settings)


def test_reports_only_are_not_a_full_result(tmp_path):
    (tmp_path / "reports").mkdir()
    with pytest.raises(FileNotFoundError, match="FULL results"):
        results.load_saved_result(source="batch", run_dir=tmp_path)


def test_batch_reads_only_selected_completed_results(tmp_path):
    run, _ = batch_fixture(tmp_path)
    fit = results.load_saved_result(source="batch", run_dir=tmp_path)
    assert fit["inspection_source"]["run_dir"] == str(run)
    assert len(fit["fold_parameters"]) == 2
    assert fit["predictions"].empty
    assert set(fit["fold_parameters"].fold) == {1}
    assert fit["fold_parameters"].loc[fit["fold_parameters"].model.eq("rescorla_wagner"), "alpha"].iloc[0] == .6
    assert set(results.session_table(fit).session_id) == {SID1,SID2}


def test_partial_batch_has_no_fabricated_winner(tmp_path):
    run, _ = batch_fixture(tmp_path)
    (run / "selected/lychee/rescorla_wagner/fold_01/result.json").unlink()
    fit = results.load_saved_result(source="batch", run_dir=run)
    selected = results.select_fold_for_session(fit, SID1)
    assert selected["config"]["models"] == ["no_learning"]
    with pytest.raises(ValueError, match="No completed fitted fold"):
        results.select_fold_for_session(fit, SID2)


def test_behavioral_parameter_names_come_from_frozen_source(tmp_path):
    run, _ = batch_fixture(tmp_path)
    source = run / "code/src/vlfitting.py"
    source.write_text("READOUT_NAMES = ('new_rate', 'new_value')\n", encoding="utf8")
    design = json.loads((run / "design.json").read_text())
    design['source_hashes']['src/vlfitting.py'] = hashlib.sha256(source.read_bytes()).hexdigest()
    write_json(run / "design.json", design)
    path = run / "selected/lychee/rescorla_wagner/fold_01/result.json"
    row = json.loads(path.read_text())
    row['theta'] = [1.2,3.4]
    write_json(path, row)
    fit = results.load_saved_result(source="batch", run_dir=run)
    parameter = fit['fold_parameters'].loc[fit['fold_parameters'].model.eq('rescorla_wagner')].iloc[0]
    assert parameter.new_rate == 1.2 and parameter.new_value == 3.4
    row['theta'] = [1.2]
    write_json(path, row)
    with pytest.raises(ValueError, match='names/count mismatch'):
        results.load_saved_result(source='batch', run_dir=run)


def test_session_fold_auto_and_explicit_training_qualification(tmp_path):
    run, _ = batch_fixture(tmp_path)
    fit = results.load_saved_result(source="batch", run_dir=run)
    selected = results.select_fold_for_session(fit, SID1)
    assert selected["inspection_source"]["selection"]["session_held_out"] is True
    assert selected["inspection_source"]["selection"]["fold"] == 1
    trained = results.select_fold_for_session(fit, SID2, fold=1)
    assert trained["inspection_source"]["selection"]["session_held_out"] is False


def test_trial_fold_never_averaged_and_child_results_cannot_override_selection():
    fit = notebook_fit()
    fit["inspection_source"] = dict(kind="notebook")
    wrong_child = notebook_fit()
    wrong_child["fold_parameters"]["alpha"] = .77
    fit["animal_fits"] = [wrong_child]
    with pytest.warns(UserWarning, match="not an average"):
        selected = results.select_fold_for_session(fit, SID1)
    assert "animal_fits" not in selected
    assert selected["fold_parameters"].alpha.tolist() == [.2]
    assert selected["inspection_source"]["selection"]["parameter_mode"] == "single_fitted_fold"
    assert selected["inspection_source"]["selection"]["session_held_out"] is False
    assert results.select_fold_for_session(fit, SID1, fold=2)["fold_parameters"].alpha.tolist() == [.8]
    with pytest.raises(ValueError, match="fold must"):
        results.select_fold_for_session(fit, SID1, fold=3)


def test_wrong_saved_path_identity_rejected(tmp_path):
    run, _ = batch_fixture(tmp_path)
    path = run / "selected/lychee/rescorla_wagner/fold_01/result.json"
    payload = json.loads(path.read_text())
    payload["model"] = "pearce_hall"
    write_json(path, payload)
    with pytest.raises(ValueError, match="identity differs"):
        results.load_saved_result(source="batch", run_dir=run)


def test_exact_portable_session_loaded_without_raw_or_matlab(tmp_path):
    run, bundle = batch_fixture(tmp_path)
    fit = results.load_saved_result(source="batch", run_dir=run)
    session, history = results.load_batch_session(fit, SID1, bundle_dir=bundle, return_history=True)
    assert session["session_id"] == SID1
    assert history == dict(n_steps=3, from_archive=True)
    module = results.load_frozen_module(fit, "vl2_inputs")
    assert module.CALLS[-1][1] == dict(session_ids=[SID1], verify=True,
        engine="numpy", load_histories=True, load_sessions=True)
    assert results.resolve_batch_bundle(fit) == bundle.resolve()


def test_wrong_bundle_rejected_before_loading(tmp_path):
    run, bundle = batch_fixture(tmp_path)
    fit = results.load_saved_result(source="batch", run_dir=run)
    write_json(bundle / "bundle.json", dict(bundle_id="different-inputs"))
    with pytest.raises(ValueError, match="fingerprint"):
        results.load_batch_session(fit, SID1, bundle_dir=bundle)


def test_same_bundle_id_but_changed_manifest_is_rejected(tmp_path):
    run, bundle = batch_fixture(tmp_path)
    design = json.loads((run / "design.json").read_text())
    design["bundle"]["manifest_sha256"] = hashlib.sha256((bundle / "bundle.json").read_bytes()).hexdigest()
    write_json(run / "design.json", design)
    fit = results.load_saved_result(source="batch", run_dir=run)
    assert results.resolve_batch_bundle(fit, bundle) == bundle.resolve()
    write_json(bundle / "bundle.json", dict(bundle_id="same-inputs", changed=True))
    with pytest.raises(ValueError, match="manifest checksum"):
        results.resolve_batch_bundle(fit, bundle)


def test_frozen_import_is_private_and_hash_checked(tmp_path):
    run, _ = batch_fixture(tmp_path)
    fit = results.load_saved_result(source="batch", run_dir=run)
    existing = SimpleNamespace(TOKEN="live MAIN")
    with patch.dict(sys.modules, {"vlfitting_learners":existing}):
        frozen = results.load_frozen_module(fit, "vlfitting_learners")
        assert frozen.TOKEN == "frozen equations"
        assert sys.modules["vlfitting_learners"] is existing
    (run / "code/src/vlfitting_learners.py").write_text("TOKEN='changed'\n")
    with pytest.raises(ValueError, match="checksum"):
        results.load_frozen_module(fit, "vlfitting_learners")


def test_unrecorded_frozen_source_is_not_silently_executed(tmp_path):
    run, _ = batch_fixture(tmp_path)
    fit = results.load_saved_result(source="batch", run_dir=run)
    fit["inspection_source"]["design"]["source_hashes"].pop("src/vlfitting_learners.py")
    with pytest.raises(ValueError, match="No recorded checksum"):
        results.load_frozen_module(fit, "vlfitting_learners")


def test_local_loader_uses_exact_date_and_physical_file_without_refitting():
    fit = notebook_fit()
    fit["inspection_source"] = dict(kind="notebook")
    fake = dict(sessions=[dict(session_id=SID1)])
    with patch("vlfitting_data.load_sessions", return_value=fake) as load:
        session = results.load_local_session(fit, SID1, data_root="raw", output_root="outputs")
    assert session["session_id"] == SID1
    assert load.call_args.args[2:] == ("lychee", "2026.10.22", "2026.10.22")
    assert load.call_args.kwargs["sessions"] == 1
    assert load.call_args.kwargs["dataset"] == "rewSwitches"
    assert load.call_args.kwargs["force_gaze_export"] is False
    assert load.call_args.kwargs["skip_load_errors"] is False


def test_bundle_environment_override_is_verified_and_explicit_path_wins(tmp_path):
    run, bundle = batch_fixture(tmp_path)
    fit = results.load_saved_result(source="batch", run_dir=run)
    wrong = tmp_path / "wrong"
    write_json(wrong / "bundle.json", dict(bundle_id="not-this-cohort"))
    with patch.dict(os.environ, {"COPS_VL2_INPUT_DIR": str(wrong)}):
        with pytest.raises(ValueError, match="fingerprint"):
            results.resolve_batch_bundle(fit)
        assert results.resolve_batch_bundle(fit, bundle) == bundle.resolve()
    with patch.dict(os.environ, {"COPS_VL2_INPUT_DIR": str(bundle)}):
        assert results.resolve_batch_bundle(fit) == bundle.resolve()


def test_batch_reconstruction_uses_exact_frozen_history_fold_and_equations(tmp_path):
    run, bundle = batch_fixture(tmp_path)
    fit = results.load_saved_result(source="batch", run_dir=run)
    session = dict(session_id=SID1)
    history = dict(n_steps=3, from_archive=True)
    frozen = SimpleNamespace(TOKEN="frozen")
    maps = {"RW": dict(name="rescorla_wagner")}
    with patch.object(results, "load_batch_session", return_value=(session, history)) as load, \
         patch.object(results, "load_frozen_module", return_value=frozen) as module, \
         patch("vlfitting_beliefs.build_value_inspector_models", return_value=maps) as build:
        actual = results.reconstruct_session_models(fit, SID1,
            models="rescorla_wagner", bundle_dir=bundle,
            store_reward_event_snapshots=False)
    assert actual["selection"]["fold"] == 1
    assert actual["selection"]["session_held_out"] is True
    assert actual["models"] is maps
    assert actual["history"] is history
    assert actual["session"] is session
    assert actual["available_models"] == ("rescorla_wagner",)
    assert actual["missing_models"] == ()
    assert actual["fit"]["fold_parameters"].loc[
        actual["fit"]["fold_parameters"].model.eq("rescorla_wagner"), "alpha"].tolist() == [.6]
    assert load.call_args.kwargs == dict(bundle_dir=bundle, return_history=True)
    assert module.call_args.args[1] == "vlfitting_learners"
    assert build.call_args.kwargs == dict(models=("rescorla_wagner",),
        learner_module=frozen, prepared_history=history,
        reward_belief_builder=None, store_reward_event_snapshots=False)


def test_incomplete_models_are_explicit_and_strict_mode_fails_before_loading(tmp_path):
    run, _ = batch_fixture(tmp_path)
    fit = results.load_saved_result(source="batch", run_dir=run)
    fit["config"]["models"].append("pearce_hall")
    with patch.object(results, "load_batch_session", return_value=(dict(session_id=SID1), {})), \
         patch.object(results, "load_frozen_module", return_value=SimpleNamespace()), \
         patch("vlfitting_beliefs.build_value_inspector_models", return_value={"RW": {}}) as build:
        with pytest.warns(UserWarning, match="omitted models.*pearce_hall"):
            actual = results.reconstruct_session_models(fit, SID1)
    assert actual["requested_models"] == ("no_learning", "rescorla_wagner", "pearce_hall")
    assert actual["missing_models"] == ("pearce_hall",)
    assert build.call_args.kwargs["models"] == ("no_learning", "rescorla_wagner")
    with patch.object(results, "load_batch_session") as load:
        with pytest.raises(ValueError, match="No completed selected.*pearce_hall"):
            results.reconstruct_session_models(fit, SID1,
                models=("rescorla_wagner", "pearce_hall"), allow_missing_models=False)
        load.assert_not_called()
    with pytest.raises(ValueError, match="No requested model"):
        results.reconstruct_session_models(fit, SID1, models="pearce_hall")


def test_ideal_reconstruction_injects_frozen_reward_builder(tmp_path):
    run, _ = batch_fixture(tmp_path)
    fit = results.load_saved_result(source="batch", run_dir=run)
    fit["fold_parameters"] = pd.concat([fit["fold_parameters"], pd.DataFrame([
        dict(animal="lychee", model="ideal_observer", fold=1)])], ignore_index=True)
    frozen_builder = object()
    frozen_learner = SimpleNamespace()
    reward = SimpleNamespace(build_ideal_reward_belief=frozen_builder)
    with patch.object(results, "load_batch_session", return_value=(dict(session_id=SID1), {})), \
         patch.object(results, "load_frozen_module", side_effect=[frozen_learner, reward]) as module, \
         patch("vlfitting_beliefs.build_value_inspector_models", return_value={"Perfect learner": {}}) as build:
        results.reconstruct_session_models(fit, SID1, models="ideal_observer")
    assert [call.args[1] for call in module.call_args_list] == ["vlfitting_learners", "rewlearn"]
    assert build.call_args.kwargs["reward_belief_builder"] is frozen_builder


def test_notebook_reconstruction_never_averages_folds_or_loads_batch():
    fit = notebook_fit()
    fit["inspection_source"] = dict(kind="notebook")
    with patch.object(results, "load_local_session", return_value=dict(session_id=SID1)) as load, \
         patch.object(results, "load_batch_session") as batch, \
         patch("vlfitting_beliefs.build_value_inspector_models", return_value={"RW": {}}):
        actual = results.reconstruct_session_models(fit, SID1, fold=2,
            data_root="raw", output_root="outputs")
    assert actual["fit"]["fold_parameters"].alpha.tolist() == [.8]
    assert actual["selection"]["parameter_mode"] == "single_fitted_fold"
    assert actual["selection"]["session_held_out"] is False
    assert actual["history"] is None
    assert load.call_args.kwargs == dict(data_root="raw", output_root="outputs", prediction_roots=None)
    batch.assert_not_called()


def test_iterator_is_lazy_and_reports_coverage_without_retaining_sessions(tmp_path, capsys):
    run, _ = batch_fixture(tmp_path)
    fit = results.load_saved_result(source="batch", run_dir=run)
    payload = dict(session_id=SID1, missing_models=("pearce_hall",), models={"RW": {}})
    with patch.object(results, "reconstruct_session_models", return_value=payload) as reconstruct:
        iterator = results.iter_inspector_sessions(fit, session_ids=[SID1], animal="lychee")
        reconstruct.assert_not_called()
        assert next(iterator) is payload
        assert reconstruct.call_args.kwargs["store_reward_event_snapshots"] is False
        assert reconstruct.call_args.kwargs["warn_missing"] is False
        with pytest.raises(StopIteration):
            next(iterator)
    output = capsys.readouterr().out
    assert "Spatial replay: 1/1" in output
    assert "Missing selected models: pearce_hall" in output
    with pytest.raises(KeyError, match="Unknown physical session"):
        next(results.iter_inspector_sessions(fit, session_ids=["unrecorded"]))
