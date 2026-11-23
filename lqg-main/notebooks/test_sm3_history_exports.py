"""Immutable inference-only sidecar contracts; no MATLAB, optimizer or GPU."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import os
import socket
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

import sm3_exports as exports


@pytest.fixture
def history_export(tmp_path, monkeypatch):
    root = tmp_path
    (root/"fits").mkdir()
    (root/"preds").mkdir()
    native = root/"native.mat"
    native.write_bytes(b"existing native export")
    stem = "kaki_2026.09.30_targetidsens3_distance_gated_random_effect_cv"
    fit = root/"fits"/(stem+".joblib")
    prediction = root/"preds"/(stem+"_predictions.csv")
    joblib.dump({"animal":"kaki", "date":"2026.09.30", "value":1}, fit)
    pd.DataFrame(dict(block=[1], trial_no=[10], step=[1],
                      filtered_pTLeft=[.7], filtered_pTRight=[.2],
                      filtered_pNonTracking=[.1])).to_csv(prediction,index=False)
    table = pd.DataFrame(dict(block=[2], trial_no=[20], step=[1],
        filtered_pTLeft=[.6], filtered_pTRight=[.3], filtered_pNonTracking=[.1],
        sensory_sd_TLeft_deg=[.8], sensory_sd_TRight_deg=[.9], sensorimotor_latency_ms=[150.],
        sm3_history_only=[True], vl_score_mask=[False], prediction_role=["history_only"]))
    table["fold"]=1
    table["sm3_history_observed"]=True
    for column in exports.HISTORY_SENSORY_COLUMNS:
        table[column]=.9 if "sd_" in column else 0.
    calls=[]
    def infer(artifact, **kwargs):
        calls.append(artifact["value"])
        return table.copy(), {"schema":"test-history", "n_rows":len(table)}
    helper = SimpleNamespace(history_prediction_rows=infer,
        native_export_dependencies=lambda artifact:[{"block":2,"path":str(native)}])
    monkeypatch.setitem(sys.modules,"sm3_history",helper)
    monkeypatch.setattr(exports,"_history_source_hashes",lambda:{"fixture":"same"})
    exports._HISTORY_ARTIFACT_CACHE.clear()
    exports._HISTORY_DEPENDENCY_CACHE.clear()
    exports._HISTORY_FILE_HASH_CACHE.clear()
    return SimpleNamespace(root=root,fit=fit,prediction=prediction,native=native,
                           calls=calls,table=table,helper=helper)


def test_sidecar_is_separate_idempotent_and_does_not_change_saved_predictions(history_export, monkeypatch):
    f=history_export
    before={path:exports.file_sha256(path) for path in (f.fit,f.prediction)}
    first, provenance = exports.load_learning_history_predictions(f.prediction,progress=None)
    assert f.calls==[1]
    assert provenance["reused"] is False
    assert Path(provenance["predictions_path"]).is_relative_to(f.prediction.parent/"learning_history")
    assert Path(provenance["manifest_path"]).is_file()
    assert list(f.prediction.parent.glob("*_predictions.csv"))==[f.prediction]
    assert all(exports.file_sha256(path)==value for path,value in before.items())
    # Simulate a fresh process: pointer metadata permits fast reuse without
    # deserializing the fitted day again or redoing any posterior inference.
    exports._HISTORY_ARTIFACT_CACHE.clear()
    exports._HISTORY_DEPENDENCY_CACHE.clear()
    monkeypatch.setattr(exports,"load_joblib_portable",lambda *_a:pytest.fail("cached fit must not be loaded"))
    second, reused=exports.load_learning_history_predictions(f.prediction,progress=None)
    assert reused["reused"] is True
    assert f.calls==[1]
    pd.testing.assert_frame_equal(first,second)


def test_new_native_or_fit_identity_produces_new_immutable_sidecar(history_export):
    f=history_export
    _, first=exports.load_learning_history_predictions(f.prediction,progress=None)
    first_path=Path(first["predictions_path"])
    first_bytes=first_path.read_bytes()
    f.native.write_bytes(b"new native export with more valid observations")
    _, second=exports.load_learning_history_predictions(f.prediction,progress=None)
    assert second["fingerprint"]!=first["fingerprint"]
    assert first_path.read_bytes()==first_bytes
    joblib.dump({"animal":"kaki","date":"2026.09.30","value":2},f.fit)
    _, third=exports.load_learning_history_predictions(f.prediction,progress=None)
    assert third["fingerprint"]!=second["fingerprint"]
    assert f.calls==[1,1,2]


@pytest.mark.parametrize("change",["duplicate","overlap","eligible","smoothed","bad_probability"])
def test_invalid_history_rows_do_not_publish(history_export,change):
    f=history_export
    if change=="duplicate":f.table=pd.concat([f.table,f.table],ignore_index=True)
    elif change=="overlap":f.table.loc[0,["block","trial_no"]]=[1,10]
    elif change=="eligible":f.table.loc[0,"vl_score_mask"]=True
    elif change=="smoothed":f.table["smoothed_xiTLeftTRight"]=.1
    else:f.table.loc[0,"filtered_pTLeft"]=1.2
    f.helper.history_prediction_rows=lambda *_a,**_k:(f.table.copy(),{})
    with pytest.raises(ValueError):exports.load_learning_history_predictions(f.prediction,progress=None)
    assert not list(f.prediction.parent.rglob("*_manifest.json"))


def test_empty_history_still_has_cached_complete_manifest(history_export):
    f=history_export
    f.helper.native_export_dependencies=lambda artifact:[]
    f.helper.history_prediction_rows=lambda *_a,**_k:(pd.DataFrame(),{"n_rejected_blocks":0})
    table, first=exports.load_learning_history_predictions(f.prediction,progress=None)
    assert table.empty
    table, second=exports.load_learning_history_predictions(f.prediction,progress=None)
    assert second["reused"]
    assert second["fingerprint"]==first["fingerprint"]


def test_generate_identity_and_repair_are_stable_and_do_not_refit(history_export):
    f=history_export
    before=exports.learning_history_dependency_identity(f.prediction)
    after=exports.learning_history_dependency_identity(f.prediction,generate=True,progress=None)
    assert before==after
    dry=exports.repair_selected_learning_histories(f.root,dry_run=True,progress=None)
    assert len(dry)==1 and f.calls==[1]
    real=exports.repair_selected_learning_histories(f.root,dry_run=False,progress=None)
    assert bool(real.reused.iloc[0])
    assert f.calls==[1]


def test_auto_generate_false_and_missing_native_raise_without_fabrication(history_export):
    f=history_export
    with pytest.raises(FileNotFoundError,match="No compatible history-only"):
        exports.load_learning_history_predictions(f.prediction,auto_generate=False,progress=None)
    f.native.unlink()
    with pytest.raises(FileNotFoundError,match="Native SM3 export"):
        exports.load_learning_history_predictions(f.prediction,progress=None)
    assert f.calls==[]


def test_batch_default_and_existing_fit_hook(monkeypatch):
    import batch_sm
    assert batch_sm._base_config(source_folder="rewSwitches")["export_learning_history"]
    assert not batch_sm._base_config()["export_learning_history"]
    assert not batch_sm._base_config(source_folder="rewSwitches",export_learning_history=False)["export_learning_history"]
    fake = {"reused":False,"predictions_path":"sidecar.csv","manifest_path":"sidecar.json","fingerprint":"abc"}
    monkeypatch.setattr(exports,"load_learning_history_predictions",lambda *_a:(pd.DataFrame([{}]),fake))
    row=batch_sm._ensure_sm3_learning_history("main_predictions.csv",{"export_learning_history":True})
    assert row["learning_history_status"]=="created" and row["learning_history_rows"]==1
    assert batch_sm._ensure_sm3_learning_history("main_predictions.csv",{})=={"learning_history_status":"disabled"}


def test_repair_selects_highest_numeric_version_not_newest_copied_timestamp(history_export):
    f=history_export
    newest=f.prediction.with_name(f.prediction.name.replace("_predictions.csv","_v10_predictions.csv"))
    newest.write_bytes(f.prediction.read_bytes())
    newfit=f.fit.with_name(f.fit.name.replace(".joblib","_v10.joblib"))
    newfit.write_bytes(f.fit.read_bytes())
    older=f.prediction.stat()
    os.utime(f.prediction,ns=(older.st_atime_ns,older.st_mtime_ns+1_000_000_000))
    result=exports.repair_selected_learning_histories(f.root,dry_run=True,progress=None)
    assert len(result)==1
    assert "_v10_" in result.source_predictions.iloc[0]


def test_dead_local_lock_is_preserved_and_recovered(history_export,monkeypatch):
    f=history_export
    pointer=exports._history_paths(f.prediction)[-1]
    pointer.parent.mkdir(parents=True)
    lock=pointer.with_suffix(".lock")
    lock.write_text(json.dumps(dict(host=socket.gethostname(),platform=os.name,pid=999999999,token="old")))
    monkeypatch.setattr(exports,"_history_process_alive",lambda pid:False)
    table, saved=exports.load_learning_history_predictions(f.prediction,progress=None)
    assert len(table)==1 and not lock.exists()
    assert list(pointer.parent.glob("*.orphaned_*"))


def test_live_lock_is_never_stolen(history_export,monkeypatch):
    f=history_export
    pointer=exports._history_paths(f.prediction)[-1]
    pointer.parent.mkdir(parents=True)
    lock=pointer.with_suffix(".lock")
    lock.write_text(json.dumps(dict(host=socket.gethostname(),platform=os.name,pid=999999999,token="live")))
    monkeypatch.setattr(exports,"_history_process_alive",lambda pid:True)
    with pytest.raises(TimeoutError):
        with exports._history_publication_lock(pointer,timeout=.01):
            pytest.fail("active lock must not be entered")
    assert lock.exists() and f.calls==[]


def test_changed_sidecar_is_never_silently_reused_or_overwritten(history_export):
    f=history_export
    _, saved=exports.load_learning_history_predictions(f.prediction,progress=None)
    path=Path(saved["predictions_path"])
    table=pd.read_csv(path)
    table.loc[0,"sm3_history_mean_left_x_deg"]=42.
    table.to_csv(path,index=False)
    changed=path.read_bytes()
    with pytest.raises(ValueError,match="Conflicting immutable"):
        exports.load_learning_history_predictions(f.prediction,progress=None)
    assert path.read_bytes()==changed
