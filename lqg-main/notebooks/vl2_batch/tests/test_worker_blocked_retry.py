"""Result/marker state transitions only: no data loading, fits, JAX, or GPU."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


RUNTIME = Path(__file__).resolve().parents[1]/"runtime"


def module(name, filename):
    spec = importlib.util.spec_from_file_location(name,RUNTIME/filename)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


worker = module("vl2_worker_blocked_retry_test","vl2_worker.py")
cluster = module("vl2_cluster_blocked_retry_test","vl2_cluster.py")


@pytest.fixture
def planned(tmp_path, monkeypatch):
    starts = [dict(id=f"kaki_f01_surprise_gated_rw_s{i:02d}",role="fit",animal="kaki",
                   model="surprise_gated_rw",fold=1,start=i,dependencies=[])
              for i in range(1,4)]
    task = dict(id="kaki_f01_surprise_gated_rw_score",role="score",animal="kaki",
                model="surprise_gated_rw",fold=1,dependencies=[t["id"] for t in starts])
    hashes = {name:hashlib.sha256((RUNTIME/name).read_bytes()).hexdigest()
              for name in ("vl2_worker.py","vl2_cluster.py")}
    scientific = dict(schema=cluster.SCHEMA,study=dict(n_starts=3,seed=2026),
        bundle_fingerprint="input_fingerprint",source_hashes=hashes,
        folds={"kaki":[dict(fold=1,heldout_groups=["kaki_s1"])]})
    design = dict(scientific,fingerprint=worker.digest(scientific),
        bundle=dict(path="immutable_inputs",fingerprint="input_fingerprint",manifest_sha256="abc"),
        tasks=starts+[task])
    run = tmp_path/("vl2_"+design["fingerprint"][:16])
    worker.atomic_json(run/"design.json",design)
    monkeypatch.setitem(sys.modules,"vl2_worker",worker)
    monkeypatch.setattr(cluster,"load_design",lambda _run:(run,design))
    return SimpleNamespace(run=run,design=design,task=task,starts=starts,
        path=worker.task_directory(run,task)/"result.json")


def completed(planned, task):
    science,signature = worker.task_signatures(planned.design,task)
    result = dict(status="completed",signature=signature,science_signature=science,
                  task=task,start=task.get("start"),training_objective=.125)
    worker.atomic_json(worker.task_directory(planned.run,task)/"result.json",result)
    return result


def finish_dependencies(planned):
    for task in planned.starts:
        completed(planned,task)


def legacy(planned):
    return dict(status="blocked",task_id=planned.task["id"],
                dependencies=planned.task["dependencies"][1:])


def invoke(planned):
    return cluster.main(["worker","--run",str(planned.run),"--task-id",planned.task["id"]])


@pytest.mark.parametrize("old_marker",[False,True],ids=["signed","legacy"])
def test_blocked_then_completed_dependencies_retries_only_scoring(planned, monkeypatch, old_marker):
    p = planned
    with pytest.raises(RuntimeError,match="Prerequisite outputs unavailable"):
        invoke(p)
    marker = worker.read_json(p.path)
    science,signature = worker.task_signatures(p.design,p.task)
    assert marker["status"] == "blocked"
    assert marker["signature"] == signature
    assert marker["science_signature"] == science
    assert marker["run_fingerprint"] == p.design["fingerprint"]
    assert marker["task"] == p.task
    assert marker["dependencies"] == p.task["dependencies"]
    if old_marker:
        worker.atomic_json(p.path,legacy(p))
    finish_dependencies(p)
    original = {task["id"]:(worker.task_directory(p.run,task)/"result.json").read_bytes()
                for task in p.starts}
    calls = []
    def score(run, task_id, *, device=None):
        assert run == p.run and task_id == p.task["id"]
        assert worker.check_task_result(run,p.design,p.task) is None
        calls.append(task_id)
        return completed(p,p.task)
    monkeypatch.setattr(worker,"run_task",score)
    assert invoke(p) == 0
    assert calls == [p.task["id"]]
    assert worker.read_json(p.path)["status"] == "completed"
    assert original == {task["id"]:(worker.task_directory(p.run,task)/"result.json").read_bytes()
                        for task in p.starts}
    # A completed score is reused without entering the numerical worker.
    monkeypatch.setattr(worker,"run_task",lambda *_a,**_kw:pytest.fail("completed score rerun"))
    assert invoke(p) == 0


def test_signed_marker_is_retryable_while_dependencies_remain_missing(planned):
    p = planned
    marker = worker.blocked_result(p.design,p.task,p.task["dependencies"][:1])
    worker.atomic_json(p.path,marker)
    assert worker.check_task_result(p.run,p.design,p.task) is None
    with pytest.raises(RuntimeError,match="Prerequisite outputs unavailable"):
        invoke(p)
    assert worker.read_json(p.path)["schema"] == worker.BLOCKED_SCHEMA


@pytest.mark.parametrize("mutation",[
    {"task_id":"other_task"},
    {"dependencies":["other_start"]},
    {"dependencies":[]},
    {"dependencies":"not_a_list"},
    {"dependencies":["kaki_f01_surprise_gated_rw_s02"]*2},
    {"dependencies":["kaki_f01_surprise_gated_rw_s03","kaki_f01_surprise_gated_rw_s02"]},
    {"training_objective":.1},
    {"signature":None},
])
def test_legacy_exception_requires_exact_historical_shape_and_planned_identity(planned, mutation):
    p = planned
    finish_dependencies(p)
    worker.atomic_json(p.path,{**legacy(p),**mutation})
    before = p.path.read_bytes()
    with pytest.raises(ValueError,match="Incompatible existing result"):
        invoke(p)
    assert p.path.read_bytes() == before


def test_legacy_marker_requires_matching_frozen_code_and_all_prerequisite_signatures(planned):
    p = planned
    worker.atomic_json(p.path,legacy(p))
    with pytest.raises(ValueError,match="Incompatible existing result"):
        invoke(p)
    finish_dependencies(p)
    dependency = worker.task_directory(p.run,p.starts[0])/"result.json"
    row = worker.read_json(dependency)
    row["signature"] = "different_scientific_configuration"
    worker.atomic_json(dependency,row)
    with pytest.raises(ValueError,match="Incompatible existing result"):
        invoke(p)
    completed(p,p.starts[0])
    # Even correctly signed prerequisites from a different source revision do
    # not authorize migrating an unsigned marker with the current executable.
    p.design["source_hashes"]["vl2_worker.py"] = "different_frozen_source"
    scientific = {key:p.design[key] for key in
                  ("schema","study","bundle_fingerprint","source_hashes","folds")}
    p.design["fingerprint"] = worker.digest(scientific)
    worker.atomic_json(p.run/"design.json",p.design)
    finish_dependencies(p)
    with pytest.raises(ValueError,match="Incompatible existing result"):
        invoke(p)


def test_legacy_fixed_marker_requires_current_preparation_fingerprint(planned):
    p = planned
    task = dict(id="kaki_f01_no_learning",role="fixed",animal="kaki",model="no_learning",
                fold=1,dependencies=["prepare"])
    p.design["tasks"] += [dict(id="prepare",role="prepare",dependencies=[]),task]
    worker.atomic_json(p.run/"design.json",p.design)
    path = worker.task_directory(p.run,task)/"result.json"
    worker.atomic_json(path,dict(status="blocked",task_id=task["id"],dependencies=["prepare"]))
    worker.atomic_json(p.run/"prepare_result.json",dict(status="completed",fingerprint="wrong_run"))
    with pytest.raises(ValueError,match="Incompatible existing result"):
        worker.check_task_result(p.run,p.design,task)
    worker.atomic_json(p.run/"prepare_result.json",
                       dict(status="completed",fingerprint=p.design["fingerprint"]))
    assert worker.check_task_result(p.run,p.design,task) is None


def test_real_worker_reaches_execution_after_legacy_marker_validation(planned, monkeypatch):
    p = planned
    finish_dependencies(p)
    worker.atomic_json(p.path,legacy(p))
    class ExecutionReached(Exception):
        pass
    def before_numerical_imports(*args, **kwargs):
        raise ExecutionReached
    monkeypatch.setattr(worker,"Monitor",before_numerical_imports)
    for key in ("JAX_PLATFORMS","JAX_ENABLE_X64","XLA_PYTHON_CLIENT_PREALLOCATE","MPLBACKEND"):
        monkeypatch.setenv(key,"original_test_value")
    with pytest.raises(ExecutionReached):
        worker.run_task(p.run,p.task["id"],device="cpu")
    assert worker.read_json(p.path) == legacy(p)


@pytest.mark.parametrize("mutation",[
    {"signature":"different_signature"},
    {"run_fingerprint":"different_run"},
    {"science_signature":"different_science"},
    {"task_id":"different_task"},
    {"task":{"id":"different_task"}},
    {"schema":"unknown_marker"},
])
def test_signed_blocked_marker_requires_run_task_and_scientific_identity(planned, mutation):
    p = planned
    marker = worker.blocked_result(p.design,p.task,p.task["dependencies"])
    worker.atomic_json(p.path,{**marker,**mutation})
    with pytest.raises(ValueError,match="Incompatible existing result"):
        invoke(p)


def test_blocked_marker_cannot_be_retried_at_another_result_path_or_design(planned):
    p = planned
    finish_dependencies(p)
    other = p.run/"other"/"result.json"
    worker.atomic_json(other,legacy(p))
    _,signature = worker.task_signatures(p.design,p.task)
    with pytest.raises(ValueError,match="Incompatible existing result"):
        worker._check_result(other,signature,run=p.run,design=p.design,task=p.task)
    worker.atomic_json(p.path,legacy(p))
    different = copy.deepcopy(p.design)
    different["study"]["seed"] += 1
    with pytest.raises(ValueError,match="Incompatible existing result"):
        worker.check_task_result(p.run,different,p.task)


@pytest.mark.parametrize("status",["completed","interrupted","failed"])
def test_real_results_keep_strict_signature_gate_and_are_never_overwritten(planned, status):
    p = planned
    _,signature = worker.task_signatures(p.design,p.task)
    row = dict(status=status,signature=signature,task=p.task,training_objective=.125)
    worker.atomic_json(p.path,row)
    if status == "completed":
        # A compatible completion is reusable even if an input dependency
        # record later disappears; it must not become a blocked sentinel.
        assert invoke(p) == 0
        assert worker.check_task_result(p.run,p.design,p.task) == row
    else:
        assert worker.check_task_result(p.run,p.design,p.task) is None
    for bad in ({**row,"signature":"wrong"}, {key:value for key,value in row.items() if key!="signature"}):
        worker.atomic_json(p.path,bad)
        before = p.path.read_bytes()
        with pytest.raises(ValueError,match="Incompatible existing result"):
            invoke(p)
        assert p.path.read_bytes() == before


def test_nonfinite_completed_objective_is_not_reused(planned):
    p = planned
    row = completed(p,p.task)
    row["training_objective"] = "nan"
    worker.atomic_json(p.path,row)
    with pytest.raises(ValueError,match="Nonfinite completed objective"):
        invoke(p)
