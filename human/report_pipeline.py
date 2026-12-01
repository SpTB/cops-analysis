"""Discover, validate and report one participant without refitting valid science.

Public entry point: ``generate_report('t001')``. Raw MAT/EDF files and completed
analyses are read-only. Scientific caches and report versions have independent
identities: a page-layout change cannot invalidate an SM3 fit. ``dry_run=True``
returns the complete reviewable plan without writing or launching software.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import date, datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parents[1]
SEED = 20261124
MIN_COMPLETED_MAIN_TRIALS = 6
MODEL_PREPROCESSING = dict(timebase="step", modelType="two", useEyeTime=True,
    onlyGoState=True, mainOnly=True, includePreTrials=False, canonicalizeTargets=True,
    gazeAgg="median", interpBlinkSec=.15, lowpassHz=5, inBoundsPadPx=0,
    minFiniteFrac=0, nSteps=None, eyeSelection="mean")
CCG_OPTIONS = dict(ccgTimebase="step", targetStepTimingMode="frame", stepClockOffsetSec=0,
    lowpassHz=2, interpBlinkSec=0, aggregateMode="trial", demeanMode="chunk",
    minChunkSec=.1, minTrackingSec=.1, trackingBridgeMaxSec=0, ccgWindowSec=[-.5,1.5])
SCIENTIFIC_FILES = ["human/fit_human_sm3.py", "lqg-main/notebooks/tid.py",
    "lqg-main/notebooks/sm.py", "lqg-main/notebooks/cops_eye.py", "human/sm3_full_fit.py"]
MANIFEST_NAMES = {"delivery_manifest.json", "report_manifest.json", "pipeline_artifact_manifest.json"}
CV_REQUIRED_ARTIFACTS = ("fit_config.json","fit_diagnostics.json","sm3_model.joblib","heldout_predictions.mat",
    "parameters_by_fold_condition.csv","optimization_history.json")
SKIP_DIRS = {".git", ".venv", "__pycache__", "runtime_cache", "source_snapshot", "pdf_qa"}


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _plain(value):
    if isinstance(value, dict): return {str(k): _plain(v) for k,v in value.items()}
    if isinstance(value, (tuple,list)): return [_plain(v) for v in value]
    if isinstance(value, np.ndarray): return _plain(value.tolist())
    if isinstance(value, np.generic): return _plain(value.item())
    if isinstance(value, Path): return str(value)
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def _json(value):
    return (json.dumps(_plain(value), indent=2, sort_keys=True, allow_nan=False)+"\n").encode()


def _fingerprint(value):
    return hashlib.sha256(_json(value)).hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _permission_retry(operation):
    """Retry transient permission locks with 1.1 seconds of total backoff."""
    for delay in (.05,.15,.3,.6,None):
        try:
            return operation()
        except PermissionError:
            if delay is None:raise
            time.sleep(delay)


def _atomic(path, content):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+".pending")
    temporary.write_bytes(content)
    _permission_retry(lambda:temporary.replace(path))


def _participant_key(value):
    value = str(value).strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError("Participant must be a folder identifier, without path separators")
    match = re.fullmatch(r"([A-Za-z]+)0*(\d+)", value)
    return (match[1].lower(), int(match[2])) if match else (value.lower(),)


def _project_root(project_root, participant):
    if project_root is not None:
        candidates = [Path(project_root).expanduser()]
    elif os.environ.get("COPS_PROJECT_ROOT"):
        candidates = [Path(os.environ["COPS_PROJECT_ROOT"]).expanduser()]
    else:
        candidates = [*Path.cwd().parents, Path.cwd(), *ROOT.parents]
        data_env = os.environ.get("COPS_DATA_ROOT")
        if data_env: candidates += [Path(data_env), Path(data_env).parent]
        home = Path.home()
        candidates += [home/"cops_project", home/"Documents/cops_project"]
        candidates += list(home.glob("OneDrive*/cops_project"))
    valid = []
    for candidate in candidates:
        candidate = candidate.resolve()
        if (candidate/"data/human").is_dir() and candidate not in valid:
            valid.append(candidate)
    if len(valid) != 1:
        raise ValueError("Set project_root=... or COPS_PROJECT_ROOT to the unique project containing data/human")
    return valid[0]


def _field(record, name, default=None):
    value = record
    for piece in name.split("."):
        if not isinstance(value, dict) or piece not in value: return default
        value = value[piece]
    return value


def _hdf_ex(path):
    """Read MATLAB v7.3 numeric/char/cell/struct fields, without raw writes."""
    import h5py
    with h5py.File(path, "r") as file:
        def decode(obj):
            if isinstance(obj, h5py.Group):
                values = {name: decode(item) for name,item in obj.items() if not name.startswith("#")}
                kind = obj.attrs.get("MATLAB_class", b"")
                if kind in (b"struct", "struct"):
                    lengths = [len(v) for v in values.values() if isinstance(v, list)]
                    if lengths and max(lengths) > 1 and all(isinstance(v,list) and len(v)==max(lengths) for v in values.values()):
                        return [{key:value[i] for key,value in values.items()} for i in range(max(lengths))]
                return values
            raw = obj[()]
            if h5py.check_dtype(ref=obj.dtype):
                values = [decode(file[ref]) if ref else None for ref in np.asarray(raw).ravel(order="C")]
                return values[0] if len(values)==1 else values
            kind = obj.attrs.get("MATLAB_class", b"")
            if kind in (b"char", "char"):
                return "".join(chr(int(c)) for c in np.asarray(raw).ravel(order="C") if c)
            value = np.asarray(raw).T.squeeze()
            if kind in (b"logical", "logical"): value = value.astype(bool)
            return value.item() if value.ndim==0 else value
        return decode(file["ex"])


def _load_ex(path):
    try:
        return loadmat(path, variable_names=["ex"], simplify_cells=True).get("ex")
    except (NotImplementedError,ValueError):
        import h5py
        if h5py.is_hdf5(path):return _hdf_ex(path)
        raise


def _records(value):
    if isinstance(value,dict): return [value]
    return [record for record in np.atleast_1d(value).ravel().tolist() if isinstance(record,dict)]


def _validate_behavior_source(metadata, expected_sha256):
    # MATLAB JSON encodes a single struct as an object and multiple structs
    # as an array. Both represent the same ordered source-provenance schema.
    sources = _records(metadata.get("sources", []))
    if not sources or sources[0].get("sha256") != expected_sha256:
        raise ValueError("Behavior source differs")


def _semantic_digest(value):
    """Value/shape hash ignoring MATLAB numeric storage classes and field order."""
    digest = hashlib.sha256()
    def update(item):
        if hasattr(item,"_fieldnames"):
            update({key:getattr(item,key) for key in item._fieldnames})
        elif isinstance(item, dict):
            digest.update(b"struct{")
            for key in sorted(item):
                digest.update(key.encode()); update(item[key])
            digest.update(b"}")
        elif isinstance(item, (list,tuple)):
            digest.update(b"list[")
            for part in item: update(part)
            digest.update(b"]")
        elif isinstance(item,str):
            digest.update(b"str:"+item.encode("utf-8"))
        elif isinstance(item,(bytes,np.bytes_)):
            digest.update(b"bytes:"+bytes(item))
        elif item is None:
            digest.update(b"null")
        else:
            array = np.asarray(item)
            if array.dtype.names:
                digest.update(str(array.shape).encode())
                for record in array.ravel(order="C"):
                    update({key:record[key] for key in array.dtype.names})
                return
            if array.dtype.kind in "OUS":
                update(array.tolist()); return
            array = np.array(array, dtype="<f8", order="C")
            array[np.isnan(array)] = np.nan
            digest.update(str(array.shape).encode()); digest.update(array.tobytes())
    update(value)
    return digest.hexdigest()


def _recording_layout(path,participant_folder):
    relative=Path(path).relative_to(participant_folder)
    folders=[piece.casefold() for piece in relative.parts[:-1]]
    scope=Path(participant_folder)
    for piece in relative.parts[:-1]:
        if re.fullmatch(r"20\d{2}[.\-_]\d{2}[.\-_]\d{2}",piece):
            scope=Path(participant_folder)/Path(*relative.parts[:relative.parts.index(piece)+1])
    if any("practice" in piece or "instruction" in piece for piece in folders):return scope,"practice"
    if any(piece in {"edf","logs","log"} for piece in folders):return scope,"edf/log"
    if any("eyecal" in piece for piece in [*folders,relative.name.casefold()]):return scope,"calibration"
    if re.search(r"dailylog|practice|instruction|eyecal",relative.name,re.I):return scope,"companion"
    return scope,"experimental" if "experimental" in folders else "legacy"


def _no_native_gaze(trial):
    eye=trial.get("Eye",{})
    return (isinstance(eye,dict) and str(eye.get("source",""))=="eyelink" and
        (float(eye.get("n",0))<2 or np.asarray(eye.get("v",[])).size==0 or np.asarray(eye.get("t",[])).size<2))


def discover_sessions(participant, project_root, session_files=None, *, minimum_completed_main_trials=0):
    """Identify canonical recordings by contents; preserve source-index mapping.

    Filename t01/t001 aliases do not create participants. Copy suffixes are
    removed only when all trial values and scientific globals match. A copy
    with different data stops discovery instead of double-counting it.
    """
    data = Path(project_root)/"data/human"
    wanted = _participant_key(participant)
    folders=[]
    for candidate in data.iterdir():
        if not candidate.is_dir():continue
        try:
            if _participant_key(candidate.name)==wanted:folders.append(candidate)
        except ValueError:continue
    if len(folders)!=1: raise ValueError(f"Expected one participant folder for {participant} under {data}")
    folder = folders[0]
    paths = [Path(p).resolve() for p in session_files] if session_files is not None else sorted(folder.rglob("*.mat"))
    layouts={path:_recording_layout(path,folder) for path in paths}
    experimental_scopes={scope for scope,role in layouts.values() if role=="experimental"}
    inventory, groups, name_groups = [], {}, {}
    calibration = sorted(str(p.resolve()) for p in folder.rglob("*.mat") if _recording_layout(p,folder)[1]=="calibration")
    calibration_by_time={}
    for path in calibration:
        calibration_ex=_load_ex(path)
        saved=_field(calibration_ex,"eyeCal.native.savedAtPTB")
        if saved is not None and np.asarray(saved).size==1:
            calibration_by_time[float(saved)]=path
    for path in paths:
        if folder.resolve() not in path.resolve().parents:
            raise ValueError("Explicit session_files must belong to the requested participant folder")
        scope,role=layouts[path]
        if role in {"calibration","companion","practice","edf/log"}:
            inventory.append(dict(file=str(path), action="excluded", reason=role+" companion/tree")); continue
        if session_files is None and role!="experimental" and scope in experimental_scopes:
            inventory.append(dict(file=str(path),action="excluded",reason="authoritative experimental/ recordings exist in this dated scope"));continue
        ex = _load_ex(path)
        if not isinstance(ex,dict) or "Trials" not in ex:
            inventory.append(dict(file=str(path), action="excluded",reason="does not contain ex.Trials")); continue
        trials = _records(ex["Trials"])
        main = [(i+1,t) for i,t in enumerate(trials) if str(t.get("runPhase",""))=="main"]
        if not main:
            inventory.append(dict(file=str(path),action="excluded",reason="no main-phase trials")); continue
        completed=[(i,t) for i,t in main if bool(t.get("trialCompleted",False)) and bool(t.get("trialScored",False))]
        if len(completed) < minimum_completed_main_trials:
            inventory.append(dict(
                file=str(path), action="excluded",
                reason="below minimum completed and scored main trials per recording",
                n_completed_main_attempts=len(completed),
                minimum_completed_main_trials=minimum_completed_main_trials,
            ))
            continue
        eligible=[(i,t) for i,t in completed if int(t.get("target_num",0))==2 and not _no_native_gaze(t)]
        attempt_inventory=[]
        for i,t in main:
            complete=bool(t.get("trialCompleted",False));scored=bool(t.get("trialScored",False));targets=int(t.get("target_num",0))
            reason="" if complete and scored and targets==2 else ("aborted_or_unscored" if not(complete and scored) else "unsupported_target_number")
            if not reason and _no_native_gaze(t):reason="no_native_gaze_samples"
            attempt_inventory.append(dict(original_trial_index=i,completed=complete,scored=scored,target_num=targets,
                eligible_for_sm3=not bool(reason),exclusion_reason=reason,
                background=float(t.get("background_noise_lvl",np.nan)),visibility=float(t.get("target_visibility",np.nan))))
        globals_ = {key:_field(ex,key) for key in ("setup.screenRect","setup.monitorWidth","setup.viewingDistance",
            "setup.inputSampleRate","setup.adc.Rate","setup.horEyeSign","setup.refreshRate","fix.PCtr","exp.CoPs","stim.seq")}
        signature = _semantic_digest(dict(Trials=trials,scientificGlobals=globals_))
        stem = re.sub(r"\(\d+\)$", "", path.stem).casefold()
        match = re.search(r"_(\d{1,2})[.:](\d{2})(?:\.|_)",path.name)
        trial_clock=np.asarray(trials[0].get("ID",[])).ravel()
        header_clock=np.asarray(_field(ex,"Header.fileID",[])).ravel()
        if len(header_clock)>=6:
            recorded=datetime(*[int(v) for v in header_clock[:6]]);recorded_source="Header.fileID"
        elif len(trial_clock)>=6 and match:
            recorded=datetime(*[int(v) for v in trial_clock[:3]],int(match[1]),int(match[2]),0)
            recorded_source="filename minute label plus first-trial date; exact session start unavailable"
        elif len(trial_clock)>=6:
            recorded=datetime(*[int(v) for v in trial_clock[:6]]);recorded_source="first-trial ID fallback; exact session start unavailable"
        else:
            raise ValueError(f"Missing saved session/trial date in {path.name}")
        session_id = recorded.strftime("%Y-%m-%d_")+(f"{int(match[1]):02d}{match[2]}" if match else recorded.strftime("%H%M%S"))
        name_key=(recorded.date().isoformat(),stem)
        if name_key in name_groups and name_groups[name_key]!=signature:
            raise ValueError(f"Copy-suffixed session has different trials/settings: {path.name}; choose session_files explicitly")
        name_groups[name_key]=signature
        cells = Counter((float(t.get("background_noise_lvl",np.nan)),float(t.get("target_visibility",np.nan))) for _,t in eligible)
        if any(not np.all(np.isfinite(key)) for key in cells):
            raise ValueError(f"Missing scientific condition in {path.name}")
        epoch_indices={}
        for i,t in main:
            saved=_field(t,"eyeCal.native.savedAtPTB")
            if saved is not None and np.asarray(saved).size==1:epoch_indices.setdefault(float(saved),[]).append(i)
        epoch_files=sorted({calibration_by_time[saved] for saved in epoch_indices if saved in calibration_by_time})
        candidate = dict(session_id=session_id, raw_file=str(path), raw_sha256=sha256(path),discovery_role=role,
            recording_id=session_id,recording_date=recorded.date().isoformat(),session_group=recorded.date().isoformat(),
            trial_semantic_sha256=signature, recording_time=recorded.isoformat(),recording_time_source=recorded_source,
            first_trial_time=datetime(*[int(v) for v in trial_clock[:6]]).isoformat() if len(trial_clock)>=6 else None,n_saved_trials=len(trials),
            n_main_trials=len(eligible),n_sm3_trials=len(eligible),n_main_attempts=len(main),n_completed_main_attempts=len(completed),
            n_one_target_main=sum(int(t.get("target_num",0))==1 for _,t in completed),
            n_aborted_or_unscored_main=len(main)-len(completed),
            n_unsupported_target_main=sum(int(t.get("target_num",0))!=2 for _,t in completed),
            n_unobserved_two_target_main=sum(int(t.get("target_num",0))==2 and _no_native_gaze(t) for _,t in completed),
            original_trial_indices=[i for i,_ in eligible],main_attempt_indices=[i for i,_ in main],
            main_trial_inventory=attempt_inventory,sm3_eligible=bool(eligible),
            sm3_exclusion_reason="" if eligible else "no completed/scored two-target main trials",calibration_files=epoch_files,
            calibration_epochs=[dict(saved_at_ptb=saved,n_main_trials=sum(i in {j for j,_ in eligible} for i in indices),
                n_main_attempts=len(indices),original_trial_indices=indices,
                sm3_original_trial_indices=[i for i in indices if i in {j for j,_ in eligible}],
                companion_file=calibration_by_time.get(saved)) for saved,indices in sorted(epoch_indices.items())],
            conditions=[dict(background=bg,visibility=vis,n_trials=n) for (bg,vis),n in sorted(cells.items())],
            phase_counts=dict(Counter(str(t.get("runPhase","unknown")) for t in trials)))
        groups.setdefault(signature,[]).append(candidate)
    sessions=[]
    for candidates in groups.values():
        candidates.sort(key=lambda row:(row["discovery_role"]!="experimental",bool(re.search(r"\(\d+\)\.mat$",row["raw_file"])),len(row["raw_file"]),row["raw_file"]))
        canonical=candidates[0]; canonical["duplicates"]=[dict(raw_file=row["raw_file"],raw_sha256=row["raw_sha256"],reason="all trials and scientific globals semantically identical") for row in candidates[1:]]
        sessions.append(canonical)
    sessions.sort(key=lambda row:(row["recording_time"],row["raw_file"]))
    if not sessions:
        requirement = (f"; each report recording requires at least {minimum_completed_main_trials} "
                       "completed and scored main trials" if minimum_completed_main_trials else "")
        raise ValueError(f"No usable main-session MAT recordings for {participant}{requirement}")
    ids=[row["session_id"] for row in sessions]
    for row in sessions:
        if ids.count(row["session_id"])>1:
            row["session_id"]+="_"+row["raw_sha256"][:8];row["recording_id"]=row["session_id"]
    return sessions, inventory


def _walk_json(roots):
    result=[];seen=set()
    for root in roots:
        if not Path(root).is_dir(): continue
        for folder,dirs,files in os.walk(root):
            dirs[:]=[d for d in dirs if d not in SKIP_DIRS]
            for name in files:
                path=Path(folder)/name
                if name.endswith(".json") and path.resolve() not in seen:
                    seen.add(path.resolve());result.append(path)
    return sorted(result,key=str,reverse=True)


class CacheIndex:
    """Validate copied/relocated caches by hashes, never historical path strings."""
    def __init__(self, roots, code_root=ROOT):
        self.files=_walk_json(roots);self.code_root=Path(code_root);self.proofs={};self.hashes={};self.rejections=[]
        self.by_name={}
        for folder in (self.code_root,self.code_root/"human",self.code_root/"helpers",self.code_root/"lqg-main/notebooks"):
            for path in folder.glob("*"):
                if path.is_file():self.by_name.setdefault(path.name,[]).append(path)
        for path in self.files:
            if path.name not in MANIFEST_NAMES:continue
            try:
                for item in _read(path).get("files",[]):
                    relative=item.get("name",item.get("path",""))
                    candidate=(path.parent/Path(relative.replace("\\","/"))).resolve()
                    if path.parent.resolve() in candidate.parents and item.get("sha256"):
                        self.proofs.setdefault(candidate,[]).append(item["sha256"])
            except (ValueError,OSError,TypeError):continue

    def hash(self,path):
        path=Path(path).resolve()
        if path not in self.hashes:self.hashes[path]=sha256(path)
        return self.hashes[path]

    def verify(self,path,expected=None):
        path=Path(path).resolve()
        if not path.is_file():raise ValueError(f"Missing cached artifact: {path.name}")
        proofs=[expected] if expected else self.proofs.get(path,[])
        if not proofs or self.hash(path) not in proofs:
            raise ValueError(f"No matching recorded artifact hash: {path.name}")
        return path

    def code(self,records):
        if isinstance(records,dict):records=[records]
        for item in records:
            candidates=self.by_name.get(Path(item["path"]).name,[])
            if not candidates or not any(self.hash(p)==item["sha256"] for p in candidates):
                raise ValueError(f"Scientific source changed/missing: {Path(item['path']).name}")

    def pick(self,name,validator,label):
        for path in self.files:
            if path.name!=name:continue
            try:
                metadata=_read(path);validator(path,metadata);return path.parent,metadata
            except (ValueError,OSError,KeyError,TypeError,AssertionError) as error:
                self.rejections.append(dict(stage=label,path=str(path),reason=str(error)))
        return None,None


def _module(name):
    path=ROOT/"human"/(name+".py")
    spec=importlib.util.spec_from_file_location("cops_report_"+name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def _current_model():
    fit=_module("fit_human_sm3")
    return dict(base_defaults=_plain(fit.BASE_DEFAULTS),sm3_defaults=_plain(fit.SM3_DEFAULTS),
        source_hashes={name:sha256(ROOT/name) for name in SCIENTIFIC_FILES},
        all_trial_helper_sha256=sha256(ROOT/"human/sm3_full_fit.py"))


def _new_cache(cache,stage,identity):
    path=Path(cache)/stage/_fingerprint(identity)[:20]
    if path.exists() and any(path.iterdir()):
        path=path.with_name(path.name+"_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f"))
    return path


def _stage_manifest(folder,stage,identity):
    files=[]
    for path in sorted(Path(folder).rglob("*")):
        if path.is_file() and path.name!="pipeline_artifact_manifest.json" and not any(p in SKIP_DIRS for p in path.parts):
            files.append(dict(path=str(path.relative_to(folder)),bytes=path.stat().st_size,sha256=sha256(path)))
    _atomic(Path(folder)/"pipeline_artifact_manifest.json",_json(dict(schema="human-pipeline-stage-v1",stage=stage,identity=identity,files=files)))


def _same_options(actual,expected):
    return all(_plain(actual.get(key))==_plain(value) for key,value in expected.items())


def _participant_output_roots(project,participant):
    parent=Path(project)/"output/human";key=_participant_key(participant);result=[]
    if parent.is_dir():
        for candidate in parent.iterdir():
            if not candidate.is_dir():continue
            try:
                if _participant_key(candidate.name)==key:result.append(candidate)
            except ValueError:continue
    return result


def _bool_column(frame,name):
    if name not in frame:raise ValueError(f"Missing convergence evidence: {name}")
    values=frame[name].astype(str).str.strip().str.lower().map({"true":True,"false":False,"1":True,"0":False})
    if values.isna().any():raise ValueError(f"Invalid convergence status: {name}")
    return values.to_numpy(bool)


def validate_fit_convergence(folder):
    """Require recorded selected-fold stopping evidence, without pickle loads."""
    folder=Path(folder);config=_read(folder/"fit_config.json");diagnostic=_read(folder/"fit_diagnostics.json")
    if diagnostic.get("all_inner_optimizers_successful") is not True:
        raise ValueError("Unsuccessful or missing inner-optimizer diagnostics")
    parameters=pd.read_csv(folder/"parameters_by_fold_condition.csv",float_precision="round_trip")
    if not len(parameters) or not np.all(_bool_column(parameters,"optimizer_success")):
        raise ValueError("One or more selected inner optimizers did not succeed")
    if np.any(_bool_column(parameters,"reached_cycle_budget")):
        raise ValueError("Selected SM3 fit reached its outer cycle budget; review and extend the fit explicitly")
    required={"fold","completed_cycles","last_cycle_improvement"}
    if not required.issubset(parameters):raise ValueError("Missing selected-fold convergence columns")
    history=_read(folder/"optimization_history.json")
    if not isinstance(history,list) or not history:raise ValueError("Missing optimization convergence history")
    history=pd.DataFrame(history)
    if not {"fold","cycle","nll_per_obs"}.issubset(history):raise ValueError("Incomplete optimization convergence history")
    expected=set(range(1,int(config["n_folds"])+1))
    if set(parameters.fold)!=expected or set(history.fold)!=expected:raise ValueError("Incomplete fold convergence history")
    summaries=[]
    for fold in sorted(expected):
        rows=history[history.fold==fold].sort_values("cycle")
        cycle=rows.cycle.to_numpy(float);objective=rows.nll_per_obs.to_numpy(float)
        selected=parameters[parameters.fold==fold]
        if len(rows)<2 or not np.array_equal(cycle,np.arange(1,len(rows)+1)) or not np.all(np.isfinite(objective)):
            raise ValueError(f"Missing/nonfinite/discontinuous convergence history in fold {fold}")
        if not np.all(selected.completed_cycles.to_numpy(float)==cycle[-1]) or cycle[-1]>=int(config["block_cycles"]):
            raise ValueError(f"Selected fold {fold} history does not demonstrate an early stop")
        improvement=float(objective[-2]-objective[-1])
        tolerance=float(config["block_tol"])*max(1.,abs(float(objective[-2])))
        if not 0<=improvement<=tolerance:
            raise ValueError(f"Selected fold {fold} did not meet the recorded outer stopping tolerance")
        if not np.allclose(selected.last_cycle_improvement.to_numpy(float),improvement,rtol=1e-7,atol=1e-12):
            raise ValueError(f"Selected fold {fold} convergence summary/history disagree")
        summaries.append(dict(fold=fold,completed_cycles=int(cycle[-1]),last_improvement=improvement,stopping_tolerance=tolerance))
    return dict(selected_folds_converged=True,folds=summaries,
        scope="Recorded selected start in each held-out fold; all-start stability is reported separately.")


def validate_all_trial_fit(folder,cv_folder=None):
    """Validate the separately sealed all-trial estimate without loading pickle."""
    folder=Path(folder);cv_folder=Path(cv_folder) if cv_folder is not None else folder.parent
    config=_read(folder/"fit_config.json");cv=_read(cv_folder/"fit_config.json")
    if config.get("schema")!="human-direct-sm3-all-trials-v1" or config.get("fit_role")!="all_trials" or config.get("held_out") is not False:
        raise ValueError("Final estimate must have an explicit all-trials, in-sample role")
    if config.get("parent_cv_fit_config_sha256")!=sha256(cv_folder/"fit_config.json"):
        raise ValueError("Final estimate is bound to a different CV configuration")
    for name in ("input_export_sha256","raw_source_sha256","base_defaults","sm3_defaults","seed","n_trials","starts","maxiter","block_cycles","block_tol"):
        if config.get(name)!=cv.get(name):raise ValueError(f"All-trial/CV setting differs: {name}")
    expected={key.replace("\\","/"):value for key,value in cv["source_hashes"].items()}
    expected["human/sm3_full_fit.py"]=sha256(ROOT/"human/sm3_full_fit.py")
    if {key.replace("\\","/"):value for key,value in config["source_hashes"].items()}!=expected:
        raise ValueError("Final estimate scientific helper/source hashes differ")
    manifest=_read(folder/"completion_manifest.json")
    required={"fit_config.json","sm3_model.joblib","parameters_by_condition.csv","fit_diagnostics.json","optimization_history.json"}
    if not required.issubset(manifest.get("files",{})):raise ValueError("Incomplete all-trial completion manifest")
    for name,digest in manifest["files"].items():
        path=(folder/Path(name.replace("\\","/"))).resolve()
        if folder.resolve() not in path.parents or sha256(path)!=digest:
            raise ValueError(f"Final estimate artifact hash differs: {name}")
    diagnostic=_read(folder/"fit_diagnostics.json")
    if diagnostic.get("heldOut") is not False or diagnostic.get("nTrials")!=config["n_trials"]:
        raise ValueError("Final estimate held-out/trial-count metadata differs")
    if diagnostic.get("all_inner_optimizers_successful") is not True or diagnostic.get("all_starts_converged") is not True:
        raise ValueError("All final-fit starts must have successful inner optimizers and outer convergence")
    starts=diagnostic.get("starts",[])
    if len(starts)!=len(config["starts"]) or {row.get("start") for row in starts}!=set(range(1,len(starts)+1)):
        raise ValueError("Final estimate is missing optimizer-start convergence evidence")
    for row in starts:
        status=row.get("convergence",{})
        if status.get("converged") is not True or status.get("optimizer_success") is not True or status.get("reached_cycle_budget") is not False:
            raise ValueError("An all-trial start is unconverged or reached its cycle budget")
    starts=sorted(starts,key=lambda row:row["start"])
    objectives=np.asarray([row["training_objective"] for row in starts],float)
    if not np.all(np.isfinite(objectives)) or not np.array_equal(objectives,np.asarray(diagnostic.get("training_objectives",[]),float)):
        raise ValueError("Final estimate start objectives are missing or inconsistent")
    selected=int(diagnostic["selected_start"])
    if selected!=int(np.argmin(objectives))+1 or diagnostic["convergence"]!=starts[selected-1]["convergence"]:
        raise ValueError("Final estimate must select a converged start using training likelihood only")
    parameters=pd.read_csv(folder/"parameters_by_condition.csv",float_precision="round_trip")
    if not len(parameters) or not np.all(_bool_column(parameters,"optimizer_success")):
        raise ValueError("Final estimate parameter optimizers did not succeed")
    if "fold" in parameters or any(name.startswith(("test_","cv_")) for name in parameters):
        raise ValueError("All-trial parameters must not masquerade as held-out estimates")
    history=_read(folder/"optimization_history.json")
    if not isinstance(history,list) or not history:raise ValueError("Missing final estimate convergence history")
    history=pd.DataFrame(history)
    if not {"cycle","nll_per_obs"}.issubset(history):raise ValueError("Incomplete final estimate convergence history")
    count=len(history);cycles=history.cycle.to_numpy(float);values=history.nll_per_obs.to_numpy(float)
    status=diagnostic["convergence"]
    if (not np.array_equal(cycles,np.arange(1,count+1)) or not np.all(np.isfinite(values))
            or status.get("completed_cycles")!=count or count>=int(config["block_cycles"])):
        raise ValueError("Final estimate history does not demonstrate a finite early stop")
    if count>=2:
        improvement=float(values[-2]-values[-1]);threshold=float(config["block_tol"])*max(1.,abs(float(values[-2])))
        if (not 0<=improvement<=threshold or not np.isclose(improvement,status["last_cycle_improvement"],rtol=1e-7,atol=1e-12)
                or not np.isclose(threshold,status["stopping_threshold"],rtol=1e-7,atol=1e-12)):
            raise ValueError("Final estimate convergence summary/history disagree")
    return dict(all_trial_fit_converged=True,n_trials=int(config["n_trials"]),n_starts=len(starts),
        selected_start=selected,completed_cycles=count,held_out=False)


def _equal_values(left,right):
    left,right=np.asarray(left),np.asarray(right)
    if left.shape!=right.shape:return False
    if left.dtype.kind in "OUS" or right.dtype.kind in "OUS":return np.array_equal(left,right)
    return np.array_equal(left,right,equal_nan=True)


def validate_pooled_inputs(sessions,input_file):
    """Independent row concatenation check; never modifies frozen exports."""
    if len(sessions)<2:return dict(required=False)
    paths=[Path(s["input_dir"])/"session_model_inputs.mat" for s in sessions]
    if not all(p.is_file() for p in [*paths,Path(input_file)]):return dict(required=True,status="pending export")
    source=[loadmat(p,simplify_cells=True) for p in paths]
    pooled=loadmat(input_file,simplify_cells=True)
    checks={}
    for name in ("x1","x2","gaze","mask","targetPresent","step","tRelSec","canonical1SavedTargetId"):
        expected=np.concatenate([np.atleast_1d(s[name]) for s in source],axis=0)
        checks[name]=_equal_values(np.atleast_1d(pooled[name]),expected)
    for name in source[0]["trialMeta"]:
        expected=np.concatenate([np.atleast_1d(s["trialMeta"][name]) for s in source],axis=0)
        if name=="trialIdx":expected=np.arange(1,len(expected)+1)
        checks["trialMeta."+name]=_equal_values(np.atleast_1d(pooled["trialMeta"][name]),expected)
    if not all(checks.values()):
        raise ValueError("Pooled model input differs from session rows: "+", ".join(k for k,v in checks.items() if not v))
    return dict(required=True,status="exact",checks=checks,input_sha256=sha256(input_file),
        source_input_sha256=[sha256(p) for p in paths])


def prepare_plan(participant,project_root=None,output_dir=None,cache_dir=None,*,mirror_dir=None,analysis_date=None,
                 session_files=None,session_date=None,pool_sessions=True,seed=SEED,n_folds=5,
                 allow_sparse_heldout=True,cycles=128,maxiter=160,starts=3,jobs=3):
    project=_project_root(project_root,participant)
    participant=str(participant)
    _participant_key(participant)
    output=Path(output_dir or os.environ.get("COPS_REPORT_OUTPUT_DIR",project/"output/human/reports")).expanduser().resolve()
    cache=Path(cache_dir or os.environ.get("COPS_REPORT_CACHE_DIR",output/participant/"_scientific_cache")).expanduser().resolve()
    mirror=None if mirror_dir is False else Path(mirror_dir or os.environ.get("COPS_REPORT_MIRROR_DIR") or
        Path.home()/"Documents/cops-results/human/reports").expanduser().resolve()
    raw_root=(project/"data").resolve()
    if (output==raw_root or raw_root in output.parents or cache==raw_root or raw_root in cache.parents
            or (mirror is not None and (mirror==raw_root or raw_root in mirror.parents))):
        raise ValueError("Report and cache directories must be outside raw data")
    sessions,inventory=discover_sessions(
        participant,project,session_files,minimum_completed_main_trials=MIN_COMPLETED_MAIN_TRIALS)
    days=sorted({s["recording_date"] for s in sessions})
    multiple_days=len(days)>1
    if session_date is not None:
        session_date=str(session_date)
        sessions=[s for s in sessions if s["recording_date"]==session_date]
        if not sessions:raise ValueError(f"No recordings on requested session_date={session_date}")
    elif multiple_days:
        reports={day:prepare_plan(participant,project,output,cache,mirror_dir=mirror if mirror is not None else False,analysis_date=analysis_date,
            session_files=session_files,session_date=day,pool_sessions=pool_sessions,seed=seed,n_folds=n_folds,
            allow_sparse_heldout=allow_sparse_heldout,cycles=cycles,maxiter=maxiter,starts=starts,jobs=jobs) for day in days}
        return dict(schema="cops-standard-human-multiday-report-plan-v1",participant=participant,
            n_sessions=len(days),n_recordings=sum(p["n_recordings"] for p in reports.values()),
            project_root=str(project),output_dir=str(output),mirror_dir=str(mirror) if mirror is not None else None,day_reports=reports,
            grouping_policy="Same participant and recording date form one session; different days are never pooled.")
    selected_day=sessions[0]["recording_date"]
    recordings=sessions
    sessions=[s for s in recordings if s["sm3_eligible"]]
    if not sessions:raise ValueError("No completed/scored two-target main trials are available for SM3 on this participant/date")
    selection_summary=dict(main_attempts=sum(s["n_main_attempts"] for s in recordings),
        completed_main_attempts=sum(s["n_completed_main_attempts"] for s in recordings),
        sm3_eligible_trials=sum(s["n_main_trials"] for s in recordings),
        one_target_main=sum(s["n_one_target_main"] for s in recordings),
        aborted_or_unscored_main=sum(s["n_aborted_or_unscored_main"] for s in recordings),
        unsupported_target_main=sum(s["n_unsupported_target_main"] for s in recordings))
    selection_summary["unobserved_two_target_main"]=sum(s.get("n_unobserved_two_target_main",0) for s in recordings)
    if len(sessions)>1 and not pool_sessions:
        raise ValueError("One report fits all selected compatible sessions jointly; use explicit session_files to select one session")
    roots=[*_participant_output_roots(project,participant),cache,output/participant]
    index=CacheIndex(roots)
    model=_current_model()
    settings=dict(model_preprocessing=MODEL_PREPROCESSING,ccg=CCG_OPTIONS,seed=int(seed),
        requested_folds=int(n_folds),cycles=int(cycles),maxiter=int(maxiter),starts=int(starts),jobs=int(jobs),
        all_trial_fit=True,allow_sparse_heldout=bool(allow_sparse_heldout),
        pooling="compatible recordings within one participant-date session; original independent trial boundaries",
        model_sources=model["source_hashes"],all_trial_helper_sha256=model["all_trial_helper_sha256"],
        base_defaults=model["base_defaults"],sm3_defaults=model["sm3_defaults"])
    steps=[]
    def choose(stage,identity,existing,folder,**extra):
        target=existing or _new_cache(cache,stage,identity)
        steps.append(dict(stage=stage,action="reuse" if existing else "compute",directory=str(target),identity=identity,**extra))
        return target
    for session in sessions:
        raw_hash=session["raw_sha256"]
        def qc_check(path,j):
            if j.get("rawSourceSha256")!=raw_hash:raise ValueError("Different recording")
            provenance=_read(path.parent/"provenance.json")
            index.code([r for r in provenance["files"] if r.get("role")=="analysis_code"])
            for name in ("session_qc.json","provenance.json","trials.csv","condition_groups.csv","representative_gaze.csv","validation.csv","calibration_validation.csv"):
                index.verify(path.parent/name)
        found,_=index.pick("session_qc.json",qc_check,"qc")
        qc=choose("qc",dict(raw_sha256=raw_hash,code=sha256(ROOT/"human/export_human_session_qc.m")),found,None,
            raw_file=session["raw_file"],calibration_files=session["calibration_files"])
        session["qc_dir"]=str(qc)
        def timing_check(path,j):
            if j["provenance"]["rawSha256"]!=raw_hash:raise ValueError("Different recording")
            if j["provenance"]["codeSha256"]!=sha256(ROOT/"human/build_human_timing_report.py"):raise ValueError("Timing source changed")
            for name in ("timing_summary.json","timing_by_trial.csv","flip_intervals.csv","target_first_onsets.csv"):
                index.verify(path.parent/name)
        found,_=index.pick("timing_summary.json",timing_check,"timing")
        timing=choose("timing",dict(raw_sha256=raw_hash,code=sha256(ROOT/"human/build_human_timing_report.py")),found,None,raw_file=session["raw_file"])
        session["timing_dir"]=str(timing)
        def input_check(path,j):
            if j["rawSourceSha256"]!=raw_hash:raise ValueError("Different source")
            if not _same_options(j["preprocessing"],MODEL_PREPROCESSING):raise ValueError("Model preparation differs")
            index.code(j["code"]);index.verify(path.parent/"session_model_inputs.mat",j["inputExportSha256"])
            index.verify(path)
        found,input_metadata=index.pick("session_model_inputs_metadata.json",input_check,"session_input")
        inp=choose("session_input",dict(raw_sha256=raw_hash,options=MODEL_PREPROCESSING,
            code=sha256(ROOT/"human/export_human_sm3_inputs.m")),found,None,raw_file=session["raw_file"])
        session["input_dir"]=str(inp)
    raw_hashes=[row["raw_sha256"] for row in sessions]
    if len(sessions)>1:
        def pool_check(path,j):
            if [row["sha256"] for row in j["sources"]]!=raw_hashes:raise ValueError("Different ordered recording set")
            index.code(j["code"])
            index.verify(path.parent/"pooled_session.mat",j["pooledSessionSha256"])
            index.verify(path.parent/"pooled_trial_mapping.csv",j["trialMappingSha256"])
            index.verify(path)
        found,pool_metadata=index.pick("pooling_manifest.json",pool_check,"pool")
        pooled=choose("pool",dict(raw_sha256=raw_hashes,code=sha256(ROOT/"human/pool_human_sessions.m")),found,None,
            raw_files=[row["raw_file"] for row in sessions],session_labels=[row["session_id"] for row in sessions])
        source=pooled/"pooled_session.mat";mapping=pooled/"pooled_trial_mapping.csv"
        source_hash=pool_metadata["pooledSessionSha256"] if pool_metadata else "pending:"+_fingerprint(raw_hashes)
        def pooled_input_check(path,j):
            if j["rawSourceSha256"]!=source_hash:raise ValueError("Different pooled source")
            if not _same_options(j["preprocessing"],MODEL_PREPROCESSING):raise ValueError("Model preparation differs")
            index.code(j["code"]);index.verify(path.parent/"session_model_inputs.mat",j["inputExportSha256"]);index.verify(path)
        found,input_metadata=index.pick("session_model_inputs_metadata.json",pooled_input_check,"model_input")
        inp=choose("model_input",dict(source_identity=source_hash,options=MODEL_PREPROCESSING,
            code=sha256(ROOT/"human/export_human_sm3_inputs.m")),found,None,raw_file=str(source))
    else:
        source=Path(sessions[0]["raw_file"]);source_hash=raw_hashes[0];mapping=None
        inp=Path(sessions[0]["input_dir"])
        input_metadata=_read(inp/"session_model_inputs_metadata.json") if (inp/"session_model_inputs_metadata.json").is_file() else None
    input_file=inp/"session_model_inputs.mat"
    input_hash=input_metadata["inputExportSha256"] if input_metadata else "pending:"+_fingerprint(dict(raw=raw_hashes,opts=MODEL_PREPROCESSING))
    conditions=Counter()
    for session in sessions:
        conditions.update({(r["background"],r["visibility"]):r["n_trials"] for r in session["conditions"]})
    if isinstance(n_folds,bool) or int(n_folds)!=n_folds or n_folds<2:
        raise ValueError("Requested n_folds must be an integer of at least two")
    fold_count=int(n_folds)
    if sum(conditions.values())<fold_count:
        raise ValueError(f"Requested {fold_count} folds require at least {fold_count} eligible trials; choose n_folds explicitly")
    if min(conditions.values())<2:
        raise ValueError("Every condition needs at least two eligible trials so all training folds retain that condition")
    if not allow_sparse_heldout and min(conditions.values())<fold_count:
        raise ValueError(f"A condition has fewer than the requested {fold_count} trials; allow sparse held-out cells explicitly or choose n_folds")
    session_cells=[{(r["background"],r["visibility"]):r["n_trials"] for r in s["conditions"]} for s in sessions]
    session_balanced=(len(sessions)>1 and min(conditions.values())>=fold_count
        and all(cell.get(key,0)>=2 for cell in session_cells for key in conditions))
    settings.update(n_folds=fold_count,fold_policy="recording_condition_balanced" if session_balanced else "condition_balanced",
        fold_policy_note="Balance each recording/condition and pooled condition; historical sessionLabel fields identify physical recordings" if session_balanced else "Condition-stratified whole trials; a recording/condition cell has fewer than two trials or only one recording is selected")
    expected_trials=sum(row["n_main_trials"] for row in sessions)
    def fit_check(path,j):
        if j.get("schema")!="human-direct-sm3-cv-v1":raise ValueError("Not a CV fit configuration")
        if j["input_export_sha256"]!=input_hash or j["raw_source_sha256"]!=source_hash:raise ValueError("Different fitted inputs/source")
        if {key.replace("\\","/"):value for key,value in j["source_hashes"].items()}!=model["source_hashes"]:
            raise ValueError("Model scientific code changed")
        if j["base_defaults"]!=model["base_defaults"] or j["sm3_defaults"]!=model["sm3_defaults"]:raise ValueError("Model parameter settings changed")
        if j["n_folds"]!=fold_count or j["seed"]!=seed or j["n_trials"]!=expected_trials:raise ValueError("CV design differs")
        if j["maxiter"]<maxiter or j["block_cycles"]<cycles or len(j["starts"])<starts:raise ValueError("Cached optimizer budget below requested configuration")
        for name in CV_REQUIRED_ARTIFACTS:
            index.verify(path.parent/name)
        validate_fit_convergence(path.parent)
        index.verify(path.parent/"folds.csv",j["folds_sha256"])
        folds=pd.read_csv(path.parent/"folds.csv",float_precision="round_trip")
        if folds.trial_no.duplicated().any() or len(folds)!=expected_trials:raise ValueError("Invalid whole-trial folds")
        if input_metadata and set(folds.trial_no)!=set(input_metadata["originalTrialIndices"]):
            raise ValueError("Cached fold trial set differs")
        for _,group in folds.groupby(["backgroundNoiseLvl","targetVisibility"]):
            counts=group.fold.value_counts().reindex(range(1,fold_count+1),fill_value=0).to_numpy()
            if (np.ptp(counts)>1 or np.min(len(group)-counts)<1
                    or (not allow_sparse_heldout and np.min(counts)<1)):
                raise ValueError("Cached condition folds differ or omit a training condition")
        if session_balanced and mapping is not None:
            m=pd.read_csv(mapping,float_precision="round_trip",dtype={"sessionLabel":str})
            joined=m.merge(folds,left_on="globalTrialIndex",right_on="trial_no",validate="one_to_one")
            for _,group in joined.groupby(["sessionLabel","background","visibility"]):
                counts=group.fold.value_counts().reindex(range(1,fold_count+1),fill_value=0).to_numpy()
                if np.ptp(counts)>1 or np.min(len(group)-counts)<1:raise ValueError("Cached session-stratified folds differ")
    found,fit_metadata=index.pick("fit_config.json",fit_check,"fit")
    full_fit_action="reuse"
    full_fit_error=None
    if found:
        try:
            validate_all_trial_fit(found/"all_trials",found)
        except (OSError,KeyError,TypeError,ValueError) as error:
            full_fit_action="complete_all_trial" if not (found/"all_trials/completion_manifest.json").exists() else "blocked_final_fit"
            full_fit_error=str(error)
    fit=choose("fit",dict(input_sha256=input_hash,source_sha256=source_hash,model=model,seed=seed,n_folds=fold_count,
        cycles=cycles,maxiter=maxiter,starts=starts,fold_policy=settings["fold_policy"]),found,None,
        input_file=str(input_file),source_file=str(source),mapping_file=str(mapping) if mapping else None,
        expected_trials=expected_trials,expected_conditions=len(conditions),n_folds=fold_count,seed=seed,
        cycles=cycles,maxiter=maxiter,starts=starts,jobs=jobs,session_balanced=session_balanced,all_trial_fit=True)
    if found and full_fit_action!="reuse":
        step=steps[-1];step["action"]=full_fit_action;step["all_trial_validation_note"]=full_fit_error
        if full_fit_action=="complete_all_trial":
            step.update(cycles=int(fit_metadata["block_cycles"]),maxiter=int(fit_metadata["maxiter"]),
                starts=len(fit_metadata["starts"]),seed=int(fit_metadata["seed"]),n_folds=int(fit_metadata["n_folds"]))
        else:
            step["blocked_reason"]="Existing completed all-trial fit failed integrity/convergence validation; preserved without overwrite: "+full_fit_error
    sidecar=fit/"heldout_predictions.mat"
    sidecar_hash=index.hash(sidecar) if found else "pending:"+_fingerprint(steps[-1]["identity"])
    def ccg_check(path,j):
        hashes={Path(row["path"]).name:row["sha256"] for row in j["sources"]}
        if hashes.get("heldout_predictions.mat")!=sidecar_hash or hashes.get("session_model_inputs.mat")!=input_hash:raise ValueError("Different model predictions")
        if not _same_options(j["baseCCGOptions"],CCG_OPTIONS):raise ValueError("CCG scientific settings changed")
        index.code([r for r in j["sources"] if Path(r["path"]).suffix==".m"])
        for name in ("sm3_ccg_summary.json","ccg_curves.csv","ccg_trials.csv","state_occupancy.csv","state_runs.csv","representative_states.csv","condition_groups.csv"):
            index.verify(path.parent/name)
    found,_=index.pick("sm3_ccg_summary.json",ccg_check,"ccg")
    ccg=choose("ccg",dict(sidecar_sha256=sidecar_hash,options=CCG_OPTIONS,
        code=sha256(ROOT/"human/export_human_sm3_ccg.m")),found,None,source_file=str(source),prediction_file=str(sidecar),
        input_file=str(input_file))
    def figure_check(path,j):
        sources={Path(row["path"]).name:row["sha256"] for row in j["sources"]}
        if sources.get("build_human_sm3_plots.py")!=sha256(ROOT/"human/build_human_sm3_plots.py"):raise ValueError("Figure layout code changed")
        if not (ccg/"ccg_curves.csv").is_file() or sources.get("ccg_curves.csv")!=index.hash(ccg/"ccg_curves.csv"):raise ValueError("Different CCG data")
        for item in j["outputs"]:index.verify(path.parent/item["path"],item["sha256"])
    found,_=index.pick("sm3_plot_provenance.json",figure_check,"figures")
    figures=choose("figures",dict(ccg_identity=steps[-1]["identity"],code=sha256(ROOT/"human/build_human_sm3_plots.py"),seed=seed),found,None,ccg_dir=str(ccg),fit_dir=str(fit))
    behavior_names=["human/export_human_behavior.m","human/compute_human_behavior_trial.m",
        "helpers/reconstructEyePx.m","helpers/mapTargetsByStep.m","helpers/computeStepIndices.m",
        "helpers/detectTrackingSaccadesCoPs.m","helpers/computeTrackedBiasMetricsCoPs.m",
        "helpers/getGaussianCenterPx.m","helpers/px2deg.m"]
    behavior_sources={name:sha256(ROOT/name) for name in behavior_names if (ROOT/name).is_file()}
    behavior_identity=dict(source_sha256=source_hash,input_sha256=input_hash,sidecar_sha256=sidecar_hash,code=behavior_sources)
    def behavior_check(path,j):
        if not j.get("heldOut") or j.get("estimate")!="filtered":raise ValueError("Behavior state definition differs")
        if j.get("predictionSha256")!=sidecar_hash or j.get("inputSha256")!=input_hash:
            raise ValueError("Behavior predictions/inputs differ")
        _validate_behavior_source(j,source_hash)
        if j.get("fitConfigSha256")!=index.hash(fit/"fit_config.json"):
            raise ValueError("Behavior fit configuration differs")
        index.code(j["code"])
        if {Path(r["path"]).name for r in j["code"]}!={Path(name).name for name in behavior_names}:
            raise ValueError("Behavior source dependency list differs")
        outputs={Path(r["path"]).name:r["sha256"] for r in j["outputs"]}
        for name in ("behavior_trial_metrics.csv","behavior_step_metrics.csv","behavior_saccades.csv"):
            index.verify(path.parent/name,outputs[name])
    found,_=index.pick("behavior_metadata.json",behavior_check,"behavior")
    behavior=choose("behavior",behavior_identity,found,None,source_file=str(source),prediction_file=str(sidecar))
    bundle=dict(schema="cops-standard-human-report-plan-v1",participant=participant,
        analysis_date=str(analysis_date or os.environ.get("COPS_REPORT_ANALYSIS_DATE") or date.today().isoformat()),project_root=str(project),output_dir=str(output),cache_dir=str(cache),mirror_dir=str(mirror) if mirror is not None else None,
        sessions=sessions,recordings=recordings,n_sessions=1,n_recordings=len(recordings),n_contributing_recordings=len(sessions),
        session_date=selected_day,selection_summary=selection_summary,
        minimum_completed_main_trials_per_recording=MIN_COMPLETED_MAIN_TRIALS,
        main_selection_policy=f"Each recording must contain at least {MIN_COMPLETED_MAIN_TRIALS} completed and scored main trials. QC inventories all main attempts in included recordings; SM3/CCG pool only completed, scored, two-target main trials with a usable native gaze stream. One-target and aborted/unscored attempts remain QC-only.",
        day_groups=[dict(session_date=selected_day,n_recordings=len(recordings),n_contributing_recordings=len(sessions),n_main_trials=expected_trials,
            recording_ids=[s["recording_id"] for s in recordings],contributing_recording_ids=[s["recording_id"] for s in sessions])],
        grouping_policy="Same participant and same recording date are one session with independent recording/trial sequences; no transitions cross boundaries.",
        excluded_files=inventory,scientific_settings=settings,
        sm3=dict(root=str(fit.parent),source_file=str(source),input_file=str(input_file),fit_dir=str(fit),ccg_dir=str(ccg),
            figures_dir=str(figures),mapping_file=str(mapping) if mapping else None,all_trial_fit_dir=str(fit/"all_trials")),
        behavior=dict(directory=str(behavior),metadata_file=str(behavior/"behavior_metadata.json")),
        steps=steps,cache_rejections=index.rejections,
        raw_policy="Read-only originals; no participant free text copied; original trial/calibration boundaries preserved.")
    bundle["pooled_input_parity"]=validate_pooled_inputs(sessions,input_file)
    layout={str(p.relative_to(ROOT)):sha256(p) for p in sorted((ROOT/"human").glob("*.py"))}
    notebook=ROOT/"human/generate_report.ipynb"
    notebook_hash=sha256(notebook)
    active_matlab={str(path.relative_to(ROOT)):sha256(path) for folder in (ROOT,ROOT/"helpers",ROOT/"human")
        for path in sorted(folder.glob("*.m"))}
    fingerprint=_fingerprint(dict(raw=[s["raw_sha256"] for s in recordings],science=settings,behavior_code=behavior_sources,
        active_matlab=active_matlab,layout=layout,notebook_sha256=notebook_hash,analysis_date=bundle["analysis_date"]))
    version=fingerprint[:20]
    bundle["report_fingerprint"]=fingerprint
    bundle["notebook_source_sha256"]=notebook_hash
    bundle["report_version"]=version
    bundle["report_version_dir"]=str(output/participant/version)
    bundle["stable_pdf"]=str(output/(participant+("_"+selected_day if multiple_days else "")+"_report.pdf"))
    bundle["mirror_pdf"]=str(mirror/Path(bundle["stable_pdf"]).name) if mirror is not None else None
    bundle["mirror_version_dir"]=str(mirror/participant/version) if mirror is not None else None
    bundle["notebook_published_path"]=str(output/"generate_report.ipynb")
    bundle["mirror_notebook"]=str(mirror/"generate_report.ipynb") if mirror is not None else None
    if mirror is not None:
        original=Path(bundle["report_version_dir"]);destination=Path(bundle["mirror_version_dir"])
        if original!=destination and (original in destination.parents or destination in original.parents):
            raise ValueError("Primary and mirror version directories must not contain each other")
    bundle["render_action"]="render"
    original=Path(bundle["report_version_dir"])
    if original.exists():
        try:
            validate_report_version(original,bundle);bundle["render_action"]="reuse_verified"
        except RuntimeError as error:
            bundle["render_action"]="blocked_invalid_existing";bundle["render_error"]=str(error)
    bundle["mirror_action"]="disabled" if mirror is None else "copy_verified_version"
    if mirror is not None and Path(bundle["mirror_version_dir"]).exists():
        try:
            validate_report_version(bundle["mirror_version_dir"],bundle);bundle["mirror_action"]="reuse_verified"
            if not original.exists():bundle["render_action"]="restore_from_mirror"
        except RuntimeError as error:
            bundle["mirror_action"]="blocked_invalid_existing";bundle["mirror_error"]=str(error)
    return bundle


def _python(executable=None):
    if executable:return str(executable)
    if os.environ.get("COPS_LOCAL_PYTHON"):return os.environ["COPS_LOCAL_PYTHON"]
    for candidate in (ROOT/"lqg-main/.venv/Scripts/python.exe",ROOT/"lqg-main/.venv/bin/python"):
        if candidate.is_file():return str(candidate)
    return sys.executable


def _pdf_python(executable=None,numerical_python=None):
    explicit=executable or os.environ.get("COPS_PDF_PYTHON")
    bundled=Path.home()/".cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe"
    candidates=[explicit] if explicit else [numerical_python,sys.executable,str(bundled)]
    for candidate in dict.fromkeys(c for c in candidates if c):
        try:
            result=subprocess.run([str(candidate),"-c","import reportlab; import PIL"],
                stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=False)
            if result.returncode==0:return str(candidate)
        except OSError:continue
    raise RuntimeError("No Python with reportlab and Pillow found. Install them or pass pdf_python=... / COPS_PDF_PYTHON.")


def _matlab(executable=None):
    if executable:return str(executable)
    found=shutil.which("matlab")
    if found:return found
    candidates=sorted((Path(os.environ.get("ProgramFiles","C:/Program Files"))/"MATLAB").glob("R*/bin/matlab.exe"),reverse=True)
    if candidates:return str(candidates[0])
    raise RuntimeError("MATLAB is required for missing export stages; pass matlab_executable=...")


def _matlab_quote(value):
    text=str(value)
    if "\n" in text or "\r" in text:raise ValueError("Newlines are not allowed in MATLAB paths")
    return "'"+text.replace("'","''")+"'"


def _run(command,log):
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open("ab") as stream:
        stream.write((json.dumps([str(p) for p in command])+"\n").encode());stream.flush()
        result=subprocess.run([str(p) for p in command],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=False)
    if result.returncode:raise RuntimeError(f"Report stage failed ({result.returncode}); see {log}")


def _finalize_report_manifest(version):
    version=Path(version);manifest_path=version/"report_manifest.json"
    manifest=_read(manifest_path) if manifest_path.is_file() else dict(schema="cops-standard-human-report-artifacts-v1")
    manifest["files"]=[dict(path=str(path.relative_to(version)),bytes=path.stat().st_size,sha256=sha256(path))
        for path in sorted(version.rglob("*")) if path.is_file() and path!=manifest_path]
    manifest["finalized_by"]="human.report_pipeline after renderer log and pipeline provenance were closed"
    _atomic(manifest_path,_json(manifest))


def validate_report_version(version,plan):
    """Verify the entire immutable rendered version before reuse or copying."""
    version=Path(version).resolve()
    try:
        manifest_path=version/"report_manifest.json"
        manifest=_read(manifest_path)
        expected={}
        for item in manifest["files"]:
            relative=Path(item.get("path",item.get("name","")).replace("\\","/"))
            target=(version/relative).resolve()
            if not str(relative) or version not in target.parents or target==manifest_path.resolve():
                raise ValueError("Artifact manifest contains an invalid path")
            if target in expected:raise ValueError("Artifact manifest contains duplicate paths")
            if not target.is_file() or target.is_symlink():raise ValueError(f"Missing/linked report artifact: {relative}")
            if target.stat().st_size!=int(item["bytes"]) or sha256(target)!=item["sha256"]:
                raise ValueError(f"Report artifact hash/size mismatch: {relative}")
            expected[target]=item["sha256"]
        actual={p.resolve() for p in version.rglob("*") if p.is_file() and p.resolve()!=manifest_path.resolve()}
        if actual!=set(expected):raise ValueError("Report manifest does not cover every version artifact")
        stored=_read(version/"pipeline_plan.json")
        if stored.get("report_fingerprint")!=plan["report_fingerprint"] or stored.get("report_version")!=plan["report_version"]:
            raise ValueError("Rendered source/data/config fingerprint differs")
        if stored.get("participant")!=plan["participant"] or stored.get("session_date")!=plan["session_date"]:
            raise ValueError("Rendered participant/day differs")
        notebook=version/"generate_report.ipynb"
        if sha256(notebook)!=plan["notebook_source_sha256"]:
            raise ValueError("Rendered notebook snapshot differs from current notebook identity")
        generated=version/(plan["participant"]+"_report.pdf")
        provenance=_read(version/"pipeline_provenance.json")
        if provenance["report_sha256"]!=sha256(generated) or provenance["plan_sha256"]!=sha256(version/"pipeline_plan.json"):
            raise ValueError("Rendered PDF/plan provenance differs")
        return generated
    except (OSError,KeyError,ValueError,TypeError) as error:
        raise RuntimeError(f"Existing report version is invalid; preserved without changes: {version}. {error}") from error


def _publish_file(source,target):
    source,target=Path(source),Path(target)
    expected=sha256(source)
    if not target.is_file() or sha256(target)!=expected:
        _atomic(target,source.read_bytes())
    if sha256(target)!=expected:raise RuntimeError(f"Published file hash mismatch: {target}")


def _mirror_version(source,destination,plan):
    source,destination=Path(source).resolve(),Path(destination).resolve()
    if source==destination:return
    if source in destination.parents or destination in source.parents:
        raise ValueError("Primary and mirror version directories must not contain each other")
    validate_report_version(source,plan)
    if destination.exists():
        validate_report_version(destination,plan)
        if sha256(source/"report_manifest.json")!=sha256(destination/"report_manifest.json"):
            raise RuntimeError(f"Mirror version differs; preserved without changes: {destination}")
        return
    destination.parent.mkdir(parents=True,exist_ok=True)
    pending=Path(tempfile.mkdtemp(prefix="."+destination.name+".pending-",dir=destination.parent))
    try:
        shutil.copytree(source,pending,dirs_exist_ok=True,copy_function=shutil.copy2)
        validate_report_version(pending,plan)
        if sha256(source/"report_manifest.json")!=sha256(pending/"report_manifest.json"):
            raise RuntimeError("Mirror manifest differs after copying")
        # Same-filesystem rename publishes only a fully verified tree. Never
        # delete or replace an existing immutable mirror version.
        _permission_retry(lambda:pending.rename(destination))
    except Exception as error:
        raise RuntimeError(f"Mirror publication failed; existing versions preserved, staging retained at {pending}: {error}") from error
    validate_report_version(destination,plan)


def _publish_report(plan,generated):
    version=Path(plan["report_version_dir"])
    if plan.get("mirror_version_dir"):
        _mirror_version(version,plan["mirror_version_dir"],plan)
    stable=Path(plan["stable_pdf"])
    _publish_file(generated,stable)
    if plan.get("mirror_pdf"):_publish_file(generated,plan["mirror_pdf"])
    _publish_file(version/"generate_report.ipynb",plan["notebook_published_path"])
    if plan.get("mirror_notebook"):_publish_file(version/"generate_report.ipynb",plan["mirror_notebook"])
    return stable


def _execute(plan,python_executable,matlab_executable):
    python=_python(python_executable);cache=Path(plan["cache_dir"])
    for number,step in enumerate(plan["steps"],1):
        if step["action"]=="reuse":continue
        if step.get("blocked_reason"):raise RuntimeError(step["blocked_reason"])
        folder=Path(step["directory"]);folder.mkdir(parents=True,exist_ok=True)
        stage=step["stage"];log=cache/"logs"/f"{number:02d}_{stage}.log"
        statement=None
        if stage=="qc":
            calibrations="{"+",".join(_matlab_quote(p) for p in step["calibration_files"])+"}"
            statement=f"export_human_session_qc({_matlab_quote(step['raw_file'])},{_matlab_quote(folder)},{calibrations});"
        elif stage=="pool":
            files="{"+",".join(_matlab_quote(p) for p in step["raw_files"])+"}"
            labels="{"+",".join(_matlab_quote(p) for p in step["session_labels"])+"}"
            statement=f"pool_human_sessions({files},{_matlab_quote(folder)},{labels});"
        elif stage in ("session_input","model_input"):
            statement=f"export_human_sm3_inputs({_matlab_quote(step['raw_file'])},{_matlab_quote(folder)});"
        elif stage=="ccg":
            local_input=step.get("input_file") or plan["sm3"]["input_file"]
            statement=f"export_human_sm3_ccg({_matlab_quote(step['source_file'])},{_matlab_quote(step['prediction_file'])},{_matlab_quote(folder)},{_matlab_quote(local_input)});"
        elif stage=="behavior":
            statement=f"export_human_behavior({_matlab_quote(step['source_file'])},{_matlab_quote(step['prediction_file'])},{_matlab_quote(folder)},{_matlab_quote(plan['sm3']['input_file'])});"
        if statement:
            script=folder/"pipeline_export.m"
            script.write_text(f"cd({_matlab_quote(ROOT)}); setup_cops_analysis; addpath({_matlab_quote(ROOT/'human')});\n{statement}\n",encoding="utf-8")
            _run([_matlab(matlab_executable),"-batch",f"run({_matlab_quote(script)});"],log)
        elif stage=="timing":
            _run([python,ROOT/"human/build_human_timing_report.py",step["raw_file"],folder],log)
        elif stage=="fit":
            plan["pooled_input_parity"]=validate_pooled_inputs(plan["sessions"],step["input_file"])
            resume=step["action"]=="complete_all_trial"
            frozen={str(p.relative_to(folder)):(sha256(p),p.stat().st_mtime_ns) for p in folder.iterdir() if p.is_file()} if resume else None
            folds=folder/("folds.csv" if resume else "planned_folds.csv")
            if resume:
                validate_fit_convergence(folder)
            elif step["session_balanced"]:
                _run([python,ROOT/"human/prepare_human_pooled_folds.py","--input",step["input_file"],"--mapping",step["mapping_file"],
                    "--output",folds,"--n-folds",str(step["n_folds"]),"--seed",str(step["seed"])],log)
            else:
                m=loadmat(step["input_file"],simplify_cells=True)["trialMeta"]
                data=dict(trial_idx=np.atleast_1d(m["trialIdx"]),background=np.atleast_1d(m["backgroundNoiseLvl"]),
                    visibility=np.atleast_1d(m["targetVisibility"]),source_rows=np.arange(step["expected_trials"]))
                _module("fit_human_sm3").assign_folds(data,step["n_folds"],step["seed"]).to_csv(folds,index=False,float_format="%.17g")
            command=[python,ROOT/"human/fit_human_sm3.py","--input",step["input_file"],"--raw-source",step["source_file"],
                "--output",folder,"--folds",folds,"--all-trial-fit"]
            for key,flag in (("expected_trials","--expected-trials"),("expected_conditions","--expected-conditions"),
                ("n_folds","--n-folds"),("seed","--seed"),("cycles","--cycles"),("maxiter","--maxiter"),("starts","--starts"),("jobs","--jobs")):
                command.extend([flag,str(step[key])])
            _run(command,log)
            if resume:
                after={str(p.relative_to(folder)):(sha256(p),p.stat().st_mtime_ns) for p in folder.iterdir() if p.is_file()}
                if frozen!=after:raise RuntimeError("Appending the all-trial estimate changed frozen CV files; stop and review")
        elif stage=="figures":
            labels=" + ".join(s["session_id"] for s in plan["sessions"])
            _run([python,ROOT/"human/build_human_sm3_plots.py","--input",step["ccg_dir"],"--fit",step["fit_dir"],
                "--output",folder,"--seed",str(plan["scientific_settings"]["seed"]),"--session-label",f"{plan['participant']} | {labels}"],log)
        else:raise RuntimeError(f"Unknown report stage {stage}")
        if stage in ("model_input","fit","ccg","behavior"):
            if stage=="model_input":step["identity"]["source_identity"]=sha256(step["raw_file"])
            if stage=="fit":
                step["identity"]["input_sha256"]=sha256(step["input_file"])
                step["identity"]["source_sha256"]=sha256(step["source_file"])
                validate_fit_convergence(folder)
                validate_all_trial_fit(folder/"all_trials",folder)
            if stage=="ccg":step["identity"]["sidecar_sha256"]=sha256(step["prediction_file"])
            if stage=="behavior":
                step["identity"].update(source_sha256=sha256(step["source_file"]),
                    input_sha256=sha256(plan["sm3"]["input_file"]),sidecar_sha256=sha256(step["prediction_file"]))
        if stage=="fit" and step["action"]=="complete_all_trial":
            _stage_manifest(folder/"all_trials","all_trial_fit",step["identity"])
        else:
            _stage_manifest(folder,stage,step["identity"])


def generate_report(participant,project_root=None,output_dir=None,*,cache_dir=None,mirror_dir=None,analysis_date=None,
                    python_executable=None,pdf_python=None,matlab_executable=None,dry_run=False,
                    session_files=None,session_date=None,pool_sessions=True,seed=SEED,n_folds=5,
                    allow_sparse_heldout=True,cycles=128,maxiter=160,starts=3,jobs=3):
    """Return a PDF Path, or {ISO_date: Path} for independent daily reports.

    Defaults: COPS_PROJECT_ROOT (or discovered project),
    COPS_REPORT_OUTPUT_DIR (project/output/human/reports), and
    COPS_REPORT_CACHE_DIR (reports/participant/_scientific_cache). Missing
    scientific stages run once using MATLAB and the existing model driver;
    validated compatible stages are reused, never copied or overwritten.
    Each recording requires at least six completed and scored main trials.
    Included recordings of the same participant on the same date form one session.
    Different dates produce separate reports/fits; session_date='YYYY-MM-DD'
    selects a day explicitly. dry_run=True returns the plan without writes.
    A verified rendered version is reused without rerendering. Results and a
    snapshot of this notebook are mirrored by default to
    ~/Documents/cops-results/human/reports (COPS_REPORT_MIRROR_DIR overrides;
    mirror_dir=False disables). Existing versions are never overwritten.

    Recorded absolute paths remain provenance. Rebuilding state CCGs or
    behavior passes the local input export explicitly; exporters require its
    SHA to match the frozen sidecar. Sidecars and fitted models are unchanged.
    """
    plan=prepare_plan(participant,project_root,output_dir,cache_dir,mirror_dir=mirror_dir,analysis_date=analysis_date,
        session_files=session_files,pool_sessions=pool_sessions,seed=seed,n_folds=n_folds,
        session_date=session_date,allow_sparse_heldout=allow_sparse_heldout,cycles=cycles,maxiter=maxiter,starts=starts,jobs=jobs)
    if dry_run:return plan
    if "day_reports" in plan:
        return {day:_generate_single(subplan,python_executable,pdf_python,matlab_executable)
            for day,subplan in plan["day_reports"].items()}
    return _generate_single(plan,python_executable,pdf_python,matlab_executable)


def _generate_single(plan,python_executable,pdf_python,matlab_executable):
    participant=plan["participant"]
    version=Path(plan["report_version_dir"])
    if version.exists():
        generated=validate_report_version(version,plan)
        return _publish_report(plan,generated)
    mirror_version=plan.get("mirror_version_dir")
    if mirror_version and Path(mirror_version).exists():
        validate_report_version(mirror_version,plan)
        _mirror_version(mirror_version,version,plan)
        return _publish_report(plan,validate_report_version(version,plan))
    blocked=[s["blocked_reason"] for s in plan["steps"] if s.get("blocked_reason")]
    if blocked:raise RuntimeError("\n".join(blocked))
    version.mkdir(parents=True,exist_ok=False)
    notebook_source=ROOT/"human/generate_report.ipynb"
    if sha256(notebook_source)!=plan["notebook_source_sha256"]:
        raise RuntimeError("Notebook changed after planning; rerun with a consistent source snapshot")
    shutil.copy2(notebook_source,version/"generate_report.ipynb")
    plan_path=version/"pipeline_plan.json"
    _atomic(plan_path,_json(plan))
    _execute(plan,python_executable,matlab_executable)
    plan["fit_convergence_validation"]=validate_fit_convergence(plan["sm3"]["fit_dir"])
    plan["all_trial_fit_convergence_validation"]=validate_all_trial_fit(plan["sm3"]["all_trial_fit_dir"],plan["sm3"]["fit_dir"])
    plan["pooled_input_parity"]=validate_pooled_inputs(plan["sessions"],plan["sm3"]["input_file"])
    # Resolve hashes after computing dependencies; the same final plan is the
    # renderer contract and review/provenance record.
    plan["completed_at_utc"]=datetime.now(timezone.utc).isoformat()
    plan["pipeline_source_sha256"]=sha256(__file__)
    _atomic(plan_path,_json(plan))
    command=[_python(python_executable),ROOT/"human/build_standard_human_report.py","--bundle",plan_path,"--output",version]
    command.extend(["--pdf-python",_pdf_python(pdf_python,_python(python_executable))])
    _run(command,version/"report_build.log")
    generated=version/(str(participant)+"_report.pdf")
    if not generated.is_file():raise RuntimeError(f"Renderer did not create expected PDF: {generated}")
    stable=Path(plan["stable_pdf"])
    _atomic(version/"pipeline_provenance.json",_json(dict(schema="cops-human-report-pipeline-run-v1",
        participant=participant,report_sha256=sha256(generated),stable_pdf=str(stable),plan_sha256=sha256(plan_path),
        scientific_reuse=[dict(stage=s["stage"],action=s["action"],directory=s["directory"]) for s in plan["steps"]],
        pipeline_source_sha256=sha256(__file__),notebook_source_sha256=plan["notebook_source_sha256"],
        mirror_pdf=plan.get("mirror_pdf"),mirror_version_dir=plan.get("mirror_version_dir"),python=sys.version)))
    _finalize_report_manifest(version)
    validate_report_version(version,plan)
    return _publish_report(plan,generated)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("participant")
    parser.add_argument("--project-root",type=Path)
    parser.add_argument("--output-dir",type=Path)
    parser.add_argument("--cache-dir",type=Path)
    parser.add_argument("--mirror-dir",type=Path)
    parser.add_argument("--no-mirror",dest="mirror_dir",action="store_const",const=False)
    parser.add_argument("--analysis-date")
    parser.add_argument("--python-executable")
    parser.add_argument("--pdf-python")
    parser.add_argument("--matlab-executable")
    parser.add_argument("--dry-run",action="store_true")
    args=vars(parser.parse_args());participant=args.pop("participant")
    result=generate_report(participant,**args)
    print(_json(result).decode() if isinstance(result,dict) else str(result))
