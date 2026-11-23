"""Joint pupil/HMM transition deconvolution for one CoPs day."""
from __future__ import annotations

import hashlib
import json
import re
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib
from joblib import Parallel, delayed
try:
    from threadpoolctl import threadpool_limits
except ModuleNotFoundError:
    @contextmanager
    def threadpool_limits(*args, **kwargs):
        """Fallback when joblib's optional threadpoolctl dependency is absent."""
        yield
from scipy import sparse
from scipy.io import loadmat
from scipy.sparse.linalg import spsolve
from scipy.stats import t as student_t

import cops_eye
import sessionio
from animal_results import (
    map_animal_data,
    map_animals,
    normalize_animals,
    select_animal,
)
from animal_results import (
    map_animal_data,
    map_animals,
    normalize_animals,
    select_animal,
)

TRANSITIONS = (
    "nonTracking_to_tracking",
    "tracking_to_nonTracking",
    "closer_to_farther",
    "farther_to_closer",
)
TRANSITION_LABELS = {
    "nonTracking_to_tracking": "non-tracking->tracking",
    "tracking_to_nonTracking": "tracking->no tracking",
    "closer_to_farther": "closer->farther",
    "farther_to_closer": "farther->closer",
}
DEFAULT_TRANSITION_COLORS = {
    "nonTracking_to_tracking": "#009E73",  # green
    "tracking_to_nonTracking": "#808080",  # gray
    "closer_to_farther": "#E69F00",        # orange
    "farther_to_closer": "#0072B2",        # blue
}

PUPIL_CACHE_SCHEMA = "pupil-deconvolution-cache-v2-detector-provenance"


def _cache_json(value):
    """Stable JSON representation for cache keys."""
    def default(item):
        if isinstance(item,Path): return str(item)
        if isinstance(item,np.ndarray): return item.tolist()
        if isinstance(item,(np.integer,np.floating)): return item.item()
        raise TypeError(f"Cannot cache-key {type(item).__name__}")
    return json.dumps(value,sort_keys=True,separators=(",",":"),default=default)


def _cache_hash(value, length=16):
    return hashlib.sha256(_cache_json(value).encode("utf-8")).hexdigest()[:length]


def _pupil_prepare_cache_key(animal, prepare_kwargs, detector_signature):
    """Key actual resolved detection, not inactive backend knobs or aliases."""
    scientific_kwargs = {key:value for key,value in prepare_kwargs.items()
        if key not in {"detector", "remodnav_settings", "legacy_settings"}}
    return _cache_hash(dict(schema=PUPIL_CACHE_SCHEMA, stage="prepared",
        animal=animal, prepare_kwargs=scientific_kwargs,
        saccade_detector_signature=detector_signature))


def _file_signature(paths):
    rows=[]
    for path in sorted(map(Path,paths),key=lambda item:str(item).lower()):
        stat=path.stat()
        rows.append((str(path.resolve()),int(stat.st_size),int(stat.st_mtime_ns)))
    return rows


def _cache_dump(value,path,compress=1):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+".tmp")
    joblib.dump(value,temporary,compress=compress)
    temporary.replace(path)


def _animal(value):
    key = str(value).strip().lower()
    if key in {"ka", "kaki"}:
        return "kaki"
    if key in {"ly", "lychee"}:
        return "lychee"
    raise ValueError("animal must be ka/kaki or ly/lychee")


def _date(value, default_year=2026):
    text=str(value).strip()
    if text.casefold()=="today":
        parsed=pd.Timestamp.today().normalize()
    elif re.fullmatch(r"[A-Za-z]{3,9}\d{1,2}",text):
        parsed=pd.to_datetime(f"{text} {default_year}")
    else:
        parsed=pd.Timestamp(text)
    return parsed.strftime("%Y.%m.%d")


def _clock_minutes(path):
    match = re.search(r"_(\d{1,2})[._-](\d{2})", Path(path).stem)
    if not match:
        raise ValueError(f"Could not parse HH.MM from {path}")
    return int(match.group(1)) * 60 + int(match.group(2))


def _prediction_path(root, animal, date):
    hits = sorted(Path(root).glob(
        f"{animal}_{date}_targetidsens3_distance_gated_random_effect_cv_predictions*.csv"
    ))
    if not hits:
        raise FileNotFoundError(f"No SM3 prediction CSV for {animal} {date} in {root}")
    return hits[-1]


def _as_trials(value):
    if isinstance(value, list):
        return value
    if isinstance(value, np.ndarray):
        return list(value.reshape(-1))
    return [value]


def _robust_center_scale(x):
    x = np.asarray(x, float)
    center = np.nanmedian(x)
    scale = 1.4826 * np.nanmedian(np.abs(x - center))
    if not np.isfinite(scale) or scale <= 0:
        scale = np.nanstd(x)
    if not np.isfinite(scale) or scale<=0:scale=1.0
    keep=np.isfinite(x)&(np.abs(x-center)<=6*scale)
    if np.any(keep):
        center=np.nanmedian(x[keep]);scale2=1.4826*np.nanmedian(np.abs(x[keep]-center))
        if np.isfinite(scale2) and scale2>0:scale=scale2
    return center,scale


def _gaze_px(ex, trial, n):
    return cops_eye.calibrated_gaze_px(ex, trial, n)


def _px_per_degree(ex):
    return cops_eye.pixels_per_degree(ex)


def _fit_calibration_position_model(path, invalid_cutoff=-4.8,
                                    stable_tail_sec=0.20, end_padding_sec=0.02,
                                    minimum_samples=40, outlier_mad=4.0):
    """Port of fitPupilPositionBias for one EyeCal file."""
    ex=loadmat(path,simplify_cells=True,variable_names=["ex"])["ex"]
    dpp=1/_px_per_degree(ex);rows=[]
    for trial_no,trial in enumerate(_as_trials(ex["Trials"]),1):
        if "Eye" not in trial or "v" not in trial["Eye"] or "targ" not in trial: continue
        v=np.asarray(trial["Eye"]["v"],float);n=min(v.shape[1],int(trial["Eye"].get("n",v.shape[1])))
        if n<2 or v.shape[0]<6: continue
        eye_t=np.asarray(trial["Eye"].get("t",[]),float).reshape(-1)
        time=eye_t[:n]-eye_t[0] if len(eye_t)>=n else np.arange(n)/500
        end=np.nanmax(time);stable=(time>=end-end_padding_sec-stable_tail_sec)&(time<=end-end_padding_sec)
        value=[np.nan,np.nan]
        for eye,channels in enumerate(((0,1,2),(3,4,5))):
            valid=stable & np.all(np.isfinite(v[list(channels),:n]),axis=0) & np.all(v[list(channels),:n]>invalid_cutoff,axis=0)
            if np.sum(valid)>=minimum_samples: value[eye]=np.nanmedian(v[channels[2],:n][valid])
        if not np.any(np.isfinite(value)): continue
        pos=np.asarray(trial["targ"]["Pos"],float).reshape(-1)[:2]*dpp
        rows.append((trial_no,pos[0],pos[1],value[0],value[1]))
    table=pd.DataFrame(rows,columns=["trial","xDeg","yDeg","rightPupil","leftPupil"])
    if len(table)<6: raise ValueError(f"Too few usable EyeCal fixations in {path}")
    spatial=np.c_[table.xDeg,table.yDeg,table.xDeg**2,table.yDeg**2,table.xDeg*table.yDeg]
    fits={}
    for eye,column in (("right","rightPupil"),("left","leftPupil")):
        y=table[column].to_numpy(float);use=np.isfinite(y);X=np.c_[np.ones(np.sum(use)),spatial[use]];yy=y[use];keep=np.ones(len(yy),bool)
        for _ in range(5):
            beta=np.linalg.lstsq(X[keep],yy[keep],rcond=None)[0];resid=yy-X@beta
            center=np.nanmedian(resid[keep]);scale=1.4826*np.nanmedian(np.abs(resid[keep]-center))
            if not np.isfinite(scale) or scale<=0: break
            nxt=np.abs(resid-center)<=outlier_mad*scale
            if np.array_equal(nxt,keep): break
            keep=nxt
        beta=np.linalg.lstsq(X[keep],yy[keep],rcond=None)[0]
        fits[eye]=dict(spatial_beta=beta[1:],intercept=beta[0],n_fixations=len(yy),n_included=int(np.sum(keep)))
    return dict(path=Path(path),fixations=table,right=fits["right"],left=fits["left"],source="calibration")


def _eye_time(ex,trial,n):
    return cops_eye.aligned_eye_time(ex, trial, n)


def _preprocess_pupil(raw,center,scale,fs,hard_exclude,blink_padding=.10,max_gap=.15,smooth=.10):
    raw=np.asarray(raw,float);valid=np.isfinite(raw)&(np.abs(raw-center)<=6*scale)
    pad=max(0,round(blink_padding*fs))
    if pad: valid[np.convolve((~valid).astype(float),np.ones(2*pad+1),'same')>0]=False
    value=np.full(len(raw),np.nan);value[valid]=(raw[valid]-center)/scale
    missing=~np.isfinite(value);edges=np.diff(np.r_[False,missing,False].astype(int));starts=np.flatnonzero(edges==1);stops=np.flatnonzero(edges==-1)-1
    for a,b in zip(starts,stops):
        if b-a+1<=round(max_gap*fs) and a>0 and b<len(value)-1 and np.isfinite(value[a-1]) and np.isfinite(value[b+1]): value[a:b+1]=np.interp(np.arange(a,b+1),[a-1,b+1],[value[a-1],value[b+1]])
    value[hard_exclude]=np.nan;w=max(1,round(smooth*fs));good=np.isfinite(value)
    value=np.divide(np.convolve(np.where(good,value,0),np.ones(w),'same'),np.convolve(good.astype(float),np.ones(w),'same'),out=np.full(len(value),np.nan),where=np.convolve(good.astype(float),np.ones(w),'same')>0)
    value[hard_exclude]=np.nan;return value


def _reward_times(trial, time):
    raw = np.asarray(trial.get("times", {}).get("reward", []), float).reshape(-1)
    raw = raw[np.isfinite(raw)]
    if not len(raw):
        return raw
    absolute = raw - float(trial.get("TrialStart", np.nan))
    lo, hi = np.nanmin(time), np.nanmax(time)
    rel_score = np.sum((raw >= lo) & (raw <= hi))
    abs_score = np.sum((absolute >= lo) & (absolute <= hi))
    result = absolute if abs_score > rel_score else raw
    return np.sort(result[(result >= lo) & (result <= hi)])


def _transition_events(pred, min_dwell_sec=0.1):
    pred = pred.sort_values("time_sec")
    state = pred.hardCloser.to_numpy(float)
    target_state = pred.hardTLeft.to_numpy(float)
    time = pred.time_sec.to_numpy(float)
    defined=np.isfinite(state)&np.isfinite(time)&np.isin(state,[0,1,2])
    if len(state)<2 or not np.any(defined):
        return []
    boundary=np.ones(len(state),bool);boundary[1:]=(~defined[1:])|(~defined[:-1])|(state[1:]!=state[:-1])
    starts=np.flatnonzero(boundary&defined)
    if not len(starts):return []
    stops=np.r_[starts[1:]-1,len(state)-1]
    for r,(a,b) in enumerate(zip(starts,stops)):
        missing=np.flatnonzero(~defined[a:b+1])
        if len(missing):stops[r]=a+missing[0]-1
    events = []
    for run in range(1,len(starts)):
        if starts[run]!=stops[run-1]+1:continue
        a,b=starts[run-1],starts[run];source,dest=int(state[a]),int(state[b])
        local_dt=np.nanmedian(np.diff(time[max(0,a-2):min(len(time),stops[run-1]+3)]))
        source_dwell=time[stops[run-1]]-time[a]+local_dt
        local_dt2=np.nanmedian(np.diff(time[max(0,b-2):min(len(time),stops[run]+3)]))
        dest_dwell=time[stops[run]]-time[b]+local_dt2
        if source_dwell < min_dwell_sec or dest_dwell < min_dwell_sec:
            continue
        if source in (1, 2) and dest in (1, 2):
            source_target, destination_target = target_state[stops[run-1]], target_state[b]
            if (source_target not in (1, 2) or destination_target not in (1, 2)
                    or source_target == destination_target):
                continue
        if source == 0 and dest in (1, 2): category = TRANSITIONS[0]
        elif source in (1, 2) and dest == 0: category = TRANSITIONS[1]
        elif source == 1 and dest == 2: category = TRANSITIONS[2]
        elif source == 2 and dest == 1: category = TRANSITIONS[3]
        else: continue
        events.append((float(time[b]), category))
    return events


def _transition_events_native(pred,trial,time,min_dwell_sec=.1):
    pred=pred.sort_values("step");steps=pred.step.to_numpy(int)
    closer=dict(zip(steps,pred.hardCloser.to_numpy(int)));target=dict(zip(steps,pred.hardTLeft.to_numpy(int)))
    frame_step=np.asarray(trial.get("frameStep",[]),float).reshape(-1);flip=np.asarray(trial.get("flip_info",[]),float)
    if len(frame_step) and flip.ndim==2 and len(flip):
        n=min(len(frame_step),len(flip));frame_time=flip[:n,0]-float(trial["TrialStart"]);order=np.argsort(frame_time);frame_time=frame_time[order];frame_step=np.rint(frame_step[:n][order]).astype(int)
        index=np.searchsorted(frame_time,time+1e-9,side="right")-1;sample_step=np.ones(len(time),int);good=index>=0;sample_step[good]=frame_step[index[good]]
    else:
        pt=pred.time_sec.to_numpy(float);ps=pred.step.to_numpy(int);index=np.searchsorted(pt,time,side="right")-1;sample_step=np.ones(len(time),int);good=index>=0;sample_step[good]=ps[index[good]]
    sample_closer=np.array([closer.get(s,np.nan) for s in sample_step]);sample_target=np.array([target.get(s,np.nan) for s in sample_step])
    frame=pd.DataFrame(dict(time_sec=time,hardCloser=sample_closer,hardTLeft=sample_target))
    return _transition_events(frame,min_dwell_sec)


def _native_prediction_samples(pred, trial, time, columns):
    """Map step-wise prediction columns to native eye-sample timestamps."""
    pred = pred.sort_values("step")
    frame_step=np.asarray(trial.get("frameStep",[]),float).reshape(-1)
    flip=np.asarray(trial.get("flip_info",[]),float)
    if len(frame_step) and flip.ndim==2 and len(flip):
        n=min(len(frame_step),len(flip));frame_time=flip[:n,0]-float(trial["TrialStart"])
        order=np.argsort(frame_time);frame_time=frame_time[order]
        frame_step=np.rint(frame_step[:n][order]).astype(int)
        index=np.searchsorted(frame_time,time+1e-9,side="right")-1
        sample_step=np.full(len(time),-1,int);good=index>=0
        sample_step[good]=frame_step[index[good]]
    else:
        prediction_time=pred.time_sec.to_numpy(float)
        prediction_step=pred.step.to_numpy(int)
        index=np.searchsorted(prediction_time,time,side="right")-1
        sample_step=np.full(len(time),-1,int);good=index>=0
        sample_step[good]=prediction_step[index[good]]
    output={}
    steps=pred.step.to_numpy(int)
    for column in columns:
        lookup=dict(zip(steps,pred[column].to_numpy(float)))
        output[column]=np.array([lookup.get(step,np.nan) for step in sample_step])
    output["_sample_step"]=sample_step
    return output


def _native_target_positions(trial, sample_step):
    """Map saved targetPositions to eye samples in canonical left/right order."""
    saved=trial.get("targetPositions",[])
    if isinstance(saved,dict):
        # scipy simplify_cells can represent a struct array as a dict of arrays.
        targ1=np.atleast_1d(saved.get("targ1",[]));targ2=np.atleast_1d(saved.get("targ2",[]))
        count=max(len(targ1),len(targ2))
        entries=[dict(targ1=targ1[min(i,len(targ1)-1)],
                      targ2=targ2[min(i,len(targ2)-1)]) for i in range(count)] if count else []
    else:
        entries=list(np.atleast_1d(saved))
    left=np.full((len(entries),2),np.nan);right=np.full_like(left,np.nan)
    for i,entry in enumerate(entries):
        if not isinstance(entry,dict): continue
        for destination,name in ((left,"targ1"),(right,"targ2")):
            target=entry.get(name,{})
            position=(target.get("pos_abs",[]) if isinstance(target,dict) else [])
            position=np.asarray(position,float).reshape(-1)
            if len(position)>=2: destination[i]=position[:2]
    valid=np.flatnonzero(np.all(np.isfinite(left),axis=1)&np.all(np.isfinite(right),axis=1))
    if len(valid) and (left[valid[0],0]>right[valid[0],0] or
                       (left[valid[0],0]==right[valid[0],0] and
                        left[valid[0],1]>right[valid[0],1])):
        left,right=right.copy(),left.copy()
    native_left=np.full((len(sample_step),2),np.nan);native_right=np.full_like(native_left,np.nan)
    good=(sample_step>=1)&(sample_step<=len(entries))
    native_left[good]=left[sample_step[good]-1];native_right[good]=right[sample_step[good]-1]
    return native_left,native_right


def _reward_center_px(trial, ex):
    # Match MATLAB helpers/getGaussianCenterPx.m. Saved gaussRewardCenterPx is
    # expressed inside the square Gaussian texture, not in full-screen pixels.
    normalized=np.asarray(trial.get("gaussRewardCenterNorm",[]),float).reshape(-1)
    if len(normalized)>=2 and np.all(np.isfinite(normalized[:2])):
        rect=np.asarray(ex["setup"]["screenRect"],float).reshape(-1)
        graph=ex.get("exp",{}).get("CoPs",{}).get("graph",{})
        texture_dims=np.asarray(graph.get("texture_dims",[]),float).reshape(-1)
        size_mult=float(graph.get("size_mult",np.nan))
        if len(texture_dims) and np.isfinite(size_mult):
            gauss_dim=float(texture_dims[0]*size_mult)
            shift=np.array([(rect[2]-gauss_dim)/2,(rect[3]-gauss_dim)/2])
            center_in_map=np.round(normalized[:2]*(gauss_dim-1))+1
            center_in_map=np.clip(center_in_map,1,gauss_dim)
            return shift+center_in_map
        return rect[:2]+normalized[:2]*(rect[2:]-rect[:2])
    value=np.asarray(trial.get("rewardCenterPx",[]),float).reshape(-1)
    if len(value)>=2 and np.all(np.isfinite(value[:2])):
        return value[:2]
    value=np.asarray(trial.get("gaussRewardCenterPx",[]),float).reshape(-1)
    if len(value)>=2 and np.all(np.isfinite(value[:2])):
        rect=np.asarray(ex["setup"]["screenRect"],float).reshape(-1)
        graph=ex.get("exp",{}).get("CoPs",{}).get("graph",{})
        texture_dims=np.asarray(graph.get("texture_dims",[]),float).reshape(-1)
        size_mult=float(graph.get("size_mult",np.nan))
        if len(texture_dims) and np.isfinite(size_mult):
            gauss_dim=float(texture_dims[0]*size_mult)
            value=value[:2]+np.array([(rect[2]-gauss_dim)/2,(rect[3]-gauss_dim)/2])
        return value[:2]
    return np.full(2,np.nan)


def _recompute_sm3_hard_states(predictions):
    """Match exportHMM/localPredictionTableToHmm SM3 winner coding."""
    out=predictions.copy()
    left=out.smoothed_pTLeft.to_numpy(float)
    right=out.smoothed_pTRight.to_numpy(float)
    nontracking=out.smoothed_pNonTracking.to_numpy(float)
    closer=out.pCloser.to_numpy(float)
    farther=1.0-nontracking-closer
    target_values=np.c_[nontracking,left,right]
    closer_values=np.c_[nontracking,closer,farther]
    target_values[~np.isfinite(target_values)]=-np.inf
    closer_values[~np.isfinite(closer_values)]=-np.inf
    out["hardTLeft"]=np.argmax(target_values,axis=1)
    out["hardCloser"]=np.argmax(closer_values,axis=1)
    return out


def prepare_pupil_day(data_root, prediction_root, animal, date,
                      invalid_cutoff=-4.8, min_dwell_sec=0.1,
                      position_correction="calibration",
                      pupil_normalization="day",
                      background_noise_gt=0.0, detector="remodnav",
                      remodnav_settings=None, legacy_settings=None):
    """Load raw pupil/gaze and held-out SM3 states for one day.

    ``pupil_normalization`` controls the robust pupil center and scale used for
    z-scoring each eye: ``"day"`` pools all sessions (the default and MATLAB-
    compatible behavior), whereas ``"session"`` estimates them separately for
    each experimental file/block. ``background_noise_gt=0`` retains strictly
    positive-background trials; use ``None`` to disable background filtering.
    """
    detector = cops_eye._detector_name(detector)
    resolved_legacy = dict(speed_threshold=30., min_amplitude=1.,
                           min_duration=.008, max_duration=5., smooth_samples=5)
    resolved_legacy.update(dict(legacy_settings or {}))
    detector_config = cops_eye.saccade_detector_config(detector,
        remodnav_settings=remodnav_settings, legacy_settings=resolved_legacy)
    detector_signature = cops_eye.saccade_detector_signature(detector,
        remodnav_settings=remodnav_settings, legacy_settings=resolved_legacy)
    animal, date = _animal(animal), _date(date)
    day = Path(data_root) / animal / date
    raw_files = sessionio.list_session_files(data_root, animal, date)
    if not raw_files:
        raise FileNotFoundError(f"No experimental files in {day / 'experimental'}")
    prediction_file = _prediction_path(prediction_root, animal, date)
    predictions = pd.read_csv(prediction_file)
    if background_noise_gt is not None:
        if "backgroundNoiseLvl" not in predictions:
            raise ValueError(
                "Prediction CSV lacks backgroundNoiseLvl, which is required "
                "to filter background conditions"
            )
        background = pd.to_numeric(
            predictions["backgroundNoiseLvl"], errors="coerce"
        )
        predictions = predictions.loc[
            background > float(background_noise_gt)
        ].copy()
    if predictions.empty:
        raise ValueError(
            "No prediction rows remain after the background-noise filter"
        )
    predictions = _recompute_sm3_hard_states(predictions)
    cal_files = sorted(day.rglob("*.EyeCal.mat"), key=_clock_minutes)
    cal_times = np.array([_clock_minutes(p) for p in cal_files])
    if position_correction not in {"calibration","none"}: raise ValueError("position_correction must be 'calibration' or 'none'")
    pupil_normalization = str(pupil_normalization).strip().lower()
    if pupil_normalization not in {"day", "session"}:
        raise ValueError("pupil_normalization must be 'day' or 'session'")
    calibration_models=({_clock_minutes(path):_fit_calibration_position_model(path,invalid_cutoff)
                         for path in cal_files} if position_correction=="calibration" else {})
    blocks, event_rows = [], []
    for block_no, raw_path in enumerate(raw_files, 1):
        ex = loadmat(raw_path, simplify_cells=True, variable_names=["ex"])["ex"]
        trials = _as_trials(ex["Trials"])
        block_pred = predictions[predictions.block == block_no]
        allowed_trials = set(pd.to_numeric(
            block_pred["trial_no"], errors="coerce"
        ).dropna().astype(int))
        session_minute = _clock_minutes(raw_path)
        eligible = np.flatnonzero(cal_times <= session_minute)
        if position_correction=="calibration" and not len(eligible):
            raise ValueError(f"No calibration precedes experimental session {raw_path.name}")
        correction_group = int(eligible[-1] + 1) if len(eligible) else -block_no
        raw_trial_data = []
        eye_values = [[], []]
        for trial_no, trial in enumerate(trials, 1):
            # Restrict the entire pupil design (including nuisance kernels) to
            # trials retained by the requested background condition.
            if background_noise_gt is not None and trial_no not in allowed_trials:
                continue
            eye = trial.get("Eye", {})
            if "v" not in eye:
                continue
            v = np.asarray(eye["v"], float)
            n = min(v.shape[1], int(eye.get("n", v.shape[1])))
            if n < 3:
                continue
            pupil = np.c_[v[2, :n], v[5, :n]].copy()
            x,y=_gaze_px(ex,trial,n)
            if position_correction=="calibration" and len(eligible):
                model=calibration_models[cal_times[eligible[-1]]]
                rect=np.asarray(ex["setup"]["screenRect"],float).reshape(-1);dpp=1/_px_per_degree(ex)
                xd=(x-(rect[0]+rect[2])/2)*dpp;yd=(y-(rect[1]+rect[3])/2)*dpp
                spatial=np.c_[xd,yd,xd**2,yd**2,xd*yd]
                pupil[:,0]-=spatial@model["right"]["spatial_beta"]
                pupil[:,1]-=spatial@model["left"]["spatial_beta"]
            rect=np.asarray(ex["setup"]["screenRect"],float).reshape(-1)
            inside=np.isfinite(x)&np.isfinite(y)&(x>=rect[0])&(x<=rect[2])&(y>=rect[1])&(y<=rect[3])
            valid=np.c_[np.isfinite(v[0,:n])&np.isfinite(v[1,:n]),np.isfinite(v[3,:n])&np.isfinite(v[4,:n])]&np.isfinite(pupil)
            for e in range(2): eye_values[e].append(pupil[valid[:, e]&inside, e])
            raw_trial_data.append((trial_no, trial, v, n, pupil, valid,x,y,inside))
        centers_scales = [_robust_center_scale(np.concatenate(x) if x else np.array([])) for x in eye_values]
        for trial_no, trial, v, n, pupil, valid,x,y,inside in raw_trial_data:
            time=_eye_time(ex,trial,n)
            z = np.full_like(pupil, np.nan)
            for e, (center, scale) in enumerate(centers_scales):
                valid[:, e] &= np.abs(pupil[:, e]-center) <= 6*scale
                z[valid[:, e], e] = (pupil[valid[:, e], e]-center)/scale
            count=np.sum(np.isfinite(z),axis=1);filled=np.where(np.isfinite(z),z,0)
            combined=np.divide(np.sum(filled,axis=1),count,out=np.full(n,np.nan),where=count>0)
            blink = ~valid[:, 0] & ~valid[:, 1]
            blink_onsets = time[np.flatnonzero(blink & ~np.r_[False, blink[:-1]])]
            px_per_deg=_px_per_degree(ex)
            saccades = cops_eye.detect_saccades(
                time, x, y, position_scale=px_per_deg,
                valid=inside if detector == "remodnav" else None, detector=detector,
                remodnav_settings=remodnav_settings,
                legacy_settings=resolved_legacy,
            )["onset_times"]
            rect=np.asarray(ex["setup"]["screenRect"],float).reshape(-1)
            eccentricity=np.hypot(x-(rect[0]+rect[2])/2,y-(rect[1]+rect[3])/2)/px_per_deg
            rewards = _reward_times(trial, time)
            tr_pred = block_pred[block_pred.trial_no == trial_no]
            transitions = _transition_events_native(tr_pred,trial,time,min_dwell_sec)
            probability = _native_prediction_samples(
                tr_pred, trial, time,
                ["smoothed_pTLeft", "smoothed_pTRight",
                 "smoothed_pNonTracking", "pCloser", "hardCloser", "hardTLeft"],
            ) if not tr_pred.empty else {}
            reward_center = _reward_center_px(trial, ex)
            gaze_reward_distance = np.hypot(
                x-reward_center[0], y-reward_center[1]
            )/px_per_deg
            gaze_reward_distance[~inside]=np.nan
            target_left,target_right=_native_target_positions(
                trial,probability.get("_sample_step",np.full(n,-1,int))
            )
            gaze_xy=np.c_[x,y]
            error_left=np.linalg.norm(gaze_xy-target_left,axis=1)/px_per_deg
            error_right=np.linalg.norm(gaze_xy-target_right,axis=1)/px_per_deg
            hard_target=probability.get("hardTLeft",np.full(n,np.nan))
            tracked_error=np.where(hard_target==1,error_left,
                           np.where(hard_target==2,error_right,np.nan))
            nearest_error=np.fmin(error_left,error_right)
            tracked_error[~inside]=np.nan;nearest_error[~inside]=np.nan
            for event_time, category in transitions:
                event_rows.append(dict(block=block_no, trial=trial_no, time_sec=event_time, category=category))
            blocks.append(dict(block=block_no, trial=trial_no, correction_group=correction_group,
                time=time, pupil=combined, pupil_eyes=np.where(valid,pupil,np.nan),hard_exclude=~inside,
                eccentricity=eccentricity, saccades=saccades,
                saccade_detector=detector,
                saccade_detector_signature=detector_signature,
                blinks=blink_onsets, rewards=rewards,
                p_left=probability.get("smoothed_pTLeft",np.full(n,np.nan)),
                p_right=probability.get("smoothed_pTRight",np.full(n,np.nan)),
                p_nontracking=probability.get("smoothed_pNonTracking",np.full(n,np.nan)),
                p_closer=probability.get("pCloser",np.full(n,np.nan)),
                hard_closer=probability.get("hardCloser",np.full(n,np.nan)),
                gaze_reward_distance_deg=gaze_reward_distance,
                gaze_tracked_target_error_deg=tracked_error,
                gaze_nearest_target_error_deg=nearest_error,
                reward_center_px=reward_center))
    if not blocks:
        raise ValueError(
            "No raw pupil trials matched the background-filtered predictions"
        )
    if pupil_normalization == "day":
        pooled_eye=np.vstack([np.where(trial["hard_exclude"][:,None],np.nan,trial["pupil_eyes"]) for trial in blocks])
        normalization_scales={"day":[_robust_center_scale(pooled_eye[:,eye]) for eye in range(2)]}
    else:
        normalization_scales={}
        for block_no in sorted({trial["block"] for trial in blocks}):
            pooled_eye=np.vstack([
                np.where(trial["hard_exclude"][:,None],np.nan,trial["pupil_eyes"])
                for trial in blocks if trial["block"] == block_no
            ])
            normalization_scales[block_no]=[
                _robust_center_scale(pooled_eye[:,eye]) for eye in range(2)
            ]
    for trial in blocks:
        eye=trial.pop("pupil_eyes");processed=np.full_like(eye,np.nan);dt=np.nanmedian(np.diff(trial["time"]));fs=1/dt
        scales = normalization_scales["day"] if pupil_normalization == "day" else normalization_scales[trial["block"]]
        invalid=[]
        for e,(center,scale) in enumerate(scales):
            invalid.append(~np.isfinite(eye[:,e])|(np.abs(eye[:,e]-center)>6*scale))
            processed[:,e]=_preprocess_pupil(eye[:,e],center,scale,fs,trial["hard_exclude"])
        bilateral=np.asarray(invalid[0])&np.asarray(invalid[1])
        trial["blinks"]=trial["time"][np.flatnonzero(bilateral&~np.r_[False,bilateral[:-1]])]
        count=np.sum(np.isfinite(processed),axis=1)
        trial["pupil"]=np.divide(np.nansum(processed,axis=1),count,
            out=np.full(len(processed),np.nan),where=count>0)
    return dict(animal=animal, date=date, trials=blocks, events=pd.DataFrame(event_rows),
                prediction_file=prediction_file, raw_files=raw_files, calibration_files=cal_files,
                calibration_models=calibration_models,position_correction=position_correction,
                pupil_normalization=pupil_normalization,
                background_noise_gt=background_noise_gt,
                saccade_detector_config=detector_config,
                saccade_detector_signature=detector_signature,
                normalization_scales=normalization_scales)


def fit_pupil_deconvolution(day, bin_sec=0.05, transition_window=(-1.5, 3.0),
                            saccade_window=(-0.5, 1.0), blink_window=(-0.5, 2.0),
                            reward_window=(-1.5, 3.0), drift_order=3, ridge=1.0,
                            include_eccentricity=False,
                            state_associations=False, state_method="soft",
                            distance_form="none", spline_quantiles=(.25,.5,.75),
                            distance_curve_quantiles=(.01,.99),
                            distance_tracking_only=False,
                            include_target_error=False,
                            target_error_form="linear",
                            softplus_threshold_quantile=.5,
                            softplus_scale_fraction=.25):
    """Fit joint transition/nuisance FIR kernels to a prepared day."""
    trials, events = day["trials"], day["events"]
    groups = sorted({t["correction_group"] for t in trials})
    names = list(TRANSITIONS) + [f"saccade_group{g}" for g in groups] + ["blink", "reward"]
    windows = [transition_window]*4 + [saccade_window]*len(groups) + [blink_window, reward_window]
    lags = [np.arange(np.ceil(a/bin_sec), np.floor(b/bin_sec)+1)*bin_sec for a,b in windows]
    sessions = sorted({t["block"] for t in trials}); n_drift = len(sessions)*(drift_order+1)
    session_total={s:sum(max(1,len(np.arange(np.nanmin(t["time"]),np.nanmax(t["time"])+bin_sec*1.001,bin_sec))-1) for t in trials if t["block"]==s) for s in sessions}
    session_seen={s:0 for s in sessions}
    n_position=2*len(groups) if include_eccentricity else 0
    state_method=str(state_method).strip().lower()
    distance_form=str(distance_form).strip().lower()
    target_error_form=str(target_error_form).strip().lower()
    if state_method not in {"soft","hard"}: raise ValueError("state_method must be soft or hard")
    if distance_form not in {"none","linear","quadratic","spline"}:
        raise ValueError("distance_form must be none, linear, quadratic, or spline")
    if target_error_form not in {
        "linear","quadratic","cubic","softplus","spline"
    }:
        raise ValueError(
            "target_error_form must be linear, quadratic, cubic, softplus, "
            "or spline"
        )
    softplus_threshold_quantile=float(softplus_threshold_quantile)
    softplus_scale_fraction=float(softplus_scale_fraction)
    if not 0 < softplus_threshold_quantile < 1:
        raise ValueError("softplus_threshold_quantile must be between 0 and 1")
    if not softplus_scale_fraction > 0:
        raise ValueError("softplus_scale_fraction must be positive")
    association_names=[]
    if state_associations: association_names += ["tracking", "tracked_closer"]

    def state_arrays(trial):
        """Return soft SM3 state regressors, including older prepared objects."""
        if "p_nontracking" in trial:
            p_nontracking=np.asarray(trial["p_nontracking"],float)
        elif "p_left" in trial and "p_right" in trial:
            p_nontracking=1-(np.asarray(trial["p_left"],float)+
                             np.asarray(trial["p_right"],float))
            finite=np.isfinite(p_nontracking)
            p_nontracking[finite]=np.clip(p_nontracking[finite],0,1)
        else:
            raise ValueError(
                "Prepared trials do not contain SM3 state probabilities. "
                "Re-run the fit_pupil_deconvolution_range cell after reloading "
                "pup_trans, then run the separate association-model cell."
            )
        if "p_closer" not in trial:
            raise ValueError(
                "Prepared trials do not contain p_closer. Re-run the "
                "fit_pupil_deconvolution_range cell after reloading pup_trans."
            )
        return p_nontracking,np.asarray(trial["p_closer"],float)

    def hard_tracking_array(trial):
        """True for samples whose maximum-probability SM3 state is T1/T2."""
        if "hard_closer" in trial:
            hard=np.asarray(trial["hard_closer"],float)
            return np.where(np.isfinite(hard),hard>0,False)
        if all(name in trial for name in ("p_left","p_right","p_nontracking")):
            probability=np.column_stack([
                np.asarray(trial["p_left"],float),
                np.asarray(trial["p_right"],float),
                np.asarray(trial["p_nontracking"],float),
            ])
            valid=np.all(np.isfinite(probability),axis=1)
            result=np.zeros(len(probability),bool)
            result[valid]=np.argmax(probability[valid],axis=1)<2
            return result
        raise ValueError(
            "distance_tracking_only requires hard_closer or all three SM3 "
            "state probabilities in the prepared trials."
        )

    state_closer_fraction=np.nan
    if state_associations:
        if state_method=="soft":
            state_values=[state_arrays(t) for t in trials]
            all_nontracking=np.concatenate([value[0] for value in state_values])
            all_closer=np.concatenate([value[1] for value in state_values])
            all_tracking=1-all_nontracking
        else:
            all_hard=np.concatenate([np.asarray(t["hard_closer"],float) for t in trials])
            all_tracking=np.where(np.isfinite(all_hard),(all_hard>0).astype(float),np.nan)
            all_closer=np.where(np.isfinite(all_hard),(all_hard==1).astype(float),np.nan)
        valid_state=np.isfinite(all_tracking)&np.isfinite(all_closer)
        denominator=np.sum(all_tracking[valid_state])
        state_closer_fraction=(float(np.sum(all_closer[valid_state])/denominator)
                               if denominator>0 else .5)
    distance_parts=[]
    for trial in trials:
        values=np.asarray(trial["gaze_reward_distance_deg"],float).copy()
        if distance_tracking_only:
            values[~hard_tracking_array(trial)]=np.nan
        distance_parts.append(values)
    distances=np.concatenate(distance_parts)
    finite_distance=distances[np.isfinite(distances)]
    distance_center=float(np.mean(finite_distance)) if len(finite_distance) else np.nan
    spline_knots=(np.quantile(finite_distance,spline_quantiles) if distance_form=="spline" and len(finite_distance)
                  else np.array([],float))
    if distance_form=="linear": association_names += ["gaze_reward_distance"]
    elif distance_form=="quadratic": association_names += [
        "gaze_reward_distance","gaze_reward_distance_squared"
    ]
    elif distance_form=="spline": association_names += ["gaze_reward_distance"]+[f"distance_hinge_{k:.4g}" for k in spline_knots]
    error_key=("gaze_tracked_target_error_deg" if distance_tracking_only
               else "gaze_nearest_target_error_deg")
    error_parts=[]
    if include_target_error:
        for trial in trials:
            if error_key not in trial:
                raise ValueError(
                    "Prepared trials do not contain gaze-to-target error. Reload "
                    "pup_trans and re-run fit_pupil_deconvolution_range once."
                )
            error_parts.append(np.asarray(trial[error_key],float))
        finite_error=np.concatenate(error_parts)
        finite_error=finite_error[np.isfinite(finite_error)]
        error_center=float(np.mean(finite_error)) if len(finite_error) else np.nan
        error_spline_knots=(np.quantile(finite_error,spline_quantiles)
                            if target_error_form=="spline" and len(finite_error)
                            else np.array([],float))
        error_softplus_threshold=(
            float(np.quantile(finite_error,softplus_threshold_quantile))
            if target_error_form=="softplus" and len(finite_error) else np.nan
        )
        error_iqr=(
            float(np.subtract(*np.quantile(finite_error,[.75,.25])))
            if target_error_form=="softplus" and len(finite_error) else np.nan
        )
        error_softplus_scale=(
            max(softplus_scale_fraction*error_iqr,1e-6)
            if np.isfinite(error_iqr) else np.nan
        )
        association_names += (
            ["gaze_target_error_softplus"]
            if target_error_form=="softplus" else ["gaze_target_error"]
        )+(
            ["gaze_target_error_squared"]
            if target_error_form in {"quadratic","cubic"} else []
        )+(
            ["gaze_target_error_cubed"] if target_error_form=="cubic" else []
        )+[
            f"target_error_hinge_{k:.4g}" for k in error_spline_knots
        ]
    else:
        finite_error=np.array([],float);error_center=np.nan
        error_spline_knots=np.array([],float)
        error_softplus_threshold=np.nan;error_softplus_scale=np.nan
    n_association=len(association_names)
    n_unpenalized=n_drift+n_position+n_association
    starts = n_unpenalized + np.cumsum([0] + [len(x) for x in lags[:-1]])
    n_cols = n_unpenalized + sum(map(len, lags)); y_parts=[]; offsets=[]; total=0
    association_valid_parts=[]
    I=[]; J=[]; V=[]; association_observation_parts=[]
    for trial in trials:
        time, pupil = trial["time"], trial["pupil"]
        edges = np.arange(np.nanmin(time), np.nanmax(time)+bin_sec*1.001, bin_sec)
        idx = np.digitize(time, edges)-1; n_bin=max(len(edges)-1,1)
        sums=np.bincount(idx[np.isfinite(pupil)],weights=pupil[np.isfinite(pupil)],minlength=n_bin)
        counts=np.bincount(idx[np.isfinite(pupil)],minlength=n_bin)
        yb=np.divide(sums,counts,out=np.full(n_bin,np.nan),where=counts>0)
        ecc=np.asarray(trial["eccentricity"],float);ecc_good=np.isfinite(ecc)
        ecc_sum=np.bincount(idx[ecc_good],weights=ecc[ecc_good],minlength=n_bin)
        ecc_n=np.bincount(idx[ecc_good],minlength=n_bin)
        ecc_bin=np.divide(ecc_sum,ecc_n,out=np.full(n_bin,np.nan),where=ecc_n>0)
        def bin_mean(values):
            values=np.asarray(values,float);good=np.isfinite(values)
            sums=np.bincount(idx[good],weights=values[good],minlength=n_bin)
            number=np.bincount(idx[good],minlength=n_bin)
            return np.divide(sums,number,out=np.full(n_bin,np.nan),where=number>0)
        offsets.append(total); y_parts.append(yb)
        sess=sessions.index(trial["block"]);den=max(session_total[trial["block"]]-1,1)
        within=2*(session_seen[trial["block"]]+np.arange(n_bin))/den-1
        session_seen[trial["block"]]+=n_bin
        rows=np.arange(total,total+n_bin)
        for degree in range(drift_order+1):
            I.extend(rows);J.extend(np.full(n_bin,sess*(drift_order+1)+degree));V.extend(within**degree)
        if include_eccentricity:
            group_index=groups.index(trial["correction_group"]);pos_good=np.isfinite(ecc_bin)
            pos_rows=rows[pos_good];pos=ecc_bin[pos_good]
            I.extend(pos_rows);J.extend(np.full(len(pos_rows),n_drift+2*group_index));V.extend(pos)
            I.extend(pos_rows);J.extend(np.full(len(pos_rows),n_drift+2*group_index+1));V.extend(pos**2)
        association_values=[]
        if state_associations:
            if state_method=="soft":
                p_nontracking,p_closer=state_arrays(trial)
                tracking=1-bin_mean(p_nontracking)
                closer=bin_mean(p_closer)
            else:
                hard=np.asarray(trial["hard_closer"],float)
                tracking=bin_mean(np.where(np.isfinite(hard),(hard>0).astype(float),np.nan))
                closer=bin_mean(np.where(np.isfinite(hard),(hard==1).astype(float),np.nan))
            association_values += [tracking,closer-state_closer_fraction*tracking]
        trial_distance=np.asarray(trial["gaze_reward_distance_deg"],float).copy()
        if distance_tracking_only:
            trial_distance[~hard_tracking_array(trial)]=np.nan
        distance=bin_mean(trial_distance)
        if distance_form=="linear": association_values += [distance-distance_center]
        elif distance_form=="quadratic":
            centered_distance=distance-distance_center
            association_values += [
                centered_distance,
                centered_distance**2-
                np.mean((finite_distance-distance_center)**2),
            ]
        elif distance_form=="spline":
            association_values += [distance-distance_center]+[
                np.maximum(distance-knot,0)-np.mean(np.maximum(finite_distance-knot,0))
                for knot in spline_knots]
        if include_target_error:
            target_error=bin_mean(trial[error_key])
            centered_error=target_error-error_center
            if target_error_form=="softplus":
                raw_softplus=np.full_like(target_error,np.nan,dtype=float)
                finite_target_error=np.isfinite(target_error)
                raw_softplus[finite_target_error]=(
                    error_softplus_scale*np.logaddexp(
                        0,(target_error[finite_target_error]
                           -error_softplus_threshold)
                        / error_softplus_scale
                    )
                )
                finite_softplus=error_softplus_scale*np.logaddexp(
                    0,(finite_error-error_softplus_threshold)
                    / error_softplus_scale
                )
                association_values += [raw_softplus-np.mean(finite_softplus)]
            else:
                association_values += [centered_error]+(
                    [centered_error**2-np.mean((finite_error-error_center)**2)]
                    if target_error_form in {"quadratic","cubic"} else []
                )+(
                    [centered_error**3-np.mean((finite_error-error_center)**3)]
                    if target_error_form=="cubic" else []
                )
            association_values += [
                np.maximum(target_error-knot,0)-
                np.mean(np.maximum(finite_error-knot,0))
                for knot in error_spline_knots
            ]
        else:
            target_error=np.full(n_bin,np.nan)
        association_observation_parts.append(pd.DataFrame({
            "reward_distance_deg":distance,
            "target_error_deg":target_error,
            "block":trial["block"],
            "trial":trial["trial"],
        }))
        association_valid=np.ones(n_bin,bool)
        if (distance_form!="none" or include_target_error) and distance_tracking_only:
            # A bin is retained only when its contributing SM3 samples are in
            # one of the two tracked-target winner states.
            tracked_fraction=bin_mean(hard_tracking_array(trial).astype(float))
            association_valid &= np.isfinite(tracked_fraction)&(tracked_fraction>=1-1e-12)
        for column,value in enumerate(association_values):
            good=np.isfinite(value);association_valid &= good
            I.extend(rows[good]);J.extend(np.full(np.sum(good),n_drift+n_position+column));V.extend(value[good])
        association_valid_parts.append(association_valid)
        event_sets=[]
        selected=events[(events.block==trial["block"])&(events.trial==trial["trial"])]
        event_sets += [selected.loc[selected.category==name,"time_sec"].to_numpy() for name in TRANSITIONS]
        event_sets += [trial["saccades"] if trial["correction_group"]==g else [] for g in groups]
        event_sets += [trial["blinks"],trial["rewards"]]
        t0=edges[0]
        for spec,(event_times,lag) in enumerate(zip(event_sets,lags)):
            for event_time in np.asarray(event_times).reshape(-1):
                onset=round((event_time-t0)/bin_sec)
                rr=onset+np.rint(lag/bin_sec).astype(int); keep=(rr>=0)&(rr<n_bin)
                I.extend((rr[keep]+total).tolist());J.extend((starts[spec]+np.flatnonzero(keep)).tolist());V.extend([1.0]*np.sum(keep))
        total += n_bin
    y=np.concatenate(y_parts);X=sparse.coo_matrix((V,(I,J)),shape=(total,n_cols)).tocsr()
    association_valid=np.concatenate(association_valid_parts) if association_valid_parts else np.ones(total,bool)
    use=np.isfinite(y)&association_valid
    if np.sum(use)<=n_unpenalized:
        raise ValueError(
            f"Only {int(np.sum(use))} usable binned observations remain for "
            f"{n_unpenalized} unpenalized terms. Check the HMM/target alignment "
            "or relax the requested sample restriction."
        )
    # A negligible diagonal term protects against an exactly rank-deficient
    # nuisance design without materially shrinking its coefficients.
    penalty=np.r_[np.full(n_unpenalized,1e-10),np.ones(n_cols-n_unpenalized)]
    beta=spsolve(X[use].T@X[use]+ridge*sparse.diags(penalty),X[use].T@y[use])
    fitted=X[use]@beta;resid=y[use]-fitted;kernels={}
    association_observations=pd.concat(
        association_observation_parts,ignore_index=True
    ).loc[use].reset_index(drop=True)
    association_observations["pupil_observed"] = y[use]
    association_observations["pupil_fitted"] = np.asarray(fitted,float)
    association_observations["residual"] = np.asarray(resid,float)
    association_start=n_drift+n_position
    for output_prefix,name_prefixes in (
        ("reward_distance",("gaze_reward_distance","distance_hinge_")),
        ("target_error",("gaze_target_error","target_error_hinge_")),
    ):
        local_indices=[
            index for index,name in enumerate(association_names)
            if name.startswith(name_prefixes)
        ]
        if local_indices:
            columns=np.asarray(local_indices,int)+association_start
            contribution=np.asarray(X[use][:,columns]@beta[columns]).ravel()
            association_observations[f"{output_prefix}_prediction"] = contribution
            association_observations[f"{output_prefix}_partial"] = resid+contribution
    for name,lag,start in zip(names,lags,starts):
        value=np.asarray(beta[start:start+len(lag)]).copy()
        if name in TRANSITIONS:
            base=(lag>=-1.5)&(lag<=-1.0)
            if np.any(base): value-=np.mean(value[base])
        kernels[name]=dict(time=lag,value=value)
    drift={}
    for i,block in enumerate(sessions): drift[block]=beta[i*(drift_order+1):(i+1)*(drift_order+1)]
    position=({g:beta[n_drift+2*i:n_drift+2*i+2] for i,g in enumerate(groups)}
              if include_eccentricity else {})
    association_beta=np.asarray(beta[n_drift+n_position:n_unpenalized],float)
    associations=dict(zip(association_names,association_beta))
    distance_curve=None
    if distance_form!="none" and len(finite_distance):
        curve_quantiles=np.asarray(distance_curve_quantiles,float).reshape(-1)
        if (curve_quantiles.size!=2 or np.any(~np.isfinite(curve_quantiles))
                or curve_quantiles[0]<0 or curve_quantiles[1]>1
                or curve_quantiles[0]>=curve_quantiles[1]):
            raise ValueError(
                "distance_curve_quantiles must be two increasing values in [0, 1]"
            )
        grid=np.linspace(*np.quantile(finite_distance,curve_quantiles),200)
        offset=2 if state_associations else 0
        centered_grid=grid-distance_center
        basis=[centered_grid]
        if distance_form=="quadratic": basis += [
            centered_grid**2-np.mean((finite_distance-distance_center)**2)
        ]
        if distance_form=="spline": basis += [
            np.maximum(grid-knot,0)-np.mean(np.maximum(finite_distance-knot,0))
            for knot in spline_knots]
        value=sum(coefficient*term for coefficient,term in zip(association_beta[offset:],basis))
        distance_curve=dict(distance_deg=grid,value=value)
    target_error_curve=None
    if include_target_error and len(finite_error):
        grid=np.linspace(np.nanpercentile(finite_error,1),np.nanpercentile(finite_error,99),200)
        error_names=(
            ["gaze_target_error_softplus"]
            if target_error_form=="softplus" else ["gaze_target_error"]
        )+(
            ["gaze_target_error_squared"]
            if target_error_form in {"quadratic","cubic"} else []
        )+(
            ["gaze_target_error_cubed"] if target_error_form=="cubic" else []
        )+[
            f"target_error_hinge_{k:.4g}" for k in error_spline_knots
        ]
        centered_grid=grid-error_center
        if target_error_form=="softplus":
            raw_softplus=error_softplus_scale*np.logaddexp(
                0,(grid-error_softplus_threshold)/error_softplus_scale
            )
            finite_softplus=error_softplus_scale*np.logaddexp(
                0,(finite_error-error_softplus_threshold)/error_softplus_scale
            )
            basis=[raw_softplus-np.mean(finite_softplus)]
        else:
            basis=[centered_grid]+(
                [centered_grid**2-np.mean((finite_error-error_center)**2)]
                if target_error_form in {"quadratic","cubic"} else []
            )+(
                [centered_grid**3-np.mean((finite_error-error_center)**3)]
                if target_error_form=="cubic" else []
            )
        basis += [
            np.maximum(grid-knot,0)-np.mean(np.maximum(finite_error-knot,0))
            for knot in error_spline_knots
        ]
        value=sum(associations[name]*term for name,term in zip(error_names,basis))
        target_error_curve=dict(error_deg=grid,value=value)
    return dict(kernels=kernels,drift=drift,groups=groups,bin_sec=bin_sec,
        ridge=ridge,n_observations=len(resid),n_parameters=int(n_cols),
        rmse=float(np.sqrt(np.mean(resid**2))),
        r_squared=float(1-np.sum(resid**2)/np.sum((y[use]-np.mean(y[use]))**2)),
        position=position,day=day,associations=associations,
        saccade_detector_config=day.get("saccade_detector_config"),
        saccade_detector_signature=day.get("saccade_detector_signature"),
        association_names=association_names,state_method=state_method,
        distance_form=distance_form,spline_knots=np.asarray(spline_knots),
        distance_curve_quantiles=tuple(np.asarray(distance_curve_quantiles,float)),
        distance_tracking_only=bool(distance_tracking_only),
        distance_center=distance_center,
        include_target_error=bool(include_target_error),
        target_error_form=target_error_form,
        target_error_spline_knots=np.asarray(error_spline_knots),
        target_error_softplus_threshold=error_softplus_threshold,
        target_error_softplus_scale=error_softplus_scale,
        target_error_center=error_center,target_error_curve=target_error_curve,
        state_closer_fraction=state_closer_fraction,
        distance_curve=distance_curve,
        association_observations=association_observations)


def plot_transition_kernels(fit):
    colors=plt.get_cmap("tab10").colors;fig,axes=plt.subplots(2,1,figsize=(7,7),sharex=True)
    panels=[(TRANSITIONS[:2],"Tracking acquisition and loss"),(TRANSITIONS[2:],"Tracked-target switches")]
    for ax,(names,title) in zip(axes,panels):
        for i,name in enumerate(names):
            k=fit["kernels"][name];ax.plot(k["time"],k["value"],lw=2,label=name.replace("_"," -> "),color=colors[i+2])
        ax.axvline(0,color="k",ls="--");ax.axhline(0,color=".5",ls=":");ax.set_title(title);ax.set_ylabel("Pupil response (SD)");ax.grid(alpha=.25);ax.legend()
    axes[-1].set_xlabel("Time from HMM transition (s)");fig.tight_layout();return fig,axes


def plot_nuisance_kernels(fit, saccade_display="groups"):
    """Plot nuisance kernels, optionally averaging calibration-group saccades."""
    saccade_display=str(saccade_display).strip().lower()
    if saccade_display not in {"groups","mean"}:
        raise ValueError("saccade_display must be groups or mean")
    fig,axes=plt.subplots(1,3,figsize=(13,3.8))
    saccade_kernels=[
        (name,k) for name,k in fit["kernels"].items()
        if name.startswith("saccade_group")
    ]
    if saccade_display=="groups":
        for name,k in saccade_kernels:
            axes[0].plot(k["time"],k["value"],lw=2,label=name)
        axes[0].set_title("Saccade onset by calibration group")
        axes[0].legend(fontsize=8)
    elif saccade_kernels:
        reference_time=np.asarray(saccade_kernels[0][1]["time"],float)
        values=[]
        for _,kernel in saccade_kernels:
            time=np.asarray(kernel["time"],float)
            if len(time)!=len(reference_time) or not np.allclose(time,reference_time):
                raise ValueError("Saccade-group kernels do not share a time grid")
            values.append(np.asarray(kernel["value"],float))
        axes[0].plot(reference_time,np.mean(values,axis=0),lw=2,color="#0072B2")
        axes[0].set_title("Saccade onset (mean across groups)")
    for ax,name,title in [(axes[1],"blink","Blink onset"),(axes[2],"reward","Reward release")]:
        k=fit["kernels"][name];ax.plot(k["time"],k["value"],lw=2);ax.set_title(title)
    for ax in axes: ax.axvline(0,color="k",ls="--");ax.axhline(0,color=".5",ls=":");ax.grid(alpha=.25);ax.set_xlabel("Time (s)");ax.set_ylabel("Pupil response (SD)")
    fig.tight_layout();return fig,axes


def plot_drift(fit, points=200):
    fig,ax=plt.subplots(figsize=(7,4));x=np.linspace(0,1,points);u=2*x-1
    for block,beta in fit["drift"].items(): ax.plot(x,sum(b*u**d for d,b in enumerate(beta)),lw=2,label=f"block {block}")
    ax.set(xlabel="Fraction of session elapsed",ylabel="Estimated slow pupil drift (SD)",title="Session-specific polynomial drift");ax.grid(alpha=.25);ax.legend();fig.tight_layout();return fig,ax


def plot_position_bias(fit, max_eccentricity=15.0, points=200):
    fig,ax=plt.subplots(figsize=(7,4));x=np.linspace(0,max_eccentricity,points)
    for group,beta in fit["position"].items(): ax.plot(x,beta[0]*x+beta[1]*x**2,lw=2,label=f"calibration group {group}")
    ax.set(xlabel="Gaze eccentricity (deg)",ylabel="Estimated pupil position bias (SD)",title="Experimental eccentricity nuisance term");ax.axhline(0,color=".5",ls=":");ax.grid(alpha=.25);ax.legend();fig.tight_layout();return fig,ax


def plot_calibration_position_models(day):
    models=day.get("calibration_models",{});fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
    for clock,model in models.items():
        table=model["fixations"];spatial=np.c_[table.xDeg,table.yDeg,table.xDeg**2,table.yDeg**2,table.xDeg*table.yDeg]
        for ax,eye in zip(axes,("right","left")):
            bias=spatial@model[eye]["spatial_beta"]
            ax.scatter(np.hypot(table.xDeg,table.yDeg),bias,s=28,alpha=.65,label=f"{clock//60:02d}:{clock%60:02d}")
    for ax,eye in zip(axes,("Right eye","Left eye")):
        ax.axhline(0,color="k",ls="--");ax.set(xlabel="Calibration eccentricity (deg)",ylabel="Estimated bias (raw units)",title=eye);ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.suptitle("EyeCal x/y quadratic position-correction models");fig.tight_layout();return fig,axes


def plot_all_terms(fit):
    position=(plot_position_bias(fit) if fit.get("position") else
              plot_calibration_position_models(fit["day"]))
    return {"transitions":plot_transition_kernels(fit),"nuisance":plot_nuisance_kernels(fit),"drift":plot_drift(fit),"position":position}


def fit_pupil_deconvolution_range(
    data_root, prediction_root, animal, date_from, date_to=None, *,
    estimation_unit="session", min_trials=20,
    unit_weighting="equal", n_jobs=12,
    pupil_normalization="session", position_correction="calibration",
    background_noise_gt=0.0,
    detector="remodnav", remodnav_settings=None, legacy_settings=None,
    prepare_kwargs=None, fit_kwargs=None,
    cache_dir=None, use_cache=True, update_cache=True,
    cache_compress=1, force_cache_refresh=False,
):
    """Fit pupil-transition kernels across a date range.

    By default, every experimental session is fitted independently. This makes
    the sampling unit for uncertainty a session rather than an event or day.
    Set ``estimation_unit='day'`` to fit one model per day instead.
    ``background_noise_gt=0`` restricts all pupil and prediction terms to
    strictly positive-background trials.
    Empty date_to (None, empty string or whitespace) loads through the newest
    available experimental date, resolving the bound anew on each call.
    """
    animal = _animal(animal)
    root = Path(data_root).expanduser()
    date_from, date_to = sessionio.resolve_date_range(
        root, animal, date_from, date_to, source_folder="experimental")
    lower = pd.Timestamp(_date(date_from))
    upper = pd.Timestamp(_date(date_to))
    if lower > upper:
        raise ValueError("date_from must be earlier than or equal to date_to")
    estimation_unit = str(estimation_unit).strip().lower()
    if estimation_unit not in {"session", "day"}:
        raise ValueError("estimation_unit must be 'session' or 'day'")
    unit_weighting = str(unit_weighting).strip().lower()
    if unit_weighting not in {"equal", "trials", "observations"}:
        raise ValueError("unit_weighting must be equal, trials, or observations")
    if not isinstance(n_jobs,(int,np.integer)) or int(n_jobs)==0:
        raise ValueError("n_jobs must be a nonzero integer")
    n_jobs=int(n_jobs)
    prepare_kwargs = dict(prepare_kwargs or {})
    fit_kwargs = dict(fit_kwargs or {})
    prepare_kwargs.setdefault("pupil_normalization", pupil_normalization)
    prepare_kwargs.setdefault("position_correction", position_correction)
    prepare_kwargs.setdefault("background_noise_gt", background_noise_gt)
    prepare_kwargs.setdefault("detector", detector)
    prepare_kwargs.setdefault("remodnav_settings", remodnav_settings)
    prepare_kwargs.setdefault("legacy_settings", legacy_settings)
    resolved_legacy = dict(speed_threshold=30., min_amplitude=1.,
                           min_duration=.008, max_duration=5., smooth_samples=5)
    resolved_legacy.update(dict(prepare_kwargs.get("legacy_settings") or {}))
    detector_config = cops_eye.saccade_detector_config(prepare_kwargs["detector"],
        remodnav_settings=prepare_kwargs["remodnav_settings"], legacy_settings=resolved_legacy)
    detector_signature = cops_eye.saccade_detector_signature(prepare_kwargs["detector"],
        remodnav_settings=prepare_kwargs["remodnav_settings"], legacy_settings=resolved_legacy)
    cache_root=(Path(cache_dir).expanduser() if cache_dir is not None else None)
    use_cache=bool(use_cache and cache_root is not None)
    update_cache=bool(update_cache and cache_root is not None)
    prepare_cache_key=_pupil_prepare_cache_key(animal,prepare_kwargs,detector_signature)
    fit_cache_key=_cache_hash(dict(
        schema=PUPIL_CACHE_SCHEMA,stage="fit",animal=animal,
        estimation_unit=estimation_unit,min_trials=int(min_trials),
        fit_kwargs=fit_kwargs,prepare_cache_key=prepare_cache_key,
    ))

    animal_folder = root / animal
    dates = []
    for folder in animal_folder.iterdir() if animal_folder.is_dir() else []:
        if not folder.is_dir():
            continue
        try:
            value = pd.Timestamp(_date(folder.name))
        except Exception:
            continue
        if lower <= value <= upper and (folder / "experimental").is_dir():
            dates.append(folder.name)
    dates.sort(key=lambda value: pd.Timestamp(_date(value)))
    if not dates:
        raise ValueError("No experimental dates were found in the requested range")

    def process_date(date_index, date):
        date_units,date_report=[],[]
        date = _date(date)
        print(f"[pupil {date_index}/{len(dates)}] {animal} {date}")
        try:
            raw_paths=sessionio.list_session_files(data_root,animal,date)
            prediction_path=_prediction_path(prediction_root,animal,date)
            day_folder=Path(data_root)/animal/date
            calibration_paths=sorted(day_folder.rglob("*.EyeCal.mat"))
            source_signature=_file_signature(
                list(raw_paths)+[prediction_path]+calibration_paths
            )
            prepared_path=(cache_root/"prepared"/animal/date/
                           f"prepared_{prepare_cache_key}.joblib"
                           if cache_root is not None else None)
            prepared=None
            if use_cache and not force_cache_refresh and prepared_path.is_file():
                try:
                    cached=joblib.load(prepared_path)
                    if (cached.get("schema")==PUPIL_CACHE_SCHEMA and
                            cached.get("source_signature")==source_signature):
                        prepared=cached["prepared"]
                        print(f"  loaded prepared cache: {prepared_path.name}")
                except Exception as exc:
                    print(f"  ignored unreadable prepared cache: {type(exc).__name__}")
            if prepared is None:
                print(f"  preparing {date} from source files")
                prepared = prepare_pupil_day(
                    data_root, prediction_root, animal, date, **prepare_kwargs
                )
                if update_cache:
                    _cache_dump(dict(schema=PUPIL_CACHE_SCHEMA,
                                     source_signature=source_signature,
                                     prepared=prepared),prepared_path,cache_compress)
                    print(f"  saved prepared cache: {prepared_path.name}")
        except Exception as exc:
            date_report.append(dict(date=date, block=np.nan, status="prepare_failed",
                                    n_trials=0, error=f"{type(exc).__name__}: {exc}"))
            print(f"  prepare failed: {type(exc).__name__}: {exc}")
            return date_units,date_report
        if estimation_unit == "day":
            candidates = [("day", prepared)]
        else:
            candidates = []
            for block in sorted({trial["block"] for trial in prepared["trials"]}):
                trials = [trial for trial in prepared["trials"] if trial["block"] == block]
                events = prepared["events"].loc[prepared["events"].block == block].copy()
                subset = dict(prepared)
                subset.update(trials=trials, events=events,
                              normalization_scales={block: prepared["normalization_scales"].get(block)})
                candidates.append((int(block), subset))
        def fit_candidate(block, subset):
            n_trials = len({(trial["block"], trial["trial"]) for trial in subset["trials"]})
            if n_trials < int(min_trials):
                return None,dict(date=date, block=block, status="too_few_trials",
                                 n_trials=n_trials, error="")
            try:
                unit_token=(f"block{block}" if block!="day" else "day")
                fit_path=(cache_root/"fits"/animal/date/
                          f"{unit_token}_{fit_cache_key}.joblib"
                          if cache_root is not None else None)
                fitted=None
                if use_cache and not force_cache_refresh and fit_path.is_file():
                    try:
                        cached=joblib.load(fit_path)
                        if (cached.get("schema")==PUPIL_CACHE_SCHEMA and
                                cached.get("source_signature")==source_signature and
                                cached.get("n_trials")==n_trials):
                            fitted=dict(cached["fit"])
                            fitted["day"]=subset
                    except Exception as exc:
                        print(f"  ignored unreadable fit cache {block}: {type(exc).__name__}")
                # Prevent BLAS/OpenMP oversubscription: n_jobs controls the
                # outer day fits, so each fit gets one numerical-library thread.
                if fitted is None:
                    with threadpool_limits(limits=1):
                        fitted = fit_pupil_deconvolution(subset, **fit_kwargs)
                    if update_cache:
                        cached_fit=dict(fitted);cached_fit.pop("day",None)
                        _cache_dump(dict(schema=PUPIL_CACHE_SCHEMA,
                                         source_signature=source_signature,
                                         n_trials=n_trials,fit=cached_fit),
                                    fit_path,cache_compress)
                    status="fitted"
                else:
                    status="fit_cache"
                unit_id = f"{animal}_{date}_block{block}" if block != "day" else f"{animal}_{date}"
                unit=dict(unit_id=unit_id, date=date, block=block,
                          n_trials=n_trials,n_observations=fitted["n_observations"],fit=fitted)
                row=dict(date=date, block=block, status=status,n_trials=n_trials,error="")
                return unit,row
            except Exception as exc:
                return None,dict(date=date, block=block, status="fit_failed",
                                 n_trials=n_trials,error=f"{type(exc).__name__}: {exc}")
        # Raw days are loaded sequentially; only the independent session fits
        # within the currently prepared day run concurrently.
        session_workers=min(abs(n_jobs),len(candidates)) if n_jobs>0 else n_jobs
        fitted_candidates=(
            [fit_candidate(block,subset) for block,subset in candidates]
            if session_workers==1 else
            Parallel(n_jobs=session_workers,prefer="threads")(
                delayed(fit_candidate)(block,subset) for block,subset in candidates
            )
        )
        for unit,row in fitted_candidates:
            date_report.append(row)
            if unit is not None:
                date_units.append(unit)
                action=("loaded fit cache" if row["status"]=="fit_cache" else "fitted")
                print(f"  {action} {row['block']}: {row['n_trials']} trials")
            elif row["status"]=="fit_failed":
                print(f"  {row['block']} failed: {row['error']}")
        return date_units,date_report

    date_results=[process_date(index,date) for index,date in enumerate(dates,1)]
    unit_fits=[unit for units,_ in date_results for unit in units]
    report=[row for _,rows_for_date in date_results for row in rows_for_date]
    if not unit_fits:
        raise ValueError("No date/session units produced a usable pupil fit")

    rows = []
    for unit in unit_fits:
        for transition in TRANSITIONS:
            kernel = unit["fit"]["kernels"][transition]
            rows.extend(dict(
                unit_id=unit["unit_id"], date=unit["date"], block=unit["block"],
                n_trials=unit["n_trials"], n_observations=unit["n_observations"],
                transition=transition,
                time=float(time), value=float(value),
            ) for time, value in zip(kernel["time"], kernel["value"]))
    kernels = pd.DataFrame(rows)
    weight_column = {"equal": None, "trials": "n_trials",
                     "observations": "n_observations"}[unit_weighting]
    summary = _curve_summary(kernels, ["transition"], weight_column)
    return dict(
        schema="pupil-transition-range-v1", animal=animal,
        date_from=lower.strftime("%Y.%m.%d"), date_to=upper.strftime("%Y.%m.%d"),
        estimation_unit=estimation_unit, unit_weighting=unit_weighting,
        unit_fits=unit_fits,
        kernels=kernels, summary=summary, report=pd.DataFrame(report),
        config=dict(min_trials=int(min_trials), unit_weighting=unit_weighting,n_jobs=n_jobs,
                    parallel_axis="sessions_within_day",
                    pupil_normalization=pupil_normalization,
                    position_correction=position_correction,
                    saccade_detector_config=detector_config,
                    saccade_detector_signature=detector_signature,
                    prepare_kwargs=prepare_kwargs, fit_kwargs=fit_kwargs,
                    cache_dir=str(cache_root) if cache_root is not None else None,
                    use_cache=use_cache,update_cache=update_cache,
                    cache_compress=cache_compress,
                    force_cache_refresh=bool(force_cache_refresh),
                    prepare_cache_key=prepare_cache_key,
                    fit_cache_key=fit_cache_key),
    )


def plot_transition_kernels_range(
    result, uncertainty="ci95", show_units=False, colors=None,
):
    """Plot mean kernels and uncertainty across independently fitted units."""
    uncertainty = str(uncertainty).strip().lower()
    if uncertainty not in {"ci95", "sem", "sd", "none"}:
        raise ValueError("uncertainty must be ci95, sem, sd, or none")
    transition_colors = dict(DEFAULT_TRANSITION_COLORS)
    if colors is not None:
        unknown = set(colors).difference(TRANSITIONS)
        if unknown:
            raise ValueError(
                f"Unknown transition color key(s): {sorted(unknown)}"
            )
        transition_colors.update(colors)
    figure, axes = plt.subplots(2, 1, figsize=(7, 7), sharex=True)
    panels = [(TRANSITIONS[:2], "Tracking acquisition and loss"),
              (TRANSITIONS[2:], "Tracked-target switches")]
    raw, summary = result["kernels"], result["summary"]
    for axis, (names, title) in zip(axes, panels):
        for name in names:
            color = transition_colors[name]
            if show_units:
                for _, unit in raw.loc[raw.transition == name].groupby("unit_id"):
                    axis.plot(unit.time, unit.value, color=color, alpha=.10, lw=.8)
            selected = summary.loc[summary.transition == name].sort_values("time")
            axis.plot(selected.time, selected["mean"], color=color, lw=2.3,
                      label=TRANSITION_LABELS[name])
            if uncertainty != "none":
                width = selected[uncertainty].fillna(0).to_numpy(float)
                mean = selected["mean"].to_numpy(float)
                axis.fill_between(selected.time.to_numpy(float), mean-width, mean+width,
                                  color=color, alpha=.20, linewidth=0)
        axis.axvline(0, color="k", ls="--")
        axis.axhline(0, color=".5", ls=":")
        axis.set_title(title); axis.set_ylabel("Pupil response (SD)")
        axis.grid(alpha=.25); axis.legend()
    axes[-1].set_xlabel("Time from HMM transition (s)")
    n_units = raw.unit_id.nunique()
    figure.suptitle(f"Mean across {n_units} independently fitted {result['estimation_unit']} units"
                    f" ({result.get('unit_weighting', 'equal')} weighting; shading: {uncertainty})")
    figure.tight_layout()
    return figure, axes


def _curve_summary(table, group_columns, weight_column=None):
    """Summarize curves using weighted between-unit variability when requested."""
    rows = []
    keys = group_columns + ["time"]
    for key, selected in table.groupby(keys, sort=True, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        value = selected["value"].to_numpy(float)
        weight = (np.ones(len(selected)) if weight_column is None
                  else selected[weight_column].to_numpy(float))
        valid = np.isfinite(value) & np.isfinite(weight) & (weight > 0)
        value, weight = value[valid], weight[valid]
        n = len(value); total = np.sum(weight)
        mean = np.sum(weight*value)/total if n else np.nan
        effective_n = total**2/np.sum(weight**2) if n else 0.0
        denominator = total - np.sum(weight**2)/total if n and total > 0 else np.nan
        variance = (np.sum(weight*(value-mean)**2)/denominator
                    if n > 1 and denominator > 0 else np.nan)
        sd = np.sqrt(variance); sem = sd/np.sqrt(effective_n) if effective_n > 0 else np.nan
        row = dict(zip(keys, key)); row.update(
            mean=mean, sd=sd, sem=sem, n_units=n,
            effective_n=effective_n, total_weight=total,
        )
        rows.append(row)
    summary = pd.DataFrame(rows)
    critical = student_t.ppf(0.975, np.maximum(summary.effective_n - 1, 1))
    summary["ci95"] = critical * summary["sem"]
    return summary


def _unit_weight(unit, result):
    mode = result.get("unit_weighting", "equal")
    if mode == "trials":
        return float(unit["n_trials"])
    if mode == "observations":
        return float(unit["n_observations"])
    return 1.0


def _plot_curve_with_uncertainty(axis, raw, summary, color, uncertainty,
                                 label=None, show_units=False):
    if show_units:
        for _, unit in raw.groupby("unit_id"):
            axis.plot(unit.time, unit.value, color=color, alpha=.10, lw=.8)
    summary = summary.sort_values("time")
    axis.plot(summary.time, summary["mean"], color=color, lw=2.3, label=label)
    if uncertainty != "none":
        width = summary[uncertainty].fillna(0).to_numpy(float)
        mean = summary["mean"].to_numpy(float)
        axis.fill_between(summary.time.to_numpy(float), mean-width, mean+width,
                          color=color, alpha=.20, linewidth=0)


def plot_nuisance_kernels_range(result, uncertainty="ci95", show_units=False,
                                sharey=True):
    """Plot saccade, blink, and reward kernels with between-unit uncertainty.

    Set ``sharey=False`` to scale each nuisance-kernel panel independently.
    """
    uncertainty = str(uncertainty).strip().lower()
    if uncertainty not in {"ci95", "sem", "sd", "none"}:
        raise ValueError("uncertainty must be ci95, sem, sd, or none")
    rows = []
    for unit in result["unit_fits"]:
        kernels = unit["fit"]["kernels"]
        saccade_names = [name for name in kernels if name.startswith("saccade_group")]
        for category, names in (("saccade", saccade_names),
                                ("blink", ["blink"]), ("reward", ["reward"])):
            # A session normally has one correction group. If a day-level unit
            # has several, retain each group as a separate fitted curve.
            for curve_index, name in enumerate(names):
                kernel = kernels[name]
                curve_id = unit["unit_id"] if len(names) == 1 else f"{unit['unit_id']}_{curve_index}"
                rows.extend(dict(unit_id=curve_id, category=category,
                                 unit_weight=_unit_weight(unit, result),
                                 time=float(time), value=float(value))
                            for time, value in zip(kernel["time"], kernel["value"]))
    raw = pd.DataFrame(rows)
    summary = _curve_summary(raw, ["category"], "unit_weight")
    figure, axes = plt.subplots(1, 3, figsize=(12.5, 3.9), sharey=sharey)
    colors = {"saccade": "#0072B2", "blink": "#D55E00", "reward": "#009E73"}
    titles = {"saccade": "Saccade onset", "blink": "Blink onset", "reward": "Reward release"}
    for axis, category in zip(axes, ("saccade", "blink", "reward")):
        selected_raw = raw.loc[raw.category == category]
        selected_summary = summary.loc[summary.category == category]
        _plot_curve_with_uncertainty(axis, selected_raw, selected_summary,
                                     colors[category], uncertainty,
                                     show_units=show_units)
        axis.axvline(0, color="k", ls="--"); axis.axhline(0, color=".5", ls=":")
        axis.set_title(titles[category]); axis.set_xlabel("Time from event (s)")
        axis.grid(alpha=.25)
    for axis in axes[:1] if sharey else axes:
        axis.set_ylabel("Pupil response (SD)")
    figure.suptitle(f"Nuisance kernels across {raw.unit_id.nunique()} fitted curves"
                    f" (shading: {uncertainty})")
    figure.tight_layout()
    return figure, axes, raw, summary


def plot_drift_range(result, uncertainty="ci95", show_units=False, points=200):
    """Plot the average normalized session drift and between-session uncertainty."""
    uncertainty = str(uncertainty).strip().lower()
    if uncertainty not in {"ci95", "sem", "sd", "none"}:
        raise ValueError("uncertainty must be ci95, sem, sd, or none")
    fraction = np.linspace(0, 1, int(points)); centered = 2*fraction-1
    rows = []
    for unit in result["unit_fits"]:
        for block, beta in unit["fit"]["drift"].items():
            value = sum(coefficient * centered**degree
                        for degree, coefficient in enumerate(beta))
            curve_id = f"{unit['unit_id']}_block{block}"
            rows.extend(dict(unit_id=curve_id, unit_weight=_unit_weight(unit, result),
                             time=float(time), value=float(y))
                        for time, y in zip(fraction, value))
    raw = pd.DataFrame(rows); summary = _curve_summary(raw, [], "unit_weight")
    figure, axis = plt.subplots(figsize=(7, 4.2))
    _plot_curve_with_uncertainty(axis, raw, summary, "#6A3D9A", uncertainty,
                                 show_units=show_units)
    axis.axhline(0, color=".5", ls=":")
    axis.set(xlabel="Fraction of session elapsed",
             ylabel="Estimated slow pupil drift (SD)",
             title=f"Session drift (shading: {uncertainty})")
    axis.grid(alpha=.25); figure.tight_layout()
    return figure, axis, raw, summary


def plot_position_bias_range(result, uncertainty="ci95", show_units=False,
                             max_eccentricity=15.0, points=200):
    """Plot experimental eccentricity terms when those regressors were fitted."""
    uncertainty = str(uncertainty).strip().lower()
    if uncertainty not in {"ci95", "sem", "sd", "none"}:
        raise ValueError("uncertainty must be ci95, sem, sd, or none")
    eccentricity = np.linspace(0, float(max_eccentricity), int(points)); rows = []
    for unit in result["unit_fits"]:
        for group, beta in unit["fit"].get("position", {}).items():
            value = beta[0]*eccentricity + beta[1]*eccentricity**2
            curve_id = f"{unit['unit_id']}_group{group}"
            rows.extend(dict(unit_id=curve_id, unit_weight=_unit_weight(unit, result),
                             time=float(time), value=float(y))
                        for time, y in zip(eccentricity, value))
    if not rows:
        raise ValueError("No eccentricity terms were fitted; set include_eccentricity=True")
    raw = pd.DataFrame(rows); summary = _curve_summary(raw, [], "unit_weight")
    figure, axis = plt.subplots(figsize=(7, 4.2))
    _plot_curve_with_uncertainty(axis, raw, summary, "#CC79A7", uncertainty,
                                 show_units=show_units)
    axis.axhline(0, color=".5", ls=":")
    axis.set(xlabel="Gaze eccentricity (deg)",
             ylabel="Estimated pupil position bias (SD)",
             title=f"Experimental eccentricity term (shading: {uncertainty})")
    axis.grid(alpha=.25); figure.tight_layout()
    return figure, axis, raw, summary


def fit_pupil_state_associations_range(
    data_root, prediction_root, animal, date_from, date_to=None, *,
    estimation_unit="session", unit_weighting="observations",
    min_trials=20, pupil_normalization="session", n_jobs=12,
    position_correction="calibration", state_method="soft",
    distance_form="spline", prepare_kwargs=None, fit_kwargs=None,
):
    """Fit adjusted pupil means by HMM state and gaze-to-reward distance."""
    fit_kwargs=dict(fit_kwargs or {})
    fit_kwargs.update(state_associations=True, state_method=state_method,
                      distance_form=distance_form)
    result=fit_pupil_deconvolution_range(
        data_root,prediction_root,animal,date_from,date_to,
        estimation_unit=estimation_unit,unit_weighting=unit_weighting,
        n_jobs=n_jobs,
        min_trials=min_trials,pupil_normalization=pupil_normalization,
        position_correction=position_correction,
        prepare_kwargs=prepare_kwargs,fit_kwargs=fit_kwargs,
    )
    state_rows=[];curve_rows=[]
    for unit in result["unit_fits"]:
        fit=unit["fit"];association=fit["associations"]
        weight=_unit_weight(unit,result)
        tracking=association["tracking"];closer_effect=association["tracked_closer"]
        closer_fraction=fit["state_closer_fraction"]
        u=np.linspace(-1,1,501)
        block_baselines=[np.mean(sum(coef*u**degree for degree,coef in enumerate(beta)))
                         for beta in fit["drift"].values()]
        baseline=float(np.mean(block_baselines))
        means={
            "nontracking":baseline,
            "tracking":baseline+tracking,
            "tracking_farther":baseline+tracking-closer_fraction*closer_effect,
            "tracking_closer":baseline+tracking+(1-closer_fraction)*closer_effect,
        }
        for state,value in means.items():
            state_rows.append(dict(unit_id=unit["unit_id"],date=unit["date"],
                                   block=unit["block"],state=state,value=value,
                                   n_trials=unit["n_trials"],
                                   n_observations=unit["n_observations"],unit_weight=weight))
        state_rows.extend([
            dict(unit_id=unit["unit_id"],date=unit["date"],block=unit["block"],
                 state="tracking_minus_nontracking",value=tracking,
                 n_trials=unit["n_trials"],n_observations=unit["n_observations"],unit_weight=weight),
            dict(unit_id=unit["unit_id"],date=unit["date"],block=unit["block"],
                 state="closer_minus_farther",value=closer_effect,
                 n_trials=unit["n_trials"],n_observations=unit["n_observations"],unit_weight=weight),
        ])
        curve=fit.get("distance_curve")
        if curve is not None:
            curve_rows.extend(dict(unit_id=unit["unit_id"],distance_deg=float(x),
                                   value=float(y),unit_weight=weight)
                              for x,y in zip(curve["distance_deg"],curve["value"]))
    states=pd.DataFrame(state_rows)
    state_summary=_curve_summary(
        states.rename(columns={"state":"curve","value":"value"}).assign(time=0.),
        ["curve"],"unit_weight",
    ).drop(columns="time").rename(columns={"curve":"state"})
    distance_curves=pd.DataFrame(curve_rows)
    distance_summary=pd.DataFrame()
    if not distance_curves.empty:
        lower=max(group.distance_deg.min() for _,group in distance_curves.groupby("unit_id"))
        upper=min(group.distance_deg.max() for _,group in distance_curves.groupby("unit_id"))
        grid=np.linspace(lower,upper,200)
        aligned=[]
        for unit_id,group in distance_curves.groupby("unit_id"):
            group=group.sort_values("distance_deg")
            aligned.extend(dict(unit_id=unit_id,time=float(x),value=float(y),
                                unit_weight=float(group.unit_weight.iloc[0]))
                           for x,y in zip(grid,np.interp(grid,group.distance_deg,group.value)))
        distance_curves=pd.DataFrame(aligned).rename(columns={"time":"distance_deg"})
        distance_summary=_curve_summary(
            distance_curves.rename(columns={"distance_deg":"time"}),[],"unit_weight"
        ).rename(columns={"time":"distance_deg"})
    result.update(state_estimates=states,state_summary=state_summary,
                  distance_curves=distance_curves,distance_summary=distance_summary,
                  schema="pupil-state-association-range-v1")
    return result


def plot_pupil_state_associations(result, uncertainty="ci95", show_units=True):
    """Plot adjusted state means, state contrasts, and distance association."""
    uncertainty=str(uncertainty).strip().lower()
    if uncertainty not in {"ci95","sem","sd","none"}:
        raise ValueError("uncertainty must be ci95, sem, sd, or none")
    figure,axes=plt.subplots(1,3,figsize=(14,4.3),constrained_layout=True)
    states=result["state_estimates"];summary=result["state_summary"].set_index("state")
    panels=[(["nontracking","tracking"],["Nontracking","Tracking"],"Adjusted state means"),
            (["tracking_farther","tracking_closer"],["Farther","Closer"],"Conditional on tracking")]
    colors=[("#999999","#009E73"),("#0072B2","#D55E00")]
    for axis,(names,labels,title),palette in zip(axes[:2],panels,colors):
        for position,(name,label,color) in enumerate(zip(names,labels,palette)):
            row=summary.loc[name];width=0 if uncertainty=="none" else row[uncertainty]
            axis.bar(position,row["mean"],color=color,alpha=.72)
            axis.errorbar(position,row["mean"],yerr=width,fmt="none",color="k",capsize=4)
            if show_units:
                values=states.loc[states.state==name,"value"].to_numpy(float)
                jitter=np.linspace(-.09,.09,len(values)) if len(values)>1 else np.zeros(len(values))
                axis.scatter(position+jitter,values,s=18,color="k",alpha=.25,zorder=3)
        axis.set_xticks(range(2),labels);axis.set_title(title);axis.set_ylabel("Adjusted pupil size (session SD)")
        axis.grid(axis="y",alpha=.2)
    distance=result["distance_summary"]
    if not distance.empty:
        x=distance.distance_deg.to_numpy(float);mean=distance["mean"].to_numpy(float)
        axes[2].plot(x,mean,color="#6A3D9A",lw=2.3)
        if uncertainty!="none":
            width=distance[uncertainty].fillna(0).to_numpy(float)
            axes[2].fill_between(x,mean-width,mean+width,color="#6A3D9A",alpha=.2)
        if show_units:
            for _,unit in result["distance_curves"].groupby("unit_id"):
                axes[2].plot(unit.distance_deg,unit.value,color="#6A3D9A",alpha=.08,lw=.7)
        axes[2].axhline(0,color=".5",ls=":")
        axes[2].set(xlabel="Gaze-to-reward distance (deg)",
                    ylabel="Adjusted pupil contribution (session SD)",
                    title=f"Distance association ({result['unit_fits'][0]['fit']['distance_form']})")
        axes[2].grid(alpha=.2)
    figure.suptitle(f"{result['estimation_unit'].capitalize()} estimates; "
                    f"{result['unit_weighting']} weighting; shading/error bars: {uncertainty}")
    return figure,axes


def fit_separate_pupil_association_models(
    prepared_range, *, state_method="soft", distance_form="spline",
    distance_tracking_only=True, include_target_error=True,
    target_error_form="linear",
    distance_coverage="variable", min_distance_coverage_fraction=.70,
    distance_curve_quantiles=(0.0, .99),
    unit_weighting="observations", n_jobs=12, fit_kwargs=None,
):
    """Refit separate state-only and distance-only models on prepared units.

    ``prepared_range`` is normally the existing ``range_fit`` result. Its
    corrected/preprocessed trial data are reused, avoiding another raw-data load.
    Both models retain the same transition and nuisance FIR regressors.
    """
    if not prepared_range.get("unit_fits"):
        raise ValueError("prepared_range contains no fitted/prepared units")
    unit_weighting=str(unit_weighting).strip().lower()
    if unit_weighting not in {"equal","trials","observations"}:
        raise ValueError("unit_weighting must be equal, trials, or observations")
    if not isinstance(n_jobs,(int,np.integer)) or int(n_jobs)==0:
        raise ValueError("n_jobs must be a nonzero integer")
    target_error_form=str(target_error_form).strip().lower()
    if target_error_form not in {
        "linear","quadratic","cubic","softplus","spline"
    }:
        raise ValueError(
            "target_error_form must be linear, quadratic, cubic, softplus, "
            "or spline"
        )
    distance_coverage=str(distance_coverage).strip().lower()
    if distance_coverage not in {"variable","common"}:
        raise ValueError("distance_coverage must be variable or common")
    min_distance_coverage_fraction=float(min_distance_coverage_fraction)
    if not 0 < min_distance_coverage_fraction <= 1:
        raise ValueError("min_distance_coverage_fraction must be in (0, 1]")
    common=dict(prepared_range.get("config",{}).get("fit_kwargs",{}))
    common.update(dict(fit_kwargs or {}))
    common.setdefault("distance_curve_quantiles", distance_curve_quantiles)
    for name in ("state_associations","state_method","distance_form",
                 "distance_tracking_only","include_target_error",
                 "target_error_form"):
        common.pop(name,None)

    # Validate in the caller before launching worker threads. This turns stale
    # notebook objects into an actionable message instead of a RemoteTraceback.
    missing=[]
    for source in prepared_range["unit_fits"]:
        for trial in source["fit"]["day"]["trials"]:
            has_tracking=("p_nontracking" in trial or
                          ("p_left" in trial and "p_right" in trial))
            if not has_tracking or "p_closer" not in trial:
                missing.append(source["unit_id"])
                break
    if missing:
        examples=", ".join(map(str,missing[:3]))
        raise ValueError(
            "The existing range_fit was prepared before SM3 state probabilities "
            f"were retained (affected unit(s): {examples}). Reload pup_trans and "
            "re-run the fit_pupil_deconvolution_range cell once; the separate "
            "state and distance models can then reuse that refreshed object."
        )
    if include_target_error:
        error_key=("gaze_tracked_target_error_deg" if distance_tracking_only
                   else "gaze_nearest_target_error_deg")
        stale=[]
        for source in prepared_range["unit_fits"]:
            values=[np.asarray(trial.get(error_key,[]),float)
                    for trial in source["fit"]["day"]["trials"]]
            if not values or not any(np.any(np.isfinite(value)) for value in values):
                stale.append(source["unit_id"])
        if stale:
            examples=", ".join(map(str,stale[:3]))
            raise ValueError(
                "The existing range_fit has no usable tracked-target error "
                f"samples (affected unit(s): {examples}). Reload pup_trans and "
                "re-run fit_pupil_deconvolution_range once before fitting the "
                "separate association models."
            )

    def fit_unit(source):
        day=source["fit"]["day"]
        with threadpool_limits(limits=1):
            state_fit=fit_pupil_deconvolution(
                day,**common,state_associations=True,
                state_method=state_method,distance_form="none",
            )
            distance_fit=fit_pupil_deconvolution(
                day,**common,state_associations=False,
                state_method=state_method,distance_form=distance_form,
                distance_tracking_only=distance_tracking_only,
                include_target_error=include_target_error,
                target_error_form=target_error_form,
            )
        base={key:source[key] for key in ("unit_id","date","block","n_trials")}
        return base|{"state_fit":state_fit,"distance_fit":distance_fit}

    sources=prepared_range["unit_fits"];units=[]
    for date in dict.fromkeys(source["date"] for source in sources):
        date_sources=[source for source in sources if source["date"]==date]
        workers=min(abs(int(n_jobs)),len(date_sources)) if int(n_jobs)>0 else int(n_jobs)
        date_units=([fit_unit(source) for source in date_sources] if workers==1 else
                    Parallel(n_jobs=workers,prefer="threads")(
                        delayed(fit_unit)(source) for source in date_sources))
        units.extend(date_units)

    def weight(unit,model_name):
        if unit_weighting=="trials": return float(unit["n_trials"])
        if unit_weighting=="observations": return float(unit[model_name]["n_observations"])
        return 1.0

    state_rows=[]
    for unit in units:
        fit=unit["state_fit"];association=fit["associations"]
        tracking=association["tracking"];closer_effect=association["tracked_closer"]
        q=fit["state_closer_fraction"];u=np.linspace(-1,1,501)
        baseline=float(np.mean([
            np.mean(sum(coef*u**degree for degree,coef in enumerate(beta)))
            for beta in fit["drift"].values()
        ]))
        estimates={
            "nontracking":baseline,
            "tracking":baseline+tracking,
            "tracking_farther":baseline+tracking-q*closer_effect,
            "tracking_closer":baseline+tracking+(1-q)*closer_effect,
            "tracking_minus_nontracking":tracking,
            "closer_minus_farther":closer_effect,
        }
        for state,value in estimates.items():
            state_rows.append(dict(
                unit_id=unit["unit_id"],date=unit["date"],block=unit["block"],
                state=state,value=value,n_trials=unit["n_trials"],
                n_observations=fit["n_observations"],unit_weight=weight(unit,"state_fit"),
            ))
    state_estimates=pd.DataFrame(state_rows)
    state_summary=_curve_summary(
        state_estimates.rename(columns={"state":"curve"}).assign(time=0.),
        ["curve"],"unit_weight",
    ).drop(columns="time").rename(columns={"curve":"state"})
    test_rows=[]
    for contrast,first,second in (
        ("tracking_minus_nontracking","nontracking","tracking"),
        ("closer_minus_farther","tracking_farther","tracking_closer"),
    ):
        paired=(state_estimates[state_estimates.state.isin([first,second])]
                .pivot(index="unit_id",columns="state",values="value")
                .dropna(subset=[first,second]))
        difference=(paired[second]-paired[first]).to_numpy(float)
        n=len(difference);mean=float(np.mean(difference)) if n else np.nan
        sd=float(np.std(difference,ddof=1)) if n>1 else np.nan
        t_value=(mean/(sd/np.sqrt(n)) if n>1 and np.isfinite(sd) and sd>0
                 else np.nan)
        p_value=(float(2*student_t.sf(abs(t_value),n-1))
                 if np.isfinite(t_value) else np.nan)
        test_rows.append(dict(contrast=contrast,n_units=n,mean_difference=mean,
                              t=t_value,df=n-1 if n else np.nan,p_value=p_value))
    state_tests=pd.DataFrame(test_rows)

    raw_curve_rows=[]
    for unit in units:
        curve=unit["distance_fit"].get("distance_curve")
        if curve is None: continue
        raw_curve_rows.extend(dict(
            unit_id=unit["unit_id"],distance_deg=float(x),value=float(y),
            unit_weight=weight(unit,"distance_fit"),
        ) for x,y in zip(curve["distance_deg"],curve["value"]))
    raw_distance_curves=pd.DataFrame(raw_curve_rows)
    distance_curves=pd.DataFrame();distance_summary=pd.DataFrame()
    if not raw_distance_curves.empty:
        groups=list(raw_distance_curves.groupby("unit_id"))
        if distance_coverage=="common":
            lower=max(group.distance_deg.min() for _,group in groups)
            upper=min(group.distance_deg.max() for _,group in groups)
        else:
            lower=min(group.distance_deg.min() for _,group in groups)
            upper=max(group.distance_deg.max() for _,group in groups)
        grid=np.linspace(lower,upper,300);aligned=[]
        for unit_id,group in groups:
            group=group.sort_values("distance_deg")
            supported=(grid>=group.distance_deg.min())&(grid<=group.distance_deg.max())
            local_grid=grid[supported]
            aligned.extend(dict(unit_id=unit_id,distance_deg=float(x),value=float(y),
                                unit_weight=float(group.unit_weight.iloc[0]))
                           for x,y in zip(local_grid,np.interp(
                               local_grid,group.distance_deg,group.value)))
        distance_curves=pd.DataFrame(aligned)
        distance_summary=_curve_summary(
            distance_curves.rename(columns={"distance_deg":"time"}),[],"unit_weight"
        ).rename(columns={"time":"distance_deg"})
        distance_summary["coverage_fraction"]=(
            distance_summary.n_units/len(groups)
        )
        minimum_units=max(1,int(np.ceil(
            min_distance_coverage_fraction*len(groups)
        )))
        distance_summary=distance_summary.loc[
            distance_summary.n_units>=minimum_units
        ].reset_index(drop=True)
        supported_grid=set(distance_summary.distance_deg)
        distance_curves=distance_curves.loc[
            distance_curves.distance_deg.isin(supported_grid)
        ].reset_index(drop=True)
    raw_error_rows=[]
    for unit in units:
        curve=unit["distance_fit"].get("target_error_curve")
        if curve is None: continue
        raw_error_rows.extend(dict(
            unit_id=unit["unit_id"],error_deg=float(x),value=float(y),
            unit_weight=weight(unit,"distance_fit"),
        ) for x,y in zip(curve["error_deg"],curve["value"]))
    raw_error_curves=pd.DataFrame(raw_error_rows)
    error_curves=pd.DataFrame();error_summary=pd.DataFrame()
    if not raw_error_curves.empty:
        groups=list(raw_error_curves.groupby("unit_id"))
        lower=max(group.error_deg.min() for _,group in groups)
        upper=min(group.error_deg.max() for _,group in groups)
        grid=np.linspace(lower,upper,200);aligned=[]
        for unit_id,group in groups:
            group=group.sort_values("error_deg")
            aligned.extend(dict(unit_id=unit_id,error_deg=float(x),value=float(y),
                                unit_weight=float(group.unit_weight.iloc[0]))
                           for x,y in zip(grid,np.interp(grid,group.error_deg,group.value)))
        error_curves=pd.DataFrame(aligned)
        error_summary=_curve_summary(
            error_curves.rename(columns={"error_deg":"time"}),[],"unit_weight"
        ).rename(columns={"time":"error_deg"})
    return dict(
        schema="separate-pupil-association-models-v1",units=units,
        estimation_unit=prepared_range["estimation_unit"],
        unit_weighting=unit_weighting,state_method=state_method,
        distance_form=distance_form,
        distance_tracking_only=bool(distance_tracking_only),
        include_target_error=bool(include_target_error),
        target_error_form=target_error_form,
        distance_coverage=distance_coverage,
        min_distance_coverage_fraction=min_distance_coverage_fraction,
        distance_curve_quantiles=tuple(np.asarray(distance_curve_quantiles,float)),
        state_estimates=state_estimates,
        state_summary=state_summary,state_tests=state_tests,
        raw_distance_curves=raw_distance_curves,
        distance_curves=distance_curves,distance_summary=distance_summary,
        raw_error_curves=raw_error_curves,error_curves=error_curves,
        error_summary=error_summary,
        config=dict(n_jobs=int(n_jobs),fit_kwargs=common),
    )


def plot_separate_pupil_association_models(result, uncertainty="ci95",
                                            show_units=True,
                                            show_distance_coverage=True):
    """Plot state-only adjusted means and the separate distance-only curve."""
    uncertainty=str(uncertainty).strip().lower()
    if uncertainty not in {"ci95","sem","sd","none"}:
        raise ValueError("uncertainty must be ci95, sem, sd, or none")
    figure,axes=plt.subplots(1,4,figsize=(18,4.3),constrained_layout=True)
    states=result["state_estimates"];summary=result["state_summary"].set_index("state")
    panels=[(["nontracking","tracking"],["Nontracking","Tracking"],"State-only: tracking"),
            (["tracking_farther","tracking_closer"],["Farther","Closer"],"State-only: selected target")]
    palettes=[("#999999","#009E73"),("#0072B2","#D55E00")]
    contrast_names=["tracking_minus_nontracking","closer_minus_farther"]
    tests=result.get("state_tests",pd.DataFrame())
    for axis,(names,labels,title),palette,contrast in zip(
            axes[:2],panels,palettes,contrast_names):
        for position,(name,label,color) in enumerate(zip(names,labels,palette)):
            row=summary.loc[name];width=0 if uncertainty=="none" else row[uncertainty]
            axis.bar(position,row["mean"],color=color,alpha=.72)
            axis.errorbar(position,row["mean"],yerr=width,fmt="none",color="k",capsize=4)
            if show_units:
                values=states.loc[states.state==name,"value"].to_numpy(float)
                jitter=np.linspace(-.09,.09,len(values)) if len(values)>1 else np.zeros(len(values))
                axis.scatter(position+jitter,values,s=18,color="k",alpha=.25,zorder=3)
        axis.set_xticks(range(2),labels);axis.set_title(title)
        axis.set_ylabel("Adjusted pupil size (session SD)");axis.grid(axis="y",alpha=.2)
        selected=(tests.loc[tests.contrast==contrast] if not tests.empty
                  else pd.DataFrame())
        if not selected.empty:
            p=float(selected.iloc[0].p_value);n=int(selected.iloc[0].n_units)
            label=("p < .001" if np.isfinite(p) and p<.001 else
                   f"p = {p:.3f}" if np.isfinite(p) else "p = NA")
            axis.text(.5,.98,f"{label} (paired n={n})",transform=axis.transAxes,
                      ha="center",va="top",fontsize=10)
    distance=result["distance_summary"]
    if not distance.empty:
        x=distance.distance_deg.to_numpy(float);mean=distance["mean"].to_numpy(float)
        axes[2].plot(x,mean,color="#6A3D9A",lw=2.3)
        if uncertainty!="none":
            width=distance[uncertainty].fillna(0).to_numpy(float)
            axes[2].fill_between(x,mean-width,mean+width,color="#6A3D9A",alpha=.2)
        if show_units:
            for _,unit in result["distance_curves"].groupby("unit_id"):
                axes[2].plot(unit.distance_deg,unit.value,color="#6A3D9A",alpha=.08,lw=.7)
        axes[2].axhline(0,color=".5",ls=":");axes[2].grid(alpha=.2)
        axes[2].set(xlabel="Gaze-to-reward distance (deg)",
                    ylabel="Adjusted pupil contribution (session SD)",
                    title=f"Reward-distance effect ({result['distance_form']})")
        axes[2].set_xlim(left=0)
        if show_distance_coverage and "coverage_fraction" in distance:
            coverage_axis=axes[2].twinx()
            coverage_axis.plot(
                x,100*distance.coverage_fraction.to_numpy(float),
                color=".45",ls="--",lw=1.2,alpha=.75,
            )
            coverage_axis.set_ylabel("Sessions contributing (%)",color=".4")
            coverage_axis.tick_params(axis="y",colors=".4")
            coverage_axis.set_ylim(0,105)
    error=result.get("error_summary",pd.DataFrame())
    if not error.empty:
        x=error.error_deg.to_numpy(float);mean=error["mean"].to_numpy(float)
        axes[3].plot(x,mean,color="#CC79A7",lw=2.3)
        if uncertainty!="none":
            width=error[uncertainty].fillna(0).to_numpy(float)
            axes[3].fill_between(x,mean-width,mean+width,color="#CC79A7",alpha=.2)
        if show_units:
            for _,unit in result["error_curves"].groupby("unit_id"):
                axes[3].plot(unit.error_deg,unit.value,color="#CC79A7",alpha=.08,lw=.7)
        axes[3].axhline(0,color=".5",ls=":");axes[3].grid(alpha=.2)
        axes[3].set(
            xlabel=("Gaze-to-tracked-target error (deg)" if result["distance_tracking_only"]
                    else "Gaze-to-nearest-target error (deg)"),
            ylabel="Adjusted pupil contribution (session SD)",
            title=f"Tracking-accuracy association ({result.get('target_error_form','linear')})",
        )
    figure.suptitle(f"Separate association models; {result['unit_weighting']} weighting; {uncertainty}")
    return figure,axes


def _binned_association_partial_data(
    result, x_column, y_column, n_bins, x_range=None,
):
    """Summarize model-assisted partial residuals across fitted units."""
    rows=[]
    for unit in result["units"]:
        observations=unit["distance_fit"].get("association_observations")
        if observations is None or y_column not in observations:
            raise ValueError(
                "Association observations are absent from this fitted object. "
                "Reload pup_trans and rerun the linear and spline association "
                "fit cells once."
            )
        selected=observations[[x_column,y_column]].dropna().copy()
        selected["unit_id"]=unit["unit_id"]
        selected["unit_weight"]=(
            float(unit["n_trials"]) if result["unit_weighting"]=="trials"
            else float(unit["distance_fit"]["n_observations"])
            if result["unit_weighting"]=="observations" else 1.0
        )
        rows.append(selected)
    raw=pd.concat(rows,ignore_index=True)
    if x_range is not None:
        lower,upper=map(float,x_range)
        raw=raw.loc[raw[x_column].between(lower,upper)].reset_index(drop=True)
    if len(raw)<2*int(n_bins):
        raise ValueError("Too few observations for the requested empirical bins")
    edges=np.unique(np.quantile(raw[x_column],np.linspace(0,1,int(n_bins)+1)))
    if len(edges)<3:
        raise ValueError("Predictor has too few distinct values to bin")
    raw["bin"]=np.clip(
        np.digitize(raw[x_column],edges[1:-1]),0,len(edges)-2
    )
    unit_rows=[]
    for (unit_id,bin_index),selected in raw.groupby(["unit_id","bin"]):
        unit_rows.append(dict(
            unit_id=unit_id,bin=bin_index,
            x=float(selected[x_column].mean()),
            value=float(selected[y_column].mean()),
            unit_weight=float(selected["unit_weight"].iloc[0]),
            n_observations=len(selected),
        ))
    unit_table=pd.DataFrame(unit_rows)
    summary=_curve_summary(
        unit_table.rename(columns={"bin":"time"}),[],"unit_weight"
    ).rename(columns={"time":"bin"})
    x_summary=(unit_table.assign(weighted_x=lambda frame:frame.x*frame.unit_weight)
               .groupby("bin").agg(weighted_x=("weighted_x","sum"),
                                    total_weight=("unit_weight","sum")))
    summary["x"]=(
        summary["bin"].map(x_summary.weighted_x)
        / summary["bin"].map(x_summary.total_weight)
    )
    return raw,unit_table,summary


def plot_pupil_association_predictions_vs_data(
    linear_result=None, spline_result=None, *, quadratic_result=None,
    softplus_result=None, cubic_result=None,
    uncertainty="ci95", n_bins=10,
    empirical_model="spline", models=("linear","spline"),
):
    """Compare requested association models with binned partial data."""
    uncertainty=str(uncertainty).strip().lower()
    if uncertainty not in {"ci95","sem","sd","none"}:
        raise ValueError("uncertainty must be ci95, sem, sd, or none")
    if int(n_bins)<2:
        raise ValueError("n_bins must be at least 2")
    empirical_model=str(empirical_model).strip().lower()
    if empirical_model not in {
        "linear","quadratic","softplus","cubic","spline"
    }:
        raise ValueError(
            "empirical_model must be linear, quadratic, softplus, cubic, "
            "or spline"
        )
    models=tuple(str(model).strip().lower() for model in models)
    if not models or len(set(models))!=len(models):
        raise ValueError("models must contain at least one unique model name")
    unknown=set(models).difference({
        "linear","quadratic","softplus","cubic","spline"
    })
    if unknown:
        raise ValueError(f"Unknown model(s): {sorted(unknown)}")
    available_results={
        "linear":linear_result,"quadratic":quadratic_result,
        "softplus":softplus_result,"cubic":cubic_result,
        "spline":spline_result,
    }
    required_models=set(models)|{empirical_model}
    missing=sorted(
        model for model in required_models
        if available_results[model] is None
    )
    if missing:
        raise ValueError(f"Missing fitted result(s): {missing}")
    expected_forms={
        "linear":("linear","linear"),
        "spline":("spline","spline"),
        "quadratic":("quadratic","quadratic"),
        "softplus":("quadratic","softplus"),
        "cubic":("quadratic","cubic"),
    }
    for model in required_models:
        result=available_results[model]
        expected_distance,expected_error=expected_forms[model]
        if (result.get("distance_form")!=expected_distance
                or result.get("target_error_form")!=expected_error):
            raise ValueError(
                f"{model}_result must contain {expected_distance} distance "
                f"and {expected_error} tracking-error terms"
            )
    empirical_source=available_results[empirical_model]

    figure,axes=plt.subplots(1,2,figsize=(11.5,4.4),constrained_layout=True)
    panels=(
        ("distance_summary","distance_deg","reward_distance_deg",
         "reward_distance_partial","Gaze-to-reward distance (deg)",
         "Reward-distance association","#6A3D9A"),
        ("error_summary","error_deg","target_error_deg",
         "target_error_partial","Gaze-to-tracked-target error (deg)",
         "Tracking-accuracy association","#CC79A7"),
    )
    empirical_tables={}
    for axis,panel in zip(axes,panels):
        summary_key,curve_x,data_x,data_y,xlabel,title,color=panel
        for name in models:
            result=available_results[name]
            curve=result.get(summary_key,pd.DataFrame())
            if curve.empty:
                continue
            x=curve[curve_x].to_numpy(float)
            mean=curve["mean"].to_numpy(float)
            fitted_form=(result["distance_form"] if summary_key=="distance_summary"
                         else result["target_error_form"])
            axis.plot(x,mean,color=color,lw=2.3,label=fitted_form.capitalize())
            if uncertainty!="none":
                width=curve[uncertainty].fillna(0).to_numpy(float)
                axis.fill_between(
                    x,mean-width,mean+width,color=color,alpha=.16,
                    linewidth=0,
                )
        empirical_curve=empirical_source.get(summary_key,pd.DataFrame())
        empirical_range=(
            (empirical_curve[curve_x].min(),empirical_curve[curve_x].max())
            if not empirical_curve.empty else None
        )
        raw,unit_data,empirical=_binned_association_partial_data(
            empirical_source,data_x,data_y,n_bins,x_range=empirical_range
        )
        width=(np.zeros(len(empirical)) if uncertainty=="none"
               else empirical[uncertainty].fillna(0).to_numpy(float))
        axis.errorbar(
            empirical["x"],empirical["mean"],yerr=width,fmt="o",
            color="#666666",ecolor="#777777",capsize=3,ms=5,
            label=f"Model-assisted data ({empirical_model})",zorder=4,
        )
        axis.axhline(0,color=".55",ls=":",lw=1)
        axis.set(xlabel=xlabel,ylabel="Adjusted pupil contribution (session SD)",
                 title=title)
        axis.grid(axis="y",alpha=.2)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        empirical_tables[summary_key]={
            "raw":raw,"unit_bins":unit_data,"summary":empirical,
        }
    axes[0].legend(frameon=False)
    return figure,axes,empirical_tables


def compare_pupil_association_model_fits(results):
    """Compare matched session fits with approximate Gaussian AIC and BIC."""
    if not isinstance(results,dict) or len(results)<2:
        raise ValueError("results must map at least two model names to fits")
    rows=[]
    for model,result in results.items():
        for unit in result.get("units",[]):
            fit=unit["distance_fit"]
            n=int(fit["n_observations"])
            k=fit.get("n_parameters")
            if k is None:
                raise ValueError(
                    "Parameter counts are absent from a fitted object. Reload "
                    "pup_trans and rerun all association fit cells once."
                )
            rss=float(fit["rmse"])**2*n
            deviance=n*np.log(max(rss/n,np.finfo(float).tiny))
            rows.append(dict(
                model=str(model),unit_id=unit["unit_id"],n_observations=n,
                n_parameters=int(k),rmse=float(fit["rmse"]),
                r_squared=float(fit["r_squared"]),
                aic=float(deviance+2*k),
                bic=float(deviance+np.log(n)*k),
            ))
    unit_scores=pd.DataFrame(rows)
    paired=unit_scores.pivot(index="unit_id",columns="model",values="aic").dropna()
    if paired.empty:
        raise ValueError("Models have no matched fitted units")
    keep=set(paired.index)
    matched=unit_scores.loc[unit_scores.unit_id.isin(keep)].copy()
    summary=(matched.groupby("model",as_index=False)
             .agg(n_units=("unit_id","nunique"),
                  total_aic=("aic","sum"),total_bic=("bic","sum"),
                  mean_rmse=("rmse","mean"),mean_r_squared=("r_squared","mean"))
             .sort_values("total_aic").reset_index(drop=True))
    summary.insert(0,"rank_aic",np.arange(1,len(summary)+1))
    summary["delta_aic"]=summary.total_aic-summary.total_aic.min()
    summary["delta_bic"]=summary.total_bic-summary.total_bic.min()
    winner=summary.iloc[0]
    decision=(
        f"Lowest approximate AIC: {winner.model} "
        f"across {int(winner.n_units)} matched units."
    )
    return dict(summary=summary,unit_scores=matched,paired_aic=paired.reset_index(),
                decision=decision)
