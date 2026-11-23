"""Shared native-eye REMoDNaV adapter and detector provenance.

Published classifier parameters are defaults. Process finite, approximately
uniform native segments independently; never interpolate or join across loss.
Observed endpoints/displacements remain RAW native samples, not filter output.
Historical manual algorithms live in their original wrappers under ``legacy``.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DETECTOR = "remodnav"
DETECTOR_SCHEMA = "cops-native-remodnav-v1"
CLASSIFIER_DEFAULTS = dict(pursuit_velthresh=2., noise_factor=5.,
    velthresh_startvelocity=300., min_intersaccade_duration=.04,
    min_saccade_duration=.01, max_initial_saccade_freq=2.,
    saccade_context_window_length=1., max_pso_duration=.04,
    min_fixation_duration=.04, min_pursuit_duration=.04, lowpass_cutoff_freq=4.)
PREPROCESSING_DEFAULTS = dict(min_blink_duration=.02, dilate_nan=.01,
    median_filter_length=.05, savgol_length=.019, savgol_polyord=2, max_vel=1000.)
ADAPTER_DEFAULTS = dict(sampling_rate=None, min_segment_sec=.15,
    edge_guard_sec=.02, clock_tolerance_fraction=.25, minimum_sampling_rate=200.)
EVENT_COLUMNS = ["onset_index", "end_index", "onset", "end", "duration",
    "amplitude", "dx", "dy", "peak_speed", "label", "end_index_exclusive",
    "classifier_duration", "filtered_amplitude", "filtered_start_x", "filtered_start_y",
    "filtered_end_x", "filtered_end_y", "detector"]


def canonical_detector(detector=DEFAULT_DETECTOR):
    name = str(detector).strip().lower().replace("_", "-")
    if name in {"remodnav", "remod", "default"}:
        return "remodnav"
    if name in {"legacy", "manual", "traditional", "threshold", "step-pilot"}:
        return "legacy"
    raise ValueError("detector must be 'remodnav' or 'legacy' (manual/traditional aliases accepted)")


@lru_cache(maxsize=1)
def _adapter_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _settings(settings=None):
    result = {**CLASSIFIER_DEFAULTS, **PREPROCESSING_DEFAULTS, **ADAPTER_DEFAULTS}
    unknown = set(settings or ())-set(result)
    if unknown:
        raise ValueError("Unknown REMoDNaV settings: "+", ".join(sorted(unknown)))
    result.update(settings or {})
    for name,value in result.items():
        if value is None and name == "sampling_rate":
            continue
        if not np.isscalar(value) or not np.isfinite(value) or float(value)<0:
            raise ValueError(f"Invalid REMoDNaV setting {name}={value!r}")
    if result["minimum_sampling_rate"]<100 or result["clock_tolerance_fraction"]<=0:
        raise ValueError("Use native eye sampling; minimum rate >=100 Hz and positive clock tolerance required")
    result["savgol_polyord"] = int(result["savgol_polyord"])
    return result


def detector_config(detector=DEFAULT_DETECTOR, remodnav_settings=None, legacy_settings=None):
    """JSON-serializable resolved method settings for caches and fitted results.

    Include this configuration (or its signature) in every new result cache.
    Absence of provenance in an old cache does NOT mean REMoDNaV was used.
    """
    backend = canonical_detector(detector)
    config = dict(schema=DETECTOR_SCHEMA, backend=backend, adapter_sha256=_adapter_hash())
    if backend == "legacy":
        config["legacy_settings"] = dict(legacy_settings or {})
    else:
        try:
            version = importlib.metadata.version("remodnav")
        except importlib.metadata.PackageNotFoundError:
            version = "not-installed"
        config.update(package="remodnav", package_version=version, settings=_settings(remodnav_settings),
            clock_policy="native-index-mapping; split invalid/gap edges; no interpolation",
            endpoint_policy="raw first/last included native samples; filtered diagnostics separate",
            rate_policy="native >=minimum_sampling_rate; near-integer rate snap; no step-grid fallback",
            smoothing_policy="published seconds; default SG window quantized to nearest valid odd sample count when necessary")
        config["dependency_versions"]={}
        for dependency in ("numpy","scipy","statsmodels"):
            try:
                config["dependency_versions"][dependency]=importlib.metadata.version(dependency)
            except importlib.metadata.PackageNotFoundError:
                config["dependency_versions"][dependency]="not-installed"
    return config


def detector_signature(detector=DEFAULT_DETECTOR, remodnav_settings=None, legacy_settings=None):
    config = detector_config(detector,remodnav_settings,legacy_settings)
    return hashlib.sha256(json.dumps(config,sort_keys=True,separators=(",",":"),default=lambda x:x.item()).encode()).hexdigest()[:16]


def _remodnav():
    try:
        import remodnav
    except ImportError as exc:
        path = Path(__file__).with_name("requirements-saccades.txt")
        raise ImportError("REMoDNaV is the default saccade detector. Install its dependencies in this notebook kernel: "
            f"python -m pip install -r \"{path}\". For exact historical detection select detector='legacy' explicitly; no automatic fallback was performed.") from exc
    return remodnav


def _sampling_rate(time, settings):
    if len(time)<2:
        return np.nan
    diffs = np.diff(time)
    observed = 1/float(np.median(diffs))
    rate = settings["sampling_rate"]
    if rate is None:
        nominal = round(observed)
        rate = float(nominal if abs(observed-nominal)/observed<.005 else observed)
    rate = float(rate)
    if rate < settings["minimum_sampling_rate"]:
        raise ValueError(f"REMoDNaV requires native high-rate gaze; received about {observed:.1f} Hz. "
            "Supply native eye samples (not the ~30-Hz model grid), or explicitly select detector='legacy' for a historical step-sampled pilot.")
    return rate


def _finite_runs(valid, time, rate, tolerance):
    """Return original-index half-open runs; clock discontinuities split runs."""
    intervals = np.diff(time)
    regular = abs(intervals-1/rate) <= tolerance/rate
    first=0
    while first<len(time):
        if not valid[first]:
            first+=1
            continue
        stop=first+1
        while stop<len(time) and valid[stop] and regular[stop-1]:
            stop+=1
        # Also protect against accumulated drift on apparently regular clocks.
        drift = time[first:stop]-time[first]-np.arange(stop-first)/rate
        if len(drift) and np.max(abs(drift)) > tolerance/rate:
            raise ValueError("Native clock is not sufficiently uniform for REMoDNaV; explicit clock handling is needed. No resampling/interpolation was performed.")
        yield first,stop
        first=stop


def detect_remodnav(time, gaze, valid=None, *, settings=None, max_sample_gap=.02):
    """Classify native gaze, returning raw-endpoint saccades plus diagnostics.

    ``events`` uses original inclusive endpoint sample indices and native time.
    ``classifier_duration`` retains REMoDNaV's half-open interval duration.
    All accepted records are SACC/ISAC, never PSO. No amplitude floor is added.
    Extra settings are flat official constructor/preprocessor names, plus the
    adapter options in ADAPTER_DEFAULTS. Valid segments shorter than .15s are
    unclassified; a .02s guard excludes uncertain segment-edge saccades.
    """
    remodnav = _remodnav()
    options = _settings(settings)
    t=np.asarray(time,float).reshape(-1)
    g=np.asarray(gaze,float)
    if g.shape!=(len(t),2):
        raise ValueError("gaze must have shape (len(time),2)")
    if not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise ValueError("Native eye timestamps must be finite and strictly increasing")
    if not np.isfinite(max_sample_gap) or max_sample_gap<=0:
        raise ValueError("max_sample_gap must be positive")
    supported=np.isfinite(g).all(axis=1)
    if valid is not None:
        mask=np.asarray(valid,bool)
        if mask.shape!=t.shape:
            raise ValueError("valid must match native time length")
        supported &= mask
    rate=_sampling_rate(t,options)
    processed=np.full_like(g,np.nan)
    speed=np.full(len(t),np.nan)
    accepted_mask=np.zeros(len(t),bool)
    config=detector_config("remodnav",settings)
    config["max_sample_gap"]=float(max_sample_gap)
    config["actual_sampling_rate"]=float(rate) if np.isfinite(rate) else None
    rows,segments=[],[]
    classifier_kwargs={k:options[k] for k in CLASSIFIER_DEFAULTS}
    preproc_kwargs={k:options[k] for k in PREPROCESSING_DEFAULTS}
    if np.isfinite(rate):
        n=int(preproc_kwargs["savgol_length"]*rate)
        if preproc_kwargs["savgol_length"] and (n%2!=1 or n<=options["savgol_polyord"]):
            if settings and "savgol_length" in settings:
                raise ValueError("Explicit savgol_length must produce an odd sample count greater than savgol_polyord at the native sampling rate")
            target=preproc_kwargs["savgol_length"]*rate
            n=min((k for k in range(max(3,int(target)-3),int(target)+5) if k%2 and k>options["savgol_polyord"]),key=lambda k:abs(k-target))
            preproc_kwargs["savgol_length"]=(n+.001)/rate
        config["effective_preprocessing"]=dict(preproc_kwargs)
        config["savgol_samples"]=int(preproc_kwargs["savgol_length"]*rate)
        guard=int(round(options["edge_guard_sec"]*rate))
        minimum=max(int(np.ceil(options["min_segment_sec"]*rate)),int(preproc_kwargs["median_filter_length"]*rate),config["savgol_samples"],3)
        tolerance=min(options["clock_tolerance_fraction"],max_sample_gap*rate-1) if max_sample_gap<1/rate*1.25 else options["clock_tolerance_fraction"]
        if tolerance<=0:
            raise ValueError("max_sample_gap is smaller than the native sample interval")
        for first,stop in _finite_runs(supported,t,rate,tolerance):
            enough=stop-first>=minimum
            segments.append(dict(first=first,stop=stop,classified=enough))
            if not enough:
                continue
            raw=np.rec.fromarrays(g[first:stop].T.copy(),names="x,y")
            clf=remodnav.EyegazeClassifier(px2deg=1.,sampling_rate=rate,**classifier_kwargs)
            pp=clf.preproc(raw.copy(),**preproc_kwargs)
            processed[first:stop]=np.column_stack([pp["x"],pp["y"]])
            speed[first:stop]=pp["vel"]
            accepted_mask[first+guard:max(first+guard,stop-guard)]=True
            for event in clf(pp,classify_isp=True,sort_events=True):
                if event["label"] not in {"SACC","ISAC"}:
                    continue
                a=first+int(round(event["start_time"]*rate))
                b=first+int(round(event["end_time"]*rate))
                if not first<=a<b<=stop:
                    raise RuntimeError("REMoDNaV returned an invalid native sample interval")
                if a<first+guard or b>stop-guard:
                    continue
                end=b-1
                delta=g[end]-g[a]
                rows.append(dict(onset_index=a,end_index=end,onset=float(t[a]),end=float(t[end]),
                    duration=float(t[end]-t[a]),amplitude=float(np.linalg.norm(delta)),dx=float(delta[0]),dy=float(delta[1]),
                    peak_speed=float(event["peak_vel"]),label=event["label"],end_index_exclusive=b,
                    classifier_duration=float(event["end_time"]-event["start_time"]),filtered_amplitude=float(event["amp"]),
                    filtered_start_x=float(event["start_x"]),filtered_start_y=float(event["start_y"]),
                    filtered_end_x=float(event["end_x"]),filtered_end_y=float(event["end_y"]),detector="remodnav"))
    frame=pd.DataFrame(rows,columns=EVENT_COLUMNS)
    frame.attrs.update(detector_config=config,detector="remodnav",valid_mask=accepted_mask)
    return dict(events=frame,processed_gaze=processed,speed=speed,valid_mask=accepted_mask,
        sample_interval=1/rate if np.isfinite(rate) else np.nan,config=config,segments=segments)
