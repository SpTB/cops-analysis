"""Held-out SM3 state time and transitions from authentic pairwise inference.

No fitting, marginal-product approximation, clock concatenation, or fitted
switch-probability-to-duration conversion is performed here.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat

STATE_NAMES = ("L", "R", "N")


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _ratio(a, b):
    return float(a / b) if b > 0 else np.nan


def strict_map(probability, score):
    probability, score = np.asarray(probability, float), np.asarray(score, bool)
    result = np.full(score.shape, -1, int)
    values = probability[score]
    if not np.isfinite(values).all() or np.any(values<0) or np.any(values>1) or not np.allclose(values.sum(axis=-1), 1, atol=1e-9):
        raise ValueError("Scored state probabilities are not normalized")
    result[score] = np.argmax(values, axis=-1)
    result[score] = np.where((values == values.max(axis=-1, keepdims=True)).sum(axis=-1) == 1,
                             result[score], 3)  # ties are separate from strict-MAP N
    return result


def validate_cv_sidecar(ids, step, time, score, probability, folds, hmm, config, config_sha256=None):
    """State pages and state-conditioned CCG must describe the same CV rows."""
    expected_ids=np.repeat(np.asarray(ids,int),np.asarray(step).shape[1])
    for name,expected in (("trialIdx",expected_ids),("step",np.asarray(step).ravel()),
                          ("tRelSec",np.asarray(time).ravel()),("scoreMask",np.asarray(score).ravel()),
                          ("fold",np.repeat(np.asarray(folds),np.asarray(step).shape[1]))):
        if not np.array_equal(np.asarray(hmm[name]).reshape(-1),expected,equal_nan=True):
            raise ValueError(f"Held-out state sidecar {name} differs from CV replay")
    meta=hmm["meta"]
    if not meta["heldOut"] or meta["rawSourceSha256"]!=config["raw_source_sha256"] or meta["inputExportSha256"]!=config["input_export_sha256"] or (config_sha256 is not None and meta["fitConfigSha256"]!=config_sha256):
        raise ValueError("Held-out state sidecar source/input provenance differs")
    side=np.column_stack([np.asarray(hmm["filtered"][name]).reshape(-1) for name in ("pTLeft","pTRight","pNonTracking")])
    valid=np.asarray(score).ravel()
    if not np.isnan(side[~valid]).all() or not np.allclose(side[valid],np.asarray(probability).reshape(-1,3)[valid],rtol=1e-10,atol=1e-12):
        raise ValueError("Held-out state sidecar probabilities/missing support differ")


def _overlap(start, stop, gaps):
    return float(sum(max(0., min(stop, b) - max(start, a)) for a, b in gaps))


def displayed_step_support(trial, model_steps):
    """Actual displayed GO duration, with native timestamp-gap time separate."""
    model_steps = np.asarray(model_steps, float).reshape(-1)
    lookup = {int(step): index for index, step in enumerate(model_steps)}
    if len(lookup) != len(model_steps) or not np.all(np.isfinite(model_steps) & (model_steps == np.floor(model_steps))):
        raise ValueError("Original model step IDs must be unique finite integers")
    go_start, go_stop = float(trial["times"]["stimOn"]), float(trial["TrialEnd"])
    if not np.isfinite([go_start, go_stop]).all() or go_stop <= go_start:
        raise ValueError("Invalid original GO timestamps")
    flips = np.asarray(trial["flip_info"], float)
    times = flips[:, 0] if flips.ndim == 2 else flips.reshape(-1)
    steps = np.asarray(trial["frameStep"], float).reshape(-1)
    n = min(len(times), len(steps))
    times, steps = times[:n], steps[:n]
    keep = np.isfinite(times) & (times > 0)
    order = np.argsort(times[keep], kind="stable")
    times, steps = times[keep][order], steps[keep][order]
    if not len(times):
        raise ValueError("Actual frame logs are required; no nominal-rate fallback")
    # The last log entry at a duplicated timestamp defines the displayed state.
    unique_last = np.r_[times[1:] != times[:-1], True]
    times, steps = times[unique_last], steps[unique_last]
    eye = trial["Eye"]
    native = np.asarray(eye["t"], float).reshape(-1)[:int(eye["n"])]
    if len(native) < 2 or not np.isfinite(native).all() or np.any(np.diff(native) <= 0):
        raise ValueError("Original native tracker timestamps must strictly increase")
    native = float(eye["ptbStart"]) + native - float(eye["trackerStart"])
    dt = float(np.median(np.diff(native)))
    gap_indices = np.flatnonzero(np.diff(native) > 1.5 * dt)
    # Missing sample support begins after the last sample's normal interval.
    gaps = [(max(go_start, native[i] + dt), min(go_stop, native[i+1])) for i in gap_indices]
    gaps = [(a, b) for a, b in gaps if b > a]
    duration = np.zeros(len(model_steps)); gap_seconds = np.zeros(len(model_steps))
    unmapped = max(0., min(go_stop, times[0]) - go_start)
    stops = np.r_[times[1:], go_stop]
    for start, stop, step in zip(times, stops, steps):
        a, b = max(go_start, start), min(go_stop, stop)
        if b <= a:
            continue
        row = lookup.get(int(step)) if np.isfinite(step) and step == np.floor(step) else None
        if row is None:
            unmapped += b-a
        else:
            duration[row] += b-a
            gap_seconds[row] += _overlap(a, b, gaps)
    if not np.isclose(duration.sum()+unmapped, go_stop-go_start, rtol=0, atol=1e-6):
        raise ValueError("Logged frame-step durations do not partition original GO time")
    relative_gaps = np.asarray([(a-float(trial["TrialStart"]), b-float(trial["TrialStart"])) for a, b in gaps], float).reshape(-1, 2)
    return dict(duration=duration, native_gap_seconds=gap_seconds, native_gaps=relative_gaps,
                raw_go_seconds=go_stop-go_start, unmapped_seconds=unmapped,
                native_gap_count=len(gaps))


def valid_transition_pairs(step, time, score, native_gaps=()):
    step, time, score = np.asarray(step, float), np.asarray(time, float), np.asarray(score, bool)
    good = np.zeros(len(step), bool)
    good[1:] = score[:-1] & score[1:] & (np.diff(step) == 1) & np.isfinite(time[:-1]) & np.isfinite(time[1:]) & (np.diff(time) > 0)
    for index in np.flatnonzero(good):
        if _overlap(time[index-1], time[index], native_gaps) > 0:
            good[index] = False
    # Delayed but valid display steps are retained: no median-step cutoff.
    return good


def _bouts(state, score, support, pair_mask, trial_id):
    rows = []
    for representation in ("three_state", "tracking"):
        label = state.copy()
        if representation == "tracking":
            label[np.isin(state, [0, 1])] = 0
            label[state == 2] = 1
        valid = score & (state >= 0) & (state < 3) & (support > 0)
        index = 0
        while index < len(state):
            if not valid[index]:
                index += 1
                continue
            start = index
            while index+1 < len(state) and valid[index+1] and pair_mask[index+1] and label[index+1] == label[start]:
                index += 1
            stop = index
            names = STATE_NAMES if representation == "three_state" else ("Tracking", "Nontracking")
            rows.append(dict(trialIndex=int(trial_id), representation=representation, state=names[label[start]],
                startArrayIndex=start, stopArrayIndex=stop, nSteps=stop-start+1,
                durationSec=float(support[start:stop+1].sum()),
                leftCensored=bool(start == 0 or not valid[start-1] or not pair_mask[start]),
                rightCensored=bool(stop == len(state)-1 or not valid[stop+1] or not pair_mask[stop+1])))
            index += 1
    return rows


def summarize_trial(probability, joint, score, step, time, support, trial_id):
    score, step, time = np.asarray(score, bool), np.asarray(step, float), np.asarray(time, float)
    probability, joint = np.asarray(probability, float), np.asarray(joint, float)
    state = strict_map(probability, score)
    weight = np.maximum(0., np.asarray(support["duration"])-np.asarray(support["native_gap_seconds"]))
    if len(weight) != len(score) or joint.shape != (len(score), 3, 3):
        raise ValueError("State posterior/pairwise/display-duration shapes differ")
    pairs = valid_transition_pairs(step, time, score, support["native_gaps"])
    pair_values = joint[pairs]
    if not np.isfinite(pair_values).all() or np.any(pair_values < -1e-12) or not np.allclose(pair_values.sum(axis=(1,2)), 1, atol=1e-9):
        raise ValueError("Authentic scored pairwise joints must be normalized")
    if pairs.any() and not np.allclose(pair_values.sum(axis=1), probability[pairs], atol=1e-8):
        raise ValueError("Filtered joint destination marginal differs from filtered state probability")
    counts = pair_values.sum(axis=0)
    dt = np.r_[0., np.diff(time)]
    origin_seconds = (pair_values.sum(axis=2)*dt[pairs, None]).sum(axis=0)
    expected_seconds = (probability[score]*weight[score,None]).sum(axis=0)
    map_seconds = [float(weight[state == code].sum()) for code in range(4)]
    map_pairs = pairs & (state >= 0) & (state < 3) & np.r_[False, (state[:-1] >= 0) & (state[:-1] < 3)]
    prev = np.r_[-1, state[:-1]]
    map_counts = np.zeros((3,3))
    for origin, destination in zip(prev[map_pairs], state[map_pairs]):
        map_counts[origin, destination] += 1
    map_origin_seconds = np.asarray([dt[map_pairs & (prev == code)].sum() for code in range(3)])
    occupancy = dict(trialIndex=int(trial_id), rawGoSec=float(support["raw_go_seconds"]),
        scoredSec=float(weight[score].sum()), maskedSec=float(weight[~score].sum()),
        nativeGapSec=float(np.asarray(support["native_gap_seconds"]).sum()), unmappedFrameSec=float(support["unmapped_seconds"]),
        expectedLeftSec=float(expected_seconds[0]), expectedRightSec=float(expected_seconds[1]), expectedNontrackingSec=float(expected_seconds[2]),
        mapLeftSec=map_seconds[0], mapRightSec=map_seconds[1], mapNontrackingSec=map_seconds[2], mapTieSec=map_seconds[3],
        nScoredSteps=int(score.sum()), nMaskedSteps=int((~score).sum()), nNativeGaps=int(support["native_gap_count"]))
    if not np.isclose(occupancy["rawGoSec"], sum(occupancy[k] for k in ("scoredSec","maskedSec","nativeGapSec","unmappedFrameSec")), atol=1e-6):
        raise ValueError("Scored/masked/native-gap/unmapped time does not partition GO")
    transitions = dict(trialIndex=int(trial_id), nEligiblePairs=int(pairs.sum()), pairElapsedSec=float(dt[pairs].sum()),
        expectedTrackingOriginSec=float(origin_seconds[:2].sum()), expectedNontrackingOriginSec=float(origin_seconds[2]),
        expectedTargetSwitches=float(counts[0,1]+counts[1,0]), expectedTrackingLosses=float(counts[:2,2].sum()),
        expectedTrackingAcquisitions=float(counts[2,:2].sum()),
        mapTrackingOriginSec=float(map_origin_seconds[:2].sum()), mapNontrackingOriginSec=float(map_origin_seconds[2]),
        mapTargetSwitches=int(map_counts[0,1]+map_counts[1,0]), mapTrackingLosses=int(map_counts[:2,2].sum()),
        mapTrackingAcquisitions=int(map_counts[2,:2].sum()))
    return occupancy, transitions, counts, _bouts(state, score, weight, pairs, trial_id)


def aggregate_states(occupancy, transitions, matrices):
    group_keys = list(occupancy.groupby(["background","visibility","coherence"], sort=True).groups)
    group_keys.sort(key=lambda k:(k[0] == -1,k[0],k[2],k[1]))
    time_rows, switch_rows, matrix_rows = [], [], []
    for group, key in enumerate([None]+group_keys):
        selected = np.ones(len(occupancy), bool) if key is None else np.all(occupancy[["background","visibility","coherence"]].to_numpy()==key,axis=1)
        ids = occupancy.loc[selected,"trialIndex"].astype(int).tolist()
        identity = dict(groupIndex=group, label="Overall" if key is None else ("No bg" if key[0] == -1 else f"v={key[1]:g}")+(f" / c={key[2]:g}" if occupancy.coherence.nunique()>1 else ""),
            background=np.nan if key is None else key[0],visibility=np.nan if key is None else key[1],coherence=np.nan if key is None else key[2],nTrials=len(ids))
        total = occupancy.loc[selected].drop(columns=["trialIndex","background","visibility","coherence"]).sum().to_dict()
        scored = total["scoredSec"]
        total.update(expectedTrackingSec=total["expectedLeftSec"]+total["expectedRightSec"],mapTrackingSec=total["mapLeftSec"]+total["mapRightSec"])
        total.update(posteriorTrackingFraction=_ratio(total["expectedTrackingSec"],scored),posteriorNontrackingFraction=_ratio(total["expectedNontrackingSec"],scored),
                     mapTrackingFraction=_ratio(total["mapTrackingSec"],scored),mapNontrackingFraction=_ratio(total["mapNontrackingSec"],scored))
        time_rows.append(dict(**identity,**total))
        trans = transitions[transitions.trialIndex.isin(ids)].drop(columns="trialIndex").sum().to_dict()
        for prefix in ("expected","map"):
            trans[prefix+"TargetSwitchesPerTrackingSec"]=_ratio(trans[prefix+"TargetSwitches"],trans[prefix+"TrackingOriginSec"])
            trans[prefix+"TrackingLossesPerTrackingSec"]=_ratio(trans[prefix+"TrackingLosses"],trans[prefix+"TrackingOriginSec"])
            trans[prefix+"TrackingAcquisitionsPerNontrackingSec"]=_ratio(trans[prefix+"TrackingAcquisitions"],trans[prefix+"NontrackingOriginSec"])
        switch_rows.append(dict(**identity,**trans))
        matrix = np.sum([matrices[i] for i in ids],axis=0)
        for i,origin in enumerate(STATE_NAMES):
            for j,destination in enumerate(STATE_NAMES):
                matrix_rows.append(dict(**identity,origin=origin,destination=destination,expectedCount=float(matrix[i,j]),
                                        conditionalProbability=_ratio(matrix[i,j],matrix[i].sum())))
    return pd.DataFrame(time_rows),pd.DataFrame(switch_rows),pd.DataFrame(matrix_rows)


def _figures(times, switches, matrices, output):
    colors=("#167c83","#a67543","#cbd4d9")
    fig,axes=plt.subplots(1,2,figsize=(11.2,4.2),layout="constrained")
    for ax,kind in zip(axes,("expected","map")):
        groups=times.iloc[1:];bottom=np.zeros(len(groups));x=np.arange(len(groups))
        for column,label,color in ((kind+"TrackingSec","Tracking",colors[0]),("expectedNontrackingSec" if kind=="expected" else "mapNontrackingSec","Nontracking",colors[1])):
            values=groups[column].to_numpy()/groups.rawGoSec.to_numpy();ax.bar(x,values,bottom=bottom,label=label,color=color);bottom+=values
        ax.bar(x,1-bottom,bottom=bottom,label="Missing / unsupported" if kind=="expected" else "Missing / tied / unsupported",color=colors[2])
        ax.set_xticks(x,groups.label);ax.set_ylim(0,1);ax.set_ylabel("Fraction of actual GO time");ax.set_title("Posterior-weighted time" if kind=="expected" else "Strict-MAP descriptive time",loc="left");ax.legend(fontsize=7,loc="upper center",bbox_to_anchor=(.5,-.08),ncol=3)
    fig.savefig(output/"sm3_state_time.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11.2,4.2),layout="constrained")
    groups=switches.iloc[1:];x=np.arange(len(groups));width=.24
    for offset,column,label in [(-width,"expectedTargetSwitchesPerTrackingSec","L ↔ R / tracking s"),(0,"expectedTrackingLossesPerTrackingSec","Tracking → N / tracking s"),(width,"expectedTrackingAcquisitionsPerNontrackingSec","N → tracking / N s")]:
        axes[0].bar(x+offset,groups[column],width,label=label)
    axes[0].set_xticks(x,groups.label);axes[0].set_yscale("log");axes[0].set_ylabel("Expected transitions / origin-state second (log)");axes[0].legend(fontsize=7);axes[0].set_title("Filtered pairwise expected transition rates",loc="left")
    matrix=matrices[matrices.groupIndex==0].pivot(index="origin",columns="destination",values="conditionalProbability").reindex(index=STATE_NAMES,columns=STATE_NAMES)
    im=axes[1].imshow(matrix,vmin=0,vmax=1,cmap="Blues")
    for i,j in np.ndindex(3,3):
        value=matrix.iloc[i,j];text=(f"{value:.2g}" if 0<value<.001 else f"{value:.3f}") if np.isfinite(value) else "NA";axes[1].text(j,i,text,ha="center",va="center",color="white" if value>.6 else "#17354b")
    axes[1].set_xticks(range(3),STATE_NAMES);axes[1].set_yticks(range(3),STATE_NAMES);axes[1].set_xlabel("Destination state");axes[1].set_ylabel("Origin state");axes[1].set_title("Overall expected conditional transitions",loc="left");fig.colorbar(im,ax=axes[1],shrink=.8)
    fig.savefig(output/"sm3_state_switches.png",dpi=180);plt.close(fig)


def build_state_panels(bundle,output_dir):
    """Return two page specs; use CV predictions even beside an all-trial fit."""
    import joblib
    try:
        from .sm3_replay import replay_heldout_pairwise
    except ImportError:
        from sm3_replay import replay_heldout_pairwise
    sm3=bundle["sm3"];fit=Path(sm3["fit_dir"]);output=Path(output_dir).resolve();output.mkdir(parents=True,exist_ok=True)
    model=joblib.load(fit/"sm3_model.joblib");config=json.loads((fit/"fit_config.json").read_text())
    if config["input_export_sha256"]!=_sha(sm3["input_file"]) or config["raw_source_sha256"]!=_sha(sm3["source_file"]):
        raise ValueError("State statistics require the exact frozen CV source/input")
    replay=replay_heldout_pairwise(model)
    ids=np.asarray(replay["trial_idx"],int);step=np.asarray(replay["step"],float);time=np.asarray(replay["t_rel"],float);score=np.asarray(replay["scoreMask"],bool)
    probability=np.asarray(model["cv_filtered"],float);joint=np.asarray(replay["filtered"],float)
    hmm=loadmat(fit/"heldout_predictions.mat",variable_names=["hmm"],simplify_cells=True)["hmm"]
    validate_cv_sidecar(ids,step,time,score,probability,replay["fold_for_row"],hmm,config,_sha(fit/"fit_config.json"))
    exported=loadmat(sm3["input_file"],simplify_cells=True);meta=exported["trialMeta"]
    if not np.array_equal(np.atleast_1d(meta["trialIdx"]).astype(int),ids) or not np.array_equal(exported["step"],step) or not np.array_equal(exported["tRelSec"],time):
        raise ValueError("Replayed CV rows/times/steps differ from the frozen input")
    source=loadmat(sm3["source_file"],variable_names=["ex"],simplify_cells=True)["ex"]
    trials=np.atleast_1d(source["Trials"]);occupancy=[];transitions=[];matrices={};bouts=[]
    for row,trial_id in enumerate(ids):
        support=displayed_step_support(trials[trial_id-1],step[row])
        occ,trans,matrix,fragments=summarize_trial(probability[row],joint[row],score[row],step[row],time[row],support,trial_id)
        identity=dict(background=float(np.atleast_1d(meta["backgroundNoiseLvl"])[row]),visibility=float(np.atleast_1d(meta["targetVisibility"])[row]),coherence=float(np.atleast_1d(meta["coherence"])[row]))
        occupancy.append(dict(**occ,**identity));transitions.append(trans);matrices[int(trial_id)]=matrix
        bouts.extend(dict(**fragment,**identity) for fragment in fragments)
    occupancy=pd.DataFrame(occupancy);transitions=pd.DataFrame(transitions);times,switches,matrix_rows=aggregate_states(occupancy,transitions,matrices);bout_table=pd.DataFrame(bouts)
    for name,table in [("state_time_by_trial",occupancy),("state_time_summary",times),("state_transitions_by_trial",transitions),("state_transition_summary",switches),("state_transition_matrix",matrix_rows),("state_bouts",bout_table)]:
        table.to_csv(output/(name+".csv"),index=False,float_format="%.17g")
    bout_summary=[]
    if len(bout_table):
        for (representation,state),rows in bout_table.groupby(["representation","state"],sort=True):
            bout_summary.append(dict(representation=representation,state=state,nBouts=len(rows),medianObservedSec=float(rows.durationSec.median()),meanObservedSec=float(rows.durationSec.mean()),nEdgeCensored=int((rows.leftCensored|rows.rightCensored).sum())))
    pd.DataFrame(bout_summary).to_csv(output/"state_bout_summary.csv",index=False)
    _figures(times,switches,matrix_rows,output)
    total=times.iloc[0];overall=switches.iloc[0]
    metrics=dict(schema="cops-human-heldout-state-statistics-v1",estimate="filtered",nTrials=len(ids),occupancy=times.to_dict("records"),transitions=switches.to_dict("records"),bouts=bout_summary,
        replayTestRows=replay.get("test_row_provenance",[]),methods=dict(occupancy="Posterior probabilities weighted by actual frame-step GO durations; native clock gap time and masked model observations remain separate.",transitions="Authentic filtered pairwise joints at t: P(S[t-1],S[t]|observations through t), never products of marginals. Both adjacent saved steps must be scored; nonpositive times, step discontinuities and native tracker gaps break support. Valid delayed display steps are retained.",exposure="Origin-state exposure is sum(pairwise origin probability times actual model-timestamp interval). Rates are expected events per corresponding origin-state second; row-normalized matrix uses expected origin-transition counts.",bouts="Observed strict-MAP run fragments; missing/tied/gap/trial edges censor runs. Durations use displayed-step support. Not inferred from fitted p_switch and not saccade durations."),
        provenance=[dict(path=str(path),sha256=_sha(path)) for path in [fit/"sm3_model.joblib",fit/"fit_config.json",fit/"heldout_predictions.mat",Path(sm3["input_file"]),Path(sm3["source_file"]),Path(__file__),Path(__file__).with_name("sm3_replay.py"),Path(__file__).parents[1]/"lqg-main/notebooks/tid.py"]])
    (output/"state_statistics.json").write_text(json.dumps(_plain(metrics),indent=2,allow_nan=False)+"\n")
    def fmt(value,d=3):return (f"{value:.2g}" if 0<abs(value)<10**(-d) else f"{value:.{d}f}") if np.isfinite(value) else "NA"
    time_rows=[["Condition","GO / scored s","Posterior T / N (scored)","MAP T / N (scored)"]]
    switch_rows=[["Condition","L/R switches / T s","Tracking losses / T s","Acquisitions / N s","T / N origin seconds"]]
    for row in times.itertuples():time_rows.append([row.label,f"{row.rawGoSec:.1f} / {row.scoredSec:.1f}",f"{row.posteriorTrackingFraction:.3f} / {row.posteriorNontrackingFraction:.3f}",f"{row.mapTrackingFraction:.3f} / {row.mapNontrackingFraction:.3f}"])
    for row in switches.itertuples():switch_rows.append([row.label,fmt(row.expectedTargetSwitchesPerTrackingSec),fmt(row.expectedTrackingLossesPerTrackingSec),fmt(row.expectedTrackingAcquisitionsPerNontrackingSec),f"{row.expectedTrackingOriginSec:.3f} / {row.expectedNontrackingOriginSec:.3f}"])
    prefix=str(output.relative_to(Path(output_dir).resolve().parent)).replace("\\","/")
    pages=[dict(title="SM3 held-out tracking and nontracking time",figure=f"{prefix}/sm3_state_time.png",figure_height=245,
        caption="Bars partition all actual GO time; table state fractions condition on scored time. These are time-weighted pooled summaries, not step counts or averages of trial percentages. Posterior-weighted occupancy is primary; strict-MAP labels are descriptive. Gray time is not nontracking. All scored steps contribute; the CCG minimum-run filter is not applied.",
        paragraphs=[f"Original frame timestamps cover {total.rawGoSec:.2f} s of GO; {total.scoredSec:.2f} s have scored model observations. Masked model support: {total.maskedSec:.2f} s; native timestamp gaps: {total.nativeGapSec:.2f} s; unmapped frame support: {total.unmappedFrameSec:.2f} s. Tracking means L or R; N means nontracking. MAP tied maxima remain separate ({total.mapTieSec:.3f} s).",
                    "Each scored step's posterior describes its entire displayed interval; substep gaze-sampling support is not resolved. L/R identify the initially left/right targets, fixed through crossings. Only held-out filtered CV states are used; the all-trial fit supplies no labels here. Prepared gaze includes zero-phase preprocessing, so these are model-based descriptions, not independent validation."],table=time_rows,column_widths=[75,120,145,145]),
        dict(title="SM3 held-out switching and observed bouts",figure=f"{prefix}/sm3_state_switches.png",figure_height=235,
        caption="Expected counts come from authentic filtered pairwise state posteriors, not multiplied marginals. Matrix rows normalize expected counts across the observed variable-duration intervals; self-transitions remain included. Rates divide by the matching origin-state exposure and use a log axis; table values are linear.",
        paragraphs=[f"Eligible adjacent intervals: {int(overall.nEligiblePairs):,}, spanning {overall.pairElapsedSec:.2f} s. Expected L/R target switches: {overall.expectedTargetSwitches:.2f}; tracking losses: {overall.expectedTrackingLosses:.2f}; acquisitions: {overall.expectedTrackingAcquisitions:.2f}. Strict-MAP descriptive counts are {int(overall.mapTargetSwitches)}, {int(overall.mapTrackingLosses)}, and {int(overall.mapTrackingAcquisitions)}, respectively. No transition crosses a trial, missing observation, nonconsecutive saved step, or native tracker gap. Late but valid display intervals remain included.",
                    "MAP bouts are observed fragments censored at trial/gap/missing/tied-state edges, not fitted switch probabilities converted to durations. "+"; ".join(f"{r['state']}: median {r['medianObservedSec']:.3f} s, {r['nBouts']} fragments ({r['nEdgeCensored']} edge-censored)" for r in bout_summary if r['representation']=='tracking')+". These summaries do not identify physical saccades or physiological latency."],table=switch_rows,column_widths=[65,105,105,105,105])]
    return dict(state_pages=pages,metrics=_plain(metrics))
