"""Learning-history coverage, independent of block likelihood eligibility.

Unknown intervals are censored, not observed reward omissions. Physical reward
timestamps remain available to the replay's refractory clock. A wholly missing
middle trial must never disappear just because it contains no reward release.
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd


def nonrefractory_duration(history):
    """Exact physical step duration outside the union of reward refractory windows."""
    onset,offset=(np.asarray(history[key],float) for key in ('onset','offset'))
    counts=np.asarray(history['event_count'],int)
    times=np.asarray(history['event_times'],float)
    releases=times[np.arange(times.shape[1])[None,:] < counts[:,None]]
    refractory=float(history.get('refractory_period',0.))
    duration=np.maximum(offset-onset,0.)
    if not len(releases) or refractory<=0:return duration
    starts=[];ends=[]
    for start in np.sort(releases):
        end=float(start)+refractory
        if ends and start<=ends[-1]:ends[-1]=max(ends[-1],end)
        else:starts.append(float(start));ends.append(end)
    starts,ends=np.asarray(starts),np.asarray(ends)
    lengths=ends-starts
    prefix=np.r_[0.,np.cumsum(lengths)]
    def measure(time):
        indices=np.searchsorted(starts,time,side='right')-1
        valid=indices>=0
        result=np.zeros_like(time)
        chosen=indices[valid]
        result[valid]=prefix[chosen]+np.minimum(time[valid]-starts[chosen],lengths[chosen])
        return result
    return np.maximum(duration-(measure(offset)-measure(onset)),0.)


def validate_history_coverage(session,history,frame,alignments,policy):
    """Audit the full causal prefix needed by retained outcome/latency rows.

    Partial missing samples (including sensory burn-in) are censored and counted,
    not promoted to confident nontracking. Strict rejection applies to wholly
    uncovered trials before retained outcomes, including zero-reward trials.
    Terminal history outside every scored row's dependency prefix is reported
    separately and does not prevent a valid earlier fit.
    """
    if policy not in ('error','pause'):raise ValueError('missing_history_policy must be error or pause')
    steps=session['steps']
    count=len(steps)
    required_end=-1
    if len(frame):
        rows=frame['_source_row'].to_numpy(int)
        if np.any(rows<0) or np.any(rows>=count):raise ValueError('Scored history source rows are outside the physical session')
        required_end=int(rows.max())
        scored=np.zeros(count,bool);scored[rows]=True
        for alignment in alignments:
            destinations=np.asarray(alignment['destination_rows'],int)
            used=scored[destinations] & (np.asarray(alignment['weights'])>0)
            sources=np.asarray(alignment['source_rows'],int)[used]
            if len(sources):required_end=max(required_end,int(sources.max()))
    inverse=np.asarray(history.get('inverse_order',np.arange(count)),int)
    if 'learning_input_available' in history:
        available=np.asarray(history['learning_input_available'],bool)
    else:
        available=(np.asarray(history['state_probability_available'],bool)
                   & np.any(np.asarray(history['sensory_valid'],bool),axis=1))
    if available.shape!=(count,):raise ValueError('Learning availability differs from physical session rows')
    censored_single=np.asarray(history.get('single_target_tracking_censored',np.zeros(count,bool)),bool)
    trials=steps.trial.to_numpy(int)
    missing=[int(t) for t in pd.unique(trials)
             if not np.any(available[trials==t]) and not np.all(censored_single[trials==t])]
    required=np.arange(count)<=required_end
    required_trials=set(trials[required])
    relevant=[t for t in missing if t in required_trials]
    tail=[t for t in missing if t not in required_trials]
    events=session.get('events',pd.DataFrame())
    missing_rewards=int(events.trial.isin(relevant).sum()) if len(events) else 0
    tail_rewards=int(events.trial.isin(tail).sum()) if len(events) else 0
    durations=np.maximum(np.asarray(history['offset'])-np.asarray(history['onset']),0.)[inverse]
    nonrefractory=nonrefractory_duration(history)[inverse]
    event_count=np.asarray(history['event_count'],int)[inverse]
    unknown=required & ~available
    repaired=steps.get('sm3_history_only',pd.Series(False,index=steps.index)).fillna(False).to_numpy(bool)
    coverage=dict(session_id=session.get('session_id'),animal=session.get('animal'),n_steps=count,
        available_evidence_steps=int(available.sum()),
        assumed_single_target_tracking_steps=int(np.sum(history.get('single_target_tracking_assumed',np.zeros(count,bool)))),
        censored_single_target_gaze_steps=int(censored_single.sum()),
        reward_events_censored_single_target_gaze=int(history.get('n_reward_events_censored_single_target_gaze',0)),
        missing_history_trials=relevant,reward_events_without_trial_evidence=missing_rewards,
        unscored_tail_missing_history_trials=tail,unscored_tail_rewards_without_trial_evidence=tail_rewards,
        scored_intervals=len(frame),required_history_last_row=required_end,
        required_history_last_trial=int(trials[required_end]) if required_end>=0 else None,
        missing_history_policy=policy,
        history_only_evidence_steps=int(np.sum(repaired & available)),
        history_only_evidence_trials=int(len(np.unique(trials[repaired & available]))),
        unobserved_learning_steps=int(unknown.sum()),
        unobserved_learning_duration_sec=float(durations[unknown].sum()),
        unobserved_nonrefractory_exposure_sec=float(nonrefractory[unknown].sum()),
        reward_events_in_unobserved_intervals=int(event_count[unknown].sum()),
        fully_uncovered_trial_nonrefractory_exposure_sec=float(nonrefractory[required & np.isin(trials,relevant)].sum()),
        coverage_semantics='observed learning evidence, not block likelihood eligibility; missing samples are not omissions')
    if relevant:
        detail=(f"{session.get('session_id')}: fully uncovered learning-history trials {relevant} "
                f"contain {missing_rewards} rewards and "
                f"{coverage['fully_uncovered_trial_nonrefractory_exposure_sec']:.3f}s unobserved non-refractory exposure "
                'BEFORE later retained outcomes. ')
        if policy=='error':
            raise ValueError(detail+'Generate matching history-only SM3 estimates for usable rejected-block trials, '
                "or explicitly use missing_history_policy='pause'. Missing measurements are not invented.")
        warnings.warn(detail+'Learning and associability updates are explicitly PAUSED on these trials; '
            'physical reward timestamps remain for refractory timing. This is an incomplete-history approximation.',RuntimeWarning)
        order=np.asarray(history['order'],int)
        paused=np.isin(trials[order],relevant)
        history['learning_interval_observed']=np.array(history['learning_interval_observed'],copy=True)
        history['learning_interval_observed'][paused]=False
        history['probabilities']=np.array(history['probabilities'],copy=True)
        history['probabilities'][paused]=0.
        history['paused_history_trials']=relevant
    return coverage
