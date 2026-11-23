"""History-only joins and rejected-middle-block learning remain separate from scoring."""
from copy import deepcopy
import numpy as np
import pandas as pd
import pytest

import vallearn
import sm3_exports
import vlfitting as fit
from vlfitting_history import nonrefractory_duration
from test_vlfitting import dataset


def sidecar_rows():
    rows=pd.DataFrame(dict(block=[2,2],trial_no=[2,2],step=[1,2],
        filtered_pTLeft=[.6,.7],filtered_pTRight=[.3,.2],filtered_pNonTracking=[.1,.1],
        predictive_pTLeft=[.5,.6],predictive_pTRight=[.3,.3],predictive_pNonTracking=[.2,.1],
        sensory_sd_TLeft_deg=[.4,.5],sensory_sd_TRight_deg=[.5,.6],sensorimotor_latency_ms=150.,
        sm3_history_only=True,sm3_history_observed=True,vl_score_mask=False,
        fold=[1,2],prediction_role='history_only'))
    for side in ('left','right'):
        for coordinate in ('x','y'):
            rows[f'sm3_history_mean_{side}_{coordinate}_deg']=1.
            rows[f'sm3_history_target_{side}_{coordinate}_deg']=1.
        rows[f'sm3_history_sd_{side}_deg']=.4
    return rows


def test_cheap_notebook_audit_exposes_history_only_counts_without_reconstruction():
    value = dataset()
    steps = value['sessions'][0]['steps']
    steps['sm3_history_only'] = steps.trial.eq(2)
    audit = fit.audit_inputs(value).set_index('trial')
    assert audit.loc[1, 'n_steps_history_only_inferred'] == 0
    assert audit.loc[2, 'n_steps_history_only_inferred'] == 40
    assert 'state_coverage' in audit


def test_history_only_join_fills_missing_states_without_creating_outcomes(monkeypatch):
    steps=pd.DataFrame(dict(trial=[1,2,2,3],step=[1,1,2,1],target_num=2,
        choice_p_left=[.8,np.nan,np.nan,.7],choice_p_right=[.1,np.nan,np.nan,.2],
        choice_p_nontracking=[.1,np.nan,np.nan,.1],choice_xi_LL=[.6,np.nan,np.nan,.5],
        sensory_sd_TLeft_deg=.9,sensory_sd_TRight_deg=1.,sm3_sensorimotor_latency_ms=200.))
    before=steps.copy(deep=True)
    monkeypatch.setattr(sm3_exports,'load_learning_history_predictions',lambda *a,**k:
        (sidecar_rows(),{'fingerprint':'test-sidecar'}))
    result,provenance=vallearn._attach_sm3_history_predictions(steps,'saved_predictions.csv',2,'filtered')
    np.testing.assert_array_equal(result.loc[[0,3],'choice_p_left'],before.loc[[0,3],'choice_p_left'])
    assert result.loc[[1,2],'choice_p_left'].tolist()==[.6,.7]
    assert result.loc[[1,2],'choice_xi_LL'].isna().all()
    assert not result.loc[[1,2],'vl_score_mask'].any()
    assert result.loc[[1,2],'sm3_history_only'].all()
    assert result.loc[[1,2],'sm3_sensorimotor_latency_ms'].eq(150.).all()
    assert provenance['n_attached_steps']==2
    pd.testing.assert_frame_equal(steps,before)


def test_history_only_join_refuses_to_overwrite_existing_states(monkeypatch):
    steps=pd.DataFrame(dict(trial=[2,2],step=[1,2],target_num=2,
        choice_p_left=[.8,np.nan],choice_p_right=[.1,np.nan],choice_p_nontracking=[.1,np.nan]))
    monkeypatch.setattr(sm3_exports,'load_learning_history_predictions',lambda *a,**k:(sidecar_rows(),{}))
    with pytest.raises(ValueError,match='overlaps existing'):
        vallearn._attach_sm3_history_predictions(steps,'saved_predictions.csv',2,'filtered')


def three_trial_dataset():
    value=dataset();session=value['sessions'][0]
    third=session['steps'].loc[session['steps'].trial.eq(2)].copy()
    third['trial']=3
    third[['step_onset_abs','step_offset_abs']]+=4.
    session['steps']=pd.concat([session['steps'],third],ignore_index=True)
    extra=session['events'].loc[session['events'].trial.eq(2)].copy()
    extra['trial']=3;extra['reward_time_abs']+=4.
    session['events']=pd.concat([session['events'],extra],ignore_index=True)
    session['sensory_mean_deg']=np.concatenate([session['sensory_mean_deg'],session['sensory_mean_deg'][40:]])
    session['sensory_sd_deg']=np.concatenate([session['sensory_sd_deg'],session['sensory_sd_deg'][40:]])
    steps=session['steps'];steps['sm3_block_included']=~steps.trial.eq(2)
    steps['sm3_history_only']=steps.trial.eq(2)
    steps['sm3_history_observed']=steps.trial.eq(2)
    steps['target_num']=2
    return value


def test_rejected_middle_trial_changes_later_beliefs_but_never_scores():
    value=three_trial_dataset()
    session=value['sessions'][0]
    original=deepcopy(value)
    options=dict(grid_shape=5,engine='numpy',sensory_representation='provided',
                 max_gap_sec=.101,min_bout_age_sec=0)
    full=fit.prepare_dataset(value,**options)
    assert set(full['frame'].trial)=={1,3}
    assert full['histories'][0]['n_steps']==120
    assert full['history_coverage'].iloc[0].history_only_evidence_steps==40
    # Change only evidence in the excluded middle block. Later predictions
    # must respond even though that block never supplies likelihood outcomes.
    alternative=deepcopy(value)
    alternative['sessions'][0]['steps'].loc[lambda t:t.trial.eq(2),['choice_p_left','choice_p_right']]=[1.,0.]
    second=fit.prepare_dataset(alternative,**options)
    for model,params in [('positive_evidence',{'alpha':1.}),('rescorla_wagner',{'alpha':1.}),
            ('pearce_hall',{'alpha':1.,'eta':.5}),
            ('dual_timescale',{'alpha_fast':2.,'alpha_slow':.5,'fast_weight':.5})]:
        first_values=fit.replay_aligned(full,model,params)
        second_values=fit.replay_aligned(second,model,params)
        later=full['frame'].trial.eq(3).to_numpy()
        assert np.max(np.abs(first_values[later]-second_values[later]))>1e-9
    pd.testing.assert_frame_equal(session['steps'],original['sessions'][0]['steps'])


def test_zero_reward_uncovered_middle_trial_still_requires_explicit_pause():
    value=three_trial_dataset();session=value['sessions'][0]
    session['steps'].loc[session['steps'].trial.eq(2),['choice_p_left','choice_p_right']]=np.nan
    session['steps'].loc[session['steps'].trial.eq(2),'sm3_history_only']=False
    session['events']=session['events'].loc[~session['events'].trial.eq(2)].copy()
    kwargs=dict(grid_shape=5,engine='numpy',sensory_representation='provided',max_gap_sec=.101,min_bout_age_sec=0)
    with pytest.raises(ValueError,match='0 rewards and'):
        fit.prepare_dataset(value,**kwargs)
    with pytest.warns(RuntimeWarning,match='PAUSED'):
        prepared=fit.prepare_dataset(value,missing_history_policy='pause',**kwargs)
    coverage=prepared['history_coverage'].iloc[0]
    assert coverage.missing_history_trials==[2]
    assert coverage.fully_uncovered_trial_nonrefractory_exposure_sec>0
    assert coverage.unobserved_nonrefractory_exposure_sec>0


def test_refractory_coverage_does_not_count_forced_omissions():
    history=dict(onset=np.array([0.,.1,.2,.3]),offset=np.array([.1,.2,.3,.4]),
        event_count=np.array([1,0,1,0]),event_times=np.array([[.05],[0.],[.25],[0.]]),refractory_period=.25)
    # The two refractory windows overlap: union [.05,.5].
    np.testing.assert_allclose(nonrefractory_duration(history),[.05,0.,0.,0.],atol=1e-15)
