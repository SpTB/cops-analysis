"""Rejected blocks may supply causal learning evidence, never outcomes."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import sm3_history as history


def population_fold(number=1, *, visibility=.8):
    rows=[]
    for block,effect in ((1,.2),(2,-.4)):
        rows.append(dict(block=block,backgroundNoiseLvl=1.,targetVisibility=visibility,
            sensory_sd_typical_speed=.7*np.exp(effect),switch_rate_per_s=.3*np.exp(2*effect),
            acquisition_rate_per_s=1.4*np.exp(3*effect),loss_rate_per_s=.2*np.exp(4*effect),
            beta_velocity=.4,sigma_motor=.15,sensorimotor_latency_ms=60.,
            random_log_sensory=effect,random_log_switch_rate=2*effect,
            random_log_acquisition=3*effect,random_log_loss=4*effect))
    return dict(fold=number,block_parameter_table=pd.DataFrame(rows))


def fixture(tmp_path, n_trials=4):
    native=tmp_path/'native.mat';native.write_bytes(b'not read by injected loader')
    physical=pd.DataFrame([dict(block=1,export_path=str(native),internal_block=1),
        dict(block=2,export_path=str(native),internal_block=2),
        dict(block=3,export_path=str(native),internal_block=3)])
    model=dict(config=dict(process_q=.1,median_dt=.05,initial_sensory_sd=.001,
        initial_tracking_probability=.99,screen_area=400.),nontracking_emission_model=dict(kind='uniform'))
    artifact=dict(animal='kaki',date='2026.10.29',
        independent=dict(day_data=dict(animal='kaki',date='2026.10.29',
            blocks=[dict(block=1,source_blocks=(1,2))],physical_block_table=physical,
            config=dict(split_internal_blocks=True,background_noise_gt=0.,
                        background_values=None,convert_to_degrees=True)),
            block_results=[dict(block=1,model=model)],two_stage=dict(pooled_speed_scale=4.)),
        random_cv=dict(fold_results=[population_fold(1),population_fold(2)]))
    n_time=8
    t=np.arange(n_time)*.05
    x1=np.broadcast_to(np.column_stack((-3.+t*2,.2*t)),(n_trials,n_time,2)).copy()
    x2=np.broadcast_to(np.column_stack((3.+t,-.1*t)),(n_trials,n_time,2)).copy()
    mask=np.ones((n_trials,n_time),bool);mask[0,4]=False
    gaze=x1+.03;gaze[0,4]=np.nan
    data=dict(x1=x1,x2=x2,gaze=gaze,mask=mask,target_available=np.ones_like(mask),
        gaze_available=mask.copy(),trial_idx=np.arange(31,31+n_trials),
        t_rel=np.broadcast_to(t,(n_trials,n_time)).copy(),
        step=np.broadcast_to(np.arange(1,n_time+1),(n_trials,n_time)).copy(),
        background=np.ones(n_trials),visibility=np.full(n_trials,.8),
        joint_block=np.full(n_trials,3),joint_block_trial=np.arange(1,n_trials+1),
        position_unit='deg',screen_area=400.,source_rows=np.arange(n_trials))
    return artifact,data


def fake_evaluator(data, sd, beta, sigma, p_switch, acquire, loss, config, gate, **kwargs):
    assert kwargs['return_posterior'] is True
    # Must be population parameters rather than either source block estimate.
    assert sd==pytest.approx(.7)
    assert acquire==pytest.approx(1.4)
    assert loss==pytest.approx(.2)
    assert p_switch==pytest.approx(-np.expm1(-.3*config['median_dt']))
    shape=data['mask'].shape
    return dict(predictive=np.broadcast_to([.4,.4,.2],(*shape,3)).copy(),
        filtered=np.broadcast_to([.8,.1,.1],(*shape,3)).copy(),
        score_mask=data['mask'].copy(),sensory_variance=np.full((*shape,2),9.))


def test_population_recovery_removes_random_effects_exactly_not_averages():
    fold=population_fold()
    table=history.population_parameter_table(fold)
    assert len(table)==1
    row=table.iloc[0]
    assert row.sensory_sd_typical_speed==pytest.approx(.7)
    assert row.switch_rate_per_s==pytest.approx(.3)
    assert row.acquisition_rate_per_s==pytest.approx(1.4)
    assert row.loss_rate_per_s==pytest.approx(.2)
    assert not np.isclose(fold['block_parameter_table'].sensory_sd_typical_speed.mean(),row.sensory_sd_typical_speed)
    assert table.attrs['parameter_source']=='exact_saved_random_effect_removal'
    explicit=history.population_parameter_table({'population_parameter_table':table})
    pd.testing.assert_frame_equal(table,explicit)


def test_inconsistent_or_unrecoverable_population_cannot_be_guessed():
    fold=population_fold()
    fold['block_parameter_table'].loc[1,'random_log_sensory']=0.
    with pytest.raises(ValueError,match='common SM3 population'):
        history.population_parameter_table(fold)
    with pytest.raises(ValueError,match='recoverable'):
        history.population_parameter_table({'block_parameter_table':pd.DataFrame()})


def test_rejection_uses_actual_retained_source_blocks(tmp_path):
    artifact,data=fixture(tmp_path)
    artifact['independent']['day_data']['physical_block_table']['included']=True
    assert history.rejected_blocks(artifact).block.tolist()==[3]
    dependencies=history.native_export_dependencies(artifact)
    assert len(dependencies)==1 and dependencies[0]['exists']
    assert dependencies[0]['bytes']>0


def test_inference_only_rows_keep_causal_states_undelayed_senses_and_real_mask(tmp_path):
    artifact,data=fixture(tmp_path)
    before=deepcopy(artifact)
    with patch('sm3_day.minimize',side_effect=AssertionError('no refit')):
        table,audit=history.history_prediction_rows(artifact,
            loader=lambda *args,**kwargs:deepcopy(data),evaluator=fake_evaluator)
    assert len(table)==4*8-1
    assert set(table.block)=={3}
    assert set(table.fold)=={1,2}
    assert not table.vl_score_mask.any()
    assert table.sm3_history_only.all() and table.sm3_history_observed.all()
    assert set(table.prediction_role)=={'history_only'}
    assert not any(name.startswith('smoothed') or '_xi' in name for name in table)
    assert table.filtered_pTLeft.eq(.8).all()
    assert not ((table.trial_no==31)&(table.step==5)).any()
    # Emission SD is deliberately different in the fake evaluator. Never use
    # that delayed SD as the undelayed spatial sensory update covariance.
    assert table.sensory_sd_TLeft_deg.eq(3.).all()
    assert table.sm3_history_sd_left_deg.max()<3.
    assert not table.duplicated(history.KEYS).any()
    assert audit['n_trials']==4 and audit['n_rows']==31
    assert audit['undelayed_sensory']
    again,_=history.history_prediction_rows(artifact,loader=lambda *a,**k:deepcopy(data),evaluator=fake_evaluator)
    pd.testing.assert_frame_equal(table,again)
    assert all(table.groupby(['trial_no']).fold.nunique()==1)
    assert table[['trial_no','fold']].drop_duplicates().fold.value_counts().tolist()==[2,2]
    pd.testing.assert_frame_equal(artifact['random_cv']['fold_results'][0]['block_parameter_table'],
                                  before['random_cv']['fold_results'][0]['block_parameter_table'])


def test_real_cpu_history_inference_does_not_refit_or_export_pseudo_outcomes(tmp_path):
    artifact,data=fixture(tmp_path,n_trials=2)
    with patch('sm3_day.minimize',side_effect=AssertionError('must never optimize')):
        table,audit=history.history_prediction_rows(artifact,loader=lambda *args,**kwargs:deepcopy(data))
    assert not table.empty
    assert np.allclose(table[['filtered_pTLeft','filtered_pTRight','filtered_pNonTracking']].sum(axis=1),1.)
    assert np.all(np.isfinite(table[['sm3_history_sd_left_deg','sm3_history_sd_right_deg']]))
    assert not table.vl_score_mask.any()
    assert not any('_xi' in name or name.startswith('smoothed') for name in table)
    assert not ((table.trial_no==31)&(table.step==5)).any()
    assert audit['n_rows']==len(table)


def test_unknown_condition_and_missing_native_export_fail_without_guessing(tmp_path):
    artifact,data=fixture(tmp_path)
    data['visibility'][:]=.6
    with pytest.raises(ValueError,match='No unique saved population condition'):
        history.history_prediction_rows(artifact,loader=lambda *a,**k:deepcopy(data),evaluator=fake_evaluator)
    missing=deepcopy(artifact)
    missing['independent']['day_data']['physical_block_table'].loc[2,'export_path']=str(tmp_path/'missing.mat')
    with pytest.raises(FileNotFoundError,match='Existing native'):
        history.history_prediction_rows(missing,loader=lambda *a,**k:pytest.fail('must not load'))


def test_no_rejected_block_returns_empty_without_population_fit():
    artifact=dict(independent=dict(day_data=dict(blocks=[],physical_block_table=pd.DataFrame(
        columns=['block','export_path']))))
    table,audit=history.history_prediction_rows(artifact)
    assert table.empty and audit['n_rows']==0
