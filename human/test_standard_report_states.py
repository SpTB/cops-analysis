import numpy as np
import pandas as pd
import pytest

from standard_report_states import (aggregate_states, displayed_step_support,
                                    strict_map, summarize_trial, valid_transition_pairs, validate_cv_sidecar)


def fixture():
    joints = np.full((4,3,3), np.nan)
    joints[1] = [[.45,.15,.05],[.1,.1,0],[.05,.05,.05]]
    joints[2] = [[.5,.05,.05],[.05,.15,.1],[0,.05,.05]]
    joints[3] = [[.4,.1,.1],[.1,.1,.1],[0,.05,.05]]
    probability = np.vstack(([.7,.2,.1], joints[1:].sum(axis=1)))
    support = dict(duration=np.array([.1,.4,.1,.2]), native_gap_seconds=np.zeros(4),
                   native_gaps=np.empty((0,2)), raw_go_seconds=.8, unmapped_seconds=0,
                   native_gap_count=0)
    return probability, joints, support


def test_authentic_joints_actual_time_and_late_display_not_marginal_products():
    p, joint, support = fixture()
    occ, trans, _, bouts = summarize_trial(p,joint,np.ones(4,bool),np.arange(1,5),[0,.1,.5,.6],support,7)
    assert np.isclose(occ['expectedLeftSec']+occ['expectedRightSec'], .68)
    assert np.isclose(occ['expectedNontrackingSec'], .12)
    assert np.isclose(trans['expectedTargetSwitches'], .55)
    assert np.isclose(trans['expectedTrackingOriginSec'], .535)
    assert trans['nEligiblePairs'] == 3  # the valid .4-s display delay is retained
    assert trans['mapTargetSwitches'] == 0
    product_switches = sum(p[i-1,0]*p[i,1]+p[i-1,1]*p[i,0] for i in range(1,4))
    assert not np.isclose(trans['expectedTargetSwitches'], product_switches)
    assert len([b for b in bouts if b['representation']=='tracking']) == 1


def test_masks_native_gaps_and_nonconsecutive_steps_break_transitions_and_bouts():
    p,joint,support=fixture(); score=np.array([True,False,True,True])
    occ,trans,_,bouts=summarize_trial(p,joint,score,np.arange(1,5),[0,.1,.5,.6],support,2)
    assert np.isclose(occ['maskedSec'], .4) and trans['nEligiblePairs']==1
    tracked=[b for b in bouts if b['representation']=='tracking']
    assert len(tracked)==2 and all(b['leftCensored'] and b['rightCensored'] for b in tracked)
    assert valid_transition_pairs([1,2,4,5],[0,.1,.5,.6],np.ones(4,bool)).tolist()==[False,True,False,True]
    assert valid_transition_pairs([1,2,3,4],[0,.1,.5,.6],np.ones(4,bool),[[.22,.3]]).tolist()==[False,True,False,True]


def test_missing_and_tied_map_time_are_not_nontracking():
    p=np.array([[.5,.5,0],[np.nan,np.nan,np.nan],[.1,.1,.8]])
    assert strict_map(p,[True,False,True]).tolist()==[3,-1,2]


def test_sidecar_binding_rejects_in_sample_or_misaligned_state_data():
    p=np.array([[[.7,.2,.1],[.1,.2,.7]]]);score=np.array([[True,False]])
    hmm=dict(trialIdx=[7,7],step=[1,2],tRelSec=[.2,.3],scoreMask=[1,0],fold=[2,2],
        meta=dict(heldOut=True,rawSourceSha256='raw',inputExportSha256='input',fitConfigSha256='fit'),
        filtered=dict(pTLeft=[.7,np.nan],pTRight=[.2,np.nan],pNonTracking=[.1,np.nan]))
    args=([7],np.array([[1,2]]),np.array([[.2,.3]]),score,p,[2],hmm,
          dict(raw_source_sha256='raw',input_export_sha256='input'))
    validate_cv_sidecar(*args)
    with pytest.raises(ValueError,match='provenance'):validate_cv_sidecar(*args,config_sha256='wrong-fit')
    hmm['meta']['heldOut']=False
    with pytest.raises(ValueError,match='provenance'):validate_cv_sidecar(*args)
    hmm['meta']['heldOut']=True;hmm['filtered']['pTLeft'][1]=.9
    with pytest.raises(ValueError,match='missing support'):validate_cv_sidecar(*args)


def test_zero_origin_exposure_produces_missing_rate_not_false_zero():
    p=np.tile([0.,0.,1.],(3,1));joint=np.zeros((3,3,3));joint[0]=np.nan;joint[1:,2,2]=1
    support=dict(duration=np.full(3,.1),native_gap_seconds=np.zeros(3),native_gaps=[],raw_go_seconds=.3,unmapped_seconds=0,native_gap_count=0)
    occ,trans,matrix,_=summarize_trial(p,joint,np.ones(3,bool),[1,2,3],[0,.1,.2],support,1)
    occupancy=pd.DataFrame([dict(**occ,background=1.,visibility=.6,coherence=1.)])
    _,rates,matrices=aggregate_states(occupancy,pd.DataFrame([trans]),{1:matrix})
    assert np.isnan(rates.expectedTargetSwitchesPerTrackingSec.iloc[0])
    assert rates.expectedTrackingAcquisitionsPerNontrackingSec.iloc[0]==0
    assert matrices[matrices.origin=='L'].conditionalProbability.isna().all()


def test_observed_bouts_are_censored_fragments_not_inverse_switch_parameters():
    states=np.array([0,0,2,2,1,1]);p=np.eye(3)[states]
    joint=np.zeros((6,3,3));joint[0]=np.nan
    for t in range(1,6):joint[t,states[t-1],states[t]]=1
    support=dict(duration=np.full(6,.1),native_gap_seconds=np.zeros(6),native_gaps=[],raw_go_seconds=.6,unmapped_seconds=0,native_gap_count=0)
    _,_,_,bouts=summarize_trial(p,joint,np.ones(6,bool),np.arange(1,7),np.arange(6)*.1,support,1)
    three=[b for b in bouts if b['representation']=='three_state']
    assert [b['state'] for b in three]==['L','N','R']
    assert np.allclose([b['durationSec'] for b in three],.2)
    assert [b['leftCensored'] for b in three]==[True,False,False]
    assert [b['rightCensored'] for b in three]==[False,False,True]


def test_display_time_uses_original_frames_and_separates_native_missing_time():
    trial=dict(TrialStart=100.,TrialEnd=100.8,times=dict(stimOn=100.),
        flip_info=np.array([99.9,100.1,100.6,100.7])[:,None],frameStep=np.array([1,2,3,4]),
        Eye=dict(t=700+np.arange(401)*.002,n=401,ptbStart=100.,trackerStart=700.))
    support=displayed_step_support(trial,[1,2,3,4])
    np.testing.assert_allclose(support['duration'],[.1,.5,.1,.1],atol=1e-10)
    assert support['native_gap_count']==0
    trial['Eye']['t'][80:]+=.02
    missing=displayed_step_support(trial,[1,2,3,4])
    assert missing['native_gap_count']==1
    assert np.isclose(missing['native_gap_seconds'].sum(),.02,atol=1e-10)
    np.testing.assert_array_equal(missing['duration'],support['duration'])
