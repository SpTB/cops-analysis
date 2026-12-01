"""Performance denominators, condition identity and recording boundaries."""
import numpy as np
import pandas as pd

from human.standard_report_performance import estimate_trend, points_by_condition, format_p


def test_condition_points_keep_controls_and_fractional_values_separate():
    trials = pd.DataFrame(dict(eligible=[True,True,True,True,False],
        background=[1,1,-1,-1,1],targetNum=[2,2,1,2,2],
        visibility=[.8,.8,1,1,.8],coherence=[1]*5,
        pointsEarned=[1.25,2.75,3.5,4.5,999.],recordingIndex=[1]*5))
    summary=points_by_condition(trials)
    noisy=summary[summary.background.eq(1)].iloc[0]
    assert noisy.nTrials==2 and noisy.meanPoints==2
    controls=summary[summary.background.eq(-1)].set_index('targetNum')
    assert controls.loc[1,'meanPoints']==3.5
    assert controls.loc[2,'meanPoints']==4.5
    assert controls.ciLow.isna().all()  # One trial cannot provide an interval.


def test_trend_is_invariant_to_recording_baseline_and_order():
    n=30
    trial=np.tile(np.arange(1,n+1),2)
    rec=np.repeat([1,2],n)
    x=(trial-(n+1)/2)/10
    y=1+.2*x+.1*np.cos(trial)+.4*(trial%2)
    data=pd.DataFrame(dict(eligible=True,targetNum=2,background=1,
        visibility=np.where(trial%2,.8,1),coherence=1,jointBlock=1,
        recordingIndex=rec,mainTrialNumber=trial,trial10=x,error=y))
    original,_=estimate_trend(data,'error')
    changed=data.copy()
    changed.loc[changed.recordingIndex.eq(2),'error']+=100
    changed['recordingIndex']=3-changed.recordingIndex
    shifted,_=estimate_trend(changed,'error')
    np.testing.assert_allclose([original['changePer10Trials'],original['standardError']],
        [shifted['changePer10Trials'],shifted['standardError']],atol=1e-11)


def test_no_trend_is_reported_without_within_condition_support():
    data=pd.DataFrame(dict(eligible=[True]*3,targetNum=2,background=1,
        visibility=[.8,.9,1],coherence=1,jointBlock=1,recordingIndex=1,
        mainTrialNumber=[1,2,3],trial10=[0,.1,.2],error=[1,2,3]))
    result,model=estimate_trend(data,'error')
    assert not result['available'] and model is None


def test_small_p_values_are_not_reported_as_zero():
    assert format_p(.0003)=='<0.001'
    assert format_p(.31)=='0.31'
    assert format_p(None)=='Unavailable'


def test_points_and_accuracy_keep_their_own_denominators():
    n=20
    trial=np.arange(n)
    data=pd.DataFrame(dict(eligible=True,targetNum=2,background=1,
        visibility=1,coherence=1,jointBlock=1,recordingIndex=1,
        mainTrialNumber=trial+1,trial10=trial/10,
        error=1+.1*np.sin(trial),points=10+np.cos(trial)))
    data.loc[n-1,'error']=np.nan
    accuracy,_=estimate_trend(data,'error')
    points,_=estimate_trend(data,'points')
    assert accuracy['nTrials']==19 and points['nTrials']==20
