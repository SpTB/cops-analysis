"""Presentation contract checks independent of a particular participant."""
from copy import deepcopy
import math
import numpy as np
import pytest

from human.build_standard_human_report import compose_content, plain, validate_figures


def fixture():
    base = dict(title='Participant report', metrics=[{'value': 86, 'label': 'main trials'}],
        overview=['Pooled coverage'], overview_figure='qc.png',
        pages=[dict(title='Clocks and recording quality', figure='timing.png', paragraphs=['Original clocks']),
               dict(title='Illustrative native gaze', figure='native.png'),
               dict(title='Methods and reproducibility', paragraphs=['Original methods'],
                    table=[['Item','Choice'],['Vector CCG','Old geometric proxy'],['Uncertainty','Old']])])
    data = dict(base_content=base,
                fit_pages=[dict(title='SM3 fit'),dict(title='SM3 parameters')],
                state_pages=[dict(title='SM3 time allocation'),dict(title='SM3 switching')],
                calibration_pages=[dict(title='Calibration coverage and validation')])
    behavior = dict(selection_page=dict(title='Reward-directed selection'),
                    bias_page=dict(title='Tracking-state bias'))
    return base, data, behavior


def test_requested_order_preserves_opening_design_and_replaces_proxy():
    base,data,behavior=fixture();before=deepcopy(base)
    content=compose_content(base,data,behavior,'sm3.png')
    assert base==before
    assert content['metrics']==base['metrics'] and content['overview']==base['overview']
    assert content['pages'][0]==base['pages'][0]
    assert [page['title'] for page in content['pages']]==[
        'Clocks and recording quality','SM3 fit','SM3 parameters',
        'SM3 time allocation','SM3 switching',
        'SM3-based CCG across target visibility','Illustrative native gaze',
        'Reward-directed selection','Tracking-state bias','Calibration coverage and validation',
        'Methods and reproducibility']
    assert content['pages'][5]['figure']=='sm3.png'
    assert 'Old geometric proxy' not in str(content)
    assert 'held-out filtered SM3' in str(content['pages'][-1]['table'])


def test_no_silent_missing_model_or_calibration_sections():
    base,data,behavior=fixture();data['fit_pages']=[]
    with pytest.raises(ValueError,match='SM3 summary'):compose_content(base,data,behavior,'x.png')
    data['fit_pages']=[{'title':'SM3'}];data['calibration_pages']=[]
    with pytest.raises(ValueError,match='Calibration'):compose_content(base,data,behavior,'x.png')


def test_native_gaze_example_pages_stay_together():
    base, data, behavior = fixture()
    data['native_pages'] = [
        dict(title='Illustrative native gaze', figure='first.png'),
        dict(title='Illustrative native gaze (continued)', figure='second.png'),
    ]
    content = compose_content(base, data, behavior, 'sm3.png')
    selection_index = next(i for i, page in enumerate(content['pages'])
                           if page['title'] == 'Reward-directed selection')
    assert content['pages'][selection_index-2:selection_index] == data['native_pages']


def test_directional_choice_selection_trends_and_heatmap_follow_reward_choice():
    base, data, behavior = fixture()
    behavior['direction_pages'] = [dict(title='Left and up choices', figure='directions.png')]
    behavior['tracking_time_page'] = dict(title='Tracking over time', figure='tracking_time.png')
    behavior['selection_trends_page'] = dict(title='Selection across trials', figure='selection_trends.png')
    data['gaze_heatmap_pages'] = [
        dict(title='Gaze heatmap at first center', figure='heatmap_1.png'),
        dict(title='Gaze heatmap at second center', figure='heatmap_2.png'),
    ]
    content = compose_content(base, data, behavior, 'sm3.png')
    selection_index = next(i for i, page in enumerate(content['pages'])
                           if page['title'] == 'Reward-directed selection')
    assert content['pages'][selection_index+1] == behavior['direction_pages'][0]
    assert content['pages'][selection_index+2] == behavior['tracking_time_page']
    assert content['pages'][selection_index+3] == behavior['selection_trends_page']
    assert content['pages'][selection_index+4:selection_index+6] == data['gaze_heatmap_pages']
    data['gaze_heatmap_pages'] = []
    content = compose_content(base, data, behavior, 'sm3.png')
    assert content['pages'][selection_index+4] == behavior['bias_page']


def test_state_summaries_cannot_be_silently_omitted():
    base,data,behavior=fixture();data['state_pages']=[]
    with pytest.raises(ValueError,match='time allocation and switching'):
        compose_content(base,data,behavior,'x.png')


def test_methods_report_actual_cv_design_and_separate_final_fit():
    base,data,behavior=fixture()
    base['pages'][-1]['table'].append(['SM3','Old design'])
    data['metrics']={'fit':{'config':{'n_folds':5}}}
    content=compose_content(base,data,behavior,'x.png')
    methods=dict(content['pages'][-1]['table'][1:])
    assert '5-fold whole-trial CV' in methods['SM3']
    assert 'separate final all-eligible-trial fit' in methods['SM3']
    assert 'held-out filtered CV predictions' in methods['SM3']
    assert 'pairwise transition posteriors' in methods['State summaries']


def test_artifact_figures_cannot_escape_output(tmp_path):
    (tmp_path/'qc.png').write_bytes(b'placeholder')
    content={'overview_figure':'qc.png','pages':[{'figure':'../outside.png'}]}
    with pytest.raises(ValueError,match='materialized artifact'):validate_figures(content,tmp_path)


def test_missing_numeric_quantities_remain_missing():
    assert plain({'n':np.int64(4),'missing':np.nan,'values':np.array([1.,np.inf])})=={
        'n':4,'missing':None,'values':[1.,None]}
