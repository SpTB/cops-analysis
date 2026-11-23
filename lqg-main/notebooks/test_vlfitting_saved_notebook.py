"""The saved-fit notebook reuses existing widgets and never fits models."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock


ROOT = Path(__file__).resolve().parent


def notebook_cells():
    notebook = json.loads((ROOT/'2.2.exloreVL2.ipynb').read_text(encoding='utf8'))
    assert notebook['nbformat'] == 4
    return notebook['cells']


def test_all_code_cells_compile_and_outputs_are_clean():
    for index, cell in enumerate(notebook_cells()):
        if cell['cell_type'] != 'code':
            continue
        assert cell['execution_count'] is None
        assert cell['outputs'] == []
        compile(''.join(cell['source']), f'2.2.exloreVL2:cell{index}', 'exec')


def test_defaults_are_downloaded_lychee_batch_and_exact_single_fold():
    sources = [''.join(cell['source']) for cell in notebook_cells() if cell['cell_type'] == 'code']
    assignments = {}
    for source in sources:
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Assign):
                try:
                    value = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    continue
                assignments.update({target.id:value for target in node.targets if isinstance(target, ast.Name)})
    assert assignments['ANIMAL'] == 'lychee'
    assert assignments['SOURCE'] == 'batch'
    assert assignments['FIT_PATH'] is None
    assert assignments['INSPECT_FOLD'] is None
    assert assignments['SHOW_TRIAL_INSPECTOR'] is False
    combined = '\n'.join(sources)
    assert 'vl_results.select_fold_for_session(' in combined
    assert 'vl_results.load_batch_session(' in combined
    assert 'vl_results.load_local_session(' in combined
    assert 'prepared_history=frozen_history' in combined
    assert 'vl2_all_results_20261103' in combined
    assert 'vl2_empirical_inputs_all_20261102' in combined
    assert assignments['SPATIAL_COVERAGE'] == 'common'
    assert assignments['SPATIAL_ADAPTATION_SD'] == 1.
    assert assignments['SPATIAL_INCLUDE_INITIAL_BLOCK'] is False
    assert assignments['SPATIAL_FIELD_REFERENCE'] == 'task_mapping'
    assert assignments['SPATIAL_FIELD_METRIC'] == 'belief_reward'
    assert 'analyze_saved_spatial(' in combined
    assert 'reuse_payloads=' in combined


def test_existing_factories_reused_without_fitting_or_duplicate_display():
    calls = []
    for cell in notebook_cells():
        if cell['cell_type'] != 'code':
            continue
        calls.extend(node for node in ast.walk(ast.parse(''.join(cell['source']))) if isinstance(node, ast.Call))
    attributes = [node.func.attr for node in calls if isinstance(node.func, ast.Attribute)]
    assert attributes.count('build_value_inspector_models') == 1
    assert attributes.count('make_value_reward_event_inspector') == 1
    assert attributes.count('make_value_trial_belief_inspector') == 1
    assert not any(name.startswith(('fit_', 'simulate_')) for name in attributes)
    for node in calls:
        if isinstance(node.func, ast.Name) and node.func.id == 'display':
            assert not any(isinstance(arg, ast.Name) and arg.id.endswith('INSPECTOR') for arg in node.args)


def test_spatial_sections_expose_all_requested_measures_and_censoring():
    cells = {cell['id']: cell for cell in notebook_cells()}
    assert {'spatial-evaluate', 'spatial-summary-plot', 'spatial-trial-plot',
            'spatial-relocation-plot', 'spatial-block-diagnostics'} <= cells.keys()
    methods = ''.join(cells['spatial-methods']['source'])
    for phrase in ('first **observed trial end**', 'right-censored', 'Reward 0',
                   'uniform', 'physical reward SD', 'baseline',
                   'displayed map itself', 'S_t = sum_x'):
        assert phrase in methods


def test_frozen_start_improvement_follows_absolute_relocation_plot():
    cells = notebook_cells()
    ids = [cell['id'] for cell in cells]
    index = ids.index('spatial-relocation-plot')
    assert ids[index+1:index+3] == ['spatial-improvement-methods', 'spatial-improvement-plot']
    methods = ''.join(cells[index+1]['source'])
    for phrase in ('absolute', 'frozen Reward 0', 'same new Gaussian', 'next relocation',
                   'Counts can decrease', 'no model refitting'):
        assert phrase in methods
    plot = Mock(return_value=('figure', 'axis', 'table'))
    namespace = dict(spatial_diagnostics={'trials': __import__('pandas').DataFrame({'is_relocation': [True]})},
        vl_spatial_plot=SimpleNamespace(plot_spatial_reward_improvement=plot),
        SPATIAL_PLOT_ANIMAL='lychee', SPATIAL_MAX_RELOCATION_TRIALS=60,
        SPATIAL_MIN_BLOCKS_PER_POINT=1, display=Mock())
    exec(compile(''.join(cells[index+2]['source']), 'spatial-improvement-plot', 'exec'), namespace)
    assert plot.call_args.kwargs == dict(animal='lychee', max_trials=60, min_blocks=1)
    assert namespace['spatial_improvement_table'] == 'table'


def spatial_live_namespace():
    analyze = Mock(return_value={'coverage': 'coverage', 'summary': 'summary', 'metadata': {}})
    return dict(vl_spatial_flow=SimpleNamespace(analyze_saved_spatial=analyze),
        vl2_fit={'already': 'loaded'}, SPATIAL_SESSION_IDS=None, SPATIAL_MODELS=None,
        ANIMAL='lychee', SPATIAL_COVERAGE='common', SPATIAL_FOLD=None,
        BATCH_INPUT_DIR=None, DATA_ROOT='raw', OUTPUT_ROOT='output',
        SPATIAL_CACHE_DIR='cache', SPATIAL_RESUME=True, SPATIAL_ADAPTATION_SD=1.,
        SPATIAL_INCLUDE_INITIAL_BLOCK=False, SPATIAL_FIELD_REFERENCE='task_mapping',
        SPATIAL_REUSE_VIEWER=True, display=Mock())


def run_spatial_cell(namespace):
    source = ''.join(next(cell for cell in notebook_cells() if cell['id'] == 'spatial-evaluate')['source'])
    exec(compile(source, 'spatial-evaluate', 'exec'), namespace)
    return namespace['vl_spatial_flow'].analyze_saved_spatial.call_args.kwargs['reuse_payloads']


def test_spatial_cell_reuses_old_live_maps_without_new_payload_variable():
    namespace = spatial_live_namespace()
    selection = dict(session_id='existing_session', fold=2)
    namespace.update(inspect_session_id='existing_session',
        inspect_session={'session_id': 'existing_session'},
        inspection_fit={'inspection_source': {'selection': selection}},
        BELIEF_INSPECTOR_MODELS={'RW': {'name': 'rescorla_wagner'}})
    assert 'VIEWER_PAYLOAD' not in namespace
    payload = run_spatial_cell(namespace)['existing_session']
    assert payload['models'] is namespace['BELIEF_INSPECTOR_MODELS']
    assert payload['session'] is namespace['inspect_session']
    assert payload['fit'] is namespace['inspection_fit']
    assert payload['selection'] is selection
    assert payload['history'] is None


def test_spatial_cell_ignores_stale_payload_and_allows_absent_or_disabled_viewer():
    namespace = spatial_live_namespace()
    namespace['VIEWER_PAYLOAD'] = {'stale': True}
    assert run_spatial_cell(namespace) is None
    namespace.update(inspect_session_id='current', inspect_session={'session_id': 'current'},
        inspection_fit={'inspection_source': {'selection': {'session_id': 'current', 'fold': 1}}},
        BELIEF_INSPECTOR_MODELS={'RW': {'name': 'rescorla_wagner'}}, frozen_history='current history')
    payload = run_spatial_cell(namespace)['current']
    assert payload['history'] == 'current history'
    assert 'stale' not in payload
    namespace['SPATIAL_REUSE_VIEWER'] = False
    assert run_spatial_cell(namespace) is None


def test_spatial_cell_does_not_relabel_mismatched_existing_maps():
    namespace = spatial_live_namespace()
    namespace.update(inspect_session_id='new', inspect_session={'session_id': 'old'},
        inspection_fit={'inspection_source': {'selection': {'session_id': 'old', 'fold': 1}}},
        BELIEF_INSPECTOR_MODELS={'RW': {}})
    assert run_spatial_cell(namespace) is None
