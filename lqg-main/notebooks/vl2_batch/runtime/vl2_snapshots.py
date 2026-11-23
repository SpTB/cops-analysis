"""Portable, bounded-memory belief replay for selected empirical VL2 fits.

Numerical update equations live in the frozen production learner modules.
This module observes their original boundaries, saves sparse raw carries, and
selects the exact fitted parameter set supplied by its caller. It never averages
cross-validation parameters or inserts additional omission-update intervals.

After downloading the full-results archive AND its matching inputs bundle,
run from the unpacked package directory (no refit, GPU, or raw MATLAB needed)::

    from pathlib import Path
    from vl2_snapshots import snapshot_from_selected_result
    run = Path('/path/to/unpacked/full_results')
    result = run / 'selected/lychee/pearce_hall/fold_01/result.json'
    picture = snapshot_from_selected_result(
        '/path/to/unpacked/inputs', result,
        'rewSwitches_lychee_2026.10.15_s01', trial=12, reward=2,
        phase='after', checkpoint_dir=run /
        'snapshots/lychee/pearce_hall/fold_01/rewSwitches_lychee_2026.10.15_s01')
    # picture['normalized_map']: spatial display, not a raw restart state.
    # picture['raw_field']: rate field; DT also returns fast/slow components.

Use phase='trial_start' or 'trial_end' without reward to inspect trial bounds;
reward=0 also denotes trial start. Use original_row=N for a recorded sample,
or an exact original time_abs. No arbitrary interior-time subdivisions are
inserted. The selected result supplies the exact out-of-fold parameters and
must match the bundle and its held-out session. Never average fold parameters.
The ideal observer and SG use exact full replay from the original physical-file
start; the six pre-existing associative/fixed families retain their established
replay behavior. SG observer carries include detector Z, but do not advertise
an unsupported restart API. Other associative learners resume sparse carries.
Ideal trial-end omission evidence is retained across the following trial reset.
"""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
import sys
import time

import numpy as np

SCHEMA = 'vl2-snapshot-archive-v1'
STATE_SCHEMA = 'vl2-raw-state-v1'


def _modules():
    source = str(Path(__file__).resolve().parent/'src')
    if source not in sys.path:
        sys.path.insert(0, source)
    import vlfitting_learners as learners
    if 'state_callback' not in inspect.signature(learners._numpy_replay).parameters:
        raise RuntimeError('Snapshot replay requires this archive\'s frozen learner module; restart with its src directory first')
    return learners


def _family(value):
    name = str(value).lower().replace('-', '_').replace(' ', '_')
    if name in {'sg', 'surprise_gain', 'surprise_gated_rw'}:
        return 'surprise_gated_rw'
    if name in {'perfect', 'perfect_learner', 'ideal', 'ideal_observer'}:
        return 'ideal_observer'
    return _modules()._family(name)


def _surprise_module():
    _modules()  # Establish this archive's frozen source directory.
    import vlfitting_surprise
    return vlfitting_surprise


def _json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def _atomic_json(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(payload, indent=2, default=_json, allow_nan=False)+'\n', encoding='utf-8')
    temporary.replace(path)


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _replay_source_hash(family):
    if family == 'surprise_gated_rw':
        return _file_hash(_surprise_module().__file__)
    if family=='ideal_observer':
        _modules()
        import rewlearn
        return _file_hash(rewlearn.__file__)
    return _file_hash(_modules().__file__)


def history_fingerprint(history):
    """Hash only immutable replay inputs, never temporary/device caches."""
    digest = hashlib.sha256()
    names = ('initial_shape','factor_x','factor_y','probabilities','onset','offset',
        'trial_start','event_times','event_count','learning_interval_observed','order','inverse_order','axis')
    for name in names:
        array = np.ascontiguousarray(history[name])
        digest.update(json.dumps([name,array.dtype.str,array.shape],separators=(',',':')).encode())
        digest.update(memoryview(array).cast('B'))
    constants = {name:history[name] for name in ('credit_scale','readout_scale','eligibility_tau',
        'refractory_period','maximum_rate','value_scale','n_steps','px_per_degree','texture_center_px',
        'reward_map_rect_px')}
    constants.update(prior_type=history.get('prior_type'),prior_sd_deg=history.get('prior_sd_deg'))
    digest.update(json.dumps(constants,sort_keys=True,default=_json).encode())
    return digest.hexdigest()


def _parameter_signature(family, parameters):
    if family == 'ideal_observer':
        values = dict(parameters or {})
    elif family == 'surprise_gated_rw':
        values = _surprise_module()._parameters(parameters).tolist()
    else:
        values = _modules()._parameters(family,parameters).tolist()
    return hashlib.sha256(json.dumps([family,values],sort_keys=True,default=_json).encode()).hexdigest()


def _copy_state(state):
    return {key:(np.asarray(value).copy() if isinstance(value,np.ndarray) else value)
            for key,value in state.items() if not callable(value)}


def _state_to_file(state, path, family):
    scalar = {key:value for key,value in state.items()
              if key not in ('rate','fast','slow','eligibility','refractory_until')}
    arrays = dict(fast=np.asarray(state['fast']),eligibility=np.asarray(state['eligibility']),
        refractory_until=np.asarray(state['refractory_until']),
        metadata_json=np.asarray(json.dumps(scalar,sort_keys=True,default=_json,allow_nan=False)))
    if family == 'dual_timescale':
        arrays['slow'] = np.asarray(state['slow'])
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream,**arrays)
    temporary.replace(path)


def _state_from_file(path, history):
    with np.load(path,allow_pickle=False) as saved:
        state = json.loads(str(saved['metadata_json']))
        state.update(fast=saved['fast'].copy(),eligibility=saved['eligibility'].copy(),
            refractory_until=float(saved['refractory_until']))
        state['slow'] = saved['slow'].copy() if 'slow' in saved else np.asarray(history['initial_shape']).copy()
    if state.get('schema') != STATE_SCHEMA:
        raise ValueError('Unsupported learner-state archive schema')
    return state


def _trial_vector(history, session):
    if session is not None and 'steps' in session:
        values = np.asarray(session['steps']['trial'],int)
        if len(values) != int(history['n_steps']):
            raise ValueError('Session trial rows do not match replay history')
        return values
    ordered = np.cumsum(np.asarray(history['trial_start'],int))
    return ordered[np.asarray(history['inverse_order'],int)]


def export_trial_checkpoints(history, family, parameters, output_dir, *, session=None,
                             provenance=None, expected_values=None, rtol=5e-7, atol=1e-8,
                             collect_clipping_diagnostics=True, persistence_sec=10.):
    """Stream raw pre-step carries at trial starts, only for a selected fit.

    Associative checkpoints use the shared NumPy float64 reference recurrence.
    A provided fitted-engine raw target-value array is checked for parity.
    Ideal states currently use a bounded full-replay query fallback, explicitly
    recorded in the index. No ideal display map is mislabelled as resumable.
    This audit archive collects bounded actual pre-clip update counts during
    the same recurrence by default. No second spatial replay is performed.
    """
    started = time.perf_counter()
    family = _family(family)
    parameters = dict(parameters or {})
    if family == 'surprise_gated_rw':
        return _export_surprise_checkpoints(history, parameters, output_dir,
            session=session, provenance=provenance, expected_values=expected_values,
            rtol=rtol, atol=atol, collect_clipping_diagnostics=collect_clipping_diagnostics,
            persistence_sec=persistence_sec)
    output = Path(output_dir)
    output.mkdir(parents=True,exist_ok=True)
    index_path = output/'index.json'
    fingerprint = history_fingerprint(history)
    parameter_hash = _parameter_signature(family,parameters)
    replay_hash = _replay_source_hash(family)
    if index_path.exists():
        previous = json.loads(index_path.read_text(encoding='utf-8'))
        if (previous.get('schema') != SCHEMA or previous.get('history_sha256') != fingerprint
                or previous.get('parameter_sha256') != parameter_hash
                or previous.get('replay_source_sha256') != replay_hash):
            raise ValueError('Snapshot directory belongs to different inputs/parameters; refusing overwrite')
        for item in previous.get('checkpoints',[]):
            path = output/item['file']
            if not path.is_file() or _file_hash(path) != item['sha256']:
                raise ValueError('A saved state checkpoint is absent/corrupt; restore or rebuild this cache explicitly')
        if collect_clipping_diagnostics and 'clipping_diagnostics' not in previous:
            raise ValueError('Snapshot cache lacks requested clipping diagnostics; explicitly rebuild this audit cache')
        return dict(previous,resumed=True,elapsed_seconds=time.perf_counter()-started)
    index = dict(schema=SCHEMA,family=family,parameters=parameters,parameter_sha256=parameter_hash,
        history_sha256=fingerprint,n_steps=int(history['n_steps']),provenance=dict(provenance or {}),
        replay_source_sha256=replay_hash,
        source_clock_dtype=str(np.asarray(history['onset']).dtype),checkpoints=[],
        snapshot_engine='numpy_float64_reference',fitting_precision=history.get('jax_precision','unspecified'),
        boundary_convention='pre_step_after_original_trial_reset',
        map_kind='center_posterior' if family=='ideal_observer' else 'normalized_reward_rate_field')
    if family in {'no_learning','ideal_observer'}:
        index.update(mode='constant_prior' if family=='no_learning' else 'full_replay',
            resume_supported=family=='no_learning',bytes=0,
            note=('No learning map is the fixed recorded prior.' if family=='no_learning' else
                  'Exact snapshots replay the frozen ideal observer from compact session inputs; sparse raw ideal carry import is not implemented.'))
        if collect_clipping_diagnostics:
            from audit_diagnostics import unavailable_clipping
            index['clipping_diagnostics'] = unavailable_clipping('No associative update replay for this fixed model')
    else:
        learners = _modules()
        trial = _trial_vector(history,session)
        wanted = set(np.flatnonzero(np.asarray(history['trial_start'],bool)).tolist())
        def observe(state):
            if state['phase']!='pre_step' or state['ordered_row'] not in wanted:
                return
            name = f"trial_start_row_{state['ordered_row']:09d}.npz"
            path = output/name
            _state_to_file(state,path,family)
            index['checkpoints'].append(dict(file=name,sha256=_file_hash(path),
                trial=int(trial[state['original_row']]),time_abs=state['time_abs'],
                original_row=state['original_row'],next_ordered_row=state['next_ordered_row'],
                phase=state['phase'],bytes=path.stat().st_size))
        clipping = None
        if collect_clipping_diagnostics:
            from audit_diagnostics import ClippingCounters
            if 'clip_callback' not in inspect.signature(learners._numpy_replay).parameters:
                raise RuntimeError('Audit clipping diagnostics require this archive\'s instrumented learner module')
            clipping = ClippingCounters()
        values,_ = learners._numpy_replay(family,learners._parameters(family,parameters),history,set(),
            state_callback=observe, **({'clip_callback':clipping} if clipping is not None else {}))
        if clipping is not None:
            index['clipping_diagnostics'] = clipping.result()
            index['clipping_diagnostics']['upper_bound'] = float(history['maximum_rate'])
        validation = dict(fitted_engine_parity='not_checked')
        if expected_values is not None:
            expected = np.asarray(expected_values)
            if expected.shape != values.shape:
                raise ValueError('Fitted-engine reference values do not match session rows')
            passed = bool(np.allclose(values,expected,rtol=rtol,atol=atol,equal_nan=False))
            validation = dict(fitted_engine_parity=passed,max_target_value_abs_error=float(np.max(np.abs(values-expected))),
                rtol=float(rtol),atol=float(atol))
            if not passed:
                _atomic_json(output/'parity_failure.json',validation)
                raise ValueError('Reference snapshot replay disagrees with fitted target values; no complete snapshot index published')
        index.update(mode='trial_restart_states',resume_supported=True,
            bytes=sum(item['bytes'] for item in index['checkpoints']),validation=validation)
    index['elapsed_seconds'] = time.perf_counter()-started
    _atomic_json(index_path,index)
    return index


def _validate_surprise_index(history, parameters, directory, persistence_sec):
    index = json.loads((Path(directory)/'index.json').read_text(encoding='utf-8'))
    if (index.get('schema') != SCHEMA or index.get('family') != 'surprise_gated_rw'
            or index.get('history_sha256') != history_fingerprint(history)
            or index.get('parameter_sha256') != _parameter_signature('surprise_gated_rw', parameters)
            or index.get('replay_source_sha256') != _replay_source_hash('surprise_gated_rw')
            or index.get('persistence_sec') != float(persistence_sec)):
        raise ValueError('SG checkpoint cache does not match these inputs, gains, persistence and frozen source')
    for item in index.get('checkpoints', []):
        path = Path(directory)/item['file']
        if not path.is_file() or _file_hash(path) != item['sha256']:
            raise ValueError('An SG observer checkpoint is absent/corrupt')
    return index


def _export_surprise_checkpoints(history, parameters, output_dir, *, session, provenance,
                                expected_values, rtol, atol, collect_clipping_diagnostics,
                                persistence_sec):
    """Archive raw SG observers, without claiming a restart API exists.

    Queries replay from the original physical-file prior. Sparse trial-start
    carries retain the detector evidence Z, readiness and gain, but are NOT
    used as resumable states by this version of the frozen SG recurrence.
    """
    started = time.perf_counter()
    sg = _surprise_module()
    persistence_sec = sg._persistence(persistence_sec)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    index_path = output/'index.json'
    if index_path.exists():
        previous = _validate_surprise_index(history, parameters, output, persistence_sec)
        if collect_clipping_diagnostics and 'clipping_diagnostics' not in previous:
            raise ValueError('SG observer cache lacks requested clipping diagnostics')
        return dict(previous, resumed=True, elapsed_seconds=time.perf_counter()-started)
    trial = _trial_vector(history, session)
    index = dict(schema=SCHEMA, family='surprise_gated_rw', parameters=dict(parameters),
        parameter_sha256=_parameter_signature('surprise_gated_rw', parameters),
        history_sha256=history_fingerprint(history), replay_source_sha256=_replay_source_hash('surprise_gated_rw'),
        persistence_sec=persistence_sec, n_steps=int(history['n_steps']),
        session_id=None if session is None else session.get('session_id'),
        provenance=dict(provenance or {}), checkpoints=[],
        source_clock_dtype=str(np.asarray(history['onset']).dtype),
        fitting_precision=history.get('jax_precision', 'unspecified'),
        mode='trial_observer_states_full_replay_queries', resume_supported=False,
        snapshot_engine='frozen_sg_numpy_float64_full_replay',
        boundary_convention='pre_step_after_original_trial_reset_detector_not_reset',
        detector_diagnostics_sampling='all_original_pre_step_boundaries_in_complete_physical_history',
        map_kind='normalized_reward_rate_field',
        note='Sparse raw observer states include detector Z but are not used as restart carries. Exact queries replay from physical-file start.')
    moments = {name: dict(count=0, minimum=np.inf, maximum=-np.inf, total=0., squared=0.)
               for name in ('z', 'associability', 'gain')}
    def observe(state):
        if state['phase'] != 'pre_step':
            return
        for name, summary in moments.items():
            value = float(state[name])
            summary['count'] += 1
            summary['minimum'] = min(summary['minimum'], value)
            summary['maximum'] = max(summary['maximum'], value)
            summary['total'] += value
            summary['squared'] += value*value
        if not bool(history['trial_start'][state['ordered_row']]):
            return
        name = f"trial_start_row_{state['ordered_row']:09d}.npz"
        path = output/name
        _state_to_file(state, path, 'surprise_gated_rw')
        index['checkpoints'].append(dict(file=name, sha256=_file_hash(path),
            trial=int(trial[state['original_row']]), time_abs=state['time_abs'],
            original_row=state['original_row'], ordered_row=state['ordered_row'],
            phase=state['phase'], z=state['z'], readiness=state['associability'],
            effective_gain=state['gain'], bytes=path.stat().st_size))
    clipping = None
    if collect_clipping_diagnostics:
        from audit_diagnostics import ClippingCounters
        clipping = ClippingCounters()
    values = sg.replay_numpy(parameters, history, persistence_sec=persistence_sec,
        state_callback=observe, clip_callback=clipping)
    if clipping is not None:
        index['clipping_diagnostics'] = clipping.result()
        index['clipping_diagnostics']['upper_bound'] = float(history['maximum_rate'])
    diagnostics = {}
    for name, summary in moments.items():
        count = summary['count']
        mean = summary['total']/count if count else None
        diagnostics[name] = dict(count=count, minimum=summary['minimum'] if count else None,
            maximum=summary['maximum'] if count else None, mean=mean,
            sd=float(np.sqrt(max(0., summary['squared']/count-mean*mean))) if count else None)
    index['detector_diagnostics'] = diagnostics
    validation = dict(fitted_engine_parity='not_checked')
    if expected_values is not None:
        expected = np.asarray(expected_values)
        if expected.shape != values.shape:
            raise ValueError('Fitted-engine reference values do not match SG session rows')
        passed = bool(np.allclose(values, expected, rtol=rtol, atol=atol, equal_nan=False))
        validation = dict(fitted_engine_parity=passed,
            max_target_value_abs_error=float(np.max(np.abs(values-expected))), rtol=float(rtol), atol=float(atol))
        if not passed:
            _atomic_json(output/'parity_failure.json', validation)
            raise ValueError('SG reference observer replay disagrees with fitted target values')
    index.update(validation=validation, bytes=sum(item['bytes'] for item in index['checkpoints']),
        elapsed_seconds=time.perf_counter()-started)
    _atomic_json(index_path, index)
    return index


class _Reached(Exception):
    def __init__(self,state):
        self.state = _copy_state(state)


def _query_spec(history, session, *, original_row=None,trial=None,reward=None,phase='pre_step',time_abs=None):
    trial_values = _trial_vector(history,session)
    n = int(history['n_steps'])
    order = np.asarray(history['order'],int)
    ordered_trial = trial_values[order]
    candidates = np.flatnonzero(ordered_trial==int(trial)) if trial is not None else np.arange(n)
    if not len(candidates):
        raise IndexError('Requested trial is not in this physical session')
    if phase=='trial_start' or reward==0:
        phase,original_row = 'pre_step',int(order[candidates[0]])
        reward = None
    elif phase=='trial_end':
        phase,original_row = 'post_step',int(order[candidates[-1]])
    if phase in {'before','after'}:
        phase = ('pre_reward' if phase=='before' else 'post_reward') if reward is not None else ('pre_step' if phase=='before' else 'post_step')
    if phase not in {'pre_step','post_step','pre_reward','post_reward'}:
        raise ValueError('Use pre_step, post_step, pre_reward, post_reward, trial_start or trial_end')
    event_index = -1
    if reward is not None:
        if int(reward)!=reward or reward<1:
            raise ValueError('Rewards are numbered from 1; reward 0 denotes trial start')
        events=[]
        for i in candidates:
            if original_row is not None and int(order[i])!=int(original_row):
                continue
            for j,at in enumerate(np.asarray(history['event_times'])[i,:int(history['event_count'][i])]):
                events.append((int(order[i]),j,float(at)))
        if int(reward)>len(events):
            raise IndexError('Requested reward is outside this trial/session')
        original_row,event_index,event_time = events[int(reward)-1]
        if phase not in {'pre_reward','post_reward'}:
            phase='pre_reward' if phase=='pre_step' else 'post_reward'
        time_abs = event_time
    elif time_abs is not None and phase in {'pre_reward','post_reward'}:
        matched=[]
        for i in candidates:
            if original_row is not None and int(order[i])!=int(original_row):
                continue
            for j,at in enumerate(np.asarray(history['event_times'])[i,:int(history['event_count'][i])]):
                if np.isclose(float(at),float(time_abs),rtol=0.,atol=1e-9):
                    matched.append((int(order[i]),j))
        if len(matched)!=1:
            raise ValueError('Reward time must identify exactly one physical event')
        original_row,event_index=matched[0]
    elif time_abs is not None and original_row is None:
        source = np.asarray(history['onset'] if phase=='pre_step' else history['offset'],float)
        matched = candidates[np.isclose(source[candidates],float(time_abs),rtol=0.,atol=1e-9)]
        if not len(matched):
            raise ValueError('Time must be an original sample boundary or a specified reward; interior-time splitting would change the discretized recurrence')
        original_row = int(order[matched[0]])
    if original_row is None:
        if trial is None:
            raise ValueError('Specify original_row, trial, reward or an exact time_abs')
        original_row=int(order[candidates[0] if phase=='pre_step' else candidates[-1]])
    original_row=int(original_row)
    if not 0<=original_row<n:
        raise IndexError('Original row is outside the physical session')
    i=int(np.asarray(history['inverse_order'])[original_row])
    if trial is not None and trial_values[original_row]!=int(trial):
        raise ValueError('Original row is not in the requested trial')
    if phase in {'pre_reward','post_reward'} and event_index<0:
        raise ValueError('A reward phase requires a reward number')
    at = (float(np.asarray(history['onset'])[i]) if phase=='pre_step' else
          float(np.asarray(history['offset'])[i]) if phase=='post_step' else float(time_abs))
    return dict(original_row=original_row,ordered_row=i,phase=phase,event_index=event_index,
        trial=int(trial_values[original_row]),time_abs=at)


def _format_state(history,family,parameters,state,spec):
    fast=np.asarray(state['fast']).copy()
    slow=np.asarray(state.get('slow',history['initial_shape'])).copy()
    if family=='dual_timescale':
        weight=float(_modules()._parameters(family,parameters)[2])
        field=weight*fast+(1-weight)*slow
    else:
        field=fast
    n=len(history['axis'])
    center=np.asarray(history['texture_center_px'],float)
    ppd=float(history['px_per_degree'])
    axis=np.asarray(history['axis'],float)
    return dict(family=family,parameters=dict(parameters or {}),**spec,
        map_kind='normalized_reward_rate_field',raw_field=field.reshape(n,n),
        normalized_map=(field/field.sum()).reshape(n,n),raw_state=state,
        components=({'fast':fast.reshape(n,n),'slow':slow.reshape(n,n)} if family=='dual_timescale' else {}),
        x_axis_deg=axis.copy(),y_axis_deg=axis.copy(),
        x_axis_px=center[0]+ppd*axis,y_axis_px=center[1]+ppd*axis,
        snapshot_engine='numpy_float64_reference',resume_supported=family!='no_learning')


def _ideal_query(history,parameters,session,spec):
    if session is None:
        raise ValueError('Ideal snapshot replay requires the compact session steps/events/task metadata')
    import rewlearn
    from vlfitting_beliefs import _axes_px
    xpx,ypx=_axes_px(history)
    row=session['steps'].iloc[spec['original_row']]
    def observe(state):
        if (state['phase']==spec['phase'] and state['trial']==int(row.trial) and state['step']==int(row.step)
                and (spec['event_index']<0 or state['event_index']==spec['event_index'])):
            posterior=state['center_posterior']
            if posterior is None:
                posterior=state['posterior_factory']()
            captured=dict(state,center_posterior=np.asarray(posterior).copy())
            raise _Reached(captured)
    try:
        rewlearn.build_ideal_reward_belief(session['ex'],session['steps'],session.get('events'),
            grid_shape=len(history['axis']),prior_sd_deg=parameters.get('prior_sd_deg',history.get('prior_sd_deg')),
            threshold_sd_points=float(parameters.get('threshold_sd_points',40.)),
            reward_rate_scale=float(parameters.get('reward_rate_scale',1.)),
            grid_axes_px=(xpx,ypx),store_step_rows=False,belief_observer=observe)
    except _Reached as reached:
        return dict(family='ideal_observer',parameters=dict(parameters),**spec,
            map_kind='center_posterior',normalized_map=reached.state['center_posterior'],
            raw_field=None,raw_state=reached.state,resume_supported=False,
            snapshot_engine='frozen_ideal_full_replay',x_axis_px=xpx,y_axis_px=ypx,
            x_axis_deg=np.asarray(history['axis']).copy(),y_axis_deg=np.asarray(history['axis']).copy())
    raise RuntimeError('Ideal observer did not reach the requested original boundary')


def query_snapshot(history,family,parameters,*,checkpoint_dir=None,original_row=None,trial=None,
                   reward=None,phase='pre_step',time_abs=None,session=None,persistence_sec=10.):
    """Query one exact observed boundary, without refitting or fold averaging."""
    family=_family(family)
    parameters=dict(parameters or {})
    spec=_query_spec(history,session,original_row=original_row,trial=trial,reward=reward,phase=phase,time_abs=time_abs)
    if family=='ideal_observer':
        return _ideal_query(history,parameters,session,spec)
    if family=='no_learning':
        state=dict(fast=np.asarray(history['initial_shape']).copy())
        result=_format_state(history,family,parameters,state,spec)
        result['raw_state']=None
        return result
    if family == 'surprise_gated_rw':
        sg = _surprise_module()
        persistence_sec = sg._persistence(persistence_sec)
        if checkpoint_dir is not None:
            _validate_surprise_index(history, parameters, checkpoint_dir, persistence_sec)
        def observe_surprise(state):
            if (state['original_row'] == spec['original_row'] and state['phase'] == spec['phase']
                    and (spec['event_index'] < 0 or state['event_index'] == spec['event_index'])):
                raise _Reached(state)
        try:
            sg.replay_numpy(parameters, history, persistence_sec=persistence_sec,
                state_callback=observe_surprise)
        except _Reached as reached:
            result = _format_state(history, family, parameters, reached.state, spec)
            result.update(resume_supported=False, replayed_from_ordered_row=0,
                snapshot_engine='frozen_sg_numpy_float64_full_replay', persistence_sec=persistence_sec,
                detector_z=float(reached.state['z']), readiness=float(reached.state['associability']),
                effective_gain=float(reached.state['gain']))
            return result
        raise RuntimeError('SG reference replay did not reach the requested original boundary')
    learners=_modules()
    start,initial=0,None
    if checkpoint_dir is not None:
        directory=Path(checkpoint_dir)
        index=json.loads((directory/'index.json').read_text(encoding='utf-8'))
        if (index.get('schema')!=SCHEMA or index.get('family')!=family
                or index.get('history_sha256')!=history_fingerprint(history)
                or index.get('parameter_sha256')!=_parameter_signature(family,parameters)
                or index.get('replay_source_sha256')!=_replay_source_hash(family)):
            raise ValueError('Checkpoint cache does not match these inputs and exact fitted parameters')
        eligible=[item for item in index.get('checkpoints',[]) if item['next_ordered_row']<=spec['ordered_row']]
        if eligible:
            item=max(eligible,key=lambda item:item['next_ordered_row'])
            path=directory/item['file']
            if _file_hash(path)!=item['sha256']:
                raise ValueError('Selected raw-state checkpoint is corrupt')
            initial=_state_from_file(path,history)
            start=int(initial['next_ordered_row'])
    def observe(state):
        if (state['original_row']==spec['original_row'] and state['phase']==spec['phase']
                and (spec['event_index']<0 or state['event_index']==spec['event_index'])):
            raise _Reached(state)
    try:
        learners._numpy_replay(family,learners._parameters(family,parameters),history,set(),
            start_ordered=start,stop_ordered=spec['ordered_row']+1,initial_state=initial,state_callback=observe)
    except _Reached as reached:
        result=_format_state(history,family,parameters,reached.state,spec)
        result['replayed_from_ordered_row']=start
        return result
    raise RuntimeError('Reference replay did not reach the requested original boundary')


def snapshot_from_selected_result(bundle_path, result_path, session_id, *, checkpoint_dir=None,
                                  **query):
    """Restore one exact selected-fold belief, checking data/fold provenance.

    Load only the chosen physical session, including its canonical replay
    history. ``result_path`` is selected/.../fold_XX/result.json (or a fixed
    no-learning/ideal result), not an individual initialization's fit result.
    Display maps are never used as restart states.
    """
    from vl2_inputs import load_bundle
    result = json.loads(Path(result_path).read_text(encoding='utf-8'))
    if result.get('status') != 'completed':
        raise ValueError('Snapshot reconstruction requires a completed selected result')
    role = result.get('task',{}).get('role')
    if role not in {'score','fixed'}:
        raise ValueError('Use the selected/fixed fold result, not an individual optimization start')
    bundle = load_bundle(bundle_path,session_ids=[str(session_id)],verify=True,
        engine='numpy',load_histories=True,load_sessions=True)
    manifest = bundle['manifest']
    if result.get('bundle_id') != manifest['bundle_id']:
        raise ValueError('Selected result and input bundle do not have the same identity')
    animal,fold = str(result['animal']),int(result['fold'])
    matches = [item for item in manifest['folds']
               if str(item['animal'])==animal and int(item['fold'])==fold]
    if len(matches)!=1 or str(session_id) not in matches[0]['test_sessions']:
        raise ValueError('Requested session is not held out in this exact animal/fold')
    parameters = dict(result.get('parameters',{}))
    family = _family(result['model'])
    if family=='ideal_observer':
        # These are fixed scientific inputs, not estimated readout coefficients.
        for key in ('prior_sd_deg','threshold_sd_points','reward_rate_scale'):
            if key in manifest.get('config',{}):
                parameters[key] = manifest['config'][key]
    if family == 'surprise_gated_rw':
        stored = result.get('config', {}).get('sg_persistence_sec', 10.)
        if 'persistence_sec' in query and float(query['persistence_sec']) != float(stored):
            raise ValueError('Snapshot persistence differs from the fitted SG configuration')
        query['persistence_sec'] = stored
    picture = query_snapshot(bundle['prepared']['histories'][0],family,parameters,
        session=bundle['sessions'][0],checkpoint_dir=checkpoint_dir,**query)
    picture['fit_provenance'] = dict(bundle_id=manifest['bundle_id'],animal=animal,
        fold=fold,session_id=str(session_id),signature=result['signature'],
        fit_type='out_of_fold',selected_start=result.get('start'),
        readout_parameters=result.get('theta'))
    return picture
