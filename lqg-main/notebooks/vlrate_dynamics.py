"""Common-history, evidence-aligned PH comparison across rate conventions.

Archived legacy histories and their generating surprise anchors are immutable.
Each formulation has its own eta=.5 reference on those same observations. This
isolates eta sensitivity/alpha compensation, not cross-family model accuracy.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

import vlrate
import vlrecover
import vlsim
import vlph_dynamics as dynamics
import vlrate_validation as validation


SCHEMA = 'ph-rate-evidence-alignment-v1'
TABLES = ('anchors', 'profiles', 'cv', 'contrasts', 'aligned', 'map_alignment',
          'eta_extremes', 'calibration', 'candidate_bank', 'timings')


def physical_gain_factor(base_design):
    """Convert legacy alpha to a rate-mode gain on the archived reference mesh."""
    replay = base_design['replay_kwargs']
    half = float(base_design['simulator_kwargs']['environment_kwargs']['geometry']['normalized_unit_deg'])
    n = int(replay['belief_grid_shape'])
    return float(replay['rw_initial_reward_rate_per_s'])*(2*half/(n-1))**2


def _probabilities(delta, prepared):
    """Use the recorded actual delay, including JAX's one-frame FIFO convention."""
    arrays = {key: vlrecover.jnp.asarray(value) for key, value in prepared.items()}
    probability, delayed = vlrecover._transition_nll_one_session_jax(
        vlrecover.jnp.asarray(delta), arrays, return_probabilities=True)
    return np.asarray(probability).reshape(-1, 3), np.asarray(delayed).ravel()


def _indices(specs, alpha, eta):
    selected = [i for i, (a, e) in enumerate(specs)
                if np.isclose(a, alpha, rtol=0, atol=1e-12) and e == eta]
    if len(selected) != 1:
        raise ValueError('Candidate grid must contain the fixed/reference alpha and eta exactly once')
    return selected[0]


def _snapshot_steps(anchors, n_steps_total, dt, window, interval):
    wanted = [0]
    for row in anchors.loc[anchors.observed].itertuples():
        index = np.rint((row.anchor_active_sec+np.arange(window[0], window[1]+1e-9, interval))/dt).astype(int)
        wanted.extend(index[(index >= row.block_start_index) & (index < row.block_stop_index)])
    return np.unique(np.asarray(wanted, np.int32).clip(0, n_steps_total-1))


def _map_rows(anchors, times, steps, js, *, window, interval):
    rows = []
    for row in anchors.loc[anchors.observed].itertuples():
        relative = times[steps]-row.anchor_active_sec
        # Common intended snapshot offsets, not floating point event timestamps.
        centers = window[0]+np.rint((relative-window[0])/interval)*interval
        use = ((relative >= window[0]-.51*interval) & (relative <= window[1]+.51*interval)
               & (centers >= window[0]) & (centers <= window[1])
               & (steps >= row.block_start_index) & (steps < row.block_stop_index))
        if not use.any():
            continue
        for center in np.unique(centers[use]):
            selected = np.flatnonzero(use & (centers == center))
            selected = selected[np.argmin(abs(relative[selected]-center))]
            rows.append(dict(block=row.block, reference_type=row.reference_type,
                anchor=row.anchor, anchor_kind=row.kind, time_sec=float(center),
                map_js=float(js[selected])))
    return rows


def _candidate_metrics(trace, reference, p, reference_p, delayed, reference_delayed,
                       maps, reference_maps, alpha, reference_alpha, physical_factor):
    kl = np.maximum(dynamics._kl(reference_p, p), 0.)
    return dict(associability_rms=float(np.sqrt(np.mean((trace['associability_pre']-reference['associability_pre'])**2))),
        effective_rate_rms=float(np.sqrt(np.mean((physical_factor*(alpha*trace['associability_pre']
                           -reference_alpha*reference['associability_pre']))**2))),
        value_difference_rms=float(np.sqrt(np.mean((delayed-reference_delayed)**2))),
        probability_rms=float(np.sqrt(np.mean((p-reference_p)**2))),
        transition_kl_total=float(kl.sum()),
        map_js=float(np.mean(dynamics._js(reference_maps, maps))))


def analyze_history(source_directory, *, source_alpha_equivalent=.5, source_eta=.5,
                    replicate=0, updates=('legacy', 'rate_local', 'rate_shared'),
                    eta_levels=(0., .1, .25, .5, .75, 1.),
                    alpha_equivalent_grid=tuple(np.linspace(0, 1, 9)),
                    window=(-5., 20.), bin_sec=.5, snapshot_interval_sec=2.,
                    bank_batch_size=9, trace_batch_size=3, n_folds=3, seed=81260):
    """Replay one archived history; never simulate candidate-dependent behavior.

    Source true eta is the common within-formulation reference eta. All-history
    profiles are descriptive. Trial-CV chooses alpha independently on training
    trials, conditional on the same observed reward/sensory history.
    """
    started = time.perf_counter()
    source = vlrecover.resolve_host_path(source_directory)
    settings = json.loads((source/'settings.json').read_text())
    base = settings['design']
    etas = dynamics._levels(eta_levels, 'eta_levels')
    equivalent_alphas = dynamics._levels(alpha_equivalent_grid, 'alpha_equivalent_grid')
    if source_eta not in etas or source_alpha_equivalent not in equivalent_alphas:
        raise ValueError('Include source/reference eta and alpha in the candidate grids')
    if any(mode not in vlrate.UPDATE_CODES for mode in updates) or len(set(updates)) != len(updates):
        raise ValueError('Choose distinct supported update modes')
    if (bank_batch_size < 1 or trace_batch_size < 1 or window[1] <= window[0]
            or bin_sec <= 0 or snapshot_interval_sec <= 0):
        raise ValueError('Invalid batch sizes or alignment window')
    saved = vlsim.load_joblib_portable(source/f'alpha_{source_alpha_equivalent:g}_eta_{source_eta:g}_rep_{replicate:02d}.joblib')
    if saved.get('history') is None:
        raise ValueError('An exact archived history is required')
    history = saved['history']
    anchor_config = validation.rate_configuration(base, 'legacy', initial_rate=.5)
    anchor_prepared = vlrecover._prepare_associative_jax_session(history, anchor_config)
    anchor_delta, anchor_trace = dynamics._trace(dict(alpha=source_alpha_equivalent, eta=source_eta), anchor_prepared)
    archived_delta = saved.get('truth_delta', history['state_simulation'].get('value_difference_evidence_left_minus_right'))
    if archived_delta is not None and not np.allclose(np.asarray(archived_delta).ravel(), anchor_delta, atol=1e-8, rtol=0):
        raise ValueError('Archived generating history does not replay exactly')
    if saved.get('anchors') is not None:
        # The archived compact history intentionally omits reward-block labels.
        # Reuse the exact original anchors rather than reselecting evidence.
        anchors = pd.DataFrame(saved['anchors']).drop(
            columns=['true_alpha', 'true_eta', 'replicate'], errors='ignore').copy()
    else:
        anchors = dynamics.evidence_anchors(history, anchor_trace,
            reward_surprise_threshold=.75, omission_expected_count=1., include_stable_controls=True)
    if anchors.empty:
        raise ValueError('No reward-location reversals in the source history')
    n_trials, n_samples = np.shape(history['state_simulation']['states'])
    n_steps = n_samples-1
    dt = float(anchor_prepared['dt'])
    times = np.arange(n_trials*n_steps)*dt
    snapshots = _snapshot_steps(anchors, len(times), dt, window, snapshot_interval_sec)
    if not 2 <= n_folds <= n_trials:
        raise ValueError('Require 2 <= n_folds <= number of trials')
    fold_tests = np.array_split(np.random.default_rng(seed+int(replicate)).permutation(n_trials), n_folds)
    gain_factor = physical_gain_factor(base)
    tables = {name: [] for name in TABLES}
    common = dict(source_alpha_equivalent=float(source_alpha_equivalent),
                  source_true_eta=float(source_eta), reference_eta=float(source_eta), replicate=int(replicate))
    for key, value in common.items():
        anchors[key] = value
    tables['anchors'].append(anchors)
    for update in updates:
        mode_started = time.perf_counter()
        config = validation.rate_configuration(base, update, initial_rate=.5)
        prepared = vlrecover._prepare_associative_jax_session(history, config)
        arrays = {key: vlrecover.jnp.asarray(value) for key, value in prepared.items()}
        # Same physical gain/range in all formulations. Only units differ.
        actual_factor = 1. if update == 'legacy' else gain_factor
        alpha_grid = equivalent_alphas*actual_factor
        fixed_alpha = float(source_alpha_equivalent*actual_factor)
        # Physical effective learning gain in alpha*a panels.
        physical_factor = gain_factor if update == 'legacy' else 1.
        specs = [(float(a), float(eta)) for eta in etas for a in alpha_grid]
        reference_index = _indices(specs, fixed_alpha, source_eta)
        bank_started = time.perf_counter()
        losses, maps = dynamics._profile_bank(specs, arrays, snapshots, batch_size=bank_batch_size)
        maps = np.maximum(maps, 0.)
        maps /= np.maximum(maps.sum(-1, keepdims=True), 1e-300)
        bank_seconds = time.perf_counter()-bank_started
        reference_delta, reference = dynamics._trace(dict(alpha=fixed_alpha, eta=source_eta), prepared)
        reference_p, reference_delayed = _probabilities(reference_delta, prepared)
        chosen = reference_p[np.arange(len(times)), np.asarray(prepared['following_state'])]
        manual = -np.log(np.maximum(chosen, 1e-300)).reshape(n_trials, n_steps).sum(1)
        parity = float(np.max(abs(manual-losses[reference_index])))
        if parity > 1e-7:
            raise ValueError(f'{update}: optimized bank/trace likelihood mismatch {parity:g}')
        selections = {}
        for eta in etas:
            indices = [i for i, (_, e) in enumerate(specs) if e == eta]
            selections['fixed_alpha', float(eta)] = _indices(specs, fixed_alpha, eta)
            selections['profiled_alpha', float(eta)] = indices[int(np.argmin(losses[indices].sum(1)))]
        needed = sorted(set(selections.values()) | {reference_index})
        traces = {reference_index: (reference_delta, reference)}
        # Only selected scalar diagnostics are retained, never time x grid maps.
        for first in range(0, len(needed), trace_batch_size):
            indices = [i for i in needed[first:first+trace_batch_size] if i not in traces]
            if not indices:
                continue
            vectors = vlrecover.jnp.asarray([[*specs[i], 0.] for i in indices], dtype=arrays['initial_shape'].dtype)
            raw = dynamics._trace_batch_jit(vectors, arrays)
            raw = {key: np.asarray(value) for key, value in raw.items()}
            for row, index in enumerate(indices):
                traces[index] = dynamics._trace_aliases({key: value[row] for key, value in raw.items()})
        cached = {}
        meta = dict(**common, update=update, fixed_alpha=fixed_alpha,
                    physical_gain_factor=gain_factor)
        for (mode, eta), index in selections.items():
            alpha = specs[index][0]
            delta, trace = traces[index]
            p, delayed = _probabilities(delta, prepared)
            cached[mode, eta] = (p, delayed, trace, index)
            metric = _candidate_metrics(trace, reference, p, reference_p, delayed, reference_delayed,
                maps[index], maps[reference_index], alpha, fixed_alpha, physical_factor)
            selection = dict(**meta, mode=mode, eta=eta, selected_alpha=alpha,
                selected_alpha_equivalent=alpha/actual_factor)
            tables['profiles'].append(dict(**selection, nll_total=float(losses[index].sum()),
                nll_minus_reference_total=float((losses[index]-losses[reference_index]).sum()),
                selected_alpha_at_boundary=bool(np.isclose(alpha, alpha_grid.min()) or np.isclose(alpha, alpha_grid.max())),
                **metric))
            tables['contrasts'].append(dict(**selection, **metric))
            for fold, test in enumerate(fold_tests, 1):
                train = np.setdiff1d(np.arange(n_trials), test)
                indices = [i for i, (_, e) in enumerate(specs) if e == eta]
                pick = index if mode == 'fixed_alpha' else indices[int(np.argmin(losses[indices][:, train].sum(1)))]
                tables['cv'].append(dict(**meta, mode=mode, eta=eta, fold=fold,
                    selected_alpha=specs[pick][0], selected_alpha_equivalent=specs[pick][0]/actual_factor,
                    n_test_trials=len(test), test_nll=float(losses[pick, test].sum()/(len(test)*n_steps)),
                    test_nll_minus_reference_total=float((losses[pick, test]-losses[reference_index, test]).sum())))
            multiplier = float(prepared['initial_reward_rate'])*float(prepared['grid_cell_area'])
            eligible = np.asarray(trace['eligible_duration_pre']) > 0
            metrics = dict(associability=trace['associability_pre'],
                effective_rate=physical_factor*alpha*trace['associability_pre'],
                reward_surprise=np.where(trace['has_reward'], trace['reward_surprise'], np.nan),
                omission_surprise=np.where(eligible, trace['omission_surprise_pre'], np.nan),
                associability_pre_reward=np.where(trace['has_reward'], trace['associability_pre_reward'], np.nan),
                associability_post_reward=np.where(trace['has_reward'], trace['associability_post_reward'], np.nan),
                value_abs_error=np.abs(delayed-reference_delayed),
                probability_abs_error=np.mean(abs(p-reference_p), axis=1),
                transition_kl=np.maximum(dynamics._kl(reference_p, p), 0.),
                positive_update_integral=multiplier*trace['positive_update_l1'],
                negative_update_integral=multiplier*trace['negative_update_l1'])
            for row in dynamics._aligned(anchors, times, metrics, window=window, bin_sec=bin_sec):
                tables['aligned'].append(dict(**selection, **row))
            for row in _map_rows(anchors, times, snapshots, dynamics._js(maps[reference_index], maps[index]),
                                 window=window, interval=snapshot_interval_sec):
                tables['map_alignment'].append(dict(**selection, **row))
            tables['calibration'].append(dict(**selection, **validation.trace_metrics(trace, prepared)))
        for mode in ('fixed_alpha', 'profiled_alpha'):
            for low, high in ((0., 1.), (.1, 1.)):
                if (mode, low) not in cached or (mode, high) not in cached:
                    continue
                p0, d0, t0, i0 = cached[mode, low]
                p1, d1, t1, i1 = cached[mode, high]
                metric = _candidate_metrics(t1, t0, p1, p0, d1, d0, maps[i1], maps[i0],
                    specs[i1][0], specs[i0][0], physical_factor)
                tables['eta_extremes'].append(dict(**meta, mode=mode, eta_low=low, eta_high=high,
                    alpha_low_equivalent=specs[i0][0]/actual_factor,
                    alpha_high_equivalent=specs[i1][0]/actual_factor, **metric))
        for index, (alpha, eta) in enumerate(specs):
            tables['candidate_bank'].append(dict(**meta, alpha=alpha, alpha_equivalent=alpha/actual_factor,
                eta=eta, nll_total=float(losses[index].sum())))
        tables['timings'].append(dict(**meta, total_seconds=time.perf_counter()-mode_started,
            bank_seconds=bank_seconds, likelihood_parity=parity, n_intervals=len(times),
            n_snapshots=len(snapshots), n_candidates=len(specs)))
        del arrays, prepared, maps, traces, cached
    out = {key: pd.concat(value, ignore_index=True) if key == 'anchors' else pd.DataFrame(value)
           for key, value in tables.items()}
    out['seconds'] = time.perf_counter()-started
    return out


def run_diagnostic(source_directory, output_root, *, source_alphas=(.25, .5, 1.),
                   source_eta=.5, replicates=(0, 1, 2), n_jobs=1, resume=True, **options):
    """Versioned, per-history checkpoints; old diagnostics are never overwritten."""
    import joblib
    source = vlrecover.resolve_host_path(source_directory)
    settings = dict(schema=SCHEMA, learner_schema=vlrate.SCHEMA,
        source_directory=str(source), source_settings=json.loads((source/'settings.json').read_text()),
        source_alphas=list(source_alphas), source_eta=float(source_eta), replicates=list(replicates),
        options=options, scope='Common legacy observations/anchors; within-mode eta sensitivity, not unbiased model comparison')
    payload = json.dumps(settings, sort_keys=True, default=dynamics._json)
    directory = vlrecover.resolve_host_path(output_root)/hashlib.sha256(payload.encode()).hexdigest()[:12]
    directory.mkdir(parents=True, exist_ok=True)
    (directory/'settings.json').write_text(payload, encoding='utf-8')
    tasks = [dict(source_alpha_equivalent=float(a), source_eta=float(source_eta), replicate=int(r))
             for r in replicates for a in source_alphas]
    def job(task):
        path = directory/f"alpha_{task['source_alpha_equivalent']:g}_rep_{task['replicate']:02d}.joblib"
        if resume and path.exists():
            return vlsim.load_joblib_portable(path), True
        result = analyze_history(source, **task, **options)
        temporary = path.with_suffix('.partial')
        joblib.dump(result, temporary, compress=3)
        temporary.replace(path)
        return result, False
    if int(n_jobs) != n_jobs or n_jobs < 1:
        raise ValueError('n_jobs must be a positive integer')
    if n_jobs > 1 and any(device.platform != 'cpu' for device in vlrecover.jax.devices()):
        raise ValueError('Use one worker on GPU')
    if n_jobs == 1:
        iterator = map(job, tasks)
    else:
        from joblib import Parallel, delayed, parallel_config
        with parallel_config(backend='loky', inner_max_num_threads=1):
            iterator = Parallel(n_jobs=n_jobs, return_as='generator_unordered')(delayed(job)(task) for task in tasks)
    completed = []
    print(f'Evidence-aligned histories: 0/{len(tasks)}', flush=True)
    for count, (result, reused) in enumerate(iterator, 1):
        completed.append(result)
        print(f'Evidence-aligned histories: {count}/{len(tasks)} ({"loaded" if reused else "computed"}; {result["seconds"]:.1f}s)', flush=True)
    tables = {key: pd.concat([result[key] for result in completed], ignore_index=True) for key in TABLES}
    result = dict(directory=str(directory), settings=settings, **tables)
    for key, table in tables.items():
        table.to_csv(directory/f'{key}.csv', index=False)
    joblib.dump(result, directory/'rate_dynamics.joblib', compress=3)
    return result


def load_diagnostic(path):
    path = vlrecover.resolve_host_path(path)
    if path.is_dir():
        path = path/'rate_dynamics.joblib'
    result = vlsim.load_joblib_portable(path)
    if result['settings']['schema'] != SCHEMA:
        raise ValueError('Unsupported evidence-aligned rate result')
    result['directory'] = str(path.parent)
    return result


def audit_associability_by_state(source_directory, *, source_alpha_equivalent=.5,
                                source_eta=.5, replicates=(0, 1, 2), eta_levels=(.1, 1.)):
    """Describe N/tracking contributions; this is not a causal freeze-N ablation."""
    source = vlrecover.resolve_host_path(source_directory)
    base = json.loads((source/'settings.json').read_text())['design']
    factor = physical_gain_factor(base)
    rows, contrasts = [], []
    for replicate in replicates:
        saved = vlsim.load_joblib_portable(source/
            f'alpha_{source_alpha_equivalent:g}_eta_{source_eta:g}_rep_{replicate:02d}.joblib')
        history = saved['history']
        for update in ('legacy', 'rate_local', 'rate_shared'):
            config = validation.rate_configuration(base, update, initial_rate=.5)
            prepared = vlrecover._prepare_associative_jax_session(history, config)
            alpha = source_alpha_equivalent*(1. if update == 'legacy' else factor)
            state = np.asarray(prepared['current_state'])
            selected_traces = {}
            for eta in eta_levels:
                _, trace = dynamics._trace(dict(alpha=alpha, eta=eta), prepared)
                selected_traces[float(eta)] = trace['associability_pre'].copy()
                change = abs(trace['associability_post_step']-trace['associability_pre'])
                for label, use in (('tracking', state != 2), ('nontracking', state == 2)):
                    eligible = use & (trace['eligible_duration_pre'] > 0)
                    rows.append(dict(replicate=int(replicate), update=update, eta=float(eta),
                        state=label, fraction_intervals=float(use.mean()),
                        associability_mean=float(np.mean(trace['associability_pre'][use])),
                        absolute_a_change=float(change[use].sum()),
                        share_absolute_a_change=float(change[use].sum()/max(change.sum(), 1e-300)),
                        mean_omission_surprise=float(np.mean(trace['omission_surprise_pre'][eligible]))
                            if eligible.any() else np.nan))
            low, high = float(min(eta_levels)), float(max(eta_levels))
            difference = selected_traces[low]-selected_traces[high]
            for label, use in (('tracking', state != 2), ('nontracking', state == 2)):
                contrasts.append(dict(replicate=int(replicate), update=update, state=label,
                    eta_low=low, eta_high=high, fraction_intervals=float(use.mean()),
                    eta_contrast_rms=float(np.sqrt(np.mean(difference[use]**2))),
                    share_squared_eta_contrast=float(np.sum(difference[use]**2)/max(np.sum(difference**2), 1e-300))))
        print(f'Associability state audit: replicate {replicate} complete', flush=True)
    return dict(states=pd.DataFrame(rows), contrasts=pd.DataFrame(contrasts))
