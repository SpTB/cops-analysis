"""Controlled rate/prior audit of the CURRENT PH recurrence (not a new rule).

The supplied history is a deliberately simple continuous 180-s exposure, not a
simulated experimental session. Targets stay at +/-6 deg; tracking is imposed.
Reward center changes at 90 s, but the tracked target changes only at 120 s.
No gaze, transition fitting, saccades, ITIs, or readout refitting are involved.
The production associative_internal_trace is the authoritative recurrence.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

import vlrecover


SCHEMA = 'ph-controlled-rate-prior-audit-v1'


def controlled_prepared(*, grid_size=31, initial_expected_rate=.5,
                        prior_amplitude=1., duration=180., dt=1/30,
                        sensory_sd=.75, maximum_shape=None):
    """Normalized model-free sensory cues and one uninterrupted exposure.

    ``initial_reward_rate`` is the raw field-to-rate multiplier, not necessarily
    the initial expected rate when the field is not initialized to one. To vary
    global initial amplitude at a fixed initial expectation, multiplier=rate/w0.
    This is a parameterization audit, not a Bayesian confidence manipulation.
    """
    if (grid_size < 3 or int(grid_size) != grid_size or initial_expected_rate <= 0
            or prior_amplitude <= 0 or duration <= 0 or dt <= 0 or sensory_sd <= 0):
        raise ValueError('Grid >=3 and positive finite rate/amplitude/time/width required')
    values = (initial_expected_rate, prior_amplitude, duration, dt, sensory_sd)
    if not np.all(np.isfinite(values)):
        raise ValueError('Finite settings required')
    axis = np.linspace(-10.793, 10.793, int(grid_size))
    xx, yy = np.meshgrid(axis, axis)
    grid = np.c_[xx.ravel(), yy.ravel()]
    count = int(round(duration/dt))
    onset = np.arange(count, dtype=float)*dt
    offset = onset+dt
    targets = np.array([[-6., 0.], [6., 0.]])
    events = np.r_[np.arange(2., min(90., duration), 2.),
                   np.arange(122., duration, 2.)]
    # Keep boundary rewards at exact timestamps, assigned to the following step.
    indices = np.floor((events+1e-10)/dt).astype(int)
    event_count = np.zeros(count, dtype=np.int32)
    event_time = np.zeros(count, dtype=float)
    event_count[indices] = 1
    event_time[indices] = events
    multiplier = float(initial_expected_rate/prior_amplitude)
    cap = (1/max(-np.expm1(-multiplier*dt), 1e-6)
           if maximum_shape is None else float(maximum_shape))
    if prior_amplitude >= cap:
        raise ValueError('Initial raw amplitude must remain below the production cap')
    arrays = dict(
        initial_shape=np.full(len(grid), prior_amplitude), maximum_shape=np.asarray(cap),
        grid=grid, sensory_mean=np.broadcast_to(targets, (count, 2, 2)).copy(),
        sensory_sd=np.full((count, 2), sensory_sd), cue_sd=np.full((count, 2), sensory_sd),
        current_state=np.where(onset < 120.-1e-10, 0, 1).astype(np.int32),
        trial_start=np.arange(count) == 0, onset=onset, offset=offset,
        event_count=event_count, event_time=event_time,
        initial_reward_rate=np.asarray(multiplier), eligibility_tau=np.asarray(.9),
        refractory_period=np.asarray(.25), ph_initial_associability=np.asarray(1.),
        ph_outcome_interval=np.asarray(1.), value_scale=np.asarray(1.),
        clip_value_difference=np.asarray(False),
    )
    return arrays


def field_audit(arrays, trace, alpha):
    """Reconstruct fields using EXACT production-traced associability/durations.

    This adds spatial extrema, bound checks, and algebraic initial-component
    bookkeeping without modifying the learner. The initial component is a
    decomposition of the raw field, NOT posterior prior confidence. This
    decomposition is only exact when clipping is absent; an assertion checks it.
    """
    n = len(arrays['onset'])
    grid = arrays['grid']
    diff = grid[:, None, :]-arrays['sensory_mean'][0][None, :, :]
    cue = np.exp(-.5*np.sum(diff*diff, axis=2)/arrays['cue_sd'][0]**2)
    cue /= cue.sum(axis=0, keepdims=True)
    shape = arrays['initial_shape'].copy()
    initial_component = shape.copy()
    eligibility = np.zeros_like(shape)
    floor, cap = 1e-9, float(arrays['maximum_shape'])
    multiplier = float(arrays['initial_reward_rate'])
    tau = float(arrays['eligibility_tau'])
    columns = {key: np.zeros(n) for key in (
        'old_expected_rate_per_s', 'new_expected_rate_per_s', 'raw_min', 'raw_max',
        'initial_component_fraction', 'negative_floor_clipped_cells',
        'positive_cap_clipped_cells', 'positive_floor_clipped_cells',
        'reconstruction_mass_error', 'negative_cap_clipped_cells')}
    for i in range(n):
        if arrays['trial_start'][i]:
            eligibility[:] = 0.
        columns['old_expected_rate_per_s'][i] = multiplier*(shape@cue[:, 0])
        columns['new_expected_rate_per_s'][i] = multiplier*(shape@cue[:, 1])
        target_cue = cue[:, arrays['current_state'][i]]
        for phase in ('pre', 'reward', 'post'):
            if phase == 'reward':
                if not trace['has_reward'][i]:
                    continue
                proposal = shape+alpha*trace['associability_pre_reward'][i]*eligibility
                columns['positive_cap_clipped_cells'][i] = np.sum(proposal > cap)
                columns['positive_floor_clipped_cells'][i] = np.sum(proposal < floor)
                shape = np.clip(proposal, floor, cap)
                eligibility[:] = 0.
                continue
            duration = float(trace[f'eligible_duration_{phase}_reward_sec'][i])
            if duration <= 0:
                continue
            decay = np.exp(-duration/tau)
            eligibility = decay*eligibility+(1-decay)*target_cue
            associability = (trace['associability_pre_step'][i] if phase == 'pre'
                             else trace['associability_post_reward'][i])
            factor = 1-alpha*associability*eligibility*multiplier*duration
            proposal = shape*factor
            columns['negative_floor_clipped_cells'][i] += np.sum(proposal < floor)
            columns['negative_cap_clipped_cells'][i] += np.sum(proposal > cap)
            initial_component *= factor
            shape = np.clip(proposal, floor, cap)
        columns['raw_min'][i], columns['raw_max'][i] = shape.min(), shape.max()
        columns['initial_component_fraction'][i] = initial_component.sum()/shape.sum()
        columns['reconstruction_mass_error'][i] = abs(
            shape.sum()-trace['shape_mass_post_step'][i])
    if np.max(columns['reconstruction_mass_error']) > 1e-8:
        raise AssertionError('Independent field reconstruction does not match exact production trace')
    return columns


def run_case(*, label, grid_size=31, initial_expected_rate=.5,
             prior_amplitude=1., alpha=.5, eta=.5, duration=180., dt=1/30,
             maximum_shape=None):
    started = time.perf_counter()
    arrays = controlled_prepared(grid_size=grid_size,
        initial_expected_rate=initial_expected_rate, prior_amplitude=prior_amplitude,
        duration=duration, dt=dt, maximum_shape=maximum_shape)
    trace = vlrecover.associative_internal_trace(
        'pearce_hall', {'alpha': alpha, 'eta': eta}, arrays)
    monitor = field_audit(arrays, trace, alpha)
    cell_area = (21.586/(grid_size-1))**2
    table = pd.DataFrame({k: v for k, v in trace.items() if np.asarray(v).ndim == 1})
    table['time_sec'] = arrays['onset']
    table['phase'] = np.select([arrays['onset'] < 90., arrays['onset'] < 120.],
                               ['old_rewarded', 'old_omitted'], default='new_rewarded')
    table['target_value_old_density'] = trace['target_values_pre_step'][:, 0]/cell_area
    table['target_value_new_density'] = trace['target_values_pre_step'][:, 1]/cell_area
    # Grid-invariant density readout used ONLY in this diagnostic comparison.
    # The original simulator/readout is neither changed nor retroactively relabelled.
    table['delta_density'] = (table.target_value_old_density-table.target_value_new_density)
    for key, value in monitor.items():
        table[key] = value
    meta = dict(label=label, grid_size=grid_size, initial_expected_rate=initial_expected_rate,
                prior_amplitude=prior_amplitude, alpha=alpha, eta=eta,
                raw_to_rate_multiplier=float(arrays['initial_reward_rate']),
                cap=float(arrays['maximum_shape']), grid_cell_area=cell_area,
                seconds=time.perf_counter()-started)
    for key, value in meta.items():
        table[key] = value
    return dict(settings=meta, trace=table)


def summarize_cases(cases):
    rows = []
    for case in cases:
        table, meta = case['trace'], case['settings']
        for phase, frame in table.groupby('phase', sort=False):
            exposure = float(frame.eligible_duration_sec.sum())
            tail = frame.loc[frame.time_sec >= frame.time_sec.max()-5.]
            row = dict(**meta, phase=phase, n_rewards=int(frame.has_reward.sum()),
                       eligible_exposure_sec=exposure,
                       observed_rate_per_eligible_s=float(frame.has_reward.sum()/exposure),
                       mean_reward_surprise=float(frame.reward_surprise.mean()),
                       final_old_rate=float(frame.old_expected_rate_per_s.iloc[-1]),
                       final_new_rate=float(frame.new_expected_rate_per_s.iloc[-1]),
                       final_raw_mass=float(frame.shape_mass_post_step.iloc[-1]),
                       final_initial_component_fraction=float(frame.initial_component_fraction.iloc[-1]),
                       tail_associability=float(tail.associability_post_step.mean()),
                       tail_omission_surprise=float(tail.omission_surprise_exposure_mean.mean()),
                       tail_old_rate=float(tail.old_expected_rate_per_s.mean()),
                       tail_new_rate=float(tail.new_expected_rate_per_s.mean()),
                       tail_delta_density=float(tail.delta_density.mean()),
                       any_floor_clip=bool((frame.negative_floor_clipped_cells+frame.positive_floor_clipped_cells > 0).any()),
                       any_cap_clip=bool((frame.positive_cap_clipped_cells+frame.negative_cap_clipped_cells > 0).any()))
            rows.append(row)
    return pd.DataFrame(rows)


def _gauge_summary(reference, transformed, multiplier):
    a, b = reference['trace'], transformed['trace']
    row = dict(multiplier=multiplier)
    for key in ('associability_post_step', 'reward_surprise',
                'omission_surprise_exposure_mean', 'old_expected_rate_per_s',
                'new_expected_rate_per_s', 'delta_density'):
        row[f'max_abs_difference_{key}'] = float(np.nanmax(abs(a[key]-b[key])))
    row['max_abs_scaled_mass_difference'] = float(np.max(abs(
        a.shape_mass_post_step-b.shape_mass_post_step/multiplier)))
    row['bounds_inactive'] = bool(not (b.positive_cap_clipped_cells
        +b.negative_cap_clipped_cells+b.positive_floor_clipped_cells
        +b.negative_floor_clipped_cells).any())
    return row


def plot_controlled_audit(result):
    import matplotlib.pyplot as plt
    cases = result['cases']
    fig, axes = plt.subplots(3, 3, figsize=(14, 10), sharex=True, constrained_layout=True)
    groups = [([c for c in cases if c['settings']['label'].startswith('rate_')], 'Initial expected rate; w0=1'),
              ([c for c in cases if c['settings']['label'].startswith('amplitude_')], 'Global amplitude; initial rate=.5/s'),
              ([c for c in cases if c['settings']['label'].startswith('eta_weak_')], 'Eta with w0=.1; initial rate=.5/s')]
    for column, (selected, title) in enumerate(groups):
        for case in selected:
            table, meta = case['trace'], case['settings']
            if column == 0:
                label = f"initial {meta['initial_expected_rate']:g}/s"
            elif column == 1:
                label = f"w0={meta['prior_amplitude']:g}"
            else:
                label = f"eta={meta['eta']:g}"
            rate = np.where(table.time_sec < 120, table.old_expected_rate_per_s,
                            table.new_expected_rate_per_s)
            axes[0, column].plot(table.time_sec, rate, label=label)
            # Omission surprise lines and exact reward-time surprise dots differ
            # intentionally: these are the model's two distinct update targets.
            line, = axes[1, column].plot(table.time_sec,
                                         table.omission_surprise_exposure_mean, label=label)
            reward = table.has_reward.astype(bool)
            axes[1, column].scatter(table.loc[reward, 'event_time_sec'],
                table.loc[reward, 'reward_surprise'], s=8, color=line.get_color())
            axes[2, column].plot(table.time_sec, table.associability_post_step, label=label)
        axes[0, column].set_title(title)
        axes[0, column].legend(fontsize=8)
        axes[2, column].set_xlabel('Continuous exposure time (s; no ITI)')
        for row in range(3):
            axes[row, column].axvspan(90, 120, color='gray', alpha=.12)
            axes[row, column].axvline(90, color='k', ls=':', lw=.8)
            axes[row, column].axvline(120, color='k', ls='--', lw=.8)
            axes[row, column].grid(alpha=.2)
    axes[0, 0].set_ylabel('Expected rate at tracked target (/s)')
    axes[1, 0].set_ylabel('Surprise: line=omission; dot=reward')
    axes[2, 0].set_ylabel('Associability')
    fig.suptitle('Current PH rule: center changes at 90 s; new target tracked at 120 s\n'
                 'Controlled continuous exposure; these are not experimental-session fits')
    return fig


def plot_grid_and_gauge(result):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for case in result['cases']:
        meta, table = case['settings'], case['trace']
        if not meta['label'].startswith('grid_'):
            continue
        label = f"{meta['grid_size']}x{meta['grid_size']}"
        axes[0].plot(table.time_sec, table.old_expected_rate_per_s, label=label)
        axes[1].plot(table.time_sec, table.delta_density, label=label)
        axes[2].plot(table.time_sec, table.initial_component_fraction, label=label)
    for ax in axes:
        ax.axvspan(90, 120, color='gray', alpha=.12)
        ax.set_xlabel('Time (s)')
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Expected rate at old target (/s)')
    axes[1].set_ylabel('Target-value contrast / grid-cell area')
    axes[2].set_ylabel('Fraction of raw mass from initial component')
    fig.suptitle('Grid audit: normalized sensory cues, same per-cell w0 and alpha\n'
                 'Diagnostic readout corrects grid-cell area; learner updates are unchanged')
    return fig


def run_controlled_audit(output_dir=None):
    started = time.perf_counter()
    cases = []
    for rate in (.1, .5, 1.):
        cases.append(run_case(label=f'rate_{rate:g}', initial_expected_rate=rate))
    for amplitude in (.1, 1., 10.):
        cases.append(run_case(label=f'amplitude_{amplitude:g}', prior_amplitude=amplitude))
    for eta in (.1, .5, 1.):
        cases.append(run_case(label=f'eta_default_{eta:g}', eta=eta))
        cases.append(run_case(label=f'eta_weak_{eta:g}', eta=eta, prior_amplitude=.1))
    for size in (21, 31, 61):
        cases.append(run_case(label=f'grid_{size}', grid_size=size))
    reference = cases[1]
    gauges = []
    for factor in (.1, 2.):
        transformed = run_case(label=f'gauge_{factor:g}', prior_amplitude=factor,
            alpha=.5*factor, maximum_shape=reference['settings']['cap']*factor)
        gauges.append(_gauge_summary(reference, transformed, factor))
        cases.append(transformed)
    result = dict(schema=SCHEMA, cases=cases, phase_summary=summarize_cases(cases),
                  gauge_audit=pd.DataFrame(gauges), seconds=time.perf_counter()-started,
                  caveats=[
                      'Continuous imposed 180-s tracking history, not an experimental session.',
                      'No ITI, gaze, transition fitting, or saccade readout.',
                      'Raw amplitude is not a Bayesian prior-confidence parameter.',
                      'Rate=.1/.5/1 is initial expectation; multiplier=rate/amplitude.',
                      'All current normalized-cue updates and production cap rules preserved.',
                      'Grid readout is density-corrected here ONLY; fitted code is unchanged.',
                      'Gauge transformation scales alpha and raw bounds; floor stays1e-9 and is audited inactive.',
                  ])
    if output_dir is not None:
        import joblib
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(result, output_dir/'controlled_audit.joblib', compress=3)
        result['phase_summary'].to_csv(output_dir/'phase_summary.csv', index=False)
        result['gauge_audit'].to_csv(output_dir/'gauge_audit.csv', index=False)
        metadata = dict(schema=SCHEMA, seconds=result['seconds'], n_cases=len(cases),
                        caveats=result['caveats'])
        (output_dir/'metadata.json').write_text(json.dumps(metadata, indent=2))
        plot_controlled_audit(result).savefig(output_dir/'controlled_dynamics.png', dpi=150)
        plot_grid_and_gauge(result).savefig(output_dir/'grid_audit.png', dpi=150)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    result = run_controlled_audit(args.output_dir)
    print(result['phase_summary'].to_string(index=False))
    print('\nGauge audit\n', result['gauge_audit'].to_string(index=False))
    print(f"\nCompleted {len(result['cases'])} cases in {result['seconds']:.1f} s")
