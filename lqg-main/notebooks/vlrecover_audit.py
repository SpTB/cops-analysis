"""Small, resumable optimizer audits on existing VL2 recovery datasets."""

from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import vlrecover


def select_dual_audit_jobs(results, n_successful=6, seed=2026, tolerance=1e-3):
    """Select every truth-NLL failure plus a stratified successful sample."""
    table = pd.DataFrame(results).copy()
    failed = table.fitted_nll > table.true_nll + tolerance
    failures = table.loc[failed].copy()
    failures['audit_group'] = 'worse_than_truth'
    eligible = table.loc[~failed & table.converged.astype(bool)].copy()
    rng = np.random.default_rng(seed)
    eligible['_shuffle'] = rng.random(len(eligible))
    eligible = eligible.sort_values('_shuffle')
    # Cycle across policy x generating-gap strata before taking a second fit
    # from a stratum. This sample is for diagnostics, not population inference.
    strata = ['reward_center_repeat_policy', 'true_alpha_gap']
    eligible['_round'] = eligible.groupby(strata).cumcount()
    sample = eligible.sort_values(['_round', '_shuffle']).head(int(n_successful))
    sample = sample.drop(columns=['_shuffle', '_round'])
    sample['audit_group'] = 'apparently_successful'
    return pd.concat([failures, sample], ignore_index=True)


def run_dual_optimizer_audit(source_dir, *, output_dir=None, n_successful=6,
                             seed=2026, maxiter=120, resume=True):
    """Regenerate original observations, then fit in float64 from all five starts.

    Generation retains its original precision, seeds, task and parameter values.
    Only replay/optimization use float64. Neither the true vector nor its local
    neighborhood is supplied as an optimization start. Its likelihood is used
    solely as an independently evaluated threshold for additional retries.
    """
    import joblib

    source_dir = Path(source_dir)
    source_bytes = (source_dir/'within_family_recovery.csv').read_bytes()
    config_bytes = (source_dir/'within_family_recovery_config.json').read_bytes()
    original = pd.read_csv(source_dir/'within_family_recovery.csv')
    saved = json.loads(config_bytes)
    selected = select_dual_audit_jobs(original, n_successful, seed)
    options = {
        'schema': 'dual-optimizer-audit-v1', 'n_successful': int(n_successful),
        'seed': int(seed), 'maxiter': int(maxiter),
        'precision': 'float64', 'strategy': 'robust_multistart',
    }
    digest = hashlib.sha256(
        source_bytes + config_bytes + json.dumps(options, sort_keys=True).encode()
    ).hexdigest()[:12]
    output = (source_dir/'optimizer_audit'/digest if output_dir is None
              else Path(output_dir)/digest)
    output.mkdir(parents=True, exist_ok=True)
    selected.to_csv(output/'selected_jobs.csv', index=False)
    print(f"Optimizer audit: {len(selected)} jobs; output: {output}", flush=True)
    rows = []
    wall_started = time.perf_counter()
    for index, (_, row) in enumerate(selected.iterrows(), 1):
        policy = str(row.reward_center_repeat_policy)
        identifier = f'{policy}_{row.parameter_id}_rep{int(row.replicate):03d}'
        checkpoint = output/f'{identifier}.joblib'
        if resume and checkpoint.exists():
            rows.append(joblib.load(checkpoint))
            print(f'Audit finished: {index}/{len(selected)} (checkpoint)', flush=True)
            continue
        print(f'Starting audit {index}/{len(selected)}: {identifier}', flush=True)
        started = time.perf_counter()
        simulation_config = copy.deepcopy(saved['designs'][policy]['config'])
        true_parameters = {
            key: float(row['true_'+key])
            for key in ('alpha_slow', 'alpha_gap', 'alpha_fast', 'fast_weight')
        }
        old_parameters = {
            key: float(row['fitted_'+key])
            for key in ('alpha_slow', 'alpha_gap', 'alpha_fast', 'fast_weight')
        }
        sessions = vlrecover.simulate_family_sessions(
            'dual_timescale', true_parameters, simulation_config,
            replicate=int(row.replicate),
        )
        simulation_sec = time.perf_counter()-started
        fit_config = copy.deepcopy(simulation_config)
        fit_config['jax_precision'] = 'float64'
        verification_started = time.perf_counter()
        true_nll64, _ = vlrecover._sessions_nll_jax(
            sessions, 'dual_timescale', true_parameters, fit_config,
        )
        truth_verification_sec = time.perf_counter()-verification_started
        fit_config['dual_optimizer'] = {
            'ftol': 1e-12, 'gtol': 1e-5,
            'gradient_check_tolerance': 1e-3, 'verify_gradient': True,
            'retry_above_nll': true_nll64,
            'incumbent_vector': vlrecover._encode_parameters(
                'dual_timescale', old_parameters,
            ).tolist(),
        }
        fit_started = time.perf_counter()
        fit = vlrecover.fit_within_family(
            sessions, 'dual_timescale', fit_config,
            maxiter=maxiter, optimizer_backend='jax',
            optimizer_strategy='robust_multistart', jax_gradient_mode='forward',
        )
        fit_sec = time.perf_counter()-fit_started
        old_key = tuple(np.round(vlrecover._encode_parameters(
            'dual_timescale', old_parameters,
        ), 10))
        old_nll64 = fit['objective_cache'][old_key]
        result = row.to_dict()
        for key in ('alpha_slow', 'alpha_gap', 'alpha_fast', 'fast_weight'):
            result['old_fitted_'+key] = old_parameters[key]
            result['fitted_'+key] = fit['parameters'][key]
        result.update({
            'old_converged': bool(row.converged),
            'old_nll_mixed': float(row.fitted_nll),
            'old_true_nll_mixed': float(row.true_nll),
            'old_nll_float64': float(old_nll64),
            'true_nll': true_nll64, 'fitted_nll': fit['total_nll'],
            'nll_improvement_float64': old_nll64-fit['total_nll'],
            'nll_above_truth': fit['total_nll']-true_nll64,
            'converged': fit['success'], 'n_evaluations': fit['n_evaluations'],
            'simulation_sec': simulation_sec, 'fit_sec': fit_sec,
            'truth_verification_sec': truth_verification_sec,
            'old_runtime_sec': float(row.runtime_sec),
            'runtime_sec': time.perf_counter()-started,
            'jax_precision': 'float64',
            'optimizer_strategy': fit['optimizer_strategy'],
            **{key: value for key, value in fit.items()
               if key.startswith('optimizer_') and key != 'optimizer_attempts'},
        })
        joblib.dump({'result': result, 'attempts': fit['optimizer_attempts']},
                    output/f'{identifier}_attempts.joblib', compress=3)
        joblib.dump(result, checkpoint, compress=3)
        rows.append(result)
        pd.DataFrame(rows).to_csv(output/'audit_results.csv', index=False)
        print(
            f"Audit finished: {index}/{len(selected)}; "
            f"NLL improvement={result['nll_improvement_float64']:.4f}; "
            f"above truth={result['nll_above_truth']:.4f}; "
            f"collapsed={result['optimizer_collapsed']}; "
            f"{result['runtime_sec']/60:.1f} min", flush=True,
        )
        del sessions, fit
    results = pd.DataFrame(rows)
    results.to_csv(output/'audit_results.csv', index=False)
    (output/'audit_settings.json').write_text(
        json.dumps({**options, 'source_dir': str(source_dir),
                    'wall_sec_this_run': time.perf_counter()-wall_started}, indent=2),
        encoding='utf-8',
    )
    return results, output


def plot_dual_optimizer_audit(results):
    """Compare likelihoods, parameter errors, and costs on the selected jobs."""
    import matplotlib.pyplot as plt

    table = pd.DataFrame(results)
    figure, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for group, subset in table.groupby('audit_group'):
        axes[0].scatter(subset.old_nll_float64-subset.true_nll,
                        subset.fitted_nll-subset.true_nll, label=group, alpha=.8)
    limits = axes[0].get_xlim()
    axes[0].plot(limits, limits, '--', color='gray')
    axes[0].axhline(0, color='black', lw=.8)
    axes[0].set(xlabel='Old NLL minus truth (float64)',
                ylabel='New NLL minus truth (float64)', title='Below diagonal = improved')
    axes[0].legend(frameon=False, fontsize=8)
    parameters = ('alpha_slow', 'alpha_fast', 'fast_weight')
    x = np.arange(3)
    for offset, prefix, label in ((-.18, 'old_fitted_', 'Old'), (.18, 'fitted_', 'New')):
        values = [np.mean(np.abs(table[prefix+p]-table['true_'+p])) for p in parameters]
        axes[1].bar(x+offset, values, width=.36, label=label)
    axes[1].set(xticks=x, xticklabels=parameters, ylabel='Mean absolute error',
                title='Selected subset only')
    axes[1].tick_params(axis='x', rotation=20)
    axes[1].legend(frameon=False)
    axes[2].bar(np.arange(len(table)), table.fit_sec/60, label='Fit + gradient check')
    axes[2].bar(np.arange(len(table)), table.simulation_sec/60,
                bottom=table.fit_sec/60, label='Simulation')
    axes[2].bar(np.arange(len(table)), table.truth_verification_sec/60,
                bottom=(table.fit_sec+table.simulation_sec)/60, label='Truth verification')
    axes[2].set(xlabel='Audit job', ylabel='Minutes', title='Runtime per job')
    axes[2].legend(frameon=False, fontsize=8)
    return figure, axes
