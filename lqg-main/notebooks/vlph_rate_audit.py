"""Conditional audit of PH initialization, rate calibration and scale gauges.

No production learner or old simulated history is changed. These are replay
counterfactuals on saved baseline-generated histories, not parameter recovery
under the alternate initializations and not evidence that an alternate model
fits actual gaze better. 'Raw amplitude' is not Bayesian prior confidence.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

import vlrecover
import vlsim
import vlph_dynamics as dynamics


SCHEMA = 'ph-rate-initialization-audit-v1'


def specifications(alpha, *, initial_rates=(.1, .5, 1.), raw_amplitudes=(.1, 1., 10.),
                   eta_values=(.1, .5, 1.), reference_rate=.5):
    """Factorial fixed-alpha tests plus feasible exact-gauge/gain controls.

    Set w0=m, rate_multiplier=initial_rate/m. In physical rate units the
    learning coefficient is gamma=alpha*rate_multiplier, so fixed-alpha changes
    of initial rate or raw amplitude ALSO change effective learning speed.
    Compensated controls make this coupling explicit rather than hiding it.
    """
    alpha = float(alpha)
    if not 0 < alpha <= 1:
        raise ValueError('Use alpha in (0,1]')
    rates, amplitudes, etas = map(lambda x: np.atleast_1d(np.asarray(x, float)),
                                 (initial_rates, raw_amplitudes, eta_values))
    if (any(x.ndim != 1 or not len(x) or not np.all(np.isfinite(x)) for x in (rates, amplitudes, etas))
            or np.any(rates <= 0) or np.any(amplitudes <= 0) or np.any((etas < 0)|(etas > 1))):
        raise ValueError('Positive finite rates/amplitudes and eta in [0,1] required')
    rows = []
    for rate in rates:
        for amplitude in amplitudes:
            for eta in etas:
                rows.append(dict(control='fixed_alpha', initial_rate=float(rate), amplitude=float(amplitude),
                                 alpha=alpha, eta=float(eta), rate_multiplier=float(rate/amplitude)))
    # w'=m*w, scale'=scale/m, alpha'=m*alpha, with m=.1. All alpha<=1.
    if .1 in amplitudes and reference_rate in rates:
        for eta in etas:
            rows.append(dict(control='gauge_compensated', initial_rate=float(reference_rate),
                amplitude=.1, alpha=.1*alpha, eta=float(eta), rate_multiplier=float(reference_rate/.1)))
    # Hold physical rate-learning gain gamma fixed while changing initial rate.
    for rate in rates:
        matched = alpha*reference_rate/rate
        if not np.isclose(rate, reference_rate) and matched <= 1:
            for eta in etas:
                rows.append(dict(control='gain_matched', initial_rate=float(rate), amplitude=1.,
                                 alpha=float(matched), eta=float(eta), rate_multiplier=float(rate)))
    frame = pd.DataFrame(rows)
    frame['physical_learning_gain'] = frame.alpha*frame.rate_multiplier
    return frame


if vlrecover.jax is not None:
    def _batch_trace(parameters, arrays):
        def one(row):
            alpha, eta, scale, amplitude = row
            changed = dict(arrays,
                initial_shape=arrays['initial_shape']*amplitude,
                initial_reward_rate=scale,
                maximum_shape=1/vlrecover.jnp.maximum(-vlrecover.jnp.expm1(-scale*arrays['dt']), 1e-6))
            return vlrecover._associative_internal_trace_impl_jax(
                vlrecover.jnp.stack((alpha, eta, alpha*0)), changed, 2)[1]
        return vlrecover.jax.vmap(one)(parameters)

    _batch_trace_jit = vlrecover.jax.jit(_batch_trace)


def _metrics(trace, row, source, prepared, truth_p):
    a, eta, scale, amplitude = row.alpha, row.eta, row.rate_multiplier, row.amplitude
    pre = np.asarray(trace['eligible_duration_pre_reward_sec'])
    post = np.asarray(trace['eligible_duration_post_reward_sec'])
    rate_pre = np.asarray(trace['expected_rate_pre_segment_per_s'])
    rate_post = np.asarray(trace['expected_rate_post_segment_per_s'])
    events = np.asarray(trace['has_reward'], bool)
    n_rewards, exposure = int(events.sum()), float((pre+post).sum())
    predicted_count = float((pre*rate_pre+post*rate_post).sum())
    event_rates = np.maximum(np.asarray(trace['expected_rate_at_reward_per_s'])[events], 1e-12)
    surprise = np.asarray(trace['reward_surprise'])[events]
    p, _ = dynamics._probabilities(np.asarray(trace['delta_pre_step']), prepared)
    following = np.asarray(prepared['following_state'])
    observed_nll = -np.log(np.maximum(p[np.arange(len(p)), following], 1e-300)).sum()
    proposal = np.asarray(trace['effective_learning_rate_at_reward'])[events]*np.asarray(trace['trace_mass_at_reward'])[events]
    cap_loss = np.maximum(proposal-np.asarray(trace['positive_update_l1'])[events], 0.)
    eligible_nt = (np.asarray(prepared['current_state']) == vlsim.NONTRACKING)*(pre+post)
    result = dict(**source, **row._asdict(), n_rewards=n_rewards, eligible_sec=exposure,
        observed_rate_per_model_eligible_sec=n_rewards/exposure,
        predicted_count=predicted_count, predicted_count_ratio=predicted_count/max(n_rewards, 1),
        average_predicted_rate=predicted_count/exposure,
        # Working calibration diagnostic only: the segment-end rate is an
        # approximation, not a newly implemented exact reward likelihood.
        working_reward_nll_per_release=(predicted_count-float(np.log(event_rates).sum()))/max(n_rewards, 1),
        reward_surprise_p05=float(np.quantile(surprise, .05)),
        reward_surprise_median=float(np.median(surprise)),
        reward_surprise_p95=float(np.quantile(surprise, .95)),
        associability_median=float(np.median(trace['associability_pre_step'])),
        associability_sd=float(np.std(trace['associability_pre_step'])),
        omission_surprise_exposure_mean=float((
            pre*np.asarray(trace['omission_surprise_pre_segment'])
            +post*np.asarray(trace['omission_surprise_post_segment'])).sum()/exposure),
        nontracking_fraction_of_model_exposure=float(eligible_nt.sum()/exposure),
        nontracking_associability_change_l1=float(np.sum(np.abs(
            np.asarray(trace['associability_post_step'])-np.asarray(trace['associability_pre_step']))
            *(np.asarray(prepared['current_state']) == vlsim.NONTRACKING))),
        positive_cap_loss=float(cap_loss.sum()), positive_proposed_mass=float(proposal.sum()),
        normalized_prior_mass=float(len(prepared['initial_shape'])*amplitude),
        physical_rate_ceiling=float(scale/max(-np.expm1(-scale*float(prepared['dt'])), 1e-6)),
        expected_transition_kl_to_source=float(np.maximum(dynamics._kl(truth_p, p), 0).sum()),
        observed_transition_nll=float(observed_nll))
    return result, p


def audit_history(source_directory, *, true_alpha=.5, replicate=0, true_eta=.5,
                  initial_rates=(.1, .5, 1.), raw_amplitudes=(.1, 1., 10.),
                  eta_values=(.1, .5, 1.), batch_size=4):
    """Reuse one exactly saved history; generate no new behavioral observations."""
    started = time.perf_counter()
    directory = vlrecover.resolve_host_path(source_directory)
    aggregate = dynamics.load_diagnostic(directory)
    path = directory/f'alpha_{true_alpha:g}_eta_{true_eta:g}_rep_{replicate:02d}.joblib'
    saved = vlsim.load_joblib_portable(path)
    if saved.get('history') is None:
        raise ValueError('The source checkpoint must retain its exact history')
    config = aggregate['settings']['design']
    prepared = vlrecover._prepare_associative_jax_session(saved['history'], config)
    reference = vlrecover.associative_internal_trace('pearce_hall',
        dict(alpha=true_alpha, eta=true_eta), prepared)
    discrepancy = float(np.max(np.abs(reference['delta_pre_step']-saved['truth_delta'])))
    if discrepancy > 1e-8:
        raise ValueError(f'Saved history replay differs ({discrepancy:g})')
    truth_p, _ = dynamics._probabilities(reference['delta_pre_step'], prepared)
    specs = specifications(true_alpha, initial_rates=initial_rates,
        raw_amplitudes=raw_amplitudes, eta_values=eta_values)
    arrays = {key: vlrecover.jnp.asarray(value) for key, value in prepared.items()}
    records, predictions, summaries = [], {}, {}
    source = dict(true_alpha=float(true_alpha), true_eta=float(true_eta), replicate=int(replicate))
    for start in range(0, len(specs), int(batch_size)):
        part = specs.iloc[start:start+int(batch_size)]
        parameters = vlrecover.jnp.asarray(part[['alpha','eta','rate_multiplier','amplitude']].to_numpy(),
                                            dtype=arrays['initial_shape'].dtype)
        outputs = _batch_trace_jit(parameters, arrays)
        raw = {key: np.asarray(value) for key, value in outputs.items()}
        for local, row in enumerate(part.itertuples(index=False)):
            trace = {name: value[local] for name, value in raw.items()}
            record, p = _metrics(trace, row, source, prepared, truth_p)
            records.append(record)
            key = (row.control, row.initial_rate, row.amplitude, row.eta)
            predictions[key] = p
            # Only retain arrays needed for exact gauge comparisons (not all maps).
            summaries[key] = (np.asarray(trace['delta_pre_step']),
                np.asarray(trace['associability_pre_step']),
                np.asarray(trace['expected_rate_pre_segment_per_s']))
    sensitivity, gauges = [], []
    low_eta, high_eta = float(min(eta_values)), float(max(eta_values))
    for control, rate, amplitude in dict.fromkeys(key[:3] for key in predictions):
        low, high = predictions[(control,rate,amplitude,low_eta)], predictions[(control,rate,amplitude,high_eta)]
        sensitivity.append(dict(**source, control=control, initial_rate=rate, amplitude=amplitude,
            eta_low=low_eta, eta_high=high_eta,
            probability_rms=float(np.sqrt(np.mean((low-high)**2))),
            expected_pair_kl_total=float(np.maximum(dynamics._kl(low, high), 0).sum())))
    for eta in eta_values:
        key = ('gauge_compensated', .5, .1, float(eta))
        baseline_key = ('fixed_alpha', .5, 1., float(eta))
        if key not in predictions or baseline_key not in predictions:
            continue
        gauges.append(dict(**source, eta=float(eta), raw_scale=.1,
            max_probability_error=float(np.max(np.abs(predictions[key]-predictions[baseline_key]))),
            max_value_error=float(np.max(np.abs(summaries[key][0]-summaries[baseline_key][0]))),
            max_associability_error=float(np.max(np.abs(summaries[key][1]-summaries[baseline_key][1]))),
            max_expected_rate_error=float(np.max(np.abs(summaries[key][2]-summaries[baseline_key][2])))))
    return dict(metrics=pd.DataFrame(records), sensitivity=pd.DataFrame(sensitivity),
                gauges=pd.DataFrame(gauges), source_file=str(path), replay_error=discrepancy,
                seconds=time.perf_counter()-started)


def run_audit(source_directory, output_root, *, source_alphas=(.25,.5,1.),
              replicates=(0,1,2), source_eta=.5, initial_rates=(.1,.5,1.),
              raw_amplitudes=(.1,1.,10.), eta_values=(.1,.5,1.),
              batch_size=4, n_jobs=1, resume=True):
    """Checkpoint each replay audit; no previous fit/checkpoint is overwritten."""
    import joblib
    source_directory = vlrecover.resolve_host_path(source_directory)
    settings = dict(schema=SCHEMA, source_config=json.loads((source_directory/'settings.json').read_text()),
        source_alphas=list(source_alphas), replicates=list(replicates), source_eta=float(source_eta),
        initial_rates=list(initial_rates), raw_amplitudes=list(raw_amplitudes), eta_values=list(eta_values),
        conditional='same saved states/sensory/rewards; alternate initializations not new generative recovery')
    payload = json.dumps(settings, sort_keys=True, default=dynamics._json)
    directory = Path(output_root)/hashlib.sha256(payload.encode()).hexdigest()[:12]
    directory.mkdir(parents=True, exist_ok=True)
    (directory/'settings.json').write_text(payload, encoding='utf-8')
    tasks = [(float(alpha), int(rep)) for alpha in source_alphas for rep in replicates]
    def job(alpha, rep):
        path = directory/f'alpha_{alpha:g}_rep_{rep:02d}.joblib'
        if resume and path.is_file():
            return joblib.load(path), True
        result = audit_history(source_directory, true_alpha=alpha, replicate=rep, true_eta=source_eta,
            initial_rates=initial_rates, raw_amplitudes=raw_amplitudes, eta_values=eta_values, batch_size=batch_size)
        joblib.dump(result, path, compress=3)
        return result, False
    if int(n_jobs) > 1:
        if any(device.platform != 'cpu' for device in vlrecover.jax.devices()):
            raise ValueError('Use n_jobs=1 for the shared GPU')
        from joblib import Parallel, delayed, parallel_config
        with parallel_config(backend='loky', inner_max_num_threads=1):
            outputs = Parallel(n_jobs=int(n_jobs), return_as='generator_unordered')(
                delayed(job)(alpha, rep) for alpha, rep in tasks)
    else:
        outputs = (job(alpha, rep) for alpha, rep in tasks)
    results = []
    print(f'Rate/prior audits completed: 0/{len(tasks)}', flush=True)
    for index, (result, reused) in enumerate(outputs, 1):
        results.append(result)
        print(f'Rate/prior audits completed: {index}/{len(tasks)} '
              f'({"loaded" if reused else "computed"}; {result["seconds"]:.1f}s)', flush=True)
    tables = {key:pd.concat([result[key] for result in results], ignore_index=True)
              for key in ('metrics','sensitivity','gauges')}
    result = dict(settings=settings, directory=str(directory), **tables,
        timing=pd.DataFrame([dict(source_file=r['source_file'], seconds=r['seconds'], replay_error=r['replay_error'])
                              for r in results]))
    for key in (*tables, 'timing'):
        result[key].to_csv(directory/f'{key}.csv', index=False)
    joblib.dump(result, directory/'rate_audit.joblib', compress=3)
    return result


def load_audit(path):
    path = vlrecover.resolve_host_path(path)
    if path.is_dir():
        path = path/'rate_audit.joblib'
    result = vlsim.load_joblib_portable(path)
    result['directory'] = str(path.parent)
    return result


def plot_audit(result, *, source_alpha=.5):
    """Descriptive means over repeats; never pool source-alpha cells as replications."""
    import matplotlib.pyplot as plt
    import matplotlib.colors as colors
    table = result['metrics']
    table = table.loc[np.isclose(table.true_alpha, source_alpha) & (table.control == 'fixed_alpha')]
    sensitivity = result['sensitivity']
    sensitivity = sensitivity.loc[np.isclose(sensitivity.true_alpha, source_alpha)
                                  & (sensitivity.control == 'fixed_alpha')]
    rates, amplitudes = np.sort(table.initial_rate.unique()), np.sort(table.amplitude.unique())
    fields = [(table.loc[np.isclose(table.eta,.5)],'predicted_count_ratio','Predicted / observed reward count',False),
              (table.loc[np.isclose(table.eta,.5)],'reward_surprise_median','Median reward surprise',False),
              (table.loc[np.isclose(table.eta,.5)],'associability_median','Median associability',False),
              (sensitivity,'expected_pair_kl_total','Eta .1 vs 1 separation (expected nats/session)',True)]
    fig, axes = plt.subplots(1,4,figsize=(16,4.8))
    for ax,(frame,metric,title,log) in zip(axes,fields):
        matrix = frame.groupby(['amplitude','initial_rate'])[metric].mean().unstack().reindex(index=amplitudes,columns=rates).to_numpy()
        norm = colors.LogNorm(vmin=max(float(matrix.min()),1e-12),vmax=max(float(matrix.max()),1e-11)) if log else None
        image = ax.imshow(matrix,origin='lower',aspect='auto',cmap='viridis',norm=norm)
        for i in range(len(amplitudes)):
            for j in range(len(rates)):
                ax.text(j,i,f'{matrix[i,j]:.3g}',ha='center',va='center',color='white',fontsize=10,
                        bbox={'facecolor':'black','alpha':.35,'edgecolor':'none','pad':1})
        ax.set(xticks=np.arange(len(rates)),xticklabels=[f'{v:g}' for v in rates],
               yticks=np.arange(len(amplitudes)),yticklabels=[f'{v:g}' for v in amplitudes],
               xlabel='Initial expected rate (per eligible s)',title=title)
        fig.colorbar(image,ax=ax,shrink=.7)
    axes[0].set_ylabel('Raw initial field amplitude (not confidence)')
    fig.suptitle(f'Initialization audit: alpha={source_alpha:g}; same recorded histories; mean over repeats')
    fig.text(.01,.01,'Changing amplitude at fixed initial rate also changes effective learning gain; no Bayesian prior-strength parameter was added.\n'
             'Greater eta separation alone is not better calibration or successful parameter recovery. Reward-count comparison uses the current model exposure clock.',fontsize=9)
    fig.tight_layout(rect=(0,.13,1,.93))
    return fig
