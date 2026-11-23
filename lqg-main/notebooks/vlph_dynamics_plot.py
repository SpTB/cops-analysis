"""Replicate-aware displays for the PH evidence-alignment diagnostic.

Jumps and CV folds are repeated observations of one simulated history, not
independent replicates. Every uncertainty interval below is computed across
independent simulation replicates only. This module does not replay or fit a
learner and never writes a result implicitly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


_HISTORY = ['true_alpha', 'true_eta', 'replicate']
_CANDIDATE = ['true_alpha', 'true_eta', 'mode', 'eta']
_ALIGN_METRICS = (
    'associability', 'effective_rate', 'associability_abs_error',
    'effective_rate_abs_error', 'value_abs_error', 'probability_abs_error',
    'transition_kl', 'reward_indicator', 'reward_rate_per_s', 'reward_surprise',
    'omission_surprise', 'eligible_fraction', 'positive_update_l1', 'negative_update_l1',
)
_CONTRAST_METRICS = (
    'selected_alpha', 'associability_rms', 'effective_rate_rms',
    'value_difference_rms', 'probability_rms', 'transition_kl', 'transition_kl_total', 'map_js',
)


def _table(result, name):
    table = pd.DataFrame(result[name]).copy()
    if table.empty:
        raise ValueError(f'The diagnostic has no {name!r} rows')
    return table


def _reference(table, reference_type):
    """Never silently mix real jumps with matched stable-window controls."""
    if 'reference_type' not in table:
        table = table.assign(reference_type='jump')
    if reference_type is not None:
        table = table.loc[table.reference_type == reference_type].copy()
    if table.empty:
        raise ValueError(f'No observations for reference_type={reference_type!r}')
    return table


def _candidate_filter(table, candidate_etas):
    if candidate_etas is None:
        return table
    levels = np.atleast_1d(np.asarray(candidate_etas, float))
    if (levels.ndim != 1 or not len(levels) or not np.all(np.isfinite(levels))
            or np.any((levels < 0) | (levels > 1)) or len(np.unique(levels)) != len(levels)):
        raise ValueError('candidate_etas must contain distinct finite levels in [0,1]')
    available = np.asarray(table.eta.unique(), float)
    missing = [float(level) for level in levels if not np.isclose(available, level).any()]
    if missing:
        raise ValueError(f'Requested candidate etas are unavailable: {missing}')
    return table.loc[np.isclose(np.asarray(table.eta)[:, None], levels[None, :]).any(1)].copy()


def _replicate_summary(table, keys, metrics):
    """One row per simulation per key is required before calling this helper."""
    if table.duplicated(list(keys)+['replicate']).any():
        raise ValueError('Repeated observations must first be collapsed within replicate')
    output = table.groupby(list(keys), dropna=False)[list(metrics)].agg(['mean', 'std', 'count'])
    output.columns = [f'{metric}_{stat}' for metric, stat in output.columns]
    output = output.reset_index()
    for metric in metrics:
        output[f'{metric}_sem'] = (
            output[f'{metric}_std']/np.sqrt(output[f'{metric}_count'])
        )
    return output


def aggregate_aligned(result, *, table_name='aligned', reference_type='jump'):
    """Average equally across jumps within each history, then across histories.

    The number of observed jumps may differ between histories. Histories are
    still equally weighted; n_steps is deliberately not an independent sample
    count. Available-case time bins can contain different numbers of histories.
    """
    table = _reference(_table(result, table_name), reference_type)
    metrics = ([m for m in _ALIGN_METRICS if m in table]
               if table_name == 'aligned' else ['map_js'])
    keys = _CANDIDATE+['reference_type', 'anchor', 'time_sec']
    within = table.groupby(keys+['replicate'], dropna=False)[metrics].mean().reset_index()
    return within, _replicate_summary(within, keys, metrics)


def aggregate_cv(result):
    """Collapse whole-trial CV folds using their held-out trial counts first."""
    table = _table(result, 'cv')
    keys = _CANDIDATE+['replicate']
    weights = np.asarray(table.n_test_trials, float)
    if not np.all(np.isfinite(weights) & (weights > 0)):
        raise ValueError('CV held-out trial counts must be finite and positive')
    metrics = [c for c in ('test_nll', 'test_nll_minus_truth', 'selected_alpha') if c in table]
    weighted = table[keys].copy()
    weighted['n_test_trials'] = weights
    for metric in metrics:
        weighted[metric] = np.asarray(table[metric], float)*weights
    within = weighted.groupby(keys, dropna=False).sum().reset_index()
    for metric in metrics:
        within[metric] /= within.n_test_trials
    return within, _replicate_summary(within, _CANDIDATE, metrics)


def evidence_delay_tables(result, *, reference_type='jump'):
    """Return conditional delay and censoring fractions per independent history.

    Unreached anchors remain censored: they never become zero-delay events.
    Delays are conditional on evidence observed before the next reward jump or
    session end. A censored fraction is reported beside them, not silently lost.
    """
    table = _reference(_table(result, 'anchors'), reference_type)
    table = table.loc[table.anchor != 'jump'].copy()
    table['observed'] = table.observed.astype(bool)
    keys = _HISTORY+['reference_type', 'anchor']
    total = table.groupby(keys, dropna=False).agg(
        n_jumps=('observed', 'size'), n_observed=('observed', 'sum'),
    ).reset_index()
    total['censored_fraction'] = 1-total.n_observed/total.n_jumps
    observed = table.loc[table.observed]
    delay = observed.groupby(keys, dropna=False)[['delay_active_sec', 'delay_trials']].mean().reset_index()
    within = total.merge(delay, on=keys, how='left', validate='one_to_one')
    metrics = ['delay_active_sec', 'delay_trials', 'censored_fraction']
    summary = _replicate_summary(within, ['true_alpha', 'true_eta', 'reference_type', 'anchor'], metrics)
    return within, summary


def evidence_specificity_tables(result):
    """Pair jump and stable-window summaries within each generating history."""
    anchors = pd.DataFrame(result['anchors'])
    if 'reference_type' not in anchors or 'stable_control' not in set(anchors.reference_type):
        return dict(evidence_specificity=pd.DataFrame(), evidence_specificity_per_replicate=pd.DataFrame())
    within, _ = evidence_delay_tables(result, reference_type=None)
    jump = within.loc[within.reference_type == 'jump'].drop(columns='reference_type')
    stable = within.loc[within.reference_type == 'stable_control'].drop(columns='reference_type')
    pair = jump.merge(stable, on=_HISTORY+['anchor'], suffixes=('_jump', '_stable'), validate='one_to_one')
    metrics = ['delay_active_sec', 'delay_trials', 'censored_fraction']
    differences = []
    for metric in metrics:
        name = f'{metric}_jump_minus_stable'
        pair[name] = pair[f'{metric}_jump']-pair[f'{metric}_stable']
        differences.append(name)
    summary = _replicate_summary(pair, ['true_alpha', 'true_eta', 'anchor'], differences)
    return dict(evidence_specificity=summary, evidence_specificity_per_replicate=pair)


def plot_evidence_specificity(result, *, true_eta=.5, anchor='strong_evidence'):
    """Does the prespecified evidence criterion also fire in a stable window?"""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    _, summary = evidence_delay_tables(result, reference_type=None)
    if 'stable_control' not in set(summary.reference_type):
        raise ValueError('No matched stable-control anchors; rerun the updated diagnostic')
    alphas = np.sort(summary.true_alpha.unique())
    etas = np.sort(summary.true_eta.unique())
    colors = plt.get_cmap('viridis')(np.linspace(.1, .85, len(alphas)))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for alpha, color in zip(alphas, colors):
        for reference_type, style in [('jump', '-'), ('stable_control', '--')]:
            part = summary.loc[np.isclose(summary.true_alpha, alpha)
                & (summary.anchor == anchor) & (summary.reference_type == reference_type)].sort_values('true_eta')
            for ax, metric in zip(axes[:2], ['delay_active_sec', 'censored_fraction']):
                ax.errorbar(part.true_eta, part[f'{metric}_mean'],
                            yerr=part[f'{metric}_sem'].fillna(0), color=color,
                            ls=style, marker='o', ms=4, capsize=2)
    axes[0].set(xlabel='Generating eta', ylabel='Conditional evidence delay (active sec)',
                title=f'Delay to {anchor.replace("_", " ")}', xticks=etas)
    axes[1].set(xlabel='Generating eta', ylabel='Fraction censored before next jump/end',
                title='Unreached evidence criterion', xticks=etas, ylim=(-.025, 1.025))
    table = _reference(_table(result, 'aligned'), None)
    table = table.loc[np.isclose(table.true_eta, true_eta) & (table.anchor == anchor)
                      & (table['mode'] == 'fixed_alpha')]
    table = table.loc[np.isclose(table.eta, table.eta.min())]
    if 'reward_surprise' not in table:
        raise ValueError('Updated generating surprise traces are required')
    keys = ['true_alpha', 'true_eta', 'reference_type', 'time_sec']
    within = table.groupby(keys+['replicate'], dropna=False)[['reward_surprise']].mean().reset_index()
    surprise = _replicate_summary(within, keys, ['reward_surprise'])
    for alpha, color in zip(alphas, colors):
        for reference_type, style in [('jump', '-'), ('stable_control', '--')]:
            part = surprise.loc[np.isclose(surprise.true_alpha, alpha)
                                & (surprise.reference_type == reference_type)].sort_values('time_sec')
            time = part.time_sec.to_numpy(float)
            mean = part.reward_surprise_mean.to_numpy(float)
            sem = part.reward_surprise_sem.fillna(0).to_numpy(float)
            axes[2].plot(time, mean, color=color, ls=style, lw=1.5)
            axes[2].fill_between(time, mean-sem, mean+sem, color=color, alpha=.08, linewidth=0)
    axes[2].set(xlabel='Active sec from evidence criterion', ylabel='Actual-release surprise (conditional)',
                title=f'Surprise specificity: generating eta={true_eta:g}', ylim=(0, 1.025))
    axes[2].axvline(0, color='.4', ls=':', lw=1)
    for ax in axes:
        ax.grid(alpha=.18)
    axes[0].set_ylim(bottom=0)
    handles = [Line2D([0], [0], color=c, label=f'Generating alpha={a:g}') for a, c in zip(alphas, colors)]
    handles += [Line2D([0], [0], color='.3', ls=s, label=r)
                for r, s in [('Physical jump window', '-'), ('Mid-block stable control', '--')]]
    fig.legend(handles=handles, loc='upper center', ncol=len(handles), frameon=False)
    return _finish(fig,
        'Same prespecified criterion applied after physical jumps and at matched mid-block stable references. '
        'Integrated expected omission exposure can cross its threshold without a reward-location change.\n'
        'Delays conditional on observed evidence; censoring shown separately. Means +/- SEM across independent '
        'simulations after averaging repeated windows within each history. Not a change-point detector or causal effect estimate.',
        bottom=.2)


def summary_tables(result):
    """Replicate summaries, eta=0 versus 1 contrasts, and alpha-compensation.

    Endpoint eta comparisons are direct eta=0 versus 1 prediction differences
    replayed on the same history, NOT differences between errors from truth.
    Refit reduction = fixed-alpha discrepancy minus profiled-alpha discrepancy;
    positive values mean alpha compensation reduced that discrepancy. Finite
    alpha profiling is an all-history descriptive exercise, not an extra CV fit.
    """
    contrasts = _table(result, 'contrasts')
    metrics = [c for c in _CONTRAST_METRICS if c in contrasts]
    if contrasts.duplicated(_CANDIDATE+['replicate']).any():
        raise ValueError('Expected one contrast row per history and candidate')
    summaries = _replicate_summary(contrasts, _CANDIDATE, metrics)
    paired = pd.DataFrame(result.get('eta_extremes', []))
    difference_metrics = [m for m in _CONTRAST_METRICS if m != 'selected_alpha' and m in paired]
    difference_metrics += [m for m in ('alpha_eta0', 'alpha_eta1') if m in paired]
    endpoint_summary = _replicate_summary(
        paired, ['true_alpha', 'true_eta', 'mode'], difference_metrics,
    ) if len(paired) else pd.DataFrame()
    fixed = contrasts.loc[contrasts['mode'] == 'fixed_alpha'].drop(columns='mode')
    profiled = contrasts.loc[contrasts['mode'] == 'profiled_alpha'].drop(columns='mode')
    compensation = fixed.merge(profiled, on=_HISTORY+['eta'], suffixes=('_fixed', '_profiled'), validate='one_to_one')
    reduction_metrics = []
    for metric in metrics:
        if metric == 'selected_alpha':
            continue
        name = f'{metric}_refit_reduction'
        compensation[name] = compensation[f'{metric}_fixed']-compensation[f'{metric}_profiled']
        reduction_metrics.append(name)
    compensation_summary = _replicate_summary(
        compensation, ['true_alpha', 'true_eta', 'eta'], reduction_metrics,
    ) if len(compensation) else pd.DataFrame()
    cv_within, cv_summary = aggregate_cv(result)
    delay_within, delay_summary = evidence_delay_tables(result)
    specificity = evidence_specificity_tables(result)
    return dict(contrasts=summaries, cv=cv_summary, cv_per_replicate=cv_within,
                evidence_delay=delay_summary, evidence_delay_per_replicate=delay_within,
                eta_endpoints=endpoint_summary, eta_endpoints_per_replicate=paired,
                refit_reduction=compensation_summary, refit_reduction_per_replicate=compensation,
                **specificity)


def plot_evidence_channels(result, *, true_eta=.5, anchor='strong_evidence', reference_type='jump'):
    """Generating surprise/exposure, with repeated candidate copies removed."""
    import matplotlib.pyplot as plt
    table = _reference(_table(result, 'aligned'), reference_type)
    table = table.loc[np.isclose(table.true_eta, true_eta) & (table.anchor == anchor)
                      & (table['mode'] == 'fixed_alpha')]
    if table.empty:
        raise ValueError('No generating evidence rows match the request')
    table = table.loc[np.isclose(table.eta, table.eta.min())]
    metrics = [('reward_rate_per_s', 'Actual releases per active second'),
               ('reward_surprise', 'Surprise conditional on an actual release'),
               ('omission_surprise', 'Omission surprise'),
               ('eligible_fraction', 'Eligible exposure fraction')]
    if any(metric not in table for metric, _ in metrics):
        raise ValueError('Reload results produced by the updated evidence tracer')
    within = table.groupby(_HISTORY+['time_sec'], dropna=False)[[m for m, _ in metrics]].mean().reset_index()
    summary = _replicate_summary(within, ['true_alpha', 'true_eta', 'time_sec'], [m for m, _ in metrics])
    alphas = np.sort(summary.true_alpha.unique())
    fig, axes = plt.subplots(len(alphas), 4, figsize=(16, 2.7*len(alphas)),
                             squeeze=False, sharex=True, sharey='col')
    for i, alpha in enumerate(alphas):
        part = summary.loc[np.isclose(summary.true_alpha, alpha)].sort_values('time_sec')
        for ax, (metric, title) in zip(axes[i], metrics):
            mean = part[f'{metric}_mean'].to_numpy(float)
            sem = part[f'{metric}_sem'].fillna(0).to_numpy(float)
            t = part.time_sec.to_numpy(float)
            ax.plot(t, mean, color='teal', marker='.' if metric == 'reward_surprise' else None)
            ax.fill_between(t, mean-sem, mean+sem, color='teal', alpha=.15, linewidth=0)
            ax.axvline(0, color='.4', ls=':', lw=1)
            ax.grid(alpha=.18)
            ax.set_ylim(bottom=0)
            if i == 0:
                ax.set_title(title, fontsize=10)
            if i == len(alphas)-1:
                ax.set_xlabel('Active seconds from evidence anchor')
        axes[i, 0].set_ylabel(f'Generating alpha={alpha:g}')
    fig.suptitle(f'Generating learner evidence: eta={true_eta:g}; reference={reference_type}', y=.995)
    return _finish(fig,
        'Mean +/- SEM across independent simulations after within-history averaging over jumps. '
        'Candidate copies removed: these are generating-learner evidence traces, not model fits.\n'
        'Reward surprise excludes non-reward steps (not filled with zeros); gaps indicate no releases. '
        'Omission surprise is not a reward-event count. Censored anchors excluded; ITI excluded.',
        bottom=.12 if len(alphas) >= 3 else .2)


def plot_surprise_trace(checkpoint, *, block=1, window=(-5., 30.)):
    """One generating history at native step resolution around one real jump.

    Actual reward timestamps and within-step pre/post associability are retained.
    Omission surprise is evaluated after eligible pre/post segments in the exact
    recurrence; it is plotted at segment completion, not moved to reward onset.
    The block argument selects the *post-jump* environment block index.
    """
    import matplotlib.pyplot as plt
    trace = checkpoint['trace']
    anchors = _reference(pd.DataFrame(checkpoint['anchors']), 'jump')
    selected = anchors.loc[(anchors.block == block) & (anchors.anchor == 'jump')]
    if len(selected) != 1:
        available = anchors.loc[anchors.anchor == 'jump', 'block'].unique().tolist()
        raise ValueError(f'Expected one physical jump for block={block}; available blocks: {available}')
    jump = selected.iloc[0]
    if not len(window) == 2 or window[0] >= window[1]:
        raise ValueError('window must have increasing lower/upper active-second bounds')
    onset = np.asarray(trace.get('onset_sec', trace.get('onset')), float)
    offset = np.asarray(trace.get('offset_sec', trace.get('offset')), float)
    dt = float(np.median(offset-onset))
    trial_index = np.asarray(trace.get('trial_index'), int)
    if trial_index.shape != onset.shape:
        starts = np.r_[True, np.diff(onset) < 0]
        trial_index = np.cumsum(starts)-1
    # Every trial is explicitly delimited in the exact trace, including compact
    # histories. Offset of the final interval is its active-trial duration.
    trial_duration = np.array([np.max(offset[trial_index == t]) for t in np.unique(trial_index)])
    trial_start = np.r_[0., np.cumsum(trial_duration)[:-1]]
    base = trial_start[trial_index]-float(jump.jump_active_sec)
    time = base+onset
    end = base+offset
    keep = ((time >= window[0]-dt) & (time <= window[1])
            & (np.arange(len(time)) < int(jump.block_stop_index)))
    has_reward = np.asarray(trace['has_reward'], bool)
    event_time = base+np.asarray(trace.get('event_time_sec', trace.get('event_time')), float)
    reward_keep = has_reward & (event_time >= window[0]) & (event_time <= window[1])
    reward_keep &= np.arange(len(time)) < int(jump.block_stop_index)
    pre = np.asarray(trace.get('associability_pre_step', trace.get('associability_pre')), float)
    before = np.asarray(trace['associability_pre_reward'], float)
    after = np.asarray(trace['associability_post_reward'], float)
    profile = pd.DataFrame(checkpoint['profiles']).iloc[0]
    alpha, eta = float(profile.true_alpha), float(profile.true_eta)
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    # Each eligible segment has one exact post-segment omission-surprise value.
    segment_time, segment_surprise = [], []
    for suffix, stop in [('pre', np.where(has_reward, event_time, end)), ('post', end)]:
        duration = np.asarray(trace[f'eligible_duration_{suffix}_reward_sec'], float)
        surprise = np.asarray(trace[f'omission_surprise_{suffix}_segment'], float)
        use = keep & (duration > 0) & np.isfinite(surprise)
        segment_time.extend(stop[use])
        segment_surprise.extend(surprise[use])
    if segment_time:
        order = np.argsort(segment_time, kind='stable')
        axes[0].step(np.asarray(segment_time)[order], np.asarray(segment_surprise)[order],
                     where='post', color='teal', lw=1.2,
                     label='Omission surprise at eligible-segment completion')
    axes[0].scatter(event_time[reward_keep], np.asarray(trace['reward_surprise'])[reward_keep],
                    color='darkorange', s=28, zorder=4, label='Actual reward surprise')
    axes[0].plot(event_time[reward_keep], np.full(reward_keep.sum(), -.035), '|',
                 color='darkorange', ms=11, clip_on=False, label='Reward release times')
    axes[0].set(ylabel='Surprise', ylim=(-.06, 1.05))
    axes[1].step(time[keep], pre[keep], where='post', color='purple', lw=1.4,
                 label='Associability before step')
    for ax, scale in [(axes[1], 1.), (axes[2], alpha)]:
        ax.vlines(event_time[reward_keep], scale*before[reward_keep], scale*after[reward_keep],
                  color='darkorange', lw=1.3, alpha=.9)
        ax.scatter(event_time[reward_keep], scale*before[reward_keep], marker='o',
                   facecolor='white', edgecolor='darkorange', s=22, zorder=5,
                   label='Immediately before reward')
        ax.scatter(event_time[reward_keep], scale*after[reward_keep], color='darkorange',
                   marker='x', s=28, zorder=5, label='Immediately after reward')
        ax.set_ylim(-.025, 1.025)
    axes[1].set_ylabel('Associability')
    axes[2].step(time[keep], alpha*pre[keep], where='post', color='navy', lw=1.4,
                 label='Effective rate before step: alpha x associability')
    axes[2].set(ylabel='Effective learning rate', xlabel='Active seconds from physical reward-location jump')
    strong = anchors.loc[(anchors.block == block) & (anchors.anchor == 'strong_evidence')]
    for ax in axes:
        ax.axvline(0., color='.25', ls='--', lw=1, label='Physical jump')
        if len(strong) and bool(strong.iloc[0].observed):
            ax.axvline(float(strong.iloc[0].anchor_active_sec)-float(jump.jump_active_sec),
                       color='crimson', ls=':', lw=1.3, label='Prespecified strong-evidence anchor')
        ax.set_xlim(*window)
        ax.grid(alpha=.16)
        ax.legend(loc='upper right', fontsize=8, framealpha=.9)
    fig.suptitle(f'Native-step generating PH trace: alpha={alpha:g}, eta={eta:g}, '
                 f'replicate={int(profile.replicate)}, reward block={block}', y=.995)
    return _finish(fig,
        'Exact replay of one unchanged simulated history; active time excludes ITI. '
        'Reward field update uses PRE-reward associability; the reward-surprise update affects subsequent evidence.\n'
        'Omission traces show exact post-eligible-segment surprise, not an instantaneous observed omission event. '
        'No repeated-jump averaging, smoothing, or CV refitting in this display.', bottom=.1)


def _finish(fig, note, *, bottom=.1):
    fig.text(.02, .015, note, fontsize=9, va='bottom', wrap=True)
    fig.tight_layout(rect=(0, bottom, 1, .95))
    return fig


def plot_evidence_delay(result, *, reference_type='jump'):
    """Conditional evidence delays and explicit censoring, history-level SEM."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    within, summary = evidence_delay_tables(result, reference_type=reference_type)
    alphas = np.sort(summary.true_alpha.unique())
    etas = np.sort(summary.true_eta.unique())
    colors = plt.get_cmap('viridis')(np.linspace(.12, .85, len(etas)))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
    styles = {'first_reward': ('--', 'o'), 'strong_evidence': ('-', 's')}
    for eta, color in zip(etas, colors):
        for anchor, (line, marker) in styles.items():
            part = summary.loc[np.isclose(summary.true_eta, eta) & (summary.anchor == anchor)].sort_values('true_alpha')
            for ax, metric in zip(axes, ['delay_active_sec', 'delay_trials']):
                ax.errorbar(part.true_alpha, part[f'{metric}_mean'],
                            yerr=part[f'{metric}_sem'].fillna(0), color=color,
                            ls=line, marker=marker, capsize=3, lw=1.5)
    for ax, ylabel in zip(axes, ['Delay (active-trial seconds)', 'Delay (active-trial equivalents)']):
        ax.set(xlabel='Generating alpha', ylabel=ylabel, xticks=alphas)
        ax.grid(alpha=.2)
    axes[0].set_title(f'First evidence after reference: {reference_type}')
    axes[1].set_title('Same delay relative to active trial duration')
    handles = [Line2D([0], [0], color=c, label=f'Generating eta={e:g}') for e, c in zip(etas, colors)]
    handles += [Line2D([0], [0], color='.25', ls=s[0], marker=s[1], label=a.replace('_', ' ')) for a, s in styles.items()]
    fig.legend(handles=handles, loc='upper center', ncol=min(5, len(handles)), frameon=False)
    censor_text = []
    for anchor in styles:
        rows = within.loc[within.anchor == anchor]
        n_observed, n_total = int(rows.n_observed.sum()), int(rows.n_jumps.sum())
        censor_text.append(f'{anchor.replace("_", " ")}: {n_total-n_observed}/{n_total} jumps censored')
    return _finish(fig,
        'Conditional on evidence observed before the next jump/session end; censored delays are not zero. '
        'Jumps averaged within each history first; lines mean +/- SEM across independent simulation replicates.\n'
        + '; '.join(censor_text)+'. ITI excluded; these are descriptive evidence anchors, not fitted change points.',
        bottom=.18)


def plot_dynamics(result, *, true_eta=.5, mode='fixed_alpha', anchor='strong_evidence',
                  reference_type='jump', candidate_etas=None):
    """Evidence-aligned causal traces; candidate differences use a shared history."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    _, summary = aggregate_aligned(result, reference_type=reference_type)
    selected = summary.loc[np.isclose(summary.true_eta, true_eta)
                           & (summary['mode'] == mode) & (summary.anchor == anchor)]
    if selected.empty:
        raise ValueError('No traces match the requested generating eta/mode/anchor')
    selected = _candidate_filter(selected, candidate_etas)
    alphas = np.sort(selected.true_alpha.unique())
    etas = np.sort(selected.eta.unique())
    colors = plt.get_cmap('plasma')(np.linspace(.08, .88, len(etas)))
    metrics = [('associability', 'Associability'), ('effective_rate', 'Effective learning rate'),
               ('value_abs_error', 'Absolute value-difference error'),
               ('probability_abs_error', 'Mean absolute transition-P error')]
    fig, axes = plt.subplots(len(alphas), 4, figsize=(16, 3.1*len(alphas)),
                             squeeze=False, sharex=True, sharey='col')
    for i, alpha in enumerate(alphas):
        for eta, color in zip(etas, colors):
            part = selected.loc[np.isclose(selected.true_alpha, alpha) & np.isclose(selected.eta, eta)].sort_values('time_sec')
            truth = np.isclose(eta, true_eta)
            color = '.08' if truth else color
            for ax, (metric, title) in zip(axes[i], metrics):
                mean = part[f'{metric}_mean'].to_numpy(float)
                sem = part[f'{metric}_sem'].fillna(0).to_numpy(float)
                t = part.time_sec.to_numpy(float)
                ax.plot(t, mean, color=color, lw=2.2 if truth else 1.5, ls='--' if truth else '-')
                ax.fill_between(t, mean-sem, mean+sem, color=color, alpha=.1, linewidth=0)
                if i == 0:
                    ax.set_title(title, fontsize=10)
        for j, ax in enumerate(axes[i]):
            ax.axvline(0, color='.5', ls=':', lw=1)
            ax.grid(alpha=.18)
            if i == len(alphas)-1:
                ax.set_xlabel('Active seconds from evidence anchor')
            if j == 0:
                ax.set_ylabel(f'Generating alpha={alpha:g}')
        axes[i, 0].set_ylim(0, 1.025)
        axes[i, 1].set_ylim(0, 1.025)
    # Setting a shared-axis lower limit inside the first row disables its
    # autoscaling for later rows. Establish the full-column range only after
    # all alpha levels have been drawn, so high-alpha errors are not clipped.
    for column, metric in ((2, 'value_abs_error'), (3, 'probability_abs_error')):
        upper = (selected[f'{metric}_mean']+selected[f'{metric}_sem'].fillna(0)).max()
        axes[0, column].set_ylim(0, max(float(upper)*1.08, 1e-15))
    handles = [Line2D([0], [0], color='.08' if np.isclose(e, true_eta) else c,
                     ls='--' if np.isclose(e, true_eta) else '-',
                     label=f'Eta={e:g}'+(' (truth)' if np.isclose(e, true_eta) else ''))
               for e, c in zip(etas, colors)]
    fig.legend(handles=handles, loc='upper center', ncol=len(handles), frameon=False)
    mode_label = 'alpha fixed to generating value' if mode == 'fixed_alpha' else 'alpha reprofiled on the entire history'
    return _finish(fig,
        f'Generating eta={true_eta:g}; {mode_label}; anchor={anchor.replace("_", " ")}; reference={reference_type}. '
        'Mean +/- SEM: jumps averaged within each simulation replicate, then independent replicates.\n'
        'Errors compare candidates with the generating PH on the same history. These are descriptive all-history traces, not CV predictions; missing/censored anchors excluded.',
        bottom=.10 if len(alphas) >= 3 else .17)


def plot_profiles(result, *, candidate_etas=None):
    """Held-out transition loss alongside descriptive alpha/map compensation."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    _, cv = aggregate_cv(result)
    cv = _candidate_filter(cv, candidate_etas)
    profiles = _candidate_filter(_table(result, 'profiles'), candidate_etas)
    profile = _replicate_summary(profiles, _CANDIDATE, ['selected_alpha'])
    contrast = _candidate_filter(_table(result, 'contrasts'), candidate_etas)
    map_summary = _replicate_summary(contrast, _CANDIDATE, ['map_js'])
    alphas, etas = np.sort(cv.true_alpha.unique()), np.sort(cv.true_eta.unique())
    colors = plt.get_cmap('viridis')(np.linspace(.1, .85, len(alphas)))
    fig, axes = plt.subplots(len(etas), 3, figsize=(13, 3.2*len(etas)),
                             squeeze=False, sharex=True, sharey='col')
    columns = [(cv, 'test_nll_minus_truth', 'Held-out NLL minus generating PH\n(nats per step)'),
               (profile, 'selected_alpha', 'Selected alpha\n(all-history finite-grid profile)'),
               (map_summary, 'map_js', 'Spatial-map JS divergence from truth\n(all-history descriptive profile)')]
    for i, true_eta in enumerate(etas):
        for alpha, color in zip(alphas, colors):
            for mode, line in [('fixed_alpha', '--'), ('profiled_alpha', '-')]:
                for ax, (table, metric, title) in zip(axes[i], columns):
                    part = table.loc[np.isclose(table.true_eta, true_eta)
                        & np.isclose(table.true_alpha, alpha) & (table['mode'] == mode)].sort_values('eta')
                    mean = part[f'{metric}_mean'].to_numpy(float)
                    sem = part[f'{metric}_sem'].fillna(0).to_numpy(float)
                    x = part.eta.to_numpy(float)
                    ax.plot(x, mean, color=color, ls=line, marker='o', ms=3, lw=1.4)
                    ax.fill_between(x, mean-sem, mean+sem, color=color, alpha=.08, linewidth=0)
                    if i == 0:
                        ax.set_title(title, fontsize=10)
        for ax in axes[i]:
            ax.axvline(true_eta, color='.4', ls=':', lw=1)
            ax.grid(alpha=.18)
            if i == len(etas)-1:
                ax.set_xlabel('Candidate eta')
        axes[i, 0].axhline(0, color='.55', lw=.8)
        axes[i, 0].set_ylabel(f'Generating eta={true_eta:g}')
        axes[i, 1].set_ylim(-.025, 1.025)
    map_upper = (map_summary['map_js_mean']+map_summary['map_js_sem'].fillna(0)).max()
    axes[0, 2].set_ylim(0, max(float(map_upper)*1.08, 1e-15))
    handles = [Line2D([0], [0], color=c, label=f'Generating alpha={a:g}') for a, c in zip(alphas, colors)]
    handles += [Line2D([0], [0], color='.25', ls=line, label=label)
                for line, label in [('--', 'Alpha fixed'), ('-', 'Alpha reprofiled')]]
    fig.legend(handles=handles, loc='upper center', ncol=len(handles), frameon=False)
    return _finish(fig,
        'Means +/- SEM across independent simulation replicates; dotted vertical lines mark generating eta. '
        'Lower held-out NLL is better; zero is the known generating model, not a fitted ceiling.\n'
        'Left: alpha chosen on training trials; fold scores weighted by held-out trial counts before combining replicates. '
        'Middle/right: separate all-history descriptive alpha profiles, not CV estimates.',
        bottom=.10 if len(etas) >= 3 else .18)
