"""Descriptive points by condition and visibility-adjusted trial trends.

Uses verified frozen QC tables only; no raw-data export or state/model refit.
The NumPy HAC calculation is checked against a fixed reference in tests.
"""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

SEED = 20261124
N_BOOTSTRAP = 1000


def format_p(value):
    """Avoid printing a small, nonzero p-value as zero."""
    if value is None or not np.isfinite(value):
        return 'Unavailable'
    return '<0.001' if value < .001 else f'{value:.2f}'


def _plain(value):
    if isinstance(value, dict):
        return {str(k):_plain(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _bool(values):
    return values.astype(str).str.lower().isin(['true', '1', '1.0'])


def _label(background, targets, visibility):
    if background == -1:
        return f'No background; {int(targets)} target' + ('s' if targets != 1 else '')
    return f'Background {background:g}; {int(targets)} targets; visibility {visibility:g}'


def load_performance_trials(bundle):
    """Keep original main-attempt positions, including gaps from excluded trials."""
    tables, sources = [], []
    for index, session in enumerate(bundle['sessions'], 1):
        directory = Path(session['qc_dir'])
        path = directory / 'trials.csv'
        metadata = directory / 'session_qc.json'
        qc = json.loads(metadata.read_text())
        if qc['rawSourceSha256'] != session['raw_sha256']:
            raise ValueError('Performance QC/source hash mismatch')
        q = pd.read_csv(path, float_precision='round_trip').sort_values('trialIndex')
        if q.trialIndex.duplicated().any():
            raise ValueError('Duplicate source trial IDs in performance data')
        q = q[q.runPhase.eq('main')].copy()
        q['mainTrialNumber'] = np.arange(1, len(q) + 1)
        q['trial10'] = (q.mainTrialNumber - q.mainTrialNumber.mean()) / 10
        q['recordingIndex'] = index
        q['recordingId'] = session['session_id']
        q['originalTrialIndex'] = q.trialIndex
        q['eligible'] = _bool(q.completed) & _bool(q.scored)
        tables.append(q)
        sources.extend(dict(path=str(p), sha256=_sha(p)) for p in (path, metadata))
    trials = pd.concat(tables, ignore_index=True)
    if trials.duplicated(['recordingIndex', 'originalTrialIndex']).any():
        raise ValueError('Duplicate recording/trial performance keys')
    return trials, sources


def points_by_condition(trials):
    """Equal-trial means, with deterministic whole-trial percentile intervals."""
    eligible = trials[trials.eligible & np.isfinite(trials.pointsEarned)]
    rng = np.random.default_rng(SEED)
    rows = []
    for (background, targets, visibility, coherence), g in eligible.groupby(
            ['background', 'targetNum', 'visibility', 'coherence'], sort=True):
        values = g.pointsEarned.to_numpy(float)
        lo = hi = None
        if len(values) >= 2:
            means = values[rng.integers(len(values), size=(N_BOOTSTRAP, len(values)))].mean(axis=1)
            lo, hi = map(float, np.quantile(means, [.025, .975]))
        rows.append(dict(background=float(background), targetNum=int(targets),
            visibility=float(visibility), coherence=float(coherence),
            condition=_label(background, targets, visibility), nTrials=len(values),
            nRecordings=g.recordingIndex.nunique(), meanPoints=float(values.mean()),
            sdPoints=float(values.std(ddof=1)) if len(values) > 1 else None,
            ciLow=lo, ciHigh=hi))
    if eligible.coherence.nunique()>1:
        for row in rows:
            row['condition'] += f"; motion coherence {row['coherence']:g}"
    return pd.DataFrame(rows).sort_values(['background', 'targetNum', 'visibility'],
        key=lambda v: v.eq(-1).astype(int) if v.name == 'background' else v).reset_index(drop=True)


def estimate_trend(trials, outcome, lag=3, *, include_no_background=False):
    """OLS with recording/block/condition intercepts and within-recording HAC."""
    selected = trials.eligible & trials.targetNum.eq(2) & np.isfinite(trials[outcome]) & np.isfinite(trials.trial10)
    if not include_no_background:
        selected &= trials.background.ne(-1)
    g = trials.loc[selected].copy()
    g = g.sort_values(['recordingIndex', 'mainTrialNumber'])
    fields = ['recordingIndex', 'jointBlock', 'background', 'visibility', 'coherence']
    levels = g[fields].astype(str).agg('|'.join, axis=1)
    dummy = pd.get_dummies(levels, drop_first=True, dtype=float).to_numpy()
    x = np.column_stack([np.ones(len(g)), g.trial10.to_numpy(), dummy])
    n, k = x.shape
    if n <= k + 1 or np.linalg.matrix_rank(x) < k:
        return dict(available=False, reason='Insufficient within-condition trial-number support', nTrials=n), None
    y = g[outcome].to_numpy(float)
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    residual = y - x @ beta
    score = x * residual[:, None]
    meat = np.zeros((k, k))
    for recording in g.recordingIndex.unique():
        s = score[g.recordingIndex.to_numpy() == recording]
        meat += s.T @ s
        for j in range(1, min(lag, len(s)-1) + 1):
            cross = s[j:].T @ s[:-j]
            meat += (1-j/(lag+1)) * (cross + cross.T)
    bread = np.linalg.inv(x.T @ x)
    covariance = bread @ meat @ bread * n/(n-k)
    se = float(np.sqrt(max(0, covariance[1, 1])))
    critical = student_t.ppf(.975, n-k)
    slope = float(beta[1])
    result = dict(available=True, outcome=outcome, nTrials=n,
        nRecordings=g.recordingIndex.nunique(), nIntercepts=k-1, degreesOfFreedom=n-k,
        changePer10Trials=slope, standardError=se,
        ciLow=float(slope-critical*se), ciHigh=float(slope+critical*se),
        pValue=float(2*student_t.sf(abs(slope/se), n-k)) if se > 0 else None,
        hacLags=lag, mean=float(y.mean()))
    return result, dict(trials=g, x=x, beta=beta, covariance=covariance, residual=residual)


def adjusted_trend_line(result, model):
    """Vary trial number at the condition mix of the analyzed trials."""
    g = model['trials']
    center = float(np.mean(g.mainTrialNumber - 10 * g.trial10))
    trial_number = np.linspace(g.mainTrialNumber.min(), g.mainTrialNumber.max(), 150)
    design = np.tile(model['x'].mean(axis=0), (len(trial_number), 1))
    design[:, 1] = (trial_number - center) / 10
    prediction = design @ model['beta']
    se = np.sqrt(np.maximum(0, np.einsum('ij,jk,ik->i', design, model['covariance'], design)))
    half_width = student_t.ppf(.975, result['degreesOfFreedom']) * se
    return trial_number, prediction, prediction - half_width, prediction + half_width


def _style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=.15)
    ax.set_axisbelow(True)


def _condition_figure(summary, path):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), sharey=True, gridspec_kw={'width_ratios':[2.1,1]})
    for ax, control in zip(axes, [False, True]):
        table = summary[summary.background.eq(-1) == control]
        for j, (_, row) in enumerate(table.iterrows()):
            color = '#9a6a40' if control else '#177c82'
            ax.scatter(j, row.meanPoints, color=color, s=32, zorder=3)
            if pd.notna(row.ciLow):
                ax.plot([j,j], [row.ciLow,row.ciHigh], color=color, lw=1.7)
                ax.plot([j-.08,j+.08], [row.ciLow,row.ciLow], color=color, lw=1)
                ax.plot([j-.08,j+.08], [row.ciHigh,row.ciHigh], color=color, lw=1)
        labels = [f'{int(r.targetNum)} target' + ('s' if r.targetNum != 1 else '') if control
                  else f'{r.visibility:g}' for _,r in table.iterrows()]
        ax.set_xticks(range(len(table)), labels)
        ax.set_title('No-background controls' if control else 'Targets in background noise', fontsize=11)
        ax.set_xlabel('Target count' if control else 'Target visibility')
        ax.set_ylabel('Mean points per trial' if not control else '')
        ax.set_xlim(-.5, max(.5,len(table)-.5))
        _style(ax)
    fig.tight_layout(w_pad=2)
    fig.savefig(path, dpi=190)
    plt.close(fig)


def _trend_figure(fits, path):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    for ax, (result, model), title, ylabel, color in zip(axes, fits,
        ['Tracking accuracy', 'Points per trial'],
        ['Median nearest-target error (deg)', 'Points earned'], ['#276fbf','#b35b35']):
        ax.set_title(title, fontsize=11)
        if model is None:
            ax.text(.5,.5,result['reason'],ha='center',va='center',wrap=True,transform=ax.transAxes)
            ax.axis('off')
            continue
        g = model['trials']; slope = model['beta'][1]
        baseline = float(np.mean(model['x'] @ model['beta'] - slope*g.trial10))
        adjusted = model['residual'] + baseline + slope*g.trial10
        for index, recording in enumerate(g.recordingIndex.unique()):
            take = g.recordingIndex.eq(recording)
            ax.scatter(g.loc[take,'mainTrialNumber'], adjusted[take], s=16, alpha=.6,
                color=color, marker=['o','s','^','D'][index%4], label=f'R{recording}')
        xx, prediction, lower, upper = adjusted_trend_line(result, model)
        ax.plot(xx,prediction,color=color,lw=1.8)
        ax.fill_between(xx,lower,upper,color=color,alpha=.15,lw=0)
        ax.set_xlabel('Main-trial number within recording'); ax.set_ylabel(ylabel)
        if g.recordingIndex.nunique()>1:
            ax.legend(frameon=False,fontsize=7)
        _style(ax)
    fig.tight_layout(w_pad=2)
    fig.savefig(path,dpi=190)
    plt.close(fig)


def build_performance_panels(bundle, output):
    output = Path(output)
    directory = output/'_performance'; directory.mkdir(parents=True,exist_ok=True)
    trials, sources = load_performance_trials(bundle)
    trials.to_csv(directory/'trial_metrics.csv',index=False,float_format='%.17g')
    summary = points_by_condition(trials)
    summary.to_csv(directory/'points_by_condition.csv',index=False,float_format='%.17g')
    _condition_figure(summary,directory/'points_by_condition.png')
    fits = [estimate_trend(trials,outcome) for outcome in ['medianNearestTargetDistanceDeg','pointsEarned']]
    _trend_figure(fits,directory/'trial_trends.png')
    trends = [result for result,_ in fits]
    sensitivity = [estimate_trend(trials,outcome,lag)[0]
        for outcome in ['medianNearestTargetDistanceDeg','pointsEarned'] for lag in [1,5,8]]
    pd.DataFrame(trends).to_csv(directory/'trial_trends.csv',index=False,float_format='%.17g')
    pd.DataFrame(sensitivity).to_csv(directory/'trial_trend_sensitivity.csv',index=False,float_format='%.17g')
    def interval(row):
        return f"[{row.ciLow:.2f}, {row.ciHigh:.2f}]" if pd.notna(row.ciLow) else 'Unavailable'
    points_table = [['Condition','Trials','Mean points','95% CI']] + [
        [row.condition,str(row.nTrials),f'{row.meanPoints:.2f}',interval(row)] for _,row in summary.iterrows()]
    primary_n = int((trials.eligible & trials.targetNum.eq(2) & trials.background.ne(-1)).sum())
    trend_table = [['Outcome','N','Change / 10 trials','95% CI','p']]
    for row,label in zip(trends,['Median error (deg)','Points per trial']):
        trend_table.append([label,str(row['nTrials']),f"{row['changePer10Trials']:+.3f}",f"[{row['ciLow']:+.3f}, {row['ciHigh']:+.3f}]",format_p(row['pValue'])]
            if row['available'] else [label,str(row['nTrials']),'Unavailable',row['reason'],'-'])
    available = [r for r in trends if r['available']]
    no_clear_improvement = len(available)==2 and all(r['ciLow']<=0<=r['ciHigh'] for r in available)
    interpretation = ('Neither outcome shows a clear linear trend after accounting for condition. A modest change remains compatible with the uncertainty intervals.'
        if no_clear_improvement else 'Negative tracking-error slopes indicate improved accuracy; positive points slopes indicate greater reward collection. Interpret estimates with their uncertainty intervals.')
    pages = [dict(title='Points earned by condition',figure='_performance/points_by_condition.png',figure_height=220,
        caption='Raw equal-trial means and 95% whole-trial bootstrap intervals (1,000 resamples). No-background controls are separate from the visibility manipulation.',
        paragraphs=[f"{int(trials.eligible.sum())} completed and scored main trials contribute; practice, pre trials and aborted/unscored attempts are excluded. Points use the saved fractional pointsEarned, rather than the number of reward events. Conditions retain background, target count, target visibility and saved motion coherence."],
        table=points_table,column_widths=[225,45,90,127]),
        dict(title='Visibility-adjusted trial-number trends',figure='_performance/trial_trends.png',figure_height=220,
        caption=f"{primary_n} completed/scored two-target main trials with background noise. Accuracy uses {trends[0]['nTrials']} trials with finite error; points use {trends[1]['nTrials']} trials with finite recorded points. Dots remove fitted recording/block/condition offsets; lines are linear trends with 95% confidence intervals.",
        paragraphs=[interpretation,
          'Accuracy is the median distance from valid native binocular gaze to the nearest target, using the actual logged display steps. Lower error means greater accuracy; this metric is independent of SM3 state labels.',
          'Trial number retains positions of intervening control trials and resets at recording boundaries. The model adjusts categorically for visibility, background, motion coherence and recording-specific reward blocks. HAC standard errors use three adjacent analyzed-trial lags within each recording, with a finite-sample correction and t reference distribution. No autocovariance crosses recording boundaries.',
          'These are exploratory within-participant descriptions. Condition means are not visibility-adjusted; trend estimates are adjusted. Intervals do not establish a population effect or absence of learning.'],
        table=trend_table,column_widths=[120,32,112,168,55])]
    metrics = dict(schema='cops-human-performance-v1',nCompletedMainTrials=int(trials.eligible.sum()),
        nNoisyTwoTargetTrials=primary_n,pointsByCondition=summary.where(pd.notna(summary),None).to_dict('records'),
        trialTrends=trends,sensitivity=sensitivity,bootstrapResamples=N_BOOTSTRAP,bootstrapSeed=SEED,
        interpretation=interpretation,sourceFiles=sources)
    metrics = _plain(metrics)
    (directory/'performance_metrics.json').write_text(json.dumps(metrics,indent=2,allow_nan=False)+'\n')
    return dict(pages=pages,metrics=metrics,source_files=sources)
