"""Assemble a participant report from validated, reusable scientific artifacts.

The report changes presentation only. Model fitting and raw-data exports are
orchestrated by report_pipeline; their immutable artifacts are inputs here.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import math
import numpy as np
import pandas as pd

if __package__:
    from .standard_report_data import prepare_standard_report_data
    from .standard_report_behavior import build_behavior_panels
    from .standard_report_performance import build_performance_panels
else:
    from standard_report_data import prepare_standard_report_data
    from standard_report_behavior import build_behavior_panels
    from standard_report_performance import build_performance_panels


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(plain(value), indent=2, allow_nan=False) + '\n', encoding='utf-8')


def require_page(pages, prefix):
    matches = [deepcopy(page) for page in pages if str(page.get('title', '')).startswith(prefix)]
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one {prefix!r} page, found {len(matches)}')
    return matches[0]


def compose_content(base, data, behavior, ccg_figure, performance=None):
    """Preserve opening QC design, then enforce the requested section order."""
    result = deepcopy(base)
    old_pages = base['pages']
    clocks = require_page(old_pages, 'Clocks and recording quality')
    native = data.get('native_pages')
    if not native:
        native = [data.get('native_page') or require_page(old_pages, 'Illustrative native gaze')]
    native = deepcopy(native)
    heatmaps = data.get('gaze_heatmap_pages')
    if heatmaps is None:
        heatmaps = [data['gaze_heatmap_page']] if data.get('gaze_heatmap_page') else []
    heatmaps = deepcopy(heatmaps)
    tracking_time = [deepcopy(behavior['tracking_time_page'])] if behavior.get('tracking_time_page') else []
    selection_trends = [deepcopy(behavior['selection_trends_page'])] if behavior.get('selection_trends_page') else []
    methods = require_page(old_pages, 'Methods and reproducibility')
    fit_pages = deepcopy(data['fit_pages'])
    if not 1 <= len(fit_pages) <= 2:
        raise ValueError('SM3 summary must occupy one or two explicit pages')
    state_pages = deepcopy(data.get('state_pages', []))
    if not state_pages:
        raise ValueError('Held-out SM3 time allocation and switching pages are required')
    calibration = deepcopy(data.get('calibration_pages', []))
    if not calibration:
        raise ValueError('Calibration coverage/validation page is required')
    ccg = dict(title='SM3-based CCG across target visibility', figure=ccg_figure,
        figure_height=350,
        caption='Held-out filtered strict-MAP target states; non-tracking, ties and missing states excluded. Positive lag means gaze follows the inferred tracked target.',
        paragraphs=[
          'Gaze is filtered at 2 Hz. Curves retain the established actual-frame-to-target-step mapping, minimum 0.1-s run/chunk rules, no bridging, and equal-trial aggregation. Bands are pointwise 95% whole-trial bootstrap intervals.',
          'These are descriptive state-conditioned associations. The same gaze contributes to state inference and zero-phase model preparation has lookahead. Held-out parameters do not make the labels independent tracking validation or establish physiological latency.'])
    folds = data.get('metrics', {}).get('fit', {}).get('config', {}).get('n_folds')
    cv_design = f'{folds}-fold whole-trial CV' if folds is not None else 'Whole-trial CV'
    replacements = {
      'SM3': f'Existing distance-gated three-state model; {cv_design}; separate final all-eligible-trial fit for parameter estimates; fixed initial-left/right target identities. State and CCG summaries retain held-out filtered CV predictions.',
      'State-conditioned CCG': 'Held-out filtered strict-MAP L/R runs; N/ties/missing excluded; no bridging; 0.1-s minimum; 2-Hz gaze; step timebase; equal-trial aggregation.',
      'Vector CCG': 'Existing plotCCG2/ccg, conditioned on held-out filtered SM3 L/R MAP states. N, ties and missing states excluded; no geometric closer-target proxy is used for the main CCG.',
      'Controls': 'No-background reference kept separate. Smoothed-state CCG sensitivity and per-lag trial support retained in the report artifacts.',
      'Uncertainty': '1,000 whole-trial bootstrap resamples within condition (seed 20261124); pointwise 95% bands require at least two supported trials. Fitted states/parameters are fixed; no population or new-session inference.',
      'Timing limits': 'The CCG uses a step-based lag grid after saved frame mapping. Display jitter and zero-phase filtering limit timing interpretation; peaks are descriptive.'}
    methods['table'] = [
        [row[0], replacements.get(row[0], row[1])] if len(row) == 2 else row
        for row in methods.get('table', [])]
    if any(row[0] == 'SM3' for row in methods['table']):
        index = next(i for i, row in enumerate(methods['table']) if row[0] == 'SM3')
        methods['table'].insert(index+1, ['State summaries', 'Actual elapsed-time occupancy and authentic pairwise transition posteriors; observed adjacent steps only; missing time separate; no transitions across trial or recording boundaries.'])
    # Keep the existing methods layout. Detailed definitions remain in the
    # respective model/selection/bias pages and machine-readable manifests.
    methods['paragraphs'] = [
        'Raw recordings and frozen scientific results remain unchanged. Per-trial calibration, reward location, clocks and source identities are retained. Trial sequences remain independent across trials and recording boundaries.',
        'The report manifest records final artifact hashes. Generation provenance records code and scientific inputs; tables retain original and analysis trial identities. Detailed selection exclusions and detector settings accompany their respective pages and exported tables.']
    if behavior.get('methods_notes'):
        methods['paragraphs'].append(' '.join(behavior['methods_notes']))
    performance_pages = deepcopy(performance['pages']) if performance else []
    result['pages'] = [clocks, *performance_pages, *fit_pages, *state_pages, ccg, *native,
                       deepcopy(behavior['selection_page']), *deepcopy(behavior.get('direction_pages', [])),
                       *tracking_time, *selection_trends, *heatmaps, deepcopy(behavior['bias_page']),
                       *calibration, methods]
    return result


def validate_figures(content, output):
    names = []
    overview = content.get('overview_figure', 'qc_overview.png')
    if overview:
        names.append(overview)
    names += [page['figure'] for page in content['pages'] if page.get('figure')]
    for name in names:
        path = (output / name).resolve()
        if not path.is_relative_to(output.resolve()) or not path.is_file():
            raise ValueError(f'Report figure must be a materialized artifact under the output directory: {name}')


def materialize_ccg(bundle, output):
    """Re-label validated cached curves without refitting or redrawing samples."""
    if __package__:
        from .build_human_sm3_plots import plot_ccg
    else:
        from build_human_sm3_plots import plot_ccg
    sm3 = bundle['sm3']
    figures = Path(sm3['figures_dir'])
    bootstrap_path = figures/'sm3_ccg_bootstrap.csv'
    summary_path = figures/'sm3_plot_summary.json'
    groups_path = Path(sm3['ccg_dir'])/'condition_groups.csv'
    bootstrap = pd.read_csv(bootstrap_path, float_precision='round_trip')
    groups = pd.read_csv(groups_path, float_precision='round_trip')
    summary = json.loads(summary_path.read_text())
    records = bundle['sessions']
    days = sorted({str(r.get('recording_date') or r.get('recording_time') or r['session_id'])[:10] for r in records})
    date_label = days[0] if len(days)==1 else ' + '.join(days)
    label = f"{bundle['participant']} | {date_label} session ({len(records)} contributing recording{'s' if len(records)!=1 else ''})"
    destination = output/'figures'
    destination.mkdir(exist_ok=True)
    plot_ccg(bootstrap, groups, summary['curveChecks'], destination, label)
    return 'figures/sm3_ccg_filtered.png', [bootstrap_path, summary_path, groups_path]


def build_report(bundle, output, pdf_python=None, render=True):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    participant = str(bundle['participant'])
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', participant):
        raise ValueError('Participant ID must be a short path-safe label')
    data = prepare_standard_report_data(bundle, output)
    behavior = build_behavior_panels(bundle, output)
    performance = build_performance_panels(bundle, output)
    primary, ccg_inputs = materialize_ccg(bundle, output)
    content = compose_content(data['base_content'], data, behavior, primary, performance)
    validate_figures(content, output)
    content_path = output / 'report_content.json'
    write_json(content_path, content)
    write_json(output / 'report_bundle.json', bundle)
    metrics = dict(schema='cops-standard-human-report-metrics-v1', participant=participant,
                   page_titles=[content['title']] + [page['title'] for page in content['pages']],
                   page_count_planned=1+len(content['pages']),
                   quality_and_model=data.get('metrics', {}), behavior=behavior.get('metrics', {}),
                   performance=performance['metrics'])
    write_json(output / 'report_metrics.json', metrics)
    pdf_path = output / f'{participant}_report.pdf'
    renderer = Path(__file__).with_name('render_human_qc_pdf.py')
    if render:
        interpreter = str(pdf_python or bundle.get('pdf_python') or sys.executable)
        subprocess.run([interpreter, str(renderer), str(content_path), '--output', str(pdf_path)], check=True)
    source_files = [Path(__file__), renderer, Path(__file__).with_name('standard_report_data.py'),
                    Path(__file__).with_name('standard_report_native_gaze.py'),
                    Path(__file__).with_name('standard_report_gaze_heatmap.py'),
                    Path(__file__).with_name('standard_report_behavior.py'),
                    Path(__file__).with_name('standard_report_directions.py'),
                    Path(__file__).with_name('standard_report_selection_trends.py'),
                    Path(__file__).with_name('standard_report_tracking_time.py'),
                    Path(__file__).with_name('build_human_sm3_plots.py'),
                    Path(__file__).with_name('standard_report_states.py'),
                    Path(__file__).with_name('standard_report_performance.py')]
    generation = dict(schema='cops-standard-human-report-generation-v1', participant=participant,
        analysis_date=bundle.get('analysis_date'), python=sys.version,
        sources=[dict(path=str(p.resolve()), sha256=sha256(p)) for p in source_files],
        bundle_sha256=sha256(output/'report_bundle.json'),
        reused_sm3_dir=str(bundle['sm3']['fit_dir']),
        scientific_stage_reuse=bundle.get('cache_decisions') or [
            {key: step.get(key) for key in ('stage','action','directory')}
            for step in bundle.get('steps', [])],
        rendered=bool(render), planned_page_count=metrics['page_count_planned'])
    inputs = []
    for item in list(data.get('source_files', [])) + list(behavior.get('source_files', [])) + performance['source_files'] + ccg_inputs:
        path = Path(item['path'] if isinstance(item, dict) else item).resolve()
        if path.is_file():
            inputs.append(dict(path=str(path), sha256=sha256(path), bytes=path.stat().st_size))
    generation['inputs'] = list({row['path']: row for row in inputs}.values())
    write_json(output/'generation_provenance.json', generation)
    files = [dict(path=str(p.relative_to(output)), bytes=p.stat().st_size, sha256=sha256(p))
             for p in sorted(output.rglob('*')) if p.is_file() and p.name!='report_manifest.json']
    write_json(output/'report_manifest.json', dict(schema='cops-standard-human-report-artifacts-v1', files=files))
    return pdf_path if render else content_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pdf-python')
    parser.add_argument('--skip-pdf', action='store_true')
    args = parser.parse_args(argv)
    bundle = json.loads(args.bundle.read_text(encoding='utf-8-sig'))
    print(build_report(bundle, args.output, args.pdf_python, not args.skip_pdf))


if __name__ == '__main__':
    main()
