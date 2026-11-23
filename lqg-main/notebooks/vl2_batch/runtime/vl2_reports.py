"""Partial-safe empirical VL2 reports from selected out-of-fold predictions."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import time

os.environ.setdefault('MPLBACKEND','Agg')
PACKAGE=Path(__file__).resolve().parent


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def _publish_snapshot(staging,run,snapshot_id):
    """Publish only a complete fresh report; preserve all previous report files."""
    output=run/'reports'
    previous=None
    if output.exists():
        if not output.is_dir() or output.is_symlink():
            raise ValueError('Existing reports target is not an ordinary directory')
        snapshots=run/'report_snapshots'
        snapshots.mkdir(exist_ok=True)
        previous=snapshots/('before_'+snapshot_id)
        output.rename(previous)
    try:
        staging.rename(output)
    except OSError:
        if previous is not None and not output.exists():
            previous.rename(output)
        raise
    return None if previous is None else str(previous.relative_to(run))


def _common_predictions(predictions,models):
    """Use exact shared observation IDs, never unmatched aggregate scores."""
    required={'global_row_id','model','fold'}
    if required-set(predictions):
        raise ValueError('Prediction reconstruction must retain shared observation IDs')
    expected=set(map(str,models))
    if set(predictions.model.astype(str))-expected:
        raise ValueError('Prediction archive contains an unexpected model family')
    if predictions.duplicated(['global_row_id','fold','model']).any():
        raise ValueError('Duplicate model predictions for the same shared observation')
    # A physical observation belongs to exactly one held-out fold. Keeping
    # fold in the key must not accidentally hide overlapping score folds.
    if predictions.groupby('global_row_id',observed=True)['fold'].nunique().gt(1).any():
        raise ValueError('A shared observation appears in multiple held-out folds')
    counts=predictions.groupby('global_row_id',observed=True)['model'].nunique()
    common=counts.index[counts==len(expected)]
    if not len(common):
        return predictions.iloc[:0].copy()
    if len(common)==len(counts):
        return predictions
    # No full many-to-one join: that briefly duplicates all observation and
    # probability columns on the largest fully completed report.
    return predictions.loc[predictions.global_row_id.isin(common)]


def _tables(value,prefix,folder):
    import pandas as pd
    if isinstance(value,pd.DataFrame):
        value.to_csv(folder/(prefix+'.csv'),index=False)
    elif isinstance(value,dict):
        for key,child in value.items(): _tables(child,prefix+'_'+str(key),folder)
    elif isinstance(value,(tuple,list)):
        for index,child in enumerate(value): _tables(child,prefix+'_'+str(index),folder)


def _collect_snapshot(run,design,output,snapshot_id):
    sys.path.insert(0,str(PACKAGE/'src'))
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import vlfitting as core
    import vlfitting_plot as plots
    from vl2_inputs import load_bundle
    from vl2_worker import load_prediction_table,clean_json,resource_sample
    from vl2_cluster import result_path,atomic_json,status

    records=[]
    record_files=[]
    for task in design['tasks']:
        if task['role'] not in ('fit','fixed','score'): continue
        path=result_path(run,task)
        if path.exists():
            try:
                # Result writers publish atomically. Hash exactly the bytes
                # represented in this snapshot, even during a partial run.
                payload=path.read_bytes()
                record_files.append(dict(task_id=task['id'],path=str(path.relative_to(run)),
                                         sha256=hashlib.sha256(payload).hexdigest()))
                records.append(dict(task=task,result=json.loads(payload)))
            except (ValueError,OSError) as error:
                records.append(dict(task=task,result={'status':'unreadable','error':str(error)}))
    atomic_json(output/'design.json',design)
    atomic_json(output/'resources.json',_read(run/'resources.json'))
    atomic_json(output/'raw_fit_results.json',clean_json(records))
    coverage=[]
    figures=[]
    scores=[]
    comparisons=[]
    reconstructions=[]
    resource_samples=[]
    coverage_parts=[]
    sg_detector_rows=[]
    started=time.perf_counter()
    def sample(phase,**metadata):
        resource_samples.append(dict(phase=phase,seconds=time.perf_counter()-started,
                                     **resource_sample(gpu=False),**metadata))
    sample('report_start')
    for animal in design['animals']:
        selected=[]
        bundle=load_bundle(design['bundle']['path'],session_ids=[s['session_id'] for s in
            _read(Path(design['bundle']['path'])/'bundle.json')['sessions'] if s['animal']==animal],
            load_histories=False,load_sessions=False)
        history_coverage=bundle['prepared'].get('history_coverage')
        if history_coverage is not None:
            coverage_parts.append(history_coverage)
        identity_categories={name:pd.unique(bundle['prepared']['frame'][name])
                             for name in ('animal','dataset','session_id','date')
                             if name in bundle['prepared']['frame']}
        parameters=[]
        for item in records:
            task,result=item['task'],item['result']
            if task.get('animal')!=animal or task['role'] not in ('fixed','score'): continue
            if result.get('status')!='completed': continue
            path=run/result.get('prediction_archive','')
            if not path.is_file(): continue
            table=load_prediction_table(path,bundle)
            # Joint predictions are exactly derivable from the two retained
            # tensors. The generic plot API explicitly supports omitting all
            # nine derived columns; avoid retaining another ~300 MB here.
            table.drop(columns=[name for name in table if name.startswith('predicted_xi_')],inplace=True)
            for name,categories in identity_categories.items():
                table[name]=pd.Categorical(table[name],categories=categories)
            table['model']=pd.Categorical(table.model,categories=design['study']['models'])
            with np.load(path,allow_pickle=False) as archive:
                row_ids=archive['global_row_id']
            if len(row_ids)!=len(table):
                raise ValueError('Prediction reconstruction changed observation row count')
            table['global_row_id']=row_ids
            if (not table.model.astype(str).eq(str(task['model'])).all()
                    or not table.fold.eq(int(task['fold'])).all()):
                raise ValueError('Prediction archive model/fold metadata differs from its selected task')
            reconstructions.append(dict(animal=animal,model=task['model'],fold=int(task['fold']),
                prediction_archive=str(path.relative_to(run)),sha256=_sha256(path),n_rows=len(table),
                metadata_sha256=_sha256(path.with_suffix('.json'))))
            selected.append(table)
            parameters.append(dict(animal=animal,model=task['model'],fold=task['fold'],
                **result.get('parameters',{}),**dict(zip(core.READOUT_NAMES,result['theta'])),
                training_nll=result.get('training_nll'),penalized_objective=result.get('training_objective'),
                optimizer_success=result.get('optimizer_success'),
                learner_optimizer_success=result.get('learner_optimizer_success'),
                readout_projected_gradient_max=result.get('readout_projected_gradient_max'),
                review_flags=';'.join(result.get('review_flags',[]))))
            if task['model'] == 'surprise_gated_rw':
                for index in result.get('snapshot_indexes', []):
                    detector = index.get('detector_diagnostics', {})
                    entry = dict(animal=animal, model=task['model'], fold=task['fold'],
                        session_id=index.get('session_id'),
                        persistence_sec=index.get('persistence_sec', result.get('config', {}).get('sg_persistence_sec', 10.)),
                        gain_base=result.get('parameters', {}).get('gain_base'),
                        gain_high=result.get('parameters', {}).get('gain_high'),
                        resume_supported=index.get('resume_supported'),
                        parity=index.get('validation', {}).get('fitted_engine_parity'))
                    for quantity, summary in detector.items():
                        entry.update({quantity+'_'+stat: value for stat, value in summary.items()})
                    sg_detector_rows.append(entry)
        if not selected:
            comparisons.append(dict(animal=animal,n_common_observations=0,models_available=[],
                models_required=list(design['study']['models']),n_common_folds=0))
            continue
        predictions=pd.concat(selected,ignore_index=True)
        del selected,table,row_ids,bundle
        gc.collect()
        sample('prediction_reconstruction',animal=animal,n_prediction_rows=len(predictions),
               dataframe_shallow_bytes=int(predictions.memory_usage(index=True,deep=False).sum()))
        # Partial reports compare ONLY common held-out rows across all configured models.
        for model,current in predictions.groupby('model',observed=True):
            coverage.append(dict(animal=animal,model=str(model),n_intervals=len(current),
                n_sessions=current.session_id.nunique(),folds=sorted(current.fold.unique().tolist())))
        available=sorted(predictions.model.astype(str).unique().tolist())
        predictions=_common_predictions(predictions,design['study']['models'])
        gc.collect()
        sample('common_intersection',animal=animal,n_prediction_rows=len(predictions))
        comparisons.append(dict(animal=animal,n_common_observations=int(predictions.global_row_id.nunique()),
            models_available=available,models_required=list(design['study']['models']),
            n_common_folds=int(predictions.fold.nunique())))
        if predictions.empty: continue
        # Partial parameter figures must refer to the same completed fold/model
        # combinations as the common scored rows, not additional unfinished folds.
        parameter_frame=pd.DataFrame(parameters)
        parameter_frame=parameter_frame.merge(predictions[['model','fold']].drop_duplicates(),
            on=['model','fold'],how='inner',validate='one_to_one')
        fit=dict(schema=core.SCHEMA,config={**design['study'],'evaluation':'cross_validated',
            'readout_parameter_names':list(core.READOUT_NAMES),'value_scale':'physical_density_fixed',
            'state_order':['L','R','N']},animal=animal,
            predictions=predictions,fold_parameters=parameter_frame)
        folder=output/animal
        folder.mkdir(exist_ok=True)
        entropy=plots.cross_entropy_table(fit)
        entropy.to_csv(folder/'cross_entropy.csv',index=False)
        r2,trial_counts=plots.trial_count_r2_table(fit)
        r2.to_csv(folder/'trial_r2.csv',index=False)
        trial_counts.to_csv(folder/'trial_counts.csv',index=False)
        fit['fold_parameters'].to_csv(folder/'fold_parameters.csv',index=False)
        # This compact identity table is sufficient to audit intersection
        # membership without duplicating the large shared observation table.
        predictions[['global_row_id','fold']].drop_duplicates().to_csv(folder/'common_observation_ids.csv',index=False)
        scores.extend(entropy.to_dict('records'))
        for name,function in (
            ('fit',plots.plot_fit),('interval_r2',plots.plot_interval_r2),
            ('parameters',plots.plot_parameters),('calibration',plots.plot_calibration),
            ('bout_hazard',plots.plot_bout_hazard),('reward_closer',plots.plot_reward_closer),
            ('value_direction',plots.plot_value_direction),('value_gaze',plots.plot_value_gaze)):
            result=function(fit)
            figure=result[0]
            figure.savefig(folder/(name+'.png'),dpi=150)
            plt.close(figure)
            _tables(result[-1],name,folder)
            figures.append(animal+'/'+name+'.png')
            sample('plot_'+name,animal=animal)
        del predictions,fit,result,figure
        gc.collect()
    sample('diagnostics_complete')
    if sg_detector_rows:
        pd.DataFrame(sg_detector_rows).to_csv(output/'sg_detector_diagnostics.csv', index=False)
    atomic_json(output/'report_resource_profile.json',clean_json(dict(
        schema='empirical-vl2-report-resource-profile-v1',role='report',samples=resource_samples,
        scope='Host process and available enclosing Slurm job cgroup; no GPU is required for report reconstruction.',
        limits='Phase samples include process/cgroup high-water marks when supported. Final allocation still requires Biowulf whole-job jobhist/jobdata validation; mock fixture timings are not an empirical RAM calibration.',
        archive_phase='Compression occurs after this snapshot; final collection return records a final whole-process resource sample.')))
    pd.DataFrame(coverage,columns=['animal','model','n_intervals','n_sessions','folds']).to_csv(output/'prediction_coverage.csv',index=False)
    atomic_json(output/'reconstruction.json',clean_json(dict(schema='empirical-vl2-report-reconstruction-v1',
        bundle=design['bundle'],source_hashes=design.get('source_hashes',{}),
        observations='Shared portable input bundle; immutable global_row_id joins every prediction row.',
        state_order=['L','R','N'],outcome='Soft SM3 posterior joint transition mass.',
        conditional='Model row-stochastic conditional destination probabilities at each observed origin.',
        predicted_joint='Observed origin posterior mass multiplied by model conditional probability; not a free-running occupancy prediction.',
        calibration='Computed from reconstructed interval probabilities and shared observed transition mass; never inferred from aggregate NLL.',
        diagnostic_score='Posterior discrete cross-entropy diagnostic; the optimization likelihood remains the explicitly saved study likelihood.',
        prediction_archives=reconstructions,comparisons=comparisons)))
    summary=dict(status='completed',run=str(run),fingerprint=design['fingerprint'],
        report_snapshot_id=snapshot_id,progress=status(run),scores=scores,figures=figures,comparisons=comparisons,
        interpretation='Held-out plots use only the intersection of scored rows present for all configured models. '
            'Missing fits are not treated as zero scores. Starts were selected using training objective only.',
        replay='Inputs are stored once outside the run, identified by bundle fingerprint. '
            'The full results archive includes selected predictions and raw-state checkpoints; '
            'download the input bundle once as well for independent replay. Normalized maps alone cannot resume learning.')
    summary['missing_history_policy'] = design['study'].get('missing_history_policy','error')
    summary['incomplete_history_approximation'] = summary['missing_history_policy']=='pause'
    if coverage_parts:
        pd.concat(coverage_parts,ignore_index=True).to_csv(output/'learning_history_coverage.csv',index=False)
    if summary['incomplete_history_approximation']:
        summary['history_warning'] = ('Exploratory incomplete-history fit: uncovered trials were skipped for ALL '
            'learning families, including the ideal reference. Later covered outcomes remain scored. '
            'See learning_history_coverage.csv; do not interpret this as a complete-session learning reconstruction.')
    if 'surprise_gated_rw' in design['study']['models']:
        summary['sg_specification'] = dict(model='surprise_gated_rw',
            label='Surprise gain (SG)', fitted_parameters=['gain_base', 'gain_high'],
            gain_bounds=design['study'].get('gain_bounds', [0., 5.]),
            gain_constraint='gain_base <= gain_high',
            persistence_sec=float(design['study'].get('sg_persistence_sec', 10.)),
            persistence_clock='observed non-refractory exposure with nonzero tracking cue mass',
            nested_rw='Equal baseline and high-surprise gains give ordinary RW exactly; a detector trajectory alone is not evidence of surprise-dependent learning.',
            snapshot_replay='Exact SG queries replay from physical-file start. Raw observer archives retain Z but do not claim a restart API.')
    if design.get('audit'):
        from audit_report import populate_report
        summary['audit']=populate_report(run,design,output)
        figures.extend(summary['audit']['figures'])
    atomic_json(output/'summary.json',clean_json(summary))
    text=['# Empirical VL2 model comparison','',summary['interpretation'],'',
        ('This audit refines PH at its original bounds and extends the DT fast-gain ceiling to 20. Parent fits remain unchanged.'
         if design.get('audit') else 'Selected models: '+', '.join(design['study']['models'])+'.'),
        'The ideal observer is a causal task-informed learner, not an oracle supplied the true reward center.','',
        'Cross-entropy is lower-is-better. R² uses soft posterior transition outcomes. '
        'Parameter scatter across folds is not a confidence interval.','',
        'Full state reconstruction requires the matching input bundle and frozen code. '
        'Use exact held-out fold parameters, not fold averages.','']
    if 'sg_specification' in summary:
        sg = summary['sg_specification']
        text += [f"SG fits baseline and high-surprise gains with fixed {sg['persistence_sec']:g}-second persistence "
            'of observed, non-refractory, nonzero-tracking-cue exposure. '
            'Equal gains reduce SG exactly to ordinary RW; an active surprise detector by itself is not evidence of adaptive gain. '
            'Inspect both gains, their difference and held-out scores together. '
            'SG raw observer states retain detector Z; exact snapshot queries currently replay from physical-file start, '
            'rather than claiming a resumable carry API.', '']
    if summary['incomplete_history_approximation']:
        text += ['## Incomplete learning history', '', summary['history_warning'], '']
    text += ['## Figures','']
    for name in figures: text += ['!['+name+']('+name+')','']
    (output/'summary.md').write_text('\n'.join(text),encoding='utf-8')
    atomic_json(output/'report_snapshot.json',dict(schema='empirical-vl2-report-snapshot-v1',
        snapshot_id=snapshot_id,run_fingerprint=design['fingerprint'],bundle=design['bundle'],
        source_result_files=record_files,
        files_sha256={str(path.relative_to(output)).replace('\\','/'):_sha256(path)
                      for path in sorted(output.rglob('*')) if path.is_file()}))
    return summary


def collect(run):
    from vl2_cluster import load_design,atomic_json
    from vl2_worker import clean_json,resource_sample
    run,design=load_design(run,verify=False)
    snapshot_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+str(time.time_ns())
    with tempfile.TemporaryDirectory(prefix='.reports-staging-',dir=run) as directory:
        staging=Path(directory)
        summary=_collect_snapshot(run,design,staging,snapshot_id)
        previous=_publish_snapshot(staging,run,snapshot_id)
    output=run/'reports'
    reports_archive=run/('vl2_reports_'+run.name+'.tar.gz')
    with tarfile.open(reports_archive.with_suffix('.tmp'),'w:gz') as stream:
        stream.add(output,arcname='reports',recursive=True)
    reports_archive.with_suffix('.tmp').replace(reports_archive)
    results_archive=run/('vl2_results_'+run.name+'.tar.gz')
    with tarfile.open(results_archive.with_suffix('.tmp'),'w:gz') as stream:
        for path in sorted(run.iterdir()):
            # This root pointer is updated after compression. The immutable
            # reports/summary.json is authoritative inside the archive; do not
            # accidentally package a previous collection's dynamic pointer.
            if path.name=='report_result.json' or path.is_symlink() or path.name.endswith(('.tar.gz','.tmp')): continue
            if path.name=='logs':
                # Logs are useful diagnostics, but no cache directories are archived.
                stream.add(path,arcname='run/'+path.name,recursive=True)
            elif path.name in ('starts','fixed','selected','predictions','snapshots','reports','report_snapshots','code') or path.is_file():
                stream.add(path,arcname='run/'+path.name,recursive=True)
    results_archive.with_suffix('.tmp').replace(results_archive)
    summary.update(reports_archive=str(reports_archive),results_archive=str(results_archive),
                   previous_report_snapshot=previous,final_resource_sample=resource_sample(gpu=False))
    atomic_json(run/'report_result.json',clean_json(summary))
    return clean_json(summary)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True)
    print(json.dumps(collect(parser.parse_args().run),indent=2,allow_nan=False))
