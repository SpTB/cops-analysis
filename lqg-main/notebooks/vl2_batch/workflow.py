"""High-level prepare/package operations; never submit jobs implicitly."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import os
import re
import time

from .common import atomic_json, file_hash, fingerprint, now, read_json, progress as default_progress
from .config import load_config
from .delivery import stage_delivery

PREPARATION_KEYS = ('grid_shape','latency_spread_ms','min_bout_age_sec','max_gap_sec',
    'sensory_representation','initial_rate','eligibility_tau','jax_precision',
    'value_scaling','missing_history_policy')


def _check_cohort(rows, config):
    data, study = config['data'], config['study']
    required = set(map(str, data.get('required_session_ids') or ()))
    missing = required - {str(row['session_id']) for row in rows}
    if missing:
        raise ValueError('Required physical sessions have no prepared/predicted data: '
                         + ', '.join(sorted(missing))
                         + '. Complete their preprocessing first; they were not silently omitted.')
    animals = {str(row['animal']) for row in rows}
    requested = {'kaki','lychee'} if data['animal']=='both' else {data['animal']}
    if animals != requested:
        raise ValueError(f'Requested animals {sorted(requested)} do not match frozen cohort {sorted(animals)}')
    tasks = {str(row['dataset']) for row in rows}
    requested_tasks = {'exp1','rewSwitches'} if data['dataset']=='both' else {data['dataset']}
    if tasks != requested_tasks:
        raise ValueError(f'Requested datasets {sorted(requested_tasks)} do not match frozen cohort {sorted(tasks)}')
    counts = Counter(str(row['animal']) for row in rows)
    short = {a:n for a,n in counts.items() if n < int(study['n_folds'])}
    if short:
        raise ValueError(f'Insufficient PHYSICAL sessions for {study["n_folds"]} folds: {short}. '
                         'Choose fewer folds or more files before doing expensive preparation.')


def _check_adoption(manifest, config):
    expected = config['study']
    actual = manifest['config']
    for key in PREPARATION_KEYS + ('prior_sd_deg','threshold_sd_points','reward_rate_scale'):
        if actual.get(key) != expected.get(key):
            raise ValueError(f'Existing inputs use {key}={actual.get(key)!r}, but project requests '
                f'{expected.get(key)!r}. Reprepare matching inputs; do not silently change scientific history policy.')
    _check_cohort(manifest['sessions'], config)
    # An explicit bundle is a frozen cohort, never a request to silently filter
    # history. A narrower data selection requires a newly prepared bundle.
    data = config['data']
    dates = {re.search(r'_(\d{4}\.\d{2}\.\d{2})_s\d+$', r['session_id']).group(1)
             for r in manifest['sessions'] if re.search(r'_(\d{4}\.\d{2}\.\d{2})_s\d+$', r['session_id'])}
    if data.get('date_from') or data.get('date_to'):
        import sys
        sys.path.insert(0,str(Path(data['notebooks_root'])))
        import sessionio
        start = sessionio.normalize_date(data['date_from']) if data.get('date_from') else min(dates)
        stop = sessionio.normalize_date(data['date_to']) if data.get('date_to') else max(dates)
        if not all(start <= day <= stop for day in dates):
            raise ValueError('The frozen bundle contains files outside the project date range. Prepare a new cohort.')
    if data.get('trial_from') is not None or data.get('trial_to') is not None or data.get('sessions') is not None:
        raise ValueError('An adopted bundle already fixes its trial/session selection. Leave those selectors null, '
                         'or remove inputs.bundle and prepare a newly selected cohort.')


def prepare_project(config_path, *, archive_inputs=True, progress=default_progress):
    """One repeatable command, retaining completed per-session work on failure."""
    started = time.perf_counter()
    config = load_config(config_path)
    cache = Path(config['paths']['cache_root'])
    study = config['study']
    progress('VL2 PREPARE: '+str(config['_config_path']))
    # Metadata-only adoption must not initialize JAX or touch the raw share.
    from . import preparation
    existing = config.get('inputs',{}).get('bundle')
    if existing:
        manifest = read_json(Path(existing)/'bundle.json')
        _check_adoption(manifest, config)
        key = fingerprint(dict(manifest_sha256=file_hash(Path(existing)/'bundle.json'),
                               n_folds=study['n_folds'],seed=study['seed']))
        prepared = preparation.adopt_bundle(existing,cache/'inputs'/('adopt_'+key[:20]),
            cache_root=cache,n_folds=study['n_folds'],seed=study['seed'],progress=progress)
    else:
        # Native preparation is CPU-only even on a GPU workstation. Fitting
        # placement is independently specified in the frozen cluster study.
        if 'jax' in __import__('sys').modules:
            raise RuntimeError('Run preparation in a fresh Python process before importing JAX; CPU placement must be explicit.')
        os.environ['JAX_PLATFORMS']='cpu'
        os.environ['JAX_ENABLE_X64']='true'
        os.environ['XLA_PYTHON_CLIENT_PREALLOCATE']='false'
        from .discovery import discover_jobs
        jobs, audit = discover_jobs(config,progress=progress)
        _check_cohort(jobs,config)
        audit_path = cache/'discovery'/(fingerprint({k:v for k,v in config['data'].items()})+'.json')
        atomic_json(audit_path,audit)
        if audit['missing_exports']:
            from .exports import ensure_exports
            ensure_exports(audit,config['execution'],request_dir=cache/'export_requests',progress=progress)
            jobs,audit=discover_jobs(config,progress=progress)
            if audit['missing_exports']:
                raise RuntimeError('Required native exports are still missing after the export attempt')
            atomic_json(audit_path,audit)
        options={key:study[key] for key in PREPARATION_KEYS}
        options['engine']='numpy'
        prepared=preparation.prepare_bundle(jobs,cache/'inputs'/'prepared',cache,
            notebooks_root=config['data']['notebooks_root'],prepare_options=options,
            n_folds=study['n_folds'],seed=study['seed'],
            threshold_sd_points=study['threshold_sd_points'],reward_rate_scale=study['reward_rate_scale'],
            dataset_metadata=audit,progress=progress)
    engine = config.get('engine',{})
    if engine.get('source','bundled') != 'bundled':
        raise ValueError('This release uses its bundled validated scientific engine. '
                         'Update/version that engine explicitly instead of silently substituting local modules.')
    delivery=stage_delivery(prepared['bundle_path'],study,config['resources'],config['paths']['delivery_root'],
        cache_root=cache,remote=config.get('remote'),archive_inputs=archive_inputs,progress=progress)
    result=dict(delivery,config_path=config['_config_path'],prepared_inputs_reused=bool(prepared.get('reused')),
        cache_stats=prepared.get('cache_stats',{}),preparation_seconds=time.perf_counter()-started,
        prepared_at=now(),project_config_fingerprint=fingerprint({k:v for k,v in config.items() if k!='_config_path'}))
    pointer=Path(config['_config_path']).with_suffix('.last_delivery.json')
    atomic_json(pointer,result)
    progress(f'FINISHED in {result["preparation_seconds"]:.2f}s. Delivery: {result["delivery"]}')
    progress('Next: python -m vl2_batch send --delivery "'+result['delivery']+'" --submit')
    return result


def delivery_receipt(path):
    path=Path(path).expanduser().resolve()
    return read_json(path/'delivery.json' if path.is_dir() else path)


def last_delivery(config_path):
    return read_json(Path(config_path).expanduser().resolve().with_suffix('.last_delivery.json'))
