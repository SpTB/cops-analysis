"""Incremental, one-physical-file-at-a-time portable VL2 input preparation.

Only local data preparation runs here. Model choice, optimizer bounds, SG tau
and CV settings never enter the sensory-history/fixed-reference cache keys.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .cache import StageCache, atomic_json, file_hash, fingerprint
from .runtime import vl2_inputs as inputs

DEFAULT_OPTIONS = dict(grid_shape=31, latency_spread_ms=25., min_bout_age_sec=.1,
    max_gap_sec=.1, sensory_representation='sm3_undelayed', initial_rate=.5,
    eligibility_tau=.9, engine='numpy', jax_precision='float64',
    value_scaling='uniform_density', missing_history_policy='error')


def _sources(core, beliefs):
    """Hash small sources without importing JAX or any additional model modules."""
    paths = {Path(module.__file__).resolve() for module in (core, beliefs)}
    for name in ('vlfitting_learners.py', 'vlfitting_history.py', 'rewlearn.py', 'vallearn_joint.py',
                 'sm3_history.py', 'sm3_exports.py'):
        path = Path(core.__file__).resolve().parent/name
        if path.is_file():
            paths.add(path)
    return {path.name: file_hash(path) for path in sorted(paths)}


def _clean_history(value):
    if isinstance(value, dict):
        return {key:_clean_history(item) for key,item in value.items()
                if not str(key).startswith('_jax')}
    if isinstance(value, list):
        return [_clean_history(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clean_history(item) for item in value)
    return value


def _emit(progress, message):
    if progress is not None:
        progress(message)


def _gate(coverage, policy):
    missing = int(coverage.get('reward_events_without_trial_evidence', 0))
    missing_trials = coverage.get('missing_history_trials', [])
    if policy == 'error' and (missing or len(missing_trials)):
        exposure = float(coverage.get('fully_uncovered_trial_nonrefractory_exposure_sec', 0.))
        raise ValueError(f"{coverage.get('session_id')}: fully uncovered learning-history "
            f"trials {missing_trials} contain {missing} rewards and {exposure:.3f}s "
            "unobserved non-refractory exposure BEFORE retained outcomes. "
            "No strict bundle was written. Supply matching existing state/sensory estimates or "
            "explicitly select missing_history_policy='pause'; the cached raw/base stages remain reusable.")


def _destination(path, key):
    path = Path(path).resolve()
    if path.exists():
        # Never overwrite a scientific input cohort. Another scientific/CV
        # specification receives an unambiguous sibling rather than a reset.
        original = path
        path = original.with_name(original.name+'_'+key[:12])
        suffix = 1
        while path.exists():
            path = original.with_name(original.name+'_'+key[:12]+f'_{suffix}')
            suffix += 1
    return path


def _bundle_intact(path):
    """Cheap local reuse check. Explicit verify_bundle does full transfer QA."""
    try:
        manifest = inputs.read_manifest(path)
        root = Path(path)
        groups = [(root, manifest['root_files'])]
        groups += [(inputs._checked_path(root, row['relative_path']), row['files'])
                   for row in manifest['sessions']]
        for directory, files in groups:
            for name, record in files.items():
                file = inputs._checked_path(directory, name)
                if not file.is_file() or file.stat().st_size != record['bytes']:
                    return None
        return manifest
    except (OSError, ValueError, KeyError, TypeError):
        return None


def prepare_bundle(session_jobs, destination, cache_root, *, notebooks_root=None,
                   prepare_options=None, n_folds=5, seed=2026,
                   threshold_sd_points=40., reward_rate_scale=1.,
                   label='Incrementally frozen empirical VL2 physical sessions',
                   core=None, beliefs=None, progress=print, source_hashes=None,
                   dataset_metadata=None):
    """Prepare/resume immutable inputs from lazy single-physical-file jobs.

    Each job has session_id, source_identity and load() returning ONE full
    physical session. Its load callback is invoked only on a cache miss.
    The caller must use returned bundle_path, which may point at an existing
    compatible immutable bundle. Default execution is serial and CPU-only.
    """
    options = {**DEFAULT_OPTIONS, **(prepare_options or {})}
    unknown = set(options)-set(DEFAULT_OPTIONS)
    if unknown:
        raise ValueError('Unknown sensory preparation options: '+', '.join(sorted(unknown)))
    policy = options['missing_history_policy']
    if policy not in ('error', 'pause'):
        raise ValueError('missing_history_policy must be error or explicit pause')
    if core is None or beliefs is None:
        loaded_core, loaded_beliefs = inputs._model_modules(notebooks_root)
        core, beliefs = core or loaded_core, beliefs or loaded_beliefs
    source_hashes = source_hashes or _sources(core, beliefs)
    producer = {name:file_hash(path) for name,path in
        (('preparation.py', Path(__file__)), ('vl2_inputs.py', Path(inputs.__file__)))}
    if isinstance(session_jobs, dict) and 'sessions' in session_jobs:
        dataset = session_jobs
        if any('source_identity' not in session for session in dataset['sessions']):
            raise ValueError('Preloaded sessions require explicit source_identity covering raw/SM3/native inputs; '
                             'use discovery lazy jobs for automatic source fingerprints')
        session_jobs = [dict(session_id=session['session_id'],
            source_identity=session['source_identity'],
            load=lambda session=session:session) for session in dataset['sessions']]
    jobs = list(session_jobs)
    ids = [str(job['session_id']) for job in jobs]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Physical session jobs must have unique, nonempty session IDs')
    for job in jobs:
        if 'source_identity' not in job or not callable(job.get('load')):
            raise ValueError('Each physical job requires source_identity and a load callback')
    config = {**options, 'threshold_sd_points':float(threshold_sd_points),
        'reward_rate_scale':float(reward_rate_scale), 'prior_sd_deg':None,
        'belief_reset_unit':'physical_source_file'}
    request = dict(schema='vl2-incremental-request-v1',
        jobs=[dict(session_id=job['session_id'], source=job['source_identity']) for job in jobs],
        config=config, source_hashes=source_hashes, producer=producer,
        n_folds=int(n_folds), seed=int(seed), dataset_metadata=dataset_metadata)
    request_key = fingerprint(request)
    cache = StageCache(cache_root, progress=progress)
    pointer = cache.root/'bundles'/(request_key+'.json')
    if pointer.is_file():
        try:
            saved = json.loads(pointer.read_text(encoding='utf8'))
            manifest = _bundle_intact(saved['bundle_path'])
            if manifest is not None and manifest['bundle_id'] == saved['bundle_id']:
                _emit(progress, f"REUSE complete input bundle: {saved['bundle_path']} (no raw load or numerical replay)")
                return {**manifest, 'bundle_path':saved['bundle_path'], 'reused':True,
                        'cache_stats':cache.stats}
        except (OSError, ValueError, KeyError, TypeError):
            pass
    # Deliberately cache a policy-independent base. The production pause
    # validator records missing coverage and zeroes unsupported evidence; a
    # strict requested policy is enforced BELOW, before any learner replay.
    base_options = {**options, 'missing_history_policy':'pause'}
    records = []
    for number, job in enumerate(jobs, 1):
        sid = str(job['session_id'])
        _emit(progress, f'PHYSICAL SESSION {number}/{len(jobs)}: {sid}')
        loaded_key = dict(schema='loaded-physical-v1', session_id=sid,
                          source=job['source_identity'])
        prep_key = dict(schema='base-prepared-v1', loaded=loaded_key,
                        options=base_options, sources=source_hashes, producer=producer)
        lookup = dict(schema='portable-record-lookup-v1', prepared=prep_key,
            policy=policy, threshold_sd_points=float(threshold_sd_points),
            reward_rate_scale=float(reward_rate_scale), producer=producer)
        index_path = cache.root/'record_index'/(fingerprint(lookup)+'.json')
        # This small index avoids deserializing every cached raw session or
        # multi-million-row history merely to build different CV metadata.
        if index_path.is_file():
            try:
                indexed = json.loads(index_path.read_text(encoding='utf8'))
                _gate(indexed['coverage'], policy)
                checked = cache.inspect('portable', indexed['identity'])
                if checked is not None:
                    records.append(dict(directory=checked[0]/'session',
                        record=indexed['record'], coverage=indexed['coverage']))
                    _emit(progress, 'CACHE HIT portable index: '+sid)
                    continue
            except (OSError, KeyError, TypeError, json.JSONDecodeError):
                pass
        session, _ = cache.get_or_create('loaded', loaded_key, job['load'], label=sid)
        if str(session.get('session_id')) != sid:
            raise ValueError('Physical loader returned a different session: '+sid)

        def prepare_one():
            result = core.prepare_dataset({'sessions':[session], 'animal':session.get('animal')}, **base_options)
            if len(result['histories']) != 1 or len(result['operators']) != 1 or len(result['session_ranges']) != 1:
                raise ValueError('A physical job must prepare exactly one whole-file history')
            if not result['frame'].session_id.astype(str).eq(sid).all():
                raise ValueError('Prepared rows do not match the requested physical session')
            return _clean_history(result)

        prepared, _ = cache.get_or_create('prepared', prep_key, prepare_one, label=sid)
        coverage_rows = prepared['history_coverage'].to_dict('records')
        coverage = next(row for row in coverage_rows if str(row['session_id']) == sid)
        _gate(coverage, policy)
        ordered = dict(session)
        ordered['steps'] = session['steps'].sort_values(
            ['trial','step_onset_abs','step'], kind='stable').reset_index(drop=True)
        history = prepared['histories'][0]
        if policy == 'pause':
            ordered, history = inputs._paused_session_view(ordered, history, coverage)
            if prepared['frame'].trial.isin(ordered.get('paused_history_trials', [])).any():
                raise ValueError('A paused whole trial still has scored rows: '+sid)
        # Unaffected histories share identical ideal/uniform caches across
        # strict/pause projects; changed policy alone never reloads SM3.
        effective_policy = 'pause' if inputs._paused_trial_ids(coverage) and policy == 'pause' else 'complete'
        fixed_key = dict(schema='fixed-reference-v1', prepared=prep_key,
            policy=effective_policy, threshold_sd_points=float(threshold_sd_points),
            reward_rate_scale=float(reward_rate_scale), sources=source_hashes, producer=producer)

        def fixed_one():
            current = {**prepared, 'histories':[history]}
            baseline = np.asarray(core.replay_aligned(current, 'no_learning', {'alpha':0.}))
            ideal = np.asarray(beliefs.prepare_ideal_reference(ordered, history,
                threshold_sd_points=threshold_sd_points, reward_rate_scale=reward_rate_scale,
                prior_sd_deg=None, store_snapshots=False)['values'])
            operator = prepared['operators'][0]
            aligned = np.asarray(core._alignment_values(ideal, operator[0], operator[1]))
            expected = (len(prepared['frame']), 2)
            if aligned.shape != expected or baseline.shape != expected or not np.isfinite(aligned).all() or not np.isfinite(baseline).all():
                raise ValueError('Fixed references do not match common finite scored rows: '+sid)
            return dict(ideal_values=aligned, ideal_unaligned_values=ideal,
                        no_learning_values=baseline)

        fixed, _ = cache.get_or_create('fixed', fixed_key, fixed_one, label=sid)
        portable_key = dict(schema='portable-session-v1', fixed=fixed_key, producer=producer)

        def portable_one(folder):
            record = inputs.export_session_record(ordered, history, prepared['frame'],
                prepared['operators'][0], fixed, folder/'session')
            atomic_json(folder/'record.json', record)

        folder, _ = cache.get_or_create('portable', portable_key, portable_one,
            kind='directory', label=sid)
        record = json.loads((folder/'record.json').read_text(encoding='utf8'))
        atomic_json(index_path, dict(identity=portable_key, record=record, coverage=inputs._json(coverage)))
        records.append(dict(directory=folder/'session', record=record, coverage=coverage))
        # The next physical file is loaded only after these large objects
        # leave scope; no list of complete raw sessions is retained.
        del session, prepared, history, fixed, ordered
    destination = _destination(destination, request_key)
    manifest = inputs.assemble_session_records(records, destination, config=config,
        source_hashes=source_hashes, core=core, n_folds=n_folds, seed=seed,
        label=label, dataset_metadata=dataset_metadata, progress=progress)
    atomic_json(pointer, dict(bundle_path=str(destination), bundle_id=manifest['bundle_id']))
    return {**manifest, 'bundle_path':str(destination), 'reused':False, 'cache_stats':cache.stats}


def _session_folds(frame, n_folds, cv_unit, seed):
    """Exact production session-fold construction, without loading model code."""
    if cv_unit != 'session':
        raise ValueError('Portable empirical cohorts require physical-session CV')
    groups = frame.session_id.astype(str)
    names = np.random.default_rng(seed).permutation(np.asarray(pd.unique(groups)))
    return [(index+1, ~groups.isin(test).to_numpy(), groups.isin(test).to_numpy(), test.tolist())
            for index,test in enumerate(np.array_split(names, min(int(n_folds), len(names))))], cv_unit


def adopt_bundle(source, destination=None, *, cache_root=None, n_folds=None,
                 seed=None, progress=print):
    """Adopt existing frozen inputs without raw loading or numerical replay.

    Unchanged folds return the original immutable directory immediately.
    Changed folds copy portable shards without loading/recompressing arrays.
    Existing bundle policy is NEVER silently changed: the caller must verify
    project missing_history_policy matches the returned manifest.
    """
    source = Path(source).resolve()
    manifest = _bundle_intact(source)
    if manifest is None:
        raise ValueError('Cannot adopt an incomplete/invalid input bundle: '+str(source))
    old_config = manifest['config']
    count = int(n_folds if n_folds is not None else old_config['n_folds_requested'])
    cv_seed = int(seed if seed is not None else old_config['seed'])
    if count == int(old_config['n_folds_requested']) and cv_seed == int(old_config['seed']):
        _emit(progress, 'ADOPT existing frozen input bundle: '+str(source)+' (no copy/replay)')
        return {**manifest, 'bundle_path':str(source), 'reused':True}
    if destination is None:
        raise ValueError('A destination is required when changing CV folds/seed')
    if Path(destination).exists():
        existing = _bundle_intact(destination)
        identity_fields = ('session_id','animal','source_sha256')
        expected = [{key:row[key] for key in identity_fields} for row in manifest['sessions']]
        if (existing is not None and existing['config']['seed'] == cv_seed
                and existing['config']['n_folds_requested'] == count
                and existing['source_hashes'] == manifest['source_hashes']
                and [{key:row[key] for key in identity_fields} for row in existing['sessions']] == expected
                and {key:value for key,value in existing['config'].items()
                     if key not in ('seed','n_folds_requested','global_row_id_policy')}
                    == {key:value for key,value in old_config.items()
                        if key not in ('seed','n_folds_requested','global_row_id_policy')}):
            _emit(progress, 'REUSE adopted/reseeded bundle: '+str(Path(destination).resolve()))
            return {**existing, 'bundle_path':str(Path(destination).resolve()), 'reused':True}
        raise FileExistsError('Adoption destination exists with different/incomplete immutable inputs: '+str(destination))
    coverage = inputs.read_frame(source/'history_coverage')
    by_id = {str(row['session_id']):row for row in coverage.to_dict('records')}
    records = [dict(directory=inputs._checked_path(source, row['relative_path']), record=row,
                    coverage=by_id.get(str(row['session_id']), {})) for row in manifest['sessions']]
    result = inputs.assemble_session_records(records, destination, config=old_config,
        source_hashes=manifest['source_hashes'], core=SimpleNamespace(make_folds=_session_folds),
        n_folds=count, seed=cv_seed, label=manifest.get('label','Adopted VL2 input bundle'), progress=progress)
    return {**result, 'bundle_path':str(Path(destination).resolve()), 'reused':False,
            'adopted_from':str(source)}
