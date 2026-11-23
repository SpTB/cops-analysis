"""Versioned user configuration; no machine-dependent numerical imports."""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import os
import re
from .common import atomic_json, fingerprint, read_json

HERE = Path(__file__).resolve().parent
MODELS = ('no_learning','ideal_observer','positive_evidence','rescorla_wagner',
          'pearce_hall','dual_timescale','surprise_gated_rw')


def host_path(value):
    """Translate ordinary Windows-drive/WSL paths, never mount network shares."""
    text=os.fspath(value)
    if os.name!='nt' and re.match(r'^[A-Za-z]:[\\/]',text):
        text='/mnt/'+text[0].lower()+'/'+text[3:].replace('\\','/')
    elif os.name=='nt' and re.match(r'^/mnt/[A-Za-z](?:/|$)',text):
        text=text[5].upper()+':/'+text[7:]
    return Path(text).expanduser()


def initial_config(*, animal='kaki', dataset='rewSwitches', inputs=None,
                   missing_history_policy='error', direct=False, base=None):
    base = Path(base or Path.cwd()).resolve()
    study = read_json(HERE/'default_study.json')
    resources = read_json(HERE/'default_resources.json')
    study.update(name='vl2_empirical_comparison',description='Reusable empirical VL2 comparison',
                 missing_history_policy=missing_history_policy,
                 incomplete_history_approximation=missing_history_policy=='pause')
    study.pop('history_policy_authorization',None)
    if missing_history_policy=='pause':
        study['history_policy_authorization']='Explicit project initialization with --missing-history-policy pause'
    resources.update(run_preflight=not direct, require_preflight_approval=not direct,
                     submission_mode='arrays')
    resources['note'] = ('Role-specific provisional empirical profile, not a universal RAM default. '
        'Measured prior PH whole-job peaks3.87-5.47GiB/report4.63GiB informed fit/score8GiB. '
        'New datasets/models need representative whole-job profiling with headroom. '
        'Host RAM, GPU VRAM and persistent/node-local disk are separate. '
        + ('This project explicitly requests direct release without preflight.' if direct else
           'Representative production tasks are reused as a preflight; approval precedes remaining jobs.'))
    return dict(schema='vl2-batch-project-v1',
        data=dict(animal=animal,dataset=dataset,date_from=None,date_to=None,sessions=None,
            trial_from=None,trial_to=None,data_root=None,output_root=None,
            notebooks_root=str(HERE.parent),predictor_state_estimate='filtered',outcome_state_estimate='smoothed'),
        paths=dict(cache_root=str(base/'.vl2_cache'),delivery_root=str(base/'vl2_deliveries')),
        inputs=dict(bundle=str(Path(inputs).expanduser().resolve()) if inputs else None),
        engine=dict(source='bundled',version='validated-vl2-20261109-history-retry'),
        execution=dict(matlab_mode='auto',matlab_startup_timeout_sec=45,matlab_timeout_sec=3600),
        study=study,resources=resources)


def load_config(path):
    path = Path(path).expanduser().resolve()
    value = read_json(path)
    if value.get('schema')!='vl2-batch-project-v1':
        raise ValueError('Unsupported project schema; initialize with python -m vl2_batch init')
    value=deepcopy(value)
    data, study, resources = value['data'],value['study'],value['resources']
    if data['animal'] not in ('kaki','lychee','both'):
        raise ValueError('animal must be kaki, lychee or both')
    if data['dataset'] not in ('exp1','rewSwitches','both'):
        raise ValueError('dataset must be exp1, rewSwitches or both')
    if not study.get('models') or set(study['models'])-set(MODELS):
        raise ValueError('Choose a nonempty subset of supported models')
    if len(study['models']) != len(set(study['models'])):
        raise ValueError('Duplicate models in configuration')
    if set(study['models'])-{'no_learning','ideal_observer'} and 'no_learning' not in study['models']:
        raise ValueError('Fitted learners require the explicit no_learning readout baseline')
    if study.get('missing_history_policy','error') not in ('error','pause'):
        raise ValueError('missing_history_policy must be error or explicit pause')
    if int(study['n_folds'])<2:
        raise ValueError('At least two physical-session folds required')
    if not 1<=int(resources['gpu_concurrency'])<=int(resources.get('account_gpu_limit',56)):
        raise ValueError('Configured GPU concurrency exceeds the recorded account limit; verify fresh batchlim before changing it')
    if value.get('engine',{}).get('source','bundled')!='bundled':
        raise ValueError('This release requires the explicitly versioned bundled scientific engine')
    if study.get('cv_unit')!='session' or not study.get('fit_by_animal',True):
        raise ValueError('This workflow requires physical-session CV with independent-animal fitting')
    if study.get('prior_sd_deg') is not None:
        raise ValueError('This release prepares the current flat-prior model; prior_sd_deg must be null')
    if int(study.get('n_starts',0))<1:
        raise ValueError('At least one optimizer start is required')
    if value.get('execution',{}).get('matlab_mode','auto') not in ('auto','request','cache_only'):
        raise ValueError('matlab_mode must be auto, request or cache_only')
    for role in ('prepare','fixed','fit','score','report'):
        for key in ('memory_gib','cpus','scratch_gib'):
            if int(resources[role][key])<=0:
                raise ValueError(f'{role}.{key} must be positive')
    for key in ('cache_root','delivery_root'):
        current=host_path(value['paths'][key])
        value['paths'][key]=str((path.parent/current).resolve() if not current.is_absolute() else current.resolve())
    for key in ('data_root','output_root','notebooks_root'):
        if data.get(key):
            current=host_path(data[key])
            # Windows paths are translated only by the data host adapter.
            if not current.is_absolute() and not (len(str(current))>1 and str(current)[1]==':'):
                current=(path.parent/current).resolve()
            data[key]=str(current)
    if value.get('inputs',{}).get('bundle'):
        current=host_path(value['inputs']['bundle'])
        value['inputs']['bundle']=str((path.parent/current).resolve() if not current.is_absolute() else current.resolve())
    if study.get('missing_history_policy')=='pause':
        study['incomplete_history_approximation']=True
        study.setdefault('history_policy_authorization','Explicit pause selected in this project configuration')
    else:
        study['incomplete_history_approximation']=False
        study.pop('history_policy_authorization',None)
    value['_config_path']=str(path)
    return value


def save_initial(path, **kwargs):
    path=Path(path).expanduser().resolve()
    if path.exists():
        raise FileExistsError('Project configuration already exists; edit it or choose a new file')
    value=initial_config(base=path.parent,**kwargs)
    atomic_json(path,value)
    return value


def scientific_config(value):
    return {key:value[key] for key in ('data','study','engine')}
