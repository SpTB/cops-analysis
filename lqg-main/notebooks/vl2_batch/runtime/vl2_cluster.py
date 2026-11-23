#!/usr/bin/env python3
"""Plan and stage empirical VL2 fits; no heavy numerical work on login nodes."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import time
import uuid

PACKAGE = Path(__file__).resolve().parent
SCHEMA = 'vl2-empirical-cluster-v1'
LEARNERS = ('positive_evidence','rescorla_wagner','pearce_hall','dual_timescale','surprise_gated_rw')
FIXED = ('no_learning','ideal_observer')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def file_hash(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):
            value.update(block)
    return value.hexdigest()


def source_hashes():
    paths = list(PACKAGE.glob('*.py'))+list((PACKAGE/'src').glob('*.py'))+list(PACKAGE.glob('*.sbatch'))
    return {str(path.relative_to(PACKAGE)).replace('\\','/'):file_hash(path)
            for path in sorted(paths) if not path.name.startswith('test_')}


def _session_rows(metadata):
    rows = metadata.get('sessions',metadata.get('sessions_manifest',[]))
    if isinstance(rows,dict):
        rows=[dict(value,session_id=key) for key,value in rows.items()]
    if not rows:
        raise ValueError('Bundle manifest has no physical sessions')
    return rows


def _validated_bundle_folds(metadata,study,animals,rows):
    """Use frozen physical-session folds, not a second independent RNG draw."""
    records=metadata.get('folds',[])
    if not records:
        raise ValueError('Input bundle has no frozen physical-session folds')
    config=metadata.get('config',{})
    # Preparation deliberately uses NumPy on the CPU; fitting may use JAX.
    # Backend choice is recorded provenance, not a changed scientific input.
    for key in ('seed','grid_shape','jax_precision','value_scaling','sensory_representation',
                'initial_rate','eligibility_tau','latency_spread_ms','min_bout_age_sec',
                'max_gap_sec','missing_history_policy','threshold_sd_points','reward_rate_scale','prior_sd_deg'):
        if key in study and key in config and study[key]!=config[key]:
            raise ValueError(f'Study {key} differs from immutable input preparation; export a matching bundle')
    output={}
    for animal in animals:
        names={str(row['session_id']) for row in rows if str(row['animal'])==animal}
        current=[row for row in records if str(row['animal'])==animal]
        if len(current)!=int(study['n_folds']):
            raise ValueError(f'{animal}: bundle fold count differs from requested n_folds')
        count=Counter()
        output[animal]=[]
        for row in sorted(current,key=lambda item:int(item['fold'])):
            test=list(map(str,row.get('test_sessions',row.get('heldout_groups',row.get('heldout',[])))))
            train=list(map(str,row.get('train_sessions',[])))
            if (not test or len(test)!=len(set(test)) or not set(test)<names or
                (train and (len(train)!=len(set(train)) or set(train)!=(names-set(test))))):
                raise ValueError(f'{animal}: invalid physical-session partition in frozen fold')
            count.update(test)
            output[animal].append(dict(fold=int(row['fold']),heldout_groups=test))
        if count!=Counter({sid:1 for sid in names}) or [row['fold'] for row in output[animal]]!=list(range(1,len(current)+1)):
            raise ValueError(f'{animal}: frozen folds must score each physical session exactly once')
    return output


def plan(bundle,study_path,output_root,resources_path=None):
    bundle=Path(bundle).resolve()
    metadata=read_json(bundle/'bundle.json')
    study=read_json(study_path)
    models=list(study['models'])
    if not models or len(models)!=len(set(models)) or not set(models)<=set(FIXED+LEARNERS):
        raise ValueError('Choose unique supported model names from no learning, ideal, PE, RW, PH, DT and SG')
    if set(models)&set(LEARNERS) and 'no_learning' not in models:
        raise ValueError('Learned models require no_learning in models for their shared training-readout initialization')
    if not math.isfinite(float(study.get('sg_persistence_sec', 10.))) or float(study.get('sg_persistence_sec', 10.)) <= 0:
        raise ValueError('SG persistence must be finite and positive; it is fixed, not fitted')
    if study.get('cv_unit')!='session' or not study.get('fit_by_animal',True):
        raise ValueError('Physical-session CV and independent-animal fitting are required')
    resources=read_json(resources_path or PACKAGE/'resources.json')
    gpu_limit=int(resources.get('account_gpu_limit',56))
    if not 1<=int(resources['gpu_concurrency'])<=gpu_limit:
        raise ValueError('GPU concurrency exceeds the recorded account GPU limit; update the profile only after checking fresh batchlim')
    for role in ('prepare','fixed','fit','score','report'):
        _resource_profile(resources,dict(role=role))
    rows=_session_rows(metadata)
    animals=sorted({str(row['animal']) for row in rows})
    folds=_validated_bundle_folds(metadata,study,animals,rows)
    tasks=[dict(id='prepare',index=0,role='prepare',dependencies=[])]
    def append(identity,role,dependencies,**values):
        item=dict(id=identity,index=len(tasks),role=role,dependencies=list(dependencies),**values)
        tasks.append(item)
        return item['id']
    for animal in animals:
        current=[r for r in rows if str(r['animal'])==animal]
        names=[str(r['session_id']) for r in current]
        if len(set(names))!=len(names):
            raise ValueError('Duplicate physical session identity')
        count=int(study['n_folds'])
        if len(names)<count or count<2:
            raise ValueError(f'{animal}: {len(names)} physical sessions cannot supply {count} session folds')
        for fold in folds[animal]:
            number=fold['fold']
            prefix=f'{animal}_f{number:02d}'
            baseline=None
            if 'no_learning' in models:
                baseline=append(prefix+'_no_learning','fixed',['prepare'],animal=animal,model='no_learning',fold=number)
            if 'ideal_observer' in models:
                append(prefix+'_ideal_observer','fixed',['prepare'],animal=animal,model='ideal_observer',fold=number)
            for model in (m for m in LEARNERS if m in models):
                starts=[append(f'{prefix}_{model}_s{start:02d}','fit',[baseline],
                    animal=animal,model=model,fold=number,start=start)
                    for start in range(1,int(study['n_starts'])+1)]
                append(f'{prefix}_{model}_score','score',starts,animal=animal,model=model,fold=number)
    terminals=[t['id'] for t in tasks if t['role'] in ('fixed','score')]
    append('report','report',terminals)
    # Scientific identity intentionally excludes execution resources and absolute paths.
    hashes=source_hashes()
    bundle_id=metadata.get('fingerprint') or metadata.get('bundle_id') or digest(metadata)
    scientific=dict(schema=SCHEMA,study=study,bundle_fingerprint=bundle_id,source_hashes=hashes,folds=folds)
    fingerprint=digest(scientific)
    run=Path(output_root).resolve()/('vl2_'+fingerprint[:16])
    design=dict(scientific, fingerprint=fingerprint,animals=animals,
        bundle={'path':str(bundle),'fingerprint':bundle_id,'manifest_sha256':file_hash(bundle/'bundle.json')},
        tasks=tasks)
    # Compare all animals: the first alphabetically need not be the largest.
    training_sizes=[]
    for name in animals:
        sizes={r['session_id']:int(r.get('n_scored_intervals',r.get('n_rows',r.get('n_steps',0))))
               for r in rows if str(r['animal'])==name}
        training_sizes.extend((sum(n for sid,n in sizes.items() if sid not in fold['heldout_groups']),
                               name,fold['fold']) for fold in folds[name])
    _,animal,chosen=max(training_sizes)
    candidates=[t for t in tasks if t.get('animal')==animal and t.get('fold')==chosen]
    pilot=[t['id'] for t in candidates if t['role']=='fixed']
    pilot += [t['id'] for t in candidates if t['role']=='fit' and
        (t['model']=='pearce_hall' and t['start']==min(2,int(study['n_starts'])) or
         t['model']=='dual_timescale' and t['start']==1 or
         t['model']=='surprise_gated_rw')]
    # New-family selected scoring, map export, and JAX compilation are a
    # separate memory role. Its three fit starts are production work, not
    # disposable pilot fits, and must all complete before selection.
    pilot += [t['id'] for t in candidates if t['role']=='score' and
              t['model']=='surprise_gated_rw']
    if not any(t['id'] in pilot and t['role']=='fit' for t in candidates):
        first_fit=next((t for t in candidates if t['role']=='fit'),None)
        if first_fit is not None:pilot.append(first_fit['id'])
    preflight_enabled=bool(resources.get('run_preflight',True))
    pilot_ids=['prepare']+pilot if preflight_enabled else []
    for task in tasks:
        task['preflight']=task['id'] in pilot_ids
    run.mkdir(parents=True,exist_ok=True)
    if (run/'design.json').exists():
        saved=read_json(run/'design.json')
        def scientific_design(value):
            return {**value,'tasks':[{k:v for k,v in task.items() if k!='preflight'}
                                    for task in value['tasks']]}
        if scientific_design(saved)!=scientific_design(design):
            raise ValueError('Run identity collision; existing design differs')
        if read_json(run/'resources.json')!=resources:
            raise ValueError('Explicit resources differ from this existing run. Use update-resources '
                             'after all its jobs stop; completed scientific results stay compatible.')
    else:
        atomic_json(run/'design.json',design)
        atomic_json(run/'resources.json',resources)
    (run/'logs').mkdir(exist_ok=True)
    for relative in hashes:
        target=run/'code'/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and file_hash(target)!=hashes[relative]:
            raise ValueError('Frozen source changed: '+relative)
        if not target.exists(): shutil.copy2(PACKAGE/relative,target)
    shutil.copy2(bundle/'bundle.json',run/'input_manifest.json')
    atomic_json(run/'preflight_tasks.json',pilot_ids)
    counts=Counter(t['role'] for t in tasks)
    return dict(run=str(run),animals=animals,physical_sessions=len(rows),jobs=dict(counts),total_jobs=len(tasks),
        preflight_jobs=len(pilot_ids),gpu_concurrency=resources['gpu_concurrency'],
        note=('No jobs submitted. Use submit --phase remaining for direct production; input checksums and selected-fit snapshot validation remain mandatory.'
              if not preflight_enabled else 'No jobs submitted. Preflight tasks are part of production; remaining jobs require resource approval.'))


def load_design(run,verify=True):
    run=Path(run).resolve()
    design=read_json(run/'design.json')
    if design['schema']!=SCHEMA:
        raise ValueError('Unsupported run schema')
    if verify and source_hashes()!=design['source_hashes']:
        raise ValueError('Package code changed after planning; do not mix code versions')
    return run,design


def result_path(run,task):
    if task['role']=='fit':
        return Path(run)/'starts'/task['animal']/task['model']/f"fold_{task['fold']:02d}"/f"start_{task['start']:02d}"/'result.json'
    if task['role'] in ('fixed','score'):
        return Path(run)/('fixed' if task['role']=='fixed' else 'selected')/task['animal']/task['model']/f"fold_{task['fold']:02d}"/'result.json'
    return Path(run)/(task['role']+'_result.json')


def status(run):
    run,design=load_design(run,verify=False)
    counts={}
    for task in design['tasks']:
        path=result_path(run,task)
        state='missing'
        if path.exists():
            try: state=read_json(path).get('status','unknown')
            except (OSError,ValueError): state='unreadable'
        counts.setdefault(task['role'],Counter())[state]+=1
    return dict(run=str(run),expected=len(design['tasks']),by_role={k:dict(v) for k,v in counts.items()},
        preflight_approved=(run/'preflight_approval.json').exists(),
        preflight_required=bool(read_json(run/'resources.json').get('require_preflight_approval',True)),
        note='Saved state is not proof a process is running; check squeue.')


class SbatchRejected(RuntimeError):
    """A completed sbatch command explicitly rejected this request."""


def _sbatch(command):
    completed=subprocess.run(command,text=True,capture_output=True,timeout=120)
    if completed.returncode:
        raise SbatchRejected(completed.stderr or completed.stdout)
    match=re.fullmatch(r'(\d+)(?:;[^\s]+)?',completed.stdout.strip())
    if not match: raise RuntimeError('Unexpected sbatch output: '+completed.stdout)
    return match[1]


def _submit_individual(run,phase='remaining',dry_run=False):
    run,design=load_design(run)
    resources=read_json(run/'resources.json')
    if phase=='remaining' and resources.get('require_preflight_approval',True):
        approval=read_json(run/'preflight_approval.json') if (run/'preflight_approval.json').exists() else {}
        if approval.get('fingerprint')!=design['fingerprint']:
            raise RuntimeError('Review preflight-report and run approve-preflight before the full release')
        if approval.get('resources_sha256')!=file_hash(run/'resources.json'):
            raise RuntimeError('Resource requests changed after approval; review and approve the new profile')
    selected=set(read_json(run/'preflight_tasks.json')) if phase=='preflight' else {t['id'] for t in design['tasks']}
    history_path=run/'submissions.json'
    history=read_json(history_path) if history_path.exists() else []
    last={row['task_id']:row['job_id'] for row in history}
    # Never duplicate a currently pending/running job.
    active=set()
    if last and not dry_run:
        checked=subprocess.run(['squeue','-h','-u',os.environ.get('USER',''),'-o','%A'],text=True,capture_output=True)
        if checked.returncode: raise RuntimeError('Cannot check existing jobs: '+checked.stderr)
        active=set(checked.stdout.split())
    commands=[]
    # Fill the available GPU slots with independent starts first. Interleaving
    # blocked winner/score jobs would otherwise leave part of the 56-slot
    # admission window idle while fit starts wait behind those scores.
    role_order={'prepare':0,'fixed':1,'fit':2,'score':3,'report':4}
    submission_order=sorted(design['tasks'],key=lambda t:role_order[t['role']])
    gpu_tasks=[t for t in submission_order if t['id'] in selected and t['role'] in ('fit','score')]
    cap=int(resources['gpu_concurrency'])
    slot_previous={task['id']:gpu_tasks[i-cap]['id'] for i,task in enumerate(gpu_tasks) if i>=cap}
    for task in submission_order:
        if task['id'] not in selected: continue
        path=result_path(run,task)
        if path.exists() and read_json(path).get('status')=='completed': continue
        if last.get(task['id']) in active: continue
        profile=dict(resources[task['role']])
        if task['role']=='fit': profile.update(resources.get('fit_by_model',{}).get(task['model'],{}))
        command=['sbatch','--parsable','--export=ALL','--chdir='+str(PACKAGE),
            '--job-name=vl2-'+task['role'],'--partition='+profile['partition'],
            '--cpus-per-task='+str(profile['cpus']),'--mem='+str(profile['memory_gib'])+'g',
            '--time='+profile['walltime'],'--output='+str(run/'logs'/(task['id']+'_%j.out')),
            '--error='+str(run/'logs'/(task['id']+'_%j.err'))]
        gres=['lscratch:'+str(profile['scratch_gib'])]
        if profile.get('gpus'): gres.append('gpu:'+profile['gpu_type']+':'+str(profile['gpus']))
        command += ['--gres='+','.join(gres)]
        dependencies=[]
        for identity in task['dependencies']:
            dependency=next(t for t in design['tasks'] if t['id']==identity)
            if result_path(run,dependency).exists() and read_json(result_path(run,dependency)).get('status')=='completed': continue
            if identity in last: dependencies.append(last[identity])
            else: raise RuntimeError('Dependency not completed/submitted: '+identity)
        slot=slot_previous.get(task['id'])
        if slot:
            prior=next(t for t in design['tasks'] if t['id']==slot)
            prior_path=result_path(run,prior)
            if not (prior_path.exists() and read_json(prior_path).get('status')=='completed'):
                if slot not in last: raise RuntimeError('GPU slot predecessor was not submitted: '+slot)
                dependencies.append(last[slot])
        if dependencies:
            # Workers validate prerequisite outputs before numerical imports.
            # afterany prevents failed starts leaving report jobs pending forever.
            command.append('--dependency=afterany:'+':'.join(dict.fromkeys(dependencies)))
        command += [str(PACKAGE/'run_task.sbatch'),str(run),task['id'],str(PACKAGE)]
        commands.append(command)
        print(f"Submitting individual {len(commands)}/{len(submission_order)}: {task['id']}",file=sys.stderr,flush=True)
        job_id='DRY_'+str(task['index']) if dry_run else _sbatch(command)
        last[task['id']]=job_id
        if not dry_run:
            history.append(dict(task_id=task['id'],job_id=job_id,resources=profile,
                submitted_at=datetime.now(timezone.utc).isoformat()))
            atomic_json(history_path,history)
            print(f"Accepted {task['id']}: {job_id}",file=sys.stderr,flush=True)
            time.sleep(max(1.,float(resources.get('submission_interval_seconds',1.))))
    return dict(run=str(run),phase=phase,submitted=len(commands),dry_run=dry_run,commands=commands)


@contextmanager
def _submission_lock(run):
    """OS lock releases automatically on exit, including a disconnected shell."""
    lock=Path(run)/'.submission.lock'
    with lock.open('a+b') as handle:
        # Reading a byte already locked by another Windows process itself
        # raises PermissionError; inspect file size without reading that byte.
        if os.fstat(handle.fileno()).st_size<1:
            handle.write(b'0');handle.flush()
        handle.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except (OSError,BlockingIOError) as error:
            raise RuntimeError('Another submission command owns this run; do not submit twice') from error
        try:
            yield
        finally:
            handle.seek(0)
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(),fcntl.LOCK_UN)


def _resource_profile(resources,task):
    role=task['role']
    if role not in resources:
        raise ValueError(f'Explicit resource profile missing for {role}')
    profile=dict(resources[role])
    if role=='fit':
        profile.update(resources.get('fit_by_model',{}).get(task.get('model'),{}))
    for key in ('cpus','memory_gib','scratch_gib'):
        value=profile.get(key)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
            raise ValueError(f'{role}: explicit positive {key} is required; RAM is never inferred from CPUs')
    if not profile.get('partition') or not re.fullmatch(r'(?:\d+-)?\d+:\d{2}:\d{2}',str(profile.get('walltime',''))):
        raise ValueError(f'{role}: partition and explicit walltime are required')
    gpus=int(profile.get('gpus',0))
    if gpus not in (0,1):
        raise ValueError('These workers support zero or one GPU per independent fit, not exclusive multi-GPU allocations')
    if gpus and not profile.get('gpu_type'):
        raise ValueError(f'{role}: gpu_type is required with a GPU allocation')
    return profile


def _queue_snapshot():
    """Expanded array IDs avoid treating a finished element as still running."""
    checked=subprocess.run(['squeue','--noheader','--array','--user',os.environ.get('USER',''),
        '--format=%i|%j'],text=True,capture_output=True,timeout=60)
    if checked.returncode:
        raise RuntimeError('Cannot safely inspect active jobs: '+checked.stderr)
    rows=[]
    for line in checked.stdout.splitlines():
        if not line.strip():continue
        fields=line.strip().split('|',1)
        if not re.fullmatch(r'\d+(?:_\d+)?',fields[0]):
            raise RuntimeError('Unexpected expanded squeue job ID; refusing unsafe duplicate submission: '+fields[0])
        rows.append((fields[0],fields[1] if len(fields)>1 else ''))
    return rows


def _recover_job_id(intent,queue):
    """Recover an accepted request after client failure; never blindly retry."""
    names={job.split('_',1)[0] for job,name in queue if name==intent['job_name']}
    if not names:
        created=datetime.fromisoformat(intent['created_at']).astimezone().strftime('%Y-%m-%d')
        checked=subprocess.run(['sacct','--noheader','--parsable2','--starttime='+created,
            '--name='+intent['job_name'],'--format=JobID,JobName%128'],
            text=True,capture_output=True,timeout=60)
        if checked.returncode:
            raise RuntimeError('Previous submission outcome is unknown and accounting is unavailable; no duplicate submitted')
        for line in checked.stdout.splitlines():
            fields=line.strip().split('|')
            if len(fields)>1 and fields[1]==intent['job_name']:
                match=re.match(r'^(\d+)(?:_\d+)?(?:\.|$)',fields[0])
                if match:names.add(match[1])
    if len(names)!=1:
        raise RuntimeError('Previous sbatch outcome is not uniquely known for '+intent['job_name']+
            '. No duplicate was submitted; retry after accounting catches up or inspect this exact job name.')
    return names.pop()


def _reconcile_array_history(run,history,queue):
    """Journal acceptance before task receipt updates, making interrupted setup resumable."""
    directory=Path(run)/'array_submissions'
    present={(str(row['task_id']),str(row['job_id'])) for row in history}
    changed=False
    fingerprint=read_json(Path(run)/'design.json')['fingerprint']
    for path in sorted(directory.glob('*.json')) if directory.exists() else []:
        intent=read_json(path)
        if intent.get('schema')!='vl2-array-submission-v1':continue
        if intent.get('run_fingerprint')!=fingerprint:
            raise RuntimeError('Submission journal belongs to a different scientific run: '+str(path))
        mapped={key:intent[key] for key in ('schema','token','job_name','run_fingerprint','phase',
                'role','task_ids','resources','device','created_at')}
        if digest(mapped)!=intent.get('mapping_sha256'):
            raise RuntimeError('Immutable submission mapping changed: '+str(path))
        state=intent.get('state')
        if state in ('submitting','outcome_unknown'):
            job_id=_recover_job_id(intent,queue)
            intent.update(state='submitted',array_job_id=job_id,recovered_at=datetime.now(timezone.utc).isoformat())
            atomic_json(path,intent)
        elif state!='submitted':
            continue
        for index,task_id in enumerate(intent['task_ids']):
            element=str(intent['array_job_id'])+'_'+str(index)
            key=(str(task_id),element)
            if key not in present:
                history.append(dict(task_id=task_id,job_id=element,array_job_id=str(intent['array_job_id']),
                    array_task_id=index,submission_manifest=str(path.relative_to(run)),
                    resources=intent['resources'],submitted_at=intent['created_at']))
                present.add(key);changed=True
    if changed:atomic_json(Path(run)/'submissions.json',history)
    return history


def _array_command(run,role,profile,manifest_path,job_name,count,limit,dependencies):
    command=['sbatch','--parsable','--export=ALL','--chdir='+str(PACKAGE),
        '--job-name='+job_name,'--partition='+profile['partition'],
        '--cpus-per-task='+str(profile['cpus']),'--mem='+str(profile['memory_gib'])+'g',
        '--time='+profile['walltime'],'--array=0-'+str(count-1)+'%'+str(limit),
        '--output='+str(Path(run)/'logs'/(role+'_%A_%a.out')),
        '--error='+str(Path(run)/'logs'/(role+'_%A_%a.err'))]
    gres=['lscratch:'+str(profile['scratch_gib'])]
    if profile.get('gpus'):gres.append('gpu:'+profile['gpu_type']+':'+str(profile['gpus']))
    command.append('--gres='+','.join(gres))
    if dependencies:
        command.append('--dependency=afterany:'+':'.join(dict.fromkeys(map(str,dependencies))))
    return command+[str(PACKAGE/'run_task.sbatch'),str(run),'@'+str(manifest_path),str(PACKAGE)]


def _submit_arrays(run,phase,dry_run):
    run,design=load_design(run)
    resources=read_json(run/'resources.json')
    if phase=='remaining' and resources.get('require_preflight_approval',True):
        approval=read_json(run/'preflight_approval.json') if (run/'preflight_approval.json').exists() else {}
        if approval.get('fingerprint')!=design['fingerprint'] or approval.get('resources_sha256')!=file_hash(run/'resources.json'):
            raise RuntimeError('Review and approve the measured resource preflight, or explicitly configure a project-specific direct-release waiver')
    selected=(set(read_json(run/'preflight_tasks.json')) if phase=='preflight'
              else {task['id'] for task in design['tasks']})
    history_path=run/'submissions.json'
    history=read_json(history_path) if history_path.exists() else []
    queue=[] if dry_run else _queue_snapshot()
    if not dry_run:history=_reconcile_array_history(run,history,queue)
    last={row['task_id']:row for row in history}
    active={job for job,_ in queue}
    def live(row):
        return row is not None and (str(row['job_id']) in active or str(row.get('array_job_id','')) in active)
    initial_gpu_jobs=list(dict.fromkeys(str(row.get('array_job_id',row['job_id']))
        for row in last.values() if live(row) and int(row.get('resources',{}).get('gpus',0))>0))
    tasks={task['id']:task for task in design['tasks']}
    complete={task_id for task_id,task in tasks.items() if result_path(run,task).exists()
              and read_json(result_path(run,task)).get('status')=='completed'}
    pending=[task for task in design['tasks'] if task['id'] in selected and task['id'] not in complete
             and not live(last.get(task['id']))]
    # A resumed failed fit/score must produce a fresh final report, even when
    # the old partial report was already marked completed. Serialize against
    # any active old report, rather than running two writers concurrently.
    refresh_report=any(task['role']!='report' for task in pending)
    if refresh_report:
        for task in design['tasks']:
            if task['role']=='report' and task['id'] in selected:
                complete.discard(task['id'])
                if not any(item['id']==task['id'] for item in pending):pending.append(task)
    commands=[];groups=[];new_tasks=0
    prior_phase_jobs=[]
    max_array=int(resources.get('array_max_tasks',1001))
    if max_array<1:raise ValueError('array_max_tasks must be positive')
    directory=run/'array_submissions'
    interval=float(resources.get('submission_interval_seconds',1.))
    if not math.isfinite(interval) or interval<0:raise ValueError('submission_interval_seconds must be finite and nonnegative')
    # Biowulf permits at most one individual sbatch request per second.
    # Small arrays remove the old 112-request latency without bypassing that rule.
    interval=max(1.,interval)
    for role in ('prepare','fixed','fit','score','report'):
        role_tasks=[task for task in pending if task['role']==role]
        existing_jobs=list(dict.fromkeys(str(last[task['id']].get('array_job_id',last[task['id']]['job_id']))
            for task in design['tasks'] if task['role']==role and live(last.get(task['id']))))
        # A profile split cannot create multiple independent %GPU-cap windows.
        # Chain GPU groups within a role; the role barrier separates fit/score.
        existing_gpu=list(dict.fromkeys(str(last[task['id']].get('array_job_id',last[task['id']]['job_id']))
            for task in design['tasks'] if task['role']==role and live(last.get(task['id']))
            and int(last[task['id']].get('resources',{}).get('gpus',0))>0))
        by_profile={}
        for task in role_tasks:
            profile=_resource_profile(resources,task)
            by_profile.setdefault(digest(profile),(profile,[]))[1].append(task)
        role_jobs=list(existing_jobs);gpu_previous=list(existing_gpu)
        for profile_key,(profile,current) in sorted(by_profile.items()):
            for begin in range(0,len(current),max_array):
                chunk=current[begin:begin+max_array]
                dependencies=list(prior_phase_jobs)
                if role=='report' and refresh_report:
                    dependencies.extend(existing_jobs)
                for task in chunk:
                    for identity in task['dependencies']:
                        if identity in complete:continue
                        previous=last.get(identity)
                        if previous is None:
                            raise RuntimeError('Dependency is neither complete nor submitted: '+identity)
                        dependencies.append(str(previous.get('array_job_id',previous['job_id'])))
                if profile.get('gpus'):
                    # A retry can be submitted while an old score array is
                    # still pending/running. Drain all prior GPU phases first
                    # so its cap cannot stack with this new fit phase.
                    dependencies.extend(initial_gpu_jobs)
                    dependencies.extend(gpu_previous)
                token=uuid.uuid4().hex[:16]
                job_name='vl2-'+role+'-'+token
                manifest_path=directory/(role+'_'+token+'.json')
                payload=dict(schema='vl2-array-submission-v1',token=token,job_name=job_name,
                    run_fingerprint=design['fingerprint'],phase=phase,role=role,
                    task_ids=[task['id'] for task in chunk],resources=profile,
                    device='gpu' if profile.get('gpus') else 'cpu',
                    created_at=datetime.now(timezone.utc).isoformat(),state='ready')
                payload['mapping_sha256']=digest({key:payload[key] for key in
                    ('schema','token','job_name','run_fingerprint','phase','role','task_ids','resources','device','created_at')})
                limit=min(len(chunk),int(resources['gpu_concurrency']) if profile.get('gpus')
                    else int(resources.get('cpu_concurrency',32)))
                if limit<1:raise ValueError('Array concurrency must be positive')
                command=_array_command(run,role,profile,manifest_path,job_name,len(chunk),limit,dependencies)
                commands.append(command)
                print(f"Submitting {role} array {len(groups)+1}: {len(chunk)} tasks, concurrency {limit}, "
                    f"{profile['cpus']} CPUs/task, {profile['memory_gib']} GiB/task",file=sys.stderr,flush=True)
                if dry_run:
                    job_id='DRY_ARRAY_'+str(len(groups)+1)
                else:
                    atomic_json(manifest_path,{**payload,'state':'submitting'})
                    try:
                        job_id=_sbatch(command)
                    except SbatchRejected as error:
                        atomic_json(manifest_path,{**payload,'state':'rejected','error':str(error)})
                        raise
                    except BaseException as error:
                        atomic_json(manifest_path,{**payload,'state':'outcome_unknown','error':str(error)})
                        raise
                    atomic_json(manifest_path,{**payload,'state':'submitted','array_job_id':job_id})
                for index,task in enumerate(chunk):
                    row=dict(task_id=task['id'],job_id=str(job_id)+'_'+str(index),
                        array_job_id=str(job_id),array_task_id=index,
                        submission_manifest=str(manifest_path.relative_to(run)),resources=profile,
                        submitted_at=payload['created_at'])
                    history.append(row);last[task['id']]=row
                if not dry_run:atomic_json(history_path,history)
                groups.append(dict(role=role,job_id=job_id,tasks=len(chunk),resources=profile,
                    concurrency=limit,task_ids=payload['task_ids']))
                new_tasks+=len(chunk);role_jobs.append(job_id)
                if profile.get('gpus'):gpu_previous=[job_id]
                print(f"Accepted {role}: {job_id}; {new_tasks}/{len(pending)} tasks submitted "
                    f"using {len(groups)} scheduler requests",file=sys.stderr,flush=True)
                if not dry_run and interval:time.sleep(interval)
        if role_jobs:prior_phase_jobs=list(dict.fromkeys(role_jobs))
    return dict(run=str(run),phase=phase,submitted=new_tasks,submitted_tasks=new_tasks,
        submitted_arrays=len(groups),dry_run=dry_run,commands=commands,groups=groups,
        account_gpu_limit_recorded=resources.get('account_gpu_limit',56),
        limits_checked_at=resources.get('limits_checked_at'),
        limits_note='Recorded configuration only; this command does not establish fresh batchlim availability.',
        submission_mode='arrays',skipped_completed=sum(task['id'] in complete for task in design['tasks'] if task['id'] in selected),
        skipped_active=sum(live(last.get(task['id'])) for task in design['tasks'] if task['id'] in selected))


def submit(run,phase='remaining',dry_run=False):
    """Fast grouped arrays with visible progress and interruption-safe receipts."""
    run=Path(run).resolve()
    with _submission_lock(run):
        resources=read_json(run/'resources.json')
        mode=resources.get('submission_mode','arrays')
        if mode=='arrays':return _submit_arrays(run,phase,dry_run)
        if mode=='individual':
            if any((run/'array_submissions').glob('*.json')):
                raise RuntimeError('This run already uses immutable array receipts; keep submission_mode=arrays when resuming')
            return _submit_individual(run,phase,dry_run)
        raise ValueError('submission_mode must be arrays or individual')


def update_resources(run,resources_path):
    """Explicit allocation-only revision; never mutates accepted job profiles."""
    run,design=load_design(run)
    replacement=read_json(resources_path)
    if not 1<=int(replacement['gpu_concurrency'])<=int(replacement.get('account_gpu_limit',56)):
        raise ValueError('GPU concurrency exceeds the recorded account limit')
    for task in design['tasks']:_resource_profile(replacement,task)
    with _submission_lock(run):
        queue=_queue_snapshot()
        history=read_json(run/'submissions.json') if (run/'submissions.json').exists() else []
        history=_reconcile_array_history(run,history,queue)
        active={job for job,_ in queue}
        if any(str(row['job_id']) in active or str(row.get('array_job_id','')) in active for row in history):
            raise RuntimeError('Cannot change this run resource policy while its submitted jobs are active')
        previous=read_json(run/'resources.json')
        if replacement.get('run_preflight',True)!=previous.get('run_preflight',True):
            raise ValueError('update-resources revises allocations, not this run preflight policy; '
                             'choose the policy explicitly before initial planning')
        if replacement==previous:
            return dict(run=str(run),changed=False)
        stamp=datetime.now(timezone.utc).isoformat()
        atomic_json(run/'resource_revisions'/(uuid.uuid4().hex+'.json'),
                    dict(changed_at=stamp,previous=previous,replacement=replacement))
        atomic_json(run/'resources.json',replacement)
        approval=run/'preflight_approval.json'
        if approval.exists():
            # Retain the old approval for audit while making it inapplicable.
            value=read_json(approval)
            value['invalidated_at']=stamp
            value['resources_sha256']='invalidated_resource_revision'
            atomic_json(approval,value)
    return dict(run=str(run),changed=True,scientific_results_preserved=True,
                note='Accepted jobs retain their recorded allocations; resource approval must be renewed if required.')


def preflight_report(run):
    run,design=load_design(run)
    ids=read_json(run/'preflight_tasks.json')
    rows=[]
    for task in design['tasks']:
        if task['id'] not in ids: continue
        path=result_path(run,task)
        value=read_json(path) if path.exists() else {}
        recorded=value.get('resources',value.get('resource',{}))
        samples=recorded.get('samples',[])
        peaks=[]
        for sample in samples:
            peaks.extend(float(sample.get(k,0)) for k in ('process_peak_rss_bytes','whole_job_memory_peak_bytes'))
            # A root/WSL cgroup measures unrelated processes. Preserve its raw
            # telemetry but never use it to size an individual Slurm job.
            scope=str(sample.get('cgroup_memory_scope',''))
            if scope not in ('','/sys/fs/cgroup','/sys/fs/cgroup/memory'):
                peaks.append(float(sample.get('cgroup_memory_peak_bytes',0)))
        host=max(peaks+[0.])
        gpu=max([float(sample.get('process_gpu_memory_bytes',0)) for sample in samples]+
            [float(sample.get('jax_device_memory_stats',{}).get('peak_bytes_in_use',0)) for sample in samples]+[0.])
        rows.append(dict(task_id=task['id'],role=task['role'],model=task.get('model'),
            status=value.get('status','missing'),resources=recorded,
            peak_host_gib=host/2**30 if host else None,peak_gpu_gib=gpu/2**30 if gpu else None,
            snapshot_validation=value.get('preflight_snapshot_probe'),
            heldout_snapshot_validation=[dict(index=index,
                history_sha256=item.get('history_sha256'),parameter_sha256=item.get('parameter_sha256'),
                validation=item.get('validation'),checkpoints=len(item.get('checkpoints',[])),
                clipping_diagnostics=item.get('clipping_diagnostics'))
                for index,item in enumerate(value.get('snapshot_indexes',[])) if isinstance(item,dict)],
            audit_gradients=value.get('audit_gradients'),joint_gradient_converged=value.get('joint_gradient_converged'),
            review_flags=value.get('review_flags',[]),
            convergence=value.get('convergence'),training_objective=value.get('training_objective')))
    ready=bool(ids) and all(r['status']=='completed' for r in rows)
    factor=float(read_json(run/'resources.json').get('memory_safety_factor',1.5))
    fitted=[r['peak_host_gib'] for r in rows if r['role']=='fit' and r['peak_host_gib'] is not None]
    measured_by_role={role:max(r['peak_host_gib'] for r in rows if r['role']==role and r['peak_host_gib'] is not None)
        for role in {r['role'] for r in rows} if any(r['role']==role and r['peak_host_gib'] is not None for r in rows)}
    profiled_roles=sorted(measured_by_role)
    unmeasured_roles=sorted({task['role'] for task in design['tasks']}-set(measured_by_role))
    result=dict(run=str(run),ready=ready,preflight_enabled=bool(ids),tasks=rows,
        measured_fit_peak_gib=max(fitted) if fitted else None,
        suggested_fit_memory_gib=math.ceil(max(fitted)*factor) if fitted else None,
        measured_peak_gib_by_role=measured_by_role,
        suggested_memory_gib_by_role={role:math.ceil(peak*factor) for role,peak in measured_by_role.items()},
        profiled_roles=profiled_roles,unmeasured_roles=unmeasured_roles,
        instructions=('Inspect jobhist and jobdata whole-job host peak, VRAM, timings, outputs, convergence and snapshot parity. '
            'Roles with recorded host peaks: '+(', '.join(profiled_roles) or 'none')+'. '
            'Roles still lacking measured peaks: '+(', '.join(unmeasured_roles) or 'none')+'. '
            'Fit and score allocations must each cover their measured peaks with configured headroom; '
            'unprofiled scoring retains the conservative fit allowance. A successful exit alone does not certify the allocation.'))
    atomic_json(run/'preflight_report.json',result)
    return result


def approve_preflight(run,fit_memory_gib=None):
    run,design=load_design(run)
    report=preflight_report(run)
    if not report['ready']: raise RuntimeError('Preflight tasks are incomplete')
    resources=read_json(run/'resources.json')
    requested=int(fit_memory_gib or resources['fit']['memory_gib'])
    measured=report['measured_fit_peak_gib']
    if measured is None:
        raise RuntimeError('No measured fit host peak; inspect jobhist/jobdata before approving')
    if requested < math.ceil(measured*float(resources.get('memory_safety_factor',1.5))):
        raise ValueError('Requested fit RAM lacks the configured safety margin above measured peak')
    if fit_memory_gib is not None:
        if int(fit_memory_gib)<1: raise ValueError('Positive host RAM request required')
        resources['fit']['memory_gib']=int(fit_memory_gib)
        resources['score']['memory_gib']=int(fit_memory_gib)
    if ('score' not in report.get('measured_peak_gib_by_role',{}) and
            int(resources['score']['memory_gib'])<math.ceil(measured*float(resources.get('memory_safety_factor',1.5)))):
        raise ValueError('Unprofiled scoring role must retain the conservative measured-fit RAM allowance')
    factor=float(resources.get('memory_safety_factor',1.5))
    for task in report['tasks']:
        peak=task['peak_host_gib']
        if peak is None: raise RuntimeError(f"No measured host peak for {task['task_id']}")
        profile=dict(resources[task['role']])
        if task['role']=='fit': profile.update(resources.get('fit_by_model',{}).get(task['model'],{}))
        if int(profile['memory_gib'])<math.ceil(peak*factor):
            raise ValueError(f"{task['task_id']}: role/model host RAM lacks the configured safety margin")
    if fit_memory_gib is not None:
        atomic_json(run/'resources.json',resources)
    approval=dict(fingerprint=design['fingerprint'],resources_sha256=file_hash(run/'resources.json'),
        approved_at=datetime.now(timezone.utc).isoformat(),
        note='Explicit user review of recorded resource and numerical diagnostics; resources are not scientific parameters.')
    atomic_json(run/'preflight_approval.json',approval)
    return approval


def prepare_task(run):
    run,design=load_design(run)
    root=Path(design['bundle']['path'])
    metadata=read_json(root/'bundle.json')
    if file_hash(root/'bundle.json')!=design['bundle']['manifest_sha256']:
        raise ValueError('Bundle manifest changed since planning')
    # The compact input layer owns the exact file-checksum schema.
    from vl2_inputs import verify_bundle
    checked=verify_bundle(root)
    from vl2_worker import resource_sample
    result=dict(status='completed',fingerprint=design['fingerprint'],validation=checked,
        resource={'samples':[resource_sample()]})
    atomic_json(run/'prepare_result.json',result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('plan');p.add_argument('--bundle',required=True);p.add_argument('--study',default=str(PACKAGE/'study.json'))
    p.add_argument('--output-root',required=True);p.add_argument('--resources',default=str(PACKAGE/'resources.json'))
    for name in ('status','preflight-report','collect'):
        p=sub.add_parser(name);p.add_argument('--run',required=True)
    p=sub.add_parser('submit');p.add_argument('--run',required=True);p.add_argument('--phase',choices=('preflight','remaining'),default='remaining');p.add_argument('--dry-run',action='store_true')
    p=sub.add_parser('approve-preflight');p.add_argument('--run',required=True);p.add_argument('--fit-memory-gib',type=int)
    p=sub.add_parser('update-resources');p.add_argument('--run',required=True);p.add_argument('--resources',required=True)
    p=sub.add_parser('worker');p.add_argument('--run',required=True);p.add_argument('--task-id',required=True);p.add_argument('--device',choices=('cpu','gpu'))
    args=parser.parse_args(argv)
    if args.command=='plan': result=plan(args.bundle,args.study,args.output_root,args.resources)
    elif args.command=='status': result=status(args.run)
    elif args.command=='submit': result=submit(args.run,args.phase,args.dry_run)
    elif args.command=='preflight-report': result=preflight_report(args.run)
    elif args.command=='approve-preflight': result=approve_preflight(args.run,args.fit_memory_gib)
    elif args.command=='update-resources': result=update_resources(args.run,args.resources)
    elif args.command=='collect':
        from vl2_reports import collect
        result=collect(args.run)
    else:
        run,design=load_design(args.run)
        task=next(t for t in design['tasks'] if t['id']==args.task_id)
        if task['role'] in ('fixed','fit','score'):
            from vl2_worker import blocked_result,check_task_result
            completed=check_task_result(run,design,task)
            if completed is not None:
                print(json.dumps(completed,indent=2,allow_nan=False,default=str))
                return 0
        if task['role']!='report':
            invalid=[]
            for identity in task['dependencies']:
                prerequisite=next(t for t in design['tasks'] if t['id']==identity)
                path=result_path(run,prerequisite)
                if not path.exists() or read_json(path).get('status')!='completed': invalid.append(identity)
            if invalid:
                atomic_json(result_path(run,task),blocked_result(design,task,invalid))
                raise RuntimeError('Prerequisite outputs unavailable: '+', '.join(invalid))
        if task['role']=='prepare': result=prepare_task(run)
        elif task['role']=='report':
            from vl2_reports import collect
            result=collect(run)
        else:
            from vl2_worker import run_task
            result=run_task(run,args.task_id,device=args.device)
    print(json.dumps(result,indent=2,allow_nan=False,default=str))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
