"""Scheduler-only tests: no SSH, Slurm, MATLAB, numerical fits, or GPU."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest


ROOT=Path(__file__).resolve().parents[1]


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


cluster=module('vl2_cluster_arrays_test',ROOT/'runtime'/'vl2_cluster.py')
resolver=module('vl2_array_resolver_test',ROOT/'runtime'/'vl2_array_worker.py')


@pytest.fixture
def planned(tmp_path,monkeypatch):
    bundle=tmp_path/'input';bundle.mkdir()
    rows=[dict(session_id=f'lychee_s{i}',animal='lychee',n_rows=i*100)
          for i in range(1,6)]
    names=[row['session_id'] for row in rows]
    folds=[dict(animal='lychee',fold=i,test_sessions=[names[i-1]],
                train_sessions=[sid for sid in names if sid!=names[i-1]])
           for i in range(1,6)]
    study=dict(models=list(cluster.FIXED+cluster.LEARNERS),n_folds=5,n_starts=3,
               seed=2026,cv_unit='session',fit_by_animal=True,sg_persistence_sec=10.)
    cluster.atomic_json(bundle/'bundle.json',dict(fingerprint='fake_input_v1',sessions=rows,
                                                 folds=folds,config=dict(seed=2026)))
    profile=dict(partition='norm',cpus=2,memory_gib=4,scratch_gib=5,walltime='04:00:00')
    gpu={**profile,'partition':'gpu','cpus':8,'memory_gib':8,'gpus':1,'gpu_type':'a100'}
    resources=dict(prepare=profile,fixed={**profile,'cpus':4,'memory_gib':6},
                   fit=gpu,score=gpu,report=profile,gpu_concurrency=56,account_gpu_limit=56,
                   cpu_concurrency=32,array_max_tasks=1001,submission_mode='arrays',
                   run_preflight=False,require_preflight_approval=False,
                   submission_interval_seconds=0)
    study_path=tmp_path/'study.json';resource_path=tmp_path/'resources.json'
    cluster.atomic_json(study_path,study);cluster.atomic_json(resource_path,resources)
    result=cluster.plan(bundle,study_path,tmp_path/'runs',resource_path)
    run=Path(result['run'])
    calls=[]
    def sbatch(command):
        calls.append(command)
        return str(7000+len(calls))
    monkeypatch.setattr(cluster,'_queue_snapshot',lambda:[])
    monkeypatch.setattr(cluster,'_sbatch',sbatch)
    sleeps=[]
    monkeypatch.setattr(cluster.time,'sleep',sleeps.append)
    return SimpleNamespace(run=run,bundle=bundle,study_path=study_path,resource_path=resource_path,
                           resources=resources,study=study,calls=calls,result=result,sleeps=sleeps)


def manifests(run):
    return [cluster.read_json(path) for path in (run/'array_submissions').glob('*.json')]


def completed(run,task):
    cluster.atomic_json(cluster.result_path(run,task),dict(status='completed'))


def test_112_scientific_tasks_use_five_requests(planned,capsys):
    p=planned
    result=cluster.submit(p.run)
    assert p.result['total_jobs']==112
    assert result['submitted_tasks']==112
    assert result['submitted_arrays']==5
    assert len(p.calls)==5
    assert [group['role'] for group in result['groups']]==['prepare','fixed','fit','score','report']
    assert '--array=0-74%56' in p.calls[2]
    assert '--array=0-24%25' in p.calls[3]
    for index in range(1,5):
        dependency=next(arg for arg in p.calls[index] if arg.startswith('--dependency='))
        assert str(7000+index) in dependency
    assert len(cluster.read_json(p.run/'submissions.json'))==112
    assert len(p.sleeps)==5 and min(p.sleeps)>=1
    captured=capsys.readouterr()
    assert not captured.out
    assert '112/112 tasks submitted' in captured.err
    assert result['limits_checked_at'] is None


def test_all_elements_resolve_and_mapping_is_immutable(planned):
    p=planned;cluster.submit(p.run)
    for path in (p.run/'array_submissions').glob('*.json'):
        value=cluster.read_json(path)
        for index,identity in enumerate(value['task_ids']):
            assert resolver.resolve(p.run,path,index)==(identity,value['device'])
        with pytest.raises(IndexError):resolver.resolve(p.run,path,len(value['task_ids']))
    path=next((p.run/'array_submissions').glob('*.json'))
    value=cluster.read_json(path);value['task_ids'][0]='fake'
    cluster.atomic_json(path,value)
    with pytest.raises(ValueError,match='changed'):resolver.resolve(p.run,path,0)


def test_resume_active_elements_never_duplicates(planned,monkeypatch):
    p=planned;cluster.submit(p.run)
    history=cluster.read_json(p.run/'submissions.json')
    monkeypatch.setattr(cluster,'_queue_snapshot',lambda:[(row['job_id'],'job') for row in history])
    assert cluster.submit(p.run)['submitted_tasks']==0
    assert len(p.calls)==5


def test_resume_complete_skips_all(planned):
    p=planned;cluster.submit(p.run)
    for task in cluster.read_json(p.run/'design.json')['tasks']:completed(p.run,task)
    assert cluster.submit(p.run)['submitted_arrays']==0
    assert len(p.calls)==5


def test_only_failed_elements_and_report_are_resubmitted(planned):
    p=planned;cluster.submit(p.run)
    tasks=cluster.read_json(p.run/'design.json')['tasks']
    failed=next(task for task in tasks if task['role']=='fit')
    score=next(task for task in tasks if failed['id'] in task['dependencies'])
    for task in tasks:
        if task['id'] not in (failed['id'],score['id']):completed(p.run,task)
    result=cluster.submit(p.run)
    assert result['submitted_tasks']==3
    assert [group['role'] for group in result['groups']]==['fit','score','report']
    assert result['groups'][0]['task_ids']==[failed['id']]


def test_resource_groups_keep_single_global_gpu_window(planned):
    p=planned
    resource=cluster.read_json(p.run/'resources.json')
    resource['fit_by_model']={'dual_timescale':dict(cpus=4,memory_gib=12)}
    cluster.atomic_json(p.run/'resources.json',resource)
    result=cluster.submit(p.run)
    fits=[(command,group) for command,group in zip(result['commands'],result['groups']) if group['role']=='fit']
    assert len(fits)==2
    first,second=fits
    assert first[1]['job_id'] in next(arg for arg in second[0] if arg.startswith('--dependency='))
    assert {group['resources']['memory_gib'] for _,group in fits}=={8,12}
    assert {group['resources']['cpus'] for _,group in fits}=={4,8}
    score=next(command for command,group in zip(result['commands'],result['groups']) if group['role']=='score')
    assert all(group['job_id'] in next(arg for arg in score if arg.startswith('--dependency=')) for _,group in fits)


def test_large_groups_are_chunked_with_gpu_barriers(planned):
    p=planned
    resources=cluster.read_json(p.run/'resources.json');resources['array_max_tasks']=40
    cluster.atomic_json(p.run/'resources.json',resources)
    result=cluster.submit(p.run)
    fits=[(command,group) for command,group in zip(result['commands'],result['groups']) if group['role']=='fit']
    assert [group['tasks'] for _,group in fits]==[40,35]
    assert fits[0][1]['job_id'] in next(arg for arg in fits[1][0] if arg.startswith('--dependency='))


def test_gpu_retry_does_not_overlap_active_old_score_phase(planned,monkeypatch):
    p=planned;initial=cluster.submit(p.run)
    tasks=cluster.read_json(p.run/'design.json')['tasks']
    failed=next(task for task in tasks if task['role']=='fit')
    for task in tasks:
        if task['id']!=failed['id'] and task['role'] not in ('score','report'):completed(p.run,task)
    history=cluster.read_json(p.run/'submissions.json')
    active=[row for row in history if row['task_id'].endswith('_score')]
    monkeypatch.setattr(cluster,'_queue_snapshot',lambda:[(row['job_id'],'old-score') for row in active])
    result=cluster.submit(p.run)
    fit=next(command for command,group in zip(result['commands'],result['groups']) if group['role']=='fit')
    old_score=next(group['job_id'] for group in initial['groups'] if group['role']=='score')
    assert old_score in next(arg for arg in fit if arg.startswith('--dependency='))


def test_array_run_cannot_switch_to_unsafe_legacy_receipts(planned):
    p=planned;cluster.submit(p.run)
    resources=cluster.read_json(p.run/'resources.json');resources['submission_mode']='individual'
    cluster.atomic_json(p.run/'resources.json',resources)
    with pytest.raises(RuntimeError,match='keep submission_mode=arrays'):cluster.submit(p.run)


def test_explicit_rejection_retains_prior_acceptance_and_can_retry(planned,monkeypatch):
    p=planned
    def reject_second(command):
        p.calls.append(command)
        if len(p.calls)==2:raise cluster.SbatchRejected('allocation rejected')
        return str(7000+len(p.calls))
    monkeypatch.setattr(cluster,'_sbatch',reject_second)
    with pytest.raises(cluster.SbatchRejected):cluster.submit(p.run)
    assert len(cluster.read_json(p.run/'submissions.json'))==1
    assert sorted(value['state'] for value in manifests(p.run))==['rejected','submitted']
    result=cluster.submit(p.run)
    # In the mock the accepted prepare is no longer active or completed, so
    # a deliberate retry is allowed; a rejected intent does not block recovery.
    assert result['submitted_arrays']==5


def test_ambiguous_acceptance_is_recovered_by_unique_name(planned,monkeypatch):
    p=planned
    def timeout(command):raise subprocess.TimeoutExpired(command,120)
    monkeypatch.setattr(cluster,'_sbatch',timeout)
    with pytest.raises(subprocess.TimeoutExpired):cluster.submit(p.run)
    intent=manifests(p.run)[0]
    assert intent['state']=='outcome_unknown'
    monkeypatch.setattr(cluster,'_queue_snapshot',lambda:[('7999_0',intent['job_name'])])
    def accepted(command):p.calls.append(command);return str(8000+len(p.calls))
    monkeypatch.setattr(cluster,'_sbatch',accepted)
    result=cluster.submit(p.run)
    assert result['submitted_tasks']==111 and result['submitted_arrays']==4
    assert not any(group['role']=='prepare' for group in result['groups'])
    assert cluster.read_json(p.run/'submissions.json')[0]['job_id']=='7999_0'


def test_unresolved_acceptance_fails_closed(planned,monkeypatch):
    p=planned
    monkeypatch.setattr(cluster,'_sbatch',lambda command:(_ for _ in ()).throw(subprocess.TimeoutExpired(command,120)))
    with pytest.raises(subprocess.TimeoutExpired):cluster.submit(p.run)
    monkeypatch.setattr(cluster.subprocess,'run',lambda *args,**kwargs:SimpleNamespace(returncode=0,stdout='',stderr=''))
    called=[];monkeypatch.setattr(cluster,'_sbatch',called.append)
    with pytest.raises(RuntimeError,match='not uniquely known'):cluster.submit(p.run)
    assert called==[]


def test_accepted_journal_repairs_receipt_write_gap(planned,monkeypatch):
    p=planned
    original=cluster.atomic_json
    def interrupt(path,value):
        if Path(path).name=='submissions.json':raise OSError('client disconnected before receipt update')
        original(path,value)
    monkeypatch.setattr(cluster,'atomic_json',interrupt)
    with pytest.raises(OSError):cluster.submit(p.run)
    intent=manifests(p.run)[0]
    assert intent['state']=='submitted'
    monkeypatch.setattr(cluster,'atomic_json',original)
    monkeypatch.setattr(cluster,'_queue_snapshot',lambda:[(intent['array_job_id']+'_0',intent['job_name'])])
    assert cluster.submit(p.run)['submitted_tasks']==111
    assert len(p.calls)==5


def test_exclusive_submission_lock(planned):
    with cluster._submission_lock(planned.run):
        with pytest.raises(RuntimeError,match='Another submission'):cluster.submit(planned.run)


def test_subsets_require_explicit_training_reference(planned):
    p=planned
    study={**p.study,'models':['no_learning','pearce_hall']}
    cluster.atomic_json(p.study_path,study)
    output=cluster.plan(p.bundle,p.study_path,p.run.parent,p.resource_path)
    assert output['total_jobs']==27  # prepare + 5 baseline + 15 starts + 5 scores + report
    cluster.atomic_json(p.study_path,{**study,'models':['pearce_hall']})
    with pytest.raises(ValueError,match='require no_learning'):
        cluster.plan(p.bundle,p.study_path,p.run.parent,p.resource_path)


def test_resource_changes_are_explicit_and_invalidate_approval(planned,monkeypatch):
    p=planned
    before=cluster.read_json(p.run/'design.json')
    changed={**p.resources,'fit':{**p.resources['fit'],'memory_gib':10}}
    cluster.atomic_json(p.resource_path,changed)
    with pytest.raises(ValueError,match='update-resources'):
        cluster.plan(p.bundle,p.study_path,p.run.parent,p.resource_path)
    cluster.atomic_json(p.run/'preflight_approval.json',dict(resources_sha256='approved'))
    assert cluster.update_resources(p.run,p.resource_path)['changed']
    assert cluster.read_json(p.run/'design.json')==before
    assert cluster.read_json(p.run/'resources.json')['fit']['memory_gib']==10
    assert cluster.read_json(p.run/'preflight_approval.json')['resources_sha256'].startswith('invalidated')
    cluster.submit(p.run)
    history=cluster.read_json(p.run/'submissions.json')
    monkeypatch.setattr(cluster,'_queue_snapshot',lambda:[(row['job_id'],'job') for row in history])
    with pytest.raises(RuntimeError,match='active'):cluster.update_resources(p.run,p.resource_path)


def test_preflight_required_until_matching_profile_approved(planned):
    p=planned
    resource=cluster.read_json(p.run/'resources.json');resource['require_preflight_approval']=True
    cluster.atomic_json(p.run/'resources.json',resource)
    with pytest.raises(RuntimeError,match='preflight'):cluster.submit(p.run)
    design=cluster.read_json(p.run/'design.json')
    cluster.atomic_json(p.run/'preflight_approval.json',dict(fingerprint=design['fingerprint'],
                       resources_sha256=cluster.file_hash(p.run/'resources.json')))
    assert cluster.submit(p.run)['submitted_arrays']==5


def test_fresh_preflight_uses_largest_animal_training_fold(planned):
    p=planned
    metadata=cluster.read_json(p.bundle/'bundle.json')
    other=[]
    for row in metadata['sessions']:
        other.append({**row,'animal':'kaki','session_id':row['session_id'].replace('lychee','kaki'),'n_rows':10})
    metadata['sessions']+=other
    metadata['folds'] += [{**row,'animal':'kaki',
        'test_sessions':[sid.replace('lychee','kaki') for sid in row['test_sessions']],
        'train_sessions':[sid.replace('lychee','kaki') for sid in row['train_sessions']]}
        for row in list(metadata['folds'])]
    metadata['fingerprint']='two_animals'
    cluster.atomic_json(p.bundle/'bundle.json',metadata)
    cluster.atomic_json(p.resource_path,{**p.resources,'run_preflight':True,'require_preflight_approval':True})
    result=cluster.plan(p.bundle,p.study_path,p.run.parent,p.resource_path)
    ids=cluster.read_json(Path(result['run'])/'preflight_tasks.json')
    assert any(identity.startswith('lychee_') for identity in ids)
    assert not any(identity.startswith('kaki_') for identity in ids)


def test_dry_run_does_not_create_submission_receipts(planned):
    result=cluster.submit(planned.run,dry_run=True)
    assert result['submitted_arrays']==5
    assert not (planned.run/'submissions.json').exists()
    assert not (planned.run/'array_submissions').exists()
    assert planned.calls==[]
