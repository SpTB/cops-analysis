"""Portable login-node launcher checks with fake data and a mocked scheduler."""
from __future__ import annotations

import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest


RUNTIME=Path(__file__).resolve().parents[1]/'runtime'
sys.path.insert(0,str(RUNTIME))
import vl2_launch as launcher

cluster=launcher.cluster


@pytest.fixture
def delivery(tmp_path,monkeypatch):
    package=tmp_path/'code';package.mkdir()
    for filename in ('vl2_cluster.py','vl2_launch.py','launch.sh'):
        shutil.copy2(RUNTIME/filename,package/filename)
    bundle=tmp_path/'portable';bundle.mkdir()
    names=[f'lychee_s{i}' for i in range(5)]
    metadata=dict(bundle_id='abc123',sessions=[dict(animal='lychee',session_id=sid,n_rows=10) for sid in names],
        folds=[dict(animal='lychee',fold=i+1,test_sessions=[sid],train_sessions=[s for s in names if s!=sid])
               for i,sid in enumerate(names)],config=dict(engine='numpy',seed=2026))
    cluster.atomic_json(bundle/'bundle.json',metadata)
    reference=dict(bundle_id='abc123',manifest_sha256=cluster.file_hash(bundle/'bundle.json'),
                   archive_name='inputs.tar.gz',archive_top_directory='portable',remote_bundle=None)
    cluster.atomic_json(package/'input_ref.json',reference)
    cluster.atomic_json(package/'study.json',dict(models=['no_learning','ideal_observer'],n_folds=5,
        n_starts=3,cv_unit='session',fit_by_animal=True,seed=2026,engine='jax'))
    profile=dict(partition='norm',cpus=2,memory_gib=4,scratch_gib=5,walltime='01:00:00')
    resource=dict(prepare=profile,fixed=profile,fit=profile,score=profile,report=profile,
                  gpu_concurrency=56,run_preflight=True,require_preflight_approval=True)
    cluster.atomic_json(package/'resources.json',resource)
    uploads=tmp_path/'uploads';uploads.mkdir()
    with tarfile.open(uploads/reference['archive_name'],'w:gz') as stream:stream.add(bundle,arcname='portable')
    monkeypatch.setattr(cluster,'PACKAGE',package)
    return SimpleNamespace(package=package,bundle=bundle,reference=reference,uploads=uploads,
        input_root=tmp_path/'inputs',output_root=tmp_path/'runs',resources=resource)


def test_extracts_once_and_lightweight_plan_can_use_numpy_inputs_jax_fits(delivery,monkeypatch,capsys):
    d=delivery
    result=launcher.launch(input_root=d.input_root,archives=d.uploads,output_root=d.output_root,
                           package=d.package,plan_only=True)
    assert result['total_jobs']==12
    target=d.input_root/'abc123'
    assert target.is_dir()
    assert cluster.read_json(d.package/'launch_state.json')['run']==result['run']
    monkeypatch.setattr(launcher,'_extract_archive',lambda *_:pytest.fail('existing bundle re-extracted'))
    again=launcher.launch(input_root=d.input_root,archives=d.uploads,output_root=d.output_root,
                          package=d.package,plan_only=True)
    assert again['run']==result['run']
    captured=capsys.readouterr()
    assert not captured.out
    assert 'Extracting uploaded inputs once' in captured.err
    assert 'Reusing content-addressed inputs' in captured.err


def test_remote_or_explicit_bundle_needs_no_archive(delivery):
    d=delivery
    remote={**d.reference,'remote_bundle':str(d.bundle)}
    assert launcher.resolve_bundle(remote,d.input_root)==d.bundle
    assert launcher.resolve_bundle(d.reference,d.input_root,explicit_bundle=d.bundle)==d.bundle
    assert not d.input_root.exists()


def test_missing_upload_has_actionable_filename(delivery):
    d=delivery
    with pytest.raises(FileNotFoundError,match='Upload the input archive first'):
        launcher.resolve_bundle(d.reference,d.input_root,d.uploads/'missing')


def test_manifest_mismatch_cannot_silently_replace_cached_inputs(delivery):
    d=delivery
    target=d.input_root/'abc123';target.mkdir(parents=True)
    cluster.atomic_json(target/'bundle.json',{'bundle_id':'wrong'})
    with pytest.raises(ValueError,match='SHA256'):
        launcher.resolve_bundle(d.reference,d.input_root,d.uploads)
    assert cluster.read_json(target/'bundle.json')['bundle_id']=='wrong'


@pytest.mark.parametrize('name,kind',[
    ('../escape','file'),('/absolute/escape','file'),('portable/../../escape','file'),
    ('other/file','file'),('portable/link','symlink'),('portable/hard','hardlink'),
    ('portable/evil\\path','file')])
def test_archive_rejects_traversal_links_and_wrong_root(delivery,tmp_path,name,kind):
    archive=tmp_path/'malicious.tar.gz'
    with tarfile.open(archive,'w:gz') as stream:
        item=tarfile.TarInfo(name)
        if kind in ('symlink','hardlink'):
            item.type=tarfile.SYMTYPE if kind=='symlink' else tarfile.LNKTYPE
            item.linkname='../escape'
            stream.addfile(item)
        else:
            payload=b'bad';item.size=len(payload);stream.addfile(item,io.BytesIO(payload))
    destination=tmp_path/'stage';destination.mkdir()
    with pytest.raises(ValueError):launcher._extract_archive(archive,destination,'portable')
    assert not (tmp_path/'escape').exists()


def test_corrupt_upload_leaves_no_published_partial_bundle(delivery):
    d=delivery
    with tarfile.open(d.uploads/d.reference['archive_name'],'w:gz') as stream:
        item=tarfile.TarInfo('portable/bundle.json');value=b'{}';item.size=len(value)
        stream.addfile(item,io.BytesIO(value))
    with pytest.raises(ValueError,match='SHA256'):
        launcher.resolve_bundle(d.reference,d.input_root,d.uploads)
    assert not (d.input_root/'abc123').exists()
    assert not list(d.input_root.glob('.vl2-input-pending-*'))


def test_default_preflight_direct_project_and_explicit_remaining(delivery,monkeypatch):
    d=delivery;phases=[]
    monkeypatch.setattr(launcher,'_account_snapshot',lambda run,resources:
                        dict(checked_at='mock_fresh',gpu_partition_limit=56))
    monkeypatch.setattr(cluster,'submit',lambda run,phase: phases.append(phase) or
                        dict(run=str(run),phase=phase,submitted_arrays=3,submitted_tasks=3))
    options=dict(input_root=d.input_root,archives=d.uploads,output_root=d.output_root,package=d.package)
    assert launcher.launch(**options)['action']=='submitted'
    assert phases==['preflight']
    launcher.launch(**options,remaining=True)
    assert phases==['preflight','remaining']
    # A direct release is an explicit project resource policy, not a launcher
    # default inherited from the currently running Kaki batch.
    cluster.atomic_json(d.package/'resources.json',{**d.resources,'run_preflight':False,
                                                  'require_preflight_approval':False})
    # This is a new output namespace; a resource-only override of an existing
    # planned run must instead go through update-resources.
    options['output_root']=d.output_root/'direct'
    launcher.launch(**options)
    assert phases[-1]=='remaining'


def test_report_and_approval_do_not_submit_implicitly(delivery,monkeypatch):
    d=delivery
    monkeypatch.setattr(cluster,'submit',lambda *_args,**_kwargs:pytest.fail('unexpected submission'))
    monkeypatch.setattr(cluster,'preflight_report',lambda run:dict(run=str(run),ready=True))
    monkeypatch.setattr(cluster,'approve_preflight',lambda run,ram:dict(approved=True,ram=ram))
    options=dict(input_root=d.input_root,archives=d.uploads,output_root=d.output_root,package=d.package)
    assert launcher.launch(**options,preflight_report=True)['ready']
    assert launcher.launch(**options,approve=True,fit_memory_gib=6)['approval']['ram']==6


def test_explicit_run_allocation_revision_survives_future_launch(delivery):
    d=delivery
    options=dict(input_root=d.input_root,archives=d.uploads,output_root=d.output_root,
                 package=d.package,plan_only=True)
    initial=launcher.launch(**options)
    run=Path(initial['run'])
    revised=cluster.read_json(run/'resources.json')
    revised['fit']={**revised['fit'],'memory_gib':6}
    cluster.atomic_json(run/'resources.json',revised)
    assert launcher.launch(**options)['run']==initial['run']
    assert cluster.read_json(run/'resources.json')['fit']['memory_gib']==6
    # A changed immutable delivery request is not silently ignored.
    cluster.atomic_json(d.package/'resources.json',{**d.resources,'cpu_concurrency':7})
    with pytest.raises(ValueError,match='update-resources'):launcher.launch(**options)


def test_fresh_cli_plan_is_json_and_imports_no_numerical_packages(delivery):
    d=delivery
    # The delivery can launch independently of the repository/package path.
    result=subprocess.run([sys.executable,'-B',str(d.package/'vl2_launch.py'),
        '--input-root',str(d.input_root),'--archives',str(d.uploads),
        '--output-root',str(d.output_root),'--plan-only'],text=True,capture_output=True,timeout=30)
    assert result.returncode==0,result.stderr
    assert json.loads(result.stdout)['action']=='planned'
    assert 'Run ready:' in result.stderr
    source=(d.package/'vl2_launch.py').read_text()
    assert 'import jax' not in source and 'import numpy' not in source and 'import pandas' not in source


def test_account_snapshot_records_fresh_limits_and_other_gpu_allocations(delivery,monkeypatch):
    d=delivery;run=d.output_root;run.mkdir()
    calls=[]
    def command(args,**kwargs):
        calls.append(args)
        assert kwargs['timeout']==15
        text=('gpu 02:00:00 10-00:00:00 1008 56 GPUs\ngpuh200 02:00:00 1-00:00:00 384 8 GPUs\n'
              if args[0]=='batchlim' else '123_1|gpu|RUNNING|gres/gpu:a100:1\n124|norm|RUNNING|N/A\n')
        return SimpleNamespace(returncode=0,stdout=text,stderr='')
    monkeypatch.setattr(launcher.subprocess,'run',command)
    value=launcher._account_snapshot(run,d.resources)
    assert value['passed'] and value['gpu_partition_limit']==56
    assert value['active_gpus_observed']==1
    assert [call[0] for call in calls]==['batchlim','squeue']
    assert cluster.read_json(run/'account_snapshot.json')==value


@pytest.mark.parametrize('text',[
    'gpu 02:00:00 10-00:00:00 1008 8 GPUs\n',
    'gpuh200 02:00:00 1-00:00:00 384 8 GPUs\n',
    'gpu unavailable\n'])
def test_unverified_or_smaller_account_limit_fails_before_submit(delivery,monkeypatch,text):
    d=delivery;run=d.output_root;run.mkdir()
    monkeypatch.setattr(launcher.subprocess,'run',lambda args,**kwargs:
                        SimpleNamespace(returncode=0,stdout=text if args[0]=='batchlim' else '',stderr=''))
    with pytest.raises(RuntimeError,match='before submission'):launcher._account_snapshot(run,d.resources)
    assert cluster.read_json(run/'account_snapshot.json')['passed'] is False
