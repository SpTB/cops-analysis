#!/usr/bin/env python3
"""Lightweight resumable entry point for one immutable VL2 delivery."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

import vl2_cluster as cluster


PACKAGE=Path(__file__).resolve().parent


def progress(message):
    print(message,file=sys.stderr,flush=True)


def _path(value):
    return Path(os.path.expandvars(os.path.expanduser(str(value)))).resolve()


def _account_snapshot(run,resources):
    """Fresh scheduling limits and allocations, never inferred from old emails."""
    snapshot=dict(checked_at=datetime.now(timezone.utc).isoformat(),
                  configured_gpu_concurrency=int(resources['gpu_concurrency']),passed=False)
    path=Path(run)/'account_snapshot.json'
    try:
        limits=subprocess.run(['batchlim'],text=True,capture_output=True,timeout=15)
        snapshot['batchlim_stdout']=limits.stdout
        snapshot['batchlim_stderr']=limits.stderr
        if limits.returncode:raise RuntimeError('batchlim failed: '+limits.stderr.strip())
        gpu_line=next((line for line in limits.stdout.splitlines() if re.match(r'^\s*gpu\s',line)),None)
        match=re.search(r'\b(\d+)\s+GPUs\b',gpu_line or '',re.IGNORECASE)
        if match is None:
            raise RuntimeError('Could not parse the gpu partition per-user GPU limit from fresh batchlim output')
        snapshot['gpu_partition_limit']=int(match[1])
        snapshot['gpu_partition_line']=gpu_line
        queue=subprocess.run(['squeue','--noheader','--array','--user',os.environ.get('USER',''),
            '--format=%i|%P|%T|%b'],text=True,capture_output=True,timeout=15)
        snapshot['squeue_stdout']=queue.stdout
        snapshot['squeue_stderr']=queue.stderr
        if queue.returncode:raise RuntimeError('Could not inspect existing account allocations: '+queue.stderr.strip())
        snapshot['active_gpu_allocations']=[]
        for line in queue.stdout.splitlines():
            fields=line.strip().split('|',3)
            if len(fields)!=4:continue
            if fields[2] not in ('RUNNING','COMPLETING','CONFIGURING','R','CG','CF'):continue
            gpu=re.search(r'\bgpu(?::[A-Za-z0-9_-]+)?:(\d+)\b',fields[3])
            if gpu:
                snapshot['active_gpu_allocations'].append(dict(job_id=fields[0],partition=fields[1],
                    state=fields[2],requested_gpus=int(gpu[1]),tres=fields[3]))
        snapshot['active_gpus_observed']=sum(row['requested_gpus'] for row in snapshot['active_gpu_allocations'])
        if int(resources['gpu_concurrency'])>snapshot['gpu_partition_limit']:
            raise RuntimeError(f"Configured GPU concurrency {resources['gpu_concurrency']} exceeds the fresh "
                f"gpu partition limit {snapshot['gpu_partition_limit']}; revise the explicit resource profile")
        snapshot['passed']=True
        if snapshot['active_gpus_observed']:
            progress(f"Existing account allocations include {snapshot['active_gpus_observed']} GPUs; "
                     'Slurm enforces the shared account limit, so this batch may wait for capacity.')
        progress(f"Fresh batchlim checked: gpu user limit {snapshot['gpu_partition_limit']}; "
                 f"configured concurrency {resources['gpu_concurrency']}")
    except Exception as error:
        snapshot['error']=str(error)
        cluster.atomic_json(path,snapshot)
        raise RuntimeError('Fresh account-resource check failed before submission: '+str(error)+
                           '. See '+str(path)) from error
    cluster.atomic_json(path,snapshot)
    return snapshot


def validate_manifest(bundle,reference):
    """Small manifest check only; the prepare task checks every numeric file."""
    bundle=_path(bundle)
    path=bundle/'bundle.json'
    if not path.is_file():raise FileNotFoundError('Input bundle manifest is missing: '+str(path))
    if cluster.file_hash(path)!=reference['manifest_sha256']:
        raise ValueError('Input bundle manifest SHA256 differs from this immutable delivery: '+str(path))
    metadata=cluster.read_json(path)
    identity=metadata.get('bundle_id',metadata.get('fingerprint'))
    if identity!=reference['bundle_id']:
        raise ValueError('Input bundle identity differs from this delivery')
    return bundle


def _extract_archive(archive,destination,top_directory):
    """Extract regular files/directories only, beneath exactly one expected root."""
    if not top_directory or PurePosixPath(top_directory).name!=top_directory or '\\' in top_directory:
        raise ValueError('Archive top directory must be one ordinary directory name')
    seen=set()
    with tarfile.open(archive,'r:gz') as stream:
        for member in stream:
            name=PurePosixPath(member.name)
            if (name.is_absolute() or not name.parts or '..' in name.parts or '\\' in member.name
                    or name.parts[0]!=top_directory or member.name in seen):
                raise ValueError('Unsafe or duplicate input archive path: '+member.name)
            seen.add(member.name)
            if not member.isdir() and not member.isfile():
                raise ValueError('Input archives cannot contain links/devices: '+member.name)
            target=destination.joinpath(*name.parts)
            if not target.resolve().is_relative_to(destination.resolve()):
                raise ValueError('Input archive path escapes its staging directory')
            if member.isdir():target.mkdir(parents=True,exist_ok=True)
            else:
                target.parent.mkdir(parents=True,exist_ok=True)
                source=stream.extractfile(member)
                if source is None:raise ValueError('Unreadable archive member: '+member.name)
                with source,target.open('xb') as output:shutil.copyfileobj(source,output,1024*1024)


def resolve_bundle(reference,input_root,archives=None,explicit_bundle=None):
    if not re.fullmatch(r'[A-Za-z0-9_-]+',str(reference.get('bundle_id',''))):
        raise ValueError('Invalid content-addressed input bundle ID')
    if not re.fullmatch(r'[0-9a-fA-F]{64}',str(reference.get('manifest_sha256',''))):
        raise ValueError('Input reference needs its immutable manifest SHA256')
    if explicit_bundle:
        progress('Checking explicitly selected input manifest')
        return validate_manifest(explicit_bundle,reference)
    remote=reference.get('remote_bundle')
    if remote and _path(remote).exists():
        progress('Reusing existing remote input bundle')
        return validate_manifest(remote,reference)
    input_root=_path(input_root)
    target=input_root/reference['bundle_id']
    if target.exists():
        progress('Reusing content-addressed inputs '+reference['bundle_id'][:16])
        return validate_manifest(target,reference)
    archive_name=reference.get('archive_name','')
    if not archive_name or Path(archive_name).name!=archive_name or '\\' in archive_name:
        raise ValueError('Input archive name must be a filename, not a path')
    if archives is None:
        raise FileNotFoundError('Inputs are not present. Pass --archives with the uploaded input archive directory.')
    archive=_path(archives)/archive_name
    if not archive.is_file():
        raise FileNotFoundError('Upload the input archive first: '+str(archive))
    input_root.mkdir(parents=True,exist_ok=True)
    lock_root=input_root/'.locks'/reference['bundle_id'];lock_root.mkdir(parents=True,exist_ok=True)
    with cluster._submission_lock(lock_root):
        if target.exists():return validate_manifest(target,reference)
        progress('Extracting uploaded inputs once: '+archive.name)
        with tempfile.TemporaryDirectory(prefix='.vl2-input-pending-',dir=input_root) as temporary:
            stage=Path(temporary)
            _extract_archive(archive,stage,reference['archive_top_directory'])
            extracted=validate_manifest(stage/reference['archive_top_directory'],reference)
            extracted.rename(target)
    progress('Input extraction complete; future launches reuse '+str(target))
    return target


def launch(*,input_root,output_root,archives=None,bundle=None,plan_only=False,
           remaining=False,preflight_report=False,approve=False,fit_memory_gib=None,
           package=None):
    package=_path(package or PACKAGE)
    reference=cluster.read_json(package/'input_ref.json')
    inputs=resolve_bundle(reference,input_root,archives,bundle)
    progress('Planning immutable scientific tasks (no JAX/MATLAB on the login node)')
    delivery_identity=dict(delivery_resources_sha256=cluster.file_hash(package/'resources.json'),
                           delivery_study_sha256=cluster.file_hash(package/'study.json'),
                           delivery_sources_sha256=cluster.digest(cluster.source_hashes()))
    resource_path=package/'resources.json'
    state_path=package/'launch_state.json'
    if state_path.exists():
        saved=cluster.read_json(state_path)
        prior=Path(saved['run'])
        if (all(saved.get(key)==value for key,value in delivery_identity.items())
                and saved.get('bundle')==str(inputs)
                and prior.parent==_path(output_root) and (prior/'resources.json').is_file()):
            # approve-preflight / update-resources may explicitly revise only
            # allocations. Resume their authoritative run profile, while an
            # edited delivery profile must still be handled explicitly.
            resource_path=prior/'resources.json'
    planned=cluster.plan(inputs,package/'study.json',output_root,resource_path)
    run=Path(planned['run'])
    state=dict(schema='vl2-launch-state-v1',run=str(run),bundle=str(inputs),
               bundle_id=reference['bundle_id'],manifest_sha256=reference['manifest_sha256'],
               updated_at=datetime.now(timezone.utc).isoformat(),**delivery_identity)
    cluster.atomic_json(package/'launch_state.json',state)
    progress(f"Run ready: {run}; {planned['total_jobs']} scientific tasks")
    if plan_only:return dict(action='planned',**planned)
    if preflight_report:
        progress('Reading measured preflight diagnostics')
        return dict(action='preflight_report',**cluster.preflight_report(run))
    if approve:
        progress('Checking measured memory headroom and approving this exact profile')
        approval=cluster.approve_preflight(run,fit_memory_gib)
        if not remaining:return dict(action='approved',run=str(run),approval=approval)
    resources=cluster.read_json(run/'resources.json')
    phase='remaining' if remaining or not resources.get('run_preflight',True) else 'preflight'
    progress('Checking fresh Biowulf limits and existing account allocations')
    account=_account_snapshot(run,resources)
    progress('Submitting '+phase+' with grouped arrays; accepted job IDs appear immediately')
    result=cluster.submit(run,phase=phase)
    cluster.atomic_json(package/'launch_state.json',{**state,'last_phase':phase,
                       'last_submitted_arrays':result.get('submitted_arrays'),
                       'last_submitted_tasks':result.get('submitted_tasks',result.get('submitted'))})
    return dict(action='submitted',account_checked_at=account['checked_at'],
                fresh_gpu_limit=account['gpu_partition_limit'],**result)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root',required=True)
    parser.add_argument('--archives')
    parser.add_argument('--output-root',required=True)
    parser.add_argument('--bundle')
    parser.add_argument('--plan-only',action='store_true')
    parser.add_argument('--remaining',action='store_true')
    parser.add_argument('--preflight-report',action='store_true')
    parser.add_argument('--approve',action='store_true')
    parser.add_argument('--fit-memory-gib',type=int)
    args=parser.parse_args(argv)
    if args.plan_only and (args.remaining or args.preflight_report or args.approve):
        parser.error('--plan-only cannot be combined with a submission/approval action')
    if args.preflight_report and (args.remaining or args.approve):
        parser.error('--preflight-report is a separate read-only action')
    result=launch(**vars(args))
    import json
    print(json.dumps(result,indent=2,allow_nan=False,default=str),flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
