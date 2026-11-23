"""Resolve one immutable Slurm array element without importing JAX/data."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def resolve(run, mapping, index):
    run=Path(run).resolve()
    mapping=Path(mapping).resolve()
    if not mapping.is_relative_to(run/'array_submissions'):
        raise ValueError('Array mapping must belong to this run')
    manifest=json.loads(mapping.read_text(encoding='utf8'))
    design=json.loads((run/'design.json').read_text(encoding='utf8'))
    if manifest.get('schema')!='vl2-array-submission-v1' or manifest.get('run_fingerprint')!=design['fingerprint']:
        raise ValueError('Array mapping belongs to another scientific run')
    payload={key:manifest[key] for key in ('schema','token','job_name','run_fingerprint','phase',
        'role','task_ids','resources','device','created_at')}
    digest=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if digest!=manifest.get('mapping_sha256'):
        raise ValueError('Array mapping changed after submission')
    index=int(index)
    if not 0<=index<len(manifest['task_ids']):
        raise IndexError('Array task index is outside the immutable mapping')
    identity=manifest['task_ids'][index]
    matches=[task for task in design['tasks'] if task['id']==identity]
    if len(matches)!=1 or matches[0]['role']!=manifest['role']:
        raise ValueError('Array task is absent or its role differs from the run')
    if manifest['device'] not in ('cpu','gpu'):
        raise ValueError('Unknown worker device')
    return identity,manifest['device']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True)
    parser.add_argument('--map',required=True)
    parser.add_argument('--index',required=True,type=int)
    args=parser.parse_args()
    identity,device=resolve(args.run,args.map,args.index)
    print(identity,device)


if __name__=='__main__':
    main()
