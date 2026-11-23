"""Dependency-light entry points. Help/init do not import numerical libraries."""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
from pathlib import Path
from .common import progress, read_json, file_hash, fingerprint


def send_delivery(path, *, submit=False, runner=None):
    from .workflow import delivery_receipt
    receipt=delivery_receipt(path)
    runner=runner or subprocess.run
    for name in ('code_archive','sftp_batch'):
        if not Path(receipt[name]).is_file():
            raise FileNotFoundError(f'Missing delivery artifact {receipt[name]}; rerun prepare')
    if (Path(receipt['code_archive']).stat().st_size!=receipt.get('code_archive_bytes')
            or file_hash(receipt['code_archive'])!=receipt.get('code_archive_sha256')):
        raise ValueError('Code archive changed after freezing; rerun prepare to repair the delivery')
    if receipt.get('input_archive') and not Path(receipt['input_archive']['path']).is_file():
        raise FileNotFoundError('The shared input archive is missing; rerun prepare before transferring')
    if receipt.get('input_archive'):
        cached=receipt['input_archive'];stat=Path(cached['path']).stat()
        if stat.st_size!=cached['bytes'] or stat.st_mtime_ns!=cached.get('mtime_ns'):
            raise ValueError('Shared input archive changed after preparation; rerun prepare before transferring')
    # OpenSSH reput cannot create an absent target, or skip a complete one.
    # Probe/initialize only the exact archive targets, then resume partial files.
    from .transfer import upload_archives
    upload_archives(receipt,runner=runner,progress=progress)
    if submit:
        progress('LAUNCH: connecting to Biowulf; extraction/planning/submission progress follows.')
        runner(['ssh',receipt.get('ssh_login',receipt['login']),receipt['remote_command']],check=True)
    else:
        progress('Upload finished. No cluster jobs submitted. To launch:')
        progress('ssh '+receipt.get('ssh_login',receipt['login'])+' '+repr(receipt['remote_command']))
    return dict(delivery=receipt['delivery'],uploaded=True,submitted=bool(submit))


def main(argv=None):
    parser=argparse.ArgumentParser(description='Reusable VL2 prepare/package/submit workflow')
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('init',help='Create a project JSON once; never overwrite an existing project')
    p.add_argument('--output',required=True);p.add_argument('--animal',choices=('kaki','lychee','both'),default='kaki')
    p.add_argument('--dataset',choices=('exp1','rewSwitches','both'),default='rewSwitches')
    p.add_argument('--inputs',help='Adopt an existing portable bundle without raw loading')
    p.add_argument('--missing-history-policy',choices=('error','pause'),default='error')
    p.add_argument('--direct',action='store_true',help='Explicit waiver of resource preflight for THIS project')
    p=sub.add_parser('prepare',help='Resume input preparation and freeze a reusable delivery')
    p.add_argument('--config',required=True)
    p=sub.add_parser('send',help='Upload, optionally plan/submit; SSH/SFTP authentication may prompt')
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--delivery');source.add_argument('--config',help='Use this project\'s last completed delivery')
    p.add_argument('--submit',action='store_true')
    p=sub.add_parser('run',help='Prepare; transfer/submit only when explicitly requested')
    p.add_argument('--config',required=True);p.add_argument('--upload',action='store_true');p.add_argument('--submit',action='store_true')
    p=sub.add_parser('status',help='Show the last local delivery; does not contact the cluster')
    p.add_argument('--config',required=True)
    args=parser.parse_args(argv)
    if args.command=='init':
        from .config import save_initial
        value=save_initial(args.output,animal=args.animal,dataset=args.dataset,inputs=args.inputs,
            missing_history_policy=args.missing_history_policy,direct=args.direct)
        result=dict(config=str(Path(args.output).resolve()),next='Edit data/date/model settings, then run prepare',
                    preflight_required=value['resources']['require_preflight_approval'])
    elif args.command in ('prepare','run'):
        from .workflow import prepare_project
        result=prepare_project(args.config)
        if args.command=='run' and (args.upload or args.submit):
            result.update(send_delivery(result['delivery'],submit=args.submit))
        result={k:result.get(k) for k in ('delivery','bundle_path','prepared_inputs_reused','reused',
            'preparation_seconds','approximate_upload_bytes','uploaded','submitted') if k in result}
    elif args.command=='send':
        if args.config:
            from .workflow import last_delivery
            from .config import load_config
            previous=last_delivery(args.config)
            current=load_config(args.config)
            if previous.get('project_config_fingerprint')!=fingerprint({k:v for k,v in current.items() if k!='_config_path'}):
                raise ValueError('Project changed since its last prepare. Rerun prepare before send; no old settings were uploaded.')
            path=previous['delivery']
        else:path=args.delivery
        result=send_delivery(path,submit=args.submit)
    else:
        from .workflow import last_delivery
        current=last_delivery(args.config)
        result={k:current.get(k) for k in ('delivery','bundle_path','prepared_at','preparation_seconds','remote_command')}
    print(json.dumps(result,indent=2,allow_nan=False,default=str),flush=True)
    return 0


def entrypoint():
    try:
        return main()
    except (OSError,ValueError,RuntimeError,subprocess.CalledProcessError) as error:
        print(f'VL2 ERROR: {error}',file=sys.stderr,flush=True)
        return 1
