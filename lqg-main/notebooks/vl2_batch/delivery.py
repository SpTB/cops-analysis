"""Content-addressed deliveries and resumable transfer instructions."""
from __future__ import annotations
import gzip
import os
from pathlib import Path
import shutil
import re
import tarfile
import tempfile
from .common import atomic_json, file_hash, fingerprint, now, read_json, publish_directory, progress as default_progress

HERE=Path(__file__).resolve().parent


def source_inventory(root):
    return {p.relative_to(root).as_posix():file_hash(p) for p in sorted(Path(root).rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts
            and p.suffix not in {'.pyc','.pending','.tmp'}}


def deterministic_archive(source,destination):
    """Stable gzip bytes permit safe SFTP reput/resume across machines."""
    source,destination=Path(source).resolve(),Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    pending=destination.with_name(destination.name+f'.{os.getpid()}.pending')
    with pending.open('wb') as raw:
        with gzip.GzipFile(filename='',mode='wb',fileobj=raw,compresslevel=1,mtime=0) as zipped:
            with tarfile.open(fileobj=zipped,mode='w') as archive:
                for path in sorted(source.rglob('*')):
                    if not path.is_file() or '__pycache__' in path.parts or '.pytest_cache' in path.parts or path.suffix in {'.pending','.pyc','.tmp'}:
                        continue
                    if path.is_symlink():
                        raise ValueError('Archive source symlinks are not supported: '+str(path))
                    info=tarfile.TarInfo((Path(source.name)/path.relative_to(source)).as_posix())
                    info.size=path.stat().st_size;info.mode=0o644;info.mtime=0
                    with path.open('rb') as stream:
                        archive.addfile(info,stream)
    pending.replace(destination)
    return dict(path=str(destination.resolve()),bytes=destination.stat().st_size,sha256=file_hash(destination))


def _cached_archive(source,destination,key,progress):
    receipt=destination.with_suffix(destination.suffix+'.json')
    if destination.is_file() and receipt.is_file():
        cached=read_json(receipt)
        if cached.get('key')==key and cached.get('bytes')==destination.stat().st_size and cached.get('mtime_ns')==destination.stat().st_mtime_ns:
            progress('REUSE archive '+destination.name)
            return cached
    progress('ARCHIVE '+source.name+' (fast compression; once per content identity)')
    result=deterministic_archive(source,destination)
    result.update(key=key,mtime_ns=destination.stat().st_mtime_ns)
    atomic_json(receipt,result)
    return result


def stage_delivery(bundle,study,resources,destination,*,cache_root=None,remote=None,
                   engine_source=None,archive_inputs=True,progress=default_progress):
    bundle=Path(bundle).resolve();destination=Path(destination).resolve()
    manifest=read_json(bundle/'bundle.json')
    bundle_id=manifest['bundle_id'];manifest_hash=file_hash(bundle/'bundle.json')
    remote=dict(remote or {})
    if not archive_inputs and not remote.get('bundle'):
        raise ValueError('Skipping the input archive requires an explicit remote.bundle path; no unusable delivery was created')
    runtime=HERE/'runtime'
    source_inventory_before=source_inventory(runtime)
    if engine_source:
        engine_source=Path(engine_source).resolve()
        source_inventory_before.update({'engine/'+p.name:file_hash(p) for p in sorted(engine_source.glob('*.py'))})
    identity=dict(schema='vl2-delivery-v1',bundle_id=bundle_id,input_manifest_sha256=manifest_hash,
        study=study,resources=resources,source_hashes=source_inventory_before,
        remote=remote,archive_inputs=bool(archive_inputs))
    delivery_id=fingerprint(identity)[:20]
    output=destination/('vl2_'+delivery_id)
    receipt_path=output/'delivery.json'
    if receipt_path.is_file():
        result=read_json(receipt_path)
        if result.get('identity')!=identity:
            raise ValueError('Delivery identity collision')
        archive=Path(result['code_archive'])
        large=result.get('input_archive')
        complete=(archive.is_file() and archive.stat().st_size==result.get('code_archive_bytes')
            and file_hash(archive)==result.get('code_archive_sha256') and Path(result['sftp_batch']).is_file()
            and (not large or Path(large['path']).is_file() and Path(large['path']).stat().st_size==large['bytes']
                 and Path(large['path']).stat().st_mtime_ns==large.get('mtime_ns')))
        if complete:
            progress('REUSE complete delivery '+output.name)
            result['reused']=True
            return result
        # A partially removed delivery is recoverable, but do not overwrite an
        # immutable directory that may have been used by a live cluster run.
        quarantine=output.with_name(output.name+'.incomplete-'+str(__import__('time').time_ns()))
        progress('Incomplete local delivery retained for diagnosis: '+str(quarantine))
        output.rename(quarantine)
    elif output.exists():
        quarantine=output.with_name(output.name+'.incomplete-'+str(__import__('time').time_ns()))
        progress('Unsealed local delivery retained for diagnosis: '+str(quarantine))
        output.rename(quarantine)
    output.parent.mkdir(parents=True,exist_ok=True)
    archive_cache=Path(cache_root or destination/'.cache')/'archives'
    input_name=f'vl2_inputs_{bundle_id[:20]}_{manifest_hash[:12]}.tar.gz'
    input_archive=None
    if archive_inputs and not remote.get('bundle'):
        input_archive=_cached_archive(bundle,archive_cache/input_name,
            {'bundle_id':bundle_id,'manifest_sha256':manifest_hash},progress)
    with tempfile.TemporaryDirectory(prefix=output.name+'.pending-',dir=output.parent) as temporary:
        stage=Path(temporary)
        code=stage/'code';code.mkdir()
        for path in runtime.rglob('*'):
            if not path.is_file() or '__pycache__' in path.parts or path.suffix=='.pyc':
                continue
            target=code/path.relative_to(runtime);target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,target)
        if engine_source:
            for path in engine_source.glob('*.py'):
                shutil.copy2(path,code/'src'/path.name)
        atomic_json(code/'study.json',study);atomic_json(code/'resources.json',resources)
        atomic_json(code/'input_ref.json',dict(bundle_id=bundle_id,manifest_sha256=manifest_hash,
            archive_name=input_name,archive_top_directory=bundle.name,
            remote_bundle=remote.get('bundle')))
        archived_code=deterministic_archive(code,stage/f'vl2_code_{delivery_id}.tar.gz')
        # Tar paths are already stable (code/); write the final destinations,
        # not the transient stage folder, into the human-facing receipt.
        code_archive=output/f'vl2_code_{delivery_id}.tar.gz'
        login=remote.get('login') or 'zajkowskiwk@helix.nih.gov'
        ssh_login=remote.get('ssh_login') or login.replace('@helix.nih.gov','@biowulf.nih.gov')
        if not all(re.fullmatch(r'[A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+',value) for value in (login,ssh_login)):
            raise ValueError('SSH/SFTP login must be user@hostname without shell options')
        user=login.split('@')[0]
        root=remote.get('root') or f'/data/{user}/vl2_batches'
        if any(c in root for c in '\n\r\x00"\\') or not root.startswith('/') or '..' in root.split('/'):
            raise ValueError('Remote root must be an absolute path')
        upload=root+'/uploads'
        sftp=[f'-mkdir "{root}"',f'-mkdir "{upload}"',f'reput "{code_archive.as_posix()}" "{upload}/{code_archive.name}"']
        if input_archive:
            sftp.append(f'reput "{Path(input_archive["path"]).as_posix()}" "{upload}/{input_name}"')
        (stage/'upload.sftp').write_text('\n'.join(sftp)+'\n',encoding='utf8')
        import shlex
        q=shlex.quote
        remote_code=root+'/deliveries/'+delivery_id
        command=(f'mkdir -p {q(remote_code)} && tar -xzf {q(upload+"/"+code_archive.name)} -C {q(remote_code)} '
            f'&& bash {q(remote_code+"/code/launch.sh")} --input-root {q(root+"/inputs")} '
            f'--archives {q(upload)} --output-root {q(root+"/runs")}')
        result=dict(schema='vl2-delivery-v1',delivery_id=delivery_id,identity=identity,created_utc=now(),
            ready=True,reused=False,bundle_id=bundle_id,bundle_path=str(bundle),
            delivery=str(output),code_directory=str(output/'code'),code_archive=str(code_archive),
            code_archive_sha256=archived_code['sha256'],code_archive_bytes=archived_code['bytes'],
            input_archive=input_archive,sftp_batch=str(output/'upload.sftp'),login=login,
            ssh_login=ssh_login,remote_command=command,
            approximate_upload_bytes=code_archive.stat().st_size if code_archive.exists() else (stage/code_archive.name).stat().st_size)
        if input_archive:result['approximate_upload_bytes']+=input_archive['bytes']
        atomic_json(stage/'delivery.json',result)
        (stage/'NEXT_STEPS.txt').write_text(
            'Upload and submit with one explicit command (authentication may prompt):\n'
            f'python -m vl2_batch send --delivery "{output}" --submit\n\n'
            'Or upload without submitting:\n'
            f'python -m vl2_batch send --delivery "{output}"\n\n'
            'Transfers resume and skip an already complete content-addressed input archive.\n'
            'The cluster launcher prints extraction/planning/submission progress.\n'
            'Do not modify frozen code, study or inputs after planning.\n',encoding='utf8')
        publish_directory(stage,output)
    progress('READY '+str(output))
    return result
