"""Resumable native-cache requests using the existing production exporters.

No exporter code is copied or replaced. One MATLAB batch process handles all
missing physical files, with a separate bounded startup deadline. A saved .m
request is always available for an already-working MATLAB session.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time

from .cache import atomic_json, fingerprint

GAZE_OPTIONS = dict(timebase='step', modelType='mixed', useEyeTime=True,
    onlyGoState=True, mainOnly=False, canonicalizeTargets=True, minFiniteFrac=0)
EXPORTERS = {'reward_ex':'exportCoPsRewardLearningEx', 'step':'exportCoPsTwoTargetLqg'}


class NativeExportsRequired(RuntimeError):
    """Actionable request; completed data/model fits are not discarded."""
    def __init__(self, reason, request_script, request_manifest):
        self.request_script, self.request_manifest = Path(request_script), Path(request_manifest)
        super().__init__(reason+'\nSaved native-cache request: '+str(self.request_script)+
            '\nRun that .m script in your working MATLAB, then repeat the same prepare command. '
            'Fresh caches and completed preparation stages will be reused; no raw data/models are changed.')


def _pending(audit):
    pending = []
    for item in audit.get('missing_exports', []):
        source = Path(item['source']).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError('Native-export raw source is not accessible: '+str(source))
        for kind, value in item['caches'].items():
            if kind not in EXPORTERS:
                raise ValueError('Unknown native cache kind: '+kind)
            target = Path(value).expanduser().resolve()
            if target == source or target.is_relative_to(source.parent):
                raise ValueError('Derived cache must be outside the raw recording directory')
            if target.is_file() and target.stat().st_size > 0 and target.stat().st_mtime_ns >= source.stat().st_mtime_ns:
                continue
            pending.append(dict(animal=item.get('animal'), date=item.get('date'),
                session=item.get('session'), source=str(source), kind=kind,
                destination=str(target), exporter=EXPORTERS[kind]))
    # The same raw recording may occur in a combined discovery audit once per
    # task selection. Avoid exporting an identical cache twice.
    return list({item['destination']:item for item in pending}.values())


def _literal(value):
    return "'"+str(value).replace('\\','/').replace("'","''")+"'"


def _request_script(jobs, analysis_root, script, started, runtime=None):
    def spelling(value):
        return runtime.path(value) if runtime is not None else str(value)
    analysis = spelling(analysis_root)
    rows = [{**item, 'source':spelling(item['source']),
                          'destination':spelling(item['destination'])} for item in jobs]
    lines = ["% Generated VL2 native-cache request. Production exporters only; no fits/raw writes.",
        f"vl2Started = fopen({_literal(spelling(started))}, 'w');",
        "assert(vl2Started >= 0, 'VL2:StartupMarker', 'Could not write startup marker');",
        "fprintf(vl2Started, 'MATLAB_RUNNING\\n'); fclose(vl2Started);",
        f"cd({_literal(analysis)}); addpath({_literal(analysis)}, '-begin');",
        "clear exportCoPsRewardLearningEx exportCoPsTwoTargetLqg;",
        "vl2Expected = {'exportCoPsRewardLearningEx', 'exportCoPsTwoTargetLqg'};",
        "for vl2Index=1:numel(vl2Expected)",
        "    vl2Function=vl2Expected{vl2Index};",
        f"    vl2Path=fullfile({_literal(analysis)}, [vl2Function '.m']);",
        "    assert(isfile(vl2Path) && strcmpi(strrep(which(vl2Function),'\\','/'), strrep(vl2Path,'\\','/')), ...",
        "        'VL2:WrongExporter', 'Expected production exporter %s', vl2Path);",
        "end",
        "vl2GazeOptions=struct('timebase','step','modelType','mixed','useEyeTime',true, ...",
        "    'onlyGoState',true,'mainOnly',false,'canonicalizeTargets',true,'minFiniteFrac',0);"]
    for index,item in enumerate(rows, 1):
        lines += [f"fprintf('Native caches: {index}/{len(rows)}; {item['kind']}\\n');",
            f"vl2ExportOne({_literal(item['source'])}, {_literal(item['destination'])}, "
            f"{_literal(item['kind'])}, vl2GazeOptions);"]
    lines += ["fprintf('VL2_NATIVE_EXPORTS_READY: no models fitted; raw recordings unchanged.\\n');",
        "",
        "function vl2ExportOne(source, destination, kind, gazeOptions)",
        "sourceInfo=dir(source); assert(~isempty(sourceInfo), 'VL2:MissingSource', '%s', source);",
        "if isfile(destination)",
        "    existing=dir(destination);",
        "    if existing.datenum >= sourceInfo.datenum, fprintf('Reusing fresh cache: %s\\n',destination); return; end",
        "end",
        "folder=fileparts(destination); if ~isfolder(folder), mkdir(folder); end",
        "pending=[tempname(folder) '.mat']; cleanup=onCleanup(@()vl2RemovePending(pending));",
        "if strcmp(kind,'reward_ex')",
        "    exportCoPsRewardLearningEx(source,pending);",
        "    variables=whos('-file',pending); assert(any(strcmp({variables.name},'ex')), 'VL2:CompactEx', 'Missing ex');",
        "else",
        "    exportCoPsTwoTargetLqg(source,pending,gazeOptions);",
        "    variables=whos('-file',pending);",
        "    assert(all(ismember({'x1','x2','gaze','mask','step','tRelSec','trialMeta','opts','formatVersion'}, ...",
        "        {variables.name})), 'VL2:StepCache', 'Incomplete step cache');",
        "    metadata=load(pending,'formatVersion','opts');",
        "    assert(metadata.formatVersion>=5 && isequal(metadata.opts.timebase,'step') && ...",
        "        isequal(metadata.opts.modelType,'mixed') && ~metadata.opts.mainOnly && ...",
        "        metadata.opts.minFiniteFrac==0, 'VL2:StepOptions', 'Incompatible step cache');",
        "end",
        "if isfile(destination)",
        "    existing=dir(destination);",
        "    if existing.datenum >= sourceInfo.datenum, fprintf('Concurrent cache reused: %s\\n',destination); return; end",
        "    backup=[destination '.superseded_' datestr(now,'yyyymmddTHHMMSSFFF')];",
        "    [ok,msg]=movefile(destination,backup); assert(ok,'VL2:Backup','%s',msg);",
        "    fprintf('Preserved stale derived cache: %s\\n',backup);",
        "end",
        "[ok,msg]=movefile(pending,destination); assert(ok,'VL2:Publish','%s',msg);",
        "fprintf('Saved cache: %s\\n',destination);",
        "end",
        "function vl2RemovePending(filename)",
        "if isfile(filename), delete(filename); end",
        "end", ""]
    script.write_text('\n'.join(lines), encoding='utf8')


def _run_request(runtime, script, started, log, startup_timeout, total_timeout, *, progress=None):
    """Launch one batch process and distinguish startup from slow raw exports."""
    if started.exists():
        started.unlink()  # This exact generated marker only; never user data.
    command = [runtime.executable, '-batch', 'run('+_literal(runtime.path(script))+');']
    flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    launch = time.monotonic()
    last_update, announced_start = launch, False
    with log.open('w', encoding='utf8') as output:
        process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT,
                                   creationflags=flags)
        try:
            while process.poll() is None:
                elapsed = time.monotonic()-launch
                running = started.is_file()
                if running and not announced_start:
                    if progress is not None:
                        progress(f'MATLAB startup complete after {elapsed:.1f}s; native-cache exports running.')
                    announced_start = True
                if progress is not None and time.monotonic()-last_update >= 30.:
                    detail = ''
                    if log.is_file():
                        with log.open('rb') as stream:
                            stream.seek(max(0, log.stat().st_size-4096))
                            lines = stream.read().decode('utf8', errors='replace').splitlines()
                        detail = ' | '.join(lines[-2:])
                    progress(f'MATLAB {"export" if running else "startup"}: {elapsed:.0f}s elapsed. {detail}')
                    last_update = time.monotonic()
                if not started.is_file() and elapsed >= startup_timeout:
                    raise TimeoutError(f'MATLAB did not reach the startup marker within {startup_timeout:g}s')
                if elapsed >= total_timeout:
                    raise TimeoutError(f'MATLAB native exports exceeded {total_timeout:g}s')
                time.sleep(.25)
            if process.returncode:
                raise RuntimeError(f'MATLAB native export process exited {process.returncode}')
        except BaseException:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5.)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5.)
            raise


def _validate(jobs):
    """Validate newly exported native files with cheap headers/metadata only."""
    from scipy.io import loadmat, whosmat
    for item in jobs:
        source, destination = Path(item['source']), Path(item['destination'])
        if (not destination.is_file() or destination.stat().st_size == 0
                or destination.stat().st_mtime_ns < source.stat().st_mtime_ns):
            raise ValueError('Native cache missing/empty/stale after MATLAB: '+str(destination))
        names = {name for name, _shape, _type in whosmat(destination)}
        if item['kind'] == 'reward_ex':
            if 'ex' not in names:
                raise ValueError('Compact native cache has no ex: '+str(destination))
        else:
            required = {'x1','x2','gaze','mask','step','tRelSec','trialMeta','opts','formatVersion'}
            if not required <= names:
                raise ValueError('Incomplete step native cache: '+str(destination))
            saved = loadmat(destination, simplify_cells=True, variable_names=['formatVersion','opts'])
            if int(saved.get('formatVersion',0)) < 5 or any(saved['opts'].get(key) != value for key,value in GAZE_OPTIONS.items()):
                raise ValueError('Incompatible production step-gaze options: '+str(destination))


def ensure_exports(audit, execution, *, request_dir, progress=print):
    """Return whether missing native caches were generated; otherwise explain.

    execution.matlab_mode: auto (default), request, or cache_only. A failed
    startup/license is memoized for this executable; explicit
    retry_matlab_startup=True authorizes another attempt after it is fixed.
    Launcher/validator are small patchable functions for no-MATLAB tests.
    """
    jobs = _pending(audit)
    if not jobs:
        return False
    execution = execution or {}
    mode = execution.get('matlab_mode','auto')
    if mode not in ('auto','request','cache_only'):
        raise ValueError('matlab_mode must be auto, request or cache_only')
    request_dir = Path(request_dir).expanduser().resolve()
    request_dir.mkdir(parents=True, exist_ok=True)
    runtime, resolution_error = None, None
    if mode in ('auto','request'):
        try:
            from cops_matlab import resolve_matlab
            runtime = resolve_matlab(execution.get('matlab_executable'))
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            resolution_error = str(error)
    identity = dict(jobs=jobs, notebooks_root=audit.get('notebooks_root'),
                    gaze_options=GAZE_OPTIONS, exporters=EXPORTERS)
    key = fingerprint(identity)[:16]
    script = request_dir/f'native_exports_{key}.m'
    manifest_path = request_dir/f'native_exports_{key}.json'
    started = request_dir/f'native_exports_{key}.started'
    log = request_dir/f'native_exports_{key}.log'
    analysis_root = Path(audit['notebooks_root']).resolve().parent.parent
    _request_script(jobs, analysis_root, script, started, runtime)
    atomic_json(manifest_path, dict(schema='vl2-native-export-request-v1', **identity,
        request_script=str(script), startup_marker=str(started), log=str(log),
        production_analysis_root=str(analysis_root), matlab_mode=mode))
    if progress is not None:
        progress(f'{len(jobs)} missing/stale native caches; request saved: {script}')
    if mode != 'auto' or runtime is None:
        raise NativeExportsRequired(resolution_error or f'MATLAB execution disabled by matlab_mode={mode}', script, manifest_path)
    runtime_identity = dict(executable=str(runtime.executable))
    executable = Path(runtime.executable)
    if executable.is_file():
        runtime_identity.update(size=executable.stat().st_size, mtime_ns=executable.stat().st_mtime_ns)
    failure_path = request_dir/'matlab_startup_failure.json'
    if failure_path.is_file() and not execution.get('retry_matlab_startup',False):
        saved = json.loads(failure_path.read_text(encoding='utf8'))
        if saved.get('runtime') == runtime_identity and not saved.get('resolved',False):
            raise NativeExportsRequired('Previous MATLAB startup/license failure is memoized; no repeated slow launch. '
                'Fix MATLAB/sign-in, then set execution.retry_matlab_startup=true, or run the saved script in working MATLAB.', script, manifest_path)
    startup = float(execution.get('matlab_startup_timeout_sec',45.))
    total = float(execution.get('matlab_timeout_sec',3600.))
    if startup <= 0 or total < startup:
        raise ValueError('MATLAB total timeout must be >= positive startup timeout')
    if progress is not None:
        progress(f'Launching MATLAB once for {len(jobs)} caches; startup <= {startup:g}s. Log: {log}')
    try:
        _run_request(runtime, script, started, log, startup, total, progress=progress)
        _validate(jobs)
    except (OSError, RuntimeError, ValueError, TimeoutError) as error:
        detail = log.read_text(encoding='utf8', errors='replace')[-6000:] if log.is_file() else ''
        if not started.is_file() or any(code in detail.lower() for code in ('5001','license manager','mathworks service')):
            atomic_json(failure_path, dict(runtime=runtime_identity, error=str(error),
                log=str(log), recorded_utc=time.time()))
        raise NativeExportsRequired(str(error)+'\n'+detail, script, manifest_path) from error
    if failure_path.is_file():
        # Preserve diagnosis while marking a later successful retry; no file
        # deletion and no warning suppression for future different runtimes.
        atomic_json(failure_path, dict(runtime=runtime_identity, resolved=True))
    if progress is not None:
        progress('Native caches validated; rediscover source identities before preparing inputs.')
    return True
