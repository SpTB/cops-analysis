"""Physical-file discovery and lazy one-session loaders for existing SM3 fits."""
from __future__ import annotations
from pathlib import Path
import importlib
import os
import re
import sys
from .common import file_hash, fingerprint

TASKS={'exp1':'experimental','rewSwitches':'rewSwitches'}


def file_identity(path, *, hash_contents=False):
    path=Path(path).expanduser()
    if not path.is_file():
        return dict(path=str(path),exists=False)
    stat=path.stat()
    value=dict(path=str(path.resolve()),exists=True,bytes=stat.st_size,mtime_ns=stat.st_mtime_ns)
    if hash_contents:
        value['sha256']=file_hash(path)
    return value


def latest_predictions(root,animal,date):
    stem=f'{animal}_{date}_targetidsens3_distance_gated_random_effect_cv'
    pattern=re.compile(re.escape(stem)+r'(?:_v(\d+))?_predictions\.csv$')
    matches=[(int(m.group(1) or 1),p) for p in Path(root).glob(stem+'*_predictions.csv')
             if (m:=pattern.fullmatch(p.name))]
    if not matches:
        raise FileNotFoundError(f'No existing SM3 predictions for {animal} {date} under {root}')
    version=max(v for v,_ in matches)
    selected=[p for v,p in matches if v==version]
    if len(selected)!=1:
        raise ValueError(f'Ambiguous latest SM3 predictions: {selected}')
    return selected[0]


def _selected_sessions(value,date,count):
    if isinstance(value,dict):
        if date in value:
            value=value[date]
        elif date.replace('.','-') in value:
            value=value[date.replace('.','-')]
        else:
            return []
    if value is None:
        return list(range(1,count+1))
    if isinstance(value,int):
        value=[value]
    selected=list(map(int,value))
    if len(selected)!=len(set(selected)) or any(n<1 or n>count for n in selected):
        raise ValueError(f'Invalid physical sessions for {date}: {selected}')
    return selected


def discover_jobs(config, *, progress=print):
    data=config['data']
    notebooks=Path(data['notebooks_root']).resolve()
    sys.path.insert(0,str(notebooks))
    sessionio=importlib.import_module('sessionio')
    paths=importlib.import_module('cops_paths')
    raw=paths.data_root(data.get('data_root'))
    output_value=data.get('output_root') or os.environ.get('COPS_OUTPUT_ROOT')
    if not output_value:
        suffix=Path('OneDrive - National Institutes of Health/cops_project/output')
        candidates=[Path.home()/suffix]+[parent/suffix for parent in notebooks.parents]
        output_value=next((str(p) for p in candidates if p.is_dir()),str(candidates[0]))
    output=paths.host_path(output_value)
    animals=('kaki','lychee') if data['animal']=='both' else (data['animal'],)
    tasks=tuple(TASKS) if data['dataset']=='both' else (data['dataset'],)
    # Only small sources are hashed; multi-GB raw/SM3/native data use identity
    # stats, then the frozen numeric output receives content checksums once.
    source_names=('vlfitting_data.py','vallearn.py','vallearn_multi.py','rewlearn.py',
                  'sessionio.py','vlfitting.py','vlfitting_learners.py','vlfitting_beliefs.py',
                  'vlfitting_history.py','sm3_history.py','sm3_exports.py')
    source_hashes={name:file_hash(notebooks/name) for name in source_names if (notebooks/name).is_file()}
    jobs=[];missing_exports=[];excluded=[]
    for animal in animals:
        for task in tasks:
            folder=TASKS[task]
            try:
                start,stop=sessionio.resolve_date_range(raw,animal,data.get('date_from'),data.get('date_to'),source_folder=folder)
            except FileNotFoundError as error:
                if len(tasks)>1 or len(animals)>1:
                    excluded.append(dict(animal=animal,dataset=task,error=str(error)))
                    continue
                raise
            prediction_root=output/task/'hmm/tidSM3/preds'
            for parent in sorted((raw/animal).iterdir()):
                date=parent.name
                if not re.fullmatch(r'\d{4}\.\d{2}\.\d{2}',date) or not start<=date<=stop:
                    continue
                try:
                    files=sessionio.list_session_files(raw,animal,date,source_folder=folder)
                except FileNotFoundError:
                    continue
                selected_sessions=_selected_sessions(data.get('sessions'),date,len(files))
                if not selected_sessions:
                    continue
                try:
                    predictions=latest_predictions(prediction_root,animal,date)
                except FileNotFoundError as error:
                    excluded.append(dict(animal=animal,dataset=task,date=date,error=str(error)))
                    continue
                fit=predictions.parent.parent/'fits'/(predictions.stem.removesuffix('_predictions')+'.joblib')
                if not fit.is_file():
                    raise FileNotFoundError(f'Paired SM3 fit missing: {fit}')
                history_dependencies=None
                if (notebooks/'sm3_exports.py').is_file():
                    exports=importlib.import_module('sm3_exports')
                    history_dependencies=exports.learning_history_dependency_identity(
                        predictions,generate=True,progress=progress)
                for number in selected_sessions:
                    source=files[number-1]
                    with source.open('rb') as stream:
                        is_v73=stream.read(128).startswith(b'MATLAB 7.3 MAT-file')
                    caches={kind:notebooks/'exports/rewlearn'/f'{animal}_{date}_{source.stem}_{kind}.mat'
                            for kind in ('reward_ex','step') if kind!='reward_ex' or is_v73}
                    missing=[kind for kind,path in caches.items() if not path.is_file() or path.stat().st_mtime_ns<source.stat().st_mtime_ns]
                    if missing:
                        missing_exports.append(dict(animal=animal,date=date,session=number,source=str(source),
                            caches={kind:str(path) for kind,path in caches.items()},missing=missing))
                    identity=dict(raw=file_identity(source),predictions=file_identity(predictions),fit=file_identity(fit),
                        native={kind:file_identity(path) for kind,path in caches.items()},loader_sources=source_hashes,
                        learning_history=history_dependencies,
                        selection={key:data.get(key) for key in ('trial_from','trial_to','predictor_state_estimate','outcome_state_estimate')})
                    sid=f'{task}_{animal}_{date}_s{number:02d}'
                    def load(animal=animal,task=task,date=date,number=number,sid=sid):
                        progress(f'Loading {sid}')
                        module=importlib.import_module('vlfitting_data')
                        result=module.load_sessions(raw,output,animal,date,date,dataset=task,sessions=[number],
                            trial_from=data.get('trial_from'),trial_to=data.get('trial_to'),minimum_sessions=1,
                            skip_load_errors=False,force_gaze_export=False,
                            predictor_state_estimate=data.get('predictor_state_estimate','filtered'),
                            outcome_state_estimate=data.get('outcome_state_estimate','smoothed'))
                        if len(result['sessions'])!=1 or result['sessions'][0]['session_id']!=sid:
                            raise ValueError('Physical-file loader returned an unexpected session identity')
                        return result['sessions'][0]
                    jobs.append(dict(session_id=sid,animal=animal,dataset=task,date=date,
                        source_identity=identity,load=load))
    if not jobs:
        raise ValueError('No physical sessions with matching existing SM3 predictions')
    progress(f'Discovered {len(jobs)} physical files; {len(missing_exports)} need native exports')
    return jobs,dict(sessions=[{k:v for k,v in job.items() if k!='load'} for job in jobs],
        missing_exports=missing_exports,excluded=excluded,notebooks_root=str(notebooks),
        raw_root=str(raw),output_root=str(output))
