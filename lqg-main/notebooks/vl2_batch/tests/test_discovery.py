"""Data discovery coverage without touching a real raw-data drive."""
from pathlib import Path
import sys
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from vl2_batch.config import initial_config
from vl2_batch.discovery import discover_jobs, latest_predictions, _selected_sessions


class DiscoveryTests(unittest.TestCase):
    def test_numeric_versions_and_explicit_date_session_mapping(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            stem='kaki_2026.10.29_targetidsens3_distance_gated_random_effect_cv'
            for version in ('','_v2','_v10'):
                (root/(stem+version+'_predictions.csv')).touch()
            self.assertIn('_v10_',latest_predictions(root,'kaki','2026.10.29').name)
            self.assertEqual(_selected_sessions({'2026.10.29':[2]},'2026.10.21',2),[])
            self.assertEqual(_selected_sessions({'2026-10-29':[2]},'2026.10.29',2),[2])
            with self.assertRaises(ValueError):_selected_sessions([1,1],'2026.10.29',2)

    def test_both_animals_and_tasks_and_lazy_loader_binding(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory);raw=base/'raw';output=base/'output';notebooks=base/'notebooks'
            notebooks.mkdir()
            config=initial_config(base=base,animal='both',dataset='both')
            config['data'].update(data_root=str(raw),output_root=str(output),notebooks_root=str(notebooks))
            date='2026.10.29'
            files={}
            for animal in ('kaki','lychee'):
                for task,folder in (('exp1','experimental'),('rewSwitches','rewSwitches')):
                    source=raw/animal/date/folder/'native.mat';source.parent.mkdir(parents=True,exist_ok=True)
                    source.write_bytes(b'MATLAB 5.0 MAT-file'+b' '*120)
                    files[(animal,folder)]=[source]
                    pred=output/task/'hmm/tidSM3/preds';pred.mkdir(parents=True,exist_ok=True)
                    stem=f'{animal}_{date}_targetidsens3_distance_gated_random_effect_cv_v2'
                    (pred/(stem+'_predictions.csv')).touch()
                    fits=pred.parent/'fits';fits.mkdir(exist_ok=True);(fits/(stem+'.joblib')).touch()
            sessionio=SimpleNamespace(resolve_date_range=lambda *a,**k:(date,date),
                list_session_files=lambda root,animal,day,source_folder:files[(animal,source_folder)])
            paths=SimpleNamespace(data_root=lambda value:Path(value),host_path=lambda value:Path(value))
            calls=[]
            def load(root,out,animal,start,stop,**kwargs):
                sid=f'{kwargs["dataset"]}_{animal}_{start}_s01';calls.append(sid)
                return {'sessions':[{'session_id':sid}]}
            loader=SimpleNamespace(load_sessions=load)
            with patch.dict(sys.modules,sessionio=sessionio,cops_paths=paths,vlfitting_data=loader):
                jobs,audit=discover_jobs(config,progress=lambda value:None)
                self.assertEqual(len(jobs),4)
                self.assertEqual(calls,[],'Discovery must not deserialize raw/SM3 data')
                self.assertEqual(len(audit['missing_exports']),4)
                for job in jobs:self.assertEqual(job['load']()['session_id'],job['session_id'])
                self.assertEqual(calls,[job['session_id'] for job in jobs])


if __name__=='__main__':unittest.main()
