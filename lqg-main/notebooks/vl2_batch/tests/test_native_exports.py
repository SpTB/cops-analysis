"""No MATLAB launches: exercise saved requests, bounded launcher and resumes."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scipy.io import savemat

NOTEBOOKS = Path(__file__).resolve().parents[2]
if str(NOTEBOOKS) not in sys.path:
    sys.path.insert(0, str(NOTEBOOKS))
from vl2_batch import exports


class NativeExportTests(unittest.TestCase):
    def setup_request(self, root):
        source = root/'raw/animal/date/rewSwitches/session.mat'
        source.parent.mkdir(parents=True)
        source.write_bytes(b'raw recording remains unchanged')
        audit = dict(notebooks_root=str(root/'analysis/lqg-main/notebooks'),
            missing_exports=[dict(animal='kaki',date='2026.10.29',session=1,
                source=str(source),missing=['reward_ex','step'], caches=dict(
                    reward_ex=str(root/'exports/reward.mat'),step=str(root/'exports/step.mat')))])
        return audit, source

    def test_request_only_always_saves_actionable_script_without_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audit, source = self.setup_request(root)
            original = source.read_bytes()
            with patch.object(exports,'_run_request',side_effect=AssertionError('no launcher')):
                with self.assertRaises(exports.NativeExportsRequired) as caught:
                    exports.ensure_exports(audit, {'matlab_mode':'request'}, request_dir=root/'requests', progress=None)
            self.assertTrue(caught.exception.request_script.is_file())
            text = caught.exception.request_script.read_text()
            self.assertIn('exportCoPsRewardLearningEx(source,pending)',text)
            self.assertIn('exportCoPsTwoTargetLqg(source,pending,gazeOptions)',text)
            self.assertIn("'mainOnly',false",text)
            self.assertNotIn('optimized',text)
            self.assertEqual(source.read_bytes(),original)

    def test_one_launch_validates_both_caches_then_resume_is_zero_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audit, source = self.setup_request(root)
            runtime = SimpleNamespace(executable='mock-matlab',path=lambda p:str(p))
            def run(_runtime, _script, started, log, startup, total, **_kwargs):
                self.assertEqual((startup,total),(7.,70.))
                started.write_text('running')
                log.write_text('done')
                for kind,destination in audit['missing_exports'][0]['caches'].items():
                    path=Path(destination); path.parent.mkdir(exist_ok=True)
                    if kind=='reward_ex':
                        savemat(path,{'ex':{'Trials':[1]}})
                    else:
                        data={key:[1] for key in ('x1','x2','gaze','mask','step','tRelSec','trialMeta')}
                        data.update(formatVersion=5,opts=exports.GAZE_OPTIONS)
                        savemat(path,data)
            with patch.dict(sys.modules,{'cops_matlab':SimpleNamespace(resolve_matlab=lambda *_:runtime)}), \
                    patch.object(exports,'_run_request',side_effect=run) as launcher:
                self.assertTrue(exports.ensure_exports(audit,dict(matlab_startup_timeout_sec=7,matlab_timeout_sec=70),
                    request_dir=root/'requests',progress=None))
                self.assertFalse(exports.ensure_exports(audit,{},request_dir=root/'requests',progress=None))
            self.assertEqual(launcher.call_count,1)

    def test_memoized_startup_failure_is_not_retried_silently(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            audit,_source=self.setup_request(root)
            runtime=SimpleNamespace(executable='mock-matlab',path=lambda p:str(p))
            with patch.dict(sys.modules,{'cops_matlab':SimpleNamespace(resolve_matlab=lambda *_:runtime)}), \
                    patch.object(exports,'_run_request',side_effect=TimeoutError('startup expired')) as launcher:
                for _ in range(2):
                    with self.assertRaises(exports.NativeExportsRequired):
                        exports.ensure_exports(audit,{},request_dir=root/'requests',progress=None)
                self.assertEqual(launcher.call_count,1)
                with self.assertRaises(exports.NativeExportsRequired):
                    exports.ensure_exports(audit,{'retry_matlab_startup':True},request_dir=root/'requests',progress=None)
                self.assertEqual(launcher.call_count,2)
            self.assertTrue((root/'requests/matlab_startup_failure.json').is_file())


if __name__=='__main__':
    unittest.main()
