"""Cache fault handling and incremental numerical work, without real fitting."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

NOTEBOOKS = Path(__file__).resolve().parents[2]
if str(NOTEBOOKS) not in sys.path:
    sys.path.insert(0, str(NOTEBOOKS))

from vl2_batch.cache import StageCache, publish_directory
from vl2_batch import preparation
from test_workflow_integration import fixture


class CachePipelineTests(unittest.TestCase):
    def test_permission_retry_publishes_without_repeating_builder(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = StageCache(directory)
            counts = {'build':0,'rename':0}
            original = Path.rename
            def flaky(source, destination):
                if source.parent.name == '.staging' and source.name.startswith('prepared_'):
                    counts['rename'] += 1
                    if counts['rename'] < 3:
                        raise PermissionError(5,'transient Windows file sharing')
                return original(source,destination)
            def build():
                counts['build'] += 1
                return {'ready':True}
            with patch.object(Path,'rename',flaky):
                result,_ = cache.get_or_create('prepared',{'version':1},build)
            self.assertEqual(result,{'ready':True})
            self.assertEqual(counts,{'build':1,'rename':3})
            self.assertIsNotNone(cache.inspect('prepared',{'version':1}))

    def test_persistent_permission_error_preserves_staging(self):
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/'pending'; source.mkdir()
            (source/'ready.txt').write_text('complete')
            destination=Path(directory)/'published'
            with patch.object(Path,'rename',side_effect=PermissionError(5,'genuine denial')):
                with self.assertRaises(PermissionError):
                    publish_directory(source,destination,timeout=0.)
            self.assertTrue((source/'ready.txt').is_file())
            self.assertFalse(destination.exists())

    def test_portable_assembly_permission_retry_is_bounded_and_preserves_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/'pending'; source.mkdir()
            destination=Path(directory)/'published'
            count=0
            original=Path.rename
            def flaky(current,target):
                nonlocal count
                count+=1
                if count<3:
                    raise PermissionError(5,'temporary handle')
                return original(current,target)
            with patch.object(Path,'rename',flaky):
                preparation.inputs._publish_directory(source,destination)
            self.assertEqual(count,3)
            self.assertTrue(destination.is_dir())
            denied=Path(directory)/'denied'; denied.mkdir()
            with patch.object(Path,'rename',side_effect=PermissionError(5,'genuine denial')):
                with self.assertRaises(PermissionError):
                    preparation.inputs._publish_directory(denied,Path(directory)/'not_written',timeout=0.)
            self.assertTrue((denied/'publish_failure.json').is_file())

    def test_corrupt_and_failed_stages_never_publish_success(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = StageCache(directory)
            with self.assertRaises(RuntimeError):
                cache.get_or_create('prepared', {'v':1}, lambda: (_ for _ in ()).throw(RuntimeError('interrupted')))
            self.assertIsNone(cache.inspect('prepared', {'v':1}))
            value, hit = cache.get_or_create('prepared', {'v':1}, lambda:{'success':True})
            self.assertFalse(hit)
            folder, _ = cache.inspect('prepared', {'v':1})
            (folder/'payload.joblib').write_bytes(b'corrupt')
            value, hit = cache.get_or_create('prepared', {'v':1}, lambda:{'repaired':True})
            self.assertFalse(hit)
            self.assertEqual(value, {'repaired':True})
            self.assertEqual(len(cache.stats['quarantined']), 1)
            self.assertTrue(list((Path(directory)/'.staging').glob('*/failure.json')))

    def test_interruption_resumes_first_replay_and_source_change_only_one_file(self):
        jobs, core, beliefs, rewlearn, calls = fixture()
        options = dict(engine='numpy', jax_precision='float64', missing_history_policy='error')
        ideal = beliefs.prepare_ideal_reference
        blocked = {'pending':True}
        def interrupt(session, history, **kwargs):
            if session['session_id'] == jobs[1]['session_id'] and blocked['pending']:
                blocked['pending'] = False
                raise RuntimeError('simulated process interruption')
            return ideal(session, history, **kwargs)
        beliefs.prepare_ideal_reference = interrupt
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {'rewlearn':rewlearn}):
            root = Path(directory)
            kwargs = dict(core=core, beliefs=beliefs, prepare_options=options, n_folds=2,
                          progress=None, source_hashes={'fixture':'same'})
            with self.assertRaises(RuntimeError):
                preparation.prepare_bundle(jobs, root/'bundle', root/'cache', **kwargs)
            self.assertEqual(calls, {'load':2,'prepare':2,'ideal':1})
            result = preparation.prepare_bundle(jobs, root/'bundle', root/'cache', **kwargs)
            self.assertEqual(calls, {'load':4,'prepare':4,'ideal':4})
            # CV seed is intentionally outside every expensive stage.
            reseeded = preparation.prepare_bundle(jobs, root/'new_seed', root/'cache', seed=10, **kwargs)
            self.assertEqual(calls, {'load':4,'prepare':4,'ideal':4})
            changed = [dict(job) for job in jobs]
            changed[0]['source_identity'] = {**changed[0]['source_identity'], 'native_cache':'v2'}
            preparation.prepare_bundle(changed, root/'updated_source', root/'cache', **kwargs)
            self.assertEqual(calls, {'load':5,'prepare':5,'ideal':5})
            preparation.adopt_bundle(result['bundle_path'], root/'adopted', n_folds=2, seed=3030, progress=None)
            with patch.object(preparation.inputs, 'assemble_session_records', side_effect=AssertionError('no second copy')):
                reused = preparation.adopt_bundle(result['bundle_path'], root/'adopted', n_folds=2, seed=3030, progress=None)
            self.assertTrue(reused['reused'])


if __name__ == '__main__':
    unittest.main()
