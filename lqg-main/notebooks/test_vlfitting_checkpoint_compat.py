"""Only the reviewed, numerically identical cast preserves checkpoint hashes."""
import ast
import hashlib
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

import vlfitting as core
import vlfitting_checkpoint_compat as compatibility


def reviewed_sources():
    source = Path(core.__file__).read_bytes()
    signature = hashlib.sha256(source).hexdigest()
    if signature in compatibility.COMPATIBLE_SHA256:
        old = compatibility.checkpoint_source_bytes('vlfitting.py', source)
        return source, old
    if signature == compatibility.LEGACY_SHA256:
        new = source.decode('utf-8').replace('\r\n', '\n')
        for after, before in compatibility._REVERSE_PATCH:
            if new.count(before) != 1:
                raise AssertionError('Original source context changed')
            new = new.replace(before, after)
        return new.encode('utf-8'), source
    raise unittest.SkipTest('This core variant is intentionally not eligible for the narrow source alias')


class CheckpointCompatibility(unittest.TestCase):
    def test_exact_reviewed_patch_reconstructs_verified_original_in_both_line_endings(self):
        patched, original = reviewed_sources()
        for newline in ('\n', '\r\n'):
            with self.subTest(newline=newline):
                source = patched.decode('utf-8').replace('\r\n', '\n').replace('\n', newline).encode()
                self.assertIn(hashlib.sha256(source).hexdigest(), compatibility.COMPATIBLE_SHA256)
                restored = compatibility.checkpoint_source_bytes('vlfitting.py', source)
                self.assertEqual(restored, original)
                self.assertEqual(hashlib.sha256(restored).hexdigest(), compatibility.LEGACY_SHA256)

    def test_other_filenames_and_unknown_sources_are_never_normalized(self):
        for name, source in (('vlfitting.py', b'unknown source'),
                             ('vlfitting_learners.py', b'other scientific source')):
            self.assertEqual(compatibility.checkpoint_source_bytes(name, source), source)
        patched, _ = reviewed_sources()
        self.assertEqual(compatibility.checkpoint_source_bytes('other.py', patched), patched)

    def test_any_further_code_or_precision_change_invalidates_the_alias(self):
        patched, _ = reviewed_sources()
        for changed in (patched+b'\n# another code edit\n',
                        patched.replace(b'.astype(values.dtype)', b'.astype(aw.dtype)'),
                        patched.replace(b'switch_cap=5.0', b'switch_cap=4.0')):
            with self.subTest(digest=hashlib.sha256(changed).hexdigest()):
                self.assertNotEqual(changed, patched)
                self.assertNotIn(hashlib.sha256(changed).hexdigest(), compatibility.COMPATIBLE_SHA256)
                self.assertEqual(compatibility.checkpoint_source_bytes('vlfitting.py', changed), changed)

    def test_entire_input_fingerprint_matches_the_original_implementation(self):
        patched, original = reviewed_sources()
        if hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest() not in compatibility.COMPATIBLE_SHA256:
            self.skipTest('Run this integration assertion after installing the reviewed core patch')
        node = next(n for n in ast.parse(original.decode('utf-8')).body
                    if isinstance(n, ast.FunctionDef) and n.name == '_fingerprint')
        module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
        namespace = dict(vars(core))

        class OriginalSourcePath:
            def __init__(self, path):
                self.path = Path(path)

            def with_name(self, name):
                return type(self)(self.path.with_name(name))

            def read_bytes(self):
                return original if self.path.name == 'vlfitting.py' else self.path.read_bytes()

        namespace['Path'] = OriginalSourcePath
        exec(compile(module, '<verified-original-fingerprint>', 'exec'), namespace)
        legacy_fingerprint = namespace['_fingerprint']
        data = dict(sessions=[dict(session_id='test_session',
            steps=pd.DataFrame(dict(trial=[1, 1], time=[0., .1], evidence=[.3, .4])),
            events=pd.DataFrame(dict(trial=[1], reward_time_abs=[.05])))])
        config = dict(models=['no_learning', 'rescorla_wagner'], seed=2026)
        prepared = dict(frame=pd.DataFrame(dict(row=[0, 1], xi=[.2, .8])),
            histories=[dict(kernel=np.arange(6).reshape(2, 3), rate=.5)])
        for inputs in (None, prepared):
            with self.subTest(prepared=inputs is not None):
                self.assertEqual(core._fingerprint(data, config, inputs),
                                 legacy_fingerprint(data, config, inputs))
        previous = core._fingerprint(data, config, prepared)
        data['sessions'][0]['events'].loc[0, 'reward_time_abs'] = .07
        self.assertNotEqual(previous, core._fingerprint(data, config, prepared))


if __name__ == '__main__':
    unittest.main()
