"""Empirical epoch-clock invariance for the current mixed-precision replay.

These unittest tests run in the existing WSL JAX environment without pytest.
No experimental data, GPU, optimization, or production writes are required.
"""
from __future__ import annotations

import importlib.util
import unittest

import numpy as np
import pandas as pd

import vlfitting_learners as learners
from test_vlfitting_learners import fixture


EPOCH = 1_790_283_759.
PARAMETERS = {
    'no_learning': {'alpha':0.},
    'positive_evidence': {'alpha':1.7},
    'rescorla_wagner': {'alpha':1.7},
    'pearce_hall': {'alpha':1.7, 'eta':.65},
    'dual_timescale': {'alpha_slow':.5, 'alpha_fast':3.25, 'fast_weight':.5},
}


def clock_fixture(shift=0., *, decimal=False, long_session=False, multiple_events=False):
    """Use exactly representable clocks for bitwise origin-invariance tests."""
    session = fixture()
    steps = session['steps']
    dt = 1./30 if decimal else 1./32
    onset = np.arange(len(steps))*dt
    if long_session:
        onset[40:] = 5400.-40*dt+np.arange(40)*dt
    steps['step_onset_abs'] = onset+shift
    steps['step_offset_abs'] = onset+dt+shift
    lookup = {(int(row.trial),int(row.step)):i for i,row in steps.iterrows()}
    events = session['events']
    events['reward_time_abs'] = [onset[lookup[(int(row.trial),int(row.step))]]+.5*dt+shift
        for row in events.itertuples(index=False)]
    if multiple_events:
        first = events.iloc[0].copy()
        row = lookup[(int(first.trial),int(first.step))]
        first['reward_time_abs'] = onset[row]+.75*dt+shift
        session['events'] = pd.concat([events,pd.DataFrame([first])],ignore_index=True)
    return session


def history(session, precision):
    return learners.prepare_history(session, grid_shape=7,
        sensory_representation='provided', jax_precision=precision)


@unittest.skipUnless(importlib.util.find_spec('jax'), 'JAX is not installed')
class EmpiricalClockPrecision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax
        jax.config.update('jax_enable_x64', True)

    def test_absolute_epoch_is_rebased_before_cast_and_source_data_are_untouched(self):
        session = clock_fixture(EPOCH, multiple_events=True)
        original_steps = session['steps'].copy(deep=True)
        original_events = session['events'].copy(deep=True)
        for precision, spatial_dtype in (('mixed',np.float32),('float64',np.float64)):
            with self.subTest(precision=precision):
                prepared = history(session,precision)
                untouched = {key:prepared[key].copy() for key in ('onset','offset','event_times')}
                arrays = learners.prepare_jax_arrays(prepared)
                on, off, events = (np.asarray(arrays[i]) for i in (4,5,7))
                self.assertEqual(prepared['_jax_clock_audit']['device_dtype'],'float64')
                self.assertEqual(prepared['_jax_clock_audit']['time_origin_abs'],EPOCH)
                self.assertEqual(prepared['_jax_clock_audit']['collapsed_positive_intervals'],0)
                self.assertEqual(on.dtype,np.dtype(np.float64))
                self.assertEqual(off.dtype,np.dtype(np.float64))
                self.assertEqual(events.dtype,np.dtype(np.float64))
                self.assertEqual(np.asarray(arrays[0]).dtype,np.dtype(spatial_dtype))
                self.assertEqual(float(on[0]),0.)
                self.assertLess(float(off.max()),3.)
                np.testing.assert_array_equal(off-on,np.full(len(on),1./32,dtype=np.float64))
                valid = np.arange(events.shape[1])[None,:] < prepared['event_count'][:,None]
                self.assertGreater(events.shape[1],1)
                self.assertTrue(np.all(events[~valid] == 0.))
                self.assertTrue(np.all(events[valid] >= np.broadcast_to(on[:,None],events.shape)[valid]))
                self.assertTrue(np.all(events[valid] <= np.broadcast_to(off[:,None],events.shape)[valid]))
                np.testing.assert_array_equal(np.asarray(arrays[8]),prepared['event_count'])
                self.assertAlmostEqual(float(np.asarray(arrays[-1])[3]),.25)
                for key, source in untouched.items():
                    np.testing.assert_array_equal(prepared[key],source)
        pd.testing.assert_frame_equal(session['steps'],original_steps)
        pd.testing.assert_frame_equal(session['events'],original_events)

    def test_all_families_are_exactly_invariant_to_binary_representable_epoch_shift(self):
        for precision in ('mixed','float64'):
            base = history(clock_fixture(),precision)
            shifted = history(clock_fixture(EPOCH),precision)
            for family, parameters in PARAMETERS.items():
                with self.subTest(precision=precision,family=family):
                    original = learners.replay_values(family,parameters,base,engine='jax')
                    translated = learners.replay_values(family,parameters,shifted,engine='jax')
                    self.assertEqual(np.asarray(translated).dtype,
                        np.dtype(np.float32 if precision == 'mixed' else np.float64))
                    np.testing.assert_array_equal(original,translated)
                    if family != 'no_learning':
                        self.assertGreater(float(np.std(translated)),1e-7,
                            msg='Clock invariance must not pass merely because learning is frozen')

    def test_realistic_decimal_clocks_match_float64_replay(self):
        session = clock_fixture(EPOCH,decimal=True)
        mixed = history(session,'mixed')
        full = history(session,'float64')
        arrays = learners.prepare_jax_arrays(mixed)
        duration = np.asarray(arrays[5])-np.asarray(arrays[4])
        self.assertTrue(np.all(duration>0))
        np.testing.assert_allclose(duration,1./30,atol=3e-7,rtol=0)
        for family, parameters in PARAMETERS.items():
            with self.subTest(family=family):
                expected = learners.replay_values(family,parameters,full,engine='jax')
                actual = learners.replay_values(family,parameters,mixed,engine='jax')
                numpy_reference = learners.replay_values(family,parameters,full,engine='numpy')
                np.testing.assert_allclose(expected,numpy_reference,atol=2e-12,rtol=2e-10)
                np.testing.assert_allclose(actual,expected,atol=2e-9,rtol=2e-5)

    def test_ninety_minute_session_keeps_33ms_intervals_and_refractory_time(self):
        session = clock_fixture(EPOCH,decimal=True,long_session=True)
        prepared = history(session,'mixed')
        arrays = learners.prepare_jax_arrays(prepared)
        onset, offset = np.asarray(arrays[4]),np.asarray(arrays[5])
        self.assertGreater(float(onset.max()),5399.)
        self.assertLessEqual(float(offset.max()),5400.)
        self.assertTrue(np.all(offset>onset))
        np.testing.assert_array_equal(offset-onset,prepared['offset']-prepared['onset'])
        np.testing.assert_allclose(offset-onset,1./30,rtol=0,atol=3e-7)
        self.assertEqual(onset.dtype,np.dtype(np.float64))
        self.assertEqual(float((onset[-1]+.25)-onset[-1]),.25)

    def test_pre_fix_cached_device_arrays_are_not_reused(self):
        prepared = history(clock_fixture(EPOCH),'mixed')
        constants = [prepared[key] for key in ('credit_scale','readout_scale',
            'eligibility_tau','refractory_period','maximum_rate','value_scale')]
        versions = (
            ('observed-interval-v1','mixed',*constants),
            ('session-relative-clock-v2','mixed',float(prepared['onset'][0]),*constants),
        )
        for previous_signature in versions:
            with self.subTest(previous_version=previous_signature[0]):
                prepared['_jax_arrays_signature'] = previous_signature
                obsolete = ('this is an obsolete float32-clock cache',)
                prepared['_jax_arrays'] = obsolete
                current = learners.prepare_jax_arrays(prepared)
                self.assertIsNot(current,obsolete)
                self.assertNotEqual(prepared['_jax_arrays_signature'][0],previous_signature[0])
                self.assertEqual(float(np.asarray(current[4])[0]),0.)
                self.assertEqual(np.asarray(current[4]).dtype,np.dtype(np.float64))
                self.assertIs(learners.prepare_jax_arrays(prepared),current)


if __name__ == '__main__':
    unittest.main(verbosity=2)
