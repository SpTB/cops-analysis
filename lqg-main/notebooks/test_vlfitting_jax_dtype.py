"""Regression contracts for the mixed-replay Gaussian-alignment scatter.

This module uses unittest (not pytest), so the WSL CPU validation environment
can run it without installing new packages. No experimental data are loaded.
"""
from __future__ import annotations

import importlib.util
import inspect
import re
import unittest
import warnings

import numpy as np

import vlfitting as fitting
import vlfitting_learners as learners
from test_vlfitting_learners import fixture


CASES = {
    'positive_evidence': np.array([1.7]),
    'rescorla_wagner': np.array([1.7]),
    'pearce_hall': np.array([1.7, .65]),
    'dual_timescale': np.array([.5, .4, .5]),
}
BOUNDS = dict(gain_bounds=(0., 5.), fast_min=1.5, min_gap=1.)


def _dataset():
    session = fixture()
    steps = session['steps']
    steps['gaze_x_px'], steps['gaze_y_px'] = steps.t_left_x_px+.1, steps.t_left_y_px+.1
    steps['reward_center_x_px'], steps['reward_center_y_px'] = 5., 0.
    steps['sensory_sd_TLeft_deg'], steps['sensory_sd_TRight_deg'] = .7, .7
    steps['sm3_sensorimotor_latency_ms'] = 200.
    steps['target_visibility'] = .9
    steps['vl_score_mask'] = True
    steps.loc[steps.index[:8], 'vl_score_mask'] = False
    xi = (np.eye(3)*.94+(1-np.eye(3))*.03)/3
    for j, name in enumerate(fitting.XI):
        steps[name] = xi.ravel()[j]
    session.update(animal='lychee', dataset='exp1', session_id='exp1_lychee_dtype_s01',
                   date='2026.07.29', session=1, block=1)
    return dict(sessions=[session], animal='lychee')


def _legacy_objective_builder():
    """Recover ONLY the former implicit-scatter line as a test oracle.

    All production learning, alignment, likelihood and gradient code is reused.
    The former behavior remains executable in current JAX; a later JAX may
    reject this deliberately invalid oracle after the new path has passed.
    """
    source = inspect.getsource(fitting._forward_learner_objective)
    expression = re.compile(
        r'(?m)^([ \t]*)updates = aw\[:, None\]\*values\[src\]\n'
        r'\1numerator = jnp\.zeros_like\(values, dtype=updates\.dtype\)'
        r'\.at\[dst\]\.add\(updates\)\.astype\(values\.dtype\)')
    source, count = expression.subn(
        lambda match: match[1]+'numerator = jnp.zeros_like(values).at[dst].add(aw[:, None]*values[src])',
        source)
    if count != 1:
        raise AssertionError('The production path must accumulate promoted updates before casting the completed numerator')
    namespace = dict(fitting.__dict__)
    exec(compile(source, '<former-implicit-scatter-oracle>', 'exec'), namespace)
    return namespace['_forward_learner_objective']


@unittest.skipUnless(importlib.util.find_spec('jax'), 'JAX is not installed')
class MixedScatterDtypeContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax
        jax.config.update('jax_enable_x64', True)
        cls.prepared = {}
        for precision in ('mixed', 'float64'):
            prepared = fitting.prepare_dataset(_dataset(), grid_shape=7, engine='jax',
                sensory_representation='provided', max_gap_sec=.101,
                # This tiny fixture samples at only 10 Hz, unlike the 30 Hz
                # task. A wider TEST-ONLY Gaussian window exercises multiple
                # source contributions to each scatter destination.
                latency_spread_ms=125., min_bout_age_sec=0, jax_precision=precision)
            arrays, _ = fitting.static_arrays(prepared['frame'],
                np.ones(len(prepared['frame']), dtype=bool))
            weight = np.linspace(.8, 1.2, len(prepared['frame']))
            # Nonzero directional readout effects make this a real learning-
            # sensitivity test, rather than a vacuous all-zero gradient check.
            theta = np.zeros(17)
            theta[[0, 4, 9]] = [-1., -2., -1.5]
            theta[[1, 5, 10]] = [1., .8, 1.2]
            theta[[2, 6, 11]] = [.25, .2, .3]
            cls.prepared[precision] = prepared, arrays, weight, theta

    def test_mixed_precision_boundaries_are_intentional(self):
        import jax.numpy as jnp
        for precision, dtype in (('mixed', np.float32), ('float64', np.float64)):
            with self.subTest(precision=precision):
                prepared, _, _, _ = self.prepared[precision]
                history = prepared['histories'][0]
                values = learners.jax_replay_arrays('rescorla_wagner',
                    jnp.array([1.7, 0., 0.]), learners.prepare_jax_arrays(history),
                    history['inverse_order'])
                self.assertEqual(np.dtype(values.dtype), np.dtype(dtype))
                alignment = prepared['operators'][0][0]
                self.assertEqual(np.asarray(alignment['weights']).dtype, np.dtype('float64'))
                update = (jnp.asarray(alignment['weights'])[:, None]
                    *values[jnp.asarray(alignment['source_rows'])])
                # Legacy JAX promotes the ENTIRE scatter to the update dtype,
                # adds in float64, then casts the completed sum back to the
                # original buffer dtype. Do not round each update early.
                self.assertEqual(np.dtype(update.dtype), np.dtype('float64'))
                numerator = jnp.zeros_like(values, dtype=update.dtype).at[
                    jnp.asarray(alignment['destination_rows'])].add(update).astype(values.dtype)
                self.assertEqual(np.dtype(numerator.dtype), np.dtype(dtype))

    def test_real_gaussian_alignment_contains_duplicate_destinations(self):
        for precision in self.prepared:
            with self.subTest(precision=precision):
                alignment = self.prepared[precision][0]['operators'][0][0]
                destination = np.asarray(alignment['destination_rows'])
                self.assertGreater(len(destination), len(np.unique(destination)))
                self.assertTrue(np.all(np.asarray(alignment['weights']) > 0))

    def test_all_four_families_are_warning_free_and_preserve_objective_and_gradient(self):
        legacy_builder = _legacy_objective_builder()
        for precision in ('mixed', 'float64'):
            prepared, arrays, weight, theta = self.prepared[precision]
            for family, coordinates in CASES.items():
                with self.subTest(precision=precision, family=family):
                    # Each builder creates a new JIT object. A prior compiled
                    # trace therefore cannot hide the dtype warning.
                    with warnings.catch_warnings():
                        warnings.simplefilter('error', FutureWarning)
                        new = fitting._forward_learner_objective(family, prepared,
                            arrays, weight, BOUNDS, 'event_exposure', 1e-5)
                        new_value, new_gradient = new(coordinates, theta)
                    self.assertTrue(np.isfinite(new_value))
                    self.assertTrue(np.isfinite(new_gradient).all())
                    self.assertTrue((np.abs(new_gradient) > 1e-10).all(),
                        msg=f'{family}/{precision}: gradients must actually probe every learner coordinate')
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always', FutureWarning)
                        old = legacy_builder(family, prepared, arrays, weight,
                            BOUNDS, 'event_exposure', 1e-5)
                        try:
                            old_value, old_gradient = old(coordinates, theta)
                        except (TypeError, ValueError) as error:
                            # Future JAX may reject only the invalid old path.
                            # The complete new warning-as-error path above
                            # must still run and pass in that version.
                            if precision != 'mixed' or not any(
                                word in str(error).lower() for word in ('scatter', 'cast', 'dtype')):
                                raise
                            continue
                    mismatch = [w for w in caught if issubclass(w.category, FutureWarning)
                        and 'scatter inputs have incompatible types' in str(w.message)]
                    self.assertEqual(bool(mismatch), precision == 'mixed')
                    self.assertEqual(new_value, old_value)
                    np.testing.assert_array_equal(new_gradient, old_gradient)


if __name__ == '__main__':
    unittest.main(verbosity=2)
