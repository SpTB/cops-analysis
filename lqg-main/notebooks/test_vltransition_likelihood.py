"""Small data-free parity tests for the shared transition objectives.

Set VSG_DEPENDENCY_DIR when testing a partial worktree whose data-loader
dependencies live in another checkout. No sessions or model artifacts are read.
"""
import importlib.util
import os
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
dependencies = os.environ.get('VSG_DEPENDENCY_DIR')
if dependencies:
    sys.path.insert(0, dependencies)
spec = importlib.util.spec_from_file_location('vltransition_likelihood', HERE/'vltransition_likelihood.py')
scoring = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = scoring
spec.loader.exec_module(scoring)
spec = importlib.util.spec_from_file_location('joint_likelihood_under_test', HERE/'vallearn_joint.py')
joint = importlib.util.module_from_spec(spec)
spec.loader.exec_module(joint)


class SharedTransitionTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2026)

    def test_arbitrary_states_soft_counts_and_partial_risk_sets(self):
        for k in (2, 3, 5):
            rates = self.rng.lognormal(-1, 1, (80, k, k))*(1-np.eye(k))
            counts = self.rng.random((80, k, k))
            counts /= counts.sum(axis=(1, 2), keepdims=True)
            counts[::5, 0] = 0  # risk masking must not renormalize the other origins
            duration = self.rng.uniform(.001, .1, 80)
            weight = self.rng.random(80)
            weight[::3] = 0
            discrete = scoring.transition_nll(rates, counts, duration, weight=weight)
            parts = scoring.transition_nll(rates, counts, duration, weight=weight,
                                           likelihood='event_exposure', return_parts=True)
            self.assertAlmostEqual(discrete, parts['loss'], places=11)
            self.assertAlmostEqual(parts['loss'], parts['survival_loss']+parts['event_loss'], places=12)

    def test_extreme_rates_and_zero_hazards(self):
        rates = np.asarray([[[0, 0], [0, 0]], [[0, 1e6], [1e-20, 0]]], float)
        counts = np.asarray([[[.5, 0], [0, .5]], [[0, .5], [.5, 0]]])
        duration = np.asarray([.1, .033])
        values = [scoring.transition_nll(rates, counts, duration, likelihood=mode)
                  for mode in scoring.LIKELIHOODS]
        self.assertTrue(np.all(np.isfinite(values)))
        self.assertAlmostEqual(*values, places=10)

    def arrays(self, n=100):
        arrays = {key: self.rng.normal(size=n) for key in (
            'value_left_z', 'value_right_z', 'sensory_left', 'sensory_right',
            'gaze_left_z', 'gaze_right_z', 'ambiguity',
        )}
        for key in ('sensory_left', 'sensory_right', 'ambiguity'):
            arrays[key] = abs(arrays[key])
        arrays.update(switch_lr_controls=self.rng.normal(size=(n, 5)),
                      switch_rl_controls=self.rng.normal(size=(n, 5)),
                      duration=self.rng.uniform(.01, .06, n))
        counts = self.rng.random((n, 3, 3))*.01+np.eye(3)[None]
        arrays['xi'] = counts/counts.sum(axis=(1, 2), keepdims=True)
        return arrays

    def test_numpy_jax_values_gradients_and_fitting(self):
        if joint.jax is None:
            self.skipTest('JAX unavailable')
        arrays = self.arrays()
        theta = np.asarray([-1, .2, .1, .1, -1, .2, .1, .1, .1,
                            -1, .2, .5, 0, 0, 0, 0, 0])
        weights = self.rng.uniform(.5, 1.5, len(arrays['duration']))
        weights[::3] = 0
        jnp = joint.jnp
        ja = {key: jnp.asarray(value) for key, value in arrays.items()}
        values = []
        gradients = []
        for mode in scoring.LIKELIHOODS:
            value, gradient = joint._joint_value_and_grad_jax(
                jnp.asarray(theta), ja, jnp.asarray(weights), jnp.asarray(0.),
                jnp.asarray(0.), mode,
            )
            expected = joint._joint_training_loss(theta, arrays, weights, mode)
            self.assertAlmostEqual(float(value), expected, places=11)
            values.append(float(value))
            gradients.append(np.asarray(gradient))
        self.assertAlmostEqual(*values, places=11)
        np.testing.assert_allclose(*gradients, rtol=1e-8, atol=1e-10)
        for backend in ('numpy', 'jax'):
            fits = [joint._fit_joint_hazard(
                None, None, np.ones(len(weights), bool), threshold_smoothness=None,
                cost_bounds=(0, 0), gamma_bounds=(0, 5), l2=.001,
                maxiter=4, arrays=arrays, optimizer_backend=backend, likelihood=mode,
            ) for mode in scoring.LIKELIHOODS]
            self.assertAlmostEqual(fits[0]['training_nll'], fits[1]['training_nll'], places=6)
            for fit in fits:
                parts = fit['training_loss_parts']
                self.assertAlmostEqual(parts['event_loss']+parts['survival_loss'],
                                       fit['training_nll'], places=9)

    def test_unknown_likelihood_rejected_before_fitting(self):
        with self.assertRaises(ValueError):
            joint._fit_joint_hazard(None, None, [], threshold_smoothness=None,
                                    cost_bounds=(0, 0), gamma_bounds=(0, 5),
                                    l2=0, maxiter=1, likelihood='events_only')

    def test_existing_predictions_can_be_decomposed_without_refit(self):
        arrays = self.arrays(12)
        theta = np.asarray([-1, .2, .1, .1, -1, .2, .1, .1, .1,
                            -1, .2, .5, 0, 0, 0, 0, 0])
        probability = joint._joint_transition_probabilities(theta, arrays)
        frame = pd.DataFrame({'model': ['example']*12, 'fold': [1]*12,
                              'duration_sec': arrays['duration'], 'weight': np.ones(12)})
        for index, column in enumerate(joint.XI_COLUMNS):
            i, j = divmod(index, 3)
            frame['observed_'+column[7:]] = arrays['xi'][:, i, j]
            frame['conditional_'+column[7:]] = probability[:, i, j]
        parts = joint.joint_likelihood_diagnostics({'predictions': frame})
        expected = joint._joint_training_loss(theta, arrays, np.ones(12))
        self.assertAlmostEqual(parts.nll_contribution.sum(), expected, places=12)

    def test_omitted_heldout_values_do_not_contaminate_training(self):
        arrays = self.arrays(20)
        train = np.arange(20) < 10
        arrays['value_left_z'][~train] = np.nan
        arrays['value_right_z'][~train] = np.nan
        for backend in ('numpy', 'jax') if joint.jax is not None else ('numpy',):
            fitted = joint._fit_joint_hazard(
                None, None, train, threshold_smoothness=None,
                cost_bounds=(0, 0), gamma_bounds=(0, 5), l2=.001,
                maxiter=2, arrays=arrays, optimizer_backend=backend,
                likelihood='event_exposure',
            )
            self.assertTrue(np.isfinite(fitted['training_nll']))


if __name__ == '__main__':
    unittest.main()
