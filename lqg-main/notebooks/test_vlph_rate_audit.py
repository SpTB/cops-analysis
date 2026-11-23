"""Rate/amplitude controls must separate algebraic gauges from new beliefs."""
import unittest
import numpy as np
import vlrecover
import vlph_rate_audit as audit
from test_vlph_trace import tiny_prepared


class SpecificationTests(unittest.TestCase):
    def test_gauge_control_preserves_physical_gain(self):
        rows = audit.specifications(.5)
        gauge = rows.loc[rows.control == 'gauge_compensated']
        np.testing.assert_allclose(gauge.alpha, .05)
        np.testing.assert_allclose(gauge.physical_learning_gain, .25)
        np.testing.assert_allclose(gauge.rate_multiplier*gauge.amplitude, .5)

    def test_gain_matched_rate_controls_respect_alpha_bounds(self):
        rows = audit.specifications(1.)
        matched = rows.loc[rows.control == 'gain_matched']
        self.assertTrue((matched.alpha <= 1).all())
        np.testing.assert_allclose(matched.physical_learning_gain, .5)

    def test_invalid_settings_rejected(self):
        with self.assertRaises(ValueError):
            audit.specifications(.5, initial_rates=(0.,))
        with self.assertRaises(ValueError):
            audit.specifications(1.2)


@unittest.skipIf(vlrecover.jax is None, 'Optional JAX unavailable')
class TraceTests(unittest.TestCase):
    def test_audit_default_is_exact_current_learner(self):
        arrays = tiny_prepared()
        arrays['dt'] = np.asarray(.1)
        jarrays = {key:vlrecover.jnp.asarray(value) for key,value in arrays.items()}
        row = vlrecover.jnp.asarray([[.5,.5,.5,1.]])
        out = audit._batch_trace_jit(row,jarrays)
        expected = vlrecover.associative_internal_trace('pearce_hall',{'alpha':.5,'eta':.5},arrays)
        # Tiny fixture has a lower cap but this case never reaches either cap.
        np.testing.assert_allclose(out['delta_pre_step'][0],expected['delta_pre_step'],atol=1e-14)
        np.testing.assert_allclose(out['associability_pre_step'][0],expected['associability_pre_step'],atol=1e-14)

    def test_raw_rescaling_with_compensated_alpha_changes_no_predictions(self):
        arrays = tiny_prepared()
        arrays['dt'] = np.asarray(.1)
        arrays['initial_shape'] = np.ones(9)
        arrays['maximum_shape'] = np.asarray(100.)
        jarrays = {key:vlrecover.jnp.asarray(value) for key,value in arrays.items()}
        # w'=.1w, scale'=5, alpha'=.05 versus scale=.5, alpha=.5.
        out = audit._batch_trace_jit(vlrecover.jnp.asarray([[.5,.5,.5,1.],[.05,.5,5.,.1]]),jarrays)
        for key in ('delta_pre_step','associability_pre_step','expected_rate_pre_segment_per_s'):
            np.testing.assert_allclose(out[key][0],out[key][1],atol=1e-14)


if __name__ == '__main__':
    unittest.main()
