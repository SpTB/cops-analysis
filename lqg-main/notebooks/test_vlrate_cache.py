"""Bounded candidate-independent cue caches must not change the learner."""
import copy
import unittest
import numpy as np

import vlrate
import vlrecover
import vlsim
from test_vlrate_jax import rate_config


class AxisCacheTests(unittest.TestCase):
    def test_axis_product_equals_integrated_cell_mass(self):
        axis = vlrate.grid_axis(31, 10.793, "rate_local")
        x, y = np.meshgrid(axis, axis)
        grid = np.c_[x.ravel(), y.ravel()]
        means = np.array([[[-4., .3], [2., 1.]], [[10.7, 10.6], [-9., 2.]]])
        sd = np.array([[.001, .75], [.4, 2.]])
        px, py = vlrate.gaussian_axis_masses(grid, means, sd)
        for t in range(2):
            mass = (py[t].T[:, None, :]*px[t].T[None, :, :]).reshape(len(grid), 2)
            np.testing.assert_allclose(mass, vlrate.gaussian_mass(grid, means[t], sd[t]), atol=2e-16)


@unittest.skipIf(vlrecover.jax is None, "Optional JAX unavailable")
class ReplayCacheTests(unittest.TestCase):
    def test_cached_and_uncached_replay_all_diagnostics_match(self):
        for mode in ("rate_local", "rate_shared"):
            config = rate_config(mode)
            options = dict(config["simulator_kwargs"])
            options.pop("jax_precision")
            observed = vlsim.simulate_pearce_hall_closed_loop(
                learning_rate_scale=.6, associability_rate=.4, **options)
            cached = vlrecover._prepare_associative_jax_session(observed, config)
            uncached = vlrecover._prepare_associative_jax_session(
                observed, dict(config, associative_cue_cache_mb=0.))
            self.assertIn("sensory_mass_x", cached)
            self.assertNotIn("sensory_mass_x", uncached)
            a = vlrecover.associative_internal_trace("pearce_hall", dict(alpha=.6, eta=.4), cached)
            b = vlrecover.associative_internal_trace("pearce_hall", dict(alpha=.6, eta=.4), uncached)
            for key in a:
                np.testing.assert_allclose(a[key], b[key], atol=2e-13, rtol=2e-12, err_msg=key)

    def test_cache_budget_is_shared_across_sessions(self):
        config = rate_config("rate_local")
        options = dict(config["simulator_kwargs"])
        options.pop("jax_precision")
        observed = vlsim.simulate_prediction_error_rw_closed_loop(rw_learning_rate=.6, **options)
        limited = dict(config, associative_cue_cache_mb=.0001)
        prepared = vlrecover._prepare_associative_jax_session(observed, limited)
        self.assertNotIn("sensory_mass_x", prepared)
        config["_associative_cache_n_sessions"] = 10**9
        prepared = vlrecover._prepare_associative_jax_session(observed, config)
        self.assertNotIn("sensory_mass_x", prepared)


if __name__ == "__main__":
    unittest.main()
