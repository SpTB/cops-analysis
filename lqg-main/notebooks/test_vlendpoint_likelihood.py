"""CPU-only scientific/contract checks; run this file with the project Python."""
import unittest

import numpy as np
from scipy.special import ndtr

import vlendpoint_likelihood as endpoint


class EndpointLikelihoodTests(unittest.TestCase):
    def setUp(self):
        self.grid = endpoint.SpatialGrid(np.linspace(-4, 4, 61), np.linspace(-3, 3, 55))
        x, y = np.meshgrid(self.grid.x_deg, self.grid.y_deg)
        self.field = (x+4)/8+0.3*(y+3)/6
        self.means = np.array([[0.2, -0.3], [-0.5, 0.8], [1.0, 0.2]])
        self.cov = np.array([[[0.5, 0.1], [0.1, 0.7]],
                             [[0.8, -0.1], [-0.1, 0.4]],
                             [[0.4, 0.0], [0.0, 0.6]]])
        self.observed = np.array([[0.13, -0.27], [0.48, 0.23], [0.91, 0.04]])

    def test_grid_area_order_and_validation(self):
        self.assertEqual(self.grid.shape, (55, 61))
        self.assertAlmostEqual(self.grid.weights.sum(), 48.0)
        np.testing.assert_array_equal(self.grid.points[:61, 1], -3)
        np.testing.assert_array_equal(self.grid.points[:61, 0], self.grid.x_deg)
        with self.assertRaises(ValueError):
            endpoint.SpatialGrid([0, 0, 1], [0, 1])
        with self.assertRaises(ValueError):
            endpoint.endpoint_logpdf(self.grid, self.field, self.means,
                                    np.array([[1, 2], [2, 1]]), self.observed)

    def test_bilinear_and_explicit_screen_support(self):
        values = endpoint.interpolate_field(self.grid, self.field, self.observed)
        expected = (self.observed[:, 0]+4)/8+0.3*(self.observed[:, 1]+3)/6
        np.testing.assert_allclose(values, expected, atol=1e-14)
        bad = self.observed.copy()
        bad[1, 0] = 4.01
        with self.assertRaises(ValueError):
            endpoint.endpoint_logpdf(self.grid, self.field, self.means, self.cov, bad)
        self.assertTrue(np.isneginf(endpoint.endpoint_logpdf(
            self.grid, self.field, self.means, self.cov, bad, outside="minus_inf")[1]))

    def test_zero_pull_constant_field_and_integral(self):
        zero = endpoint.endpoint_predictions(self.grid, self.field, self.means, self.cov,
                                             self.observed, rho=0)
        constant = endpoint.endpoint_predictions(self.grid, np.full(self.grid.shape, 108.3),
                                                 self.means, self.cov, self.observed, rho=20)
        np.testing.assert_allclose(zero["logpdf"], constant["logpdf"], atol=1e-13)
        np.testing.assert_allclose(zero["mean"], constant["mean"], atol=1e-13)
        field = endpoint._field_batch(self.field, np.arange(3), self.grid, 3)
        density, mass, *_ = endpoint._batch_distribution(
            self.grid, field, self.means, self.cov, 8.0, 1.0, 1.0)
        np.testing.assert_allclose(mass.sum(axis=1), 1, atol=1e-13)
        np.testing.assert_allclose(np.exp(density)@self.grid.weights, 1, atol=1e-13)
        shifted = endpoint.endpoint_logpdf(self.grid, self.field+10000,
                                           self.means, self.cov, self.observed, rho=8)
        actual = endpoint.endpoint_logpdf(self.grid, self.field,
                                          self.means, self.cov, self.observed, rho=8)
        np.testing.assert_allclose(shifted, actual, atol=1e-10)

    def test_truncated_gaussian_density_has_area_units(self):
        grid = endpoint.SpatialGrid(np.linspace(-1.5, 1.8, 401), np.linspace(-2, 2.5, 451))
        mu = np.array([[0.3, -0.2]])
        sd = np.array([0.8, 1.0])
        y = np.array([[0.11, -0.23]])
        logpdf = endpoint.endpoint_logpdf(grid, np.zeros(grid.shape), mu, np.diag(sd**2), y)[0]
        gaussian = -np.log(2*np.pi)-np.log(sd).sum()-0.5*np.sum(((y[0]-mu[0])/sd)**2)
        support_mass = np.prod(ndtr((np.array([1.8, 2.5])-mu[0])/sd)
                               - ndtr((np.array([-1.5, -2])-mu[0])/sd))
        self.assertAlmostEqual(logpdf, gaussian-np.log(support_mass), delta=1e-5)

    def test_streaming_fields_and_candidate_diagnostics(self):
        fields = np.stack([self.field, self.field*0.5, self.field*1.5])
        called = []
        def provider(indices):
            called.extend(indices.tolist())
            return fields[indices]
        actual = endpoint.endpoint_predictions(self.grid, provider, self.means,
                                                self.cov, self.observed, rho=4, batch_size=1)
        expected = endpoint.endpoint_predictions(self.grid, fields, self.means,
                                                  self.cov, self.observed, rho=4, batch_size=3)
        np.testing.assert_allclose(actual["logpdf"], expected["logpdf"], atol=1e-13)
        np.testing.assert_allclose(actual["covariance"], expected["covariance"], atol=1e-13)
        self.assertEqual(called, [0, 1, 2])
        comparison = endpoint.compare_spatial_fields(self.grid, fields, fields,
                                                       self.means, self.cov, rho_a=4)
        np.testing.assert_allclose(comparison["kl_a_to_b_nats"], 0, atol=1e-13)
        comparison = endpoint.compare_spatial_fields(self.grid, fields, -fields,
                                                       self.means, self.cov, rho_a=4)
        self.assertTrue(np.all(comparison["kl_a_to_b_nats"] > 0))
        self.assertTrue(np.all(comparison["mean_endpoint_separation_deg"] > 0))

    def test_multimodal_field_not_replaced_by_center(self):
        x, y = np.meshgrid(self.grid.x_deg, self.grid.y_deg)
        bimodal = np.exp(-((x-2)**2+y**2)/0.35)+np.exp(-((x+2)**2+y**2)/0.35)
        base = endpoint.endpoint_predictions(self.grid, bimodal, np.zeros((1, 2)),
                                              np.eye(2)*2, rho=0)
        pulled = endpoint.endpoint_predictions(self.grid, bimodal, np.zeros((1, 2)),
                                                np.eye(2)*2, rho=8)
        self.assertAlmostEqual(pulled["mean"][0, 0], 0, delta=1e-12)
        self.assertGreater(pulled["covariance"][0, 0, 0], base["covariance"][0, 0, 0])

    def test_training_only_rho_fit_and_continuous_sampler(self):
        grid = endpoint.SpatialGrid(np.linspace(-4, 4, 41), np.linspace(-4, 4, 41))
        x, _ = np.meshgrid(grid.x_deg, grid.y_deg)
        field = x+4
        means = np.zeros((350, 2))
        covariance = np.eye(2)*0.36
        sampled = endpoint.sample_endpoints(grid, field, means, covariance, rho=0.7, seed=12)
        y = sampled["endpoints"]
        self.assertFalse(np.all(np.isin(y[:, 0], grid.x_deg)))
        mask = np.arange(len(means)) < 280
        fitted = endpoint.fit_spatial_pull(grid, field, means, covariance, y, mask,
                                            rho_bounds=(0, 2), batch_size=32)
        self.assertTrue(fitted["success"])
        self.assertAlmostEqual(fitted["rho"], 0.7, delta=0.25)
        changed_test = y.copy()
        changed_test[~mask] = [-3, -3]
        other = endpoint.fit_spatial_pull(grid, field, means, covariance, changed_test, mask,
                                           rho_bounds=(0, 2), batch_size=32)
        self.assertAlmostEqual(fitted["rho"], other["rho"], delta=1e-12)
        self.assertNotAlmostEqual(fitted["heldout_nll"], other["heldout_nll"])
        self.assertLess(fitted["heldout_nll"], -np.mean(endpoint.endpoint_logpdf(
            grid, field, means[~mask], covariance, y[~mask], rho=0)))

    def test_null_scale_and_composite_are_explicit(self):
        fitted = endpoint.fit_spatial_pull(
            self.grid, self.field, self.means, self.cov, self.observed,
            np.array([True, True, False]), rho_bounds=(0, 0), fit_scale=True,
        )
        self.assertEqual(fitted["rho"], 0)
        self.assertGreater(fitted["endpoint_scale"], 0)
        combined = endpoint.composite_mean_nll([0.1, 0.3], [2, 4, 6], endpoint_weight=0.25)
        self.assertAlmostEqual(combined["composite_mean_nll"], 1.2)
        self.assertEqual(combined["objective_kind"], "composite_not_exact_joint")
        with self.assertRaises(ValueError):
            endpoint.composite_mean_nll([0.2], [4], endpoint_weight=-1)

    def test_spatially_constant_training_field_has_no_identified_pull(self):
        fields = np.stack([np.full(self.grid.shape, 0.5),
                           np.full(self.grid.shape, 2.0), self.field])
        mask = np.array([True, True, False])
        fitted = endpoint.fit_spatial_pull(
            self.grid, fields, self.means, self.cov, self.observed, mask,
            rho_bounds=(0, 10), initial_rho=7, fit_scale=True,
        )
        self.assertEqual(fitted["rho"], 0)
        self.assertFalse(fitted["pull_identified"])
        self.assertIn("spatially constant training fields; rho not identified", fitted["message"])
        self.assertTrue(fitted["optimizer_success"])
        # Held-out variation cannot make a flat training objective identified;
        # the same optional endpoint-noise scale is still fitted fairly.
        null = endpoint.fit_spatial_pull(
            self.grid, fields, self.means, self.cov, self.observed, mask,
            rho_bounds=(0, 0), fit_scale=True,
        )
        self.assertAlmostEqual(fitted["endpoint_scale"], null["endpoint_scale"], delta=1e-12)
        np.testing.assert_allclose(fitted["logpdf"], null["logpdf"], atol=1e-12)
        self.assertTrue(all(item["rho"] == 0 for item in fitted["history"]))
        ordinary = endpoint.fit_spatial_pull(
            self.grid, self.field, self.means, self.cov, self.observed, mask,
            rho_bounds=(0, 10),
        )
        self.assertTrue(ordinary["pull_identified"])


if __name__ == "__main__":
    unittest.main()
