"""Higher-order normalizer checks for the unchanged continuous readout model."""
import unittest

import numpy as np
from scipy.special import ndtr

import vlendpoint_likelihood as spatial


class CellQuadratureTests(unittest.TestCase):
    def setUp(self):
        self.grid = spatial.SpatialGrid(np.linspace(-3, 3, 9), np.linspace(-2, 3, 11))
        x, y = np.meshgrid(self.grid.x_deg, self.grid.y_deg)
        self.fields = np.stack((.2*x+.1*y+.05*x*y+1,
                                np.exp(-((x-1)**2+y*y)/2),
                                np.exp(-(x*x+(y+1)**2)/3)))
        self.means = np.array([[.3, -.2], [-.4, .8], [1, .1]])
        self.covariance = np.broadcast_to(np.diag([.8**2, 1.2**2]), (3, 2, 2)).copy()
        self.observed = np.array([[.13, -.27], [.48, .23], [.91, .04]])

    def test_zero_field_matches_analytic_truncated_density_and_physical_units(self):
        actual = spatial.endpoint_logpdf_cell_quadrature(
            self.grid, np.zeros(self.grid.shape), self.means, self.covariance,
            self.observed, rho=3, quadrature_order=3)
        sd = np.array([.8, 1.2])
        gaussian = (-np.log(2*np.pi)-np.log(sd).sum()
                    -.5*np.sum(((self.observed-self.means)/sd)**2, axis=1))
        support = np.prod(ndtr((np.array([3, 3])-self.means)/sd)
                          -ndtr((np.array([-3, -2])-self.means)/sd), axis=1)
        np.testing.assert_allclose(actual, gaussian-np.log(support), atol=1e-6)
        # Scaling every spatial coordinate by c changes a 2D density by c^-2.
        c = 2.5
        scaled = spatial.endpoint_logpdf_cell_quadrature(
            spatial.SpatialGrid(self.grid.x_deg*c, self.grid.y_deg*c),
            np.zeros(self.grid.shape), self.means*c, self.covariance*c*c,
            self.observed*c, rho=3, quadrature_order=3)
        np.testing.assert_allclose(scaled, actual-2*np.log(c), atol=1e-12)

    def test_constant_utility_cancels_and_provider_batches_match(self):
        called = []
        def provider(indices):
            called.extend(indices.tolist())
            return self.fields[indices]
        array = spatial.endpoint_logpdf_cell_quadrature(
            self.grid, self.fields, self.means, self.covariance, self.observed, rho=2,
            batch_size=3, quadrature_order=3)
        streamed = spatial.endpoint_logpdf_cell_quadrature(
            self.grid, provider, self.means, self.covariance, self.observed, rho=2,
            batch_size=1, quadrature_order=3)
        shifted = spatial.endpoint_logpdf_cell_quadrature(
            self.grid, self.fields+1000, self.means, self.covariance, self.observed, rho=2,
            quadrature_order=3)
        np.testing.assert_allclose(array, streamed, atol=1e-12)
        np.testing.assert_allclose(array, shifted, atol=1e-10)
        self.assertEqual(called, [0, 1, 2])
        constant = spatial.endpoint_logpdf_cell_quadrature(
            self.grid, np.ones(self.grid.shape)*5, self.means, self.covariance,
            self.observed, rho=10)
        null = spatial.endpoint_logpdf_cell_quadrature(
            self.grid, self.fields, self.means, self.covariance, self.observed, rho=0)
        np.testing.assert_allclose(constant, null, atol=1e-12)

    def test_nonuniform_rectangular_cells_have_correct_total_area(self):
        grid = spatial.SpatialGrid(np.array([-4., -1., -.5, 3.]), np.array([-2., 0., .4, 1.]))
        for order in (1, 3, 5):
            rule = spatial._cell_quadrature_rule(grid, order)
            self.assertAlmostEqual(rule.weights.sum(), 21., delta=1e-12)
            self.assertTrue(np.all(rule.weights > 0))
            self.assertTrue(np.all(rule.points[:, 0] > -4))
            self.assertTrue(np.all(rule.points[:, 0] < 3))
        # A bilinear utility remains the same continuous function after any
        # nested refinement of its underlying representation.
        x, y = np.meshgrid(self.grid.x_deg, self.grid.y_deg)
        coarse = .2*x+.1*y+.05*x*y+1
        fine = spatial.SpatialGrid(np.linspace(-3, 3, 17), np.linspace(-2, 3, 21))
        xf, yf = np.meshgrid(fine.x_deg, fine.y_deg)
        values = .2*xf+.1*yf+.05*xf*yf+1
        a = spatial.endpoint_logpdf_cell_quadrature(
            self.grid, coarse, self.means, self.covariance, self.observed, rho=2, quadrature_order=5)
        b = spatial.endpoint_logpdf_cell_quadrature(
            fine, values, self.means, self.covariance, self.observed, rho=2, quadrature_order=5)
        np.testing.assert_allclose(a, b, atol=1e-9)

    def test_cell_order_converges_and_unsupported_observations_remain_explicit(self):
        three = spatial.endpoint_logpdf_cell_quadrature(
            self.grid, self.fields, self.means, self.covariance, self.observed, rho=2, quadrature_order=3)
        five = spatial.endpoint_logpdf_cell_quadrature(
            self.grid, self.fields, self.means, self.covariance, self.observed, rho=2, quadrature_order=5)
        np.testing.assert_allclose(three, five, atol=2e-6)
        outside = self.observed.copy()
        outside[1, 0] = 3.01
        with self.assertRaises(ValueError):
            spatial.endpoint_logpdf_cell_quadrature(
                self.grid, self.fields, self.means, self.covariance, outside, rho=2)
        result = spatial.endpoint_logpdf_cell_quadrature(
            self.grid, self.fields, self.means, self.covariance, outside, rho=2, outside='minus_inf')
        self.assertTrue(np.isneginf(result[1]))
        with self.assertRaises(ValueError):
            spatial.endpoint_logpdf_cell_quadrature(
                self.grid, self.fields, self.means, self.covariance, self.observed, quadrature_order=0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
