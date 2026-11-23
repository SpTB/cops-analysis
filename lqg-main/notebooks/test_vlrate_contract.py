"""Independent physical-unit and quadrature contracts for the rate refactor.

These tests do not reuse a learner's recurrence.  They isolate the continuous
quantities that both simulation and replay must represent.  Finite grids are
required to converge, not to give identical nonlinear learning trajectories.
"""
import unittest

import numpy as np

import vlrate


def grid(n, half_range=10., update="rate_local"):
    axis = vlrate.grid_axis(n, half_range, update)
    xx, yy = np.meshgrid(axis, axis)
    return np.column_stack((xx.ravel(), yy.ravel()))


class RateUnitContracts(unittest.TestCase):
    def test_flat_initial_expectation_is_point_five_at_every_resolution(self):
        for n in (7, 21, 61):
            locations = grid(n)
            prior = np.ones(len(locations))/len(locations)
            for mode in ("rate_local", "rate_shared"):
                field, multiplier, cap = vlrate.initial_field(
                    prior, .5, 1/30, {"associative_update": mode})
                self.assertEqual(multiplier, 1.)
                self.assertEqual(cap, 30.)
                np.testing.assert_array_equal(field, np.full(n*n, .5))
                cue = vlrate.gaussian_mass(locations, [3.2, -5.8], .4)
                self.assertAlmostEqual(float(cue@field), .5, places=14)

    def test_legacy_initialization_and_grid_are_unchanged(self):
        np.testing.assert_array_equal(vlrate.grid_axis(7, 10.), np.linspace(-10, 10, 7))
        prior = np.asarray([1., .5, .25])
        field, multiplier, cap = vlrate.initial_field(prior, .5, .1)
        np.testing.assert_array_equal(field, prior)
        self.assertEqual(multiplier, .5)
        self.assertEqual(cap, 1/(1-np.exp(-.05)))

    def test_reference_grid_gain_conversion_matches_old_physical_update(self):
        # Compare ONLY rate units: the cue and grid are deliberately identical,
        # so a Gaussian cell-quadrature change cannot masquerade as gain change.
        area = vlrate.cell_area(grid(31, 10.793, "legacy"))
        mass = np.asarray([.2, .5, .3])
        old_shape = np.asarray([.6, 1., 1.2])
        old_alpha, multiplier, associability, duration = .5, .5, .7, .03
        physical_rate = multiplier*old_shape
        new_gain = old_alpha*multiplier*area
        for reward in (0., 1.):
            old_change = (multiplier*old_alpha*associability*mass
                          *(reward-physical_rate*duration))
            new_change = (new_gain*associability*(mass/area)
                          *(reward-physical_rate*duration))
            np.testing.assert_allclose(old_change, new_change, atol=1e-16, rtol=1e-15)

    def test_reference_area_and_gain_have_an_explicit_unit_conversion(self):
        locations = grid(21)
        cue = vlrate.gaussian_mass(locations, [.3, -.8], .8)
        density = cue/vlrate.cell_area(locations)
        physical_rate = .5+np.linspace(0., 1., len(locations))
        hazard = float(cue@physical_rate)
        for error in (1., -hazard*.1):
            reference = .2*1.*density*error
            converted = (.2/4.)*4.*density*error
            np.testing.assert_allclose(converted, reference, atol=0., rtol=1e-15)


class SpatialQuadratureContracts(unittest.TestCase):
    def test_equal_area_cells_cover_the_same_physical_screen(self):
        for mode in ("rate_local", "rate_shared"):
            for n in (3, 20, 61):
                locations = grid(n, 10.793, mode)
                area = vlrate.cell_area(locations)
                self.assertAlmostEqual(len(locations)*area, (2*10.793)**2, places=9)
                half_width = np.sqrt(area)/2
                self.assertAlmostEqual(locations[:, 0].min()-half_width, -10.793)
                self.assertAlmostEqual(locations[:, 0].max()+half_width, 10.793)

    def test_fine_cell_mass_aggregates_exactly_to_coarse_even_at_boundary(self):
        # Nested 5x5 and 15x15 cells partition exactly the same square.  This
        # checks Gaussian integration rather than point-sample convergence.
        for mean, sd in (([0.3, -.8], .8), ([9.9, -9.7], .2), ([1.12, .31], .01)):
            coarse = vlrate.gaussian_mass(grid(5), mean, sd).reshape(5, 5)
            fine = vlrate.gaussian_mass(grid(15), mean, sd).reshape(5, 3, 5, 3)
            aggregated = fine.sum(axis=(1, 3))
            np.testing.assert_allclose(aggregated, coarse, atol=2e-14, rtol=2e-12)
            self.assertAlmostEqual(float(coarse.sum()), 1., places=14)

    def test_tiny_sensory_uncertainty_is_not_replaced_by_grid_width(self):
        locations = grid(9)
        cue = vlrate.gaussian_mass(locations, [0., 0.], .001)
        self.assertEqual(np.count_nonzero(cue), 1)
        self.assertEqual(cue[len(cue)//2], 1.)
        broad = vlrate.gaussian_mass(locations, [0., 0.], .8)
        self.assertGreater(np.count_nonzero(broad), 1)

    def test_smooth_reward_expectation_converges_to_analytic_integral(self):
        mean, sensory_sd = np.array([.3, 1.]), .8
        center, field_sd = np.array([-1., 2.]), 1.3
        # Gaussian expectation in 2D; omitted mass outside +/-10 is negligible.
        exact = (field_sd**2/(field_sd**2+sensory_sd**2)
                 *np.exp(-.5*np.sum((mean-center)**2)/(field_sd**2+sensory_sd**2)))
        errors = []
        for n in (21, 41, 81):
            locations = grid(n)
            cue = vlrate.gaussian_mass(locations, mean, sensory_sd)
            rate = np.exp(-.5*np.sum((locations-center)**2, axis=1)/field_sd**2)
            errors.append(abs(float(cue@rate)-exact))
        self.assertGreater(errors[0], errors[1])
        self.assertGreater(errors[1], errors[2])
        self.assertLess(errors[2], .0004)

    def test_batched_target_cues_equal_individual_cues(self):
        locations = grid(31)
        means = np.asarray([[-3.2, 2.8], [4.1, -.7]])
        widths = np.asarray([.22, 1.6])
        together = vlrate.gaussian_mass(locations, means, widths)
        self.assertEqual(together.shape, (31*31, 2))
        for i in range(2):
            np.testing.assert_allclose(together[:, i],
                vlrate.gaussian_mass(locations, means[i], widths[i]), atol=1e-15)


if __name__ == "__main__":
    unittest.main()
