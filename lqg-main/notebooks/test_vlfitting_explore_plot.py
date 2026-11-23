"""Optimizer-free exploratory diagnostics, including the task-informed reference."""
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import vlfitting_plot as core
import vlfitting_explore_plot as plots
from test_vlfitting_plot import fixture


def six_family_fit():
    result = fixture()
    predictions = result["predictions"]
    reference = predictions.loc[predictions.model.eq("no_learning")].assign(model="ideal_observer")
    result["predictions"] = pd.concat([predictions, reference], ignore_index=True)
    parameters = result["fold_parameters"]
    reference_params = parameters.loc[parameters.model.eq("no_learning")].assign(model="ideal_observer")
    result["fold_parameters"] = pd.concat([parameters, reference_params], ignore_index=True)
    return result


class ExploreDiagnosticTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_ideal_display_order_and_color_without_changing_five_default_families(self):
        fitted_defaults = tuple(core.FAMILIES)
        figure, axes, table = plots.plot_fit(six_family_fit())
        self.assertEqual(tuple(core.FAMILIES), fitted_defaults)
        self.assertNotIn("ideal_observer", fitted_defaults)
        self.assertEqual(tuple(core.DISPLAY_FAMILIES), plots.MODEL_ORDER)
        self.assertEqual(plots.MODEL_ORDER[1], "ideal_observer")
        labels = [tick.get_text() for tick in axes[0, 0].get_xticklabels()]
        self.assertEqual(labels[1], "Perfect")
        self.assertEqual(core._label("ideal_observer"), "Perfect learner (ideal observer)")
        self.assertEqual(len(axes[0, 0].patches), 6)
        self.assertEqual(len({core._color(model) for model in plots.MODEL_ORDER}), 6)
        figure.canvas.draw()

    def test_each_session_uses_its_own_r2_null(self):
        metrics, counts = plots.trial_count_r2_table(six_family_fit(), models=("ideal_observer",))
        session_rows = metrics.loc[metrics.scope.eq("session")]
        self.assertEqual(len(session_rows), 8)
        for row in session_rows.itertuples(index=False):
            current = counts.loc[counts.session_id.eq(row.session_id) & counts.transition_family.eq(row.transition_family)]
            y, p = current.observed_count.to_numpy(), current.predicted_count.to_numpy()
            expected_null = np.sum((y-y.mean())**2)
            expected_residual = np.sum((y-p)**2)
            self.assertAlmostEqual(row.null_ss, expected_null)
            self.assertAlmostEqual(row.residual_ss, expected_residual)
        pooled = metrics.loc[metrics.scope.eq("pooled")]
        reference, _ = core.trial_count_r2_table({**six_family_fit(), "predictions":
            six_family_fit()["predictions"].loc[lambda table: table.model.eq("ideal_observer")]})
        np.testing.assert_allclose(pooled.r2, reference.r2, equal_nan=True)

    def test_standalone_r2_draws_pooled_bars_and_physical_session_dots(self):
        figure, axes, metrics, counts = plots.plot_trial_count_r2(six_family_fit())
        self.assertEqual(len(axes), 4)
        self.assertEqual(len(axes[0].patches), 6)
        self.assertEqual(len(axes[0].collections), 6)
        self.assertEqual(set(metrics.scope), {"pooled", "session"})
        self.assertEqual(len(counts), 6*4*4)
        figure.canvas.draw()

    def test_ambiguous_animal_pooling_is_rejected_and_selector_works(self):
        result = six_family_fit()
        other = result["predictions"].assign(animal="kaki")
        result["predictions"] = pd.concat([result["predictions"], other], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "animal"):
            plots.plot_trial_count_r2(result)
        _, _, metrics, counts = plots.plot_trial_count_r2(result, animal="lychee", models="ideal_observer")
        self.assertEqual(set(metrics.animal), {"lychee"})
        self.assertEqual(set(counts.model), {"ideal_observer"})

    def test_constant_or_single_trial_session_r2_is_undefined(self):
        result = six_family_fit()
        result["predictions"] = result["predictions"].loc[lambda table: table.trial.eq(1)]
        metrics, _ = plots.trial_count_r2_table(result)
        self.assertTrue(metrics.loc[metrics.scope.eq("session"), "r2"].isna().all())

    def test_standard_figures_are_delegated_not_reimplemented(self):
        for name in ("plot_fit", "plot_parameters", "plot_interval_r2", "plot_calibration",
                     "plot_bout_hazard", "plot_reward_closer", "plot_value_direction", "plot_value_gaze"):
            self.assertIs(getattr(plots, name), getattr(core, name))
        _, _, parameters = plots.plot_parameters(six_family_fit())
        self.assertIn("ideal_observer", set(parameters.model))
        self.assertFalse(parameters.loc[parameters.model.eq("ideal_observer"), "group"].eq("Learning").any())


if __name__ == "__main__":
    unittest.main()
