"""Replicate-aware aggregation and plotting contracts for the stage-1 RW audit."""
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import vlrw_audit_plot as plotting


def fixture():
    curves, probes, summary = [], [], []
    cases = ("single_low", "single_high", "reversal_sharp", "reversal_typical",
             "reversal_broad", "reversal_short_visits", "reversal_trial_resets",
             "reversal_moving_fixed_sd", "reversal_moving_sm3")
    for update in ("rate_shared", "rate_local"):
        for case in cases:
            for gain in (.12943203646762825, .5, 1.):
                for replicate in (0, 1):
                    for phase, time in (("before", 1.), ("after", 3.)):
                        for site in ("left", "right", "all"):
                            base = dict(case=case, update=update, gain=gain,
                                        replicate=replicate, phase=phase, site=site)
                            expected = .25 if site == "left" else .75
                            value = expected + .1*replicate
                            curves.append(dict(**base, time_sec=time, eligible_sec=2.,
                                n_rewards=1, true_expected_count=2.*expected,
                                predicted_count=2.*value, n_steps=60))
                            probes.append(dict(**base, time_sec=time,
                                               true_rate=expected, predicted_rate=value))
                            summary.append(dict(**base, eligible_sec=2., true_rate=expected,
                                predicted_rate=value, observed_rate=.5, rmse=.1*replicate,
                                tail_true_rate=expected, tail_predicted_rate=value,
                                mean_overlap=.2, local_gain=.2*gain,
                                local_tau_proxy_sec=1./(.2*gain), clipped_update_l1=0.))
    return dict(curves=pd.DataFrame(curves), probes=pd.DataFrame(probes),
                summary=pd.DataFrame(summary), options=dict(duration_sec=4., reversal_sec=2.))


class RwAuditPlotTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_curves_pool_counts_not_row_rates(self):
        result = fixture()
        row = result["curves"].iloc[[0]].copy()
        row["eligible_sec"] = 8.
        row["predicted_count"] = 8.
        row["true_expected_count"] = 8.
        result["curves"] = pd.concat([result["curves"], row], ignore_index=True)
        tables = plotting.aggregate_curves(result)
        first = tables["within"].loc[
            (tables["within"]["case"] == "single_low") &
            (tables["within"].gain == .12943203646762825) &
            (tables["within"].replicate == 0) &
            (tables["within"].time_sec == 1.) &
            (tables["within"].site == "left")].iloc[0]
        self.assertAlmostEqual(first.predicted_rate, .85)

    def test_repeated_rows_do_not_create_independent_streams(self):
        result = fixture()
        extra = result["probes"].loc[result["probes"].replicate == 0]
        result["probes"] = pd.concat([result["probes"], extra, extra], ignore_index=True)
        row = plotting.aggregate_probes(result)["summary"].iloc[0]
        self.assertEqual(row.predicted_rate_count, 2)
        self.assertAlmostEqual(row.predicted_rate_mean, .8)
        self.assertAlmostEqual(row.predicted_rate_sem, .05)

    def test_gain_selection_does_not_include_nearby_gain(self):
        result = fixture()
        extra = result["probes"].copy()
        extra["gain"] = .129433
        result["probes"] = pd.concat([result["probes"], extra], ignore_index=True)
        selected = plotting.aggregate_probes(result, gain=.12943203646762825)["within"]
        self.assertEqual(len(selected.gain.unique()), 1)
        with self.assertRaisesRegex(ValueError, "No probes match"):
            plotting.aggregate_probes(result, gain=0.)

    def test_zero_exposure_is_undefined_not_zero_rate(self):
        result = fixture()
        result["curves"]["eligible_sec"] = 0.
        within = plotting.aggregate_curves(result)["within"]
        self.assertTrue(within.predicted_rate.isna().all())

    def test_summary_keeps_sites_and_phases_separate(self):
        result = plotting.aggregate_summary(fixture())["summary"]
        self.assertEqual(set(result.site), {"left", "right", "all"})
        self.assertEqual(set(result.phase), {"before", "after"})
        self.assertTrue((result.predicted_rate_count == 2).all())

    def test_stationary_figure_does_not_mutate_input(self):
        result = fixture()
        before = result["curves"].copy(deep=True)
        fig = plotting.plot_stationary(result)
        self.assertEqual(len(fig.axes), 2)
        self.assertEqual(len(fig.axes[0].lines), 4)
        pd.testing.assert_frame_equal(result["curves"], before)
        fig.canvas.draw()

    def test_reversal_figure_and_relative_time(self):
        fig = plotting.plot_reversals(fixture())
        self.assertEqual(sum(ax.get_visible() for ax in fig.axes), 7)
        np.testing.assert_allclose(fig.axes[0].lines[0].get_xdata(), [-1., 1.])
        self.assertIn("Probe rate", fig.axes[0].get_ylabel())
        fig.canvas.draw()

    def test_gain_summary_has_no_fitted_time_constant_claim(self):
        fig = plotting.plot_gain_summary(fixture())
        self.assertEqual(len(fig.axes), 4)
        self.assertIn("not a fitted", fig.axes[2].get_title())
        fig.canvas.draw()

    def test_tail_error_does_not_cancel_between_sites(self):
        result = fixture()
        table = result["summary"]
        table["tail_predicted_rate"] = table.tail_true_rate
        table.loc[table.site == "left", "tail_predicted_rate"] += 1.
        table.loc[table.site == "right", "tail_predicted_rate"] -= 1.
        tables = plotting._gain_diagnostics(result, "rate_shared")
        np.testing.assert_allclose(tables["within"].tail_rmse, 1.)

    def test_all_scope_is_not_added_to_its_constituent_sites(self):
        result = fixture()
        table = result["curves"]
        table.loc[table.site != "all", "predicted_count"] = 100.
        fig = plotting.plot_stationary(result)
        np.testing.assert_allclose(fig.axes[0].lines[0].get_ydata(), [.8, .8])

    def test_missing_update_and_empty_phase_rejected(self):
        with self.assertRaisesRegex(ValueError, "update must"):
            plotting.plot_stationary(fixture(), update="legacy")
        result = fixture()
        result["summary"]["phase"] = "before"
        with self.assertRaisesRegex(ValueError, "Post-reversal"):
            plotting.plot_gain_summary(result)

    def test_nested_runner_settings_reversal_time(self):
        result = fixture()
        result["settings"] = {"options": result.pop("options")}
        fig = plotting.plot_reversals(result)
        np.testing.assert_allclose(fig.axes[0].lines[0].get_xdata(), [-1., 1.])


if __name__ == "__main__":
    unittest.main()
