"""Saved-table plotting contracts for the PH gain audit, without simulations."""
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import vlph_gain_audit_plot as plotting


def fixture():
    profiles, pairs, credit = [], [], []
    for case in ("reversal_typical", "reversal_broad", "reversal_short_visits",
                 "reversal_moving_sm3"):
        for replicate in (0, 1):
            credit.append(dict(case=case, replicate=replicate,
                               mean_reward_overlap=.2+.2*replicate,
                               other_origin_fraction=.1+.1*replicate))
            for reference_alpha in (.12943203646762824, .5, 1.):
                for mode in ("fixed_alpha", "profiled_alpha"):
                    for readout in ("recorded_clip", "unclipped"):
                        base = dict(case=case, replicate=replicate, mode=mode,
                                    readout=readout, reference_alpha=reference_alpha)
                        for eta in (0., .1, .5, 1.):
                            error = abs(eta-.5)*(replicate+1)
                            profiles.append(dict(**base, eta=eta,
                                selected_alpha=reference_alpha,
                                reference_kl_total=error,
                                probability_rms=error*.001,
                                associability_rms=error*.1,
                                effective_gain_rms=error*.05,
                                reward_increment_rms=error*.01,
                                raw_map_rms=error*.02,
                                map_js=error*.0001,
                                rate_rms=error*.03,
                                delta_rms=error*.004,
                                selected_alpha_at_boundary=False))
                        pairs.append(dict(**base, eta_low=.1, eta_high=1.,
                                          probability_rms=(replicate+1)*.0001))
    return dict(profiles=pd.DataFrame(profiles), pairs=pd.DataFrame(pairs),
                credit=pd.DataFrame(credit), settings=dict(reference_eta=.5))


class PhGainAuditPlotTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_profiles_collapse_within_stream_before_sem(self):
        result = fixture()
        duplicate = result["profiles"].loc[result["profiles"].replicate == 0]
        result["profiles"] = pd.concat([result["profiles"], duplicate, duplicate], ignore_index=True)
        summary = plotting.aggregate_profiles(result, eta=0.)["summary"]
        self.assertTrue((summary.reference_kl_total_count == 2).all())
        np.testing.assert_allclose(summary.reference_kl_total_mean, .75)
        np.testing.assert_allclose(summary.reference_kl_total_sem, .25)

    def test_reference_gain_filter_does_not_merge_close_values(self):
        result = fixture()
        duplicate = result["profiles"].copy()
        duplicate["reference_alpha"] = .129433
        result["profiles"] = pd.concat([result["profiles"], duplicate], ignore_index=True)
        within = plotting.aggregate_profiles(result, reference_alpha=.12943203646762824)["within"]
        self.assertEqual(len(within.reference_alpha.unique()), 1)

    def test_readout_filter_is_explicit(self):
        within = plotting.aggregate_profiles(fixture(), readout="unclipped")["within"]
        self.assertEqual(set(within.readout), {"unclipped"})
        with self.assertRaisesRegex(ValueError, "No rows match"):
            plotting.aggregate_profiles(fixture(), readout="unknown")

    def test_probability_rms_remains_raw_probability(self):
        summary = plotting.aggregate_pairs(fixture())["summary"]
        np.testing.assert_allclose(summary.probability_rms_mean, .00015)
        fig = plotting.plot_gain_comparison(fixture())
        np.testing.assert_allclose(fig.axes[0].lines[0].get_ydata(), .00015)

    def test_pairs_have_two_independent_streams(self):
        summary = plotting.aggregate_pairs(fixture())["summary"]
        self.assertTrue((summary.probability_rms_count == 2).all())
        np.testing.assert_allclose(summary.probability_rms_sem, .00005)

    def test_credit_is_not_replicated_across_gain_and_eta(self):
        summary = plotting.aggregate_credit(fixture())["summary"]
        self.assertEqual(len(summary), 4)
        self.assertTrue((summary.mean_reward_overlap_count == 2).all())
        np.testing.assert_allclose(summary.mean_reward_overlap_mean, .3)

    def test_eta_profile_figure_and_input_unchanged(self):
        result = fixture()
        before = result["profiles"].copy(deep=True)
        fig = plotting.plot_eta_profiles(result)
        self.assertEqual(len(fig.axes), 6)
        self.assertIn("Expected transition KL", fig.axes[0].get_ylabel())
        self.assertIn("Selected physical alpha", fig.axes[4].get_ylabel())
        pd.testing.assert_frame_equal(result["profiles"], before)
        fig.canvas.draw()

    def test_eta_profile_subset(self):
        fig = plotting.plot_eta_profiles(fixture(), etas=(.1, .5, 1.))
        np.testing.assert_allclose(fig.axes[0].lines[0].get_xdata(), [.1, .5, 1.])
        with self.assertRaisesRegex(ValueError, "No profile eta"):
            plotting.plot_eta_profiles(fixture(), etas=(.25,))

    def test_gain_comparison_figure(self):
        fig = plotting.plot_gain_comparison(fixture())
        self.assertEqual(len(fig.axes), 4)
        self.assertIn("Reference physical alpha", fig.axes[2].get_xlabel())
        fig.canvas.draw()

    def test_readout_comparison_uses_shared_log_raw_probability(self):
        result = fixture()
        table = result["pairs"]
        table.loc[table.readout == "unclipped", "probability_rms"] *= 100.
        fig = plotting.plot_readout_comparison(result)
        self.assertEqual(len(fig.axes), 4)
        self.assertTrue(all(ax.get_yscale() == "log" for ax in fig.axes))
        np.testing.assert_allclose(fig.axes[0].lines[0].get_ydata(), .00015)
        np.testing.assert_allclose(fig.axes[0].lines[3].get_ydata(), .015)
        self.assertIn("raw probability; log scale", fig.axes[0].get_ylabel())
        fig.canvas.draw()

    def test_readout_comparison_preserves_zero_and_input(self):
        result = fixture()
        result["pairs"]["probability_rms"] = 0.
        before = result["pairs"].copy(deep=True)
        fig = plotting.plot_readout_comparison(result)
        self.assertTrue(all(ax.get_yscale() == "linear" for ax in fig.axes))
        pd.testing.assert_frame_equal(result["pairs"], before)
        fig.canvas.draw()

    def test_readout_comparison_requires_both_readouts(self):
        result = fixture()
        result["pairs"] = result["pairs"].loc[result["pairs"].readout == "recorded_clip"]
        with self.assertRaisesRegex(ValueError, "No pair rows match"):
            plotting.plot_readout_comparison(result)

    def test_credit_figure_fraction_bounds(self):
        fig = plotting.plot_credit(fixture())
        self.assertEqual(len(fig.axes), 2)
        self.assertEqual(fig.axes[1].get_ylim(), (0., 1.))
        fig.canvas.draw()

    def test_chain_keeps_different_units_separate(self):
        fig = plotting.plot_chain(fixture())
        self.assertEqual(len(fig.axes), 6)
        self.assertIn("rewards/s", fig.axes[2].get_ylabel())
        self.assertIn("rewards/s", fig.axes[3].get_ylabel())
        self.assertIn("nats", fig.axes[4].get_ylabel())
        self.assertIn("raw probability", fig.axes[5].get_ylabel())
        fig.canvas.draw()

    def test_missing_chain_metric_is_actionable(self):
        result = fixture()
        result["profiles"] = result["profiles"].drop(columns="reward_increment_rms")
        with self.assertRaisesRegex(ValueError, "missing chain metrics"):
            plotting.plot_chain(result)

    def test_unavailable_pair_endpoints_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "No pair rows match"):
            plotting.plot_gain_comparison(fixture(), eta_low=0.)


if __name__ == "__main__":
    unittest.main()
