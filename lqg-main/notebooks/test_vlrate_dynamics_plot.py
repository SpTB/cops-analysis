"""Plotting and independent-history aggregation contracts, without simulations."""
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import vlrate_dynamics_plot as plotting


def fixture():
    aligned, maps, profiles, extremes = [], [], [], []
    for update in ("legacy", "rate_local", "rate_shared"):
        for gain in (.25, .5):
            for replicate in range(2):
                for mode in ("fixed_alpha", "profiled_alpha"):
                    for eta in (0., .1, .5, 1.):
                        base = dict(update=update, source_alpha_equivalent=gain,
                                    replicate=replicate, mode=mode, eta=eta,
                                    reference_eta=.5)
                        profiles.append(dict(**base, selected_alpha=gain,
                                             selected_alpha_equivalent=gain + eta * .1))
                        for block in range(2):
                            for time in (-.25, .25, .75):
                                row = dict(**base, reference_type="jump", anchor="strong_evidence",
                                           anchor_kind="surprising_reward", time_sec=time,
                                           n_steps=15, block=block)
                                value = replicate + block * .2
                                aligned.append(dict(**row, associability=.5,
                                    effective_rate=gain*.5, reward_surprise=.8 if time > 0 else np.nan,
                                    omission_surprise=.2, value_abs_error=eta*.01,
                                    probability_abs_error=eta*.001, transition_kl=eta*.01,
                                    positive_update_integral=value, negative_update_integral=.1))
                                maps.append(dict(**row, map_js=eta * .01 + value * .01))
                    extremes.append(dict(update=update, source_alpha_equivalent=gain,
                        replicate=replicate, mode=mode, eta_low=0., eta_high=1.,
                        associability_rms=.1, effective_rate_rms=.02, value_difference_rms=.01,
                        probability_rms=.001, transition_kl_total=replicate+gain,
                        map_js=.002*(replicate+gain)))
    return dict(aligned=pd.DataFrame(aligned), map_alignment=pd.DataFrame(maps),
                profiles=pd.DataFrame(profiles), eta_extremes=pd.DataFrame(extremes))


class RateDynamicsPlotTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_equal_history_weight_not_reverse_count(self):
        result = fixture()
        # Ten duplicate reversals in stream 0 must not turn 2 streams into 12.
        extra = result["aligned"].loc[result["aligned"].replicate == 0]
        result["aligned"] = pd.concat([result["aligned"], extra] * 4, ignore_index=True)
        tables = plotting.aggregate_chain(result)
        row = tables["summary"].iloc[0]
        self.assertEqual(row.positive_update_integral_count, 2)
        self.assertAlmostEqual(row.positive_update_integral_mean, .6)
        self.assertAlmostEqual(row.positive_update_integral_sem, .5)

    def test_map_snapshots_keep_saved_common_times(self):
        result = fixture()
        result["map_alignment"]["time_sec"] += .1
        tables = plotting.aggregate_chain(result)
        np.testing.assert_allclose(np.sort(tables["map_summary"].time_sec.unique()), [-.15, .35, .85])

    def test_missing_candidate_rejected(self):
        with self.assertRaisesRegex(ValueError, "no candidate"):
            plotting.aggregate_chain(fixture(), candidate_etas=(.25,))

    def test_invalid_eta_rejected(self):
        with self.assertRaisesRegex(ValueError, "distinct finite"):
            plotting.aggregate_chain(fixture(), candidate_etas=(.5, .5))

    def test_unavailable_anchor_rejected(self):
        with self.assertRaisesRegex(ValueError, "No traces"):
            plotting.aggregate_chain(fixture(), anchor_kind="omission_exposure")

    def test_summary_source_filter_and_stream_count(self):
        tables = plotting.summary_tables(fixture(), source_alpha_equivalent=.25)
        self.assertEqual(len(tables["by_source"]), 6)
        self.assertTrue((tables["pooled"].transition_kl_total_count == 2).all())
        np.testing.assert_allclose(tables["pooled"].transition_kl_total_mean, .75)

    def test_chain_figure(self):
        result = fixture()
        before = result["aligned"].copy(deep=True)
        fig = plotting.plot_chain(result)
        self.assertEqual(len(fig.axes), 18)
        self.assertEqual(fig.axes[0].get_ylim(), (-.025, 1.025))
        self.assertIn("Physical gain", fig.axes[6].get_ylabel())
        pd.testing.assert_frame_equal(result["aligned"], before)
        fig.canvas.draw()

    def test_compensation_figure(self):
        fig = plotting.plot_summary(fixture())
        self.assertEqual(len(fig.axes), 3)
        self.assertIn("legacy-equivalent", fig.axes[2].get_ylabel())
        fig.canvas.draw()

    def test_update_figure(self):
        fig = plotting.plot_updates(fixture())
        self.assertEqual(len(fig.axes), 6)
        self.assertIn("deg² / s per step", fig.axes[0].get_ylabel())
        fig.canvas.draw()

    def test_missing_update_integral_rejected(self):
        result = fixture()
        result["aligned"] = result["aligned"].drop(columns="negative_update_integral")
        with self.assertRaisesRegex(ValueError, "physical update integrals"):
            plotting.plot_updates(result)

    def test_update_shared_axes_do_not_clip_later_columns(self):
        result = fixture()
        table = result["aligned"]
        table.loc[table["update"] == "rate_shared", "negative_update_integral"] = 100.
        fig = plotting.plot_updates(result)
        self.assertGreater(fig.axes[3].get_ylim()[1], 100.)


if __name__ == "__main__":
    unittest.main()
