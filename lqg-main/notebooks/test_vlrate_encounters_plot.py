"""Synthetic tests for encounter-weighted PH audit displays."""
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import vlrate_encounters_plot as plots


def synthetic_result():
    visits, rewards, probes, contrasts = [], [], [], []
    for replicate in (0, 1):
        for phase in ("before", "early", "stable"):
            for site in ("old", "new"):
                for eta in (.1, .5, 1.):
                    meta = dict(replicate=replicate, phase=phase, site=site,
                                update="rate_shared", source_alpha_equivalent=.5,
                                radius_deg=2., eta=eta)
                    for duration, rate in ((1., 10.), (9., 0.)):
                        visits.append(dict(
                            **meta, eligible_sec=duration, n_rewards=duration * rate,
                            expected_count=duration * (rate + replicate),
                            omission_surprise=.4, reward_surprise=.6,
                            associability=.5, a_change=.01,
                            positive_update_integral=2. * duration,
                            negative_update_integral=duration))
                    rewards.append(dict(**meta, a_before=.4, a_after=.4 + .1 * eta,
                                        next_reward_a=.3, a_jump=.1 * eta,
                                        expected_rate=.5, reward_surprise=.6,
                                        next_reward_delay_sec=2.,
                                        positive_update_integral=1.,
                                        eligibility_lag_deg=.3))
                    probes.append(dict(**meta, probe=site, probe_rate=.5))
                for exposure, rms in ((1., 1.), (3., 3.)):
                    contrasts.append(dict(
                        replicate=replicate, phase=phase, site=site,
                        update="rate_shared", source_alpha_equivalent=.5,
                        radius_deg=2., eta_low=.1, eta_high=1.,
                        eligible_sec=exposure, probability_rms=.01 * rms,
                        associability_rms=.1 * rms, expected_rate_rms=rms))
    return {"settings": {"source_settings": {"design": {"replay_kwargs": {
                "ph_outcome_interval_sec": 1.}}}},
            "visits": pd.DataFrame(visits), "rewards": pd.DataFrame(rewards),
            "probes": pd.DataFrame(probes), "contrasts": pd.DataFrame(contrasts)}


class EncounterPlotsTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_rates_pool_counts_and_exposure_not_visit_rates(self):
        result = plots.aggregate_encounters(synthetic_result())
        within = result["within"]
        np.testing.assert_allclose(within.observed_rate, 1.)
        np.testing.assert_allclose(within.positive_update_integral_per_sec, 2.)
        np.testing.assert_allclose(within.negative_update_integral_per_sec, 1.)
        summary = result["summary"]
        np.testing.assert_allclose(summary.expected_rate_mean, 1.5)
        np.testing.assert_allclose(summary.expected_rate_sem, .5)
        self.assertTrue((summary.expected_rate_count == 2).all())

    def test_exposure_weighted_state_mean_excludes_nan(self):
        result = synthetic_result()
        result["visits"].loc[result["visits"].eligible_sec == 1, "associability"] = np.nan
        result["visits"].loc[result["visits"].eligible_sec == 9, "associability"] = .7
        np.testing.assert_allclose(
            plots.aggregate_encounters(result)["within"].associability, .7)

    def test_contrasts_pool_squares_then_root(self):
        within = plots.aggregate_eta_contrasts(synthetic_result())["within"]
        np.testing.assert_allclose(within.expected_rate_rms, np.sqrt(7.))
        np.testing.assert_allclose(within.probability_rms, .01 * np.sqrt(7.))

    def test_reward_response_equal_stream_not_equal_pooled_event_weight(self):
        result = synthetic_result()
        first = result["rewards"].loc[result["rewards"].replicate == 0].copy()
        first["a_before"] = .2
        result["rewards"] = pd.concat([
            first, first, result["rewards"].loc[result["rewards"].replicate == 1]])
        summary = plots.aggregate_reward_response(result)["summary"]
        np.testing.assert_allclose(summary.a_before_mean, .3)
        np.testing.assert_allclose(summary.a_before_sem, .1)

    def test_reward_trajectory_uses_complete_case_events(self):
        result = synthetic_result()
        extra = result["rewards"].copy()
        extra["a_before"] = .95
        extra["a_after"] = .99
        extra["next_reward_a"] = np.nan
        result["rewards"] = pd.concat([result["rewards"], extra])
        aggregated = plots.aggregate_reward_response(result)
        np.testing.assert_allclose(aggregated["within"].a_before, .4)
        np.testing.assert_allclose(aggregated["within"].n_rewards_total, 2)
        np.testing.assert_allclose(aggregated["within"].n_rewards_complete, 1)

    def test_probe_edges_are_not_averaged(self):
        result = synthetic_result()
        result["probes"]["edge"] = "start"
        end = result["probes"].copy()
        end["edge"] = "end"
        end["probe_rate"] = 8.
        result["probes"] = pd.concat([result["probes"], end])
        np.testing.assert_allclose(
            plots.aggregate_encounters(result)["probe_within"].probe_rate, .5)
        np.testing.assert_allclose(
            plots.aggregate_encounters(result, probe_edge="end")["probe_within"].probe_rate, 8.)

    def test_whole_history_contrasts_have_no_encounter_radius(self):
        result = synthetic_result()
        extra = result["contrasts"].iloc[[0]].copy()
        extra["phase"], extra["site"], extra["radius_deg"] = "all_history", "all", np.nan
        result["contrasts"] = pd.concat([result["contrasts"], extra])
        aggregated = plots.aggregate_eta_contrasts(result)
        self.assertTrue((aggregated["within"].phase == "all_history").any())
        plots.plot_eta_contrasts(result).canvas.draw()

    def test_all_figures_and_transition_units(self):
        result = synthetic_result()
        self.assertEqual(len(plots.plot_encounters(result).axes), 6)
        self.assertEqual(len(plots.plot_reward_response(result).axes), 6)
        fig = plots.plot_eta_contrasts(result)
        self.assertEqual(len(fig.axes), 3)
        self.assertEqual(fig.axes[0].get_ylabel(), "Percentage points")
        np.testing.assert_allclose(fig.axes[0].lines[0].get_ydata(), np.sqrt(7.))
        self.assertIn("not composite", fig._suptitle.get_text().lower())

    def test_empty_reward_table_is_explained_not_error(self):
        result = synthetic_result()
        result["rewards"] = pd.DataFrame()
        fig = plots.plot_reward_response(result)
        self.assertTrue(all(any("No reward" in txt.get_text() for txt in ax.texts)
                            for ax in fig.axes))

    def test_missing_probes_is_explained(self):
        result = synthetic_result()
        result.pop("probes")
        fig = plots.plot_encounters(result)
        self.assertIn("No center probes", fig.axes[-1].texts[0].get_text())

    def test_rejects_missing_filters_and_invalid_arguments(self):
        result = synthetic_result()
        for kwargs in ({"radius_deg": 3.}, {"eta": .8}, {"update": "other"},
                       {"source_alpha_equivalent": np.nan}, {"radius_deg": 0}):
            with self.assertRaises(ValueError):
                plots.aggregate_encounters(result, **kwargs)
        with self.assertRaises(ValueError):
            plots.aggregate_reward_response(result, candidate_etas=(.5, .5))
        with self.assertRaises(ValueError):
            plots.aggregate_reward_response(result, candidate_etas=(1.5,))

    def test_single_stream_sem_is_nan_but_plot_renders(self):
        result = synthetic_result()
        result = {k: (v.loc[v.replicate == 0].copy() if isinstance(v, pd.DataFrame) else v)
                  for k, v in result.items()}
        self.assertTrue(plots.aggregate_encounters(result)["summary"].expected_rate_sem.isna().all())
        plots.plot_encounters(result).canvas.draw()

    def test_surprise_mapping_uses_source_clock_and_stream_normalized_histograms(self):
        result = synthetic_result()
        aggregated = plots.aggregate_surprise_mapping(result)
        self.assertEqual(aggregated["outcome_interval_sec"], 1.)
        self.assertAlmostEqual(aggregated["omission_crossing_rate"], np.log(2.))
        widths = np.diff(aggregated["histogram_edges"])
        for _, part in aggregated["histogram_within"].groupby(["phase", "replicate"]):
            self.assertAlmostEqual(float(np.sum(part.density.to_numpy() * widths)), 1.)
        fig = plots.plot_surprise_mapping(result)
        self.assertEqual(len(fig.axes), 2)
        self.assertIn("not omission probability", fig._suptitle.get_text())
        fig.canvas.draw()

    def test_surprise_mapping_empty_omissions_and_argument_validation(self):
        result = synthetic_result()
        result["visits"]["n_rewards"] = 1.
        fig = plots.plot_surprise_mapping(result)
        self.assertIn("No reward-free", fig.axes[1].texts[0].get_text())
        with self.assertRaises(ValueError):
            plots.aggregate_surprise_mapping(result, radius_deg=3.)
        with self.assertRaises(ValueError):
            plots.aggregate_surprise_mapping(result, outcome_interval_sec=0.)
        result.pop("settings")
        with self.assertRaises(ValueError):
            plots.aggregate_surprise_mapping(result)
        plots.aggregate_surprise_mapping(result, outcome_interval_sec=2.)


if __name__ == "__main__":
    unittest.main()
