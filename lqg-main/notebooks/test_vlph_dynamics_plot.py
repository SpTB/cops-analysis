"""Aggregation tests independent of JAX/simulator installations."""
import unittest

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import vlph_dynamics_plot as plots


def fixture():
    aligned, cv, contrasts, profiles, anchors, endpoints = [], [], [], [], [], []
    for replicate, values in ((0, [0., 10.]), (1, [100.])):
        for eta in (0., .5, 1.):
            for mode in ('fixed_alpha', 'profiled_alpha'):
                base = dict(true_alpha=.5, true_eta=.5, replicate=replicate, eta=eta, mode=mode)
                for block, value in enumerate(values):
                    aligned.append(dict(**base, block=block, anchor='strong_evidence', time_sec=.25,
                                        associability=value/100, effective_rate=value/200,
                                        value_abs_error=value, probability_abs_error=value/100,
                                        reward_rate_per_s=2., reward_surprise=.8,
                                        omission_surprise=.2, eligible_fraction=.5))
                for fold, loss, n_trials in ((0, 1., 1), (1, 3., 3)):
                    cv.append(dict(**base, fold=fold, n_test_trials=n_trials,
                                   test_nll=loss, test_nll_minus_truth=loss, selected_alpha=.5))
                profiles.append(dict(**base, selected_alpha=.5, nll=1., nll_minus_truth=0.))
                contrasts.append(dict(**base, selected_alpha=.5, probability_rms=.2,
                                      map_js=.03, effective_rate_rms=.1))
        for mode in ('fixed_alpha', 'profiled_alpha'):
            endpoints.append(dict(true_alpha=.5, true_eta=.5, replicate=replicate, mode=mode,
                                  alpha_eta0=.5, alpha_eta1=.5, probability_rms=.9,
                                  map_js=.4, effective_rate_rms=.3))
        for anchor in ('first_reward', 'strong_evidence'):
            anchors.append(dict(true_alpha=.5, true_eta=.5, replicate=replicate,
                                anchor=anchor, observed=True, delay_active_sec=2.+replicate,
                                delay_trials=.1+replicate, block=1))
            anchors.append(dict(true_alpha=.5, true_eta=.5, replicate=replicate,
                                anchor=anchor, observed=False, delay_active_sec=np.nan,
                                delay_trials=np.nan, block=2))
    return dict(aligned=pd.DataFrame(aligned), cv=pd.DataFrame(cv),
                profiles=pd.DataFrame(profiles), contrasts=pd.DataFrame(contrasts),
                anchors=pd.DataFrame(anchors), eta_extremes=pd.DataFrame(endpoints))


class PlotAggregationTests(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    def test_jumps_not_independent_replicates(self):
        within, summary = plots.aggregate_aligned(fixture())
        part = summary.loc[(summary['mode'] == 'fixed_alpha') & (summary.eta == 0)].iloc[0]
        self.assertAlmostEqual(part.value_abs_error_mean, (5.+100.)/2)
        self.assertEqual(part.value_abs_error_count, 2)
        self.assertAlmostEqual(part.value_abs_error_std, np.std([5., 100.], ddof=1))

    def test_cv_folds_weighted_before_replicates(self):
        within, summary = plots.aggregate_cv(fixture())
        self.assertTrue(np.allclose(within.test_nll, 2.5))
        self.assertTrue(np.all(summary.test_nll_count == 2))
        self.assertTrue(np.allclose(summary.test_nll_std, 0))

    def test_censored_anchors_do_not_become_zero(self):
        result = fixture()
        result['anchors'].loc[(result['anchors'].replicate == 1), 'observed'] = False
        within, summary = plots.evidence_delay_tables(result)
        first = within.loc[(within.replicate == 0) & (within.anchor == 'first_reward')].iloc[0]
        self.assertEqual(first.delay_active_sec, 2.)
        self.assertEqual(first.censored_fraction, .5)
        second = within.loc[(within.replicate == 1) & (within.anchor == 'first_reward')].iloc[0]
        self.assertTrue(np.isnan(second.delay_active_sec))
        self.assertEqual(second.censored_fraction, 1.)
        mean = summary.loc[summary.anchor == 'first_reward'].iloc[0]
        self.assertEqual(mean.delay_active_sec_mean, 2.)
        self.assertEqual(mean.delay_active_sec_count, 1)
        self.assertEqual(mean.censored_fraction_count, 2)

    def test_endpoint_distance_uses_direct_pairwise_table(self):
        tables = plots.summary_tables(fixture())
        self.assertTrue(np.allclose(tables['eta_endpoints'].probability_rms_mean, .9))
        # Both candidates have .2 error to truth; subtracting would wrongly give zero.
        self.assertTrue(np.allclose(tables['eta_endpoints'].map_js_mean, .4))

    def test_stable_controls_never_pooled_with_real_jumps(self):
        result = fixture()
        for name in ('anchors', 'aligned'):
            jump = result[name].assign(reference_type='jump')
            stable = jump.copy().assign(reference_type='stable_control')
            if name == 'anchors':
                stable['delay_active_sec'] = stable['delay_active_sec']+100.
            else:
                stable['value_abs_error'] = stable['value_abs_error']+100.
            result[name] = pd.concat([jump, stable], ignore_index=True)
        _, default = plots.aggregate_aligned(result)
        self.assertTrue(np.allclose(default.value_abs_error_mean, 52.5))
        _, delays = plots.evidence_delay_tables(result)
        self.assertTrue(np.allclose(delays.delay_active_sec_mean, 2.5))
        specificity = plots.evidence_specificity_tables(result)['evidence_specificity']
        self.assertTrue(np.allclose(specificity.delay_active_sec_jump_minus_stable_mean, -100.))
        figure = plots.plot_evidence_specificity(result)
        figure.canvas.draw()

    def test_all_plot_functions_render(self):
        result = fixture()
        for function in (plots.plot_evidence_delay, plots.plot_dynamics,
                         plots.plot_evidence_channels, plots.plot_profiles):
            figure = function(result)
            figure.canvas.draw()
            self.assertGreater(len(figure.axes), 0)

    def test_positive_eta_selector_excludes_zero(self):
        result = fixture()
        figure = plots.plot_dynamics(result, candidate_etas=(.5, 1.))
        labels = [text.get_text() for text in figure.legends[0].get_texts()]
        self.assertEqual(labels, ['Eta=0.5 (truth)', 'Eta=1'])
        profile = plots.plot_profiles(result, candidate_etas=(.5, 1.))
        np.testing.assert_allclose(profile.axes[0].lines[0].get_xdata(), [.5, 1.])
        with self.assertRaisesRegex(ValueError, 'unavailable'):
            plots.plot_dynamics(result, candidate_etas=(.25,))

    def test_native_trace_keeps_reward_timestamp(self):
        n = 8
        trace = dict(onset_sec=np.tile(np.arange(4)*.25, 2),
                     offset_sec=np.tile((np.arange(4)+1)*.25, 2),
                     trial_index=np.repeat([0, 1], 4),
                     has_reward=np.arange(n) == 5,
                     event_time_sec=np.where(np.arange(n) == 5, .3, np.nan),
                     reward_surprise=np.where(np.arange(n) == 5, .8, np.nan),
                     associability_pre_step=np.full(n, .6),
                     associability_pre_reward=np.full(n, .6),
                     associability_post_reward=np.full(n, .7),
                     eligible_duration_pre_reward_sec=np.full(n, .25),
                     eligible_duration_post_reward_sec=np.zeros(n),
                     omission_surprise_pre_segment=np.full(n, .2),
                     omission_surprise_post_segment=np.full(n, .2))
        anchors = pd.DataFrame([dict(block=1, anchor='jump', jump_active_sec=1.,
                                     block_stop_index=8),
                                dict(block=1, anchor='strong_evidence', jump_active_sec=1.,
                                     block_stop_index=8, observed=True, anchor_active_sec=1.3)])
        checkpoint = dict(trace=trace, anchors=anchors,
                          profiles=pd.DataFrame([dict(true_alpha=.5, true_eta=.5, replicate=0)]))
        figure = plots.plot_surprise_trace(checkpoint, window=(-1, 1))
        figure.canvas.draw()
        scatter = figure.axes[0].collections[0]
        self.assertAlmostEqual(float(scatter.get_offsets()[0, 0]), .3)


if __name__ == '__main__':
    unittest.main()
