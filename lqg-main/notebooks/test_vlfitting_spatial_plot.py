"""Spatial diagnostic plot contracts, entirely synthetic and CPU-only."""
import copy
import unittest
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np
import pandas as pd

import vlfitting_spatial as spatial
import vlfitting_spatial_plot as plots
from test_vlfitting_spatial import fixture


class SpatialPlots(unittest.TestCase):
    def setUp(self):
        session, model = fixture()
        flat = copy.deepcopy(model)
        flat['name'] = 'no_learning'
        flat['snapshot_beliefs'][:] = 1.
        flat['prior'][:] = 1.
        self.diagnostic = spatial.evaluate_session_maps(session,
            {'rescorla_wagner': model, 'no_learning': flat})

    def tearDown(self):
        plt.close('all')

    def test_summary_shows_censor_denominators_and_negative_skill(self):
        figure, axes, table = plots.plot_spatial_summary(self.diagnostic, field_metric='skill')
        FigureCanvasAgg(figure).draw()
        self.assertEqual(len(axes), 4)
        self.assertIn('uniform', axes[1].get_ylabel())
        self.assertLess(axes[1].get_ylim()[0], 0)
        self.assertEqual(len(axes[3].texts), 2)
        self.assertEqual(table.n_right_censored.tolist(), [2, 0])

    def test_trial_and_relocation_curves_preserve_physical_trials_and_counts(self):
        before = self.diagnostic['trials'].copy(deep=True)
        for metric in ('belief_reward', 'skill', 'overlap'):
            figure, axes, table = plots.plot_spatial_by_trial(self.diagnostic,
                session_id='synthetic', field_metric=metric)
            FigureCanvasAgg(figure).draw()
            np.testing.assert_array_equal(axes[0].lines[0].get_xdata(), np.arange(1, 8))
            figure, axes, grouped = plots.plot_spatial_after_relocation(self.diagnostic,
                max_trials=2, field_metric=metric)
            FigureCanvasAgg(figure).draw()
            self.assertLessEqual(grouped.trial_in_block.max(), 2)
            self.assertTrue(grouped.n_blocks.ge(2).all())
            if metric in ('overlap', 'belief_reward'):
                low, high = axes[1].get_ylim()
                self.assertGreaterEqual(low, 0)
                self.assertLessEqual(high, 1)
        pd.testing.assert_frame_equal(before, self.diagnostic['trials'])

    def test_primary_summary_uses_native_map_integrated_against_true_gaussian(self):
        figure, axes, table = plots.plot_spatial_summary(self.diagnostic)
        self.assertIn('reward-weighted', axes[1].get_ylabel())
        self.assertEqual(axes[1].get_ylim()[0], 0)
        self.assertLessEqual(axes[1].get_ylim()[1], 1)
        np.testing.assert_allclose([bar.get_height() for bar in axes[1].patches],
                                   table.mean_reward_weighted_belief_score)

    def test_validation_errors_are_explicit(self):
        with self.assertRaisesRegex(ValueError, 'adaptation_unit'):
            plots.plot_spatial_summary(self.diagnostic, adaptation_unit='minutes')
        with self.assertRaisesRegex(ValueError, 'field_metric'):
            plots.plot_spatial_summary(self.diagnostic, field_metric='unknown')
        with self.assertRaisesRegex(ValueError, 'No analyzed maps'):
            plots.plot_spatial_by_trial(self.diagnostic, session_id='absent')
        with self.assertRaisesRegex(ValueError, 'positive'):
            plots.plot_spatial_after_relocation(self.diagnostic, max_trials=0)

    def test_identical_ph_rw_curves_remain_distinguishable_without_changing_values(self):
        diagnostic = copy.deepcopy(self.diagnostic)
        for key in ('trials', 'blocks'):
            rw = diagnostic[key].loc[diagnostic[key].model.eq('rescorla_wagner')].copy()
            ph = rw.copy()
            ph['model'] = ph['model_name'] = 'pearce_hall'
            # PH is created first, RW last: the order that previously hid PH.
            diagnostic[key] = pd.concat([ph, rw], ignore_index=True)
        for plot in (plots.plot_spatial_by_trial, plots.plot_spatial_after_relocation):
            figure, axes, table = plot(diagnostic)
            FigureCanvasAgg(figure).draw()
            for axis in axes:
                ph = next(line for line in axis.lines if line.get_label() == 'PH')
                rw = next(line for line in axis.lines if line.get_label() == 'RW')
                np.testing.assert_array_equal(ph.get_xdata(), rw.get_xdata())
                np.testing.assert_array_equal(ph.get_ydata(), rw.get_ydata())
                self.assertEqual(ph.get_color(), '#2ca02c')
                self.assertEqual(ph.get_linestyle(), '--')
                self.assertGreater(ph.get_zorder(), rw.get_zorder())
                self.assertNotEqual(ph.get_marker(), 'None')

    def test_model_colors_do_not_change_with_order_or_subset(self):
        ordered = plots._colors(['dual_timescale', 'no_learning', 'pearce_hall', 'positive_evidence', 'rescorla_wagner'])
        subset = plots._colors(['rescorla_wagner', 'pearce_hall'])
        self.assertEqual(ordered['pearce_hall'], subset['pearce_hall'])
        self.assertEqual(ordered['rescorla_wagner'], subset['rescorla_wagner'])

    def test_all_bar_panels_follow_complexity_order_without_mutating_source(self):
        diagnostic = copy.deepcopy(self.diagnostic)
        template = diagnostic['summary'].iloc[[0]]
        shuffled = ['dual_timescale', 'pearce_hall', 'positive_evidence',
                    'no_learning', 'rescorla_wagner', 'ideal_observer']
        diagnostic['summary'] = pd.concat([
            template.assign(model=name, model_name=name) for name in shuffled], ignore_index=True)
        before = diagnostic['summary'].copy(deep=True)
        figure, axes, table = plots.plot_spatial_summary(diagnostic)
        self.assertEqual(table.model.tolist(), list(plots.MODEL_ORDER))
        expected = [plots.LABELS[name] for name in plots.MODEL_ORDER]
        for axis in axes:
            self.assertEqual([label.get_text() for label in axis.get_xticklabels()], expected)
        pd.testing.assert_frame_equal(before, diagnostic['summary'])
        self.assertEqual(plots._ordered_models(['custom', 'pearce_hall', 'no_learning']),
                         ['no_learning', 'pearce_hall', 'custom'])

    def test_reward_axis_is_data_driven_and_reference_is_one_horizontal_dashed_line(self):
        diagnostic = copy.deepcopy(self.diagnostic)
        diagnostic['summary']['mean_reward_weighted_belief_score'] = [.16, .12]
        figure, axes, table = plots.plot_spatial_summary(diagnostic)
        low, high = axes[1].get_ylim()
        self.assertEqual(low, 0)
        self.assertGreater(high, .16)
        self.assertLess(high, .3)
        reference, = axes[1].lines
        self.assertEqual(reference.get_linestyle(), '--')
        self.assertEqual(reference.get_marker(), 'None')
        self.assertEqual(reference.get_ydata()[0], reference.get_ydata()[1])
        expected = diagnostic['trials'].drop_duplicates(['session_id', 'trial']).uniform_reward_weighted_score.mean()
        self.assertAlmostEqual(reference.get_ydata()[0], expected)

    def test_available_reference_pools_unique_trials_not_duplicate_model_rows(self):
        diagnostic = copy.deepcopy(self.diagnostic)
        diagnostic['metadata']['coverage_mode'] = 'available'
        diagnostic['trials'] = pd.DataFrame(dict(
            model=['rescorla_wagner', 'rescorla_wagner', 'no_learning'],
            session_id=['a', 'a', 'a'], trial=[1, 2, 1],
            uniform_reward_weighted_score=[.1, .3, .1]))
        figure, axes, table = plots.plot_spatial_summary(diagnostic)
        reference, = axes[1].lines
        self.assertEqual(reference.get_label(), 'pooled uniform reference')
        self.assertAlmostEqual(reference.get_ydata()[0], .2)

    def test_reward_improvement_is_paired_and_static_map_stays_zero(self):
        before = self.diagnostic['trials'].copy(deep=True)
        figure, axis, table = plots.plot_spatial_reward_improvement(self.diagnostic, max_trials=2)
        FigureCanvasAgg(figure).draw()
        self.assertEqual(table.model.unique().tolist(), ['no_learning', 'rescorla_wagner'])
        for name in table.model.unique():
            origin = table.loc[table.model.eq(name) & table.trial_in_block.eq(0)]
            self.assertEqual(origin.n_blocks.item(), 2)
            self.assertEqual(origin.reward_score_gain_since_block_start.item(), 0)
        flat = table.loc[table.model.eq('no_learning')]
        np.testing.assert_array_equal(flat.reward_score_gain_since_block_start, 0)
        np.testing.assert_allclose(table.reward_weighted_belief_score
            - table.block_start_reward_weighted_belief_score,
            table.reward_score_gain_since_block_start, atol=1e-15)
        self.assertLessEqual(table.trial_in_block.max(), 2)
        self.assertEqual(axis.lines[-1].get_linestyle(), '--')
        self.assertEqual(axis.lines[-1].get_ydata(), [0, 0])
        pd.testing.assert_frame_equal(before, self.diagnostic['trials'])

    def test_reward_improvement_retains_negative_values_and_changing_support(self):
        diagnostic = {'trials': pd.DataFrame(dict(
            model=['pearce_hall']*3, session_id=['a']*3, block_id=[2, 2, 3],
            trial_in_block=[1, 2, 1], is_relocation=[True]*3,
            block_start_reward_weighted_belief_score=[.8, .8, .2],
            reward_weighted_belief_score=[.6, .5, .4],
            reward_score_gain_since_block_start=[-.2, -.3, .2]))}
        figure, axis, table = plots.plot_spatial_reward_improvement(diagnostic, show_start=False)
        FigureCanvasAgg(figure).draw()
        np.testing.assert_allclose(table.reward_score_gain_since_block_start, [0, -.3], atol=1e-15)
        self.assertEqual(table.n_blocks.tolist(), [2, 1])
        self.assertLess(axis.get_ylim()[0], -.3)
        self.assertGreater(axis.get_ylim()[1], 0)
        ph = axis.lines[0]
        self.assertEqual(ph.get_label(), 'PH')
        self.assertEqual(ph.get_color(), '#2ca02c')
        self.assertEqual(ph.get_linestyle(), '--')
        figure, axis, table = plots.plot_spatial_reward_improvement(diagnostic, min_blocks=2)
        self.assertEqual(axis.lines[0].get_xdata().tolist(), [0, 1])

    def test_reward_improvement_errors_explain_stale_analysis_and_empty_cohort(self):
        diagnostic = copy.deepcopy(self.diagnostic)
        diagnostic['trials'] = diagnostic['trials'].drop(columns=['reward_score_gain_since_block_start'])
        with self.assertRaisesRegex(ValueError, 'rerun the spatial analysis cell'):
            plots.plot_spatial_reward_improvement(diagnostic)
        with self.assertRaisesRegex(ValueError, 'positive'):
            plots.plot_spatial_reward_improvement(self.diagnostic, min_blocks=0)
        diagnostic = copy.deepcopy(self.diagnostic)
        diagnostic['trials']['is_relocation'] = False
        with self.assertRaisesRegex(ValueError, 'No reward relocations'):
            plots.plot_spatial_reward_improvement(diagnostic)

    def test_relocation_curves_stop_each_episode_at_the_next_jump(self):
        # Reward changes before trial 3 and again before trial 6. The first
        # relocation contributes only trials 3,4,5, never trials 6 or 7.
        _, _, table = plots.plot_spatial_after_relocation(self.diagnostic, max_trials=60)
        rw = table.loc[table.model.eq('rescorla_wagner')].sort_values('trial_in_block')
        self.assertEqual(rw.trial_in_block.tolist(), [1, 2, 3])
        self.assertEqual(rw.n_blocks.tolist(), [2, 2, 1])
        source = self.diagnostic['trials'].loc[self.diagnostic['trials'].model.eq('rescorla_wagner')]
        score = source.set_index('trial').reward_weighted_belief_score
        np.testing.assert_allclose(rw.reward_weighted_belief_score,
            [(score[3]+score[6])/2, (score[4]+score[7])/2, score[5]])


if __name__ == '__main__':
    unittest.main()
