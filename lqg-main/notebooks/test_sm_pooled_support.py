"""Sparse block/condition cells use genuine held-out day-hierarchy fits."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.io import savemat

import sm_day
import sm3_day
import tid


def tiny_day():
    blocks = []
    for block, visibility in ((1, [.8]), (2, [.8, .8, .9, .9])):
        n, steps = len(visibility), 18
        time = np.arange(steps) / 30
        x1 = np.zeros((n, steps, 2))
        x1[:, :, 0] = -2 + .3 * np.sin(time * 4)
        x1[:, :, 1] = .1 * np.cos(time * 3)
        x2 = -x1
        gaze = x1.copy()
        if n > 1:
            gaze[1::2] = x2[1::2]
        data = dict(x1=x1, x2=x2, gaze=gaze, mask=np.ones((n, steps), bool),
            target_available=np.ones((n, steps), bool), gaze_available=np.ones((n, steps), bool),
            t_rel=np.tile(time, (n, 1)), step=np.tile(np.arange(1, steps+1), (n, 1)),
            trial_idx=np.arange(n) + block*10, background=np.ones(n),
            visibility=np.asarray(visibility), reward_center=np.tile([block, 1.], (n, 1)),
            source_rows=np.arange(n), source_block=np.full(n, block),
            canonical_order_swapped=np.zeros(n, bool), source_path='synthetic.mat',
            position_unit='deg', conversion={'converted': True},
            screen_bounds=np.array([-10., -10., 10., 10.]), screen_area=400.)
        conditions, condition_for_row = tid._make_conditions(data)
        blocks.append(dict(block=block, data=data, conditions=conditions,
            condition_for_row=condition_for_row, raw_path=Path('raw.mat'),
            export_path=Path('synthetic.mat'), raw_paths=(Path('raw.mat'),),
            export_paths=(Path('synthetic.mat'),), source_blocks=(block,), internal_blocks=(block,)))
    return dict(animal='lychee', date='2026.10.22', blocks=blocks,
        block_table=pd.DataFrame({'block': [1, 2]}),
        config=dict(n_folds=5, background_noise_gt=0., pooled_condition_support=True))


CALIBRATION = dict(beta_velocity=.15, sigma_motor=.25, sensorimotor_latency_ms=80., speed_scale=1.)


def initialize(day=None):
    return sm_day.fit_sm_day_two_stage(tiny_day() if day is None else day,
        calibration=CALIBRATION, n_folds=5, fit_independent=True, maxiter=2, block_cycles=1)


class PooledSupportTests(unittest.TestCase):
    def test_day_folds_support_one_trial_cells_without_leakage_or_dropping(self):
        day = tiny_day()
        folds, support = sm_day._pooled_day_folds(day, 5, 13)
        self.assertEqual(sum(len(value) for value in folds.values()), 5)
        self.assertTrue((support.n_train >= 1).all())
        self.assertEqual(support.groupby(['backgroundNoiseLvl', 'targetVisibility']).n_test.sum().tolist(), [3, 2])
        for block, values in folds.items():
            self.assertTrue(np.all((values >= 1) & (values <= 5)))
        altered = copy.deepcopy(day)
        for block in altered['blocks']:
            block['data']['gaze'] += 100
        other, _ = sm_day._pooled_day_folds(altered, 5, 13)
        for block in folds:
            np.testing.assert_array_equal(folds[block], other[block])

    def test_prediction_coverage_audit_reports_missing_trial_keys(self):
        frame = pd.DataFrame({'block': [1, 2, 2, 2, 2], 'trial_no': [10, 20, 21, 22, 999]})
        audit = sm_day.prediction_coverage_audit(tiny_day(), frame)
        self.assertEqual(audit['expected_usable_trials'], 5)
        self.assertEqual(audit['covered_usable_trials'], 4)
        self.assertEqual(audit['missing_trial_keys'], [dict(block=2, trial_no=23)])

    def test_prediction_coverage_audit_preserves_original_source_block_ids(self):
        day = tiny_day()
        day['blocks'][0]['block'] = 100
        frame = pd.DataFrame({'block': [1, 2, 2, 2, 2], 'trial_no': [10, 20, 21, 22, 23]})
        audit = sm_day.prediction_coverage_audit(day, frame)
        self.assertEqual(audit['covered_usable_trials'], 5)
        self.assertEqual(audit['missing_trial_keys'], [])

    def test_globally_singleton_condition_fails_clearly_instead_of_inventing_fit(self):
        day = tiny_day()
        day['blocks'][1]['data']['visibility'][-1] = .7
        with self.assertRaisesRegex(ValueError, 'entire day'):
            sm_day._pooled_day_folds(day, 5, 13)

    def test_initialization_retains_every_trial_and_never_fits_sparse_cells(self):
        with patch.object(tid, '_targetidsens_fold_worker', side_effect=AssertionError('No independent fit')):
            model = initialize()
        self.assertTrue(model['pooled_condition_support'])
        self.assertFalse(model['config']['optimize_independent'])
        self.assertEqual(sum(len(b['model']['trial_idx']) for b in model['block_results']), 5)
        for result in model['block_results']:
            local = result['model']
            observed = []
            for fold in local['fold_results']:
                for fit in fold['condition_fits']:
                    self.assertFalse(set(fit['train_rows']) & set(fit['test_rows']))
                    observed.extend(fit['test_rows'])
            self.assertEqual(sorted(observed), list(range(len(local['trial_idx']))))

    def test_unsupported_independent_fit_still_refuses_sparse_cells(self):
        data = tiny_day()['blocks'][0]['data']
        with self.assertRaisesRegex(ValueError, 'Every condition needs'):
            tid.fit_targetidsens(data, n_folds=5, optimize=False)
        with self.assertRaisesRegex(ValueError, 'pooled day hierarchy'):
            tid.fit_targetidsens(data, n_folds=5, optimize=True, allow_sparse_conditions=True)
        with self.assertRaisesRegex(ValueError, 'day-level folds'):
            tid.fit_targetidsens(data, n_folds=5, optimize=False, allow_sparse_conditions=True)

    def test_actual_sm_hierarchy_scores_all_trials_including_empty_train_block(self):
        initialized = initialize()
        cv = sm_day.fit_sm_day_random_effect_cv(initialized, n_jobs=1,
            block_cycles=1, maxiter=2, compare_independent=False)
        frame = sm_day._sm_day_random_cv_prediction_rows(initialized, cv, .9)
        self.assertEqual(set(zip(frame.block, frame.trial_no)), {(1, 10), (2, 20), (2, 21), (2, 22), (2, 23)})
        self.assertFalse(frame.duplicated(['block', 'trial_no', 'step']).any())
        self.assertTrue(np.isfinite(frame.smoothed_pTLeft).all())
        empty_fold = int(initialized['block_results'][0]['model']['fold_for_row'][0])
        result = next(f for f in cv['fold_results'] if f['fold'] == empty_fold)
        parameters = result['block_parameter_table']
        self.assertEqual(int(parameters.loc[parameters.block == 1, 'train_n_obs'].iloc[0]), 0)

    def test_actual_sm3_hierarchy_exports_full_probabilities_for_sparse_cells(self):
        initialized = initialize()
        independent = sm3_day.fit_sm3_day_independent(initialized,
            exclusion_radius=.5, transition_width=.2, integration_step=2.,
            maxiter=2, block_cycles=1, fit_independent=True)
        self.assertFalse(independent['config']['optimize_independent'])
        cv = sm3_day.fit_sm3_day_random_effect_cv(independent,
            n_jobs=1, block_cycles=1, maxiter=2, compare_independent=False)
        frame = sm3_day._prediction_rows(independent, cv, .9)
        self.assertEqual(len(frame[['block', 'trial_no']].drop_duplicates()), 5)
        self.assertFalse(frame.duplicated(['block', 'trial_no', 'step']).any())
        sums = frame[['smoothed_pTLeft', 'smoothed_pTRight', 'smoothed_pNonTracking']].sum(axis=1)
        np.testing.assert_allclose(sums, 1., atol=1e-10)
        for estimate in ['predictive', 'filtered', 'smoothed']:
            xi = [f'{estimate}_xi{a}{b}' for a in ['TLeft', 'TRight', 'NonTracking']
                  for b in ['TLeft', 'TRight', 'NonTracking']]
            self.assertTrue(set(xi).issubset(frame.columns))

    def test_heldout_gaze_cannot_change_sm_training_parameters(self):
        initialized = initialize()
        altered = copy.deepcopy(initialized)
        fold = int(initialized['block_results'][0]['model']['fold_for_row'][0])
        for block in altered['block_results']:
            model = block['model']
            model['_data']['gaze'][model['fold_for_row'] == fold] += 50
        a = sm_day._fit_sm_day_random_cv_fold(initialized, fold, 1, 1e-3, 2, False)
        b = sm_day._fit_sm_day_random_cv_fold(altered, fold, 1, 1e-3, 2, False)
        cols = ['sensory_sd_typical_speed', 'p_switch', 'beta_velocity', 'random_log_sensory', 'random_log_switch_rate']
        np.testing.assert_allclose(a['block_parameter_table'][cols], b['block_parameter_table'][cols], atol=1e-12)
        self.assertFalse(np.isclose(a['scores'].random_effect_nll_sum.sum(), b['scores'].random_effect_nll_sum.sum()))

    def test_heldout_gaze_cannot_change_sm3_training_parameters(self):
        initialized = initialize()
        independent = sm3_day.fit_sm3_day_independent(initialized,
            exclusion_radius=.5, transition_width=.2, integration_step=2.,
            maxiter=2, block_cycles=1)
        altered = copy.deepcopy(independent)
        fold = int(initialized['block_results'][0]['model']['fold_for_row'][0])
        for block in altered['block_results']:
            base = block['model']['sensory_model']
            base['_data']['gaze'][base['fold_for_row'] == fold] += 50
        kwargs = dict(block_cycles=1, block_tol=1e-3, maxiter=2,
            sensory_sd_bounds=(1e-3, 30.), p_switch_bounds=(1e-4, .5),
            beta_velocity_bounds=(0., 3.), hazard_rate_bounds=(1e-3, 20.),
            difficulty_slope_bounds=(0., 3.), random_sd_bounds=(.02, 2.))
        a = sm3_day._fit_cv_fold(independent, fold, kwargs, False)
        b = sm3_day._fit_cv_fold(altered, fold, kwargs, False)
        cols = ['sensory_sd_typical_speed', 'p_switch', 'beta_velocity',
                'acquisition_rate_per_s', 'loss_rate_per_s']
        np.testing.assert_allclose(a['block_parameter_table'][cols], b['block_parameter_table'][cols], atol=1e-12)
        self.assertFalse(np.isclose(a['scores'].random_effect_nll_sum.sum(), b['scores'].random_effect_nll_sum.sum()))


if __name__ == '__main__':
    unittest.main()
