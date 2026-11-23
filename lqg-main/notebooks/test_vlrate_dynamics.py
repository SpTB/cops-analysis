"""Physical gain, common anchors and tiny end-to-end rate dynamics contracts."""
import json
from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd

import vlrate_dynamics as analysis
import vlrecover
import vlph_dynamics as dynamics
from test_vlrate_jax import rate_config


class PureRateDynamicsTests(unittest.TestCase):
    def test_gain_conversion_uses_original_geometry_not_candidate_grid(self):
        config = rate_config('legacy')
        config['simulator_kwargs']['environment_kwargs']['geometry'] = dict(normalized_unit_deg=10.)
        config['replay_kwargs'].update(belief_grid_shape=11, rw_initial_reward_rate_per_s=.5)
        self.assertAlmostEqual(analysis.physical_gain_factor(config), 2.)

    def test_indices_and_map_alignment_remain_common_across_candidates(self):
        self.assertEqual(analysis._indices([(.25, .1), (.5, .5)], .5+1e-14, .5), 1)
        with self.assertRaises(ValueError):
            analysis._indices([(.25, .1)], .5, .5)
        anchors = pd.DataFrame([dict(observed=True, block_start_index=0, block_stop_index=20,
            anchor_active_sec=.23, block=1, reference_type='jump', anchor='strong_evidence', kind='surprising_reward')])
        times = np.arange(20)*.1
        steps = analysis._snapshot_steps(anchors, 20, .1, (0., 1.), .5)
        rows = analysis._map_rows(anchors, times, steps, np.zeros(len(steps)), window=(0., 1.), interval=.5)
        self.assertEqual([row['time_sec'] for row in rows], [0., .5, 1.])
        self.assertTrue(all(row['map_js'] == 0 for row in rows))

    def test_state_audit_partitions_intervals_and_squared_eta_contrast(self):
        from unittest.mock import patch
        config = rate_config('legacy')
        config['simulator_kwargs']['environment_kwargs']['geometry'] = dict(normalized_unit_deg=10.)
        prepared = dict(current_state=np.array([0, 2, 1, 2]))
        def fake_trace(parameters, _prepared):
            before = .2+parameters['eta']*np.array([.1, .3, .1, .3])
            return np.zeros(4), dict(associability_pre=before,
                associability_post_step=before+.01, eligible_duration_pre=np.ones(4),
                omission_surprise_pre=np.array([.4, 0., .4, 0.]))
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            (source/'settings.json').write_text(json.dumps(dict(design=config)))
            with patch.object(analysis.vlsim, 'load_joblib_portable', return_value={'history': {}}), \
                 patch.object(vlrecover, '_prepare_associative_jax_session', return_value=prepared), \
                 patch.object(dynamics, '_trace', side_effect=fake_trace):
                result = analysis.audit_associability_by_state(source, replicates=(0,))
        self.assertEqual(len(result['states']), 12)
        self.assertEqual(len(result['contrasts']), 6)
        np.testing.assert_allclose(result['contrasts'].groupby('update')['fraction_intervals'].sum(), 1.)
        np.testing.assert_allclose(result['contrasts'].groupby('update')['share_squared_eta_contrast'].sum(), 1.)
        nontracking = result['contrasts'].loc[result['contrasts']['state']=='nontracking']
        np.testing.assert_allclose(nontracking.share_squared_eta_contrast, .9)


@unittest.skipIf(vlrecover.jax is None, 'Optional JAX unavailable')
class TinyEndToEndRateDynamicsTests(unittest.TestCase):
    def test_three_modes_profile_common_history_without_resimulation(self):
        config = rate_config('legacy', n_trials=4, trial_duration_sec=.3)
        config['simulator_kwargs']['environment_kwargs']['reward_block_length_range'] = (2, 2)
        config['simulator_kwargs']['environment_kwargs']['reward_threshold_points'] = 20.
        config['simulator_kwargs']['environment_kwargs']['geometry'] = __import__('vlsim').cops_task_geometry()
        config['simulator_kwargs']['value_difference_scale'] = config['replay_kwargs']['rw_value_difference_scale']
        history = vlrecover._simulate_one_associative_session_jax('pearce_hall',
            dict(alpha=.5, eta=.5), config['simulator_kwargs'])
        prepared = vlrecover._prepare_associative_jax_session(history, config)
        truth_delta, trace = dynamics._trace(dict(alpha=.5, eta=.5), prepared)
        anchors = dynamics.evidence_anchors(history, trace)
        # Real archived compact histories omit labels; exact saved anchors and
        # generating evidence must be used instead of resimulating the task.
        del history['environment']['reward_block_index']
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            (source/'settings.json').write_text(json.dumps(dict(design=config), default=lambda v: v.tolist()))
            joblib.dump(dict(history=history, truth_delta=truth_delta, anchors=anchors),
                        source/'alpha_0.5_eta_0.5_rep_00.joblib')
            # No generator is called inside analyze_history. A tiny bank and
            # an actual reversal test the complete dataframe/trace path.
            from unittest.mock import patch
            with patch.object(vlrecover, 'simulate_family_sessions', side_effect=AssertionError('must not resimulate')):
                result = analysis.analyze_history(source, source_alpha_equivalent=.5, source_eta=.5,
                    replicate=0, eta_levels=(0., .5, 1.), alpha_equivalent_grid=(0., .5, 1.),
                    window=(-.1, .2), bin_sec=.1, snapshot_interval_sec=.1,
                    bank_batch_size=3, trace_batch_size=3, n_folds=2)
        self.assertEqual(set(result['profiles']['update']), {'legacy', 'rate_local', 'rate_shared'})
        self.assertEqual(len(result['profiles']), 18)
        self.assertEqual(len(result['candidate_bank']), 27)
        self.assertLess(result['timings'].likelihood_parity.max(), 1e-10)
        reference = result['profiles'].loc[(result['profiles'].eta == .5) & (result['profiles']['mode'] == 'fixed_alpha')]
        np.testing.assert_allclose(reference.probability_rms, 0, atol=1e-15)
        np.testing.assert_allclose(reference.map_js, 0, atol=1e-15)
        self.assertEqual(result['anchors']['source_true_eta'].unique().tolist(), [.5])
        fixed = result['profiles'].loc[result['profiles']['mode'] == 'fixed_alpha']
        np.testing.assert_allclose(fixed.selected_alpha_equivalent, .5)


if __name__ == '__main__':
    unittest.main()
