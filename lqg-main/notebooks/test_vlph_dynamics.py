"""Alignment, timing and contrast contracts for the PH evidence diagnostic."""
import unittest
from pathlib import Path
import tempfile
import joblib
import numpy as np
import vlph_dynamics as dynamics


class DynamicsTests(unittest.TestCase):
    def toy(self):
        history = dict(state_simulation=dict(states=np.zeros((3, 3)), parameters={'dt': .5}),
                       environment={'reward_block_index': np.array([0, 1, 1])})
        trace = dict(has_reward=np.array([0, 0, 0, 1, 0, 0], bool),
                     event_time=np.array([np.nan, np.nan, np.nan, .75, np.nan, np.nan]),
                     offset=np.tile([.5, 1.], 3),
                     expected_rate_pre=np.zeros(6), expected_rate_post=np.zeros(6),
                     eligible_duration_pre=np.full(6, .5), eligible_duration_post=np.zeros(6),
                     reward_surprise=np.array([np.nan, np.nan, np.nan, .9, np.nan, np.nan]))
        return history, trace

    def test_task_count_and_invalid_levels(self):
        self.assertEqual(len(dynamics.make_tasks()), 27)
        with self.assertRaises(ValueError):
            dynamics.make_tasks(etas=(0.,))
        with self.assertRaises(ValueError):
            dynamics.make_tasks(alphas=(.5, .5))

    def test_delayed_reward_anchor_uses_actual_event_not_jump(self):
        history, trace = self.toy()
        anchors = dynamics.evidence_anchors(history, trace)
        strong = anchors.loc[anchors.anchor == 'strong_evidence'].iloc[0]
        self.assertEqual(strong.kind, 'surprising_reward')
        self.assertEqual(strong.jump_trial, 2)
        self.assertAlmostEqual(strong.anchor_active_sec, 1.75)
        self.assertAlmostEqual(strong.delay_active_sec, .75)
        self.assertEqual(strong.anchor_index, 3)

    def test_stable_controls_are_separate_and_never_relabelled_as_jumps(self):
        history, trace = self.toy()
        anchors = dynamics.evidence_anchors(history, trace)
        self.assertEqual(set(anchors.reference_type), {'jump', 'stable_control'})
        stable = anchors.loc[(anchors.reference_type == 'stable_control') & (anchors.anchor == 'jump')].iloc[0]
        self.assertEqual(stable.kind, 'stable_reference')
        self.assertGreater(stable.jump_trial, stable.physical_jump_trial)

    def test_loading_relocated_result_updates_checkpoint_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'ph_dynamics.joblib'
            joblib.dump(dict(directory='old/nonportable/location', settings={'schema': dynamics.SCHEMA}), path)
            result = dynamics.load_diagnostic(path)
            self.assertEqual(result['directory'], str(path.parent))
            self.assertEqual(result['original_directory'], 'old/nonportable/location')

    def test_unobserved_surprise_remains_censored(self):
        history, trace = self.toy()
        trace['reward_surprise'][3] = .2
        anchors = dynamics.evidence_anchors(history, trace)
        strong = anchors.loc[anchors.anchor == 'strong_evidence'].iloc[0]
        self.assertFalse(strong.observed)
        self.assertTrue(np.isnan(strong.delay_active_sec))
        self.assertEqual(strong.kind, 'censored')

    def test_omission_anchor_uses_observed_segment_end(self):
        history, trace = self.toy()
        trace['expected_rate_pre'][2] = 3.
        anchors = dynamics.evidence_anchors(history, trace)
        strong = anchors.loc[anchors.anchor == 'strong_evidence'].iloc[0]
        self.assertEqual(strong.kind, 'omission_exposure')
        self.assertAlmostEqual(strong.anchor_active_sec, 1.5)
        self.assertGreater(strong.anchor_active_sec, 1.)

    def test_refractory_no_exposure_cannot_trigger_omission(self):
        history, trace = self.toy()
        trace['expected_rate_pre'][2] = 10.
        trace['eligible_duration_pre'][2] = 0.
        anchors = dynamics.evidence_anchors(history, trace)
        self.assertEqual(anchors.loc[anchors.anchor == 'strong_evidence', 'kind'].iloc[0],
                         'surprising_reward')

    def test_map_js_and_transition_kl_distinguish_fields(self):
        p = np.array([[.9, .1], [.2, .8]])
        q = p[:, ::-1]
        np.testing.assert_array_equal(dynamics._js(p, p), 0.)
        np.testing.assert_array_equal(dynamics._kl(p, p), 0.)
        self.assertTrue(np.all(dynamics._js(p, q) > 0))
        self.assertTrue(np.all(dynamics._js(p, q) <= np.log(2)))


if __name__ == '__main__':
    unittest.main()
