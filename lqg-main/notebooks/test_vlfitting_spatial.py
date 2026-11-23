"""Family-independent spatial accuracy contracts; no fits, JAX or raw data."""
import copy
import unittest

import numpy as np
import pandas as pd

import vlfitting_spatial as spatial


AXIS = np.arange(-4., 5., 2.)


def point(x, y=0.):
    array = np.zeros((len(AXIS), len(AXIS)))
    array[int(np.flatnonzero(AXIS == y)[0]), int(np.flatnonzero(AXIS == x)[0])] = 1.
    return array


def gaussian(center, sigma=2.):
    xx, yy = np.meshgrid(AXIS, AXIS)
    values = np.exp(-.5*((xx-center[0])**2+(yy-center[1])**2)/sigma**2)
    return values/values.sum()


def fixture():
    trials = np.arange(1, 8)
    center_x = np.array([-4., -4., 4., 4., 4., -4., -4.])
    steps = pd.DataFrame(dict(trial=trials, step=np.ones(7, int),
        step_onset_abs=(trials-1)*3., step_offset_abs=(trials-1)*3.+2.,
        reward_center_x_px=center_x, reward_center_y_px=np.zeros(7),
        reward_sigma_px=np.full(7, 2.), reward_sigma_deg=np.ones(7), gauss_scalar=2.25))
    maps = [point(-4.), point(-4.), point(0.), point(2.), point(-4.), point(-4.), point(-4.)]
    model = dict(name="learner", parameters=dict(spatial_field_kind="reward_rate_field"),
        x_axis_px=AXIS.copy(), y_axis_px=AXIS.copy(), prior=point(-4.),
        snapshots=pd.DataFrame([dict(trial=0, phase="initial")]
            +[dict(trial=int(trial), phase="trial_end") for trial in trials]),
        snapshot_beliefs=np.asarray([point(-4.)]+maps))
    return dict(session_id="synthetic", steps=steps, px_per_degree=2.), model


class MapMetrics(unittest.TestCase):
    def test_rate_field_accuracy_and_degree_units(self):
        perfect = gaussian([4., 0.])
        result = spatial.spatial_map_metrics(perfect, AXIS, AXIS, [4., 0.], 2., px_per_degree=2.)
        self.assertAlmostEqual(result["reward_field_overlap"], 1.)
        self.assertAlmostEqual(result["reward_field_l1"], 0.)
        self.assertEqual(result["peak_error_deg"], 0.)
        result = spatial.spatial_map_metrics(point(0.), AXIS, AXIS,
            [4., 0.], 2., px_per_degree=2.)
        self.assertEqual(result["peak_error_deg"], 2.)
        self.assertEqual(result["peak_error_sd"], 2.)

    def test_ideal_point_posterior_gives_the_same_physical_reward_field(self):
        posterior = point(4.)
        predicted = spatial.expected_reward_field(posterior, AXIS, AXIS, 2.,
            field_kind="center_belief")
        np.testing.assert_allclose(predicted, gaussian([4., 0.]), rtol=1e-14, atol=1e-15)
        result = spatial.spatial_map_metrics(posterior, AXIS, AXIS,
            [4., 0.], 2., px_per_degree=2., field_kind="center_belief")
        self.assertAlmostEqual(result["reward_field_overlap"], 1.)

    def test_posterior_convolution_retains_global_screen_truncation(self):
        posterior = .5*point(4.)+.5*point(0.)
        x, y = np.meshgrid(AXIS, AXIS)
        raw = .5*np.exp(-.5*((x-4.)**2+y**2)/4.) + .5*np.exp(-.5*(x**2+y**2)/4.)
        expected = raw/raw.sum()
        predicted = spatial.expected_reward_field(posterior, AXIS, AXIS, 2.,
            field_kind="center_posterior")
        np.testing.assert_allclose(predicted, expected, rtol=1e-14, atol=1e-15)
        individually_normalized = .5*gaussian([4., 0.])+.5*gaussian([0., 0.])
        self.assertGreater(np.max(np.abs(predicted-individually_normalized)), 1e-3)

    def test_task_mapping_includes_actual_baseline_for_both_model_representations(self):
        xx, yy = np.meshgrid(AXIS, AXIS)
        raw = 1.+1.25*np.exp(-.5*((xx-4.)**2+yy**2)/4.)
        truth = raw/raw.sum()
        for kind, values in (("center_belief", point(4.)), ("reward_rate_field", truth)):
            with self.subTest(kind=kind):
                result = spatial.spatial_map_metrics(values, AXIS, AXIS, [4., 0.], 2.,
                    px_per_degree=2., field_kind=kind,
                    reference_kind="task_mapping", gauss_scalar=2.25)
                self.assertAlmostEqual(result["reward_field_overlap"], 1.)
                self.assertAlmostEqual(result["task_mapping_overlap"], 1.)
                self.assertAlmostEqual(result["reward_field_skill"], 1.)
                self.assertGreater(result["uniform_field_overlap"], .8)
        # Correct task field and correct Gaussian enhancement are not the same shape.
        rate = spatial.spatial_map_metrics(truth, AXIS, AXIS, [4., 0.], 2.,
            px_per_degree=2., reference_kind="task_mapping", gauss_scalar=2.25)
        self.assertLess(rate["gaussian_readout_overlap"], rate["task_mapping_overlap"])

    def test_task_posterior_adds_baseline_before_global_normalization(self):
        posterior = .5*point(4.)+.5*point(0.)
        xx, yy = np.meshgrid(AXIS, AXIS)
        mixed = .5*np.exp(-.5*((xx-4.)**2+yy**2)/4.)+.5*np.exp(-.5*(xx**2+yy**2)/4.)
        expected = 1.+1.25*mixed
        expected /= expected.sum()
        actual = spatial.expected_reward_field(posterior, AXIS, AXIS, 2.,
            field_kind="center_belief", reference_kind="task_mapping", gauss_scalar=2.25)
        np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-15)
        wrong = 1.+1.25*(mixed/mixed.sum())
        wrong /= wrong.sum()
        self.assertGreater(np.max(np.abs(actual-wrong)), 1e-3)

    def test_uniform_baseline_has_zero_skill_and_uniform_truth_has_undefined_skill(self):
        result = spatial.spatial_map_metrics(np.ones((5, 5)), AXIS, AXIS,
            [4., 0.], 2., px_per_degree=2., reference_kind="task_mapping", gauss_scalar=2.25)
        self.assertAlmostEqual(result["reward_field_skill"], 0.)
        self.assertEqual(result["reward_field_overlap"], result["uniform_field_overlap"])
        constant = spatial.spatial_map_metrics(np.ones((5, 5)), AXIS, AXIS,
            [4., 0.], 2., px_per_degree=2., reference_kind="task_mapping", gauss_scalar=1.)
        self.assertAlmostEqual(constant["reward_field_overlap"], 1.)
        self.assertTrue(np.isnan(constant["reward_field_skill"]))

    def test_primary_native_weighted_score_point_peak_shift_and_multiplier(self):
        for kind in ("center_belief", "reward_rate_field"):
            with self.subTest(kind=kind):
                correct = spatial.spatial_map_metrics(point(4.), AXIS, AXIS,
                    [4., 0.], 2., px_per_degree=2., field_kind=kind,
                    reference_kind="task_mapping", gauss_scalar=2.25)
                self.assertEqual(correct["reward_weighted_belief_score"], 1.)
                self.assertEqual(correct["reward_weighted_task_multiplier"], 2.25)
                shifted = spatial.spatial_map_metrics(point(0.), AXIS, AXIS,
                    [4., 0.], 2., px_per_degree=2., field_kind=kind,
                    reference_kind="task_mapping", gauss_scalar=2.25)
                self.assertAlmostEqual(shifted["reward_weighted_belief_score"], np.exp(-2.))
                self.assertAlmostEqual(shifted["reward_weighted_task_multiplier"], 1.+1.25*np.exp(-2.))

    def test_primary_score_is_linear_in_normalized_native_mass(self):
        mixture = .3*point(4.)+.7*point(0.)
        for scale in (1., 12.):
            result = spatial.spatial_map_metrics(mixture*scale, AXIS, AXIS,
                [4., 0.], 2., px_per_degree=2., field_kind="center_belief")
            self.assertAlmostEqual(result["reward_weighted_belief_score"], .3+.7*np.exp(-2.))

    def test_primary_uniform_reference_and_gaussian_width_are_not_renormalized(self):
        uniform = spatial.spatial_map_metrics(np.ones((5, 5)), AXIS, AXIS,
            [4., 0.], 2., px_per_degree=2.)
        xx, yy = np.meshgrid(AXIS, AXIS)
        expected = np.exp(-.5*((xx-4.)**2+yy**2)/4.).mean()
        self.assertAlmostEqual(uniform["reward_weighted_belief_score"], expected)
        self.assertAlmostEqual(uniform["uniform_reward_weighted_score"], expected)
        # On a wide fine 2-D grid, averaging G under G/sum(G) approaches .5,
        # not one. One is concentration at the true center, not shape matching.
        axis = np.linspace(-12., 12., 241)
        xx, yy = np.meshgrid(axis, axis)
        values = np.exp(-.5*(xx**2+yy**2))
        result = spatial.spatial_map_metrics(values, axis, axis,
            [0., 0.], 1., px_per_degree=1., field_kind="reward_rate_field")
        self.assertAlmostEqual(result["reward_weighted_belief_score"], .5, places=12)
        self.assertAlmostEqual(result["gaussian_readout_overlap"], 1., places=12)

    def test_flat_and_multipeak_maps_do_not_invent_a_unique_peak(self):
        for values, count in ((np.ones((5, 5)), 25), (point(-4.)+point(4.), 2)):
            with self.subTest(count=count):
                result = spatial.spatial_map_metrics(values, AXIS, AXIS,
                    [4., 0.], 2., px_per_degree=2.)
                self.assertFalse(result["peak_identified"])
                self.assertEqual(result["n_peak_ties"], count)
                self.assertTrue(np.isnan(result["peak_error_deg"]))
                self.assertTrue(np.isnan(result["peak_x_px"]))
                self.assertTrue(0 <= result["reward_field_overlap"] <= 1)

    def test_normalization_is_invariant_to_amplitude_and_does_not_mutate(self):
        original = gaussian([0., 0.])
        before = original.copy()
        a = spatial.spatial_map_metrics(original, AXIS, AXIS, [4., 0.], 2., px_per_degree=2.)
        b = spatial.spatial_map_metrics(original*42., AXIS, AXIS, [4., 0.], 2., px_per_degree=2.)
        self.assertAlmostEqual(a["reward_field_overlap"], b["reward_field_overlap"])
        self.assertEqual(a["peak_error_deg"], b["peak_error_deg"])
        np.testing.assert_array_equal(original, before)

    def test_invalid_values_widths_and_kind_are_rejected(self):
        for kwargs in (dict(reward_sigma_px=0.), dict(px_per_degree=0.),
                       dict(field_kind="unknown")):
            parameters = dict(reward_sigma_px=2., px_per_degree=2.)
            parameters.update(kwargs)
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                spatial.spatial_map_metrics(point(0.), AXIS, AXIS, [0., 0.], **parameters)
        for values in (np.zeros((5, 5)), np.full((5, 5), np.nan), -np.ones((5, 5))):
            with self.assertRaises(ValueError):
                spatial.expected_reward_field(values, AXIS, AXIS, 2.)


class TrialAndAdaptationMetrics(unittest.TestCase):
    def test_contiguous_repeated_centers_make_distinct_blocks(self):
        session, _ = fixture()
        rows = spatial.trial_landscapes(session)
        self.assertEqual(rows.block_id.tolist(), [1, 1, 2, 2, 2, 3, 3])
        self.assertEqual(rows.trial_in_block.tolist(), [1, 2, 1, 2, 3, 1, 2])
        self.assertEqual(rows.is_relocation.tolist(), [False, False, True, True, True, True, True])
        self.assertTrue((rows.reward_sigma_deg == 1.).all())

    def test_adaptation_uses_initial_status_trial_end_sampling_and_original_clock(self):
        session, model = fixture()
        result = spatial.evaluate_session_maps(session, {"A": model})
        blocks, trials = result["blocks"], result["trials"]
        self.assertTrue(blocks.iloc[0].excluded_initial)
        adapted = blocks.iloc[1]
        self.assertTrue(adapted.eligible)
        self.assertTrue(adapted.reached)
        self.assertEqual(adapted.adaptation_trials, 2.)
        self.assertEqual(adapted.adaptation_trial_id, 4)
        self.assertEqual(adapted.adaptation_sec, 5.)  # one ITI between the two trials
        self.assertEqual(adapted.start_snapshot_source, "previous_trial_end")
        # The returning location already coincides with the previous map peak.
        self.assertTrue(blocks.iloc[2].excluded_start_inside)
        self.assertFalse(blocks.iloc[2].eligible)
        self.assertTrue(np.isnan(blocks.iloc[2].adaptation_trials))
        self.assertEqual(trials.loc[trials.trial == 4, "peak_error_deg"].item(), 1.)
        self.assertEqual(result["summary"].iloc[0].mean_adaptation_trials, 2.)

    def test_start_reward_zero_takes_precedence_over_previous_end(self):
        session, model = fixture()
        model["reward_event_snapshots"] = pd.DataFrame([
            dict(trial=3, event_in_trial=0, phase="pre_reward")])
        model["reward_event_snapshot_beliefs"] = np.array([point(4.)])
        result = spatial.evaluate_session_maps(session, {"A": model})
        block = result["blocks"].iloc[1]
        self.assertTrue(block.excluded_start_inside)
        self.assertFalse(block.eligible)
        self.assertEqual(block.start_snapshot_source, "trial_start_reward_0")
        self.assertEqual(block.start_reward_weighted_belief_score, 1.)
        trials = result["trials"].loc[result["trials"].block_id.eq(2)]
        np.testing.assert_array_equal(trials.block_start_reward_weighted_belief_score, 1.)
        np.testing.assert_allclose(trials.reward_score_gain_since_block_start,
            [np.exp(-2.)-1., np.exp(-.5)-1., np.exp(-8.)-1.])

    def test_static_native_maps_have_zero_gain_even_when_start_is_already_inside(self):
        for kind in ("center_belief", "reward_rate_field"):
            for static in (point(4.), np.ones((5, 5))):
                with self.subTest(kind=kind, flat=np.all(static == static.flat[0])):
                    session, model = fixture()
                    model["parameters"]["spatial_field_kind"] = kind
                    model["prior"] = static.copy()
                    model["snapshot_beliefs"][:] = static
                    result = spatial.evaluate_session_maps(session, {"A": model})
                    trials, blocks = result["trials"], result["blocks"]
                    np.testing.assert_array_equal(trials.reward_score_gain_since_block_start, 0.)
                    self.assertEqual(result["summary"].iloc[0]
                        .mean_relocation_reward_score_gain_since_block_start, 0.)
                    if np.array_equal(static, point(4.)):
                        self.assertTrue(blocks.iloc[1].excluded_start_inside)
                        self.assertFalse(blocks.iloc[1].eligible)
                        self.assertTrue(trials.loc[trials.block_id.eq(2),
                            "reward_score_gain_since_block_start"].notna().all())

    def test_block_start_score_uses_new_gaussian_not_previous_reward_location(self):
        session, model = fixture()
        model["parameters"]["spatial_field_kind"] = "center_belief"
        result = spatial.evaluate_session_maps(session, {"A": model})
        blocks, trials = result["blocks"], result["trials"]
        # Before relocation the point map is correct for the old center (-4),
        # but its baseline must instead use the new center (+4), eight px away.
        baseline = np.exp(-8.)
        self.assertAlmostEqual(blocks.iloc[1].start_reward_weighted_belief_score, baseline)
        relocated = trials.loc[trials.block_id.eq(2)]
        np.testing.assert_allclose(relocated.block_start_reward_weighted_belief_score, baseline)
        np.testing.assert_allclose(relocated.reward_score_gain_since_block_start,
            [np.exp(-2.)-baseline, np.exp(-.5)-baseline, 0.])
        self.assertEqual(blocks.iloc[0].start_snapshot_source, "initial_prior")
        self.assertEqual(blocks.iloc[0].start_reward_weighted_belief_score, 1.)
        self.assertIn("pre-evidence", result["metadata"]["block_start_reward_score"])
        self.assertIn("NEW", result["metadata"]["block_start_reward_score"])

    def test_static_map_gain_stays_zero_when_gaussian_width_changes_within_block(self):
        session, model = fixture()
        model["snapshot_beliefs"][:] = point(0.)
        model["prior"] = point(0.)
        session["steps"].loc[session["steps"].trial.isin((4, 5)),
            ["reward_sigma_px", "reward_sigma_deg"]] = [4., 2.]
        result = spatial.evaluate_session_maps(session, {"A": model})
        relocated = result["trials"].loc[result["trials"].block_id.eq(2)]
        # A wider Gaussian raises both paired scores; it is not learning.
        np.testing.assert_allclose(relocated.reward_weighted_belief_score,
            [np.exp(-2.), np.exp(-.5), np.exp(-.5)])
        np.testing.assert_allclose(relocated.block_start_reward_weighted_belief_score,
            relocated.reward_weighted_belief_score)
        np.testing.assert_array_equal(result["trials"].reward_score_gain_since_block_start, 0.)
        self.assertAlmostEqual(result["blocks"].iloc[1].start_reward_weighted_belief_score,
            np.exp(-2.))

    def test_gain_is_signed_and_frozen_at_block_first_reward_zero(self):
        session, model = fixture()
        model["reward_event_snapshots"] = pd.DataFrame([
            dict(trial=trial, event_in_trial=0, phase="pre_reward") for trial in (3, 4, 5)])
        model["reward_event_snapshot_beliefs"] = np.array([point(0.), point(4.), point(-4.)])
        model["snapshot_beliefs"][3:6] = np.array([point(4.), point(-4.), 12.*point(0.)])
        result = spatial.evaluate_session_maps(session, {"A": model})
        baseline = np.exp(-2.)
        relocated = result["trials"].loc[result["trials"].block_id.eq(2)]
        self.assertAlmostEqual(result["blocks"].iloc[1].start_reward_weighted_belief_score, baseline)
        np.testing.assert_allclose(relocated.block_start_reward_weighted_belief_score, baseline)
        np.testing.assert_allclose(relocated.reward_score_gain_since_block_start,
            [1.-baseline, np.exp(-8.)-baseline, 0.], atol=1e-15)
        self.assertGreater(relocated.iloc[0].reward_score_gain_since_block_start, 0.)
        self.assertLess(relocated.iloc[1].reward_score_gain_since_block_start, 0.)

    def test_flat_no_learning_map_has_defined_field_accuracy_but_censored_adaptation(self):
        session, model = fixture()
        model["name"] = "no_learning"
        model["snapshot_beliefs"][:] = 1.
        model["prior"][:] = 1.
        result = spatial.evaluate_session_maps(session, {"No learning": model})
        self.assertTrue(result["trials"].peak_error_deg.isna().all())
        self.assertTrue(result["trials"].reward_field_overlap.notna().all())
        eligible = result["blocks"].loc[result["blocks"].eligible]
        self.assertEqual(len(eligible), 2)
        self.assertTrue(eligible.right_censored.all())
        self.assertFalse(eligible.reached.any())
        self.assertTrue(eligible.adaptation_trials.isna().all())
        summary = result["summary"].iloc[0]
        self.assertEqual(summary.n_right_censored, 2)
        self.assertEqual(summary.n_eligible_start_peak_unidentified, 2)
        self.assertEqual(summary.adaptation_fraction, 0.)
        self.assertTrue(np.isnan(summary.mean_adaptation_trials))

    def test_censored_delays_are_not_averaged_as_successes(self):
        session, model = fixture()
        # Stay far from the new center for the entire second block.
        model["snapshot_beliefs"][3:6] = np.array([point(-4.)]*3)
        result = spatial.evaluate_session_maps(session, {"A": model})
        block = result["blocks"].iloc[1]
        self.assertTrue(block.right_censored)
        self.assertFalse(block.reached)
        self.assertTrue(np.isnan(block.adaptation_sec))
        self.assertEqual(block.censor_sec, 8.)
        self.assertEqual(block.censor_trials, 3.)
        self.assertTrue(np.isnan(result["summary"].iloc[0].mean_adaptation_sec))

    def test_all_inputs_and_model_maps_are_preserved(self):
        session, model = fixture()
        model["reward_event_snapshots"] = pd.DataFrame([
            dict(trial=3, event_in_trial=0, phase="pre_reward")])
        model["reward_event_snapshot_beliefs"] = np.array([point(0.)])
        session_before, model_before = copy.deepcopy(session), copy.deepcopy(model)
        spatial.evaluate_session_maps(session, {"A": model})
        pd.testing.assert_frame_equal(session["steps"], session_before["steps"])
        pd.testing.assert_frame_equal(model["snapshots"], model_before["snapshots"])
        pd.testing.assert_frame_equal(model["reward_event_snapshots"], model_before["reward_event_snapshots"])
        for key in ("prior", "snapshot_beliefs", "reward_event_snapshot_beliefs", "x_axis_px", "y_axis_px"):
            np.testing.assert_array_equal(model[key], model_before[key])

    def test_degree_scale_can_be_derived_without_session_scalar(self):
        session, model = fixture()
        session.pop("px_per_degree")
        rows = spatial.evaluate_session_maps(session, {"A": model})["trials"]
        self.assertEqual(rows.loc[rows.trial == 3, "peak_error_deg"].item(), 2.)

    def test_primary_score_summary_is_the_equal_trial_native_score_average(self):
        session, model = fixture()
        result = spatial.evaluate_session_maps(session, {"A": model})
        trial, summary = result["trials"], result["summary"].iloc[0]
        for column in ("reward_weighted_belief_score", "uniform_reward_weighted_score",
                       "reward_weighted_task_multiplier"):
            self.assertAlmostEqual(summary["mean_"+column], trial[column].mean())
        self.assertAlmostEqual(summary.mean_relocation_reward_score_gain_since_block_start,
            trial.loc[trial.is_relocation, "reward_score_gain_since_block_start"].mean())
        self.assertIn("native", result["metadata"]["primary_whole_belief_score"])

    def test_missing_maps_and_within_trial_landscape_changes_are_rejected(self):
        session, model = fixture()
        model["snapshots"] = model["snapshots"].iloc[:-1]
        model["snapshot_beliefs"] = model["snapshot_beliefs"][:-1]
        with self.assertRaisesRegex(ValueError, "no trial-end map"):
            spatial.evaluate_session_maps(session, {"A": model})
        session, model = fixture()
        duplicated = session["steps"].iloc[[0]].copy()
        duplicated.reward_center_x_px = 4.
        session["steps"] = pd.concat([session["steps"], duplicated], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "multiple reward centers"):
            spatial.trial_landscapes(session)

    def test_gaussian_readout_reference_can_be_requested_explicitly(self):
        session, model = fixture()
        result = spatial.evaluate_session_maps(session, {"A": model},
            reference_kind="gaussian_readout")
        self.assertEqual(result["metadata"]["reference_kind"], "gaussian_readout")
        np.testing.assert_array_equal(result["trials"].reward_field_overlap,
            result["trials"].gaussian_readout_overlap)
        self.assertTrue(result["trials"].task_mapping_overlap.notna().all())
        default = spatial.evaluate_session_maps(session, {"A": model})
        np.testing.assert_array_equal(default["trials"].reward_field_overlap,
            default["trials"].task_mapping_overlap)

    def test_task_mapping_requires_recorded_scalar_not_an_invented_default(self):
        session, model = fixture()
        session["steps"] = session["steps"].drop(columns="gauss_scalar")
        with self.assertRaisesRegex(ValueError, "gauss_scalar"):
            spatial.evaluate_session_maps(session, {"A": model})
        result = spatial.evaluate_session_maps(session, {"A": model},
            reference_kind="gaussian_readout")
        self.assertTrue(result["trials"].task_mapping_overlap.isna().all())
        self.assertTrue(result["trials"].reward_field_overlap.notna().all())


if __name__ == "__main__":
    unittest.main()
