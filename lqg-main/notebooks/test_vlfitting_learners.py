"""Scientific contracts for the empirical modern-learner adapter."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import vlfitting_learners as learners


def fixture():
    count = 80
    time = np.arange(count)*.1
    trial = np.repeat([1, 2], count//2)
    target = np.empty((count, 2, 2))
    target[:, 0] = np.column_stack((3*np.sin(time), 2*np.cos(time)))
    target[:, 1] = np.column_stack((-3*np.cos(time), -2*np.sin(time)))
    state = (np.arange(count)//7) % 3
    probabilities = np.eye(3)[state, :2]
    steps = pd.DataFrame({"trial": trial, "step": np.tile(np.arange(1, 41), 2),
        "step_onset_abs": time, "step_offset_abs": time+.1,
        "t_left_x_px": target[:, 0, 0], "t_left_y_px": target[:, 0, 1],
        "t_right_x_px": target[:, 1, 0], "t_right_y_px": target[:, 1, 1],
        "gaze_x_px": target[:, 0, 0], "gaze_y_px": target[:, 0, 1], "gaze_valid": True,
        "choice_p_left": probabilities[:, 0], "choice_p_right": probabilities[:, 1]})
    rows = [5, 12, 21, 34, 46, 59, 66, 75]
    events = pd.DataFrame({"trial": trial[rows], "step": steps.step.to_numpy()[rows],
                           "reward_time_abs": time[rows]+.05})
    return dict(steps=steps, events=events, sensory_mean_deg=target,
                sensory_sd_deg=np.full((count, 2), .7), reward_map_rect_px=[-10, -10, 10, 10],
                screen_rect_px=[-10, -10, 10, 10], px_per_degree=1., reward_duration_sec=.25)


def prepared(session=None, **kwargs):
    return learners.prepare_history(fixture() if session is None else session,
                                   grid_shape=9, sensory_representation="provided", **kwargs)


class ScientificContracts(unittest.TestCase):
    def test_single_target_assumption_only_changes_learning_probabilities(self):
        session = fixture()
        steps = session["steps"]
        steps["target_num"] = np.where(steps.trial.eq(1), 1, 2)
        steps["target_order_swapped_at_start"] = False
        steps.loc[steps.trial.eq(1), ["choice_p_left", "choice_p_right"]] = np.nan
        original = steps.copy(deep=True)
        history = prepared(session)
        np.testing.assert_array_equal(history["probabilities"][:40], np.tile([1., 0.], (40, 1)))
        np.testing.assert_array_equal(history["probabilities"][40:], original[["choice_p_left", "choice_p_right"]].to_numpy()[40:])
        self.assertTrue(history["state_probability_available"][:40].all())
        self.assertFalse(history["sensory_valid"][:40, 1].any())
        self.assertEqual(history["event_count"].sum(), len(session["events"]))
        self.assertEqual(history["coverage"].iloc[0].n_steps_with_assumed_single_target_tracking, 40)
        pd.testing.assert_frame_equal(steps, original)

    def test_single_target_uses_identity_not_gaze_or_two_target_missingness(self):
        session = fixture()
        steps = session["steps"]
        steps["target_num"] = np.where(steps.trial.eq(1), 1, 2)
        steps["target_order_swapped_at_start"] = True
        steps[["choice_p_left", "choice_p_right"]] = np.nan
        probabilities, _, slots = learners.learning_state_probabilities(steps, session)
        np.testing.assert_array_equal(probabilities[:40], np.tile([0., 1.], (40, 1)))
        self.assertTrue(np.isnan(probabilities[40:]).all())
        self.assertTrue((slots[40:] == -1).all())
        steps = steps.drop(columns="target_order_swapped_at_start")
        with self.assertRaisesRegex(ValueError, "identity metadata"):
            learners.learning_state_probabilities(steps, session)
        steps.loc[steps.trial.eq(1), ["t_left_x_px", "t_left_y_px"]] = np.nan
        probabilities, _, _ = learners.learning_state_probabilities(steps, session)
        np.testing.assert_array_equal(probabilities[:40], np.tile([0., 1.], (40, 1)))

    def test_canonical_single_target_uses_saved_sensory_noise_without_sm3_states(self):
        session = fixture()
        session["steps"] = session["steps"].iloc[:40].copy()
        session["events"] = session["events"].loc[session["events"].trial.eq(1)].copy()
        session["steps"]["target_num"] = 1
        session["steps"]["target_order_swapped_at_start"] = False
        session["steps"]["background_noise"] = -1.
        session["steps"]["target_visibility"] = 1.
        session["steps"][["choice_p_left", "choice_p_right"]] = np.nan
        calibration = dict(beta_velocity=.4, speed_scale=1., process_q=.1, median_dt=.1,
            condition_fits=[dict(backgroundNoiseLvl=-1., targetVisibility=1., sensory_sd_zero_speed=.7)])
        saved = dict(independent=dict(two_stage=dict(pooled_speed_scale=1.), block_results=[], calibration=calibration), random_cv={})
        learners._saved_sensory_table.cache_clear()
        try:
            with TemporaryDirectory() as folder:
                path = Path(folder)/"saved_fit.joblib"
                path.touch()
                session["sm3_fit_path"] = path
                with patch.object(learners, "load_joblib_portable", return_value=saved):
                    history = learners.prepare_history(session, grid_shape=9)
                self.assertEqual(history["sensory_provenance"]["one_target_calibrated_steps"], 40)
                self.assertTrue(history["coverage"].learning_input_coverage.eq(1).all())
                self.assertAlmostEqual(history["sensory_sd_deg"][0, 0], .001)
                self.assertGreater(history["sensory_sd_deg"][1, 0], .001)
                self.assertTrue(np.isnan(history["sensory_sd_deg"][:, 1]).all())
                learned = learners.replay_values("positive_evidence", {"alpha": 1.}, history)
                fixed = learners.replay_values("no_learning", {}, history)
                self.assertGreater(np.max(np.abs(learned-fixed)), 1e-7)
                saved["independent"]["calibration"] = None
                learners._saved_sensory_table.cache_clear()
                with patch.object(learners, "load_joblib_portable", return_value=saved):
                    with self.assertRaisesRegex(ValueError, "saved one-target sensory calibration"):
                        learners.prepare_history(session, grid_shape=9)
        finally:
            learners._saved_sensory_table.cache_clear()

    def test_single_target_requires_valid_gaze_in_screen_not_reward_texture(self):
        session = fixture()
        steps = session["steps"]
        steps["target_num"] = 1
        steps["target_order_swapped_at_start"] = False
        session["screen_rect_px"] = [-20., -20., 20., 20.]
        steps.loc[0, "gaze_x_px"] = 15.  # Outside reward texture, inside screen.
        steps.loc[1, "gaze_valid"] = False
        steps.loc[2, "gaze_x_px"] = np.nan
        steps.loc[3, "gaze_x_px"] = 20.  # Exclusive right edge.
        steps.loc[4, "gaze_x_px"] = -20.  # Inclusive left edge.
        before = steps.copy(deep=True)
        history = prepared(session)
        np.testing.assert_array_equal(history["single_target_tracking_assumed"][:5], [True, False, False, False, True])
        self.assertTrue(np.isnan(learners.learning_state_probabilities(steps, session)[0][1:4]).all())
        pd.testing.assert_frame_equal(steps, before)
        del session["screen_rect_px"]
        with self.assertRaisesRegex(ValueError, "actual screen_rect_px"):
            prepared(session)
        session["ex"] = {"setup": {"screenRect": [-20., -20., 20., 20.]}}
        np.testing.assert_array_equal(prepared(session)["single_target_tracking_assumed"], history["single_target_tracking_assumed"])

    def test_single_target_unobserved_rewards_do_not_update_belief_or_ph_timing(self):
        session = fixture()
        steps = session["steps"]
        steps["target_num"] = 1
        steps["target_order_swapped_at_start"] = False
        steps.loc[:15, "gaze_valid"] = False
        session["events"] = session["events"].loc[session["events"].step.isin([13, 22]) & session["events"].trial.eq(1)].copy()
        # Fixture has rewards on original rows 12 and 21.
        history = prepared(session)
        self.assertEqual(history["n_reward_events_censored_single_target_gaze"], 1)
        self.assertEqual(history["event_count"].sum(), 2)  # Never discard physical releases.
        a = learners.replay_values("ph", {"alpha": 2., "eta": 0.}, history)
        b = learners.replay_values("ph", {"alpha": 2., "eta": 1.}, history)
        np.testing.assert_array_equal(a, b)  # First observed release has censored timing.
        no_learning = learners.replay_values("no_learning", {}, history)
        np.testing.assert_array_equal(a[:16], no_learning[:16])
        self.assertGreater(np.max(np.abs(a[22:]-no_learning[22:])), 1e-7)

    def test_single_target_fully_unobserved_trial_is_explicitly_censored(self):
        session = fixture()
        steps = session["steps"]
        steps["target_num"] = np.where(steps.trial.eq(1), 1, 2)
        steps["target_order_swapped_at_start"] = False
        steps.loc[steps.trial.eq(1), "gaze_valid"] = False
        history = prepared(session)
        self.assertFalse(history["state_probability_available"][:40].any())
        self.assertTrue(history["single_target_tracking_censored"][:40].all())
        self.assertFalse(history["learning_interval_observed"][:40].any())
        self.assertEqual(history["n_reward_events_censored_single_target_gaze"], 4)

    def test_explicit_predictor_probabilities_override_outcome_marginals(self):
        session = fixture()
        session["steps"]["evidence_p_left"] = .2
        session["steps"]["evidence_p_right"] = .3
        history = prepared(session)
        np.testing.assert_allclose(history["probabilities"], np.tile([.2, .3], (80, 1)))
        self.assertEqual(history["predictor_probability_columns"], ("evidence_p_left", "evidence_p_right"))

    def test_coverage_distinguishes_missing_inputs_from_known_nontracking(self):
        session = fixture()
        session["steps"].loc[session["steps"].trial.eq(1), ["choice_p_left", "choice_p_right"]] = np.nan
        session["steps"].loc[session["steps"].trial.eq(2), ["choice_p_left", "choice_p_right"]] = 0.
        history = prepared(session)
        audit = history["coverage"].set_index("trial")
        self.assertEqual(audit.loc[1, "n_steps_with_state"], 0)
        self.assertEqual(audit.loc[2, "n_steps_with_state"], 40)
        self.assertEqual(audit.loc[1, "learning_input_coverage"], 0.)
        self.assertEqual(audit.loc[2, "learning_input_coverage"], 1.)
        self.assertEqual(audit.loc[1, "n_reward_events_without_learning_inputs"], 4)
        self.assertEqual(audit.loc[2, "n_reward_events_without_learning_inputs"], 0)
        self.assertEqual(audit.n_reward_events.sum(), len(session["events"]))

    def test_saved_fit_reconstructs_heldout_unshifted_posterior(self):
        session = fixture()
        target = session["sensory_mean_deg"][:40][None]
        data = dict(x1=target[:, :, 0], x2=target[:, :, 1],
            target_available=np.ones((1, 40), bool), t_rel=np.arange(40)[None]*.1,
            sensory_speed_normalized_1=np.ones((1, 40)),
            sensory_speed_normalized_2=np.ones((1, 40)),
            trial_idx=np.array([17]), source_block=np.array([3]),
            step=np.arange(1, 41)[None], position_unit="deg")
        condition = dict(test_rows=[0], backgroundNoiseLvl=1., targetVisibility=.9)
        model = dict(sensory_model=dict(_data=data, config=dict(speed_scale=1.)),
            config=dict(process_q=.1, median_dt=.1, initial_sensory_sd=.001),
            fold_results=[dict(fold=2, condition_fits=[condition])])
        table = pd.DataFrame([dict(block=3, backgroundNoiseLvl=1., targetVisibility=.9,
                                  sensory_sd_typical_speed=2., beta_velocity=.5,
                                  sensorimotor_latency_ms=500.)])
        saved = dict(independent=dict(two_stage=dict(pooled_speed_scale=1.),
                    block_results=[dict(block=3, model=model)]),
                    random_cv=dict(fold_results=[dict(fold=2, block_parameter_table=table)]))
        learners._saved_sensory_table.cache_clear()
        try:
            with patch.object(learners, "load_joblib_portable", return_value=saved):
                actual = learners._saved_sensory_table("mock-only-fit.joblib", 1, 1)
            self.assertEqual(len(actual), 40)
            self.assertEqual(set(actual.block), {3})
            self.assertEqual(set(actual.trial), {17})
            # A 500ms-shifted posterior would be missing at this first step.
            self.assertAlmostEqual(actual.iloc[0].sd0, .001)
            np.testing.assert_array_equal(actual.iloc[0][["mx0", "my0"]].to_numpy(float), target[0, 0, 0])
            self.assertGreater(actual.iloc[1].sd0, .001)
            self.assertLess(actual.iloc[1].sd0, 2.)
        finally:
            learners._saved_sensory_table.cache_clear()

    def test_ph_zero_eta_is_rw(self):
        history = prepared()
        for gain in (0., .1, 1., 5.):
            a = learners.replay_values("rw", {"alpha": gain}, history)
            b = learners.replay_values("ph", {"alpha": gain, "eta": 0}, history)
            np.testing.assert_array_equal(a, b)

    def test_zero_gain_is_no_learning(self):
        history = prepared(prior_type="gaussian")
        fixed = learners.replay_values("no_learning", {}, history)
        for family in ("positive_evidence", "rw", "ph"):
            values = learners.replay_values(family, {"alpha": 0., "eta": .8}, history)
            np.testing.assert_array_equal(fixed, values)

    def test_flat_prior_has_no_directional_preference(self):
        values = learners.replay_values("no_learning", {}, prepared())
        np.testing.assert_allclose(values, 1./400, atol=1e-16)

    def test_soft_tracking_mass_is_not_renormalized(self):
        session = fixture()
        session["steps"][["choice_p_left", "choice_p_right"]] = 0.
        history = prepared(session)
        a = learners.replay_values("rw", {"alpha": 2}, history)
        np.testing.assert_allclose(a, learners.replay_values("no_learning", {}, history), atol=1e-16)
        session = fixture()
        full = prepared(session)
        session["steps"][["choice_p_left", "choice_p_right"]] *= .25
        weak = prepared(session)
        a = learners.replay_values("positive_evidence", {"alpha": .5}, full)
        b = learners.replay_values("positive_evidence", {"alpha": .5}, weak)
        self.assertGreater(np.max(np.abs(a-b)), 1e-7)

    def test_original_row_order_and_snapshots(self):
        session = fixture()
        reference = prepared(session)
        expected = learners.replay_values("ph", {"alpha": 2., "eta": .5}, reference)
        order = np.random.default_rng(2).permutation(len(expected))
        session["steps"] = session["steps"].iloc[order].reset_index(drop=True)
        session["sensory_mean_deg"] = session["sensory_mean_deg"][order]
        session["sensory_sd_deg"] = session["sensory_sd_deg"][order]
        history = prepared(session)
        actual, snapshots = learners.replay_values("ph", {"alpha": 2., "eta": .5}, history, snapshot_indices=[0, 20])
        np.testing.assert_allclose(actual, expected[order], atol=1e-16)
        self.assertEqual(set(snapshots), {0, 20})
        for value in snapshots.values():
            self.assertAlmostEqual(value.sum(), 1.)

    def test_dual_bounds(self):
        history = prepared()
        for params in ({"alpha_fast": 1., "alpha_slow": .2},
                       {"alpha_fast": 2., "alpha_slow": 1.5},
                       {"alpha_fast": 2., "alpha_slow": .5, "fast_weight": -.1},
                       {"alpha_fast": 2., "alpha_slow": .5, "fast_weight": 1.1}):
            with self.assertRaises(ValueError):
                learners.replay_values("dual_timescale", params, history)

    def test_small_sd_integrates_instead_of_grid_width_floor(self):
        session = fixture()
        session["sensory_sd_deg"][:] = .001
        history = prepared(session)
        np.testing.assert_allclose(history["factor_x"].sum(axis=-1), 1.)
        self.assertGreater(history["factor_x"].max(), .999)

    def test_missing_canonical_fit_does_not_silently_approximate(self):
        with self.assertRaises(FileNotFoundError):
            learners.prepare_history(fixture(), grid_shape=9)

    def test_refractory_releases_do_not_create_spurious_eligibility(self):
        session = fixture()
        first = session["events"].iloc[:1].copy()
        session["events"] = first
        base = learners.replay_values("positive_evidence", {"alpha": .5}, prepared(session))
        extra = first.copy()
        extra["reward_time_abs"] += .1
        extra["step"] += 1
        session["events"] = pd.concat([first, extra], ignore_index=True)
        actual = learners.replay_values("positive_evidence", {"alpha": .5}, prepared(session))
        np.testing.assert_array_equal(actual, base)

    def test_multiple_rewards_in_long_step(self):
        session = fixture()
        session["steps"] = session["steps"].iloc[:1].copy()
        session["steps"]["step_offset_abs"] = 1.
        session["sensory_mean_deg"] = session["sensory_mean_deg"][:1]
        session["sensory_sd_deg"] = session["sensory_sd_deg"][:1]
        session["events"] = pd.DataFrame({"trial": [1, 1], "step": [1, 1], "reward_time_abs": [.2, .7]})
        history = prepared(session)
        self.assertEqual(history["event_count"].tolist(), [2])
        self.assertTrue(np.isfinite(learners.replay_values("rw", {"alpha": 1.}, history)).all())


@unittest.skipUnless(importlib.util.find_spec("jax"), "JAX optional")
class JaxContracts(unittest.TestCase):
    def test_censored_single_target_numpy_jax_parity(self):
        session = fixture()
        steps = session["steps"]
        steps["target_num"] = 1
        steps["target_order_swapped_at_start"] = False
        steps.loc[10:23, "gaze_valid"] = False
        steps.loc[50:57, "gaze_x_px"] = 100.
        history = prepared(session)
        cases = {"positive_evidence": {"alpha": 2.}, "rw": {"alpha": 2.},
                 "ph": {"alpha": 2., "eta": 1.},
                 "dual_timescale": {"alpha_fast": 3., "alpha_slow": .5, "fast_weight": .5}}
        for family, params in cases.items():
            a = learners.replay_values(family, params, history)
            b = learners.replay_values(family, params, history, engine="jax")
            np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-14)

    def test_numpy_jax_parity_and_gradients(self):
        import jax
        history = prepared()
        params = {"positive_evidence": {"alpha": 2.}, "rw": {"alpha": 2.},
                  "ph": {"alpha": 2., "eta": .5},
                  "dual_timescale": {"alpha_fast": 3., "alpha_slow": .5, "fast_weight": .5}}
        for family, parameter in params.items():
            a = learners.replay_values(family, parameter, history)
            b = learners.replay_values(family, parameter, history, engine="jax")
            np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-14)
        grad = jax.jacfwd(lambda vector: learners.jax_replay_values("ph", vector, history).sum())(np.array([2., .5, 0.]))
        self.assertTrue(np.isfinite(grad).all())

    def test_frozen_cluster_onehot_parity(self):
        import jax.numpy as jnp
        directory = Path(__file__).resolve().parents[3]/"artifacts"/"family_cluster_recovery"/"src"
        if not directory.is_dir():
            self.skipTest("Frozen cluster fixture not shipped with notebooks")
        modules = {}
        with patch.dict(sys.modules):
            for name in ("vlrate", "vltransition_likelihood", "vlsim", "vlrecover"):
                spec = importlib.util.spec_from_file_location(name, directory/(name+".py"))
                module = importlib.util.module_from_spec(spec)
                sys.modules[name] = module
                spec.loader.exec_module(module)
                modules[name] = module
        history = prepared()
        counts = history["event_count"]
        current = np.where(history["probabilities"].sum(axis=1) > 0,
                           history["probabilities"].argmax(axis=1), 2)
        arrays = dict(grid=history["grid"], initial_shape=history["initial_shape"], maximum_shape=history["maximum_rate"],
            sensory_mean=history["sensory_means_deg"], sensory_sd=history["sensory_sd_deg"], cue_sd=history["sensory_sd_deg"],
            current_state=current, trial_start=history["trial_start"], onset=history["onset"], offset=history["offset"],
            event_count=counts, event_time=history["event_times"][:, 0], initial_reward_rate=1.,
            eligibility_tau=history["eligibility_tau"], refractory_period=history["refractory_period"],
            ph_initial_associability=1., value_scale=1., clip_value_difference=False,
            associative_update_code=2, grid_cell_area=history["grid_cell_area"], associative_reference_area=1.,
            ph_surprise_code=1, ph_associability_update_code=1, max_switch_hazard_per_s=5.,
            dual_min_gain_difference=1., dual_fast_gain_min=1.5,
            sensory_mass_x=history["factor_x"], sensory_mass_y=history["factor_y"])
        arrays = {k: jnp.asarray(v) for k, v in arrays.items()}
        cases = [("positive_evidence", 0, {"alpha": 2.}, [2., 0., 0.]),
                 ("rw", 1, {"alpha": 2.}, [2., 0., 0.]),
                 ("ph", 2, {"alpha": 2., "eta": .5}, [2., .5, 0.]),
                 ("dual_timescale", 3, {"alpha_slow": .5, "alpha_fast": 3., "fast_weight": .5}, [.5, 1.5/3.5, .5])]
        for family, code, params, vector in cases:
            # snapshot mode returns only scalar target values plus one map.
            scalars, _ = modules["vlrecover"]._associative_evidence_one_session_jax(
                jnp.asarray(vector), arrays, code, snapshot_indices=jnp.array([0]))
            expected = np.asarray(scalars[1])
            actual = learners.replay_values(family, params, history)
            np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
