"""Small, optimizer-free checks of modern empirical VL2 diagnostics."""
import copy
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import vlfitting_plot as vp


READOUT = (
    "log_acquisition_total_rate", "beta_acquisition_value", "gamma_acquisition_sensory",
    "beta_acquisition_ambiguity", "log_loss_pair_mean_rate", "beta_loss_value",
    "gamma_loss_sensory", "beta_loss_gaze_error", "beta_loss_ambiguity",
    "log_switch_baseline_rate", "beta_switch_value", "gamma_switch_sensory",
    "beta_switch_gaze_error", "beta_switch_gaze_to_other", "beta_switch_target_separation",
    "beta_switch_target_ambiguity", "beta_switch_trial_time",
)


def fixture():
    rows, params = [], []
    for family_index, model in enumerate(vp.FAMILIES):
        for session in range(2):
            for trial in range(2):
                for step in range(12):
                    z = (step-5.5)/5.5
                    origin = np.array([.3+.07*np.sin(step), .3+.08*np.cos(step), 0.])
                    origin[2] = 1-origin[:2].sum()
                    q = np.array([[0., .03*(1+.4*z), .025],
                                  [.03*(1-.4*z), 0., .035],
                                  [.04*(1+.2*z), .04*(1-.2*z), 0.]])
                    q *= 1+.15*trial+.1*session
                    np.fill_diagonal(q, 1-q.sum(axis=1))
                    p = (1-family_index*.01)*q+family_index*.01*np.eye(3)
                    xi, pred = origin[:, None]*q, origin[:, None]*p
                    row = {"model": model, "animal": "lychee", "dataset": "exp1",
                           "session_id": f"s{session}", "date": f"2026.07.0{session+3}",
                           "block": session+1, "trial": trial+1, "step": step+1,
                           "fold": trial+1, "duration_sec": .02 if step%2 else .04,
                           "weight": 1., "step_onset_abs": session*100+trial*10+step*.03,
                           "value_left_z": 0. if model == "no_learning" else -.5*z,
                           "value_right_z": 0. if model == "no_learning" else .5*z,
                           "bout_age_left_sec": step*.04, "bout_age_right_sec": step*.03,
                           "reward_distance_left_deg": 5+z, "reward_distance_right_deg": 5-z,
                           "gaze_distance_left_deg": 1+.5*z, "gaze_distance_right_deg": 2-.5*z,
                           "target_visibility": .8}
                    for prefix, tensor in (("observed", xi), ("conditional", p), ("predicted", pred)):
                        row.update({f"{prefix}_xi_{cell}": tensor.flat[k] for k, cell in enumerate(vp.CELLS)})
                    rows.append(row)
        parameter = {"model": model, "animal": "lychee", "fold": 0,
                     **{name: -.5 if name.startswith("log_") else .1 for name in READOUT},
                     "alpha": .5 if model in {"positive_evidence", "rescorla_wagner", "pearce_hall"} else np.nan,
                     "eta": .5 if model == "pearce_hall" else np.nan,
                     "alpha_slow": .5 if model == "dual_timescale" else np.nan,
                     "alpha_fast": 3. if model == "dual_timescale" else np.nan,
                     "fast_weight": .5 if model == "dual_timescale" else np.nan}
        params.append(parameter)
    return {"predictions": pd.DataFrame(rows), "fold_parameters": pd.DataFrame(params),
            "config": {"evaluation": "in_sample", "state_order": "LRN",
                       "readout_parameter_names": READOUT, "value_scale": "physical_density_fixed"},
            "timing": {"total_seconds": 100., "preprocessing_seconds": 10.}}


class ModernDiagnosticTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_all_families_included_and_evaluation_label_is_not_assumed(self):
        fit = fixture()
        figure, axes, tables = vp.plot_fit(fit)
        self.assertEqual(set(tables["cross_entropy"].model), set(vp.FAMILIES))
        self.assertEqual(len(axes[0, 0].patches), 5)
        self.assertIn("In-sample", figure._suptitle.get_text())
        fit["config"]["evaluation"] = "cross_validated"
        figure, _, _ = vp.plot_fit(fit)
        self.assertIn("Held-out", figure._suptitle.get_text())
        figure, axes, table = vp.plot_interval_r2(fit)
        self.assertEqual(set(table.model), set(vp.FAMILIES))
        self.assertEqual(len(axes), 4)
        self.assertIn("Held-out", figure._suptitle.get_text())

    def test_registered_readout_and_learning_parameters_are_all_shown(self):
        fit = fixture()
        figure, axes, table = vp.plot_parameters(fit)
        self.assertTrue(set(READOUT).issubset(table.parameter))
        self.assertTrue({"alpha", "eta", "alpha_slow", "alpha_fast", "fast_weight"}.issubset(table.parameter))
        self.assertEqual(set(table.loc[table.parameter.eq("eta"), "model"]), {"pearce_hall"})
        self.assertEqual(set(table.loc[table.parameter.eq("alpha_slow"), "model"]), {"dual_timescale"})
        rates = table.loc[table.parameter.eq("log_acquisition_total_rate")]
        np.testing.assert_allclose(rates.value, np.exp(-.5))
        self.assertIn("Learning", axes)
        figure.canvas.draw()

    def test_l_r_permutation_leaves_scores_unchanged(self):
        original, swapped = fixture(), fixture()
        for prefix in ("observed", "conditional", "predicted"):
            tensor = vp._tensor(swapped["predictions"], prefix)[:, [1, 0, 2]][:, :, [1, 0, 2]]
            for k, cell in enumerate(vp.CELLS):
                swapped["predictions"][f"{prefix}_xi_{cell}"] = tensor.reshape(-1, 9)[:, k]
        for function, column in ((vp.cross_entropy_table, "cross_entropy"), (vp.interval_r2_table, "r2")):
            np.testing.assert_allclose(function(original)[column], function(swapped)[column], atol=1e-12, equal_nan=True)

    def test_all_r2_does_not_reward_reconstructing_origin_mass(self):
        fit = fixture()
        p = np.array([[.94, .03, .03], [.03, .94, .03], [.04, .04, .92]])
        origin = vp._tensor(fit["predictions"], "observed").sum(axis=2)
        for prefix, tensor in (("observed", origin[:, :, None]*p),
                               ("conditional", np.broadcast_to(p, (len(origin), 3, 3))),
                               ("predicted", origin[:, :, None]*p)):
            for k, cell in enumerate(vp.CELLS):
                fit["predictions"][f"{prefix}_xi_{cell}"] = tensor.reshape(-1, 9)[:, k]
        table = vp.interval_r2_table(fit)
        self.assertTrue(table.loc[table.transition_family.eq("all"), "r2"].isna().all())

    def test_counts_keep_animals_sessions_and_trials_separate(self):
        fit = fixture()
        other = fit["predictions"].assign(animal="kaki")
        fit["predictions"] = pd.concat([fit["predictions"], other], ignore_index=True)
        table, counts = vp.trial_count_r2_table(fit)
        self.assertEqual(set(table.animal), {"lychee", "kaki"})
        self.assertTrue(table.n_trials.eq(4).all())
        self.assertEqual(len(counts), 2*5*4*4)
        with self.assertRaisesRegex(ValueError, "animal"):
            vp.plot_fit(fit)
        figure, _, _ = vp.plot_fit(fit, animal="lychee")
        self.assertIsNotNone(figure)

    def test_hazard_uses_total_event_mass_divided_by_total_exposure(self):
        frame = pd.DataFrame({"origin_mass": [1., 1.], "duration_sec": [.1, .9],
                              "observed_mass": [.1, .2], "predicted_mass": [.2, .4], "x": [0., 0.]})
        table = vp._aggregate(frame, "x", np.array([-np.inf, np.inf]), 0., 0.)
        self.assertAlmostEqual(table.observed_rate_per_s.iloc[0], .3)
        self.assertAlmostEqual(table.predicted_rate_per_s.iloc[0], .6)

    def test_joint_cross_entropy_matches_both_generic_transition_scores(self):
        import vltransition_likelihood as likelihood
        fit = fixture()
        frame = fit["predictions"].loc[fit["predictions"].model.eq("pearce_hall")].copy()
        rates = np.broadcast_to(np.array([[0., .4, .2], [.3, 0., .1], [.6, .5, 0.]]),
                                (len(frame), 3, 3)).copy()
        probability = likelihood.competing_probabilities(rates, frame.duration_sec.to_numpy())
        observed = vp._tensor(frame, "observed")
        predicted = observed.sum(axis=2)[:, :, None]*probability
        for prefix, tensor in (("conditional", probability), ("predicted", predicted)):
            for k, cell in enumerate(vp.CELLS):
                frame[f"{prefix}_xi_{cell}"] = tensor.reshape(-1, 9)[:, k]
        fit["predictions"] = frame
        score = vp.cross_entropy_table(fit).query("transition_family == 'all'").cross_entropy.iloc[0]
        for mode in ("discrete", "event_exposure"):
            expected = likelihood.transition_nll(rates, observed, frame.duration_sec.to_numpy(),
                                                  weight=frame.weight.to_numpy(), likelihood=mode)
            self.assertAlmostEqual(score, expected, places=12)

    def test_bout_bin_edges_are_physical_and_zero_age_is_supported(self):
        fit = fixture()
        _, _, table = vp.plot_bout_hazard(fit, n_bins=4, upper_quantile=1., first_bin_min_sec=.1)
        first = table.loc[table.bin.eq(0)]
        self.assertTrue(first.bin_lower.eq(0.).all())
        np.testing.assert_allclose(first.bin_upper, .1)
        fit["predictions"][["bout_age_left_sec", "bout_age_right_sec"]] = 0.
        _, _, table = vp.plot_bout_hazard(fit, n_bins=4)
        self.assertTrue(table.predictor_mean.eq(0.).all())

    def test_constant_no_learning_values_and_every_diagnostic_plot(self):
        fit = fixture()
        for function in (vp.plot_calibration, vp.plot_bout_hazard, vp.plot_reward_closer,
                         vp.plot_value_direction, vp.plot_value_gaze):
            figure, axes, table = function(fit, n_bins=4, upper_quantile=1.)
            self.assertEqual(set(table.model), set(vp.FAMILIES), function.__name__)
            self.assertTrue(table.observations_common_across_models.all())
            self.assertGreater(len(axes), 0)
            figure.canvas.draw()
        _, _, table = vp.plot_calibration(fit, n_bins=8)
        self.assertEqual(len(table.loc[table.model.eq("no_learning")]), 1)
        self.assertIn("gaze_bin_lower_deg", vp.plot_value_gaze(fit)[2])

    def test_common_objective_bins_have_identical_observed_curves(self):
        _, _, table = vp.plot_reward_closer(fixture(), n_bins=4, upper_quantile=1.)
        for _, current in table.groupby("bin"):
            self.assertLess(current.observed_probability.max()-current.observed_probability.min(), 1e-12)

    def test_mismatched_support_is_flagged_not_silently_pooled(self):
        fit = fixture()
        index = fit["predictions"].index[fit["predictions"].model.eq("pearce_hall")][0]
        fit["predictions"] = fit["predictions"].drop(index)
        with self.assertWarnsRegex(UserWarning, "support differs"):
            _, _, table = vp.plot_reward_closer(fit, n_bins=4)
        self.assertFalse(table.observations_common_across_models.any())

    def test_probability_or_state_order_errors_are_not_hidden(self):
        fit = fixture()
        fit["config"]["state_order"] = "NLR"
        with self.assertRaisesRegex(ValueError, "state order"):
            vp.validate_predictions(fit)
        fit = fixture()
        fit["predictions"].loc[0, "conditional_xi_LL"] = -1.
        with self.assertRaisesRegex(ValueError, "probabilities"):
            vp.validate_predictions(fit)


if __name__ == "__main__":
    unittest.main()
