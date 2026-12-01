"""Meaningful aggregation and signed-calibration provenance checks."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
import json

import numpy as np
import pandas as pd
from scipy.io import savemat

from standard_report_data import (_weighted_finite, _sum_histograms,
                                  _pool_trials, _calibration_pages, _calibration_vectors, _sha,
                                  _recording_date, _attach_reward_centers,
                                  _fold_policy_prose, _weighted_nll,
                                  _selection_accounting, _all_trial_fit_data,
                                  _native_gaze_page, _recording_inventory_counts,
                                  _reward_peak_ranges, _reward_peak_sentence)


class StandardReportDataTests(unittest.TestCase):
    def test_reward_peak_uses_main_trial_ranges_including_controls(self):
        table = pd.DataFrame(dict(
            trialIndex=[1, 2, 3, 4], runPhase=["pre", "main", "main", "main"],
            rewardCenterXpx=[10, 10, 10, 20], rewardCenterYpx=[8, 8, 8, 8],
        ))
        selected = pd.DataFrame(dict(
            sessionIndex=[1, 1, 2, 2], originalTrialIndex=[2, 4, 2, 4],
            rewardCenterXpx=[10, 20, 10, 20], rewardCenterYpx=[8]*4,
            rewardCenterDisplayXpx=[110., 120., 210., 230.], rewardCenterDisplayYpx=[58.]*4,
        ))
        result = _reward_peak_ranges(
            selected, [table, table], [[100, 50, 201, 151], [200, 50, 301, 151]],
            {(1, 2): (.13, .28), (1, 3): (.13, .28)},
        )
        self.assertEqual(result[0], dict(recordingIndex=1, firstMainTrial=1,
                                        lastMainTrial=2, displayPx=(110., 58.), stimulusRelative=(.13, .28)))
        self.assertEqual(result[1]["firstMainTrial"], 3)
        self.assertIsNone(result[3]["displayPx"])
        self.assertEqual(result[1]["stimulusRelative"], (.19, .07))
        self.assertIn("[0.13, 0.28] on R1 main trials 1-2", _reward_peak_sentence(result))
        self.assertIn("[0, 0] at the upper left", _reward_peak_sentence(result))
        self.assertIn("unavailable on R2 main trial 2", _reward_peak_sentence(result))

    def test_native_page_renders_frozen_csv_without_cached_png(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);qcdir=root/'qc';figures=root/'figures';qcdir.mkdir();figures.mkdir()
            source=qcdir/'representative_gaze.csv'
            rows=[]
            for original,visibility in [(4,.6),(8,1.)]:
                for time in [0.,1.,5.9,6.2]:
                    rows.append(dict(trialIndex=original,visibility=visibility,timeFromGoSec=time,
                        gazeXdeg=.1*time,gazeYdeg=-.1*time,target1Xpx=900+time,target1Ypx=500,
                        target2Xpx=1000-time,target2Ypx=580))
            pd.DataFrame(rows).to_csv(source,index=False);before=source.read_bytes()
            qc=dict(geometry=dict(fixationCenterPx=[960,540],monitorWidthCm=54,viewingDistanceCm=65,screenRect=[0,0,1920,1080]))
            mapping=pd.DataFrame(dict(globalTrialIndex=[1,2],sessionIndex=[1,1],originalTrialIndex=[4,8]))
            page,evidence=_native_gaze_page(dict(qc_dir=str(qcdir),session_id='recording_A'),qc,mapping,figures)
            self.assertTrue((figures/'representative_gaze.png').is_file())
            self.assertFalse((qcdir/'representative_gaze.png').exists())
            self.assertEqual(source.read_bytes(),before)
            self.assertIn('source trial 4 = analysis trial 1',page['caption'])
            self.assertIn('source trial 8 = analysis trial 2',page['caption'])
            self.assertEqual(evidence['role'],'frozen_native_gaze_csv')

    def test_full_inventory_counts_include_zero_eligible_recording(self):
        records=[dict(n_saved_trials=n,phase_counts=dict(pre=1,main=n-1)) for n in [10,15,2,11,10,11]]
        tables=[pd.DataFrame(dict(runPhase=['pre']*5+['main']*52))]
        result=_recording_inventory_counts(dict(recordings=records),tables)
        self.assertEqual(result['nSavedTrials'],59)
        self.assertEqual(result['phaseCounts'],dict(pre=6,main=53))
        self.assertEqual(result['nContributingSavedTrials'],57)
        self.assertEqual(result['contributingPhaseCounts'],dict(main=52,pre=5))

    def test_zero_test_observations_do_not_poison_weighted_nll(self):
        self.assertEqual(_weighted_nll([2., np.nan, 4.], [10, 0, 10]), 3.)
        self.assertTrue(np.isnan(_weighted_nll([np.nan], [0])))
        with self.assertRaises(ValueError):
            _weighted_nll([np.nan], [1])

    def test_attempt_completion_and_model_eligibility_remain_distinct(self):
        bundle=dict(selection_summary=dict(main_attempts=53,completed_main_attempts=47,
            sm3_eligible_trials=43,one_target_main=4,aborted_or_unscored_main=6))
        self.assertEqual(_selection_accounting(bundle,43)['main_attempts'],53)
        with self.assertRaises(ValueError):
            _selection_accounting(bundle,47)

    def test_final_parameter_source_is_separate_all_trial_fit(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);cv=root/'cv';final=root/'all_trials';cv.mkdir();final.mkdir()
            source=root/'source.mat';source.write_bytes(b'source');inputs=root/'inputs.mat';inputs.write_bytes(b'input')
            (cv/'fit_config.json').write_text('{}')
            pd.DataFrame([dict(sensory_sd_zero_speed=999)]).to_csv(cv/'parameters_by_fold_condition.csv',index=False)
            config=dict(fit_role='all_trials',held_out=False,input_export_sha256=_sha(inputs),
                raw_source_sha256=_sha(source),parent_cv_fit_config_sha256=_sha(cv/'fit_config.json'),n_trials=43,
                base_defaults=dict(sensory_sd_bounds=[.001,30],p_switch_bounds=[.0001,.5],sigma_bounds=[.001,15],
                    beta_velocity_bounds=[0,3],sensorimotor_latency_bounds_ms=[60,200]))
            (final/'fit_config.json').write_text(json.dumps(config))
            (final/'optimization_history.json').write_text('[]')
            diagnostic=dict(heldOut=False,training_objectives=[3.,2.],selected_start=2,training_objective=2.,
                convergence=dict(converged=True),all_starts_converged=True,all_inner_optimizers_successful=True)
            (final/'fit_diagnostics.json').write_text(json.dumps(diagnostic))
            final_row=dict(condition_index=1,backgroundNoiseLvl=1,targetVisibility=.6,sensory_sd_zero_speed=2.,
                p_switch=.02,acquisition_rate_per_s=1.,loss_rate_per_s=.2,beta_velocity=1.,sigma_motor=.3,
                sensorimotor_latency_ms=100.,in_sample_nll_per_obs=2.,in_sample_n_obs=10)
            pd.DataFrame([final_row]).to_csv(final/'parameters_by_condition.csv',index=False)
            import joblib
            joblib.dump(dict(fit_design=dict(fit_role='all_trials'),trial_idx=np.arange(1,44),
                config=dict(difficulty_slope_bounds=[0,3],hazard_rate_bounds=[.001,20],median_dt=.04),
                fit_result=dict(condition_fits=[final_row],theta=[0,0,0,-1,0,0])),final/'sm3_model.joblib')
            sm3=dict(all_trial_fit_dir=str(final),fit_dir=str(cv),input_file=str(inputs),source_file=str(source))
            audit,parameters=_all_trial_fit_data(sm3)
            self.assertEqual(parameters.sensory_sd_zero_speed.tolist(),[2.])
            self.assertEqual(parameters.expected_target_switches_per_s.tolist(),[.5])
            self.assertEqual(audit["switchReferenceStepSec"],.04)
            self.assertEqual(audit['nTrials'],43);self.assertEqual(audit['selectedStart'],2)
            config['held_out']=True;(final/'fit_config.json').write_text(json.dumps(config))
            with self.assertRaises(ValueError):_all_trial_fit_data(sm3)

    def test_recording_balanced_policy_keeps_accepted_t001_prose(self):
        bundle = dict(scientific_settings=dict(fold_policy="recording_condition_balanced",
                      fold_policy_note="Balance every recording and condition"))
        paragraph, methods = _fold_policy_prose(bundle, 1, 2)
        self.assertEqual(paragraph, "Whole-trial folds are balanced by recording and condition within this one-day session; held-out trials do not test a new recording or day.")
        self.assertIn("recording-by-condition counts are balanced", methods)

    def test_sparse_or_default_policy_claims_only_condition_balance(self):
        note = "A recording/condition cell has fewer than two trials"
        bundle = dict(scientific_settings=dict(fold_policy="condition_balanced", fold_policy_note=note))
        for value in (bundle, {}):
            paragraph, methods = _fold_policy_prose(value, 1, 2)
            self.assertIn("balanced by condition", paragraph)
            self.assertIn("balanced by condition", methods)
            self.assertNotIn("balanced by recording", paragraph)
            self.assertNotIn("recording-by-condition counts are balanced", methods)
        self.assertIn(note, _fold_policy_prose(bundle, 1, 2)[0])
        self.assertNotIn("balanced by recording", _fold_policy_prose(bundle, 1, 1)[0])

    def test_same_day_recordings_are_one_session(self):
        a = _recording_date(dict(recording_date="2026-11-23", qc_dir="missing", session_id="1532"))
        b = _recording_date(dict(recording_date="2026-11-23", qc_dir="missing", session_id="1617"))
        c = _recording_date(dict(recording_date="2026-11-24", qc_dir="missing", session_id="0900"))
        self.assertEqual(len({a, b}), 1)
        self.assertEqual(len({a, b, c}), 2)
        with self.assertRaises(ValueError):
            _recording_date(dict(qc_dir="missing", session_id="1532"))

    def test_display_reward_centers_come_from_frozen_input(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "input.mat"
            savemat(path, {"trialMeta": dict(trialIdx=np.array([2, 1]),
                rewardCenterPx=np.array([[1046., 697.], [561., 487.]]))})
            trials = pd.DataFrame(dict(trialIndex=[1, 2], rewardCenterXpx=[141., 626.]))
            result = _attach_reward_centers(trials, path)
            self.assertEqual(result.rewardCenterDisplayXpx.tolist(), [561., 1046.])
            self.assertEqual(result.rewardCenterXpx.tolist(), [141., 626.])

    def test_finite_support_uses_sample_denominator(self):
        fraction, total = _weighted_finite([
            dict(nEyeSamplesMain=10, weightedFiniteFractionMain=.1),
            dict(nEyeSamplesMain=90, weightedFiniteFractionMain=.9)])
        self.assertEqual(total, 100)
        self.assertAlmostEqual(fraction, .82)

    def test_histograms_require_identical_edges(self):
        h = dict(flipIntervalEdgesMs=[0, 1, 2], flipIntervalCounts=[3, 4],
                 eyeIntervalEdgesMs=[0, 1], eyeIntervalCounts=[7], nFlipIntervals=7,
                 nEyeIntervals=7, flipIntervalsOutsideBins=0, eyeIntervalsOutsideBins=0)
        result = _sum_histograms([dict(timingHistograms=h), dict(timingHistograms=h)])
        self.assertEqual(result["flipIntervalCounts"], [6, 8])
        changed = deepcopy(h); changed["flipIntervalEdgesMs"] = [0, 1, 3]
        with self.assertRaises(ValueError):
            _sum_histograms([dict(timingHistograms=h), dict(timingHistograms=changed)])

    def test_colliding_source_indices_map_to_distinct_analysis_ids(self):
        def table(vis):
            return pd.DataFrame(dict(trialIndex=[1, 4, 5], selectedForCCG=[0, 1, 1],
                background=[1, 1, 1], visibility=[vis, vis, vis]))
        mapping = pd.DataFrame(dict(globalTrialIndex=[1, 2, 3, 4], sessionIndex=[1, 1, 2, 2],
                                   originalTrialIndex=[4, 5, 4, 5], background=[1]*4,
                                   visibility=[.6, .6, .7, .7]))
        result = _pool_trials([table(.6), table(.7)], mapping, ["a", "b"])
        self.assertEqual(result.trialIndex.tolist(), [1, 2, 3, 4])
        self.assertEqual(result.originalTrialIndex.tolist(), [4, 5, 4, 5])
        with self.assertRaises(ValueError):
            _pool_trials([table(.6), table(.7)], mapping.iloc[:-1], ["a", "b"])

    def test_signed_calibration_comes_from_saved_vectors(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "cal.mat"
            target = np.array([2., -3.]); errors = np.array([[.3, .4], [-.6, .8]])
            summary = dict(targetDeg=target, gazeDeg=target+errors, errorDeg=errors,
                           radialErrorDeg=np.array([.5, 1.]), nSamples=np.array([51, 49]))
            savemat(path, {"ex": {"eyeCal": {"validation": {"summary": summary}}}})
            epoch = dict(calibrationFile=str(path), sourceSha256=_sha(path), epochId=2, sessionId="a")
            validation = pd.DataFrame([dict(presentationIndex=1, targetXdeg=2., targetYdeg=-3.,
                                            rightRadialErrorDeg=.5, leftRadialErrorDeg=1.)])
            before = path.read_bytes()
            result = _calibration_vectors(epoch, validation)
            np.testing.assert_allclose(result.errorYdeg, [.4, .8])
            np.testing.assert_allclose(result.errorXdeg, [.3, -.6])
            self.assertEqual(result.eye.tolist(), ["right", "left"])
            self.assertEqual(path.read_bytes(), before)
            validation.loc[0, "leftRadialErrorDeg"] = 2.
            with self.assertRaises(ValueError):
                _calibration_vectors(epoch, validation)


    def test_calibration_coverage_with_no_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "embedded.mat"
            savemat(path, {"ex": {"eyeCal": {"savedAtPTB": 10.0}}})
            epoch = dict(calibrationFile=str(path), sourceSha256=_sha(path), epochId=1, sessionId="a",
                         globalTrialIndices=[1, 2], firstOriginalTrialIndex=4, lastOriginalTrialIndex=7)
            pages, vectors = _calibration_pages([epoch], pd.DataFrame(columns=["epochId"]), Path(temp), "cal")
            self.assertEqual(len(pages), 1)
            self.assertNotIn("figure", pages[0])
            self.assertEqual(pages[0]["table"][1], [1, "a", 2, "4-7"])
            self.assertTrue(vectors.empty)

    def test_matching_missing_eye_validation_is_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"cal.mat"
            errors=np.array([[.3,.4],[np.nan,np.nan]])
            summary=dict(targetDeg=np.array([0.,0.]),gazeDeg=errors,errorDeg=errors,
                         radialErrorDeg=np.array([.5,np.nan]),nSamples=np.array([20,0]))
            savemat(path,{"ex":{"eyeCal":{"validation":{"summary":summary}}}})
            epoch=dict(calibrationFile=str(path),sourceSha256=_sha(path),epochId=1,sessionId="a")
            validation=pd.DataFrame([dict(presentationIndex=1,targetXdeg=0.,targetYdeg=0.,
                                         rightRadialErrorDeg=.5,leftRadialErrorDeg=np.nan)])
            result=_calibration_vectors(epoch,validation)
            self.assertTrue(np.isnan(result.loc[result.eye.eq("left"),"radialErrorDeg"]).all())
            self.assertEqual(result.loc[result.eye.eq("left"),"nSamples"].iloc[0],0)
            validation.loc[0,"leftRadialErrorDeg"]=.2
            with self.assertRaises(ValueError):_calibration_vectors(epoch,validation)


if __name__ == "__main__":
    unittest.main()
