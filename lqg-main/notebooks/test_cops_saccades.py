"""Shared REMoDNaV default and raw-observation/legacy compatibility contracts."""
import unittest
from unittest.mock import patch
import numpy as np
import cops_saccades as shared
import systemid_saccades as systemid


class SharedSaccadeTests(unittest.TestCase):
    def test_no_manual_amplitude_floor_in_default(self):
        config=shared.detector_config()
        self.assertEqual(config["backend"],"remodnav")
        self.assertNotIn("min_amplitude",config["settings"])
        self.assertEqual(config["settings"]["min_saccade_duration"],.01)

    def test_settings_change_signature_but_irrelevant_legacy_thresholds_do_not(self):
        base=shared.detector_signature()
        self.assertEqual(base,shared.detector_signature(legacy_settings={"min_amplitude":9}))
        self.assertNotEqual(base,shared.detector_signature(remodnav_settings={"noise_factor":6}))
        self.assertNotEqual(shared.detector_signature("legacy",legacy_settings={"min_amplitude":1}),
                            shared.detector_signature("legacy",legacy_settings={"min_amplitude":.5}))

    def test_missing_dependency_does_not_silently_fallback(self):
        with patch.object(shared,"_remodnav",side_effect=ImportError("install remodnav")):
            with self.assertRaises(ImportError):
                shared.detect_remodnav(np.arange(100)/500,np.zeros((100,2)))

    def test_unknown_settings_rejected(self):
        with self.assertRaisesRegex(ValueError,"Unknown"):
            shared.detector_config(remodnav_settings={"min_amplitude":1})

    def test_low_rate_not_mislabeled_native(self):
        with self.assertRaisesRegex(ValueError,"native|30-Hz"):
            shared.detect_remodnav(np.arange(100)/30,np.zeros((100,2)))

    def test_empty_input_and_reversed_clock(self):
        result=shared.detect_remodnav([],np.empty((0,2)))
        self.assertTrue(result["events"].empty)
        with self.assertRaisesRegex(ValueError,"increasing"):
            shared.detect_remodnav([0,.002,.001],np.zeros((3,2)))

    def test_invalid_runs_are_not_joined_and_input_is_unchanged(self):
        t=np.arange(400)/500
        g=np.zeros((400,2));g[160:240]=np.nan
        original=g.copy()
        result=shared.detect_remodnav(t,g)
        np.testing.assert_array_equal(g,original)
        self.assertTrue(np.isnan(result["processed_gaze"][160:240]).all())
        self.assertEqual([(s["first"],s["stop"]) for s in result["segments"]],[(0,160),(240,400)])
        self.assertFalse(result["valid_mask"][160:240].any())

    def test_gap_splits_even_if_positions_are_valid(self):
        t=np.arange(400)/500;t[200:]+=.1
        result=shared.detect_remodnav(t,np.zeros((400,2)))
        self.assertEqual([(s["first"],s["stop"]) for s in result["segments"]],[(0,200),(200,400)])

    def test_manual_legacy_exactly_preserved(self):
        t=np.arange(0,1,.001);g=np.zeros((len(t),2));g[:,0]=2*np.clip((t-.4)/.03,0,1)
        actual=systemid.detect_saccades(t,g,detector="legacy")
        expected=systemid._detect_saccades_legacy(t,g)
        np.testing.assert_array_equal(actual.to_numpy(),expected.to_numpy())

    def test_raw_endpoints_with_explicit_package_frame(self):
        class FakeClassifier:
            def __init__(self,**kwargs):pass
            def preproc(self,raw,**kwargs):
                return np.rec.fromarrays([raw["x"]+10,raw["y"]+20,np.ones(len(raw))],names="x,y,vel")
            def __call__(self,pp,**kwargs):
                return [dict(label="ISAC",start_time=.05,end_time=.07,peak_vel=80,amp=.2,
                    start_x=10,start_y=20,end_x=11,end_y=21)]
        class FakeModule:EyegazeClassifier=FakeClassifier
        t=np.arange(100)/500;g=np.column_stack([t,t*2])
        with patch.object(shared,"_remodnav",return_value=FakeModule):
            r=shared.detect_remodnav(t,g)
        e=r["events"].iloc[0]
        self.assertEqual(e.onset_index,25)
        self.assertEqual(e.end_index,34)
        self.assertAlmostEqual(e.dx,g[34,0]-g[25,0])
        self.assertAlmostEqual(e.amplitude,np.linalg.norm(g[34]-g[25]))
        self.assertAlmostEqual(e.filtered_amplitude,.2)

    def test_default_multi_trial_builder_and_provenance(self):
        from test_systemid_saccades import synthetic_trial
        trials=[synthetic_trial(1),synthetic_trial(2)]
        for tr in trials:
            tr["gaze"] += np.random.default_rng(tr["trial"]).normal(0,.002,tr["gaze"].shape)
        tables=systemid.build_saccade_tables(trials,bin_width=.1)
        self.assertEqual(tables["settings"]["detector"],"remodnav")
        self.assertGreater(len(tables["detections"]),0)
        self.assertEqual(tables["trial_summary"].shape[0],2)
        self.assertTrue(tables["saccade_detector_signature"])


if __name__=="__main__":unittest.main()
