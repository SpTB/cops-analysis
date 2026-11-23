"""Shared native detector adapters and downstream provenance contracts."""
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd

import cops_eye
import cops_saccades
import attract_lm
import pup_trans


def example():
    t=np.arange(1000)/500.
    g=np.zeros((len(t),2))
    g[200:211,0]=np.linspace(0,.4,11)
    g[211:,0]=.4
    mask=np.ones(len(t),bool)
    mask[350:450]=False
    frame=pd.DataFrame(dict(onset_index=[200],end_index=[210],onset=[t[200]],end=[t[210]],
        duration=[t[210]-t[200]],amplitude=[.4],dx=[.4],dy=[0.],peak_speed=[50.]))
    raw=dict(events=frame,processed_gaze=g.copy(),speed=np.full(len(t),50.),
        valid_mask=mask,sample_interval=.002,config={})
    coarse=np.arange(60)/30.
    data=dict(trial_idx=np.array([5]),gaze=np.zeros((1,len(coarse),2)),t_rel=coarse[None],
        gaze_available=np.ones((1,len(coarse)),bool),target_available=np.ones((1,len(coarse)),bool),
        x1=np.tile([1.,0.],(1,len(coarse),1)),x2=np.tile([-1.,0.],(1,len(coarse),1)),
        reward_center=np.array([[0.,1.]]),background=np.array([1.]),visibility=np.array([1.]))
    prepared=dict(block=1,data=data,native_eye={5:dict(time=t,gaze_deg=g,valid=np.ones(len(t),bool))})
    states=np.ones((1,len(coarse)),int)
    return t,g,raw,prepared,(states,np.ones_like(states,float),True)


class EyeAdapterTests(unittest.TestCase):
    def test_legacy_is_numerically_unchanged(self):
        t=np.arange(200)/500.
        x=np.zeros(len(t)); x[60:80]=np.linspace(0,4,20); x[80:]=4
        valid=np.ones(len(t),bool);valid[140:145]=False
        expected=cops_eye._detect_saccades_legacy(t,x,np.zeros(len(t)),valid=valid)
        actual=cops_eye.detect_saccades(t,x,np.zeros(len(t)),valid=valid,detector="legacy")
        for key,value in expected.items():
            np.testing.assert_equal(actual[key],value,err_msg=key)
        self.assertEqual(actual["detector"],"legacy")

    def test_remodnav_indices_raw_units_and_no_legacy_floor(self):
        t,g,raw,_,_=example()
        with patch.object(cops_saccades,"detect_remodnav",return_value=raw) as detect:
            result=cops_eye.detect_saccades(t,g[:,0]*50,g[:,1]*50,position_scale=50.,
                min_amplitude=100.,min_duration=10.,speed_threshold=1e6)
        np.testing.assert_allclose(detect.call_args.args[1],g)
        np.testing.assert_array_equal(result["start_indices"],[201])
        np.testing.assert_array_equal(result["onset_indices"],[200])
        np.testing.assert_array_equal(result["stop_indices"],[210])
        np.testing.assert_allclose(result["onset_times"],[.4])
        np.testing.assert_allclose(result["amplitudes"],[.4])
        np.testing.assert_allclose(result["smoothed_x"],g[:,0]*50)
        self.assertEqual(result["speed"][0],50.)

    def test_legacy_override_and_unknown_setting(self):
        t,g,_,_,_=example()
        with patch.object(cops_eye,"_detect_saccades_legacy",return_value={}) as detect:
            cops_eye.detect_saccades(t,g[:,0],g[:,1],detector="manual",legacy_settings={"min_amplitude":.25})
        self.assertEqual(detect.call_args.kwargs["min_amplitude"],.25)
        with self.assertRaisesRegex(ValueError,"Unsupported"):
            cops_eye.detect_saccades(t,g[:,0],g[:,1],legacy_settings={"misspelled":1.})

    def test_remodnav_settings_change_signature(self):
        a=cops_eye.saccade_detector_signature()
        b=cops_eye.saccade_detector_signature(remodnav_settings={"noise_factor":7.})
        self.assertNotEqual(a,b)

    def test_native_requirement_is_actionable(self):
        _,_,_,prepared,state=example();prepared.pop("native_eye")
        with patch.object(attract_lm,"_state_arrays",return_value=state),patch.object(attract_lm,"_resolve_prepared_latency_ms",return_value=0.):
            with self.assertRaisesRegex(ValueError,"requires native-rate"):
                attract_lm.detect_attractor_saccades(prepared,sensorimotor_latency_ms=0.)

    def test_small_event_kept_and_timing_exposure_excludes_native_gap(self):
        _,_,raw,prepared,state=example()
        with patch.object(cops_saccades,"detect_remodnav",return_value=raw),patch.object(attract_lm,"_state_arrays",return_value=state),patch.object(attract_lm,"_resolve_prepared_latency_ms",return_value=0.):
            events=attract_lm.detect_attractor_saccades(prepared,sensorimotor_latency_ms=0.,
                state_stability_ms=0.,post_state_stability_ms=0.,min_amplitude_deg=1.)
            self.assertEqual(len(events),1)
            self.assertAlmostEqual(events.iloc[0].amplitude_deg,.4)
            self.assertAlmostEqual(events.iloc[0].start_time_s,.4)
            self.assertIn("saccade_detector_signature",events)
            risk=attract_lm.build_saccade_timing_risk_set(prepared,all_events=events,
                animal="lychee",date="2026.11.12",sensorimotor_latency_ms=0.)
        self.assertTrue(risk.loc[risk.time_s.ge(.7)&risk.time_s.lt(.9)].empty)
        self.assertTrue(risk.saccade_detector.eq("remodnav").all())
        prepared["saccade_detection_support"]["signature"]="stale"
        with self.assertRaisesRegex(ValueError,"matching native support"):
            attract_lm.build_saccade_timing_risk_set(prepared,all_events=events)

    def test_pupil_cache_schema_changes(self):
        self.assertNotEqual(pup_trans.PUPIL_CACHE_SCHEMA,"pupil-deconvolution-cache-v1")
        a=pup_trans._pupil_prepare_cache_key("lychee",dict(background_noise_gt=0.,detector="remodnav"),"actual-detector-v1")
        b=pup_trans._pupil_prepare_cache_key("lychee",dict(background_noise_gt=0.,detector="remodnav",legacy_settings={"min_amplitude":100.}),"actual-detector-v1")
        c=pup_trans._pupil_prepare_cache_key("lychee",dict(background_noise_gt=0.),"actual-detector-v2")
        d=pup_trans._pupil_prepare_cache_key("lychee",dict(background_noise_gt=1.),"actual-detector-v1")
        self.assertEqual(a,b)
        self.assertNotEqual(a,c)
        self.assertNotEqual(a,d)


if __name__=="__main__":
    unittest.main()
