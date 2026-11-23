"""Historical step-grid pilots cannot silently impersonate native REMoDNaV."""
import ast
from pathlib import Path
import unittest

import pandas as pd
import vlendpoint_data as endpoint
from test_vlendpoint_data import session_fixture

HERE = Path(__file__).resolve().parent


def load_small_function(module, name):
    # These pure backend gates do not need the large learner/JAX imports.
    parsed = ast.parse((HERE/module).read_text(encoding="utf-8"))
    node = next(n for n in parsed.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(HERE/module), "exec"), namespace)
    return namespace[name]


class LowrateContractTests(unittest.TestCase):
    def test_endpoint_default_requires_native_events(self):
        with self.assertRaisesRegex(ValueError, "Native REMoDNaV"):
            endpoint.build_endpoint_events(session_fixture())

    def test_legacy_pilot_is_explicit_and_marked(self):
        for name in ("legacy", "manual", "step-pilot", "step_pilot"):
            result = endpoint.build_endpoint_events(session_fixture(), detector=name)
            self.assertEqual(len(result), 2)
            self.assertEqual(result.attrs["detector"], "legacy")
            self.assertEqual(result.attrs["event_source"], "step-sampled-pilot")

    def test_external_events_accepted_without_redetection_or_false_label(self):
        raw = pd.DataFrame(dict(trial=[1],onset_sec=[.39],offset_sec=[.40],
            start_x_deg=[0.],start_y_deg=[0.],endpoint_x_deg=[2.],endpoint_y_deg=[0.],gaze_complete=[True]))
        raw.attrs["detector_config"] = {"backend":"remodnav", "schema":"test-native"}
        result = endpoint.build_endpoint_events(session_fixture(), raw_events=raw)
        self.assertEqual(len(result),1)
        self.assertEqual(result.attrs["detector"],"external")
        self.assertEqual(result.attrs["external_detector_metadata"]["detector_config"],raw.attrs["detector_config"])

    def test_unknown_backend_and_irrelevant_settings_not_ignored(self):
        with self.assertRaisesRegex(ValueError,"detector must"):
            endpoint.build_endpoint_events(session_fixture(), detector="automatic-magic")
        with self.assertRaisesRegex(ValueError,"not used"):
            endpoint.build_endpoint_events(session_fixture(), detector="legacy", remodnav_settings={"noise_factor":5})

    def test_sm_and_value_pilots_require_explicit_legacy(self):
        for module,name in (("sm.py","_step_saccade_detector"),("vallearn.py","_require_legacy_step_saccades")):
            gate = load_small_function(module,name)
            with self.assertRaisesRegex(ValueError,"modeling-step"):
                gate("remodnav")
            self.assertEqual(gate("legacy"),"legacy")
            self.assertEqual(gate("step_pilot"),"legacy")
            with self.assertRaises(ValueError):
                gate("legacy", {"noise_factor":5})

    def test_public_default_contracts(self):
        for module,names in (("sm.py",("_detect_step_saccades","fit_sm_saccade_gain")),
            ("vallearn.py",("build_saccade_reward_pull_diagnostic","build_all_transition_reward_pull_diagnostic"))):
            parsed=ast.parse((HERE/module).read_text(encoding="utf-8"))
            for name in names:
                f=next(n for n in parsed.body if isinstance(n,ast.FunctionDef) and n.name==name)
                defaults={a.arg:ast.literal_eval(d) for a,d in zip(f.args.kwonlyargs,f.args.kw_defaults) if d is not None}
                self.assertEqual(defaults["detector"],"remodnav")


if __name__=="__main__":
    unittest.main()
