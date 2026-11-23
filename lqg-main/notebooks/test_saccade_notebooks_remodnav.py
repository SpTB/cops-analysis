"""Shared detector notebook wiring/cache tests; no data loading or fitting."""
import ast
import json
from pathlib import Path
import unittest

import pandas as pd
import cops_saccades

ROOT=Path(__file__).resolve().parent
NAMES=("systemId.ipynb","pupTrans.ipynb","saccTiming.ipynb","0.4.buildAttractLM.ipynb","0.4.2attractGain.ipynb","0.4.4.latencySensitivity.ipynb","0.4.5.variantTesting.ipynb","4.1.fitAttract.ipynb")
FUNCTIONS={"detect_attractor_saccades","detect_attractor_day_saccades","prepare_dynamic_attractor_range","prepare_pupil_day","fit_pupil_deconvolution_range"}
SETTINGS={"SACCADE_DETECTOR","REMODNAV_SETTINGS","LEGACY_SACCADE_SETTINGS","SACCADE_DETECTOR_CONFIG","SACCADE_DETECTOR_SIGNATURE"}


def notebook(name):
    return json.loads((ROOT/name).read_text(encoding="utf-8"))


def settings_namespace(name):
    cells=notebook(name)["cells"]
    source=next("".join(c.get("source",[])) for c in cells if "SACCADE_DETECTOR_SIGNATURE =" in "".join(c.get("source",[])))
    tree=ast.parse(source)
    nodes=[n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in SETTINGS for t in n.targets) or isinstance(n,ast.FunctionDef) and n.name.startswith("_saccade_") or isinstance(n,ast.FunctionDef) and n.name=="_stamp_saccade_detector"]
    context={"cops_saccades":cops_saccades,"Path":Path,"MAX_EYE_GAP_SEC":.010}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),name,"exec"),context)
    return context


class NotebookDetectorTests(unittest.TestCase):
    def test_code_cells_parse_and_default_is_remodnav(self):
        for name in NAMES:
            with self.subTest(notebook=name):
                for cell in notebook(name)["cells"]:
                    if cell.get("cell_type")=="code":
                        ast.parse("".join(cell.get("source",[])))
                context=settings_namespace(name)
                self.assertEqual(context["SACCADE_DETECTOR"],"remodnav")
                self.assertEqual(context["REMODNAV_SETTINGS"],{})

    def test_native_calls_forward_shared_settings(self):
        for name in NAMES:
            for index,cell in enumerate(notebook(name)["cells"]):
                if cell.get("cell_type")!="code":
                    continue
                for node in ast.walk(ast.parse("".join(cell.get("source",[])))):
                    if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr in FUNCTIONS:
                        with self.subTest(notebook=name,cell=index,function=node.func.attr):
                            keys={k.arg for k in node.keywords}
                            self.assertTrue({"detector","remodnav_settings","legacy_settings"}.issubset(keys))

    def test_cache_guards_reject_unprovenanced_and_mixed_events(self):
        for name in NAMES:
            with self.subTest(notebook=name):
                context=settings_namespace(name)
                sig=context["SACCADE_DETECTOR_SIGNATURE"]
                check=context["_saccade_cache_matches"]
                self.assertFalse(check({"schema":"old"}))
                self.assertFalse(check({"config":{"saccade_detector_signature":"legacy"}}))
                self.assertTrue(check({"config":{"saccade_detector_signature":sig}}))
                self.assertTrue(check({"events":pd.DataFrame({"saccade_detector_signature":[sig,sig]})}))
                self.assertFalse(check({"events":pd.DataFrame({"saccade_detector_signature":[sig,"other"]})}))
                self.assertFalse(check({"events":pd.DataFrame({"saccade_detector_signature":[sig,None]})}))
                with self.assertRaises(ValueError):
                    context["_stamp_saccade_detector"]({"events":pd.DataFrame({"saccade_detector_signature":["other"]})})
                current=context["_stamp_saccade_detector"]({})
                self.assertTrue(check(current))
                self.assertIn(sig,str(context["_saccade_cache_path"](Path("example.joblib"))))

    def test_legacy_settings_remain_explicit(self):
        for name in NAMES:
            with self.subTest(notebook=name):
                context=settings_namespace(name)
                legacy=context["LEGACY_SACCADE_SETTINGS"]
                self.assertIn("speed_threshold",legacy)
                self.assertIn("min_amplitude",legacy)
                self.assertIn("min_duration",legacy)

    def test_explicit_saved_fit_loaders_are_guarded(self):
        for name in ("4.1.fitAttract.ipynb","0.4.5.variantTesting.ipynb","0.4.4.latencySensitivity.ipynb"):
            for index,cell in enumerate(notebook(name)["cells"]):
                if cell.get("cell_type")!="code":
                    continue
                source="".join(cell.get("source",[]))
                if "joblib.load(" in source:
                    with self.subTest(notebook=name,cell=index):
                        self.assertIn("_saccade_cache_matches(",source)


if __name__=="__main__":
    unittest.main()
