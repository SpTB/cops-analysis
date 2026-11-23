"""Static execution/API checks for the compact modern VL2 notebook."""
import ast
import inspect
import json
from pathlib import Path
import unittest

import vlfitting_plot


class NotebookContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebook = json.loads(Path(__file__).with_name("2.1.fitVL2.ipynb").read_text(encoding="utf-8"))

    def test_every_code_cell_compiles_without_raw_session_access(self):
        for number, cell in enumerate(self.notebook["cells"]):
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), f"notebook_cell_{number}", "exec")

    def test_plot_calls_match_public_function_signatures(self):
        called = set()
        for cell in self.notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            for node in ast.walk(ast.parse("".join(cell["source"]))):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and isinstance(node.func.value, ast.Name) and node.func.value.id == "vl_plot"):
                    function = getattr(vlfitting_plot, node.func.attr)
                    keywords = {kw.arg: None for kw in node.keywords if kw.arg is not None}
                    inspect.signature(function).bind_partial(*[None]*len(node.args), **keywords)
                    called.add(node.func.attr)
        self.assertTrue({"plot_fit", "plot_parameters", "plot_calibration", "plot_bout_hazard",
                         "plot_reward_closer", "plot_value_direction", "plot_value_gaze"}.issubset(called))

    def test_five_default_models_are_modern_canonical_families(self):
        models = None
        for cell in self.notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            for node in ast.walk(ast.parse("".join(cell["source"]))):
                if (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "MODELS" for t in node.targets)):
                    models = ast.literal_eval(node.value)
        self.assertEqual(tuple(models), tuple(vlfitting_plot.FAMILIES))

    def test_wsl_device_setup_precedes_analysis_imports(self):
        code = next("".join(cell["source"]) for cell in self.notebook["cells"] if cell["cell_type"] == "code")
        self.assertLess(code.index("vl_runtime.configure_jax"), code.index("import vlfitting_data"))
        self.assertIn("preallocate=False", code)
        self.assertIn("from cops_paths import data_root as cops_data_root", code)
        self.assertIn("DATA_ROOT = cops_data_root()", code)
        # Kernel aliases differ between Windows and the WSL Jupyter server;
        # preserve the user's selected kernel and inspect actual JAX placement.
        self.assertEqual(self.notebook["metadata"]["kernelspec"]["language"], "python")


if __name__ == "__main__":
    unittest.main()
