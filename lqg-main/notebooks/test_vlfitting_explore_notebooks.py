"""Static, raw-data/JAX-free contracts for the migrated exploratory notebooks."""
import ast
import inspect
import json
from pathlib import Path
import re
import unittest

import vlfitting_explore_plot as plots


ROOT = Path(__file__).resolve().parent
MODELS = ("no_learning", "ideal_observer", "positive_evidence", "rescorla_wagner", "pearce_hall", "dual_timescale")
NOTEBOOKS = {
    "0.2.3.buildVL2.ipynb": {
        "ANIMAL": "kaki", "DATE_FROM": "aug18", "DATE_TO": "aug18",
        "SESSIONS": None, "TRIAL_FROM": None, "TRIAL_TO": None,
        "GRID_SHAPE": 41, "PRIOR_SD_DEG": 12., "N_FOLDS": 5,
        "LATENCY_SPREAD_MS": 25., "MIN_BOUT_AGE_SEC": .1,
        "BLOCK_CYCLES": 2, "JOINT_LIKELIHOOD": "discrete",
    },
    "0.2.4.testFitVL2.ipynb": {
        "ANIMAL": "lychee", "DATE_FROM": "jul15", "DATE_TO": "sep26",
        "SESSIONS": None, "TRIAL_FROM": None, "TRIAL_TO": None,
        "GRID_SHAPE": 41, "PRIOR_SD_DEG": 12., "N_FOLDS": 5,
        "LATENCY_SPREAD_MS": 25., "MIN_BOUT_AGE_SEC": .1,
        "BLOCK_CYCLES": 4, "CV_UNIT": "session", "JOINT_LIKELIHOOD": "discrete",
    },
}


def cells(name):
    notebook = json.loads((ROOT/name).read_text(encoding="utf-8"))
    return ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]


def trees(name):
    return [ast.parse(source) for source in cells(name)]


def literal_assignments(name):
    result = {}
    for tree in trees(name):
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            try:
                value = ast.literal_eval(node.value)
            except (TypeError, ValueError):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    result[target.id] = value
    return result


def calls(name, module, function=None):
    return [node for tree in trees(name) for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name) and node.func.value.id == module
            and (function is None or node.func.attr == function)]


def signature_from_source(path, name):
    """Read a Python signature without importing any fitting/JAX dependencies."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name)
    positional = function.args.posonlyargs+function.args.args
    defaults_start = len(positional)-len(function.args.defaults)
    parameters = [inspect.Parameter(argument.arg, inspect.Parameter.POSITIONAL_OR_KEYWORD,
        default=inspect.Parameter.empty if index < defaults_start else None)
        for index, argument in enumerate(positional)]
    if function.args.vararg:
        parameters.append(inspect.Parameter(function.args.vararg.arg, inspect.Parameter.VAR_POSITIONAL))
    parameters += [inspect.Parameter(argument.arg, inspect.Parameter.KEYWORD_ONLY,
        default=inspect.Parameter.empty if default is None else None)
        for argument, default in zip(function.args.kwonlyargs, function.args.kw_defaults)]
    if function.args.kwarg:
        parameters.append(inspect.Parameter(function.args.kwarg.arg, inspect.Parameter.VAR_KEYWORD))
    return inspect.Signature(parameters)


class ExploreNotebookTests(unittest.TestCase):
    def test_all_code_cells_compile(self):
        for name in NOTEBOOKS:
            for index, source in enumerate(cells(name)):
                with self.subTest(name=name, cell=index):
                    compile(source, f"{name}:cell{index}", "exec")

    def test_current_six_families_and_preserved_analysis_selections(self):
        for name, expected in NOTEBOOKS.items():
            settings = literal_assignments(name)
            with self.subTest(name=name):
                actual_models = settings.get("JOINT_MODELS", settings.get("MODELS_TO_FIT"))
                self.assertEqual(actual_models, MODELS)
                for key, value in expected.items():
                    self.assertEqual(settings[key], value, key)
                self.assertEqual(settings["MODEL_TYPE"], "sm3")
                self.assertEqual(settings["DATASET"], "exp1")
                self.assertEqual(settings["PREDICTOR_STATE_ESTIMATE"], "filtered")
                self.assertEqual(settings["OUTCOME_STATE_ESTIMATE"], "smoothed")
                self.assertEqual(settings["VALUE_SCALING"], "uniform_density")
                self.assertEqual(settings["INITIAL_REWARD_RATE"], .5)
                self.assertEqual(settings["ELIGIBILITY_SEC"], .9)

    def test_single_session_cv_switches_only_at_physical_session_count(self):
        tree = next(tree for tree in trees("0.2.3.buildVL2.ipynb")
                    if any(isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CV_UNIT" for t in node.targets)
                           for node in ast.walk(tree)))
        assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "CV_UNIT" for target in node.targets))
        expression = compile(ast.Expression(assignment.value), "cv_unit", "eval")
        self.assertEqual(eval(expression, {"value_sessions": {"sessions": [None]}}), "trial")
        self.assertEqual(eval(expression, {"value_sessions": {"sessions": [None, None]}}), "session")

    def test_new_fit_and_loader_keywords_match_their_sources(self):
        fit_signature = signature_from_source(ROOT/"vlfitting_explore.py", "fit_models")
        loader_signature = signature_from_source(ROOT/"vlfitting_data.py", "load_value_sessions")
        for name in NOTEBOOKS:
            fits = calls(name, "vl_fit", "fit_models")
            self.assertEqual(len(fits), 1)
            for call, signature in ((fits[0], fit_signature), (calls(name, "vl_data", "load_sessions")[0], loader_signature)):
                signature.bind(*[None]*len(call.args), **{keyword.arg: None for keyword in call.keywords})
            self.assertEqual({keyword.arg for keyword in fits[0].keywords} & {"prior_sd_deg", "threshold_sd_points"},
                             {"prior_sd_deg", "threshold_sd_points"})

    def test_no_legacy_model_or_optimizer_knobs_remain_in_code(self):
        legacy = re.compile(r"kalman|reward_rate_model|rate_center|rate_grid|rw_alpha|rw_positive|rw_negative|cost_bounds|gamma_bounds|initial_reward_probability|fit_across_session_joint_value_models|build_initial_value_models", re.I)
        for name in NOTEBOOKS:
            for tree in trees(name):
                for node in ast.walk(tree):
                    if isinstance(node, ast.Name):
                        self.assertIsNone(legacy.search(node.id), (name, node.id))
                    if isinstance(node, ast.Attribute):
                        self.assertIsNone(legacy.search(node.attr), (name, node.attr))
                    if isinstance(node, ast.Constant) and isinstance(node.value, str):
                        self.assertNotIn(node.value, ("rescorla_wagner_model_free", "positive_event_kalman",
                                                     "positive_event_kalman_model_free", "reward_rate_single_center", "reward_rate_model_free"))

    def test_plot_keywords_are_current_and_figures_display_once(self):
        expected = {"plot_fit", "plot_parameters", "plot_calibration", "plot_bout_hazard", "plot_reward_closer",
                    "plot_value_direction", "plot_value_gaze", "plot_trial_count_r2"}
        for name in NOTEBOOKS:
            plot_calls = calls(name, "vl_plot")
            self.assertTrue(expected.issubset({call.func.attr for call in plot_calls}))
            for call in plot_calls:
                inspect.signature(getattr(plots, call.func.attr)).bind(
                    *[None]*len(call.args), **{keyword.arg: None for keyword in call.keywords})
            figures = [target.id for tree in trees(name) for node in ast.walk(tree) if isinstance(node, ast.Assign)
                for target in node.targets if isinstance(target, ast.Tuple) for target in target.elts
                if isinstance(target, ast.Name) and target.id.endswith("_figure")]
            for figure in figures:
                displayed = [node for tree in trees(name) for node in ast.walk(tree) if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name) and node.func.id == "display"
                    and len(node.args) == 1 and isinstance(node.args[0], ast.Name) and node.args[0].id == figure]
                closed = [call for call in calls(name, "plt", "close") if call.args
                    and isinstance(call.args[0], ast.Name) and call.args[0].id == figure]
                self.assertEqual(len(displayed), 1, (name, figure))
                self.assertEqual(len(closed), 1, (name, figure))

    def test_new_shared_helpers_are_adjacent_to_the_notebooks(self):
        for module in ("vlfitting_data", "vlfitting_explore", "vlfitting_explore_plot", "vlfitting_beliefs"):
            self.assertTrue((ROOT/(module+".py")).is_file())
        for name in NOTEBOOKS:
            aliases = {alias.asname: alias.name for tree in trees(name) for node in ast.walk(tree)
                       if isinstance(node, ast.Import) for alias in node.names}
            self.assertEqual(aliases["vl_fit"], "vlfitting_explore")
            self.assertEqual(aliases["vl_plot"], "vlfitting_explore_plot")
            self.assertEqual(aliases["vl_beliefs"], "vlfitting_beliefs")

    def test_both_widget_factories_use_shared_current_beliefs_and_display_once(self):
        labels_tree = ast.parse((ROOT/"vlfitting_beliefs.py").read_text(encoding="utf-8"))
        labels = next(ast.literal_eval(node.value) for node in labels_tree.body
            if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "LABELS" for target in node.targets))
        for name in NOTEBOOKS:
            builders = calls(name, "vl_beliefs", "build_value_inspector_models")
            self.assertEqual(len(builders), 1)
            factory_names = ("make_value_trial_belief_inspector", "make_value_reward_event_inspector")
            for function in factory_names:
                factories = calls(name, "vallearn_interactive", function)
                self.assertEqual(len(factories), 1)
                self.assertIsInstance(factories[0].args[1], ast.Name)
                self.assertEqual(factories[0].args[1].id, "BELIEF_INSPECTOR_MODELS")
                defaults = [keyword.value for keyword in factories[0].keywords if keyword.arg == "default_model"]
                for default in defaults:
                    if isinstance(default, ast.Constant) and isinstance(default.value, str):
                        self.assertIn(default.value, labels.values(), (name, function, default.value))
            for widget in ("BELIEF_TRIAL_INSPECTOR", "REWARD_UPDATE_INSPECTOR"):
                for tree in trees(name):
                    for node in ast.walk(tree):
                        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "display":
                            self.assertFalse(any(isinstance(argument, ast.Name) and argument.id == widget for argument in node.args))
                    self.assertFalse(any(isinstance(node, ast.Expr) and isinstance(node.value, ast.Name)
                                         and node.value.id == widget for node in tree.body))


if __name__ == "__main__":
    unittest.main()
