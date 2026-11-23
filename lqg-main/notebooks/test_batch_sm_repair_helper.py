"""Static safety contract; MATLAB execution requires a working user license."""
from pathlib import Path
import re
import unittest


class BatchSMRepairHelperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = Path(__file__).with_name("exportBatchSMRepairs.m").read_text(encoding="utf-8")

    def test_local_exporters_are_pinned_and_environment_restored(self):
        self.assertIn("analysisDir = fileparts(fileparts(notebookDir));", self.source)
        self.assertIn("cd(analysisDir);", self.source)
        self.assertIn("addpath(analysisDir, '-begin');", self.source)
        self.assertIn("clear exportCoPsTwoTargetLqg exportCoPsRewardLearningEx", self.source)
        self.assertIn("localPin(analysisDir, 'exportCoPsTwoTargetLqg');", self.source)
        self.assertIn("localPin(analysisDir, 'exportCoPsRewardLearningEx');", self.source)
        self.assertIn("onCleanup(@() localRestore(previousDir, previousPath))", self.source)
        self.assertNotRegex(self.source, r"(?m)^\s*savepath\b")

    def test_validation_precedes_publication_and_no_overwrite_flag_exists(self):
        validate = self.source.index("localValidate(pending, job);")
        concurrent = self.source.index("assert(~isfile(destination)")
        publish = self.source.index("movefile(pending, destination)")
        self.assertLess(validate, concurrent)
        self.assertLess(concurrent, publish)
        self.assertNotIn("movefile(pending, destination, 'f')", self.source)
        self.assertIn("localValidate(destination, job);", self.source)
        self.assertIn("localIsAbsolute(source) && localIsAbsolute(destination)", self.source)

    def test_schema_and_per_trial_block_metadata_are_checked(self):
        self.assertIn("minimumSchema = 5;", self.source)
        self.assertIn("'jointBlockIdx', 'jointBlockTrialIdx'", self.source)
        for term in ("numel(values) == nTrials", "all(isfinite(values))", "all(values >= 1)", "all(values == floor(values))"):
            self.assertIn(term, self.source)
        self.assertIn("'CoPs:InvalidCompactEx'", self.source)
        self.assertIn("'CoPs:InvalidArrays'", self.source)
        self.assertIn("'CoPs:InvalidOptions'", self.source)

    def test_does_not_fit_or_launch_external_processes(self):
        code = "\n".join(line.split("%", 1)[0] for line in self.source.splitlines())
        self.assertNotRegex(code, r"\b(?:system|unix|dos|pyenv|pyrunfile|fit_sm_batch|fit_sm3_batch)\s*\(")
        self.assertNotIn("python.exe", code)


if __name__ == "__main__":
    unittest.main()
