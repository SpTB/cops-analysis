"""Every live raw-data notebook shares the Windows/WSL-aware default."""
import json
from pathlib import Path
import re
import unittest


class SharedNotebookPathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebooks = [(path, json.loads(path.read_text(encoding="utf-8")))
            for path in Path(__file__).parent.glob("*.ipynb") if ".before_" not in path.name]

    def test_active_source_configs_no_longer_default_to_y(self):
        for path, notebook in self.notebooks:
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    self.assertNotRegex("".join(cell["source"]), r"Y:[\\/]+data[\\/]+CoPs", path.name)

    def test_shared_config_cells_compile_and_import_helper(self):
        count = 0
        for path, notebook in self.notebooks:
            preceding_code = []
            for index, cell in enumerate(notebook["cells"]):
                source = "".join(cell["source"])
                if cell["cell_type"] == "code":
                    preceding_code.append(source)
                if cell["cell_type"] == "code" and "cops_data_root()" in source:
                    count += 1
                    self.assertIn("from cops_paths import data_root as cops_data_root", "\n".join(preceding_code))
                    compile(source, f"{path.name} cell {index}", "exec")
        self.assertGreaterEqual(count, 26)


if __name__ == "__main__":
    unittest.main()
