"""The bundled scientific engine shares the history-only evidence contract."""
from pathlib import Path
import os
import subprocess
import sys
import unittest


class RuntimeHistoryContract(unittest.TestCase):
    def test_canonical_inputs_missingness_and_cpu_replay(self):
        notebooks = Path(__file__).resolve().parents[2]
        runtime = notebooks / "vl2_batch" / "runtime"
        script = r'''
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import pandas as pd
runtime, notebooks = map(Path, sys.argv[1:])
sys.path[:0] = [str(runtime / "src"), str(notebooks)]
import vlfitting_learners as learners
import vlfitting as core
import vlfitting_history as coverage
import vlfitting_surprise as surprise
from test_vlfitting_learners import fixture
from test_vlfitting_history_only_sensory import canonical_history_fixture
assert Path(learners.__file__).resolve().parent == (runtime / "src").resolve()
with TemporaryDirectory() as directory:
    session, target, table = canonical_history_fixture(Path(directory))
    with patch.object(learners, "_saved_sensory_table", return_value=table):
        history = learners.prepare_history(session, grid_shape=5)
    np.testing.assert_array_equal(history["sensory_means_deg"][:40], target[:40]+.1)
    np.testing.assert_array_equal(history["sensory_means_deg"][40:], target[40:]+.2)
    assert history["learning_interval_observed"].all()
    assert core.audit_inputs({"sessions":[session]})["n_steps_history_only_inferred"].sum() == 40
session = fixture()
gap = np.arange(9, 16)
session["steps"].loc[gap, ["choice_p_left", "choice_p_right"]] = np.nan
history = learners.prepare_history(session, grid_shape=5, sensory_representation="provided", jax_precision="float64")
assert not history["learning_interval_observed"][gap].any()
assert history["event_count"].sum() == len(session["events"])
for family, parameters in [
    ("rescorla_wagner", {"alpha":2.}),
    ("pearce_hall", {"alpha":2., "eta":.5}),
    ("dual_timescale", {"alpha_slow":.5, "alpha_fast":8., "fast_weight":.1}),
]:
    reference, snapshots = learners.replay_values(family, parameters, history, snapshot_indices=[9, 15, 16])
    np.testing.assert_array_equal(snapshots[9], snapshots[15])
    np.testing.assert_array_equal(snapshots[9], snapshots[16])
    actual = learners.replay_values(family, parameters, history, engine="jax")
    np.testing.assert_allclose(actual, reference, rtol=1e-10, atol=1e-12)
parameters = {"gain_base":1., "gain_high":4.}
reference = surprise.replay_values(parameters, history, engine="numpy")
actual = surprise.replay_values(parameters, history, engine="jax")
np.testing.assert_allclose(actual, reference, rtol=1e-10, atol=1e-12)
session = fixture()
session["steps"].loc[session["steps"].trial.eq(1), ["choice_p_left", "choice_p_right"]] = np.nan
session["events"] = session["events"].loc[session["events"].trial.eq(2)].copy()
history = learners.prepare_history(session, grid_shape=5, sensory_representation="provided")
try:
    coverage.validate_history_coverage(session, history, pd.DataFrame({"_source_row":[79]}), (), "error")
except ValueError as error:
    assert "fully uncovered learning-history trials [1]" in str(error)
    assert "0 rewards" in str(error)
else:
    raise AssertionError("A fully unobserved zero-reward middle trial must not vanish")
print("runtime history: canonical sidecar + RW/PH/DT/SG CPU parity + zero-reward coverage passed")
'''
        environment = dict(os.environ, JAX_PLATFORMS="cpu", JAX_ENABLE_X64="true")
        result = subprocess.run([sys.executable, "-c", script, str(runtime), str(notebooks)],
            env=environment, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
