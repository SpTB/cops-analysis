"""Tiny prepare/adopt/array integration; no MATLAB, GPU, SSH or Slurm."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

NOTEBOOKS = Path(__file__).resolve().parents[2]
if str(NOTEBOOKS) not in sys.path:
    sys.path.insert(0, str(NOTEBOOKS))


def fixture(*, missing_history=False):
    """Two physical files per animal, with complete chronological history."""
    calls = {"load": 0, "prepare": 0, "ideal": 0}
    jobs = []
    for index, animal in enumerate(("kaki", "kaki", "lychee", "lychee")):
        sid = f"rewSwitches_{animal}_2026.10.0{index+1}_s01"
        epoch = 1_790_000_000. + index * 100.
        steps = pd.DataFrame(dict(trial=[1, 1, 2, 2], step=[0, 1, 0, 1],
            step_onset_abs=epoch + np.arange(4)*.03125,
            step_offset_abs=epoch + (np.arange(4)+1)*.03125,
            target_num=[1, 1, 2, 2], gaze_x_px=[1., 2., 3., 4.],
            gaze_y_px=[2., 3., 4., 5.]))
        ex = SimpleNamespace(setup=SimpleNamespace(screenRect=np.array([0., 0., 60., 60.])),
            exp=SimpleNamespace(CoPs=SimpleNamespace(ctl=SimpleNamespace(
                reward_type="mult", independent_accumulation=0))))
        session = dict(session_id=sid, animal=animal, dataset="rewSwitches",
            date=f"2026.10.0{index+1}", session=1, steps=steps, ex=ex,
            events=pd.DataFrame(dict(trial=[1, 2], step=[0, 0],
                reward_time_abs=[epoch+.015625, epoch+.078125])),
            trials=pd.DataFrame(dict(trial=[1, 2])), parameters={"px_per_degree": 3.})

        def load(session=session):
            calls["load"] += 1
            return deepcopy(session)

        jobs.append(dict(session_id=sid,
            source_identity=dict(raw_file=sid, native_cache="v1", sm3="v1"), load=load))

    def prepare(dataset, **options):
        calls["prepare"] += 1
        assert options["missing_history_policy"] == "pause"
        assert len(dataset["sessions"]) == 1
        session = dataset["sessions"][0]
        steps, sid = session["steps"], session["session_id"]
        epoch = float(steps.step_onset_abs.iloc[0])
        history = dict(n_steps=4, reward_map_rect_px=np.array([0., 0., 60., 60.]),
            px_per_degree=3., refractory_period=.25,
            onset=steps.step_onset_abs.to_numpy(), offset=steps.step_offset_abs.to_numpy(),
            event_times=np.array([[epoch+.015625], [0.], [epoch+.078125], [0.]]),
            event_count=np.array([1, 0, 1, 0]), initial_shape=np.full(9, .5),
            axis=np.array([-6., 0., 6.]), order=np.arange(4), inverse_order=np.arange(4),
            factor_x=np.full((4, 2, 3), 1/3), factor_y=np.full((4, 2, 3), 1/3),
            sensory_means_deg=np.zeros((4, 2, 2)), sensory_sd_deg=np.ones((4, 2)),
            probabilities=np.tile([.6, .3], (4, 1)),
            learning_interval_observed=np.ones(4, bool),
            sensory_provenance={"representation": "sm3_undelayed"})
        frame = pd.DataFrame(dict(session_id=[sid, sid], animal=[session["animal"]]*2,
            dataset=["rewSwitches"]*2, trial=[2, 2], step=[0, 1],
            _source_row=[2, 3], duration_sec=[.03125, .03125]))
        operator = dict(destination_rows=np.arange(4), source_rows=np.arange(4),
            weights=np.ones(4), n_rows=4)
        return dict(frame=frame, histories=[history], operators=[(operator, np.array([2, 3]))],
            session_ranges=[(0, 2)], engine="numpy", seconds=.01,
            history_coverage=pd.DataFrame([dict(session_id=sid,
                missing_history_trials=[1] if missing_history else [],
                unscored_tail_missing_history_trials=[],
                reward_events_without_trial_evidence=int(missing_history))]))

    def folds(current, n_folds, cv_unit, seed):
        names = np.random.default_rng(seed).permutation(pd.unique(current.session_id))
        return [(number, ~current.session_id.eq(sid).to_numpy(),
                 current.session_id.eq(sid).to_numpy(), [sid])
                for number, sid in enumerate(names, 1)], cv_unit

    def ideal(session, history, **kwargs):
        calls["ideal"] += 1
        return {"values": np.column_stack((np.arange(4), np.arange(4)+.5))}

    core = SimpleNamespace(__file__=__file__, prepare_dataset=prepare,
        replay_aligned=lambda prepared, *_args, **_kwargs: np.ones((len(prepared["frame"]), 2)),
        make_folds=folds, _alignment_values=lambda values, _op, rows: values[rows])
    beliefs = SimpleNamespace(__file__=__file__, prepare_ideal_reference=ideal)
    fake_rewlearn = SimpleNamespace(__file__=__file__,
        _reward_map_rect=lambda ex: np.asarray(ex.setup.screenRect, float))
    return jobs, core, beliefs, fake_rewlearn, calls


class WorkflowIntegration(unittest.TestCase):
    def test_strict_history_gate_includes_omission_only_middle_trial(self):
        from vl2_batch.preparation import _gate
        coverage = dict(session_id="missing_omissions", missing_history_trials=[2],
            reward_events_without_trial_evidence=0,
            fully_uncovered_trial_nonrefractory_exposure_sec=19.)
        with self.assertRaisesRegex(ValueError, "19.000s"):
            _gate(coverage, "error")
        _gate(coverage, "pause")

    def test_strict_gap_fails_before_ideal_replay_and_pause_is_consistent(self):
        from vl2_batch import preparation
        from vl2_batch.runtime import vl2_inputs as inputs
        jobs, core, beliefs, fake_rewlearn, calls = fixture(missing_history=True)
        seen_ideal_events = []
        old_ideal = beliefs.prepare_ideal_reference
        def ideal(session, history, **kwargs):
            seen_ideal_events.append(session["events"].trial.tolist())
            self.assertTrue(session["steps"].loc[session["steps"].trial.eq(1), "gaze_x_px"].isna().all())
            return old_ideal(session, history, **kwargs)
        beliefs.prepare_ideal_reference = ideal
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(sys.modules, {"rewlearn": fake_rewlearn}):
            root = Path(directory)
            options = dict(engine="numpy", jax_precision="float64", missing_history_policy="error")
            with self.assertRaises(ValueError):
                preparation.prepare_bundle(jobs, root/"strict", root/"cache", core=core,
                    beliefs=beliefs, prepare_options=options, n_folds=2,
                    source_hashes={"fixture.py": "0"*64},
                    progress=lambda *_args, **_kwargs: None)
            self.assertEqual(calls["ideal"], 0)
            options["missing_history_policy"] = "pause"
            preparation.prepare_bundle(jobs, root/"paused", root/"cache", core=core,
                beliefs=beliefs, prepare_options=options, n_folds=2,
                source_hashes={"fixture.py": "0"*64},
                progress=lambda *_args, **_kwargs: None)
            self.assertEqual(seen_ideal_events, [[2]]*4)
            # The first raw/prepared stage survives strict rejection and is reused.
            self.assertEqual(calls, {"load": 4, "prepare": 4, "ideal": 4})
            restored = inputs.load_bundle(root/"paused", engine="numpy", load_sessions=True)
            for history, session in zip(restored["prepared"]["histories"], restored["sessions"]):
                # Censor updates, not the physical releases needed for refractory timing.
                self.assertEqual(history["event_count"].tolist(), [1, 0, 1, 0])
                self.assertFalse(history["learning_interval_observed"][:2].any())
                self.assertEqual(session["events"].trial.tolist(), [2])
                self.assertEqual(session["recorded_events"].trial.tolist(), [1, 2])

    def test_project_defaults_are_strict_and_resource_waivers_are_project_local(self):
        from vl2_batch.config import initial_config, load_config
        from vl2_batch.common import atomic_json
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            standard = initial_config(base=root)
            waived = initial_config(base=root, missing_history_policy="pause", direct=True)
            standard_again = initial_config(base=root)
            self.assertEqual(standard, standard_again)
            self.assertEqual(standard["study"]["missing_history_policy"], "error")
            self.assertTrue(standard["resources"]["run_preflight"])
            self.assertTrue(standard["resources"]["require_preflight_approval"])
            self.assertEqual(waived["study"]["missing_history_policy"], "pause")
            self.assertIn("history_policy_authorization", waived["study"])
            self.assertFalse(waived["resources"]["run_preflight"])
            self.assertFalse(waived["resources"]["require_preflight_approval"])
            before = standard["resources"]["fit"]["memory_gib"]
            standard["resources"]["fit"]["cpus"] = 16
            atomic_json(root/"project.json", standard)
            loaded = load_config(root/"project.json")
            # Host-RAM requests never silently scale with CPU allocation.
            self.assertEqual(loaded["resources"]["fit"]["memory_gib"], before)
            self.assertEqual(loaded["resources"]["fit"]["cpus"], 16)

    def test_prepare_reuse_adopt_and_array_plan_preserve_observations(self):
        from vl2_batch import preparation
        from vl2_batch.runtime import vl2_inputs as inputs
        from vl2_batch.runtime import vl2_cluster as cluster
        jobs, core, beliefs, fake_rewlearn, calls = fixture()
        options = dict(engine="numpy", jax_precision="float64", missing_history_policy="error")
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(sys.modules, {"rewlearn": fake_rewlearn}):
            root = Path(directory)
            original = root/"original"
            preparation.prepare_bundle(jobs, original, root/"cache", core=core,
                beliefs=beliefs, prepare_options=options, n_folds=2, seed=2026,
                source_hashes={"fixture.py": "0"*64},
                progress=lambda *_args, **_kwargs: None)
            self.assertEqual(calls, {"load": 4, "prepare": 4, "ideal": 4})
            preparation.prepare_bundle(jobs, root/"repeat", root/"cache", core=core,
                beliefs=beliefs, prepare_options=options, n_folds=2, seed=2026,
                source_hashes={"fixture.py": "0"*64},
                progress=lambda *_args, **_kwargs: None)
            self.assertEqual(calls, {"load": 4, "prepare": 4, "ideal": 4})
            before = inputs.read_manifest(original)
            adopted = root/"adopted"
            preparation.adopt_bundle(original, adopted, n_folds=2, seed=2027,
                progress=lambda *_args, **_kwargs: None)
            self.assertEqual(calls, {"load": 4, "prepare": 4, "ideal": 4})
            restored = inputs.load_bundle(adopted, engine="numpy", load_sessions=True)
            np.testing.assert_array_equal(restored["prepared"]["frame"].global_row_id, np.arange(8))
            for history in restored["prepared"]["histories"]:
                self.assertEqual(history["onset"].dtype, np.dtype("float64"))
                np.testing.assert_array_equal(history["offset"]-history["onset"], np.full(4, .03125))
            for fold in restored["folds"]:
                frame = restored["prepared"]["frame"]
                self.assertEqual(set(frame.loc[fold["train"] | fold["test"], "animal"]), {fold["animal"]})
                self.assertFalse(np.any(fold["train"] & fold["test"]))
            self.assertEqual(inputs.read_manifest(adopted)["config"]["seed"], 2027)
            self.assertEqual([row["source_sha256"] for row in before["sessions"]],
                [row["source_sha256"] for row in inputs.read_manifest(adopted)["sessions"]])

            study = dict(models=["no_learning", "rescorla_wagner", "surprise_gated_rw"],
                n_folds=2, cv_unit="session", fit_by_animal=True, seed=2027,
                n_starts=3, engine="numpy", jax_precision="float64", sg_persistence_sec=10.,
                missing_history_policy="error")
            profile = dict(partition="norm", cpus=2, memory_gib=4,
                scratch_gib=20, walltime="01:00:00")
            gpu = dict(partition="gpu", cpus=8, memory_gib=8, scratch_gib=20,
                walltime="02:00:00", gpu_type="a100", gpus=1)
            resources = dict(gpu_concurrency=2, run_preflight=False,
                require_preflight_approval=False, submission_mode="arrays",
                submission_interval_seconds=0,
                prepare=profile, fixed=profile, fit=gpu, score=gpu, report=profile)
            cluster.atomic_json(root/"study.json", study)
            cluster.atomic_json(root/"resources.json", resources)
            plan = cluster.plan(adopted, root/"study.json", root/"runs", root/"resources.json")
            self.assertEqual(plan["physical_sessions"], 4)
            self.assertEqual(plan["total_jobs"], 38)
            with patch.object(cluster, "_queue_snapshot", return_value=[]), \
                    patch.object(cluster, "_sbatch", side_effect=[str(i) for i in range(100, 110)]):
                submitted = cluster.submit(plan["run"], phase="remaining")
            self.assertEqual(submitted["submitted_tasks"], 38)
            self.assertEqual(submitted["submitted_arrays"], 5)
            self.assertEqual(len(submitted["commands"]), 5)
            submitted_tasks = cluster.read_json(Path(plan["run"])/"submissions.json")
            self.assertEqual(len({row["task_id"] for row in submitted_tasks}), 38)
            # Common measured role requests are not multiplied with CPU count.
            fit_command = next(command for command in submitted["commands"]
                               if any(arg.startswith("--job-name=vl2-fit-") for arg in command))
            self.assertIn("--mem=8g", fit_command)
            self.assertIn("--cpus-per-task=8", fit_command)
            self.assertNotIn("--exclusive", fit_command)
            # A second launch while the arrays are live must not duplicate any
            # element (expanded IDs, rather than the parent's state, are used).
            queue = [(row["job_id"], "") for row in submitted_tasks]
            with patch.object(cluster, "_queue_snapshot", return_value=queue), \
                    patch.object(cluster, "_sbatch") as sbatch:
                resumed = cluster.submit(plan["run"], phase="remaining")
            self.assertEqual(resumed["submitted_tasks"], 0)
            self.assertEqual(resumed["skipped_active"], 38)
            sbatch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
