"""Discovery, immutable-cache and independent pooled-input regression tests."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.io import savemat

import report_pipeline as pipeline


def session(clock=(15,32,22),n=4):
    trials=[]
    for i in range(n):
        trials.append(dict(ID=[2026,11,23,clock[0],clock[1]+1,i],runPhase="main",trialCompleted=1,
            trialScored=1,target_num=2,background_noise_lvl=1,target_visibility=.6,
            gaze=np.array([[i,np.nan],[2,3]]),eyeCal=dict(native=dict(savedAtPTB=1.))))
    return dict(Trials=trials,Header=dict(fileID=[2026,11,23,*clock]),
        setup=dict(screenRect=[0,0,1920,1080],monitorWidth=54,viewingDistance=65),
        exp=dict(CoPs=dict(timing=dict(waitHz=30))),stim=dict(seq=np.arange(n)))


def report_plan(root):
    root=Path(root);primary=root/"primary";mirror=root/"mirror";fingerprint="a"*64
    version=fingerprint[:20]
    return dict(participant="t017",session_date="2026-11-23",report_fingerprint=fingerprint,report_version=version,
        report_version_dir=str(primary/"t017"/version),stable_pdf=str(primary/"t017_report.pdf"),
        mirror_dir=str(mirror),mirror_version_dir=str(mirror/"t017"/version),mirror_pdf=str(mirror/"t017_report.pdf"),
        notebook_published_path=str(primary/"generate_report.ipynb"),mirror_notebook=str(mirror/"generate_report.ipynb"),
        notebook_source_sha256=pipeline.sha256(pipeline.ROOT/"human/generate_report.ipynb"),
        steps=[dict(stage="fit",action="reuse",directory="fixture-fit")],sessions=[],
        sm3=dict(fit_dir="fixture-fit",input_file="fixture-input"))


def rendered_fixture(root):
    plan=report_plan(root);version=Path(plan["report_version_dir"]);version.mkdir(parents=True)
    (version/"generate_report.ipynb").write_bytes((pipeline.ROOT/"human/generate_report.ipynb").read_bytes())
    (version/"pipeline_plan.json").write_bytes(pipeline._json(plan))
    generated=version/"t017_report.pdf";generated.write_bytes(b"unit-test artifact bytes, no PDF rendering")
    (version/"pipeline_provenance.json").write_bytes(pipeline._json(dict(report_sha256=pipeline.sha256(generated),
        plan_sha256=pipeline.sha256(version/"pipeline_plan.json"))))
    pipeline._finalize_report_manifest(version)
    return plan


class PipelineTests(unittest.TestCase):
    def test_new_report_snapshot_mirror_and_repeat_reuses_without_timestamp_changes(self):
        with TemporaryDirectory() as d:
            plan=report_plan(d);version=Path(plan["report_version_dir"])
            def builder(command,log):
                (version/"t017_report.pdf").write_bytes(b"fixture binary; no document authoring")
                log.write_text("finished fixture builder\n")
            with patch.object(pipeline,"_execute") as execute,patch.object(pipeline,"validate_fit_convergence",return_value={}), \
                    patch.object(pipeline,"validate_pooled_inputs",return_value={}),patch.object(pipeline,"_pdf_python",return_value="fixture-python"), \
                    patch.object(pipeline,"_run",side_effect=builder) as run:
                result=pipeline._generate_single(plan,None,None,None)
                self.assertEqual(result,Path(plan["stable_pdf"]))
                self.assertEqual(run.call_count,1)
                self.assertEqual(execute.call_count,1)
                for name in ("stable_pdf","mirror_pdf","notebook_published_path","mirror_notebook"):
                    self.assertTrue(Path(plan[name]).is_file())
                self.assertEqual(pipeline.sha256(Path(plan["mirror_version_dir"])/"report_manifest.json"),
                    pipeline.sha256(version/"report_manifest.json"))
                before={str(p):p.stat().st_mtime_ns for p in Path(d).rglob("*") if p.is_file()}
                pipeline._generate_single(plan,None,None,None)
                self.assertEqual(run.call_count,1);self.assertEqual(execute.call_count,1)
                after={str(p):p.stat().st_mtime_ns for p in Path(d).rglob("*") if p.is_file()}
                self.assertEqual(before,after)
                manifest=json.loads((version/"report_manifest.json").read_text())
                self.assertIn("generate_report.ipynb",[item["path"] for item in manifest["files"]])

    def test_tampered_existing_render_or_mirror_fails_without_overwriting(self):
        with TemporaryDirectory() as d:
            plan=rendered_fixture(d)
            pipeline._generate_single(plan,None,None,None)
            mirror_pdf=Path(plan["mirror_version_dir"])/"t017_report.pdf"
            mirror_pdf.write_bytes(b"tampered mirror")
            with self.assertRaisesRegex(RuntimeError,"invalid.*preserved"):
                pipeline._generate_single(plan,None,None,None)
            self.assertEqual(mirror_pdf.read_bytes(),b"tampered mirror")
            original=Path(plan["report_version_dir"])/"t017_report.pdf"
            original.write_bytes(b"tampered source")
            with self.assertRaisesRegex(RuntimeError,"invalid.*preserved"):
                pipeline._generate_single(plan,None,None,None)
            self.assertEqual(original.read_bytes(),b"tampered source")

    def test_verified_mirror_restores_new_primary_without_recompute_or_render(self):
        with TemporaryDirectory() as d:
            plan=rendered_fixture(d);pipeline._generate_single(plan,None,None,None)
            restored=deepcopy(plan);primary=Path(d)/"restored-primary"
            restored["report_version_dir"]=str(primary/"t017"/plan["report_version"])
            restored["stable_pdf"]=str(primary/"t017_report.pdf")
            restored["notebook_published_path"]=str(primary/"generate_report.ipynb")
            with patch.object(pipeline,"_execute",side_effect=AssertionError("must not recompute")), \
                    patch.object(pipeline,"_run",side_effect=AssertionError("must not rerender")):
                result=pipeline._generate_single(restored,None,None,None)
            self.assertEqual(pipeline.sha256(result),pipeline.sha256(plan["stable_pdf"]))
            self.assertEqual(pipeline.sha256(primary/"generate_report.ipynb"),plan["notebook_source_sha256"])

    def test_unlisted_existing_version_artifact_is_not_silently_overwritten(self):
        with TemporaryDirectory() as d:
            plan=rendered_fixture(d);version=Path(plan["report_version_dir"])
            (version/"extra.txt").write_text("unlisted")
            with self.assertRaisesRegex(RuntimeError,"cover every"):
                pipeline._generate_single(plan,None,None,None)
            self.assertEqual((version/"extra.txt").read_text(),"unlisted")

    def test_mirror_configuration_does_not_change_render_identity_and_false_disables(self):
        with TemporaryDirectory() as d:
            root=Path(d);folder=root/"data/human/t017";folder.mkdir(parents=True)
            savemat(folder/"t17_15.32.task.mat",dict(ex=session(n=3)))
            first=pipeline.prepare_plan("t017",root,mirror_dir=root/"mirror-one")
            with patch.dict("os.environ",{"COPS_REPORT_MIRROR_DIR":str(root/"mirror-two")}):
                second=pipeline.prepare_plan("t017",root,mirror_dir=False)
            self.assertEqual(first["report_fingerprint"],second["report_fingerprint"])
            self.assertEqual(Path(first["mirror_pdf"]).name,Path(first["stable_pdf"]).name)
            self.assertIsNone(second["mirror_dir"]);self.assertIsNone(second["mirror_pdf"])
            self.assertFalse((root/"mirror-one").exists())

    def test_notebook_import_from_results_folder_uses_analysis_override(self):
        notebook=json.loads((pipeline.ROOT/"human/generate_report.ipynb").read_text())
        first=next(cell for cell in notebook["cells"] if cell["cell_type"]=="code")
        with TemporaryDirectory() as d,patch.dict("os.environ",{"COPS_ANALYSIS_ROOT":str(pipeline.ROOT)}),patch.object(Path,"cwd",return_value=Path(d)):
            namespace={};exec("".join(first["source"]),namespace)
            self.assertEqual(namespace["repo"],pipeline.ROOT)
    def test_output_folder_aliases_find_existing_cache_roots(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            for name in ("t01","T001","t002","reports","not a participant"):
                (root/"output/human"/name).mkdir(parents=True)
            found=pipeline._participant_output_roots(root,"t001")
            self.assertEqual({p.name for p in found},{"t01","T001"})

    def test_convergence_requires_early_stop_inner_success_and_complete_history(self):
        with TemporaryDirectory() as d:
            folder=Path(d)
            (folder/"fit_config.json").write_text(json.dumps(dict(n_folds=2,block_cycles=10,block_tol=1e-6)))
            (folder/"fit_diagnostics.json").write_text(json.dumps(dict(all_inner_optimizers_successful=True)))
            history=[dict(fold=fold,cycle=cycle,nll_per_obs=value) for fold in (1,2) for cycle,value in ((1,4.),(2,3.999999))]
            (folder/"optimization_history.json").write_text(json.dumps(history))
            parameters=pd.DataFrame(dict(fold=[1,2],optimizer_success=[True,True],reached_cycle_budget=[False,False],
                completed_cycles=[2,2],last_cycle_improvement=[4.-3.999999]*2))
            parameters.to_csv(folder/"parameters_by_fold_condition.csv",index=False,float_format="%.17g")
            self.assertTrue(pipeline.validate_fit_convergence(folder)["selected_folds_converged"])
            parameters.loc[0,"reached_cycle_budget"]=True
            parameters.to_csv(folder/"parameters_by_fold_condition.csv",index=False)
            with self.assertRaisesRegex(ValueError,"cycle budget"):
                pipeline.validate_fit_convergence(folder)
            parameters.loc[0,"reached_cycle_budget"]=False
            parameters.to_csv(folder/"parameters_by_fold_condition.csv",index=False,float_format="%.17g")
            (folder/"optimization_history.json").write_text("[]")
            with self.assertRaisesRegex(ValueError,"Missing optimization"):
                pipeline.validate_fit_convergence(folder)
            (folder/"optimization_history.json").write_text(json.dumps(history))
            (folder/"fit_diagnostics.json").write_text(json.dumps(dict(all_inner_optimizers_successful=False)))
            with self.assertRaisesRegex(ValueError,"inner-optimizer"):
                pipeline.validate_fit_convergence(folder)

    def test_alias_copy_dedup_uses_trials_not_end_metadata(self):
        with TemporaryDirectory() as d:
            root=Path(d);folder=root/"data/human/t001";folder.mkdir(parents=True)
            original=session();copy=deepcopy(original);copy["SessionEnd"]=999
            savemat(folder/"t01_15.32.task.mat",dict(ex=original))
            savemat(folder/"t01_15.32.task(1).mat",dict(ex=copy))
            savemat(folder/"t001_16.17.task.mat",dict(ex=session((16,17,10))))
            savemat(folder/"t01_15.31.EyeCal.mat",dict(ex=dict(eyeCal=dict(native=dict(savedAtPTB=1.)))))
            (folder/"dailyLog.mat").write_bytes(b"not a session")
            (folder/"practice.mat").write_bytes(b"not a main recording")
            records,excluded=pipeline.discover_sessions("t001",root)
            self.assertEqual(len(records),2)
            self.assertEqual([s["n_main_trials"] for s in records],[4,4])
            self.assertTrue(records[0]["raw_file"].endswith("t01_15.32.task.mat"))
            self.assertEqual(len(records[0]["duplicates"]),1)
            self.assertEqual(records[0]["recording_time"],"2026-11-23T15:32:22")
            self.assertEqual(records[0]["first_trial_time"],"2026-11-23T15:33:00")
            self.assertEqual(len(records[0]["calibration_files"]),1)
            self.assertEqual(records[0]["calibration_epochs"][0]["n_main_trials"],4)

    def test_different_copy_or_partial_main_stops_discovery(self):
        with TemporaryDirectory() as d:
            root=Path(d);folder=root/"data/human/t009";folder.mkdir(parents=True)
            source=session();changed=deepcopy(source);changed["Trials"][0]["gaze"][0,0]=55
            savemat(folder/"t9_15.32.task.mat",dict(ex=source))
            savemat(folder/"t9_15.32.task(1).mat",dict(ex=changed))
            with self.assertRaisesRegex(ValueError,"different trials/settings"):
                pipeline.discover_sessions("t009",root)
            (folder/"t9_15.32.task(1).mat").unlink()
            source["Trials"][0]["trialCompleted"]=0
            savemat(folder/"t9_15.32.task.mat",dict(ex=source))
            with self.assertRaisesRegex(ValueError,"Partial/unscored"):
                pipeline.discover_sessions("t009",root)

    def test_cache_hash_required_and_tamper_rejected(self):
        with TemporaryDirectory() as d:
            folder=Path(d);artifact=folder/"trials.csv";artifact.write_text("trial,n\n1,4\n")
            digest=pipeline.sha256(artifact)
            (folder/"delivery_manifest.json").write_text(json.dumps(dict(files=[dict(path="trials.csv",sha256=digest)])))
            cache=pipeline.CacheIndex([folder]);self.assertEqual(cache.verify(artifact),artifact.resolve())
            artifact.write_text("changed")
            with self.assertRaisesRegex(ValueError,"No matching"):
                pipeline.CacheIndex([folder]).verify(artifact)
            unproven=folder/"new.csv";unproven.write_text("1")
            with self.assertRaisesRegex(ValueError,"No matching"):
                cache.verify(unproven)

    def test_renderer_change_does_not_change_model_identity(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            for name in pipeline.SCIENTIFIC_FILES:
                path=root/name;path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text("BASE_DEFAULTS={}\nSM3_DEFAULTS={}\n" if name.endswith("fit_human_sm3.py") else "# scientific source\n")
            with patch.object(pipeline,"ROOT",root):
                before=pipeline._current_model()
                (root/"human/build_standard_human_report.py").write_text("# new page layout\n")
                self.assertEqual(before,pipeline._current_model())

    def test_final_manifest_includes_late_provenance_and_closed_log(self):
        with TemporaryDirectory() as d:
            root=Path(d);(root/"figures").mkdir()
            (root/"figures/data.txt").write_text("derived figure data")
            (root/"report_manifest.json").write_text(json.dumps(dict(schema="existing-schema",files=[])))
            (root/"report_build.log").write_text("renderer finished\n")
            (root/"pipeline_provenance.json").write_text("{}")
            pipeline._finalize_report_manifest(root)
            manifest=json.loads((root/"report_manifest.json").read_text())
            self.assertEqual(manifest["schema"],"existing-schema")
            self.assertEqual({item["path"] for item in manifest["files"]},
                {str(Path("figures/data.txt")),"report_build.log","pipeline_provenance.json"})
            cache=pipeline.CacheIndex([root])
            for item in manifest["files"]:
                cache.verify(root/item["path"])

    def test_novel_participant_dry_plan_no_writes_and_no_hardcoded_counts(self):
        with TemporaryDirectory() as d:
            root=Path(d);folder=root/"data/human/t017";folder.mkdir(parents=True)
            savemat(folder/"t17_15.32.task.mat",dict(ex=session(n=5)))
            output=root/"new-output";cache=root/"new-cache"
            plan=pipeline.generate_report("t017",project_root=root,output_dir=output,cache_dir=cache,dry_run=True)
            self.assertEqual(sum(s["n_main_trials"] for s in plan["sessions"]),5)
            self.assertEqual(plan["scientific_settings"]["n_folds"],3)
            self.assertEqual(next(s for s in plan["steps"] if s["stage"]=="fit")["expected_trials"],5)
            self.assertFalse(output.exists());self.assertFalse(cache.exists())

    def test_pooled_check_preserves_masks_nan_reward_and_original_rows(self):
        with TemporaryDirectory() as d:
            root=Path(d);sessions=[];parts=[]
            for n in (2,3):
                folder=root/str(n);folder.mkdir()
                arrays={key:np.arange(n*4,dtype=float).reshape(n,4) for key in ("x1","x2","gaze","mask","targetPresent","step","tRelSec")}
                arrays["gaze"][0,1]=np.nan
                arrays["canonical1SavedTargetId"]=np.arange(n)%2+1
                arrays["trialMeta"]=dict(trialIdx=np.arange(4,n+4),rewardCenterPx=np.full((n,2),n))
                savemat(folder/"session_model_inputs.mat",arrays);parts.append(arrays)
                sessions.append(dict(input_dir=str(folder)))
            pooled={key:np.concatenate([p[key] for p in parts]) for key in parts[0] if key!="trialMeta"}
            pooled["trialMeta"]=dict(trialIdx=np.arange(1,6),rewardCenterPx=np.concatenate([p["trialMeta"]["rewardCenterPx"] for p in parts]))
            path=root/"pooled.mat";savemat(path,pooled)
            self.assertEqual(pipeline.validate_pooled_inputs(sessions,path)["status"],"exact")
            pooled["trialMeta"]["rewardCenterPx"][2,0]+=1;savemat(path,pooled)
            with self.assertRaisesRegex(ValueError,"rewardCenterPx"):
                pipeline.validate_pooled_inputs(sessions,path)

    def test_mat73_struct_discovery(self):
        import h5py
        with TemporaryDirectory() as d:
            root=Path(d);folder=root/"data/human/t008";folder.mkdir(parents=True)
            with h5py.File(folder/"t8_15.32.task.mat","w") as f:
                ex=f.create_group("ex");header=ex.create_group("Header");header.create_dataset("fileID",data=np.array([[2026,11,23,15,32,22]]).T)
                trials=ex.create_group("Trials");trials.attrs["MATLAB_class"]=np.bytes_("struct")
                refs=f.create_group("#refs#")
                for name,values in dict(ID=[[2026,11,23,15,33,0],[2026,11,23,15,33,1]],runPhase=["main","main"],
                    trialCompleted=[1,1],trialScored=[1,1],target_num=[2,2],background_noise_lvl=[1,1],target_visibility=[.6,.6]).items():
                    dataset=trials.create_dataset(name,(1,2),dtype=h5py.ref_dtype)
                    for i,value in enumerate(values):
                        chars=isinstance(value,str)
                        child=refs.create_dataset(name+str(i),data=np.asarray([[ord(c) for c in value]] if chars else value))
                        if chars:child.attrs["MATLAB_class"]=np.bytes_("char")
                        dataset[0,i]=child.ref
            records,_=pipeline.discover_sessions("t008",root)
            self.assertEqual(records[0]["n_main_trials"],2)
            self.assertEqual(records[0]["recording_time"],"2026-11-23T15:32:22")

    def test_same_day_recordings_one_session_and_different_days_never_pool(self):
        with TemporaryDirectory() as d:
            root=Path(d);folder=root/"data/human/t019";folder.mkdir(parents=True)
            first=session(n=3);second=session((16,17,10),n=4);next_day=session((15,5,0),n=5)
            next_day["Header"]["fileID"][2]=24
            for trial in next_day["Trials"]:trial["ID"][2]=24
            savemat(folder/"t19_15.32.task.mat",dict(ex=first))
            savemat(folder/"t19_16.17.task.mat",dict(ex=second))
            savemat(folder/"t19_15.05.task.mat",dict(ex=next_day))
            plan=pipeline.generate_report("t019",project_root=root,dry_run=True)
            self.assertEqual((plan["n_sessions"],plan["n_recordings"]),(2,3))
            self.assertEqual(set(plan["day_reports"]),{"2026-11-23","2026-11-24"})
            for day,daily in plan["day_reports"].items():
                self.assertEqual(daily["n_sessions"],1)
                self.assertEqual({s["recording_date"] for s in daily["sessions"]},{day})
                self.assertTrue(daily["stable_pdf"].endswith(f"t019_{day}_report.pdf"))
            first_plan=plan["day_reports"]["2026-11-23"]
            self.assertEqual(first_plan["n_recordings"],2)
            fit=next(s for s in first_plan["steps"] if s["stage"]=="fit")
            self.assertEqual(fit["expected_trials"],7)
            second_plan=plan["day_reports"]["2026-11-24"]
            self.assertEqual(next(s for s in second_plan["steps"] if s["stage"]=="fit")["expected_trials"],5)
            selected=pipeline.generate_report("t019",project_root=root,session_date="2026-11-24",dry_run=True)
            self.assertEqual(selected["n_recordings"],1)
            self.assertNotIn("day_reports",selected)


if __name__=="__main__":unittest.main()
