"""Session-scope, calibration and sparse-support report checks; no PDF writes."""
import copy
import json
from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

import build_human_qc_report as report


def fixture():
    selected = pd.DataFrame(dict(trialIndex=[4,5], background=[1,1], visibility=[.5,1.],
        targetNum=[2,2], coherence=[.75,.75], jointBlock=[1,2], nEyeSamples=[100,100],
        validFraction=[.5,.5], samplingHz=[333,333], recordedRefreshIntervalSec=[1/144]*2,
        medianFlipIntervalSec=[1/143]*2, frameTimingPassed=[1,1], missedRefreshes=[0,0],
        analogMin=[0,0], analogMax=[4,4], pointsEarned=[10,20],
        rewardCenterXpx=[200,400], rewardCenterYpx=[300,300],
        medianNearestTargetDistanceDeg=[3,4], runPhase=['main','main']))
    trials = pd.concat([pd.DataFrame([dict(trialIndex=1,runPhase='instructionPractice')]), selected], ignore_index=True)
    groups = pd.DataFrame(dict(groupIndex=[1,2],background=[1,1],visibility=[.5,1.],nTrialsRequested=[1,1]))
    matrix = {('closest_2hz',g):pd.DataFrame([[.1,.2,.3]],index=[g+3]) for g in [1,2]}
    means = {('closest_2hz',g):(np.array([0.,.5,1.5]),np.array([.1,.2,.3])) for g in [1,2]}
    epochs = [dict(epochId=i,calibrationFile=f'calibration_{i}.mat',nMainTrials=1,
        firstOriginalTrialIndex=i+3,lastOriginalTrialIndex=i+3,validationPresentations=8,
        medianRightRadialErrorDeg=.1*i,medianLeftRadialErrorDeg=.2*i,
        maxRightRadialErrorDeg=.3*i,maxLeftRadialErrorDeg=.4*i) for i in [1,2]]
    qc = dict(geometry=dict(screenRect=[0,0,1600,900],monitorWidthCm=51.5,viewingDistanceCm=98),
        native=dict(weightedFiniteFractionMain=.5),savedRefreshRateHz=144,targetStepHz=17,
        rawSourceSha256='session-A',calibrationEpochs=epochs,validationScope='final embedded calibration only',
        ccgLagStepSec=.1,baseCCGOptions=dict(ccgWindowSec=[-.5,1.5]),separatePracticeFiles=0)
    args = SimpleNamespace(subject='arbitrary_subject',session_label='2025-01-02 10:11',analysis_date='2026-11-24',bootstrap=1000,seed=1)
    return qc,trials,selected,pd.DataFrame(),groups,means,matrix,args


class SessionReportTests(unittest.TestCase):
    def test_dynamic_session_geometry_and_epoch_scope(self):
        content,metrics,peaks,_ = report.build_report_content(*fixture())
        text=json.dumps(content)
        self.assertIn('51.50 cm monitor width',text)
        self.assertIn('98.00 cm viewing distance',text)
        self.assertIn('144.00 Hz',text)
        self.assertIn('333.00 Hz',text)
        self.assertIn('final embedded calibration only',text)
        self.assertIn('calibration_1.mat',text)
        self.assertIn('calibration_2.mat',text)
        self.assertIn('instructionPractice',text)
        self.assertNotIn('t002',text)
        self.assertNotIn('one pretrial',text)
        self.assertNotIn('smaller at higher visibility',text)
        self.assertEqual(metrics['main_trials'],2)
        self.assertTrue(peaks.peakAtLagBoundary.all())

    def test_missing_calibration_and_reference_are_not_fabricated(self):
        values=list(fixture());values[0]=copy.deepcopy(values[0]);values[0]['calibrationEpochs']=[]
        content,_,_,_=report.build_report_content(*values)
        text=json.dumps(content)
        self.assertIn('No matched epoch-validation table was supplied',text)
        self.assertIn('not available',text)
        self.assertNotIn('at -10',text)

    def test_timing_source_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError,'different session'):
            report.build_report_content(*fixture(),timing=dict(provenance=dict(rawSha256='session-B')))

    def test_sparse_trial_bootstrap_has_no_single_trial_interval(self):
        selected=pd.DataFrame(dict(trialIndex=[4,5],background=[1,1],visibility=[.5,.5]))
        groups=pd.DataFrame([dict(groupIndex=1,background=1,visibility=.5,nTrialsRequested=2)])
        rows=[]
        for id,values in [(4,[.1,.2,np.nan]),(5,[.3,np.nan,np.nan])]:
            for lag,value in zip([0,.5,1.5],values):rows.append(dict(variant='closest_2hz',groupIndex=1,trialIndex=id,lagSec=lag,ccg2D=value))
        ct=pd.DataFrame(rows)
        curves=pd.DataFrame(dict(variant=['closest_2hz']*3,groupIndex=[1]*3,lagSec=[0,.5,1.5],ccg2D=[.2,.2,np.nan]))
        result,_,_,_,_=report.bootstrap_curves(ct,curves,groups,selected,1000,1)
        data=result[result.variant=='closest_2hz']
        self.assertTrue(np.isfinite(data.lower95.iloc[0]))
        self.assertTrue(data.lower95.iloc[1:].isna().all())
        self.assertTrue(np.isnan(data['mean'].iloc[2]))

    def test_numeric_boolean_flags(self):
        self.assertEqual(report.boolean(pd.Series([1.,0.])).tolist(),[True,False])
        with self.assertRaises(ValueError):report.boolean(pd.Series([np.nan]))

    def test_generation_and_manifest_are_complete_and_match_bytes(self):
        with tempfile.TemporaryDirectory(prefix='cops-report-provenance-') as directory:
            base=Path(directory);root=base/'qc';root.mkdir()
            source=root/'session_qc.json';source.write_text('{"original": true}\n',encoding='utf-8')
            derived=root/'derived.csv';derived.write_text('value\n1\n',encoding='utf-8')
            timing=base/'timing_summary.json';timing.write_text('{"timing": true}\n',encoding='utf-8')
            original_hash=report.file_sha256(source)
            args=SimpleNamespace(subject='session_subject',session_label='session_label',analysis_date='2026-11-24',
                bootstrap=1000,seed=123,pdf_python=None,skip_pdf=True)
            generation=report.write_artifact_provenance(root,args,[source],timing,None,
                [dict(trial_mean_matches_plotCCG2=True)])
            self.assertEqual(generation['cli']['subject'],'session_subject')
            self.assertEqual(generation['cli']['seed'],123)
            self.assertEqual(len(generation['code_sha256']),2)
            self.assertEqual({x['role'] for x in generation['inputs']},{'qc_input','timing_input'})
            self.assertEqual(report.file_sha256(source),original_hash)
            manifest=json.loads((root/'report_manifest.json').read_text())
            self.assertEqual(manifest['schema'],'cops-human-report-artifacts-v1')
            self.assertEqual({entry['name'] for entry in manifest['files']},
                {'session_qc.json','derived.csv','generation_provenance.json'})
            for entry in manifest['files']:
                path=root/entry['name']
                self.assertEqual(entry['bytes'],path.stat().st_size)
                self.assertEqual(entry['sha256'],report.file_sha256(path))


if __name__=='__main__':unittest.main()
