import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from standard_report_behavior import (
    add_first_acquisition, add_saccade_sensitivity, build_behavior_panels, condition_summary,
    sha256, trial_bootstrap, validate_behavior,
)


def test_bootstrap_resamples_whole_trials_including_undefined_outcomes():
    values = np.array([0., 1., np.nan])
    got = trial_bootstrap(values, 1000, 27, 3)
    rng = np.random.default_rng(np.random.SeedSequence([27, 3]))
    draws = values[rng.integers(0, 3, size=(1000, 3))]
    n = np.isfinite(draws).sum(axis=1)
    expected = np.nansum(draws, axis=1)[n > 0] / n[n > 0]
    np.testing.assert_allclose([got['lower95'], got['upper95']], np.percentile(expected, [2.5, 97.5]))
    assert got['mean'] == .5 and got['nTrialsTotal'] == 3 and got['nEligibleTrials'] == 2
    assert got['nBootstrapFinite'] == len(expected) < 1000


def test_no_interval_or_fabricated_value_with_insufficient_eligible_trials():
    empty = trial_bootstrap([np.nan, np.nan])
    single = trial_bootstrap([.8, np.nan, np.nan])
    assert np.isnan(empty['mean']) and empty['nEligibleTrials'] == 0
    assert single['mean'] == .8 and not single['ciAvailable']
    assert np.isnan(single['lower95']) and np.isnan(single['upper95'])


def test_condition_means_do_not_weight_events_as_independent_trials():
    table = pd.DataFrame([trial(1), trial(2)])
    table.loc[0, ['nTrackingEligible', 'nTrackCloser', 'trackCloserFraction']] = [10, 5, .5]
    table.loc[1, ['nTrackingEligible', 'nTrackCloser', 'trackCloserFraction']] = [1, 1, 1]
    got = condition_summary(table)
    selection = got[got.metric == 'tracking_choice'].iloc[0]
    assert selection['mean'] == .75
    assert selection.denominatorCount == 11 and selection.numeratorCount == 6
    assert selection.exposureWeightedFraction == 6/11
    assert selection.nTrialsTotal == 2


def test_sensitivity_preserves_primary_and_no_events_is_missing_not_zero():
    table = pd.DataFrame([trial(1), trial(2)])
    original = table.copy(deep=True)
    events = pd.DataFrame([
        dict(trialIndex=1, status='target_entry', choseCloser=0, peakSpeedDegPerSec=1500),
        dict(trialIndex=1, status='target_entry', choseCloser=1, peakSpeedDegPerSec=1800),
        dict(trialIndex=2, status='target_entry', choseCloser=1, peakSpeedDegPerSec=500),
        dict(trialIndex=2, status='target_entry', choseCloser=0, peakSpeedDegPerSec=1000),
    ])
    result, diagnostic = add_saccade_sensitivity(table, events, 1000)
    pd.testing.assert_frame_equal(table, original)
    pd.testing.assert_series_equal(result.saccadeCloserFraction, original.saccadeCloserFraction)
    assert result.nTargetEntryQCEvents.tolist() == [0, 2]
    assert np.isnan(result.saccadeQCCloserFraction.iloc[0])
    assert result.saccadeQCCloserFraction.iloc[1] == .5
    assert diagnostic['nEntriesAboveLimit'] == 2 and not diagnostic['appliedToPrimary']
    summary = condition_summary(result)
    sensitivity = summary[summary.metric == 'saccade_choice_qc'].iloc[0]
    assert sensitivity['mean'] == .5 and sensitivity.nEligibleTrials == 1
    assert not sensitivity.ciAvailable


def test_first_acquisition_classifies_only_the_earliest_possible_entry():
    trials = pd.DataFrame([trial(index) for index in range(1, 6)])
    events = pd.DataFrame([
        (1, 3, .9, "target_entry", 1, 1),
        (2, 2, .7, "target_entry", 1, 1),
        (1, 1, .2, "neither_entered", np.nan, np.nan),
        (1, 2, .4, "target_entry", 2, 0),
        (2, 1, .4, "both_entered", np.nan, np.nan),
        (4, 2, .9, "target_entry", 1, 1),
        (4, 1, .4, "reward_tie_or_invalid", 2, np.nan),
        (5, 1, .4, "target_entry", 1, 1),
    ], columns=["trialIndex", "eventNo", "stopTimeRelSec", "status", "enteredTarget", "choseCloser"])
    actual = add_first_acquisition(trials, events)
    assert actual.firstAcquisitionStatus.tolist() == [
        "target_entry", "both_entered", "no_entry", "reward_tie_or_invalid", "target_entry",
    ]
    np.testing.assert_array_equal(actual.firstAcquiredCloser, [0, np.nan, np.nan, np.nan, 1])
    np.testing.assert_array_equal(actual.firstAcquisitionEventNo, [2, 1, np.nan, 1, 1])
    summary = condition_summary(actual)
    first = summary[summary.metric == "first_acquisition"].iloc[0]
    assert first["mean"] == .5 and first.nEligibleTrials == 2
    assert first.numeratorCount == 1 and first.denominatorCount == 2


def trial(index):
    return dict(trialIndex=index, sessionIndex=1, originalTrialIndex=index+3,
        background=1, visibility=.6, coherence=1, nNativeGoSamples=10,
        nUnmodeledGoSamples=0, nModeledSamples=10, nInvalidOrOutOfBounds=0,
        nModelMissing=0, nMAPTiedMax=0, nMAPNonTracking=0, nRewardTieOrInvalid=0,
        nTrackingEligible=10, nTrackCloser=6, nTrackFarther=4, trackCloserFraction=.6,
        nDetectorEvents=2, nTargetEntryEvents=2, nSaccadeCloser=1, nSaccadeFarther=1,
        nBothEntered=0, nNeitherEntered=0, nSaccadeRewardTie=0, nInvalidTargetGeometry=0,
        saccadeCloserFraction=.5, meanRewardBiasDeg=-.1, nRewardBias=10,
        meanScreenBiasDeg=.1, nScreenBias=10, meanSpecificBiasDeg=.02, nSpecificBias=10,
        nZeroRewardAxis=0)


def write_export(directory):
    directory.mkdir()
    first = trial(1)
    absent = trial(2)
    absent.update(visibility=.8, nTrackingEligible=0, nTrackCloser=0, nTrackFarther=0,
        nMAPNonTracking=10, trackCloserFraction=np.nan, nDetectorEvents=0,
        nTargetEntryEvents=0, nSaccadeCloser=0, nSaccadeFarther=0, saccadeCloserFraction=np.nan,
        meanRewardBiasDeg=np.nan, nRewardBias=0, meanScreenBiasDeg=np.nan, nScreenBias=0,
        meanSpecificBiasDeg=np.nan, nSpecificBias=0)
    pd.DataFrame([first, absent]).to_csv(directory/'behavior_trial_metrics.csv', index=False)
    pd.DataFrame([dict(trialIndex=1, step=1, nTrackingEligible=10, nTrackCloser=6),
                  dict(trialIndex=2, step=1, nTrackingEligible=0, nTrackCloser=0)]).to_csv(
                      directory/'behavior_step_metrics.csv', index=False)
    pd.DataFrame([dict(trialIndex=1, eventNo=1, stopTimeRelSec=.7, enteredTarget=1,
                       status='target_entry', choseCloser=1, peakSpeedDegPerSec=500),
                  dict(trialIndex=1, eventNo=2, stopTimeRelSec=1.8, enteredTarget=2,
                       status='target_entry', choseCloser=0, peakSpeedDegPerSec=1200)]).to_csv(
                      directory/'behavior_saccades.csv', index=False)
    placeholder = directory/'frozen-source.dat'
    placeholder.write_bytes(b'immutable source')
    record = dict(path=str(placeholder), sha256=sha256(placeholder))
    meta = dict(schema='cops-human-native-behavior-v1', heldOut=True, estimate='filtered',
        nTrials=2, nSteps=2, nDetectedSaccades=2, sources=record, code=record,
        outputs=[dict(path=str(directory/name), sha256=sha256(directory/name)) for name in
            ['behavior_trial_metrics.csv', 'behavior_step_metrics.csv', 'behavior_saccades.csv']],
        predictionFile=str(placeholder), predictionSha256=sha256(placeholder),
        inputFile=str(placeholder), inputSha256=sha256(placeholder),
        fitConfigFile=str(placeholder), fitConfigSha256=sha256(placeholder))
    (directory/'behavior_metadata.json').write_text(json.dumps(meta))
    return directory


def test_validated_panels_keep_zero_eligible_conditions_visible(tmp_path):
    data = write_export(tmp_path/'data')
    result = build_behavior_panels(dict(behavior=dict(directory=str(data))), tmp_path/'report')
    assert (tmp_path/'report'/result['selection_page']['figure']).is_file()
    assert (tmp_path/'report'/result['bias_page']['figure']).is_file()
    assert 'No eligible trials' in str(result['bias_page']['table'])
    assert len(' '.join(result['methods_notes']).split()) < 80
    summary = json.loads((tmp_path/'report/behavior_summary.json').read_text())
    assert summary['coherenceLevels'] == [1.0]
    assert summary['firstAcquisition'] == dict(
        nEligibleTrials=1, nCloserFirst=1, nFartherFirst=0, nNoEntryTrials=1, nUnresolvedFirstTrials=0,
    )
    empty = [r for r in summary['conditionEstimates'] if r['visibility'] == .8]
    assert all(r['mean'] is None and not r['ciAvailable'] for r in empty)


def test_provenance_detects_changed_event_file(tmp_path):
    data = write_export(tmp_path/'data')
    with (data/'behavior_saccades.csv').open('a') as stream:
        stream.write('1,target_entry,1\n')
    with pytest.raises(ValueError, match='hash differs'):
        validate_behavior(data)


def test_relocated_export_verifies_local_bytes_without_historical_folder(tmp_path):
    original = write_export(tmp_path/'original')
    moved = tmp_path/'relocated'
    original.rename(moved)
    metadata, trials, events = validate_behavior(moved, dict(behavior=dict(directory=str(moved))))
    assert len(trials) == 2 and len(events) == 2
    assert all(Path(path).parent == moved for path in metadata['_resolved_provenance'])
    with (moved/'behavior_saccades.csv').open('a') as stream:
        stream.write('1,target_entry,1\n')
    with pytest.raises(ValueError, match='hash differs'):
        validate_behavior(moved, dict(behavior=dict(directory=str(moved))))


def test_inconsistent_denominators_rejected_even_with_updated_output_hash(tmp_path):
    data = write_export(tmp_path/'data')
    filename = data/'behavior_trial_metrics.csv'
    table = pd.read_csv(filename)
    table.loc[0, 'nTrackingEligible'] = 11
    table.to_csv(filename, index=False)
    meta = json.loads((data/'behavior_metadata.json').read_text())
    meta['outputs'][0]['sha256'] = sha256(filename)
    (data/'behavior_metadata.json').write_text(json.dumps(meta))
    with pytest.raises(AssertionError):
        validate_behavior(data)
