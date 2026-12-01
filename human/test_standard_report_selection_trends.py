import numpy as np
import pandas as pd
import pytest

from standard_report_selection_trends import OUTCOMES, _fit_grid, link_main_trial_numbers


def fixture():
    chronology = [1, 2, 5, 11, 13, 16, 17, 20]
    qc = pd.DataFrame(dict(recordingIndex=1, originalTrialIndex=np.array(chronology) + 1,
                           mainTrialNumber=chronology, trial10=(np.array(chronology) - 10.5) / 10,
                           targetNum=2, eligible=True, jointBlock=1, background=[1]*4 + [-1]*4,
                           visibility=1., coherence=1.))
    selection = qc[["recordingIndex", "originalTrialIndex", "background", "visibility", "coherence"]].rename(
        columns={"recordingIndex": "sessionIndex"})
    for outcomes in OUTCOMES.values():
        for outcome in outcomes:
            selection[outcome] = np.where(qc.background.eq(-1), .65, .30) + .04 * qc.trial10
    return selection, qc


def test_selection_slopes_use_condition_intercepts_and_actual_attempt_order():
    selection, qc = fixture()
    selection.loc[2, "saccadeLeftFraction"] = np.nan
    selection = selection.sample(frac=1, random_state=21)
    joined = link_main_trial_numbers(selection, qc)
    assert sorted(joined.mainTrialNumber) == [1, 2, 5, 11, 13, 16, 17, 20]
    for (target, method), (result, _) in _fit_grid(joined).items():
        assert result["changePer10Trials"] == pytest.approx(.04)
        assert result["nTrials"] == (7 if (target, method) == ("Left", "Saccade choices") else 8)


def test_unmatched_condition_is_rejected():
    selection, qc = fixture()
    selection.loc[2, "visibility"] = .6
    with pytest.raises(ValueError, match="match an eligible two-target main attempt"):
        link_main_trial_numbers(selection, qc)
