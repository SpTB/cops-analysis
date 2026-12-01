import numpy as np
import pandas as pd

import standard_report_gaze_heatmap as heatmap


def test_reward_centers_pool_by_map_pixel_and_require_30_contributing_trials(monkeypatch, tmp_path):
    origin = (.25, .25)
    almost_same = (.25001, .25001)
    short_center = (.75, .25)
    other_center = (.75, .75)
    recordings = [
        [dict(target_num=2, gaussRewardCenterNorm=center) for center in [origin]*17 + [short_center]*30],
        [dict(target_num=2, gaussRewardCenterNorm=center) for center in [almost_same]*13 + [other_center]*30],
    ]
    recordings[0][-1]["missing_gaze"] = True
    sessions = [{"session_id": str(i)} for i in range(len(recordings))]
    tables = [pd.DataFrame(dict(trialIndex=range(1, len(trials)+1), runPhase="main",
                                completed=1, scored=1, targetNum=2)) for trials in recordings]
    monkeypatch.setattr(heatmap, "_checked_raw", lambda session: (
        {"Trials": recordings[int(session["session_id"])]}, {"path": session["session_id"]}))
    monkeypatch.setattr(heatmap, "_texture_geometry", lambda ex: (
        np.array([0, 0, 101, 101]), np.array([50.5, 50.5]), .1))

    def samples(ex, trial, geometry):
        if trial.get("missing_gaze"):
            return None
        shift = trial["gaussRewardCenterNorm"][1]
        return np.array([[shift, shift]]), np.array([[shift, shift], [shift+1, shift+1]])

    monkeypatch.setattr(heatmap, "_trial_samples", samples)
    rendered = []
    monkeypatch.setattr(heatmap, "_render", lambda fields, out, name, lim, vmax: rendered.append(
        (fields["center"], fields["gazeCounts"], name, lim, vmax)))
    pages, sources, metrics, locations = heatmap.build_gaze_heatmap_pages(sessions, tables, tmp_path)
    assert [page["title"] for page in pages] == [
        "Gaze occupancy at reward center [0.25, 0.25]", "Gaze occupancy at reward center [0.75, 0.75]",
    ]
    assert [center["nContributingTrials"] for center in metrics["rewardCenters"]] == [30, 29, 30]
    assert [center["included"] for center in metrics["rewardCenters"]] == [True, False, True]
    assert metrics["nCandidateTrials"] == 90 and metrics["nContributingTrials"] == 89
    assert locations[2, 1] == almost_same and len(sources) == 2
    assert [float(item[1].sum()) for item in rendered] == [30, 30]
    assert not np.array_equal(rendered[0][1], rendered[1][1])
    assert rendered[0][2] != rendered[1][2] and rendered[0][3:] == rendered[1][3:]
