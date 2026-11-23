"""Preprocessing failures remain visible when no day-level blocks survive."""
from pathlib import Path

import numpy as np
import pytest

import sm_day


def _mock_sources(monkeypatch, load):
    monkeypatch.setattr(sm_day.sessionio, "list_session_files", lambda *a, **k: [Path("ly_10.00.mat")])
    monkeypatch.setattr(sm_day.sessionio, "ensure_modeling_export", lambda *a, **k: Path("cached.mat"))
    monkeypatch.setattr(sm_day.tid, "load_tid_data", load)
    monkeypatch.setattr(sm_day, "_internal_block_trial_totals", lambda *a: {1: 3})
    monkeypatch.setattr(sm_day, "_nominal_condition_counts", lambda *a, **k: {(1., 1.): 3})
    monkeypatch.setattr(sm_day, "_nominal_two_target_trial_count", lambda *a, **k: 3)


def _prepare():
    return sm_day.prepare_sm_day(
        "unused", "lychee", "2026.10.07", split_internal_blocks=True,
        merge_short_blocks=False, min_per_condition_trials=1,
        min_block_trials=30, n_folds=1,
    )


def test_failed_source_reason_is_not_hidden_by_empty_block_audit(monkeypatch):
    def failed_load(*a, **k):
        raise ValueError("No usable two-target trials remain after the requested filters")

    _mock_sources(monkeypatch, failed_load)
    with pytest.raises(ValueError) as error:
        _prepare()
    message = str(error.value)
    assert "No blocks could be prepared" in message
    assert "Source-file preprocessing audit" in message
    assert "ly_10.00.mat" in message
    assert "No usable two-target trials remain" in message
    assert "Empty DataFrame" not in message
    assert "No blocks passed the thresholds" not in message


def test_missing_reward_block_metadata_is_reported(monkeypatch):
    _mock_sources(monkeypatch, lambda *a, **k: {
        "trial_idx": np.arange(3), "joint_block": np.full(3, np.nan),
    })
    with pytest.raises(ValueError) as error:
        _prepare()
    message = str(error.value)
    assert "jointBlockIdx" in message
    assert "formatVersion >= 5" in message
    assert "ly_10.00.mat" in message
    assert "Empty DataFrame" not in message


def test_real_block_threshold_failure_keeps_eligibility_audit(monkeypatch):
    data = {
        "trial_idx": np.arange(3), "joint_block": np.ones(3),
        "joint_block_trial": np.arange(1, 4), "background": np.ones(3),
        "visibility": np.ones(3), "reward_center": np.zeros((3, 2)),
    }
    _mock_sources(monkeypatch, lambda *a, **k: data)
    monkeypatch.setattr(sm_day.tid, "_make_conditions", lambda *a: ([{
        "backgroundNoiseLvl": 1., "targetVisibility": 1., "rows": np.arange(3),
    }], np.zeros(3)))
    with pytest.raises(ValueError) as error:
        _prepare()
    message = str(error.value)
    assert "No blocks passed the thresholds" in message
    assert "Block eligibility audit" in message
    assert "block has 3 usable trials; minimum is 30" in message
    assert "Source-file preprocessing audit" in message
