"""Static MATLAB exporter regression checks; no MATLAB startup is required.

These do not replace an executable MATLAB integration test. They protect the
critical switched-reward, original-trial-ID and once-only identity contracts
without changing exporter bytes or invalidating existing native caches.
"""
from pathlib import Path
import re

import numpy as np


SOURCE = Path(__file__).with_name("exportCoPsSystemId.m").read_text(encoding="utf-8")


def _function(name):
    match = re.search(r"^function[^\n]*\b"+re.escape(name)+r"\([^\n]*\n", SOURCE, re.M)
    assert match, f"Missing expected MATLAB helper {name}"
    tail = SOURCE[match.start():]
    following = re.search(r"\nfunction\b", tail)
    return tail[:following.start()] if following else tail


def test_reward_center_comes_from_each_trial_never_session_final_map():
    center = _function("localRewardCenter")
    assert "T.gaussRewardCenterPx" in center
    assert "T.gaussRewardCenterNorm" in center
    assert "center(:)' + [bounds(1) bounds(3)]" in center
    assert "round(normalized(:)'.*(dims-1)) + 1" in center
    assert "ex.exp" not in center
    assert "gauss_center_coords" not in center
    assert "center = [NaN NaN]" in center
    assert "centerPx = localRewardCenter(ex, T, boundsPx);" in SOURCE


def test_original_trial_index_and_raw_internal_block_are_preserved():
    assert "for j = 1:numel(ex.Trials)" in SOURCE
    assert "T = ex.Trials(j)" in SOURCE
    assert "row = struct('trial', j" in SOURCE
    assert "'joint_block', localScalar(T, 'jointBlockIdx', NaN)" in SOURCE


def test_target_identity_canonicalization_uses_saved_first_sample_only():
    assert "[first1, first2] = localSavedTargets(T, 1);" in SOURCE
    assert SOURCE.count("if swap") == 1
    assert "(first1(1) > first2(1)" in SOURCE
    assert SOURCE.index("if swap") < SOURCE.index("targets = NaN")
    mapper = _function("localTargetEvents")
    assert "mapTargetsByStep(ex, T, query)" in mapper
    assert "swap" not in mapper


def test_native_export_supports_both_matlab_file_generations():
    assert "loaded = load(sourcePath, 'ex')" in SOURCE
    assert "save(outputPath, '-struct', 'out', '-v7')" in SOURCE
    assert "'formatVersion', 1" in SOURCE
    assert "'interpolation', 'none', 'gaze_filter', 'none'" in SOURCE


def test_observed_reward_switch_coordinate_fixture_is_consistent():
    # Original Lychee 2026.09.24 raw HDF5 metadata, trials 1 and 59.
    bounds = np.array([420., 1500., 0., 1080.])
    origin = np.array([960., 540.])
    centers_px = np.array([[399., 740.], [646., 853.]])
    centers_norm = np.array([[.36919880433001817, .6850284726616093],
                             [.5979416353838891, .7893639436419054]])
    dimensions = np.array([bounds[1]-bounds[0], bounds[3]-bounds[2]])
    reconstructed_px = np.floor(centers_norm*(dimensions-1)+.5)+1
    np.testing.assert_array_equal(reconstructed_px, centers_px)
    display = centers_px+bounds[[0, 2]]
    dpp = 3.5/152.3365051689304
    degrees = (display-origin)*dpp
    assert np.linalg.norm(degrees[0]-degrees[1]) > 5.
    assert not np.array_equal(degrees[0], degrees[1])
