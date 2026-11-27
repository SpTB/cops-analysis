"""Mapping/CV tests use synthetic predictions, never a substitute model fit."""
from pathlib import Path
import importlib.util
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.io import loadmat, savemat

spec = importlib.util.spec_from_file_location("human_sm3_driver", Path(__file__).with_name("fit_human_sm3.py"))
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


def test_whole_trial_folds_preserve_reference_condition_and_original_ids(tmp_path):
    counts = [6, 8, 8, 10, 10, 10]
    data = dict(trial_idx=np.arange(2, 54), source_rows=np.arange(52),
        background=np.repeat([-1, 1, 1, 1, 1, 1], counts),
        visibility=np.repeat([1, .1, .2, .4, .8, 1], counts))
    folds = driver.assign_folds(data)
    assert np.array_equal(folds.trial_no, np.arange(2, 54))
    assert set(folds.fold) == {1, 2, 3, 4, 5}
    assert sum(folds.backgroundNoiseLvl == -1) == 6
    for _, cell in folds.groupby(["backgroundNoiseLvl", "targetVisibility"]):
        sizes = cell.fold.value_counts()
        assert len(sizes) == 5 and sizes.max() - sizes.min() <= 1
    path = tmp_path / "folds.csv"
    folds.to_csv(path, index=False)
    repeated = driver.assign_folds(data, seed=1, existing=path)
    pd.testing.assert_frame_equal(folds, repeated)
    folds.loc[0, "backgroundNoiseLvl"] = 999
    folds.to_csv(path, index=False)
    with pytest.raises(ValueError, match="mismatched"):
        driver.assign_folds(data, existing=path)


def test_immutable_fold_record_refuses_replacement(tmp_path):
    path = tmp_path / "folds.csv"
    driver.immutable(path, b"original")
    driver.immutable(path, b"original")
    with pytest.raises(ValueError, match="immutable"):
        driver.immutable(path, b"different")
    assert path.read_bytes() == b"original"


def test_two_fold_smallest_cell_keeps_one_training_and_one_test_trial(tmp_path):
    counts = [2, 5, 7, 8, 8, 8]
    data = dict(trial_idx=np.arange(4, 42), source_rows=np.arange(38),
        background=np.repeat([1, 1, 1, 1, 1, -1], counts),
        visibility=np.repeat([1., .6, .7, .8, .9, 1.], counts))
    table = driver.assign_folds(data, n_folds=2)
    assert set(table.fold) == {1, 2}
    smallest = table[(table.backgroundNoiseLvl == 1) & (table.targetVisibility == 1)]
    assert smallest.groupby("fold").size().to_dict() == {1: 1, 2: 1}
    for fold in (1, 2):
        assert (smallest.fold == fold).sum() == 1
        assert (smallest.fold != fold).sum() == 1
    path = tmp_path / "two_folds.csv"
    table.to_csv(path, index=False, float_format="%.17g")
    pd.testing.assert_frame_equal(table, driver.assign_folds(data, n_folds=2, existing=path))
    sparse = driver.assign_folds(data, n_folds=5)
    assert set(sparse.fold) == {1, 2, 3, 4, 5}
    smallest = sparse[(sparse.backgroundNoiseLvl == 1) & (sparse.targetVisibility == 1)]
    assert len(set(smallest.fold)) == 2
    assert all((smallest.fold != fold).sum() > 0 for fold in range(1, 6))


@pytest.mark.parametrize("n_folds", [0, 1, -1, 2.5, True])
def test_invalid_fold_counts_are_rejected(n_folds):
    with pytest.raises(ValueError, match="at least two"):
        driver.assign_folds(dict(trial_idx=[1, 2]), n_folds=n_folds)


def test_actual_saved_fold_csv_preserves_exact_condition_floats(tmp_path):
    fixture = Path(__file__).with_name("fixtures") / "t002_folds_roundtrip.csv"
    saved = pd.read_csv(fixture, float_precision="round_trip")
    data = dict(trial_idx=saved.trial_no.to_numpy(), source_rows=saved.source_row.to_numpy(),
        background=saved.backgroundNoiseLvl.to_numpy(), visibility=saved.targetVisibility.to_numpy())
    reloaded = driver.assign_folds(data, n_folds=3, existing=fixture)
    path = tmp_path / "folds.csv"
    reloaded.to_csv(path, index=False, float_format="%.17g", lineterminator="\n")
    assert path.read_bytes() == fixture.read_bytes()
    # Exact matching still rejects a scientific change, including a single ULP.
    changed = dict(data, visibility=data["visibility"].copy())
    changed["visibility"][0] = np.nextafter(changed["visibility"][0], np.inf)
    with pytest.raises(ValueError, match="mismatched"):
        driver.assign_folds(changed, n_folds=3, existing=fixture)


def prediction_fixture():
    score = np.array([[True, True, False, True], [True, False, True, True]])
    filtered = np.array([
        [[.7, .2, .1], [.2, .7, .1], [.6, .2, .2], [.1, .2, .7]],
        [[.6, .3, .1], [.6, .3, .1], [.45, .45, .1], [.2, .7, .1]],
    ])
    predictive = filtered.copy(); predictive[0, 0] = [.1, .8, .1]
    smoothed = filtered.copy(); smoothed[0, 0] = [.2, .1, .7]
    x1 = np.zeros((2, 4, 2)); x1[:, :, 0] = [-1, 2, -1, 4]
    x2 = np.zeros((2, 4, 2)); x2[:, :, 0] = [2, -3, 1, 1]
    data = dict(trial_idx=np.array([2, 53]), step=np.tile(np.arange(1, 5), (2, 1)),
        t_rel=np.tile(np.arange(4)/30, (2, 1)), mask=score.copy(),
        background=np.array([-1, 1]), visibility=np.array([1., .2]),
        x1=x1, x2=x2, reward_center=np.zeros((2, 2)))
    model = dict(cv_observation_mask=score, cv_filtered=filtered,
        cv_predictive=predictive, cv_smoothed=smoothed,
        fold_for_row=np.array([1, 3]), condition_for_row=np.array([0, 1]),
        trial_idx=data["trial_idx"].copy())
    return model, data


def test_sidecar_preserves_keys_masks_and_method_specific_unconditional_probabilities(tmp_path):
    model, data = prediction_fixture()
    sidecar = driver.prediction_sidecar(model, data, dict(heldOut=True, nFolds=3))
    assert sidecar["trialIdx"].tolist() == [2]*4 + [53]*4
    assert sidecar["step"].tolist() == [1, 2, 3, 4]*2
    assert sidecar["fold"].tolist() == [1]*4 + [3]*4
    assert sidecar["predictive"]["pCloser"][0] == pytest.approx(.1)
    assert sidecar["filtered"]["pCloser"][0] == pytest.approx(.7)
    assert sidecar["smoothed"]["pCloser"][0] == pytest.approx(.2)
    assert sidecar["predictive"]["hardCloser"][0] == 2
    assert sidecar["filtered"]["hardCloser"][0] == 1
    assert sidecar["smoothed"]["hardCloser"][0] == 0
    assert sidecar["filtered"]["hardTLeft"][6] == 0  # Left/right top tie => N.
    assert np.isnan(sidecar["filtered"]["pCloser"][6])  # Equidistant reward targets.
    unsupported = ~sidecar["scoreMask"]
    for method in ("predictive", "filtered", "smoothed"):
        for values in sidecar[method].values():
            assert np.all(np.isnan(values[unsupported]))
        probability = np.c_[sidecar[method]["pTLeft"], sidecar[method]["pTRight"], sidecar[method]["pNonTracking"]]
        np.testing.assert_allclose(probability[~unsupported].sum(axis=1), 1)
    path = tmp_path / "predictions.mat"
    savemat(path, {"hmm": sidecar}, long_field_names=True)
    loaded = loadmat(path, simplify_cells=True)["hmm"]
    np.testing.assert_array_equal(loaded["trialIdx"], sidecar["trialIdx"])
    assert loaded["meta"]["heldOut"] == 1


def test_sidecar_rejects_bad_probabilities_support_and_duplicate_keys():
    model, data = prediction_fixture()
    model["cv_filtered"][0, 0] = [.1, .1, .1]
    with pytest.raises(ValueError, match="Invalid probabilities"):
        driver.prediction_sidecar(model, data, {})
    model, data = prediction_fixture()
    data["mask"][0, 0] = False
    with pytest.raises(ValueError, match="support exceeds"):
        driver.prediction_sidecar(model, data, {})
    model, data = prediction_fixture()
    data["step"][0, 1] = 1
    with pytest.raises(ValueError, match="Duplicate"):
        driver.prediction_sidecar(model, data, {})


def test_strict_three_state_map_ties_and_missing_values():
    probabilities = np.array([[.5,.4,.1], [.3,.6,.1], [.1,.2,.7],
        [.45,.45,.1], [.5,0,.5], [np.nan,np.nan,np.nan]])
    np.testing.assert_equal(driver.strict_map(probabilities), [1,2,0,0,0,np.nan])


def test_start_selection_uses_training_not_heldout_nll():
    models = []
    for index in range(2):
        model, data = prediction_fixture()
        data["mask"] = np.ones((2, 4), dtype=bool)
        model["sensory_model"] = dict(_data=data, fold_results=[{}, {}])
        model["fold_for_row"] = np.array([1, 2])
        model["cv_prediction"] = np.full((2, 4, 2), index, dtype=float)
        model["cv_mu"] = np.full((2, 4, 2, 2), index, dtype=float)
        model["fold_results"] = [dict(fold=fold, condition_fits=[dict(
            train_rows=np.array([1 if fold == 1 else 0]),
            train_nll_per_obs=(1 if index == fold-1 else 3),
            test_n_obs=3, test_nll_per_obs=(100 if index == fold-1 else -100))])
            for fold in (1, 2)]
        models.append(model)
    selected = driver.select_starts(models)
    assert [row["selected_start"] for row in selected["optimizer_start_selection"]] == [1, 2]
    np.testing.assert_array_equal(selected["cv_prediction"][:, 0, 0], [0, 1])


def test_sparse_fivefold_cells_keep_training_and_all_trials():
    data = dict(trial_idx=np.arange(10) + 100, source_rows=np.arange(10),
                background=np.ones(10), visibility=np.repeat([.6, 1.], [3, 7]))
    folds = driver.assign_folds(data)
    assert len(folds) == 10 and set(folds.fold) == set(range(1, 6))
    for _, cell in folds.groupby(["backgroundNoiseLvl", "targetVisibility"]):
        counts = cell.fold.value_counts().reindex(range(1, 6), fill_value=0)
        assert counts.max() - counts.min() <= 1
        assert (len(cell) - counts > 0).all()
    assert (folds[folds.targetVisibility == .6].fold.value_counts().reindex(range(1, 6), fill_value=0) == 0).sum() == 2
    singleton = dict(data, visibility=np.repeat([.6, 1.], [1, 9]))
    with pytest.raises(ValueError, match="training support"):
        driver.assign_folds(singleton)


def test_empty_test_cells_do_not_poison_cv_likelihood():
    model = dict(fold_results=[dict(condition_fits=[
        dict(test_n_obs=0, test_nll_per_obs=np.inf, test_mean_p_nontracking=np.nan),
        dict(test_n_obs=2, test_nll_per_obs=4.)])], cv_observation_mask=np.ones((1, 2), bool),
        cv_smoothed=np.tile([.4, .4, .2], (1, 2, 1)))
    driver.refresh_cv_metrics(model)
    assert model["cv_metrics"]["nll_per_observation"] == 4.
    assert np.isnan(model["fold_results"][0]["condition_fits"][0]["test_nll_per_obs"])


def test_all_trial_initialization_covers_every_condition_without_mutating_cv():
    from sm3_full_fit import all_trial_initialization
    initial = dict(trial_idx=np.array([4, 7, 11, 20]), condition_for_row=np.array([0, 0, 1, 1]),
        conditions=[{}, {}], _data=dict(mask=np.ones((4, 3), bool)), config=dict(n_folds=5),
        fold_results=[dict(condition_fits=[dict(condition_index=1, train_rows=np.array([0]), test_rows=np.array([1])),
                                          dict(condition_index=2, train_rows=np.array([2]), test_rows=np.array([3]))])])
    full = all_trial_initialization(initial)
    fits = full["fold_results"][0]["condition_fits"]
    np.testing.assert_array_equal(fits[0]["train_rows"], [0, 1])
    np.testing.assert_array_equal(fits[1]["train_rows"], [2, 3])
    np.testing.assert_array_equal(initial["fold_results"][0]["condition_fits"][0]["train_rows"], [0])
    assert initial["config"]["n_folds"] == 5


def test_all_trial_start_is_selected_as_one_joint_training_fit():
    from sm3_full_fit import select_all_trial_start
    models = [dict(training_objective=3., in_sample_metrics=dict(nll_per_observation=-100), shared=1),
              dict(training_objective=2., in_sample_metrics=dict(nll_per_observation=100), shared=2)]
    selected = select_all_trial_start(models)
    assert selected["shared"] == 2
    assert selected["optimizer_start_selection"]["selected_start"] == 2
    model, data = prediction_fixture()
    model["fit_design"] = dict(held_out=False)
    with pytest.raises(ValueError, match="all-trial"):
        driver.prediction_sidecar(model, data, dict(heldOut=True))


def test_real_engine_sparse_cv_all_trial_fit_and_pairwise(tmp_path, monkeypatch):
    """A tiny numerical smoke test; never an empirical/model-recovery result."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "lqg-main" / "notebooks"))
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path / "numba"))
    import tid
    from sm3_full_fit import fit_all_trial_start, parameter_table
    from sm3_replay import replay_heldout_pairwise
    n, steps = 10, 8
    time = np.arange(steps) / 30
    x1 = np.tile(np.column_stack((-2 + .1*np.arange(steps), .2*np.sin(np.arange(steps)))), (n, 1, 1))
    x2 = np.tile(np.column_stack((3 - .05*np.arange(steps), .2*np.cos(np.arange(steps)))), (n, 1, 1))
    data = dict(source_path="synthetic_smoke_only", x1=x1, x2=x2,
        gaze=x1 + np.random.default_rng(17).normal(0, .15, x1.shape), mask=np.ones((n, steps), bool),
        target_available=np.ones((n, steps), bool), gaze_available=np.ones((n, steps), bool),
        t_rel=np.tile(time, (n, 1)), step=np.tile(np.arange(1, steps+1), (n, 1)),
        trial_idx=np.arange(100, 100+n), background=np.ones(n), visibility=np.repeat([.6, 1.], [3, 7]),
        source_rows=np.arange(n), canonical_order_swapped=np.zeros(n, bool), position_unit="deg", conversion={},
        screen_bounds=np.array([-10., -10., 10., 10.]), screen_area=400., reward_center=np.zeros((n, 2)))
    folds = driver.assign_folds(data)
    initialized = tid.fit_targetidsens(data, n_folds=5, fold_for_row=folds.fold.to_numpy(), optimize=False,
        allow_sparse_conditions=True, n_jobs=1, **driver.BASE_DEFAULTS, **driver.start_parameters(0, driver.SEED))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # Stock empty-test means are normalized below.
        cv = tid.fit_targetidsens3_distance_gated(initialized, optimize=True, n_jobs=1,
            maxiter=1, block_cycles=1, **driver.SM3_DEFAULTS)
    driver.refresh_cv_metrics(cv)
    assert cv["cv_metrics"]["n_observations"] == n*steps
    assert np.isfinite(cv["cv_metrics"]["nll_per_observation"])
    empty = [fit for result in cv["fold_results"] for fit in result["condition_fits"] if not len(fit["test_rows"])]
    assert len(empty) == 2 and all(fit["test_n_obs"] == 0 and np.isnan(fit["test_nll_per_obs"]) for fit in empty)
    for result in cv["fold_results"]:
        for fit in result["condition_fits"]:
            assert len(fit["train_rows"]) > 0
            assert not np.intersect1d(fit["train_rows"], fit["test_rows"]).size
    before = cv["cv_filtered"].copy()
    full = fit_all_trial_start(tid, initialized, driver.SM3_DEFAULTS, maxiter=1, cycles=1)
    assert parameter_table(full).train_trial_count.sum() == n
    assert not any(key.startswith("cv_") for key in full)
    np.testing.assert_array_equal(before, cv["cv_filtered"])
    replay = replay_heldout_pairwise(cv, tid_module=tid)
    assert replay["filtered"].shape == (n, steps, 3, 3)
    assert np.isnan(replay["filtered"][:, 0]).all()
    assert replay["adjacent_scored_mask"][:, 1:].all()
    with pytest.raises(ValueError, match="CV model"):
        replay_heldout_pairwise(full, tid_module=tid)

    # Appending/reusing the final estimate must preserve every completed CV
    # artifact, including file timestamps and the held-out state sidecar.
    from types import SimpleNamespace
    import sm3_full_fit
    output = tmp_path / "append_only"; output.mkdir()
    config = dict(source_hashes={}, starts=[driver.start_parameters(0, driver.SEED)],
                  maxiter=1, block_cycles=1, block_tol=1e-6, n_folds=5)
    (output / "fit_config.json").write_bytes(driver.json_bytes(config))
    for name in driver.CV_OUTPUTS:
        (output / name).write_bytes(b"frozen cross-validated artifact")
    before_cv = {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in output.iterdir()}
    monkeypatch.setattr(sm3_full_fit, "fit_all_trial_start", lambda *a, **k: full)
    args = SimpleNamespace(output=output, starts=1, maxiter=1, cycles=1)
    driver.run_all_trial_fit(tid, initialized, args, config, lambda i: initialized)
    assert {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in output.iterdir() if path.is_file()} == before_cv
    final = output / "all_trials"
    parameters = pd.read_csv(final / "parameters_by_condition.csv")
    assert parameters.train_trial_count.sum() == n
    assert "fold" not in parameters and "test_nll_per_obs" not in parameters
    before_final = {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in final.iterdir()}
    monkeypatch.setattr(sm3_full_fit, "fit_all_trial_start", lambda *a, **k: pytest.fail("Completed all-trial fit was rerun"))
    driver.run_all_trial_fit(tid, initialized, args, config, lambda i: initialized)
    assert {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in final.iterdir()} == before_final
