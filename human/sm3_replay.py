"""Inference-only replay of the existing SM3's selected held-out fold fits."""
from pathlib import Path
import sys
import numpy as np


def replay_heldout_pairwise(model, *, tid_module=None):
    """Return exact two-slice posteriors, with entry t representing t-1 -> t.

    Engine joints across unscored internal steps remain available, but are not
    observed transitions. Callers must apply their declared exposure/gap policy.
    ``adjacent_scored_mask`` provides the minimum observed-adjacency guard.
    No parameters, model arrays or scientific input files are changed.
    """
    if not str(model.get("schema", "")).endswith("-cv-v1"):
        raise ValueError("Pairwise held-out replay requires a CV model, not an all-trial fit")
    if tid_module is None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lqg-main" / "notebooks"))
        import tid as tid_module
    tid = tid_module
    data = tid._plot_data(model["sensory_model"])
    score = np.asarray(model["cv_observation_mask"], bool)
    shape = score.shape
    joints = {name: np.full((*shape, 3, 3), np.nan) for name in ("filtered", "smoothed")}
    covered = np.zeros(shape[0], dtype=int)
    provenance = []
    for result in model["fold_results"]:
        for fit in result["condition_fits"]:
            rows = np.asarray(fit["test_rows"], dtype=int)
            if not len(rows):
                continue
            train = np.asarray(fit["train_rows"], dtype=int)
            if np.intersect1d(rows, train).size or np.any(np.asarray(model["fold_for_row"])[rows] != result["fold"]):
                raise ValueError("Held-out replay found overlapping or mismatched fold rows")
            local = dict(model["config"], current_latency_seconds=fit["sensorimotor_latency_ms"] / 1000)
            evaluated = tid._evaluate_targetidsens3(
                tid._targetidsens_subset(data, rows), fit["sensory_sd_zero_speed"],
                fit["beta_velocity"], fit["sigma_motor"], fit["p_switch"],
                fit["acquisition_rate_per_s"], fit["loss_rate_per_s"], local,
                model["nontracking_emission_model"], return_posterior=True)
            np.testing.assert_array_equal(evaluated["score_mask"], score[rows])
            for name in joints:
                np.testing.assert_allclose(evaluated[name], model["cv_" + name][rows], rtol=1e-8, atol=1e-10, equal_nan=True)
                values = np.asarray(evaluated[name + "_pairwise"])
                finite = np.isfinite(values).all(axis=(-2, -1))
                if np.any(values[finite] < -1e-12) or not np.allclose(values[finite].sum(axis=(-2, -1)), 1, atol=1e-10):
                    raise ValueError("Engine returned invalid pairwise posterior probabilities")
                joints[name][rows] = values
            covered[rows] += 1
            provenance.append(dict(fold=int(result["fold"]), conditionIndex=int(fit["condition_index"]),
                test_rows=rows.copy(), trial_idx=np.asarray(model["trial_idx"])[rows].copy()))
    if not np.all(covered == 1):
        raise ValueError("Every original trial must be replayed exactly once from its held-out fit")
    step = np.asarray(data["step"]).copy(); time = np.asarray(data["t_rel"]).copy()
    adjacent = np.zeros(shape, bool)
    adjacent[:, 1:] = score[:, :-1] & score[:, 1:] & (np.diff(step, axis=1) == 1) & (np.diff(time, axis=1) > 0)
    adjacent[:, 1:] &= np.isfinite(time[:, :-1]) & np.isfinite(time[:, 1:])
    return dict(schema="human-sm3-heldout-pairwise-replay-v1", **joints,
        scoreMask=score.copy(), cv_observation_mask=score.copy(), adjacent_scored_mask=adjacent,
        trial_idx=np.asarray(model["trial_idx"]).copy(), step=step, t_rel=time,
        fold_for_row=np.asarray(model["fold_for_row"]).copy(),
        condition_for_row=np.asarray(model["condition_for_row"]).copy(),
        state_order=["TLeft", "TRight", "NonTracking"], test_row_provenance=provenance,
        transition_semantics="joint[trial,t,i,j]=P(state[t-1]=i,state[t]=j | filtered/smoothed information); first entry NaN; raw engine joints through missing steps require explicit caller exclusion")
