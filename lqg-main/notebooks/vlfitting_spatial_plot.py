"""Plot reduced spatial diagnostics without fitting or retaining map histories."""
from __future__ import annotations

import numpy as np
import pandas as pd


LABELS = {"no_learning": "No learning", "ideal_observer": "Ideal observer",
          "positive_evidence": "Accumulator", "rescorla_wagner": "RW",
          "pearce_hall": "PH", "dual_timescale": "Dual timescale"}
MODEL_ORDER = ("no_learning", "ideal_observer", "positive_evidence",
               "rescorla_wagner", "pearce_hall", "dual_timescale")
MODEL_COLORS = {"dual_timescale": "#1f77b4", "no_learning": "#ff7f0e",
                "pearce_hall": "#2ca02c", "positive_evidence": "#d62728",
                "rescorla_wagner": "#9467bd", "ideal_observer": "#8c564b"}


def _colors(labels):
    import matplotlib.pyplot as plt
    palette = plt.get_cmap("tab10")
    return {label: MODEL_COLORS.get(label, palette(i % 10))
            for i, label in enumerate(labels)}


def _ordered_models(values):
    present = list(dict.fromkeys(map(str, values)))
    return ([name for name in MODEL_ORDER if name in present]
            + [name for name in present if name not in MODEL_ORDER])


def _field_limits(axis, field_metric):
    """Autoscale to displayed data, retaining the score's natural bounds."""
    axis.margins(y=.10)
    axis.relim()
    axis.set_autoscaley_on(True)
    axis.autoscale_view(scalex=False, scaley=True)
    if field_metric in {"belief_reward", "overlap"}:
        lower, upper = axis.get_ylim()
        axis.set_ylim(max(0., lower), min(1., upper))


def _summary_uniform_reference(diagnostic, table, field_metric, animal):
    column = ("uniform_reward_weighted_score" if field_metric == "belief_reward"
              else "uniform_field_overlap")
    source = diagnostic.get("trials", pd.DataFrame())
    if column in source:
        source = _one_animal(source, animal)
        source = source.loc[source.model.astype(str).isin(table.model.astype(str))]
        # Each physical trial counts once, even when several model curves use
        # it. With unequal cohorts this is explicitly a pooled reference.
        physical = source.drop_duplicates(["session_id", "trial"])
        values = pd.to_numeric(physical[column], errors="coerce")
        label = ("pooled uniform reference" if diagnostic.get("metadata", {}).get("coverage_mode") == "available"
                 else "uniform reference")
    elif "mean_"+column in table:
        values = pd.to_numeric(table["mean_"+column], errors="coerce")
        label = "mean uniform reference"
    else:
        return None, None
    values = values[np.isfinite(values)]
    return (float(values.mean()), label) if len(values) else (None, None)


def _line_style(name, n_points):
    """Keep nested/identical PH and RW curves visible without jittering data."""
    if name == "pearce_hall":
        spacing = max(1, int(n_points)//12)
        return dict(ls="--", lw=1.9, zorder=5, marker="o", ms=3.2,
                    markerfacecolor="white", markeredgewidth=.8,
                    markevery=(spacing//2, spacing))
    return dict(ls="-", lw=1.6, zorder=3 if name == "rescorla_wagner" else 2)


def _field_spec(field_metric):
    if field_metric == "belief_reward":
        return "reward_weighted_belief_score", "reward-weighted belief score (0–1)"
    if field_metric == "skill":
        return "reward_field_skill", "field skill (0 = uniform, 1 = exact)"
    if field_metric == "overlap":
        return "reward_field_overlap", "normalized field overlap (0–1)"
    raise ValueError("field_metric must be 'belief_reward', 'skill' or 'overlap'")


def _one_animal(frame, animal):
    if "animal" not in frame:
        return frame.copy()
    available = frame.animal.dropna().astype(str).unique().tolist()
    if animal is None and len(available) > 1:
        raise ValueError("Choose animal=... for a spatial plot; separate animal fits must not be pooled")
    if animal is not None:
        frame = frame.loc[frame.animal.astype(str).eq(str(animal))]
        if frame.empty:
            raise ValueError(f"No spatial diagnostics for animal {animal}")
    return frame.copy()


def plot_spatial_summary(diagnostic, *, adaptation_unit="trials", field_metric="belief_reward", animal=None, figsize=(17, 5)):
    """Accuracy and successful-block delay, always alongside entry fraction."""
    import matplotlib.pyplot as plt
    if adaptation_unit not in {"trials", "sec"}:
        raise ValueError("adaptation_unit must be 'trials' or 'sec'")
    field_column, field_label = _field_spec(field_metric)
    table = _one_animal(diagnostic["summary"], animal)
    if table.empty:
        raise ValueError("No spatial summary is available")
    names = _ordered_models(table.model)
    rank = {name: index for index, name in enumerate(names)}
    table = (table.assign(_model_rank=table.model.astype(str).map(rank))
             .sort_values("_model_rank", kind="stable").drop(columns="_model_rank")
             .reset_index(drop=True))
    labels = [LABELS.get(name, name) for name in names]
    colors = _colors(names)
    figure, axes = plt.subplots(1, 4, figsize=figsize, constrained_layout=True)
    entries = (
        ("mean_peak_error_deg", "Mean peak error", "distance to true center (deg)"),
        ("mean_"+field_column, "Whole-map reward score" if field_metric == "belief_reward" else "Whole-field shape accuracy", field_label),
        (f"mean_adaptation_{adaptation_unit}", "First entry: adapted blocks only",
         "trials after relocation" if adaptation_unit == "trials" else "elapsed seconds (including recorded ITIs)"),
        ("adaptation_fraction", "Entry within the specified SD radius", "fraction of eligible relocation blocks"),
    )
    for axis, (column, title, ylabel) in zip(axes, entries):
        values = pd.to_numeric(table[column], errors="coerce").to_numpy(float)
        axis.bar(np.arange(len(names)), values, color=[colors[name] for name in names])
        axis.set(xticks=np.arange(len(names)), xticklabels=labels, ylabel=ylabel, title=title)
        axis.tick_params(axis="x", labelrotation=45, labelsize=8)
        if column != "mean_reward_field_skill":
            axis.set_ylim(bottom=0)
        else:
            axis.axhline(0, color="black", ls=":", lw=1)
        axis.grid(axis="y", alpha=.2)
        for index, value in enumerate(values):
            if not np.isfinite(value):
                text = "undefined" if column == "mean_peak_error_deg" else "no entries" if column.startswith("mean_adaptation") else "n/a"
                axis.text(index, .03, text, rotation=90, ha="center", va="bottom",
                          transform=axis.get_xaxis_transform(), fontsize=8)
        if column in {"mean_reward_field_overlap", "mean_reward_weighted_belief_score"}:
            level, label = _summary_uniform_reference(diagnostic, table, field_metric, animal)
            if level is not None:
                axis.axhline(level, color="black", ls="--", lw=1, label=label)
                axis.legend(frameon=False, fontsize=8)
        if column == "mean_"+field_column:
            _field_limits(axis, field_metric)
            if field_metric in {"belief_reward", "overlap"}:
                axis.set_ylim(bottom=0)  # Bar heights always retain their zero baseline.
        if column == "adaptation_fraction":
            axis.set_ylim(0, 1.12)
            for index, row in enumerate(table.itertuples(index=False)):
                axis.text(index, 1.025, f"{row.n_adapted_blocks}/{row.n_eligible_blocks}",
                          ha="center", fontsize=8)
    figure.suptitle("Trial-end map accuracy; non-entry blocks are right-censored, not zero delays")
    return figure, axes, table


def plot_spatial_by_trial(diagnostic, *, session_id=None, field_metric="belief_reward", figsize=(14, 4.6)):
    """Physical trial trajectories for one session, with actual relocations."""
    import matplotlib.pyplot as plt
    field_column, field_label = _field_spec(field_metric)
    source = diagnostic["trials"]
    if source.empty:
        raise ValueError("No trial-level spatial diagnostics are available")
    identities = source.session_id.astype(str).unique().tolist()
    if session_id is None:
        session_id = identities[0]
    table = source.loc[source.session_id.astype(str).eq(str(session_id))].copy()
    if table.empty:
        raise ValueError(f"No analyzed maps for session {session_id}; choose a session in the spatial coverage table")
    names = _ordered_models(table.model)
    colors = _colors(names)
    figure, axes = plt.subplots(1, 2, figsize=figsize, constrained_layout=True, sharex=True)
    for name in names:
        rows = table.loc[table.model.eq(name)].sort_values("trial")
        style = _line_style(name, len(rows))
        axes[0].plot(rows.trial, rows.peak_error_deg, label=LABELS.get(name, name), color=colors[name], **style)
        axes[1].plot(rows.trial, rows[field_column], label=LABELS.get(name, name), color=colors[name], **style)
    physical = table.drop_duplicates("trial").sort_values("trial")
    jumps = physical.loc[physical.block_id.ne(physical.block_id.shift()) & physical.is_relocation, "trial"]
    if field_metric == "belief_reward" and "uniform_reward_weighted_score" in physical:
        axes[1].plot(physical.trial, physical.uniform_reward_weighted_score, color="black",
                     lw=1, ls="--", label="uniform-map reference")
    elif field_metric == "overlap" and "uniform_field_overlap" in physical:
        axes[1].plot(physical.trial, physical.uniform_field_overlap, color="black",
                     lw=1, ls="--", label="uniform-field reference")
    elif field_metric == "skill":
        axes[1].axhline(0, color="black", ls=":", lw=1, label="uniform-field reference")
    for axis in axes:
        for trial in jumps:
            axis.axvline(trial, color=".5", ls="--", lw=.8, alpha=.6)
        axis.grid(alpha=.2)
        axis.set_xlabel("physical trial number; dashed lines = reward relocations")
    axes[0].set(ylabel="peak distance to true reward center (deg)", ylim=(0, None), title="Peak accuracy by trial")
    axes[1].set(ylabel=field_label, title="Whole-map reward score by trial" if field_metric == "belief_reward" else "Whole-field shape accuracy by trial")
    _field_limits(axes[1], field_metric)
    axes[1].legend(frameon=False, fontsize=8)
    figure.suptitle(str(session_id)+" — post-trial maps; tied peaks have undefined distance")
    return figure, axes, table


def plot_spatial_after_relocation(diagnostic, *, max_trials=60, min_blocks=1,
                                   field_metric="belief_reward", animal=None, figsize=(14, 4.6)):
    """Average curves aligned to actual jumps, with changing support explicit.

    All relocation blocks contribute, including already-inside blocks. Their
    exclusion applies only to the first-entry latency statistic, not accuracy.
    Each episode stops before the next relocation: trial_in_block resets at
    every center change, rather than accumulating lags from an earlier jump.
    No interpolation, extrapolation or zero-filling of missing trials occurs.
    """
    import matplotlib.pyplot as plt
    field_column, field_label = _field_spec(field_metric)
    if min_blocks < 1 or max_trials is not None and max_trials < 1:
        raise ValueError("min_blocks and max_trials must be positive")
    source = _one_animal(diagnostic["trials"], animal)
    source = source.loc[source.is_relocation].copy()
    if max_trials is not None:
        source = source.loc[source.trial_in_block <= int(max_trials)]
    if source.empty:
        raise ValueError("No reward relocations exist in the analyzed sessions")
    table = source.groupby(["model", "trial_in_block"], sort=False).agg(
        peak_error_deg=("peak_error_deg", "mean"),
        reward_field_overlap=("reward_field_overlap", "mean"),
        reward_field_skill=("reward_field_skill", "mean"),
        reward_weighted_belief_score=("reward_weighted_belief_score", "mean"),
        n_blocks=("block_id", "size"), n_identified_peaks=("peak_identified", "sum"),
    ).reset_index()
    names = _ordered_models(table.model)
    colors = _colors(names)
    figure, axes = plt.subplots(1, 2, figsize=figsize, constrained_layout=True, sharex=True)
    for name in names:
        rows = table.loc[table.model.eq(name) & table.n_blocks.ge(min_blocks)].sort_values("trial_in_block")
        style = _line_style(name, len(rows))
        axes[0].plot(rows.trial_in_block, rows.peak_error_deg, label=LABELS.get(name, name), color=colors[name], **style)
        axes[1].plot(rows.trial_in_block, rows[field_column], label=LABELS.get(name, name), color=colors[name], **style)
    if field_metric == "belief_reward" and "uniform_reward_weighted_score" in source:
        reference = source.drop_duplicates(["session_id", "trial"]).groupby("trial_in_block").uniform_reward_weighted_score.mean()
        axes[1].plot(reference.index, reference.values, color="black", ls="--", lw=1,
                     label="uniform-map reference")
    elif field_metric == "overlap" and "uniform_field_overlap" in source:
        reference = source.drop_duplicates(["session_id", "trial"]).groupby("trial_in_block").uniform_field_overlap.mean()
        axes[1].plot(reference.index, reference.values, color="black", ls="--", lw=1,
                     label="uniform-field reference")
    elif field_metric == "skill":
        axes[1].axhline(0, color="black", ls=":", lw=1, label="uniform-field reference")
    axes[0].set(ylabel="mean peak error (deg)", ylim=(0, None), title="Peak accuracy after relocation")
    axes[1].set(ylabel="mean "+field_label, title="Whole-map reward score after relocation" if field_metric == "belief_reward" else "Whole-field shape accuracy after relocation")
    _field_limits(axes[1], field_metric)
    for axis in axes:
        axis.set_xlabel("trial within new reward block (first affected trial = 1)")
        axis.grid(alpha=.2)
    axes[1].legend(frameon=False, fontsize=8)
    figure.suptitle("Means across observed relocation blocks; contributing counts are in the returned table")
    return figure, axes, table


def plot_spatial_reward_improvement(diagnostic, *, max_trials=60, min_blocks=1,
                                    animal=None, show_start=True, figsize=(9, 4.8)):
    """Paired change from each block's frozen, pre-evidence Reward 0 map.

    Both maps are scored against the SAME new reward Gaussian. Subtraction
    happens within each model/session/block before averaging, not between
    unmatched pooled curves. All relocation blocks contribute, including
    already-inside blocks; adaptation-latency exclusions do not apply here.
    Trial 0 is the frozen baseline, and trials 1+ are observed trial ends.
    The returned counts make changes of contributing blocks explicit.
    """
    import matplotlib.pyplot as plt
    if min_blocks < 1 or max_trials is not None and max_trials < 1:
        raise ValueError("min_blocks and max_trials must be positive")
    source = _one_animal(diagnostic["trials"], animal)
    required = {"block_start_reward_weighted_belief_score", "reward_score_gain_since_block_start"}
    if not required.issubset(source.columns):
        raise ValueError("Frozen-start reward scores are missing. Reload the imports and rerun the spatial analysis cell; no model refitting or saved-fit reload is needed.")
    source = source.loc[source.is_relocation].copy()
    if max_trials is not None:
        source = source.loc[source.trial_in_block <= int(max_trials)]
    if source.empty:
        raise ValueError("No reward relocations exist in the analyzed sessions")
    if show_start:
        starts = source.drop_duplicates(["model", "session_id", "block_id"]).copy()
        starts["trial_in_block"] = 0
        starts["reward_weighted_belief_score"] = starts.block_start_reward_weighted_belief_score
        starts["reward_score_gain_since_block_start"] = 0.
        source = pd.concat([starts, source], ignore_index=True)
    table = source.groupby(["model", "trial_in_block"], sort=False).agg(
        reward_score_gain_since_block_start=("reward_score_gain_since_block_start", "mean"),
        block_start_reward_weighted_belief_score=("block_start_reward_weighted_belief_score", "mean"),
        reward_weighted_belief_score=("reward_weighted_belief_score", "mean"),
        n_blocks=("block_id", "size"),
    ).reset_index()
    names = _ordered_models(table.model)
    table = pd.concat([table.loc[table.model.eq(name)].sort_values("trial_in_block")
                       for name in names], ignore_index=True)
    colors = _colors(names)
    figure, axis = plt.subplots(figsize=figsize, constrained_layout=True)
    for name in names:
        rows = table.loc[table.model.eq(name) & table.n_blocks.ge(min_blocks)].sort_values("trial_in_block")
        axis.plot(rows.trial_in_block, rows.reward_score_gain_since_block_start,
                  label=LABELS.get(name, name), color=colors[name], **_line_style(name, len(rows)))
    axis.axhline(0, color="black", ls="--", lw=1, label="no change from frozen start map")
    axis.set(xlabel="trial within new reward block (0 = pre-evidence start; 1+ = trial ends)",
             ylabel="change in reward-weighted belief score",
             title="Whole-map reward improvement after relocation")
    axis.margins(y=.10)
    axis.grid(alpha=.2)
    axis.legend(frameon=False, fontsize=8)
    figure.suptitle("Each evolving map minus its own frozen start map; both scored against the new landscape")
    return figure, axis, table
