"""Independent rate-mode check: regular versus dead-time Poisson releases.

This imposes a stationary sensory cue and reward history. It is not a closed-loop
task simulation, a reward-model fit, or parameter recovery. PH eta is fixed at
zero (RW equivalence) to isolate credit versus reward-timing consistency.
"""
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

import vlrate
import vlrecover


def prepared(schedule, seed, mode, *, duration=3000., dt=.1, grid_size=21):
    n = int(round(duration/dt))
    axis = vlrate.grid_axis(grid_size, 10.793, mode)
    xx, yy = np.meshgrid(axis, axis)
    grid = np.c_[xx.ravel(), yy.ravel()]
    onset = np.arange(n)*dt
    if schedule == "regular":
        events = np.arange(2.25, duration, 2.25)
    else:
        rng = np.random.default_rng(seed)
        events = np.cumsum(.25+rng.exponential(2., int(duration*2)))
        events = events[events < duration]
    counts = np.zeros(n, dtype=np.int32)
    event_times = np.zeros(n)
    indices = np.floor((events+1e-10)/dt).astype(int)
    assert len(np.unique(indices)) == len(events)
    counts[indices], event_times[indices] = 1, events
    arrays = dict(
        grid=grid, initial_shape=np.full(len(grid), .5), maximum_shape=np.asarray(30.),
        sensory_mean=np.tile([[[-6., 0.], [6., 0.]]], (n, 1, 1)),
        sensory_sd=np.full((n, 2), .75), cue_sd=np.full((n, 2), .75),
        current_state=np.zeros(n, dtype=np.int32), trial_start=np.arange(n) == 0,
        onset=onset, offset=onset+dt, event_count=counts, event_time=event_times,
        initial_reward_rate=np.asarray(1.), eligibility_tau=np.asarray(.9),
        refractory_period=np.asarray(.25), ph_initial_associability=np.asarray(1.),
        ph_outcome_interval=np.asarray(1.), value_scale=np.asarray(1.),
        clip_value_difference=np.asarray(False),
    )
    arrays.update(vlrate.prepared_metadata(grid, {"associative_update": mode}))
    return arrays


def run(output_directory):
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for gain in (.05, .5):
        for mode in ("rate_local", "rate_shared"):
            for schedule, seed in (("regular", 0), ("poisson", 11), ("poisson", 22), ("poisson", 33)):
                started = time.perf_counter()
                arrays = prepared(schedule, seed, mode)
                trace = vlrecover.associative_internal_trace(
                    "pearce_hall", {"alpha": gain, "eta": 0.}, arrays)
                tail = arrays["onset"] >= 1500.
                pre = trace["eligible_duration_pre_reward_sec"]*tail
                post = trace["eligible_duration_post_reward_sec"]*tail
                exposure = float((pre+post).sum())
                predicted_count = float(np.sum(
                    pre*trace["expected_rate_pre_segment_per_s"]
                    +post*trace["expected_rate_post_segment_per_s"]))
                n_events = int((trace["has_reward"] & tail).sum())
                # Regular schedule asymptote under small gain and constant cue.
                length, tau = 2., .9
                end_credit = -np.expm1(-length/tau)
                weighted_asymptote = end_credit/(length-tau*end_credit)
                row = dict(mode=mode, gain=gain, schedule=schedule, seed=seed,
                    duration_sec=3000., tail_from_sec=1500., dt=.1, grid_size=21,
                    n_tail_events=n_events, tail_eligible_sec=exposure,
                    observed_rate=n_events/exposure,
                    mean_predicted_rate=predicted_count/exposure,
                    predicted_over_observed=predicted_count/n_events,
                    regular_credit_weighted_small_gain_limit=weighted_asymptote,
                    clip_l1=float(np.sum(trace["negative_clip_l1"]+trace["positive_clip_l1"])),
                    elapsed_seconds=time.perf_counter()-started)
                rows.append(row)
                pd.DataFrame(rows).to_csv(output_directory/"rate_timing_review.csv", index=False)
                print(json.dumps(row), flush=True)
    result = pd.DataFrame(rows)
    summary = result.groupby(["mode", "gain", "schedule"])[[
        "observed_rate", "mean_predicted_rate", "predicted_over_observed", "clip_l1"
    ]].mean().reset_index()
    summary.to_csv(output_directory/"rate_timing_summary.csv", index=False)
    print(summary.to_string(index=False))
    return result


def timestep_check(output_directory):
    """Regular-schedule credit effect must persist as update steps shrink."""
    rows = []
    for dt in (.1, .025):
        for mode in ("rate_local", "rate_shared"):
            started = time.perf_counter()
            arrays = prepared("regular", 0, mode, dt=dt)
            trace = vlrecover.associative_internal_trace(
                "pearce_hall", {"alpha": .5, "eta": 0.}, arrays)
            tail = arrays["onset"] >= 1500.
            pre = trace["eligible_duration_pre_reward_sec"]*tail
            post = trace["eligible_duration_post_reward_sec"]*tail
            exposure = float((pre+post).sum())
            predicted = np.sum(pre*trace["expected_rate_pre_segment_per_s"]
                               +post*trace["expected_rate_post_segment_per_s"])
            n_events = int((trace["has_reward"] & tail).sum())
            row = dict(mode=mode, gain=.5, dt=dt, observed_rate=n_events/exposure,
                mean_predicted_rate=float(predicted/exposure),
                clip_l1=float(np.sum(trace["negative_clip_l1"]+trace["positive_clip_l1"])),
                elapsed_seconds=time.perf_counter()-started)
            rows.append(row)
            print(json.dumps(row), flush=True)
    pd.DataFrame(rows).to_csv(Path(output_directory)/"rate_timing_convergence.csv", index=False)
    return pd.DataFrame(rows)


def plot_timing_review(output_directory):
    """Summarize count calibration and numerical step convergence."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_directory = Path(output_directory)
    results = pd.read_csv(output_directory/"rate_timing_review.csv")
    convergence = pd.read_csv(output_directory/"rate_timing_convergence.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    colors = {"rate_local": "#4477AA", "rate_shared": "#EE7733"}
    x = np.arange(2)
    for position, mode in enumerate(colors):
        data = results.loc[(results.gain == .5) & (results["mode"] == mode)]
        averages = data.groupby("schedule").predicted_over_observed.mean()
        offset = (position-.5)*.32
        axes[0].bar(x+offset, [averages["poisson"], averages["regular"]], .3,
                    color=colors[mode], label=mode.replace("rate_", ""))
        for index, schedule in enumerate(("poisson", "regular")):
            values = data.loc[data.schedule == schedule, "predicted_over_observed"]
            axes[0].scatter(np.full(len(values), x[index]+offset), values,
                            color="black", s=12, zorder=4)
        selected = convergence.loc[convergence["mode"] == mode].sort_values("dt")
        axes[1].plot(selected.dt, selected.mean_predicted_rate, "o-",
                     color=colors[mode], label=mode.replace("rate_", ""))
    axes[0].axhline(1., color="black", lw=1., linestyle="--")
    axes[0].set(xticks=x, xticklabels=["Poisson + dead time", "Regular + dead time"],
                ylabel="Predicted / observed release count", ylim=(0., 1.65),
                title="Timing changes credit-weighted rate estimates")
    axes[0].legend(frameon=False)
    axes[1].axhline(.5, color="black", linestyle="--", lw=1., label="Observed eligible-time rate")
    limit = float(results.regular_credit_weighted_small_gain_limit.iloc[0])
    axes[1].axhline(limit, color="0.5", linestyle=":", lw=1., label="Credit-weighted small-gain limit")
    axes[1].set(xlabel="Update step (s)", ylabel="Predicted eligible-time rate (1/s)",
                title="Regular-release effect persists at finer steps", ylim=(.45, .80))
    axes[1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(.01, .38))
    fig.suptitle("Stationary cue; gain 0.5; PH eta = 0 (RW); initial rate = 0.5/s")
    fig.text(.5, .015, "Imposed 3000-s histories; tail 1500 s. Poisson: 3 seeds; regular: 1 schedule. Not a learning-parameter recovery.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0., .05, 1., .94))
    fig.savefig(output_directory/"rate_timing_summary.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    run(args.output_dir)
    timestep_check(args.output_dir)
    plot_timing_review(args.output_dir)


