"""Fast, bounded synthetic checks for the systemId conditional-kernel pipeline.

This is an engineering smoke/recovery check, not a simulation of real saccadic
behavior or proof that the real data identify reward effects. All inputs are
known independent two-dimensional increments; the generator deliberately gives
the analysis oracle fixed target identities. Missing native eye segments are
masked, never filled. No MATLAB installation or external data are needed.
"""
from __future__ import annotations

import time as _time

import numpy as np
import pandas as pd

import systemid


def _response_mass(lags, center, width=0.025):
    mass = np.exp(-0.5*((lags-center)/width)**2)
    return mass/mass.sum()


def simulate_kernel_trials(case="null", *, n_trials=20, duration_sec=6.0,
                           seed=903, eye_hz=500, step_hz=20,
                           include_missing_gap=True):
    """Generate known delayed responses to independent target displacements.

    Cases: ``null`` has no proximity effect; ``bias`` adds reward-directed gaze
    independent of motion direction; ``gain_shape`` changes motion gain and
    response timing with pre-input reward proximity. Kernels are smooth,
    positive and unit-integral before applying gain. The eyes are continuous
    synthetic input/output signals, not simulated saccades.
    """
    if case not in {"null", "bias", "gain_shape"}:
        raise ValueError("case must be null, bias, or gain_shape")
    if eye_hz != 500 or eye_hz % step_hz:
        raise ValueError("This check uses 500Hz eye sampling and integer step periods")
    rng = np.random.default_rng(seed)
    trials, truth = [], []
    dt = 1/eye_hz
    native = np.arange(int(round(duration_sec*eye_hz))+1)*dt
    stride = eye_hz//step_hz
    step_indices = np.arange(0, len(native), stride)
    display = native[step_indices]
    lag_samples = np.arange(1, int(0.55*eye_hz)+1)
    lags = lag_samples/eye_hz
    for number in range(1, int(n_trials)+1):
        targets = np.zeros((len(display), 2, 2))
        targets[0] = [[-3., 0.], [3., 0.]]
        increments = rng.normal(0, 0.30, size=(len(display)-1, 2, 2))
        targets[1:] = targets[0]+np.cumsum(increments, axis=0)
        # Context varies independently of random inputs. The same screen
        # positions can therefore have different reward proximity across trials.
        center = np.array([-3., 0.]) if number % 2 else np.array([5., 3.])
        center = center+rng.normal(0, 0.5, 2)
        sigma = 3.5
        scheduled = np.zeros((len(native)+len(lag_samples)+1, 2))
        latent = np.zeros((len(native), 2))
        step_lookup = {int(index): k for k, index in enumerate(step_indices) if k}
        for i in range(1, len(native)):
            latent[i] = latent[i-1]+scheduled[i]
            if i not in step_lookup:
                continue
            k = step_lookup[i]
            pre = targets[k-1]
            proximity = np.exp(-0.5*np.sum((pre-center)**2, axis=1)/sigma**2)
            gain = 0.70 if case != "gain_shape" else 0.40+0.75*proximity[0]
            delay = 0.250 if case != "gain_shape" else 0.335-0.16*proximity[0]
            kernel = _response_mass(lags, delay)
            alt_kernel = _response_mass(lags, 0.30)
            output = increments[k-1, 0]*gain*kernel[:, None]
            output += increments[k-1, 1]*0.15*alt_kernel[:, None]
            if case == "bias":
                direction = center-latent[i-1]
                direction /= max(np.linalg.norm(direction), 1e-12)
                output += 0.14*proximity[0]*direction*kernel[:, None]
            scheduled[i+lag_samples] += output
            truth.append({"trial": number, "input_time": display[k],
                          "p_reference": proximity[0], "gain": gain,
                          "centroid_ms": delay*1000})
        gaze = latent+rng.normal(0, 0.002, latent.shape)
        valid = np.ones(len(native), bool)
        if include_missing_gap and number % 3 == 0:
            valid[(native >= 3.05) & (native <= 3.20)] = False
            gaze[~valid] = np.nan
        trials.append({"session_id": f"synthetic_{case}", "trial": number,
                       "time": native.copy(), "gaze": gaze,
                       "valid": valid, "step_time": display.copy(),
                       "targets": targets, "reward_center": center,
                       "reward_sigma": sigma, "coherence": 0.8, "bg": 1,
                       "bounds": np.array([-40., 40., -40., 40.]),
                       "n_targets": 2, "reward_times": np.array([]),
                       "timing_source": "known synthetic display/eye clock"})
    return {"trials": trials, "truth": pd.DataFrame(truth),
            "case": case, "seed": seed, "eye_hz": eye_hz}


def run_synthetic_validation(*, n_trials=20, duration_sec=6.0, seed=903,
                              n_folds=3, ridge=0.001, verbose=False):
    """Run three bounded smoke tests and return summary, figure and fits.

    Tolerances are prespecified, broad finite-sample checks. A failure should
    trigger inspection, not parameter tuning until green. This checks known
    continuous input/output responses; the saccadic event models have their
    own unit tests and need session-specific detector QA.
    """
    import matplotlib.pyplot as plt
    started = _time.perf_counter()
    results, datasets, checks, scores = {}, {}, [], []
    for case in ("null", "bias", "gain_shape"):
        dataset = simulate_kernel_trials(case, n_trials=n_trials,
                                         duration_sec=duration_sec, seed=seed)
        prepared = systemid.prepare_response_data(
            dataset, reference_source="identity", boundary_margin_deg=0,
            lag_window_sec=0.5, lag_bin_sec=0.05,
            minimum_bin_coverage=0.95, max_eye_gap_sec=0.010)
        fitted = systemid.fit_response_kernels(prepared, n_folds=n_folds,
                                               seed=seed, ridge=ridge,
                                               verbose=verbose)
        results[case], datasets[case] = fitted, dataset
        part = fitted["summary"].copy()
        part.insert(0, "case", case)
        scores.append(part)
        parameters = fitted["parameter_table"].query(
            "model == 'proximity_shape' and role == 'reference'")
        means = parameters.groupby("proximity_level")[["displacement_gain",
                    "positive_response_centroid_ms"]].mean()
        low, high = means.loc["low_proximity"], means.loc["high_proximity"]
        summary = fitted["summary"].set_index("model")
        bias_improvement = 100*(summary.loc["baseline", "sse"]-
                               summary.loc["proximity_bias", "sse"])/summary.loc["baseline", "sse"]
        shape_improvement = 100*(summary.loc["proximity_bias", "sse"]-
                                summary.loc["proximity_shape", "sse"])/summary.loc["proximity_bias", "sse"]
        if case == "null":
            checks.extend([
                {"case": case, "check": "Known 250ms response centroid", "observed": float(means.positive_response_centroid_ms.mean()),
                 "criterion": "200–300 ms", "passed": bool(200 <= means.positive_response_centroid_ms.mean() <= 300)},
                {"case": case, "check": "No large spurious proximity gain", "observed": float(high.displacement_gain-low.displacement_gain),
                 "criterion": "absolute difference < 0.25 deg/deg", "passed": bool(abs(high.displacement_gain-low.displacement_gain) < 0.25)},
                {"case": case, "check": "No substantial held-out proximity benefit", "observed": float(summary.loc["proximity_shape", "sse_improvement_percent_vs_first"]),
                 "criterion": "< 5% SSE improvement", "passed": bool(summary.loc["proximity_shape", "sse_improvement_percent_vs_first"] < 5)},
            ])
        elif case == "bias":
            checks.extend([
                {"case": case, "check": "Additive bias improves held-out prediction", "observed": float(bias_improvement),
                 "criterion": "> 0% SSE improvement", "passed": bool(bias_improvement > 0)},
                {"case": case, "check": "Bias not mistaken for strong kernel modulation", "observed": float(high.displacement_gain-low.displacement_gain),
                 "criterion": "absolute difference < 0.25 deg/deg", "passed": bool(abs(high.displacement_gain-low.displacement_gain) < 0.25)},
            ])
        else:
            checks.extend([
                {"case": case, "check": "Recover positive proximity gain difference", "observed": float(high.displacement_gain-low.displacement_gain),
                 "criterion": "> 0.15 deg/deg", "passed": bool(high.displacement_gain-low.displacement_gain > 0.15)},
                {"case": case, "check": "Recover earlier high-proximity response", "observed": float(high.positive_response_centroid_ms-low.positive_response_centroid_ms),
                 "criterion": "< -30 ms", "passed": bool(high.positive_response_centroid_ms-low.positive_response_centroid_ms < -30)},
                {"case": case, "check": "Shape improves held-out prediction beyond bias", "observed": float(shape_improvement),
                 "criterion": "> 1% SSE improvement", "passed": bool(shape_improvement > 1)},
            ])
        # An input at 2.95s has a 100–150ms bin entirely within a genuine
        # 3.05–3.20s gap. The pre-input sample is observed, so it is retained.
        e = prepared["events"]
        selected = (e.trial % 3 == 0) & np.isclose(e.input_time, 2.95)
        lag = np.flatnonzero(np.isclose(prepared["lag_sec"], 0.125))[0]
        gap_values = prepared["response_velocity"][selected, lag]
        checks.append({"case": case, "check": "Missing-eye response bins stay NaN",
                       "observed": int(np.isfinite(gap_values).sum()),
                       "criterion": "0 finite values in fully missing bins",
                       "passed": bool(len(gap_values) > 0 and not np.any(np.isfinite(gap_values)))})
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    colors = {"low_proximity": "#35618f", "high_proximity": "#d17b20"}
    for column, case in enumerate(("null", "bias", "gain_shape")):
        fitted = results[case]
        table = fitted["kernel_table"].query("model == 'proximity_shape' and role == 'reference'")
        for label in ("low_proximity", "high_proximity"):
            group = table.loc[table.proximity_level == label].groupby("lag_sec").kernel_per_sec.mean()
            axes[0, column].plot(group.index*1000, group.values, color=colors[label], label=label.replace("_", " "))
            p = float(table.loc[table.proximity_level == label, "proximity"].iloc[0])
            gain = 0.7 if case != "gain_shape" else 0.4+0.75*p
            delay = 0.25 if case != "gain_shape" else 0.335-0.16*p
            lag_sec = fitted["prepared"]["lag_sec"]
            truth = _response_mass(lag_sec, delay)*gain/0.05
            axes[0, column].plot(lag_sec*1000, truth, "--", color=colors[label], alpha=0.6)
        axes[0, column].set(title=f"{case}: recovered solid / generating dashed",
                            xlabel="Delay after target step (ms)", ylabel="Reference response (1/s)")
        table = fitted["summary"]
        axes[1, column].bar(table.model.str.replace("proximity_", "", regex=False), table.sse_improvement_percent_vs_first)
        axes[1, column].axhline(0, color="k", lw=0.7)
        axes[1, column].set(ylabel="Held-out SSE improvement vs baseline (%)", title="Whole-trial CV")
        axes[1, column].tick_params(axis="x", rotation=15)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Synthetic continuous input/output smoke check—not a simulation of saccades")
    return {"summary": pd.DataFrame(checks), "figure": fig,
            "model_scores": pd.concat(scores, ignore_index=True),
            "results": results, "datasets": datasets,
            "elapsed_sec": _time.perf_counter()-started,
            "notes": ["Identity references are synthetic oracle labels, not available in real gaze data",
                      "These broad single-seed checks do not establish statistical coverage or causal identifiability",
                      "Dashed curves approximate the generating kernel at fitted proximity quantiles",
                      "Real saccadic data require detector QA and separate event/endpoint validation"]}
