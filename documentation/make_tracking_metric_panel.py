"""Create a visual explainer for CoPs tracking bias and variability metrics.

The geometry mirrors processCoPsEye.m and helpers/computeTrackedBiasMetricsCoPs.m:
each tracked sample is reduced to a gaze-error vector relative to the tracked
target, then projected onto task-relevant axes.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, Rectangle


OUT_DIR = Path(__file__).resolve().parent
PNG_PATH = OUT_DIR / "tracking_bias_variability_panel.png"
SVG_PATH = OUT_DIR / "tracking_bias_variability_panel.svg"


COLORS = {
    "ink": "#1f2933",
    "muted": "#64748b",
    "light": "#d7dee8",
    "target": "#1f77b4",
    "gaze": "#d1495b",
    "peak": "#2a9d8f",
    "center": "#f4a261",
    "specific": "#7a4cc2",
    "variability": "#3d5a80",
    "panel": "#f8fafc",
}


def unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n == 0:
        return v
    return v / n


def add_arrow(ax, start, end, color, lw=2.4, style="-|>", mutation_scale=16, zorder=5):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=mutation_scale,
        linewidth=lw,
        color=color,
        shrinkA=0,
        shrinkB=0,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def add_panel_label(ax, label, title):
    ax.text(
        0.0,
        1.04,
        f"{label}. {title}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=15,
        weight="bold",
        color=COLORS["ink"],
    )


def style_axes(ax):
    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor(COLORS["panel"])
    for spine in ax.spines.values():
        spine.set_color("#cbd5e1")
    ax.tick_params(colors=COLORS["muted"], labelsize=9)
    ax.grid(True, color="#e5eaf0", linewidth=0.8)


def text_box(ax, x, y, lines, width=None, size=10):
    text = "\n".join(lines)
    ax.text(
        x,
        y,
        text,
        ha="left",
        va="top",
        fontsize=size,
        color=COLORS["ink"],
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#d6dee8"),
    )


def covariance_ellipse(points, n_std=1.0):
    cov = np.cov(points.T)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    width, height = 2 * n_std * np.sqrt(vals)
    return width, height, angle


def make_residual_cloud():
    rng = np.random.default_rng(7)
    u_peak = unit([1.0, 0.45])
    u_orth = np.array([-u_peak[1], u_peak[0]])
    samples = (
        rng.normal(0, 18, size=(70, 1)) * u_peak
        + rng.normal(0, 9, size=(70, 1)) * u_orth
        + 33 * u_peak
        + np.array([2.5, -5.0])
    )
    return samples, u_peak


def panel_geometry(ax):
    style_axes(ax)
    add_panel_label(ax, "A", "One tracked sample")
    ax.set_xlim(0, 420)
    ax.set_ylim(0, 300)
    ax.set_xticks([0, 100, 200, 300, 400])
    ax.set_yticks([0, 100, 200, 300])
    ax.set_xlabel("screen x (px)", fontsize=10, color=COLORS["muted"])
    ax.set_ylabel("screen y (px)", fontsize=10, color=COLORS["muted"])

    center = np.array([210, 150])
    target = np.array([130, 105])
    peak = np.array([330, 230])
    gaze = np.array([165, 138])

    ax.add_patch(Rectangle((0, 0), 420, 300, fill=False, edgecolor="#94a3b8", linewidth=1.2))
    ax.scatter(*center, s=90, marker="s", color=COLORS["center"], edgecolor="white", linewidth=1.2, zorder=5)
    ax.scatter(*peak, s=110, marker="*", color=COLORS["peak"], edgecolor="white", linewidth=0.8, zorder=6)
    ax.scatter(*target, s=130, color=COLORS["target"], edgecolor="white", linewidth=1.2, zorder=6)
    ax.scatter(*gaze, s=95, color=COLORS["gaze"], edgecolor="white", linewidth=1.2, zorder=7)

    add_arrow(ax, target, gaze, COLORS["gaze"], lw=2.6)
    add_arrow(ax, target, target + 95 * unit(peak - target), COLORS["peak"], lw=2.1)
    add_arrow(ax, target, target + 70 * unit(center - target), COLORS["center"], lw=2.1)

    ax.text(target[0] - 8, target[1] - 20, "tracked target", ha="right", fontsize=10, color=COLORS["target"])
    ax.text(gaze[0] + 8, gaze[1] + 5, "gaze", fontsize=10, color=COLORS["gaze"])
    ax.text(peak[0] + 8, peak[1] + 4, "Gaussian peak", fontsize=10, color=COLORS["peak"])
    ax.text(center[0] + 8, center[1] - 18, "screen center", fontsize=10, color="#b86521")
    ax.text(140, 143, "error vector e", fontsize=10, color=COLORS["gaze"], rotation=36)

    text_box(
        ax,
        16,
        286,
        [
            "For every tracked sample:",
            "e = gaze - tracked target",
            "then project e onto chosen axes.",
        ],
    )


def panel_bias(ax, samples, u_peak):
    style_axes(ax)
    add_panel_label(ax, "B", "trackBiasPx: signed peakward offset")
    ax.set_xlim(-45, 105)
    ax.set_ylim(-55, 80)
    ax.set_xlabel("target-centered x error (px)", fontsize=10, color=COLORS["muted"])
    ax.set_ylabel("target-centered y error (px)", fontsize=10, color=COLORS["muted"])

    ax.axline((0, 0), u_peak, color=COLORS["peak"], linewidth=2.2, alpha=0.9)
    ax.scatter(samples[:, 0], samples[:, 1], s=30, color=COLORS["gaze"], alpha=0.68, edgecolor="white", linewidth=0.4)
    ax.scatter(0, 0, s=150, color=COLORS["target"], edgecolor="white", linewidth=1.2, zorder=6)
    add_arrow(ax, (0, 0), 86 * u_peak, COLORS["peak"], lw=2.6)

    projections = samples @ u_peak
    for point, proj in zip(samples[::8], projections[::8]):
        foot = proj * u_peak
        ax.plot([point[0], foot[0]], [point[1], foot[1]], color="#9aa7b6", linewidth=0.8, alpha=0.65)

    mean_projection = projections.mean()
    mean_point = mean_projection * u_peak
    add_arrow(ax, (0, 0), mean_point, COLORS["ink"], lw=3.2, mutation_scale=18)
    ax.scatter(*mean_point, s=90, color=COLORS["ink"], edgecolor="white", linewidth=1.0, zorder=7)
    ax.text(mean_point[0] + 5, mean_point[1] + 2, "mean projection", fontsize=10, color=COLORS["ink"])
    ax.text(54, 52, "positive = gaze is\nshifted toward peak", fontsize=10, color=COLORS["peak"])

    text_box(
        ax,
        -40,
        74,
        [
            r"$u_{peak}$ = unit(target -> peak)",
            r"$trackBiasPx = mean(e_i \cdot u_{peak,i})$",
        ],
    )


def panel_variability(ax, samples, u_peak):
    style_axes(ax)
    add_panel_label(ax, "C", "trackVariabilityPx: spread after removing bias")
    ax.set_xlim(-45, 105)
    ax.set_ylim(-55, 80)
    ax.set_xlabel("target-centered x error (px)", fontsize=10, color=COLORS["muted"])
    ax.set_ylabel("target-centered y error (px)", fontsize=10, color=COLORS["muted"])

    mean_err = samples.mean(axis=0)
    centered = samples - mean_err
    width, height, angle = covariance_ellipse(samples, n_std=1.6)

    ax.scatter(samples[:, 0], samples[:, 1], s=30, color=COLORS["gaze"], alpha=0.64, edgecolor="white", linewidth=0.4)
    ax.scatter(0, 0, s=150, color=COLORS["target"], edgecolor="white", linewidth=1.2, zorder=6)
    ax.scatter(*mean_err, s=120, color=COLORS["variability"], edgecolor="white", linewidth=1.0, zorder=7)
    ax.add_patch(
        Ellipse(
            mean_err,
            width=width,
            height=height,
            angle=angle,
            facecolor="none",
            edgecolor=COLORS["variability"],
            linewidth=2.4,
            linestyle="-",
        )
    )

    for point in samples[::10]:
        add_arrow(ax, mean_err, point, COLORS["variability"], lw=1.2, mutation_scale=8, zorder=4)

    variability = np.sqrt(np.mean(np.sum(centered**2, axis=1)))
    ax.text(mean_err[0] + 5, mean_err[1] - 7, "mean error", fontsize=10, color=COLORS["variability"])
    ax.text(33, -43, f"schematic value: {variability:.1f} px", fontsize=10, color=COLORS["variability"])

    text_box(
        ax,
        -40,
        74,
        [
            r"$\bar{e}$ = mean error vector",
            r"$trackVariabilityPx = sqrt(mean(||e_i-\bar{e}||^2))$",
            "Large when tracking is noisy, even if bias is small.",
        ],
        size=9.6,
    )


def panel_components(ax):
    style_axes(ax)
    add_panel_label(ax, "D", "Separating peak from center")
    ax.set_xlim(-35, 115)
    ax.set_ylim(-58, 84)
    ax.set_xlabel("target-centered x error (px)", fontsize=10, color=COLORS["muted"])
    ax.set_ylabel("target-centered y error (px)", fontsize=10, color=COLORS["muted"])

    target = np.array([0.0, 0.0])
    u_peak = unit([1.0, 0.55])
    u_center = unit([1.0, -0.15])
    u_specific = unit(u_peak - np.dot(u_peak, u_center) * u_center)
    gaze_error = np.array([47.0, 18.0])

    ax.scatter(*target, s=150, color=COLORS["target"], edgecolor="white", linewidth=1.2, zorder=6)
    ax.add_patch(Circle(target, 7, facecolor="none", edgecolor=COLORS["target"], linewidth=1.7))
    add_arrow(ax, target, 92 * u_peak, COLORS["peak"], lw=2.7)
    add_arrow(ax, target, 83 * u_center, COLORS["center"], lw=2.7)
    add_arrow(ax, target, 49 * u_specific, COLORS["specific"], lw=2.7)
    add_arrow(ax, target, gaze_error, COLORS["gaze"], lw=3.0, mutation_scale=18)

    ax.scatter(*gaze_error, s=90, color=COLORS["gaze"], edgecolor="white", linewidth=1.0, zorder=7)

    for label, vec, color, offset in [
        ("u_peak", u_peak, COLORS["peak"], (2, 5)),
        ("u_center", u_center, COLORS["center"], (3, -12)),
        ("u_peak-specific", u_specific, COLORS["specific"], (2, 4)),
    ]:
        p = 70 * vec
        ax.text(p[0] + offset[0], p[1] + offset[1], label, fontsize=10, color=color)

    proj_center = np.dot(gaze_error, u_center) * u_center
    proj_peak = np.dot(gaze_error, u_peak) * u_peak
    proj_specific = np.dot(gaze_error, u_specific) * u_specific
    ax.plot([gaze_error[0], proj_center[0]], [gaze_error[1], proj_center[1]], color=COLORS["center"], alpha=0.55, linewidth=1.1)
    ax.plot([gaze_error[0], proj_peak[0]], [gaze_error[1], proj_peak[1]], color=COLORS["peak"], alpha=0.55, linewidth=1.1)
    ax.plot([gaze_error[0], proj_specific[0]], [gaze_error[1], proj_specific[1]], color=COLORS["specific"], alpha=0.55, linewidth=1.1)

    text_box(
        ax,
        -30,
        79,
        [
            r"$trackScreenCenterBiasPx = mean(e_i \cdot u_{center,i})$",
            r"$trackGaussSpecificBiasPx = mean(e_i \cdot u_{specific,i})$",
            r"$u_{specific}$ removes the center component",
            "from the target-to-peak axis.",
        ],
        size=9.3,
    )


def main():
    samples, u_peak = make_residual_cloud()

    fig = plt.figure(figsize=(15.8, 10.0), facecolor="white", constrained_layout=False)
    gs = fig.add_gridspec(
        2,
        2,
        left=0.055,
        right=0.985,
        top=0.875,
        bottom=0.105,
        wspace=0.16,
        hspace=0.32,
    )

    panel_geometry(fig.add_subplot(gs[0, 0]))
    panel_bias(fig.add_subplot(gs[0, 1]), samples, u_peak)
    panel_variability(fig.add_subplot(gs[1, 0]), samples, u_peak)
    panel_components(fig.add_subplot(gs[1, 1]))

    fig.suptitle(
        "Visual interpretation of CoPs tracking bias and variability metrics",
        fontsize=20,
        weight="bold",
        color=COLORS["ink"],
        y=0.965,
    )
    fig.text(
        0.5,
        0.035,
        "Schematic only. The analysis computes these quantities over tracked samples, optionally split by distance from the Gaussian peak or early/late tracking phase.",
        ha="center",
        va="bottom",
        fontsize=10.5,
        color=COLORS["muted"],
    )

    fig.savefig(PNG_PATH, dpi=200)
    fig.savefig(SVG_PATH)
    print(f"Wrote {PNG_PATH}")
    print(f"Wrote {SVG_PATH}")


if __name__ == "__main__":
    main()
