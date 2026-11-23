"""Interactive geometric visualization for tracking-bias regressions."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import ipywidgets as widgets
from IPython.display import display


MODEL_SPECS = {
    "gauss_specific": {
        "title": "Gaussian-specific tracking bias",
        "outcome": "trackGaussSpecificBiasDeg",
        "predictors": ("trackD", "untrackD", "tsep"),
        "defaults": {"intercept": 0.0, "trackD": 0.03, "untrackD": -0.01, "tsep": 0.02},
    },
    "direct": {
        "title": "Direct reward-axis tracking bias",
        "outcome": "trackBiasDeg",
        "predictors": ("trackD", "untrackD", "tsep", "otherProj", "centerProj"),
        "defaults": {
            "intercept": 0.0,
            "trackD": 0.04,
            "untrackD": -0.01,
            "tsep": 0.0,
            "otherProj": 0.03,
            "centerProj": 0.03,
        },
    },
}


def geometry(points):
    """Return the geometric regressors used by the two visualized models."""
    tracked = points["tracked"]
    other = points["untracked"]
    reward = points["reward"]
    center = np.zeros(2)

    reward_vector = reward - tracked
    track_d = float(np.linalg.norm(reward_vector))
    u_reward = reward_vector / track_d if track_d > 1e-9 else np.array([np.nan, np.nan])
    other_vector = other - tracked
    center_vector = center - tracked

    values = {
        "trackD": track_d,
        "untrackD": float(np.linalg.norm(reward - other)),
        "tsep": float(np.linalg.norm(other_vector)),
        "otherProj": float(np.dot(other_vector, u_reward)),
        "centerProj": float(np.dot(center_vector, u_reward)),
    }
    return values, u_reward


def _gauss_specific_axis(points, u_reward):
    """Reward direction after removing its screen-center component."""
    center_vector = -points["tracked"]
    center_distance = np.linalg.norm(center_vector)
    if center_distance <= 1e-9 or not np.all(np.isfinite(u_reward)):
        return np.array([np.nan, np.nan])
    u_center = center_vector / center_distance
    residual = u_reward - np.dot(u_reward, u_center) * u_center
    residual_length = np.linalg.norm(residual)
    if residual_length <= 1e-6:
        return np.array([np.nan, np.nan])
    return residual / residual_length


class TrackBiasExplorer:
    """Draggable target/reward geometry linked to a linear bias model."""

    def __init__(
        self, model="direct", coefficients=None, scale="within_z", within_sds=None,
        xlim=(-14, 14), ylim=(-10, 10), min_reward_axis_distance=0.25,
        cap_bias_to_trackD=True,
    ):
        if model not in MODEL_SPECS:
            raise ValueError(f"model must be one of {tuple(MODEL_SPECS)}")
        self.model = model
        self.spec = MODEL_SPECS[model]
        if scale not in {"within_z", "raw"}:
            raise ValueError("scale must be 'within_z' or 'raw'")
        self.scale = scale
        self.min_reward_axis_distance = float(min_reward_axis_distance)
        if not np.isfinite(self.min_reward_axis_distance) or self.min_reward_axis_distance < 0:
            raise ValueError("min_reward_axis_distance must be finite and nonnegative")
        self.cap_bias_to_trackD = bool(cap_bias_to_trackD)
        self.xlim = tuple(xlim)
        self.ylim = tuple(ylim)
        self.initial_points = {
            "tracked": np.array([-2.5, -0.5], dtype=float),
            "untracked": np.array([2.5, 0.7], dtype=float),
            "reward": np.array([-7.0, 5.0], dtype=float),
        }
        self.points = {name: value.copy() for name, value in self.initial_points.items()}
        self.dragging = None

        defaults = dict(self.spec["defaults"])
        if coefficients:
            unknown = set(coefficients) - set(defaults)
            if unknown:
                raise ValueError(f"Unknown coefficients: {sorted(unknown)}")
            defaults.update(coefficients)
        self.controls = {
            name: widgets.FloatText(
                value=float(value), description=name,
                style={"description_width": "92px"},
                layout=widgets.Layout(width="205px"),
            )
            for name, value in defaults.items()
        }
        for control in self.controls.values():
            control.observe(self._coefficient_changed, names="value")

        supplied_sds = {} if within_sds is None else dict(within_sds)
        unknown_sds = set(supplied_sds) - set(self.spec["predictors"])
        if unknown_sds:
            raise ValueError(f"Unknown within-SD predictors: {sorted(unknown_sds)}")
        self.within_sd_controls = {
            name: widgets.FloatText(
                value=float(supplied_sds.get(name, 1.0)),
                description=f"SD({name})",
                style={"description_width": "92px"},
                layout=widgets.Layout(width="205px"),
            )
            for name in self.spec["predictors"]
        }
        for control in self.within_sd_controls.values():
            control.observe(self._coefficient_changed, names="value")

        self.readout = widgets.HTML()
        self.reset_button = widgets.Button(description="Reset geometry")
        self.reset_button.on_click(self._reset)
        self._build_figure()

    def _build_figure(self):
        with plt.ioff():
            self.figure, self.axis = plt.subplots(figsize=(7.2, 5.5), constrained_layout=True)
        self.axis.set_xlim(self.xlim)
        self.axis.set_ylim(self.ylim)
        self.axis.set_aspect("equal", adjustable="box")
        self.axis.set_xlabel("Horizontal position (deg)")
        self.axis.set_ylabel("Vertical position (deg)")
        self.axis.set_title(self.spec["title"])
        self.axis.grid(alpha=0.18)

        self.reward_line, = self.axis.plot([], [], color="0.45", lw=1.2, ls="--", label="reward axis")
        self.bias_line, = self.axis.plot([], [], color="purple", lw=2.0, label="predicted bias")
        self.axis.plot(0, 0, marker="+", color="black", ms=14, mew=2, ls="none", label="screen center")
        self.tracked_artist, = self.axis.plot([], [], "o", color="#0072B2", ms=13, label="tracked target")
        self.untracked_artist, = self.axis.plot([], [], "o", color="#E69F00", ms=13, label="untracked target")
        self.reward_artist, = self.axis.plot([], [], "x", color="#D55E00", ms=13, mew=2.5, label="reward")

        self.eye_outer = Ellipse((0, 0), 0.75, 0.43, facecolor="white", edgecolor="black", lw=1.5, zorder=7)
        self.eye_pupil = Ellipse((0, 0), 0.18, 0.23, facecolor="black", edgecolor="black", zorder=8)
        self.axis.add_patch(self.eye_outer)
        self.axis.add_patch(self.eye_pupil)
        self.axis.legend(loc="upper right", fontsize=8)

        self.figure.canvas.mpl_connect("button_press_event", self._press)
        self.figure.canvas.mpl_connect("motion_notify_event", self._motion)
        self.figure.canvas.mpl_connect("button_release_event", self._release)
        if hasattr(self.figure.canvas, "header_visible"):
            self.figure.canvas.header_visible = False
        if hasattr(self.figure.canvas, "toolbar_position"):
            self.figure.canvas.toolbar_position = "bottom"
        self._update()

    def coefficients(self):
        return {name: float(control.value) for name, control in self.controls.items()}

    def within_sds(self):
        return {name: float(control.value) for name, control in self.within_sd_controls.items()}

    def prediction(self):
        values, u_reward = geometry(self.points)
        coefs = self.coefficients()
        if self.scale == "within_z":
            reference_values, _ = geometry(self.initial_points)
            within_sds = self.within_sds()
            model_values = {
                name: (values[name] - reference_values[name]) / within_sds[name]
                if np.isfinite(within_sds[name]) and within_sds[name] > 0 else np.nan
                for name in self.spec["predictors"]
            }
        else:
            model_values = values
        predicted_bias = coefs["intercept"] + sum(
            coefs[name] * model_values[name] for name in self.spec["predictors"]
        )
        if self.model == "gauss_specific":
            axis = _gauss_specific_axis(self.points, u_reward)
        else:
            axis = u_reward
        if values["trackD"] < self.min_reward_axis_distance:
            axis = np.array([np.nan, np.nan])
        plotted_bias = predicted_bias
        if self.cap_bias_to_trackD and np.isfinite(predicted_bias):
            plotted_bias = min(predicted_bias, values["trackD"])
        gaze = self.points["tracked"] + plotted_bias * axis
        return values, model_values, predicted_bias, axis, gaze

    def _update(self):
        values, model_values, predicted_bias, bias_axis, gaze = self.prediction()
        tracked = self.points["tracked"]
        self.tracked_artist.set_data([tracked[0]], [tracked[1]])
        untracked = self.points["untracked"]
        self.untracked_artist.set_data([untracked[0]], [untracked[1]])
        reward = self.points["reward"]
        self.reward_artist.set_data([reward[0]], [reward[1]])
        self.reward_line.set_data([tracked[0], reward[0]], [tracked[1], reward[1]])

        valid = np.all(np.isfinite(gaze))
        self.eye_outer.set_visible(valid)
        self.eye_pupil.set_visible(valid)
        self.bias_line.set_visible(valid)
        if valid:
            self.eye_outer.center = tuple(gaze)
            self.eye_pupil.center = tuple(gaze)
            self.bias_line.set_data([tracked[0], gaze[0]], [tracked[1], gaze[1]])
            warning = ""
        else:
            if values["trackD"] < self.min_reward_axis_distance:
                warning = (
                    "<br><b>Bias undefined:</b> the tracked target is too close to reward "
                    "to define a stable reward direction."
                )
            else:
                warning = "<br><b>Bias axis undefined:</b> reward and center directions are collinear."

        fields = " &nbsp; ".join(f"{name}={value:.2f}°" for name, value in values.items())
        if self.scale == "within_z":
            transformed = " &nbsp; ".join(
                f"Δz({name})={model_values[name]:+.2f}" for name in self.spec["predictors"]
            )
            scale_note = (
                f"<br><b>Change from initial geometry:</b> {transformed}"
                "<br><span style='color:#666'>The intercept is treated as bias at the initial geometry.</span>"
            )
        else:
            scale_note = "<br><b>Scale:</b> raw predictors in degrees"
        if values["trackD"] < self.min_reward_axis_distance:
            bias_text = "undefined"
        else:
            bias_text = f"{predicted_bias:+.3f}°"
            if np.isfinite(predicted_bias) and predicted_bias > values["trackD"]:
                if predicted_bias > values["trackD"] and self.cap_bias_to_trackD:
                    warning += (
                        f"<br><b>Plot capped:</b> the uncapped model estimate is "
                        f"{predicted_bias:+.3f}°, but the displayed eye is capped at "
                        f"trackD={values['trackD']:.3f}°."
                    )
                else:
                    warning += (
                        "<br><b>Overshoot:</b> the unconstrained linear prediction extends "
                        "past reward along the reward axis."
                    )
        self.readout.value = (
            f"<b>Current geometry:</b> {fields}"
            f" &nbsp; | &nbsp; <b>Current bias:</b> {bias_text}"
            f"{scale_note}{warning}"
        )
        self.figure.canvas.draw_idle()

    def _nearest_draggable(self, event):
        if event.inaxes is not self.axis or event.xdata is None or event.ydata is None:
            return None
        cursor = np.array([event.xdata, event.ydata])
        span = min(self.xlim[1] - self.xlim[0], self.ylim[1] - self.ylim[0])
        threshold = 0.045 * span
        distances = {name: np.linalg.norm(cursor - point) for name, point in self.points.items()}
        name = min(distances, key=distances.get)
        return name if distances[name] <= threshold else None

    def _press(self, event):
        if event.button == 1:
            self.dragging = self._nearest_draggable(event)

    def _motion(self, event):
        if self.dragging is None or event.inaxes is not self.axis:
            return
        if event.xdata is None or event.ydata is None:
            return
        self.points[self.dragging] = np.array([
            np.clip(event.xdata, *self.xlim),
            np.clip(event.ydata, *self.ylim),
        ])
        self._update()

    def _release(self, _event):
        self.dragging = None

    def _coefficient_changed(self, _change):
        self._update()

    def _reset(self, _button):
        self.points = {name: value.copy() for name, value in self.initial_points.items()}
        self._update()

    def show(self):
        controls = [
            widgets.HTML(f"<b>Coefficients for {self.spec['outcome']}</b>"),
            *self.controls.values(),
        ]
        if self.scale == "within_z":
            controls.extend([
                widgets.HTML("<b>Pooled SDs of within predictors</b>"),
                *self.within_sd_controls.values(),
            ])
        controls.append(self.reset_button)
        coefficient_box = widgets.VBox(controls)
        display(widgets.HBox([coefficient_box, self.figure.canvas]), self.readout)
        return self


def show_track_model(model="direct", coefficients=None, **kwargs):
    """Create and display one draggable tracking-bias model explorer."""
    return TrackBiasExplorer(model=model, coefficients=coefficients, **kwargs).show()


class StaticAttractorExplorer:
    """Draggable convex combination of tracked, other, reward, and center."""

    def __init__(self, weights, xlim=(-14, 14), ylim=(-10, 10)):
        if isinstance(weights, dict) and "fits" in weights:
            weights = weights["fits"]["full"]["weight_lookup"]
        self.names = ("tracked", "other", "reward", "center")
        supplied = {name: float(dict(weights).get(name, 0.0)) for name in self.names}
        if any(not np.isfinite(value) or value < 0 for value in supplied.values()):
            raise ValueError("Static attraction weights must be finite and nonnegative")
        if sum(supplied.values()) <= 0:
            raise ValueError("At least one static attraction weight must be positive")
        self.weight_controls = {
            name: widgets.FloatText(
                value=value, description=name,
                style={"description_width": "82px"},
                layout=widgets.Layout(width="195px"),
            )
            for name, value in supplied.items()
        }
        for control in self.weight_controls.values():
            control.observe(self._changed, names="value")
        self.xlim, self.ylim = tuple(xlim), tuple(ylim)
        self.initial_points = {
            "tracked": np.array([-2.5, -0.5], float),
            "other": np.array([2.5, 0.7], float),
            "reward": np.array([-7.0, 5.0], float),
            "center": np.zeros(2),
        }
        self.points = {name: value.copy() for name, value in self.initial_points.items()}
        self.dragging = None
        self.readout = widgets.HTML()
        self.reset_button = widgets.Button(description="Reset geometry")
        self.reset_button.on_click(self._reset)
        self._build()

    def weights(self):
        raw = np.array([self.weight_controls[name].value for name in self.names], float)
        if np.any(~np.isfinite(raw)) or np.any(raw < 0) or np.sum(raw) <= 0:
            return np.full(len(raw), np.nan)
        return raw / np.sum(raw)

    def gaze(self):
        weights = self.weights()
        locations = np.stack([self.points[name] for name in self.names])
        return weights @ locations

    def _build(self):
        with plt.ioff():
            self.figure, self.axis = plt.subplots(figsize=(7.2, 5.5), constrained_layout=True)
        self.axis.set(xlim=self.xlim, ylim=self.ylim,
                      xlabel="Horizontal position (deg)", ylabel="Vertical position (deg)")
        self.axis.set_aspect("equal", adjustable="box")
        self.axis.set_title("Static convex-attractor prediction")
        self.axis.grid(alpha=0.18)
        self.artists = {
            "tracked": self.axis.plot([], [], "o", color="#0072B2", ms=13, label="tracked target")[0],
            "other": self.axis.plot([], [], "o", color="#E69F00", ms=13, label="other target")[0],
            "reward": self.axis.plot([], [], "x", color="#D55E00", ms=13, mew=2.5, label="reward")[0],
        }
        self.axis.plot(0, 0, "+", color="black", ms=14, mew=2, label="screen center")
        self.link_lines = {
            name: self.axis.plot([], [], lw=1.2, alpha=0.45)[0]
            for name in self.names
        }
        self.eye_outer = Ellipse((0, 0), .75, .43, facecolor="white", edgecolor="black", lw=1.5, zorder=7)
        self.eye_pupil = Ellipse((0, 0), .18, .23, facecolor="black", edgecolor="black", zorder=8)
        self.axis.add_patch(self.eye_outer); self.axis.add_patch(self.eye_pupil)
        self.axis.legend(loc="upper right", fontsize=8)
        self.figure.canvas.mpl_connect("button_press_event", self._press)
        self.figure.canvas.mpl_connect("motion_notify_event", self._motion)
        self.figure.canvas.mpl_connect("button_release_event", self._release)
        if hasattr(self.figure.canvas, "header_visible"):
            self.figure.canvas.header_visible = False
        if hasattr(self.figure.canvas, "toolbar_position"):
            self.figure.canvas.toolbar_position = "bottom"
        self._update()

    def _update(self):
        for name, artist in self.artists.items():
            point = self.points[name]
            artist.set_data([point[0]], [point[1]])
        gaze = self.gaze()
        valid = np.all(np.isfinite(gaze))
        self.eye_outer.set_visible(valid); self.eye_pupil.set_visible(valid)
        for name, line in self.link_lines.items():
            line.set_visible(valid)
            if valid:
                point = self.points[name]
                line.set_data([gaze[0], point[0]], [gaze[1], point[1]])
        if valid:
            self.eye_outer.center = tuple(gaze); self.eye_pupil.center = tuple(gaze)
            weights = self.weights()
            self.readout.value = " &nbsp; | &nbsp; ".join(
                f"<b>{name}</b>={value:.3f}" for name, value in zip(self.names, weights)
            ) + f"<br><b>Predicted gaze:</b> x={gaze[0]:+.3f}°, y={gaze[1]:+.3f}°"
        else:
            self.readout.value = "<b>Weights must be nonnegative and have a positive sum.</b>"
        self.figure.canvas.draw_idle()

    def _nearest(self, event):
        if event.inaxes is not self.axis or event.xdata is None or event.ydata is None:
            return None
        cursor = np.array([event.xdata, event.ydata])
        distances = {name: np.linalg.norm(cursor - self.points[name]) for name in ("tracked", "other", "reward")}
        name = min(distances, key=distances.get)
        threshold = .045 * min(self.xlim[1] - self.xlim[0], self.ylim[1] - self.ylim[0])
        return name if distances[name] <= threshold else None

    def _press(self, event):
        if event.button == 1:
            self.dragging = self._nearest(event)

    def _motion(self, event):
        if self.dragging is None or event.inaxes is not self.axis or event.xdata is None:
            return
        self.points[self.dragging] = np.array([
            np.clip(event.xdata, *self.xlim), np.clip(event.ydata, *self.ylim)
        ])
        self._update()

    def _release(self, _event):
        self.dragging = None

    def _changed(self, _change):
        self._update()

    def _reset(self, _button):
        self.points = {name: value.copy() for name, value in self.initial_points.items()}
        self._update()

    def show(self):
        controls = widgets.VBox([
            widgets.HTML("<b>Attraction weights</b>"),
            *self.weight_controls.values(), self.reset_button,
        ])
        display(widgets.HBox([controls, self.figure.canvas]), self.readout)
        return self


def show_static_attractor(weights, **kwargs):
    """Display a draggable static convex-attractor model."""
    return StaticAttractorExplorer(weights, **kwargs).show()


class DistanceAttractorExplorer(StaticAttractorExplorer):
    """Draggable linear distance-dependent convex-attractor prediction."""

    def __init__(self, model, model_name="linear_distance", **kwargs):
        fit = model["fits"][model_name] if isinstance(model, dict) and "fits" in model else model
        if not fit.get("fit_distance", False):
            raise ValueError("DistanceAttractorExplorer requires a linear-distance fit")
        self.distance_fit = fit
        self.active_attractors = tuple(fit["active_attractors"])
        lookup = fit["parameter_lookup"]
        self.alpha_controls = {
            name: widgets.FloatSlider(
                value=float(lookup[f"alpha_{name}"]), min=-12, max=12, step=.02,
                description=f"alpha {name}", continuous_update=False,
                style={"description_width": "105px"},
                layout=widgets.Layout(width="270px"),
            ) for name in self.active_attractors
        }
        self.beta_controls = {
            name: widgets.FloatSlider(
                value=float(lookup[f"beta_distance_{name}_per_deg"]),
                min=-2, max=2, step=.005,
                description=f"beta {name}", continuous_update=False,
                style={"description_width": "105px"},
                layout=widgets.Layout(width="270px"),
            ) for name in self.active_attractors
        }
        typical = fit["typical_weights"].set_index("attractor")["weight"].to_dict()
        super().__init__(typical, **kwargs)
        for control in (*self.alpha_controls.values(), *self.beta_controls.values()):
            control.observe(self._changed, names="value")
        self.axis.set_title("Linear distance-dependent attractor prediction")
        self._update()

    def weights(self):
        logits = {"tracked": 0.0, "other": -np.inf, "reward": -np.inf, "center": -np.inf}
        tracked = self.points["tracked"]
        for name in self.active_attractors:
            distance = float(np.linalg.norm(self.points[name] - tracked))
            centered_distance = distance - float(self.distance_fit["distance_centers"][name])
            logits[name] = (
                float(self.alpha_controls[name].value)
                + float(self.beta_controls[name].value) * centered_distance
            )
        values = np.asarray([logits[name] for name in self.names], float)
        values -= np.max(values)
        weights = np.exp(values)
        return weights / np.sum(weights)

    def _update(self):
        super()._update()
        if not hasattr(self, "alpha_controls"):
            return
        distances = {
            name: np.linalg.norm(self.points[name] - self.points["tracked"])
            for name in self.active_attractors
        }
        self.readout.value += "<br>" + " &nbsp; | &nbsp; ".join(
            f"<b>d({name})</b>={distance:.2f} deg"
            for name, distance in distances.items()
        )

    def show(self):
        controls = widgets.VBox([
            widgets.HTML("<b>Baseline log-weights</b>"),
            *self.alpha_controls.values(),
            widgets.HTML("<b>Distance slopes (per deg)</b>"),
            *self.beta_controls.values(),
            self.reset_button,
        ])
        display(widgets.HBox([controls, self.figure.canvas]), self.readout)
        return self


def show_distance_attractor(model, model_name="linear_distance", **kwargs):
    """Display a draggable linear distance-dependent attractor model."""
    return DistanceAttractorExplorer(model, model_name=model_name, **kwargs).show()


class DynamicAttractorExplorer:
    """Draggable dynamic endpoint prediction for alternative distance forms."""

    def __init__(self, fit, xlim=(-14, 14), ylim=(-10, 10)):
        if fit.get("schema") != "dynamic-attractor-explorer-fit-v1":
            raise ValueError(
                "Use attract_lm.two_stage_dynamic_attractor_explorer_fit "
                "to prepare the selected two-stage model"
            )
        self.fit = fit
        self.form = str(fit["form"])
        if self.form not in {"constant", "linear", "log", "saturating"}:
            raise ValueError(
                "The dynamic explorer supports constant, linear, log, and "
                "saturating models"
            )
        self.active_attractors = tuple(fit["active_attractors"])
        self.lookup = dict(fit["parameter_lookup"])
        self.xlim, self.ylim = tuple(xlim), tuple(ylim)
        self.initial_points = {
            "start": np.array([0.0, -2.0]),
            "tracked": np.array([-2.5, -0.5]),
            "other": np.array([2.5, 0.7]),
            "target1": np.array([-2.5, -0.5]),
            "target2": np.array([2.5, 0.7]),
            "reward": np.array([-7.0, 5.0]),
            "center": np.zeros(2),
        }
        self.points = {
            name: point.copy() for name, point in self.initial_points.items()
        }
        self.alpha_controls = {
            name: widgets.FloatSlider(
                value=float(self.lookup[f"alpha_{name}"]),
                min=-12, max=12, step=.02,
                description=f"alpha {name}", continuous_update=False,
                style={"description_width": "110px"},
                layout=widgets.Layout(width="285px"),
            ) for name in self.active_attractors
        }
        beta_prefix = {
            "linear": "beta_linear_per_deg_",
            "log": "beta_log1p_distance_",
            "saturating": "beta_saturating_",
        }.get(self.form)
        self.beta_controls = {
            name: widgets.FloatSlider(
                value=float(self.lookup[f"{beta_prefix}{name}"]),
                min=-2, max=2, step=.005,
                description=f"beta {name}", continuous_update=False,
                style={"description_width": "110px"},
                layout=widgets.Layout(width="285px"),
            ) for name in self.active_attractors
        } if beta_prefix is not None else {}
        for control in (*self.alpha_controls.values(), *self.beta_controls.values()):
            control.observe(self._changed, names="value")
        self.readout = widgets.HTML()
        self.reset_button = widgets.Button(description="Reset geometry")
        self.reset_button.on_click(self._reset)
        self.dragging = None
        self._build()

    def _distance_features(self):
        distances = np.asarray([
            np.linalg.norm(self.points[name] - self.points["start"])
            for name in self.active_attractors
        ], float)
        info = self.fit["basis_info"]
        if self.form == "constant":
            feature = np.zeros(len(distances), float)
        elif self.form == "linear":
            feature = distances - np.asarray(info["center"], float)
        elif self.form == "log":
            feature = np.log1p(distances) - np.asarray(info["center"], float)
        else:
            feature = (
                np.tanh(
                    (distances - np.asarray(info["center"], float))
                    / np.asarray(info["scale"], float)
                )
                - np.asarray(info["feature_center"], float)
            )
        return distances, feature

    def weights(self):
        _, feature = self._distance_features()
        active_logits = np.asarray([
            self.alpha_controls[name].value
            + (
                self.beta_controls[name].value * feature[index]
                if name in self.beta_controls else 0.0
            )
            for index, name in enumerate(self.active_attractors)
        ], float)
        logits = np.r_[0.0, active_logits]
        logits -= np.max(logits)
        weights = np.exp(logits)
        return weights / weights.sum()

    def endpoint(self):
        locations = np.stack([
            self.points["start"],
            *(self.points[name] for name in self.active_attractors),
        ])
        return self.weights() @ locations

    def _build(self):
        with plt.ioff():
            self.figure, self.axis = plt.subplots(
                figsize=(7.2, 5.5), constrained_layout=True
            )
        self.axis.set(
            xlim=self.xlim, ylim=self.ylim,
            xlabel="Horizontal position (deg)",
            ylabel="Vertical position (deg)",
        )
        self.axis.set_aspect("equal", adjustable="box")
        self.axis.set_title(
            f"{self.form.capitalize()} dynamic-attractor prediction"
        )
        self.axis.grid(alpha=.18)
        styles = {
            "start": dict(marker="o", color="black", ms=10,
                          markerfacecolor="white", mew=2,
                          label="pre-saccadic gaze"),
            "tracked": dict(marker="o", color="#0072B2", ms=13,
                            label="tracked target"),
            "other": dict(marker="o", color="#E69F00", ms=13,
                          label="other target"),
            "target1": dict(marker="o", color="#0072B2", ms=13,
                            label="target 1"),
            "target2": dict(marker="o", color="#E69F00", ms=13,
                            label="target 2"),
            "reward": dict(marker="x", color="#D55E00", ms=13, mew=2.5,
                           label="reward"),
            "center": dict(marker="+", color="black", ms=14, mew=2,
                           label="screen center"),
        }
        visible_names = ("start",) + self.active_attractors
        self.artists = {
            name: self.axis.plot([], [], linestyle="none", **styles[name])[0]
            for name in visible_names
        }
        self.link_lines = {
            name: self.axis.plot([], [], lw=1.2, alpha=.45)[0]
            for name in visible_names
        }
        self.eye_outer = Ellipse(
            (0, 0), .75, .43, facecolor="white", edgecolor="black",
            lw=1.5, zorder=7,
        )
        self.eye_pupil = Ellipse(
            (0, 0), .18, .23, facecolor="black", edgecolor="black", zorder=8,
        )
        self.axis.add_patch(self.eye_outer)
        self.axis.add_patch(self.eye_pupil)
        self.axis.legend(loc="upper right", fontsize=8)
        self.figure.canvas.mpl_connect("button_press_event", self._press)
        self.figure.canvas.mpl_connect("motion_notify_event", self._motion)
        self.figure.canvas.mpl_connect("button_release_event", self._release)
        if hasattr(self.figure.canvas, "header_visible"):
            self.figure.canvas.header_visible = False
        if hasattr(self.figure.canvas, "toolbar_position"):
            self.figure.canvas.toolbar_position = "bottom"
        self._update()

    def _update(self):
        for name, artist in self.artists.items():
            point = self.points[name]
            artist.set_data([point[0]], [point[1]])
        endpoint = self.endpoint()
        self.eye_outer.center = tuple(endpoint)
        self.eye_pupil.center = tuple(endpoint)
        component_names = ("stay",) + self.active_attractors
        point_names = ("start",) + self.active_attractors
        for name in point_names:
            point = self.points[name]
            self.link_lines[name].set_data(
                [endpoint[0], point[0]], [endpoint[1], point[1]]
            )
        weights = self.weights()
        distances, _ = self._distance_features()
        self.readout.value = " &nbsp; | &nbsp; ".join(
            f"<b>{name}</b>={value:.3f}"
            for name, value in zip(component_names, weights)
        )
        self.readout.value += (
            f"<br><b>Predicted endpoint:</b> x={endpoint[0]:+.3f}°, "
            f"y={endpoint[1]:+.3f}°<br>"
        )
        self.readout.value += " &nbsp; | &nbsp; ".join(
            f"<b>d(start,{name})</b>={distance:.2f}°"
            for name, distance in zip(self.active_attractors, distances)
        )
        self.figure.canvas.draw_idle()

    def _nearest(self, event):
        if event.inaxes is not self.axis or event.xdata is None or event.ydata is None:
            return None
        cursor = np.array([event.xdata, event.ydata])
        draggable = ("start",) + tuple(
            name for name in self.active_attractors if name != "center"
        )
        distances = {
            name: np.linalg.norm(cursor - self.points[name])
            for name in draggable
        }
        name = min(distances, key=distances.get)
        threshold = .045 * min(
            self.xlim[1] - self.xlim[0], self.ylim[1] - self.ylim[0]
        )
        return name if distances[name] <= threshold else None

    def _press(self, event):
        if event.button == 1:
            self.dragging = self._nearest(event)

    def _motion(self, event):
        if (
            self.dragging is None or event.inaxes is not self.axis
            or event.xdata is None or event.ydata is None
        ):
            return
        self.points[self.dragging] = np.asarray([
            np.clip(event.xdata, *self.xlim),
            np.clip(event.ydata, *self.ylim),
        ])
        self._update()

    def _release(self, _event):
        self.dragging = None

    def _changed(self, _change):
        self._update()

    def _reset(self, _button):
        self.points = {
            name: point.copy() for name, point in self.initial_points.items()
        }
        self._update()

    def show(self):
        controls = [
            widgets.HTML(
                f"<b>{self.fit['model_name']} stage-two parameters</b>"
            ),
            widgets.HTML("<b>Baseline log-weights</b>"),
            *self.alpha_controls.values(),
        ]
        if self.beta_controls:
            controls.extend([
                widgets.HTML(f"<b>{self.form.capitalize()} distance effects</b>"),
                *self.beta_controls.values(),
            ])
        controls.append(self.reset_button)
        display(
            widgets.HBox([widgets.VBox(controls), self.figure.canvas]),
            self.readout,
        )
        return self


def show_dynamic_attractor(fit, **kwargs):
    """Display a draggable stage-two dynamic-attractor prediction."""
    return DynamicAttractorExplorer(fit, **kwargs).show()
