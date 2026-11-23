"""Shared interactive inspectors for value-learning model results."""

from __future__ import annotations

from textwrap import fill

import numpy as np
import pandas as pd


def _widget_dependencies():
    try:
        import ipywidgets as widgets
        from IPython.display import display
    except ImportError as exc:
        raise ImportError(
            "The interactive inspectors require ipywidgets"
        ) from exc
    return widgets, display


def _belief_color_limits(models, color_limits=None):
    """One linear scale for normalized maps, independent of navigation.

    Use the actual minimum and maximum after normalizing EACH map, including
    both snapshot types so the trial and event widgets agree. Reduce in small
    chunks rather than duplicating an entire session's map history. These
    limits affect display only, never the stored fields or readout.
    """
    if color_limits is not None:
        limits = np.asarray(color_limits, dtype=float)
        if (limits.shape != (2,) or not np.all(np.isfinite(limits))
                or limits[0] < 0 or limits[0] >= limits[1]):
            raise ValueError("color_limits must be two finite bounds: 0 <= min < max")
        return tuple(map(float, limits))
    minimum, maximum = np.inf, -np.inf
    for model in models.values():
        for key in ("prior", "snapshot_beliefs", "reward_event_snapshot_beliefs"):
            fields = np.asarray(model.get(key, []))
            if fields.size == 0:
                continue
            if fields.ndim == 2:
                fields = fields[None, ...]
            if fields.ndim != 3:
                raise ValueError(f"{key} must contain 2-D spatial maps")
            for start in range(0, len(fields), 128):
                chunk = np.asarray(fields[start:start+128], dtype=float)
                totals = np.nansum(chunk, axis=(1, 2))
                valid = np.isfinite(totals) & (totals > 0)
                floors = np.min(chunk, axis=(1, 2),
                                where=np.isfinite(chunk), initial=np.inf)
                peaks = np.max(chunk, axis=(1, 2),
                               where=np.isfinite(chunk), initial=-np.inf)
                if np.any(valid):
                    minimum = min(minimum, float(np.min(floors[valid]/totals[valid])))
                    maximum = max(maximum, float(np.max(peaks[valid]/totals[valid])))
    if not np.isfinite(minimum) or not np.isfinite(maximum):
        return (0.0, 1.0)
    if minimum == maximum:
        # A completely constant session has no span. Keep its true minimum,
        # padding only the upper bound so colorbar callbacks stay nonsingular.
        maximum += max(abs(maximum)*1e-6, np.finfo(float).eps)
    return (minimum, maximum)


def _color_scale_selector(widgets, default_color_scale, color_limits):
    """Choose contrast per snapshot or comparable colors for the session."""
    if default_color_scale is None:
        default_color_scale = "snapshot" if color_limits is None else "fixed"
    if default_color_scale not in {"snapshot", "fixed"}:
        raise ValueError("default_color_scale must be 'snapshot' or 'fixed'")
    return widgets.ToggleButtons(
        options=(("Snapshot (auto)", "snapshot"), ("Session (fixed)", "fixed")),
        value=default_color_scale, description="Colors:",
        tooltips=("Rescale to the current snapshot for contrast",
                  "Same normalized value has the same color across models and time"),
    )


def _style_belief_map(figure, axes, color_limits):
    """Style only panel 1; custom/legacy plotter call signatures stay intact."""
    spatial_axis = np.asarray(axes, dtype=object).ravel()[0]
    if color_limits is not None:
        for image in spatial_axis.images:
            image.set_clim(*color_limits)  # Also updates an attached colorbar.
    handles, labels = spatial_axis.get_legend_handles_labels()
    if handles:
        spatial_axis.legend(
            handles, [fill(label, width=22) for label in labels],
            frameon=False, fontsize=8, labelspacing=.8,
            loc="upper right", bbox_to_anchor=(-.32, 1.0), borderaxespad=0.,
        )
        # Keep long titles clear of the colorbar after reserving legend space.
        spatial_axis.set_title(fill(spatial_axis.get_title(), width=32))


class _IntegerNavigator:
    """Bounded integer input with explicit previous/next buttons."""

    def __init__(self, widgets, description, values, width="185px"):
        self.widgets = widgets
        self.values = []
        self.previous = widgets.Button(
            icon="arrow-left", tooltip=f"Previous {description.lower()}",
            layout=widgets.Layout(width="42px"),
        )
        self.control = widgets.BoundedIntText(
            value=0, min=0, max=0, step=1, description=f"{description}:",
            continuous_update=False, layout=widgets.Layout(width=width),
        )
        self.next = widgets.Button(
            icon="arrow-right", tooltip=f"Next {description.lower()}",
            layout=widgets.Layout(width="42px"),
        )
        self.box = widgets.HBox([self.previous, self.control, self.next])
        self.previous.on_click(lambda _: self.move(-1))
        self.next.on_click(lambda _: self.move(+1))
        self.set_values(values)

    @property
    def value(self):
        return int(self.control.value)

    def set_values(self, values, preferred=None):
        values = sorted({int(value) for value in values})
        if not values:
            raise ValueError("Integer navigator requires at least one value")
        if preferred is None:
            preferred = self.value if self.values else values[0]
        preferred = int(preferred)
        selected = preferred if preferred in values else values[0]
        self.values = values
        with self.control.hold_trait_notifications():
            self.control.min = values[0]
            self.control.max = values[-1]
            self.control.value = selected
        self.sync_buttons()
        return selected

    def sync_buttons(self):
        current = self.value
        if current in self.values:
            index = self.values.index(current)
        else:
            index = int(np.argmin(np.abs(np.asarray(self.values)-current)))
        self.previous.disabled = index == 0
        self.next.disabled = index == len(self.values)-1

    def move(self, direction):
        current = self.value
        if current in self.values:
            index = self.values.index(current)
        else:
            index = int(np.argmin(np.abs(np.asarray(self.values)-current)))
        index = int(np.clip(index+int(direction), 0, len(self.values)-1))
        self.control.value = self.values[index]
        self.sync_buttons()


def build_value_inspector_models(
    value_session,
    fitted_result,
    *,
    grid_shape=None,
    prior_sd_deg=None,
    threshold_sd_points=None,
    eligibility_time_constant_sec=None,
    refractory_period_sec=None,
    initial_reward_probability="estimate_by_threshold",
    models=None,
):
    """Rebuild fitted learners with spatial snapshots for either VL2 notebook.

    Fold-mean learner parameters are used only for visualization.  This helper
    accepts the joint-fit result produced for ordinary experimental sessions or
    internally split reward-switch blocks, so both notebooks share exactly the
    same reconstruction path.
    """
    import vallearn

    parameters = fitted_result["fold_parameters"].copy()
    available = set(parameters["model"].astype(str))
    config = fitted_result.get("config", {})
    if models is None:
        requested = available
    else:
        requested = set(map(str, models)).intersection(available)
    grid_shape = int(
        config.get("grid_shape", 41) if grid_shape is None else grid_shape
    )
    prior_sd_deg = float(
        config.get("prior_sd_deg", 12.0)
        if prior_sd_deg is None else prior_sd_deg
    )
    threshold_sd_points = float(
        config.get("threshold_sd_points", 40.0)
        if threshold_sd_points is None else threshold_sd_points
    )
    eligibility_time_constant_sec = float(
        config.get("eligibility_time_constant_sec", 0.9)
        if eligibility_time_constant_sec is None
        else eligibility_time_constant_sec
    )
    if refractory_period_sec is None:
        if "refractory_period_sec" in config:
            refractory_period_sec = float(config["refractory_period_sec"])
        else:
            maximum_rate = float(config.get("maximum_reward_rate_per_s", 4.0))
            refractory_period_sec = 1.0/maximum_rate
    refractory_period_sec = float(refractory_period_sec)

    def fold_mean(model, column, fallback):
        if column not in parameters:
            return float(fallback)
        values = pd.to_numeric(
            parameters.loc[
                parameters["model"].astype(str).eq(model), column
            ], errors="coerce",
        ).dropna()
        return float(values.mean()) if len(values) else float(fallback)

    rate_starts = config.get("rate_starts", {})
    result = {}
    fixed = tuple(
        name for name in ("no_learning", "ideal_observer")
        if name in requested
    )
    if fixed:
        result.update(vallearn.build_initial_value_models(
            value_session, models=fixed, grid_shape=grid_shape,
            prior_sd_deg=prior_sd_deg,
            threshold_sd_points=threshold_sd_points,
            store_reward_event_snapshots=True,
        ))
    for model_name in (
        "rescorla_wagner", "rescorla_wagner_model_free",
    ):
        if model_name not in requested:
            continue
        result.update(vallearn.build_initial_value_models(
            value_session, models=(model_name,), grid_shape=grid_shape,
            prior_sd_deg=prior_sd_deg,
            rw_learning_rate=fold_mean(
                model_name, "rw_positive_learning_rate", 0.3
            ),
            rw_negative_learning_rate=fold_mean(
                model_name, "rw_negative_learning_rate", 0.2
            ),
            rw_eligibility_time_constant_sec=eligibility_time_constant_sec,
            rw_refractory_period_sec=refractory_period_sec,
            rw_initial_reward_probability=initial_reward_probability,
            store_reward_event_snapshots=True,
        ))
    for model_name in (
        "positive_event_kalman", "positive_event_kalman_model_free",
    ):
        if model_name not in requested:
            continue
        result.update(vallearn.build_initial_value_models(
            value_session, models=(model_name,), grid_shape=grid_shape,
            prior_sd_deg=prior_sd_deg,
            rw_eligibility_time_constant_sec=eligibility_time_constant_sec,
            rw_refractory_period_sec=refractory_period_sec,
            kalman_internal_observation_sd_deg=fold_mean(
                model_name, "kalman_internal_observation_sd_deg", 1.0
            ),
            kalman_process_sd_deg_sqrt_sec=fold_mean(
                model_name, "kalman_process_sd_deg_sqrt_sec", 0.1
            ),
            store_reward_event_snapshots=True,
        ))
    for model_name in (
        "reward_rate_model_free", "reward_rate_single_center",
    ):
        if model_name not in requested:
            continue
        model_free = model_name == "reward_rate_model_free"
        fallback = rate_starts.get(
            model_name, (0.05, 2.0 if model_free else 0.01)
        )
        result[model_name] = vallearn.build_reward_rate_belief(
            value_session["ex"], value_session["steps"],
            value_session["events"],
            variant="model-free" if model_free else "single-center",
            grid_shape=grid_shape, prior_sd_deg=prior_sd_deg,
            rate_fraction_of_max=fold_mean(
                model_name, "rate_fraction_of_max", fallback[0]
            ),
            prior_exposure_sec=(
                fold_mean(model_name, "rate_parameter_2", fallback[1])
                if model_free else 2.0
            ),
            forgetting_per_s=(
                fold_mean(model_name, "rate_parameter_2", fallback[1])
                if not model_free else 0.01
            ),
            eligibility_time_constant_sec=eligibility_time_constant_sec,
            refractory_period_sec=refractory_period_sec,
            initial_reward_probability=initial_reward_probability,
            store_reward_event_snapshots=True,
        )

    labels = {
        "no_learning": "No learning",
        "ideal_observer": "Ideal observer",
        "rescorla_wagner": "RW (task-informed)",
        "rescorla_wagner_model_free": "RW (model-free)",
        "positive_event_kalman": "Kalman (task-informed)",
        "positive_event_kalman_model_free": "Kalman (model-free)",
        "reward_rate_model_free": "Reward rate (model-free)",
        "reward_rate_single_center": "Reward rate (single-center)",
    }
    order = tuple(config.get("models", ()))
    ordered_names = [name for name in order if name in result]
    ordered_names.extend(name for name in result if name not in ordered_names)
    return {labels.get(name, name): result[name] for name in ordered_names}


def make_value_trial_belief_inspector(
    value_session, models, *, default_model=None, default_trial=None,
    default_show_rewarded_locations=False, plotter=None, color_limits=None,
    default_color_scale=None,
):
    """Create a shared model/trial belief widget with arrow navigation.

    The Colors selector switches between snapshot autoscaling (default) and
    one shared session-wide min/max across normalized maps from all supplied
    models. ``default_color_scale='fixed'`` starts in fixed mode; optional
    ``color_limits=(min, max)`` overrides its bounds and defaults to fixed.
    """
    widgets, display = _widget_dependencies()
    import matplotlib.pyplot as plt
    if plotter is None:
        from vallearn import plot_value_trial_belief_inspector as plotter
    if not models:
        raise ValueError("models must contain at least one named model")
    models = dict(models)
    fixed_color_limits = _belief_color_limits(models, color_limits)
    color_scale = _color_scale_selector(widgets, default_color_scale, color_limits)

    def available_trials(model_name):
        model = models[model_name]
        snapshots = model.get("snapshots", pd.DataFrame())
        beliefs = np.asarray(model.get("snapshot_beliefs", []))
        if len(snapshots) == 0 or len(beliefs) != len(snapshots):
            return []
        model_trials = set(snapshots.loc[
            snapshots["phase"] == "trial_end", "trial"
        ].astype(int))
        session_trials = set(value_session["steps"]["trial"].astype(int))
        trials = sorted(model_trials.intersection(session_trials))
        if np.any(snapshots["phase"].astype(str).eq("initial")):
            trials = [0]+trials
        return trials

    models = {
        name: model for name, model in models.items() if available_trials(name)
    }
    if not models:
        raise ValueError("No supplied model has usable trial-end snapshots")
    names = list(models)
    if default_model not in models:
        default_model = names[0]
    trials = available_trials(default_model)
    if default_trial not in trials:
        positive_trials = [value for value in trials if value > 0]
        default_trial = positive_trials[0] if positive_trials else trials[0]
    model_control = widgets.Dropdown(
        options=names, value=default_model, description="Model:",
        layout=widgets.Layout(width="430px"),
    )
    trial = _IntegerNavigator(widgets, "Trial", trials, width="180px")
    trial.set_values(trials, default_trial)
    rewarded_locations = widgets.Checkbox(
        value=bool(default_show_rewarded_locations),
        description="Rewarded locations", indent=False,
    )
    output = widgets.Output()
    updating = {"active": False}

    def draw(*_):
        if updating["active"]:
            return
        current_trials = available_trials(model_control.value)
        if trial.value not in current_trials:
            updating["active"] = True
            trial.set_values(current_trials, trial.value)
            updating["active"] = False
        trial.sync_buttons()
        with output:
            output.clear_output(wait=True)
            try:
                figure, axes = plotter(
                    value_session, models[model_control.value], trial.value,
                    model_label=model_control.value,
                    show_rewarded_locations=rewarded_locations.value,
                )
                _style_belief_map(figure, axes,
                    fixed_color_limits if color_scale.value == "fixed" else None)
            except ValueError as error:
                print(str(error))
                return
            display(figure)
            plt.close(figure)

    def change_model(change):
        if change.get("name") != "value":
            return
        updating["active"] = True
        trial.set_values(available_trials(change["new"]), trial.value)
        updating["active"] = False
        draw()

    model_control.observe(change_model, names="value")
    trial.control.observe(draw, names="value")
    rewarded_locations.observe(draw, names="value")
    color_scale.observe(draw, names="value")
    container = widgets.VBox([
        widgets.HBox([model_control, trial.box]),
        widgets.HBox([rewarded_locations]), widgets.HBox([color_scale]), output,
    ])
    display(container)
    draw()
    return container


def make_value_reward_event_inspector(
    value_session, models, *, default_model=None, default_trial=None,
    default_phase="pre_reward", plotter=None, color_limits=None,
    default_color_scale=None,
):
    """Create the shared trial/reward pre/post-update belief widget.

    The legend sits outside on the left. Colors can autoscale per snapshot
    (default), or use the actual session-wide minimum and maximum across all
    supplied models' normalized trial/reward maps, including Reward 0 and
    pre/post phases. ``default_color_scale='fixed'`` starts in fixed mode;
    ``color_limits=(min, max)`` overrides its bounds and defaults to fixed.
    """
    widgets, display = _widget_dependencies()
    import matplotlib.pyplot as plt
    if plotter is None:
        from vallearn import plot_value_reward_event_inspector as plotter
    models = dict(models)
    fixed_color_limits = _belief_color_limits(models, color_limits)
    color_scale = _color_scale_selector(widgets, default_color_scale, color_limits)

    def event_table(model_name):
        table = models[model_name].get("reward_event_snapshots", pd.DataFrame())
        beliefs = np.asarray(
            models[model_name].get("reward_event_snapshot_beliefs", [])
        )
        return table if len(table) and len(table) == len(beliefs) else pd.DataFrame()

    models = {
        name: model for name, model in models.items()
        if not event_table(name).empty
    }
    if not models:
        raise ValueError("No supplied model has usable reward-event snapshots")

    def available_trials(model_name):
        return sorted(event_table(model_name)["trial"].astype(int).unique())

    def available_events(model_name, trial_number):
        table = event_table(model_name)
        selected = table.loc[
            (table["trial"].astype(int) == int(trial_number))
            & (table["phase"] == "pre_reward"), "event_in_trial"
        ]
        return sorted(selected.astype(int).unique())

    names = list(models)
    if default_model not in models:
        default_model = names[0]
    trials = available_trials(default_model)
    if default_trial not in trials:
        default_trial = trials[0]
    events = available_events(default_model, default_trial)
    if default_phase not in {"pre_reward", "post_reward"}:
        default_phase = "pre_reward"

    model_control = widgets.Dropdown(
        options=names, value=default_model, description="Model:",
        layout=widgets.Layout(width="390px"),
    )
    trial = _IntegerNavigator(widgets, "Trial", trials, width="175px")
    trial.set_values(trials, default_trial)
    reward = _IntegerNavigator(widgets, "Reward", events, width="175px")
    phase = widgets.ToggleButtons(
        options=(("Before", "pre_reward"), ("After", "post_reward")),
        value=default_phase, description="Snapshot:",
    )
    output = widgets.Output()
    updating = {"active": False}

    def synchronize(preferred_trial=None, preferred_reward=None):
        trial.set_values(
            available_trials(model_control.value),
            trial.value if preferred_trial is None else preferred_trial,
        )
        reward.set_values(
            available_events(model_control.value, trial.value),
            reward.value if preferred_reward is None else preferred_reward,
        )
        phase.disabled = reward.value == 0
        if reward.value == 0:
            phase.value = "pre_reward"

    def draw(*_):
        if updating["active"]:
            return
        updating["active"] = True
        synchronize()
        updating["active"] = False
        with output:
            output.clear_output(wait=True)
            try:
                figure, axes = plotter(
                    value_session, models[model_control.value], trial.value,
                    reward.value, phase.value, model_label=model_control.value,
                )
                _style_belief_map(figure, axes,
                    fixed_color_limits if color_scale.value == "fixed" else None)
            except ValueError as error:
                print(str(error))
                return
            display(figure)
            plt.close(figure)

    def change_model(change):
        if change.get("name") != "value":
            return
        updating["active"] = True
        synchronize(preferred_trial=trial.value, preferred_reward=reward.value)
        updating["active"] = False
        draw()

    def change_trial(*_):
        if updating["active"]:
            return
        updating["active"] = True
        synchronize(preferred_reward=reward.value)
        updating["active"] = False
        draw()

    model_control.observe(change_model, names="value")
    trial.control.observe(change_trial, names="value")
    reward.control.observe(draw, names="value")
    phase.observe(draw, names="value")
    color_scale.observe(draw, names="value")
    container = widgets.VBox([
        widgets.HBox([model_control, trial.box]),
        widgets.HBox([reward.box, phase]), widgets.HBox([color_scale]), output,
    ])
    display(container)
    draw()
    return container
