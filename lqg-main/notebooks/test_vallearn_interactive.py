"""Shared inspector display rules, without loading fits or importing JAX."""
import copy
from unittest import TestCase, main
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
import ipywidgets as widgets
import numpy as np
import pandas as pd

import vallearn_interactive as interactive


def fixtures():
    models = {}
    for name, peak in (("A", 7.), ("B", 12.)):
        trial_maps = np.array([np.ones((2, 2)), [[1., 1.], [1., peak]]])
        event_maps = np.array([np.ones((2, 2))*scale for scale in (1., 2., 3., 4.)]*2)
        event_maps[3] = [[1., 1.], [1., 5.]]
        models[name] = dict(
            prior=np.ones((2, 2))*3,
            snapshots=pd.DataFrame([
                dict(trial=0, phase="initial"), dict(trial=1, phase="trial_end")]),
            snapshot_beliefs=trial_maps,
            reward_event_snapshots=pd.DataFrame([
                dict(trial=trial, event_in_trial=event, phase=phase)
                for trial in (1, 2) for event in (0, 1)
                for phase in ("pre_reward", "post_reward")]),
            reward_event_snapshot_beliefs=event_maps,
        )
    return dict(steps=pd.DataFrame(dict(trial=[1, 2]))), models


def simple_plotter(session, model, trial, event=None, phase=None, **kwargs):
    """A legacy-compatible plotter: no new arguments are required."""
    if event is None:
        raw = model["snapshot_beliefs"][0 if trial == 0 else 1]
    else:
        rows = model["reward_event_snapshots"]
        index = rows.index[(rows.trial == trial) & (rows.event_in_trial == event)
                           & (rows.phase == phase)][0]
        raw = model["reward_event_snapshot_beliefs"][index]
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    image = axes[0].imshow(raw/raw.sum(), cmap="magma")
    axes[0].plot(0, 0, "+", label="MAP center")
    axes[0].plot(1, 1, "+", label="true center")
    axes[0].legend(loc="upper right")
    figure.colorbar(image, ax=axes[0])
    return figure, axes


class ColorScaleTests(TestCase):
    def test_shared_limits_use_normalized_trial_event_and_prior_maps(self):
        _, models = fixtures()
        before = copy.deepcopy(models)
        self.assertEqual(interactive._belief_color_limits(models), (1/15, .8))
        # The maximum can be in the prior or either type of snapshot.
        for key in ("prior", "snapshot_beliefs", "reward_event_snapshot_beliefs"):
            with self.subTest(key=key):
                candidate = copy.deepcopy(models)
                if key == "prior":
                    candidate["A"][key] = np.array([[0., 0.], [0., 500.]])
                else:
                    candidate["A"][key][0] = [[0., 0.], [0., 500.]]
                self.assertEqual(interactive._belief_color_limits(candidate), (0., 1.))
        for name, model in models.items():
            for key in ("prior", "snapshot_beliefs", "reward_event_snapshot_beliefs"):
                np.testing.assert_array_equal(model[key], before[name][key])

    def test_explicit_limits_are_validated(self):
        self.assertEqual(interactive._belief_color_limits({}, (0, .02)), (0., .02))
        for limits in ((0, 0), (1, 0), (-1, 2), (0, np.nan), (0, np.inf), (0,), 2):
            with self.subTest(limits=limits), self.assertRaisesRegex(ValueError, "color_limits"):
                interactive._belief_color_limits({}, limits)

    def test_empty_invalid_or_nan_maps_do_not_break_range(self):
        models = dict(test=dict(snapshot_beliefs=np.array([
            [[np.nan, 0.], [0., 2.]], np.zeros((2, 2)), np.full((2, 2), np.nan)])))
        self.assertEqual(interactive._belief_color_limits(models), (0., 1.))
        self.assertEqual(interactive._belief_color_limits({}), (0., 1.))

    def test_constant_session_keeps_true_minimum_and_only_pads_upper_bound(self):
        low, high = interactive._belief_color_limits(
            dict(model=dict(prior=np.full((2, 2), 3.))))
        self.assertEqual(low, .25)
        self.assertGreater(high, low)
        self.assertLess(high-low, 1e-6)


class WidgetNavigationTests(TestCase):
    def setUp(self):
        self.session, self.models = fixtures()
        self.seen = []
        self.dependency_patch = patch.object(interactive, "_widget_dependencies",
            return_value=(widgets, self.seen.append))
        self.dependency_patch.start()

    def tearDown(self):
        self.dependency_patch.stop()
        plt.close("all")

    def figures(self):
        return [item for item in self.seen if isinstance(item, matplotlib.figure.Figure)]

    def check_figures(self):
        figures = self.figures()
        self.assertGreaterEqual(len(figures), 3)
        expected_color = figures[0].axes[0].images[0].to_rgba(.2)
        for figure in figures:
            image = figure.axes[0].images[0]
            self.assertEqual(image.get_clim(), (1/15, .8))
            np.testing.assert_array_equal(image.to_rgba(.2), expected_color)
            self.assertEqual(image.colorbar.ax.get_ylim(), (1/15, .8))
        # Constrained layout must reserve the legend's margin without cropping.
        figure = figures[-1]
        FigureCanvasAgg(figure)
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        legend_box = figure.axes[0].get_legend().get_window_extent(renderer)
        axes_box = figure.axes[0].get_window_extent(renderer)
        self.assertLess(legend_box.x1, axes_box.x0)
        self.assertGreaterEqual(legend_box.x0, figure.bbox.x0)
        self.assertLessEqual(legend_box.y1, figure.bbox.y1)

    def test_event_navigation_keeps_same_scale_including_reward_zero_and_new_model(self):
        container = interactive.make_value_reward_event_inspector(
            self.session, self.models, plotter=simple_plotter,
            default_color_scale="fixed")
        self.addCleanup(container.close)
        top, bottom = container.children[:2]
        bottom.children[0].children[1].value = 1  # reward
        bottom.children[1].value = "post_reward"
        top.children[1].children[1].value = 2  # trial
        top.children[0].value = "B"
        self.check_figures()

    def test_trial_widget_agrees_with_event_scale_and_custom_override(self):
        container = interactive.make_value_trial_belief_inspector(
            self.session, self.models, plotter=simple_plotter,
            default_color_scale="fixed")
        self.addCleanup(container.close)
        top = container.children[0]
        top.children[1].children[1].value = 0
        top.children[0].value = "B"
        self.check_figures()
        container = interactive.make_value_reward_event_inspector(
            self.session, self.models, plotter=simple_plotter, color_limits=(0, .4))
        self.addCleanup(container.close)
        self.assertEqual(self.figures()[-1].axes[0].images[0].get_clim(), (0., .4))

    def test_event_selector_restores_autoscale_and_caches_fixed_range(self):
        before = copy.deepcopy(self.models)
        with patch.object(interactive, "_belief_color_limits",
                          wraps=interactive._belief_color_limits) as limits:
            container = interactive.make_value_reward_event_inspector(
                self.session, self.models, plotter=simple_plotter)
            self.addCleanup(container.close)
            selector = container.children[2].children[0]
            self.assertEqual(selector.value, "snapshot")
            initial_auto = self.figures()[-1].axes[0].images[0].get_clim()
            container.children[1].children[0].children[1].value = 1
            container.children[1].children[1].value = "post_reward"
            auto = self.figures()[-1].axes[0].images[0].get_clim()
            self.assertEqual(auto, (.125, .625))
            self.assertNotEqual(initial_auto, auto)
            selector.value = "fixed"
            self.assertEqual(self.figures()[-1].axes[0].images[0].get_clim(), (1/15, .8))
            container.children[0].children[0].value = "B"
            self.assertEqual(selector.value, "fixed")
            self.assertEqual(self.figures()[-1].axes[0].images[0].get_clim(), (1/15, .8))
            selector.value = "snapshot"
            self.assertEqual(self.figures()[-1].axes[0].images[0].get_clim(), auto)
            self.assertEqual(limits.call_count, 1)
        for name in self.models:
            for key in ("prior", "snapshot_beliefs", "reward_event_snapshot_beliefs"):
                np.testing.assert_array_equal(self.models[name][key], before[name][key])

    def test_trial_selector_defaults_to_auto_and_can_switch_both_ways(self):
        container = interactive.make_value_trial_belief_inspector(
            self.session, self.models, plotter=simple_plotter)
        self.addCleanup(container.close)
        selector = container.children[2].children[0]
        self.assertEqual(selector.value, "snapshot")
        auto = self.figures()[-1].axes[0].images[0].get_clim()
        self.assertEqual(auto, (.1, .7))
        selector.value = "fixed"
        self.assertEqual(self.figures()[-1].axes[0].images[0].get_clim(), (1/15, .8))
        selector.value = "snapshot"
        self.assertEqual(self.figures()[-1].axes[0].images[0].get_clim(), auto)

    def test_unknown_scale_mode_is_rejected(self):
        for make in (interactive.make_value_trial_belief_inspector,
                     interactive.make_value_reward_event_inspector):
            with self.subTest(make=make.__name__), self.assertRaisesRegex(ValueError, "default_color_scale"):
                make(self.session, self.models, plotter=simple_plotter,
                     default_color_scale="unknown")


if __name__ == "__main__":
    main()
