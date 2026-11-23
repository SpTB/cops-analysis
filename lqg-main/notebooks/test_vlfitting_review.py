"""Independent gradient and row-alignment checks for the empirical fitter."""
import importlib.util

import numpy as np
import pytest

import vlfitting as fitting
from test_vlfitting import dataset


@pytest.mark.skipif(importlib.util.find_spec("jax") is None, reason="Optional JAX")
@pytest.mark.parametrize("family,coordinates", [
    ("positive_evidence", [.8]), ("rescorla_wagner", [.8]),
    ("pearce_hall", [1.2, .35]), ("dual_timescale", [.5, .45, .5]),
])
def test_forward_gradient_matches_independent_numpy_replay(family, coordinates):
    prepared = fitting.prepare_dataset(dataset(), grid_shape=7, engine="jax",
        sensory_representation="provided", max_gap_sec=.101,
        min_bout_age_sec=0, jax_precision="float64")
    frame = prepared["frame"]
    train = np.arange(len(frame)) % 3 != 1
    arrays, _ = fitting.static_arrays(frame, train)
    weight = train.astype(float)
    theta = np.linspace(.03, .5, 17)
    config = dict(gain_bounds=(0., 5.), eta_bounds=(0., 1.),
                  slow_bounds=(.2, 4.), fast_min=1.5, min_gap=1.,
                  weight_bounds=(.25, .75))
    evaluate = fitting._forward_learner_objective(family, prepared, arrays, weight,
        config, "event_exposure", 1e-5)
    coordinates = np.asarray(coordinates)
    value, gradient = evaluate(coordinates, theta)
    prepared["engine"] = "numpy"

    def independent(x):
        values = fitting.replay_aligned(prepared, family,
            fitting.decode_parameters(family, x, **config))
        return float(fitting.objective(theta, arrays, values, weight,
                     likelihood="event_exposure", l2=1e-5))

    expected = independent(coordinates)
    finite_difference = np.empty(len(coordinates))
    step = 1e-4
    for i in range(len(coordinates)):
        difference = np.eye(len(coordinates))[i]*step
        finite_difference[i] = (independent(coordinates+difference)-independent(coordinates-difference))/(2*step)
    np.testing.assert_allclose(value, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(gradient, finite_difference, rtol=2e-4, atol=2e-7)
