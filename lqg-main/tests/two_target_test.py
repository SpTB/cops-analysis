import jax.numpy as jnp
import pytest

from lqg.infer.hmm import forward_backward, initial_probs, transition_matrix
from lqg.infer.two_target_em import TwoTargetParams, _ensure_trial_axis, fit_two_target_em
from lqg.tracking.two_target import (
    build_emission_logliks,
    emission_loglik,
    run_target_filter,
    steady_state_gain,
)


def test_steady_state_gain_is_bounded():
    gain = steady_state_gain(Q=1.0, R=10.0)
    assert 0.0 < float(gain) < 1.0


def test_run_target_filter_shape():
    x = jnp.arange(12, dtype=float).reshape(6, 2)
    mu = run_target_filter(x, R=5.0)
    assert mu.shape == x.shape


def test_emission_loglik_shape():
    cursor = jnp.zeros((5, 2))
    mu = jnp.ones((5, 2))
    ll = emission_loglik(cursor, mu, sigma_motor=2.0)
    assert ll.shape == (5,)


def test_build_emission_logliks_shape():
    x1 = jnp.zeros((5, 2))
    x2 = jnp.ones((5, 2))
    cursor = jnp.zeros((5, 2))
    mu1, mu2, ell = build_emission_logliks(x1, x2, cursor, R1=5.0, R2=8.0, sigma_motor=2.0)
    assert mu1.shape == x1.shape
    assert mu2.shape == x2.shape
    assert ell.shape == (5, 2)


def test_transition_matrix_rows_sum_to_one():
    Pi = transition_matrix(0.1)
    assert jnp.allclose(jnp.sum(Pi, axis=1), jnp.ones(2))


def test_initial_probs_sum_to_one():
    pi = initial_probs(0.3)
    assert jnp.allclose(jnp.sum(pi), 1.0)


def test_forward_backward_shapes_and_normalization():
    log_emissions = jnp.log(jnp.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8]]))
    log_pi = jnp.log(initial_probs(0.5))
    log_Pi = jnp.log(transition_matrix(0.1))

    gamma, xi, loglik = forward_backward(log_emissions, log_pi, log_Pi)

    assert gamma.shape == (3, 2)
    assert xi.shape == (2, 2, 2)
    assert jnp.allclose(jnp.sum(gamma, axis=1), jnp.ones(3))
    assert jnp.allclose(jnp.sum(xi, axis=(1, 2)), jnp.ones(2))
    assert isinstance(loglik, float)


def test_ensure_trial_axis_promotes_single_trial():
    x = jnp.zeros((7, 2))
    out = _ensure_trial_axis(x)
    assert out.shape == (1, 7, 2)


def test_ensure_trial_axis_preserves_batched_trials():
    x = jnp.zeros((3, 7, 2))
    out = _ensure_trial_axis(x)
    assert out.shape == (3, 7, 2)


def test_params_dataclass_constructs():
    params = TwoTargetParams(p_init=0.5, p_switch=0.1, R1=5.0, R2=6.0, sigma_motor=2.0)
    assert params.R1 == 5.0


def test_fit_two_target_em_is_explicitly_unimplemented():
    x1 = jnp.zeros((5, 2))
    x2 = jnp.ones((5, 2))
    cursor = jnp.zeros((5, 2))
    with pytest.raises(NotImplementedError):
        fit_two_target_em(x1, x2, cursor)
