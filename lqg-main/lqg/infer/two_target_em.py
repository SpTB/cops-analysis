from dataclasses import dataclass

import jax.numpy as jnp


@dataclass
class TwoTargetParams:
    p_init: float
    p_switch: float
    R1: float
    R2: float
    sigma_motor: float


@dataclass
class TwoTargetTrialPosterior:
    gamma: jnp.ndarray
    xi: jnp.ndarray
    mu1: jnp.ndarray
    mu2: jnp.ndarray
    loglik: float


@dataclass
class TwoTargetFitResult:
    params: TwoTargetParams
    posteriors: list[TwoTargetTrialPosterior]
    loglik_trace: list[float]
    converged: bool
    n_iter: int


def _ensure_trial_axis(x: jnp.ndarray) -> jnp.ndarray:
    """Convert a single trial array `(T, D)` to `(1, T, D)`."""

    x = jnp.asarray(x, dtype=float)
    if x.ndim == 2:
        return x[jnp.newaxis, ...]
    if x.ndim == 3:
        return x
    raise ValueError("Expected shape (T, D) or (N, T, D)")


def _e_step_trial(
    x1_trial: jnp.ndarray,
    x2_trial: jnp.ndarray,
    c_trial: jnp.ndarray,
    params: TwoTargetParams,
    Q: float,
) -> TwoTargetTrialPosterior:
    raise NotImplementedError("Two-target E-step is not implemented yet.")


def _update_transition_params(
    posteriors: list[TwoTargetTrialPosterior],
) -> tuple[float, float]:
    raise NotImplementedError("Transition updates are not implemented yet.")


def _update_sigma_motor(
    cursor: jnp.ndarray,
    posteriors: list[TwoTargetTrialPosterior],
    min_sigma_motor: float,
) -> float:
    raise NotImplementedError("Motor-noise update is not implemented yet.")


def _objective_for_R(
    R: float,
    x: jnp.ndarray,
    cursor: jnp.ndarray,
    gamma_k: jnp.ndarray,
    sigma_motor: float,
    Q: float,
) -> float:
    raise NotImplementedError("R-objective is not implemented yet.")


def _update_Rs(
    x1: jnp.ndarray,
    x2: jnp.ndarray,
    cursor: jnp.ndarray,
    posteriors: list[TwoTargetTrialPosterior],
    params: TwoTargetParams,
    Q: float,
    min_R: float,
) -> tuple[float, float]:
    raise NotImplementedError("R updates are not implemented yet.")


def fit_two_target_em(
    x1: jnp.ndarray,
    x2: jnp.ndarray,
    cursor: jnp.ndarray,
    init_params: TwoTargetParams | None = None,
    Q: float = 1.0,
    max_iter: int = 100,
    tol: float = 1e-5,
    min_sigma_motor: float = 1e-4,
    min_R: float = 1e-4,
) -> TwoTargetFitResult:
    """Fit the hard-switch two-target model with EM."""

    raise NotImplementedError("Two-target EM fitting is not implemented yet.")
