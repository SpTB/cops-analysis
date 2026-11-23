import jax.numpy as jnp
from jax.lax import scan


def steady_state_gain(Q: float, R: float) -> float:
    """Return the scalar steady-state Kalman gain for a random-walk tracker."""

    q = jnp.maximum(jnp.asarray(Q, dtype=float), 1e-8)
    r = jnp.maximum(jnp.asarray(R, dtype=float), 1e-8)
    p = 0.5 * (q + jnp.sqrt(q**2 + 4.0 * q * r))
    return p / (p + r)


def run_target_filter(
    x: jnp.ndarray,
    R: float,
    Q: float = 1.0,
    init_mu: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Run the minimal steady-state tracker for one target trajectory."""

    x = jnp.asarray(x, dtype=float)
    if x.ndim != 2:
        raise ValueError("x must have shape (T, D)")

    mu0 = x[0] if init_mu is None else jnp.asarray(init_mu, dtype=float)
    if mu0.shape != x[0].shape:
        raise ValueError("init_mu must have shape (D,)")

    K = steady_state_gain(Q=Q, R=R)

    def step(prev_mu, x_t):
        mu_t = (1.0 - K) * prev_mu + K * x_t
        return mu_t, mu_t

    _, mu = scan(step, mu0, x)
    return mu


def emission_loglik(
    cursor: jnp.ndarray,
    mu: jnp.ndarray,
    sigma_motor: float,
) -> jnp.ndarray:
    """Return time-wise Gaussian emission log likelihoods."""

    cursor = jnp.asarray(cursor, dtype=float)
    mu = jnp.asarray(mu, dtype=float)
    if cursor.shape != mu.shape or cursor.ndim != 2:
        raise ValueError("cursor and mu must have matching shape (T, D)")

    sigma = jnp.maximum(jnp.asarray(sigma_motor, dtype=float), 1e-8)
    d = cursor.shape[-1]
    resid = cursor - mu
    quad = jnp.sum(resid**2, axis=-1) / (sigma**2)
    norm = d * jnp.log(2.0 * jnp.pi * sigma**2)
    return -0.5 * (quad + norm)


def build_emission_logliks(
    x1: jnp.ndarray,
    x2: jnp.ndarray,
    cursor: jnp.ndarray,
    R1: float,
    R2: float,
    sigma_motor: float,
    Q: float = 1.0,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Build predicted cursor means and emission log likelihoods for both targets."""

    x1 = jnp.asarray(x1, dtype=float)
    x2 = jnp.asarray(x2, dtype=float)
    cursor = jnp.asarray(cursor, dtype=float)
    if x1.shape != x2.shape or x1.shape != cursor.shape or x1.ndim != 2:
        raise ValueError("x1, x2, and cursor must all have matching shape (T, D)")

    mu1 = run_target_filter(x1, R=R1, Q=Q)
    mu2 = run_target_filter(x2, R=R2, Q=Q)
    ell = jnp.stack(
        [
            emission_loglik(cursor, mu1, sigma_motor=sigma_motor),
            emission_loglik(cursor, mu2, sigma_motor=sigma_motor),
        ],
        axis=-1,
    )
    return mu1, mu2, ell
