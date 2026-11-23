import jax.numpy as jnp
from jax.scipy.special import logsumexp


def transition_matrix(p_switch: float) -> jnp.ndarray:
    """Return a symmetric 2x2 transition matrix."""

    p = jnp.clip(jnp.asarray(p_switch, dtype=float), 1e-8, 1.0 - 1e-8)
    return jnp.array([[1.0 - p, p], [p, 1.0 - p]])


def initial_probs(p_init: float) -> jnp.ndarray:
    """Return initial state probabilities `[p_init, 1 - p_init]`."""

    p = jnp.clip(jnp.asarray(p_init, dtype=float), 1e-8, 1.0 - 1e-8)
    return jnp.array([p, 1.0 - p])


def forward_backward(
    log_emissions: jnp.ndarray,
    log_pi: jnp.ndarray,
    log_Pi: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, float]:
    """Run forward-backward for a 2-state HMM in log space."""

    log_emissions = jnp.asarray(log_emissions, dtype=float)
    log_pi = jnp.asarray(log_pi, dtype=float)
    log_Pi = jnp.asarray(log_Pi, dtype=float)

    if log_emissions.ndim != 2 or log_emissions.shape[1] != 2:
        raise ValueError("log_emissions must have shape (T, 2)")
    if log_pi.shape != (2,):
        raise ValueError("log_pi must have shape (2,)")
    if log_Pi.shape != (2, 2):
        raise ValueError("log_Pi must have shape (2, 2)")

    T = log_emissions.shape[0]

    alpha = [log_pi + log_emissions[0]]
    for t in range(1, T):
        prev = alpha[-1][:, None] + log_Pi
        alpha.append(log_emissions[t] + logsumexp(prev, axis=0))
    alpha = jnp.stack(alpha)

    beta = [jnp.zeros(2)]
    for t in range(T - 2, -1, -1):
        nxt = log_Pi + log_emissions[t + 1][None, :] + beta[-1][None, :]
        beta.append(logsumexp(nxt, axis=1))
    beta = jnp.stack(beta[::-1])

    loglik = logsumexp(alpha[-1])
    log_gamma = alpha + beta - loglik
    gamma = jnp.exp(log_gamma)
    gamma = gamma / jnp.sum(gamma, axis=1, keepdims=True)

    xi_terms = []
    for t in range(T - 1):
        log_xi_t = (
            alpha[t][:, None]
            + log_Pi
            + log_emissions[t + 1][None, :]
            + beta[t + 1][None, :]
            - loglik
        )
        xi_t = jnp.exp(log_xi_t)
        xi_terms.append(xi_t / jnp.sum(xi_t))
    xi = jnp.stack(xi_terms) if xi_terms else jnp.zeros((0, 2, 2))

    return gamma, xi, float(loglik)
