"""Sufficient-statistic implementation of the existing response-kernel fit.

This changes computation, not models, ridge scaling, gain block updates,
maximum cycles, or stopping tolerance. Importing does not modify systemid.
Call fit_models directly, or explicitly install() in a new analysis process.
"""
from __future__ import annotations

import numpy as np

import systemid as sid

_ENTRYPOINT = sid._fit_models
_REFERENCE = getattr(sid, "_fit_models_reference",
                     getattr(_ENTRYPOINT, "_reference_implementation", _ENTRYPOINT))


def _statistics(x, y):
    """Raw moments per response lag; subtract sparse missing-row moments."""
    finite = np.isfinite(y)
    zero_y = np.where(finite, y, 0.)
    n_all = len(x)
    gram_all = x.T@x
    sums_all = x.sum(axis=0)
    rhs = x.T@zero_y
    sums_y = zero_y.sum(axis=0)
    squares_y = np.sum(zero_y*zero_y, axis=0)
    stats = []
    for ell in range(y.shape[1]):
        good = finite[:, ell]
        n = int(good.sum())
        if n < 4:
            raise ValueError("Fewer than four finite responses in a lag bin")
        if n == n_all:
            raw, sums = gram_all, sums_all
        elif n > n_all/2:
            missing = x[~good]
            raw = gram_all-missing.T@missing
            sums = sums_all-missing.sum(axis=0)
        else:
            observed = x[good]
            raw, sums = observed.T@observed, observed.sum(axis=0)
        mean = sums/n
        centered = raw-n*np.outer(mean, mean)
        # Subtraction roundoff can leave a tiny negative diagonal for an
        # exactly constant/zero column. Its true variance is nonnegative.
        centered = (centered+centered.T)/2
        diagonal = np.diag_indices_from(centered)
        centered[diagonal] = np.maximum(centered[diagonal], 0.)
        mean_y = sums_y[ell]/n
        stats.append({"n": n, "mean": mean, "raw": raw,
                      "centered": centered, "rhs": rhs[:, ell]-sums*mean_y,
                      "mean_y": mean_y, "yy": squares_y[ell]-n*mean_y*mean_y})
    return stats


def _solve(stats, transform, ridge):
    """Exactly the centered, per-column-standardized ridge parametrization."""
    gram = transform.T@stats["centered"]@transform
    mean = stats["mean"]@transform
    scale = np.sqrt(np.maximum(np.diag(gram)/stats["n"], 0.))
    scale[scale < 1e-10] = 1.
    standardized = gram/scale[:, None]/scale[None, :]
    rhs = (transform.T@stats["rhs"])/scale
    system = standardized+np.eye(len(scale))*float(ridge)*stats["n"]
    try:
        beta = np.linalg.solve(system, rhs)
    except np.linalg.LinAlgError:
        beta = np.linalg.lstsq(system, rhs, rcond=None)[0]
    coef = beta/scale
    return coef, stats["mean_y"]-mean@coef


def _estimate(stats, transform, ridge):
    estimates = [_solve(part, transform, ridge) for part in stats]
    return (np.column_stack([b for b, _ in estimates]),
            np.array([a for _, a in estimates]))


def fit_models(events, response, conditions, ridge, models):
    """Drop-in replacement for systemid._fit_models, with identical output."""
    if float(ridge) <= 0:
        # The public response API requires positive ridge. Keep the old
        # numerical rank selection for unusual direct unregularized calls.
        return _REFERENCE(events, response, conditions, ridge, models)
    centers = sid._means(events, conditions)
    y = response.transpose(0, 2, 1).reshape(len(events)*2, -1)
    x, names = sid._features(events, conditions, bias=True, shape=True, centers=centers)
    if not np.all(np.isfinite(x)):
        # The ordinary preparation contract supplies finite predictors. This
        # fallback preserves model-specific row masks for unusual direct API
        # calls containing NaNs in only a subset of added predictors.
        return _REFERENCE(events, response, conditions, ridge, models)
    stats = _statistics(x, y)
    del x
    requested = set(models)
    internal = requested | ({"proximity_bias"} if "proximity_gain" in requested else set())
    fits = {}
    indices = {
        "baseline": [i for i, name in enumerate(names)
                     if not name.startswith(("bias|", "modulation|"))],
        "proximity_bias": [i for i, name in enumerate(names) if not name.startswith("modulation|")],
        "proximity_shape": list(range(len(names))),
    }
    for model in sid.MODELS:
        if model not in internal:
            continue
        if model != "proximity_gain":
            selected = indices[model]
            transform = np.eye(len(names))[:, selected]
            coefs, offsets = _estimate(stats, transform, ridge)
            fits[model] = {"coef": coefs, "offset": offsets,
                           "names": [names[i] for i in selected], "centers": centers,
                           "conditions": conditions, "model": model}
            continue
        parent = fits["proximity_bias"]
        base_names = parent["names"]
        base = np.eye(len(names))[:, indices["proximity_bias"]]
        derivative = np.zeros((2, len(names), len(base_names)))
        for c in conditions:
            for ri, role in enumerate(("reference", "alternative")):
                for axis in ("x", "y"):
                    motion = base_names.index(f"motion|{role}|{c}|{axis}")
                    modulation = names.index(f"modulation|{role}|{c}|{axis}")
                    derivative[ri, modulation, motion] = 1.
        alpha, previous_loss = np.zeros(2), np.inf
        for cycle in range(10):
            transform = base+np.einsum("r,rmp->mp", alpha, derivative)
            coefs, offsets = _estimate(stats, transform, ridge)
            loss, gram, rhs = 0., np.zeros((2, 2)), np.zeros(2)
            for ell, part in enumerate(stats):
                beta = transform@coefs[:, ell]
                interaction = np.column_stack([d@coefs[:, ell] for d in derivative])
                residual_rhs = part["rhs"]-part["centered"]@beta
                loss += float(part["yy"]-2*beta@part["rhs"]+beta@part["centered"]@beta)
                gram += interaction.T@part["raw"]@interaction
                rhs += interaction.T@residual_rhs
            if abs(previous_loss-loss) <= 1e-7*max(loss, 1.):
                break
            previous_loss = loss
            regularizer = float(ridge)*np.maximum(np.diag(gram), 1e-10)
            alpha += np.linalg.solve(gram+np.diag(regularizer)+np.eye(2)*1e-12, rhs)
        transform = base+np.einsum("r,rmp->mp", alpha, derivative)
        coefs, offsets = _estimate(stats, transform, ridge)
        parent = {**parent, "coef": coefs, "offset": offsets}
        fits[model] = {"parent": parent, "gain_slope": alpha, "centers": centers,
                       "names": base_names, "conditions": conditions, "model": model,
                       "alternating_cycles": cycle+1}
    return {model: fits[model] for model in models}


fit_models._reference_implementation = _REFERENCE


def install():
    """Opt in for a NEW analysis process; no module change occurs on import."""
    sid._fit_models = fit_models


def uninstall():
    sid._fit_models = _ENTRYPOINT
