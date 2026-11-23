"""Learner-independent reward-biased saccade endpoint observation model.

The input ``fields`` is an expected-reward/utility field F_e(x), *not* a
normalized distribution over possible reward centers. Center-belief learners
must first integrate their reward mapping over that belief. Model-free value
learners should supply their value field without applying that mapping again.
All candidates must use the same positive ``value_scale``; this module never
normalizes a candidate's field by its maximum, sum, SD, or observed range.

For event e, p(y) = Normal(y; mu_e, scale**2 Sigma_e) exp(rho F_e(y)/value_scale)
divided by its integral over the screen rectangle. The integral and moments
use two-dimensional trapezoidal quadrature including degree-squared weights.
This is a spatial density (units deg^-2), not a grid-cell categorical score.
Observed endpoints use continuous Gaussian density and bilinear field
interpolation; they are never silently snapped to grid nodes. Resolution
convergence should be checked when a Gaussian is narrower than grid spacing.

Only the observation/readout model is defined here: no reward updates, target
labels, true reward location, transition inference, or saccade detection are
used. Functions process field batches and accept a provider(indices)->fields
so a time-by-space history does not have to remain resident in memory.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp


@dataclass(frozen=True)
class SpatialGrid:
    """Rectangular *node* grid; fields are (ny,nx), x varies fastest.

    Bounds are exactly [x_deg[0],x_deg[-1]] x [y_deg[0],y_deg[-1]]. Uneven
    spacing is allowed. These are quadrature nodes, not cell centers whose
    support extends half a cell beyond the supplied screen rectangle.
    """

    x_deg: np.ndarray
    y_deg: np.ndarray

    def __post_init__(self):
        for name in ("x_deg", "y_deg"):
            values = np.array(getattr(self, name), dtype=float, copy=True)
            if (values.ndim != 1 or len(values) < 2
                    or not np.all(np.isfinite(values))
                    or not np.all(np.diff(values) > 0)):
                raise ValueError(f"{name} must contain >=2 finite ascending nodes")
            values.setflags(write=False)
            object.__setattr__(self, name, values)

    @cached_property
    def shape(self):
        return (len(self.y_deg), len(self.x_deg))

    @cached_property
    def points(self):
        x, y = np.meshgrid(self.x_deg, self.y_deg, indexing="xy")
        points = np.column_stack((x.ravel(), y.ravel()))
        points.setflags(write=False)
        return points

    @cached_property
    def weights(self):
        def widths(nodes):
            delta = np.diff(nodes)
            return np.r_[delta[0]/2, (delta[:-1]+delta[1:])/2, delta[-1]/2]
        weights = np.outer(widths(self.y_deg), widths(self.x_deg)).ravel()
        weights.setflags(write=False)
        return weights


def _geometry(baseline_means, baseline_covariance, endpoints=None):
    means = np.asarray(baseline_means, dtype=float)
    if means.ndim != 2 or means.shape[1] != 2 or not np.all(np.isfinite(means)):
        raise ValueError("baseline_means must be finite (event,2) degree coordinates")
    covariance = np.asarray(baseline_covariance, dtype=float)
    if covariance.shape == (2, 2):
        covariance = np.broadcast_to(covariance, (len(means), 2, 2))
    if covariance.shape != (len(means), 2, 2):
        raise ValueError("baseline_covariance must be (2,2) or (event,2,2), in deg^2")
    if (not np.all(np.isfinite(covariance))
            or not np.allclose(covariance, covariance.swapaxes(-1, -2))
            or np.any(np.linalg.eigvalsh(covariance) <= 0)):
        raise ValueError("baseline_covariance must be finite, symmetric positive definite")
    observed = None if endpoints is None else np.asarray(endpoints, dtype=float)
    if observed is not None and (observed.shape != means.shape
                                 or not np.all(np.isfinite(observed))):
        raise ValueError("endpoints must be finite (event,2) degree coordinates")
    return means, covariance, observed


def _field_batch(fields, indices, grid, n_events):
    values = np.asarray(fields(indices) if callable(fields) else fields, dtype=float)
    if not callable(fields):
        if values.shape == grid.shape or values.shape == (len(grid.points),):
            values = np.broadcast_to(values.reshape(1, -1), (len(indices), len(grid.points)))
        else:
            if values.shape not in ((n_events, *grid.shape), (n_events, len(grid.points))):
                raise ValueError("fields must be grid, (event,ny,nx), (event,point), or provider")
            values = values[indices]
    if values.shape not in ((len(indices), *grid.shape), (len(indices), len(grid.points))):
        raise ValueError("field provider must return (len(indices),ny,nx) or (len(indices),point)")
    values = values.reshape(len(indices), -1)
    if not np.all(np.isfinite(values)):
        raise ValueError("Expected reward fields must be finite; missing maps must be excluded explicitly")
    return values


def _controls(rho, value_scale, endpoint_scale, batch_size):
    if not np.isfinite(rho) or rho < 0:
        raise ValueError("rho must be a finite nonnegative reward-pull strength")
    if not np.isfinite(value_scale) or value_scale <= 0:
        raise ValueError("value_scale must be one fixed positive scalar shared by candidates")
    if not np.isfinite(endpoint_scale) or endpoint_scale <= 0:
        raise ValueError("endpoint_scale is a positive multiplier of baseline SD")
    if int(batch_size) != batch_size or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")


def _interpolate(grid, field, endpoints, outside):
    if outside not in ("raise", "minus_inf"):
        raise ValueError("outside must be 'raise' or 'minus_inf'")
    x, y = endpoints.T
    valid = ((x >= grid.x_deg[0]) & (x <= grid.x_deg[-1])
             & (y >= grid.y_deg[0]) & (y <= grid.y_deg[-1]))
    if not np.all(valid) and outside == "raise":
        raise ValueError("An observed endpoint lies outside the screen/grid bounds; exclude it explicitly")
    ix = np.clip(np.searchsorted(grid.x_deg, x, side="right")-1, 0, len(grid.x_deg)-2)
    iy = np.clip(np.searchsorted(grid.y_deg, y, side="right")-1, 0, len(grid.y_deg)-2)
    tx = (x-grid.x_deg[ix])/(grid.x_deg[ix+1]-grid.x_deg[ix])
    ty = (y-grid.y_deg[iy])/(grid.y_deg[iy+1]-grid.y_deg[iy])
    row = np.arange(len(field))
    field = field.reshape(len(field), *grid.shape)
    result = ((1-tx)*(1-ty)*field[row, iy, ix]
              + tx*(1-ty)*field[row, iy, ix+1]
              + (1-tx)*ty*field[row, iy+1, ix]
              + tx*ty*field[row, iy+1, ix+1])
    return result, valid


def _batch_distribution(grid, fields, means, covariance, rho, value_scale, endpoint_scale,
                         return_distribution=True):
    covariance = covariance*endpoint_scale**2
    inverse = np.linalg.inv(covariance)
    normalizer = np.log(2*np.pi)+0.5*np.linalg.slogdet(covariance)[1]
    delta = grid.points[None, :, :]-means[:, None, :]
    gaussian = -0.5*np.einsum("bpi,bij,bpj->bp", delta, inverse, delta)-normalizer[:, None]
    # Remove a per-event additive field constant: it cancels analytically and
    # avoids loss of precision if a field has a large common background value.
    field_offset = fields[:, :1]
    log_unnormalized = gaussian+rho*(fields-field_offset)/value_scale
    log_integral = logsumexp(log_unnormalized+np.log(grid.weights)[None, :], axis=1)
    log_density = log_unnormalized-log_integral[:, None] if return_distribution else None
    mass = np.exp(log_density)*grid.weights[None, :] if return_distribution else None
    return log_density, mass, log_integral, inverse, normalizer, field_offset[:, 0]


def endpoint_predictions(grid, fields, baseline_means, baseline_covariance, endpoints=None,
                         *, rho=0.0, value_scale=1.0, endpoint_scale=1.0,
                         batch_size=128, outside="raise"):
    """Predict means/covariances and optionally continuous endpoint log densities.

    Only O(batch_size*grid.size) temporary field storage is used. The returned
    covariance is the actual bounded/tilted endpoint covariance, not Sigma.
    ``endpoint_scale`` multiplies baseline SD (so covariance gets its square).
    Grid quadrature is numerical; test resolution before scientific use.
    """
    _controls(rho, value_scale, endpoint_scale, batch_size)
    means, covariance, observed = _geometry(baseline_means, baseline_covariance, endpoints)
    predicted = np.empty_like(means)
    predicted_covariance = np.empty((len(means), 2, 2))
    logpdf = None if observed is None else np.empty(len(means))
    for first in range(0, len(means), int(batch_size)):
        indices = np.arange(first, min(first+int(batch_size), len(means)))
        field = _field_batch(fields, indices, grid, len(means))
        _, mass, log_integral, inverse, normalizer, offset = _batch_distribution(
            grid, field, means[indices], covariance[indices], rho, value_scale, endpoint_scale,
        )
        mean = mass@grid.points
        centered = grid.points[None, :, :]-mean[:, None, :]
        predicted[indices] = mean
        predicted_covariance[indices] = np.einsum("bp,bpi,bpj->bij", mass, centered, centered)
        if observed is not None:
            field_y, valid = _interpolate(grid, field, observed[indices], outside)
            delta_y = observed[indices]-means[indices]
            logpdf[indices] = (-0.5*np.einsum("bi,bij,bj->b", delta_y, inverse, delta_y)
                               - normalizer+rho*(field_y-offset)/value_scale-log_integral)
            logpdf[indices[~valid]] = -np.inf
    return {"mean": predicted, "covariance": predicted_covariance, "logpdf": logpdf,
            "rho": float(rho), "endpoint_scale": float(endpoint_scale),
            "value_scale": float(value_scale), "quadrature": "trapezoid_node_grid"}


def endpoint_logpdf(grid, fields, baseline_means, baseline_covariance, endpoints, **kwargs):
    """Continuous held-out endpoint log density, in log(deg^-2)."""
    rho = kwargs.pop("rho", 0.0)
    value_scale = kwargs.pop("value_scale", 1.0)
    scale = kwargs.pop("endpoint_scale", 1.0)
    batch_size = kwargs.pop("batch_size", 128)
    outside = kwargs.pop("outside", "raise")
    if kwargs:
        raise TypeError(f"Unexpected arguments: {tuple(kwargs)}")
    _controls(rho, value_scale, scale, batch_size)
    means, covariance, observed = _geometry(baseline_means, baseline_covariance, endpoints)
    result = np.empty(len(means))
    for first in range(0, len(means), int(batch_size)):
        indices = np.arange(first, min(first+int(batch_size), len(means)))
        field = _field_batch(fields, indices, grid, len(means))
        _, _, integral, inverse, normalizer, offset = _batch_distribution(
            grid, field, means[indices], covariance[indices], rho, value_scale, scale,
            return_distribution=False,
        )
        field_y, valid = _interpolate(grid, field, observed[indices], outside)
        delta = observed[indices]-means[indices]
        result[indices] = (-0.5*np.einsum("bi,bij,bj->b", delta, inverse, delta)
                           - normalizer+rho*(field_y-offset)/value_scale-integral)
        result[indices[~valid]] = -np.inf
    return result


@dataclass(frozen=True)
class _CellQuadratureRule:
    points: np.ndarray
    weights: np.ndarray
    x_cell: np.ndarray
    y_cell: np.ndarray
    x_fraction: np.ndarray
    y_fraction: np.ndarray


def _cell_quadrature_rule(grid, order):
    """Interior tensor Gauss nodes/physical weights within original cells."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    axes, axis_weights, cells = [], [], []
    for values in (grid.x_deg, grid.y_deg):
        width = np.diff(values)
        midpoint = .5*(values[:-1]+values[1:])
        axes.append((midpoint[:, None]+.5*width[:, None]*nodes).ravel())
        axis_weights.append((.5*width[:, None]*weights).ravel())
        cells.append(np.repeat(np.arange(len(width)), order))
    x, y = np.meshgrid(*axes, indexing="xy")
    fraction = .5*(nodes+1.)
    return _CellQuadratureRule(
        np.column_stack((x.ravel(), y.ravel())),
        np.outer(axis_weights[1], axis_weights[0]).ravel(),
        cells[0], cells[1], np.tile(fraction, len(grid.x_deg)-1),
        np.tile(fraction, len(grid.y_deg)-1),
    )


def endpoint_logpdf_cell_quadrature(
        grid, fields, baseline_means, baseline_covariance, endpoints, *,
        rho=0.0, value_scale=1.0, endpoint_scale=1.0, batch_size=32,
        outside="raise", quadrature_order=3):
    """Continuous endpoint density with higher-accuracy cell-wise quadrature.

    This is the SAME bounded Gaussian-times-exponentiated-bilinear-field model
    as ``endpoint_logpdf``. Only numerical integration of its normalizer
    changes. Each ORIGINAL field cell receives tensor Gauss--Legendre nodes
    (default3x3), with degree-squared physical weights. The original field is
    bilinearly interpolated, NOT re-smoothed or treated as a newly estimated
    map. Observed endpoints retain exact original-grid bilinear interpolation.

    Static fields, event batches and provider(indices) have the same contract
    as the default scorer. Temporary storage is O(batch_size*grid_size*order^2).
    Order3 is not an analytic guarantee: compare higher orders for narrow
    Gaussians, steep utility gradients, or very small between-model margins.
    Existing fitting/default quadrature is deliberately unchanged. A post-hoc
    score must retain training-selected parameters rather than reselecting
    candidates using held-out scores at the revised numerical accuracy.
    """
    _controls(rho, value_scale, endpoint_scale, batch_size)
    if (not np.isscalar(quadrature_order) or not np.isfinite(quadrature_order)
            or int(quadrature_order) != quadrature_order or not 1 <= quadrature_order <= 16):
        raise ValueError("quadrature_order must be an integer from 1 to 16")
    rule = _cell_quadrature_rule(grid, int(quadrature_order))
    means, covariance, observed = _geometry(baseline_means, baseline_covariance, endpoints)
    result = np.empty(len(means))
    for first in range(0, len(means), int(batch_size)):
        indices = np.arange(first, min(first+int(batch_size), len(means)))
        field = _field_batch(fields, indices, grid, len(means))
        source = field.reshape(len(indices), *grid.shape)
        # Tensor interpolation avoids duplicating the whole original field
        # once for each quadrature point, and supports rectangular/uneven axes.
        along_x = ((1-rule.x_fraction)[None, None, :]*source[:, :, rule.x_cell]
                   +rule.x_fraction[None, None, :]*source[:, :, rule.x_cell+1])
        interpolated = ((1-rule.y_fraction)[None, :, None]*along_x[:, rule.y_cell, :]
                        +rule.y_fraction[None, :, None]*along_x[:, rule.y_cell+1, :])
        _, _, integral, inverse, normalizer, offset = _batch_distribution(
            rule, interpolated.reshape(len(indices), -1), means[indices], covariance[indices],
            rho, value_scale, endpoint_scale, return_distribution=False,
        )
        field_y, valid = _interpolate(grid, field, observed[indices], outside)
        delta = observed[indices]-means[indices]
        result[indices] = (-.5*np.einsum("bi,bij,bj->b", delta, inverse, delta)
                           -normalizer+rho*(field_y-offset)/value_scale-integral)
        result[indices[~valid]] = -np.inf
    return result


def interpolate_field(grid, fields, points, *, batch_size=128, outside="raise"):
    """Bilinear expected-reward values, with no snapping to grid nodes.

    ``points`` is (event,2), and fields may be static, event-specific, or a
    provider. outside='nan' explicitly represents unsupported points.
    """
    if outside not in ("raise", "nan"):
        raise ValueError("outside must be 'raise' or 'nan'")
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.all(np.isfinite(points)):
        raise ValueError("points must be finite (event,2) coordinates")
    result = np.empty(len(points))
    for first in range(0, len(points), int(batch_size)):
        indices = np.arange(first, min(first+int(batch_size), len(points)))
        field = _field_batch(fields, indices, grid, len(points))
        values, valid = _interpolate(grid, field, points[indices],
                                     "raise" if outside == "raise" else "minus_inf")
        result[indices] = values
        result[indices[~valid]] = np.nan
    return result


def sample_endpoints(grid, fields, baseline_means, baseline_covariance, *, rho=0.0,
                     value_scale=1.0, endpoint_scale=1.0, seed=None,
                     max_proposals_per_event=1000000):
    """Continuous rejection samples from the bounded endpoint model.

    Propose from the untruncated baseline Gaussian, reject off-screen points,
    then accept with exp(rho*(bilinear F(y)-max(F))/value_scale). This samples
    the continuous bilinear-field model without snapping or quadrature-cell
    jitter. It may be slow for near-impossible off-screen baselines or very
    large pull; the proposal cap raises rather than returning biased samples.
    """
    _controls(rho, value_scale, endpoint_scale, 1)
    means, covariance, _ = _geometry(baseline_means, baseline_covariance)
    rng = np.random.default_rng(seed)
    samples = np.empty_like(means)
    proposal_counts = np.empty(len(means), dtype=int)
    for event in range(len(means)):
        field = _field_batch(fields, np.array([event]), grid, len(means))
        maximum = float(np.max(field))
        count = 0
        while count < max_proposals_per_event:
            batch = min(128, max_proposals_per_event-count)
            proposals = rng.multivariate_normal(means[event],
                                                covariance[event]*endpoint_scale**2,
                                                size=batch)
            repeated = np.broadcast_to(field, (batch, field.shape[1]))
            value, valid = _interpolate(grid, repeated, proposals, "minus_inf")
            accepted = valid & (np.log(rng.uniform(size=batch))
                                <= rho*(value-maximum)/value_scale)
            if accepted.any():
                first = int(np.flatnonzero(accepted)[0])
                samples[event] = proposals[first]
                proposal_counts[event] = count+first+1
                break
            count += batch
        else:
            raise RuntimeError(f"Endpoint rejection sampler exhausted proposals for event {event}")
    return {"endpoints": samples, "proposal_counts": proposal_counts,
            "sampler": "continuous_gaussian_rejection_with_bilinear_field"}


def fit_spatial_pull(grid, fields, baseline_means, baseline_covariance, endpoints,
                     train_mask, *, rho_bounds=(0.0, 20.0), value_scale=1.0,
                     fit_scale=False, scale_bounds=(0.5, 3.0), initial_rho=1.0,
                     initial_scale=1.0, event_weights=None, batch_size=128,
                     maxiter=100):
    """Fit rho (and optionally one endpoint-SD scale) on training events only.

    Baseline means/covariances must themselves be estimated without held-out
    endpoints. No field, scaling, or hyperparameter selection uses held-out
    data here. All-event predictions are produced only after fitting. Supply
    rho_bounds=(0,0) to fit a null model, with the same optional noise scale.
    The returned boundary flag is not an identifiability/confidence interval.
    If every positive-weight training field is spatially constant, rho cancels
    from its density exactly and is fixed to its lower bound; scale can still
    be fitted. ``pull_identified`` only flags this exact flat-field degeneracy:
    True is NOT evidence of general parameter identifiability.
    """
    means, covariance, observed = _geometry(baseline_means, baseline_covariance, endpoints)
    mask = np.asarray(train_mask)
    if mask.shape != (len(means),) or mask.dtype != np.bool_ or not mask.any():
        raise ValueError("train_mask must be an explicit nonempty Boolean event mask")
    weights = np.ones(len(means)) if event_weights is None else np.asarray(event_weights, dtype=float)
    if (weights.shape != (len(means),) or not np.all(np.isfinite(weights))
            or np.any(weights < 0) or weights[mask].sum() <= 0):
        raise ValueError("event_weights must be nonnegative finite event weights with positive training mass")
    bounds = np.asarray(rho_bounds, dtype=float)
    if bounds.shape != (2,) or not np.all(np.isfinite(bounds)) or bounds[0] < 0 or bounds[1] < bounds[0]:
        raise ValueError("rho_bounds must be finite, ordered and nonnegative")
    scales = np.asarray(scale_bounds, dtype=float)
    if scales.shape != (2,) or not np.all(np.isfinite(scales)) or scales[0] <= 0 or scales[1] < scales[0]:
        raise ValueError("scale_bounds must be finite, ordered and positive")
    train = np.flatnonzero(mask & (weights > 0))

    def training_fields(indices):
        return _field_batch(fields, train[indices], grid, len(means))

    history = []
    def objective(parameters):
        rho, scale = parameters
        logpdf = endpoint_logpdf(
            grid, training_fields, means[train], covariance[train], observed[train],
            rho=rho, endpoint_scale=scale, value_scale=value_scale, batch_size=batch_size,
        )
        loss = -float(np.average(logpdf, weights=weights[train]))
        history.append({"rho": float(rho), "endpoint_scale": float(scale), "training_nll": loss})
        return loss

    free_scale = bool(fit_scale and scales[1] > scales[0])
    fixed_rho = float(np.clip(initial_rho, *bounds))
    fixed_scale = float(np.clip(initial_scale, *scales)) if fit_scale else float(initial_scale)
    _controls(fixed_rho, value_scale, fixed_scale, batch_size)
    # A constant field's additive spatial utility cancels in normalization.
    # Diagnose this on training fields only (with positive event weights),
    # without materializing the full event-by-grid history. Do not use test
    # maps to choose a nominally fitted rho for a flat training objective.
    pull_identified = False
    for first in range(0, len(train), int(batch_size)):
        indices = np.arange(first, min(first+int(batch_size), len(train)))
        field = training_fields(indices)
        if np.any(field != field[:, :1]):
            pull_identified = True
            break
    if not pull_identified:
        fixed_rho = float(bounds[0])
    free_rho = bool(bounds[1] > bounds[0] and pull_identified)
    if free_rho and free_scale:
        result = minimize(lambda x: objective((x[0], np.exp(x[1]))),
                          [fixed_rho, np.log(fixed_scale)], method="L-BFGS-B",
                          bounds=[tuple(bounds), tuple(np.log(scales))],
                          options={"maxiter": int(maxiter), "ftol": 1e-11})
        candidates = [(float(result.x[0]), float(np.exp(result.x[1])))]
        # Constrained zero pull is scientifically important; optimize its
        # scale too, rather than trusting finite-difference boundary behavior.
        for boundary in bounds:
            edge = minimize_scalar(lambda s: objective((boundary, np.exp(s))),
                                   bounds=tuple(np.log(scales)), method="bounded",
                                   options={"maxiter": int(maxiter), "xatol": 1e-7})
            candidates.append((float(boundary), float(np.exp(edge.x))))
    elif free_rho or free_scale:
        variable_bounds = tuple(bounds) if free_rho else tuple(np.log(scales))
        decode = (lambda v: (v, fixed_scale)) if free_rho else (lambda v: (fixed_rho, np.exp(v)))
        result = minimize_scalar(lambda v: objective(decode(v)), bounds=variable_bounds,
                                 method="bounded", options={"maxiter": int(maxiter), "xatol": 1e-7})
        candidates = [decode(result.x), decode(variable_bounds[0]), decode(variable_bounds[1])]
    else:
        result = None
        candidates = [(fixed_rho, fixed_scale)]
    candidate_loss = [objective(candidate) for candidate in candidates]
    rho, scale = candidates[int(np.argmin(candidate_loss))]
    prediction = endpoint_predictions(
        grid, fields, means, covariance, observed, rho=rho, value_scale=value_scale,
        endpoint_scale=scale, batch_size=batch_size,
    )
    def score(indices):
        return (-float(np.average(prediction["logpdf"][indices], weights=weights[indices]))
                if np.any(indices) and weights[indices].sum() > 0 else np.nan)
    message = "fixed readout" if result is None else str(result.message)
    if not pull_identified:
        message = "spatially constant training fields; rho not identified"+(
            "; endpoint-scale optimizer: "+message if result is not None else "")
    return {**prediction, "training_nll": score(mask), "heldout_nll": score(~mask),
            "train_mask": mask.copy(), "n_training_events": int(mask.sum()),
            "n_heldout_events": int((~mask).sum()), "history": history,
            "optimizer_success": True if result is None else bool(result.success),
            "optimizer_message": message,
            "scale": float(scale),
            "success": True if result is None else bool(result.success),
            "message": message, "pull_identified": pull_identified,
            "rho_at_boundary": bool(np.isclose(rho, bounds, atol=1e-5).any()),
            "scale_at_boundary": bool(fit_scale and np.isclose(scale, scales, atol=1e-5).any()),
            "likelihood_kind": "bounded_spatial_endpoint_density"}


def compare_spatial_fields(grid, fields_a, fields_b, baseline_means, baseline_covariance,
                            *, rho_a=1.0, rho_b=None, value_scale=1.0,
                            endpoint_scale_a=1.0, endpoint_scale_b=None, batch_size=128):
    """Conditional endpoint KL and predicted-mean separation on identical histories.

    These integrate distributions, not a sample of actual saccade endpoints.
    They diagnose observation/readout sensitivity, not empirical significance
    and not full future closed-loop divergence between agents.
    """
    rho_b = rho_a if rho_b is None else rho_b
    endpoint_scale_b = endpoint_scale_a if endpoint_scale_b is None else endpoint_scale_b
    for rho, scale in ((rho_a, endpoint_scale_a), (rho_b, endpoint_scale_b)):
        _controls(rho, value_scale, scale, batch_size)
    means, covariance, _ = _geometry(baseline_means, baseline_covariance)
    kl_ab, kl_ba, separation = (np.empty(len(means)) for _ in range(3))
    for first in range(0, len(means), int(batch_size)):
        indices = np.arange(first, min(first+int(batch_size), len(means)))
        a, ma, *_ = _batch_distribution(
            grid, _field_batch(fields_a, indices, grid, len(means)), means[indices],
            covariance[indices], rho_a, value_scale, endpoint_scale_a,
        )
        b, mb, *_ = _batch_distribution(
            grid, _field_batch(fields_b, indices, grid, len(means)), means[indices],
            covariance[indices], rho_b, value_scale, endpoint_scale_b,
        )
        kl_ab[indices] = np.maximum(np.sum(ma*(a-b), axis=1), 0.0)
        kl_ba[indices] = np.maximum(np.sum(mb*(b-a), axis=1), 0.0)
        separation[indices] = np.linalg.norm((ma-mb)@grid.points, axis=1)
    return {"kl_a_to_b_nats": kl_ab, "kl_b_to_a_nats": kl_ba,
            "mean_endpoint_separation_deg": separation}


def composite_mean_nll(transition_cross_entropy, endpoint_nll, *, endpoint_weight,
                        transition_weights=None, endpoint_weights=None):
    """Explicit composite score, NOT a claim of independent observations.

    Inputs are per-transition CE and per-saccade negative log densities. First
    compute their separately weighted means, then sum CE+w*endpoint_NLL.
    w must be fixed before the held-out evaluation. It cannot be interpreted
    as an exact joint likelihood if transition posteriors derive from the same
    gaze/endpoints. No effective sample-size or standard-error claim is made.
    """
    if not np.isfinite(endpoint_weight) or endpoint_weight < 0:
        raise ValueError("endpoint_weight must be fixed, finite and nonnegative")
    def mean(values, weights):
        values = np.asarray(values, dtype=float)
        if values.ndim != 1 or not len(values) or not np.all(np.isfinite(values)):
            raise ValueError("Loss terms must be nonempty finite one-dimensional arrays")
        if weights is not None:
            weights = np.asarray(weights, dtype=float)
            if (weights.shape != values.shape or not np.all(np.isfinite(weights))
                    or np.any(weights < 0) or weights.sum() <= 0):
                raise ValueError("Score weights must be finite, nonnegative and have positive sum")
        return float(np.average(values, weights=weights))
    transition = mean(transition_cross_entropy, transition_weights)
    endpoint = mean(endpoint_nll, endpoint_weights)
    return {"transition_mean_cross_entropy": transition, "endpoint_mean_nll": endpoint,
            "endpoint_weight": float(endpoint_weight),
            "composite_mean_nll": transition+endpoint_weight*endpoint,
            "objective_kind": "composite_not_exact_joint"}
