"""Physical-rate conventions shared by associative VL2 simulation and replay.

This module does not implement a learner. It defines units, versioned options,
and the quadrature used by the NumPy and JAX implementations. Old artifacts with
no explicit option retain the legacy convention; new analyses select a rate mode.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

SCHEMA = "vl2-associative-rate-v3"
UPDATE_CODES = {"legacy": 0, "rate_local": 1, "rate_shared": 2}


def settings(options=None):
    options = {} if options is None else options
    update = str(options.get("associative_update", options.get("update", "legacy"))).strip().lower()
    if update not in UPDATE_CODES:
        raise ValueError("associative_update must be legacy, rate_local, or rate_shared")
    area = float(options.get("associative_reference_area_deg2", options.get("reference_area_deg2", 1.0)))
    cap = float(options.get("associative_max_rate_per_s", options.get("max_rate_per_s", 30.0)))
    if not np.isfinite(area) or area <= 0 or not np.isfinite(cap) or cap <= 0:
        raise ValueError("Associative reference area and maximum rate must be finite and positive")
    return dict(update=update, code=UPDATE_CODES[update],
                reference_area_deg2=area, max_rate_per_s=cap, schema=SCHEMA)


def grid_axis(n, half_range, update="legacy"):
    if int(n) != n or n < 3 or not np.isfinite(half_range) or half_range <= 0:
        raise ValueError("Grid size >=3 and a positive finite half range are required")
    n = int(n)
    if update == "legacy":
        return np.linspace(-half_range, half_range, n)
    if update not in UPDATE_CODES:
        raise ValueError("Unknown associative update mode")
    # Equal-area cells tile the fixed display domain, including boundary cells.
    return -half_range + (np.arange(n)+.5)*(2*half_range/n)


def cell_area(grid):
    grid = np.asarray(grid, dtype=float)
    if grid.ndim != 2 or grid.shape[1] != 2:
        raise ValueError("grid must have shape (n_locations, 2)")
    axes = [np.unique(grid[:, axis]) for axis in range(2)]
    if any(len(axis) < 2 for axis in axes):
        raise ValueError("A two-dimensional regular grid is required")
    steps = [np.diff(axis) for axis in axes]
    if any(not np.allclose(step, step[0], rtol=1e-8, atol=1e-12) for step in steps):
        raise ValueError("Grid spacing must be uniform along each axis")
    return float(steps[0][0]*steps[1][0])


def initial_field(prior, initial_rate, dt, options=None):
    config = settings(options)
    prior = np.asarray(prior, dtype=float)
    if (not np.isfinite(initial_rate) or initial_rate <= 0 or not np.isfinite(dt)
            or dt <= 0 or np.any(~np.isfinite(prior)) or np.any(prior < 0)
            or np.max(prior) <= 0):
        raise ValueError("Positive initial rate, timestep, and nonnegative nonzero prior required")
    shape = prior/np.max(prior)
    if config["code"] == 0:
        cap = 1.0/max(1.0-np.exp(-initial_rate*dt), 1e-6)
        return np.clip(shape, 1e-9, cap), float(initial_rate), float(cap)
    if initial_rate >= config["max_rate_per_s"]:
        raise ValueError("Initial reward rate must be below the maximum physical rate")
    return (np.clip(initial_rate*shape, 1e-9, config["max_rate_per_s"]),
            1.0, config["max_rate_per_s"])


def gaussian_mass(grid, mean, sd, area=None):
    """Truncated isotropic Gaussian probability in equal square grid cells.

    Supports one mean (2,) or multiple means (...,2). Tiny sensory SDs remain
    tiny rather than being changed to a mesh-dependent sensory-width floor.
    The result has shape (locations, ...) and sums to one per mean.
    """
    grid, mean, sd = np.asarray(grid, float), np.asarray(mean, float), np.asarray(sd, float)
    if np.any(~np.isfinite(sd)) or np.any(sd <= 0):
        raise ValueError("Sensory SD must be finite and positive")
    area = cell_area(grid) if area is None else float(area)
    if area <= 0 or not np.isfinite(area):
        raise ValueError("Grid cell area must be finite and positive")
    half_width = .5*np.sqrt(area)
    n_axis = int(np.sqrt(len(grid)))
    if n_axis*n_axis != len(grid):
        raise ValueError("A square meshgrid is required")

    def axis_probability(axis, coordinate):
        difference = axis.reshape((n_axis,)+(1,)*(mean.ndim-1))-mean[..., coordinate]
        upper, lower = (difference+half_width)/sd, (difference-half_width)/sd
        # Complementary tails avoid cancellation of two CDFs close to one.
        return np.maximum(np.where(lower > 0,
            ndtr(-lower)-ndtr(-upper), ndtr(upper)-ndtr(lower)), 0.0)

    px = axis_probability(grid[:n_axis, 0], 0)
    py = axis_probability(grid[::n_axis, 1], 1)
    mass = (py[:, None, ...]*px[None, ...]).reshape((len(grid),)+mean.shape[:-1])
    total = mass.sum(axis=0, keepdims=True)
    if np.any(total <= np.finfo(float).tiny):
        raise ValueError("Sensory mean is too far outside the grid to resolve a cue")
    return mass/total


def prepared_metadata(grid, options=None):
    config = settings(options)
    return dict(associative_update_code=np.asarray(config["code"], dtype=np.int32),
                associative_reference_area=np.asarray(config["reference_area_deg2"]),
                grid_cell_area=np.asarray(cell_area(grid)))


def gaussian_axis_masses(grid, mean, sd, area=None):
    """Compact separable cue cache: (..., n_axis), not (..., n_locations)."""
    grid, mean, sd = np.asarray(grid, float), np.asarray(mean, float), np.asarray(sd, float)
    area = cell_area(grid) if area is None else float(area)
    n_axis = int(np.sqrt(len(grid)))
    half_width = .5*np.sqrt(area)
    outputs = []
    for coordinate, axis in enumerate((grid[:n_axis, 0], grid[::n_axis, 1])):
        difference = axis-mean[..., coordinate, None]
        upper = (difference+half_width)/sd[..., None]
        lower = (difference-half_width)/sd[..., None]
        mass = np.maximum(np.where(lower > 0,
            ndtr(-lower)-ndtr(-upper), ndtr(upper)-ndtr(lower)), 0.0)
        outputs.append(mass/np.maximum(mass.sum(axis=-1, keepdims=True), np.finfo(float).tiny))
    return tuple(outputs)
