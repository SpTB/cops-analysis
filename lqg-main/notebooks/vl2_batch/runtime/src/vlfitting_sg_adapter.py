"""Local cluster adapter adding SG without changing the six frozen learners.

All spatial equations are delegated to the validated vlfitting_surprise module.
The adapter only supplies coordinates, common alignment and objective gradients.
"""
from __future__ import annotations

import numpy as np

MODEL = "surprise_gated_rw"


def canonical_model(model):
    return MODEL if str(model).lower() in {MODEL, "sg", "surprise-gain"} else model


def physical_triangle_projection(point, gradient, gain_bounds=(0., 5.)):
    """Unit-step physical KKT residual on low <= base <= high <= upper.

    This is valid even at base=high or at the all-upper vertex where the
    base/fraction coordinate transform is singular. It never edits its inputs.
    """
    point, gradient = np.asarray(point, float), np.asarray(gradient, float)
    low, upper = map(float, gain_bounds)
    target = point-gradient
    if low <= target[0] <= target[1] <= upper:
        return gradient.copy()
    vertices = [np.array([low, low]), np.array([low, upper]), np.array([upper, upper])]
    candidates = []
    for first, second in zip(vertices, vertices[1:]+vertices[:1]):
        edge = second-first
        fraction = np.clip(np.dot(target-first, edge)/np.dot(edge, edge), 0., 1.)
        candidates.append(first+fraction*edge)
    closest = min(candidates, key=lambda p: float(np.sum((p-target)**2)))
    return point-closest


class CoreAdapter:
    """Per-worker proxy; there is no mutation or monkeypatch of production code."""

    def __init__(self, core, config):
        self.core = core
        self.config = dict(config)
        self.persistence_sec = float(config.get("sg_persistence_sec", 10.))
        if not np.isfinite(self.persistence_sec) or self.persistence_sec <= 0:
            raise ValueError("sg_persistence_sec must be finite and positive")

    def __getattr__(self, name):
        return getattr(self.core, name)

    def learner_coordinates(self, model, **options):
        if canonical_model(model) != MODEL:
            return self.core.learner_coordinates(model, **options)
        low, upper = map(float, options["gain_bounds"])
        if not np.isfinite([low,upper]).all() or not 0 <= low < upper:
            raise ValueError("SG requires finite ordered nonnegative gain bounds")
        span = upper-low
        return [list(options["gain_bounds"]), [0., 1.]], [
            np.array([low+.04*span, .25]),
            np.array([low+.25*span, .50]),
            np.array([low+.50*span, .90])]

    def decode_parameters(self, model, coordinates, **options):
        if canonical_model(model) != MODEL:
            return self.core.decode_parameters(model, coordinates, **options)
        base, fraction = map(float, coordinates)
        upper = float(options["gain_bounds"][1])
        return dict(gain_base=base, gain_high=base+fraction*(upper-base))

    def replay_history(self, model, parameters, history, *, engine="jax"):
        if canonical_model(model) != MODEL:
            import vlfitting_learners as learners
            return learners.replay_values(model, parameters, history, engine=engine)
        import vlfitting_surprise as surprise
        return surprise.replay_values(parameters, history, engine=engine,
                                      persistence_sec=self.persistence_sec)

    def replay_aligned(self, prepared, model, parameters, active_sessions=None):
        if canonical_model(model) != MODEL:
            return self.core.replay_aligned(prepared, model, parameters, active_sessions=active_sessions)
        parts = []
        for index, (history, (alignment, rows)) in enumerate(zip(prepared["histories"], prepared["operators"])):
            if active_sessions is not None and not active_sessions[index]:
                parts.append(np.zeros((len(rows), 2)))
            else:
                raw = np.asarray(self.replay_history(model, parameters, history, engine=prepared["engine"]))
                parts.append(self.core._alignment_values(raw, alignment, rows))
        values = np.concatenate(parts)
        if not np.isfinite(values).all():
            raise ValueError("SG produced nonfinite common-score values")
        return values

    def _forward_learner_objective(self, model, prepared, arrays, weight, options, likelihood, l2):
        if canonical_model(model) != MODEL:
            return self.core._forward_learner_objective(model, prepared, arrays, weight, options, likelihood, l2)
        import jax
        import jax.numpy as jnp
        import vlfitting_learners as learners
        import vlfitting_surprise as surprise
        active = [bool(np.any(weight[a:b] > 0)) for a, b in prepared["session_ranges"]]
        histories = tuple(learners.prepare_jax_arrays(h) for i, h in enumerate(prepared["histories"]) if active[i])
        operators = tuple((jnp.asarray(h["inverse_order"]), jnp.asarray(op["destination_rows"]),
            jnp.asarray(op["source_rows"]), jnp.asarray(op["weights"]), jnp.asarray(rows))
            for i, (h, (op, rows)) in enumerate(zip(prepared["histories"], prepared["operators"])) if active[i])
        ranges = [r for i, r in enumerate(prepared["session_ranges"]) if active[i]]
        static = {k:jnp.asarray(v) for k,v in arrays.items()}
        weights = jnp.asarray(weight)
        upper = float(options["gain_bounds"][1])

        def function(physical, theta, histories, operators, static, weights):
            all_values = jnp.zeros((len(weight), 2), dtype=physical.dtype)
            for history, (inverse, dst, src, aw, rows), (start, stop) in zip(histories, operators, ranges):
                values = surprise.replay_jax(physical, history, inverse, persistence_sec=self.persistence_sec)
                updates = aw[:, None]*values[src]
                numerator = jnp.zeros_like(values, dtype=updates.dtype).at[dst].add(updates).astype(values.dtype)
                denominator = jnp.zeros(values.shape[0], dtype=aw.dtype).at[dst].add(aw)
                all_values = all_values.at[start:stop].set((numerator/jnp.maximum(denominator[:, None], 1e-20))[rows])
            return self.core.objective(theta, static, all_values, weights,
                likelihood=likelihood, l2=l2, xp=jnp)

        both = jax.jit(lambda p, theta, h, o, a, w:
            (function(p, theta, h, o, a, w), jax.jacfwd(function, argnums=0)(p, theta, h, o, a, w)))
        cache = {}

        def at_physical(physical, theta):
            physical, theta = np.asarray(physical, float), np.asarray(theta, float)
            key = (physical.tobytes(), theta.tobytes())
            if cache.get("key") != key:
                value, gradient = both(jnp.asarray(physical), jnp.asarray(theta), histories, operators, static, weights)
                cache.update(key=key, value=float(value), gradient=np.asarray(gradient, float))
            return cache["value"], cache["gradient"].copy()

        def physical_evaluate(point, theta):
            base, fraction = np.asarray(point,float)
            return at_physical(np.array([base,base+fraction*(upper-base)]),theta)

        def evaluate(point, theta):
            value, physical_gradient = physical_evaluate(point, theta)
            base, fraction = np.asarray(point, float)
            coordinate_gradient = np.array([physical_gradient[0]+(1-fraction)*physical_gradient[1],
                                             (upper-base)*physical_gradient[1]])
            return value, coordinate_gradient

        evaluate.physical_evaluate = physical_evaluate
        evaluate.at_physical = at_physical
        return evaluate
