"""Small, JSON-safe diagnostics; no fitting or alternative learning equations.

ClippingCounters consumes summaries from the frozen NumPy recurrence. It
never retains spatial arrays, per-update histories, or changes an update.
Gradient helpers operate only on supplied gradients or a caller's objective.
"""
from __future__ import annotations

import math

import numpy as np

CLIPPING_SCHEMA = "vl2-attempted-clipping-v1"


def _empty_counts():
    return dict(lower_hits=0, upper_hits=0, evaluated_cells=0, update_count=0,
                lower_update_count=0, upper_update_count=0, clipped_update_count=0)


def _fractions(counts):
    result = dict(counts)
    denominator = counts["evaluated_cells"]
    result.update(lower_fraction=counts["lower_hits"]/denominator if denominator else 0.,
                  upper_fraction=counts["upper_hits"]/denominator if denominator else 0.,
                  clipped_fraction=(counts["lower_hits"]+counts["upper_hits"])/denominator if denominator else 0.)
    updates = counts["update_count"]
    result.update(lower_update_fraction=counts["lower_update_count"]/updates if updates else 0.,
                  upper_update_fraction=counts["upper_update_count"]/updates if updates else 0.,
                  clipped_update_fraction=counts["clipped_update_count"]/updates if updates else 0.)
    return result


class ClippingCounters:
    """Bounded accumulator for strict RAW < floor or RAW > ceiling events.

    ``update_count`` counts calls to ``clip`` with a positive-duration omission
    segment or an observed reward, separately for each field component. The
    denominator includes every cell evaluated by those actual update calls,
    even when its gain or eligibility is zero. Equality with a bound does not
    count as clipping. Missing-evidence/refractory intervals insert no updates.
    Update-incidence fractions separately report how often at least one cell
    clips, even when a small clipped region makes the all-cell fraction tiny.
    """
    def __init__(self):
        self.aggregate = _empty_counts()
        self.components = {}
        self.events = {}
        self.component_events = {}

    def __call__(self, summary):
        component, event = str(summary["component"]), str(summary["event"])
        increments = {name:int(summary[name]) for name in
                      ("lower_hits","upper_hits","evaluated_cells","update_count")}
        lower_update = int(increments["lower_hits"] > 0)
        upper_update = int(increments["upper_hits"] > 0)
        increments.update(lower_update_count=lower_update, upper_update_count=upper_update,
                          clipped_update_count=int(bool(lower_update or upper_update)))
        targets = (self.aggregate,
                   self.components.setdefault(component, _empty_counts()),
                   self.events.setdefault(event, _empty_counts()),
                   self.component_events.setdefault(component, {}).setdefault(event, _empty_counts()))
        for counts in targets:
            for name, value in increments.items():
                counts[name] += value

    def result(self):
        return dict(schema=CLIPPING_SCHEMA, available=True,
            measurement="strict_raw_preclip_update_attempts_not_bound_occupancy",
            scope="complete_supplied_physical_session_history",
            engine="numpy_float64_reference", lower_bound=1e-9,
            denominator="all_cells_in_actual_component_update_calls",
            update_fraction_denominator="actual_component_update_calls",
            aggregate=_fractions(self.aggregate),
            by_component={key:_fractions(value) for key,value in self.components.items()},
            by_event={key:_fractions(value) for key,value in self.events.items()},
            by_component_event={component:{event:_fractions(value) for event,value in events.items()}
                                for component,events in self.component_events.items()},
            interpretation="Numerical clipping frequency is a diagnostic, not an identification or convergence test.")


def unavailable_clipping(reason):
    return dict(schema=CLIPPING_SCHEMA, available=False, reason=str(reason),
                measurement="strict_raw_preclip_update_attempts_not_bound_occupancy")


def physical_coordinates_gradient(model, coordinates, gradient, config):
    """Convert the DT fraction-coordinate gradient to physical gain units.

    No objective is evaluated here. At the ``maximum`` kink the coordinate
    map is nondifferentiable; the reported conversion explicitly uses JAX's
    symmetric tie derivative. A collapsed fast span cannot be inverted.
    """
    point, grad = np.asarray(coordinates,float), np.asarray(gradient,float)
    if point.ndim != 1 or point.shape != grad.shape or not np.isfinite([point,grad]).all():
        raise ValueError("Coordinates and gradient must be matching finite vectors")
    if model == "dual_timescale":
        if len(point) != 3:
            raise ValueError("DT requires slow, fast fraction, and fast weight")
        slow, fraction, _ = point
        minimum, gap = float(config.get("fast_min",1.5)), float(config.get("min_gap",1.))
        ceiling = config.get("fast_max")
        ceiling = float(config.get("gain_bounds",(0.,5.))[1] if ceiling is None else ceiling)
        lower = max(minimum,slow+gap)
        span = ceiling-lower
        kink = bool(slow+gap == minimum)
        near_kink = bool(np.isclose(slow+gap,minimum,rtol=0.,atol=1e-12))
        derivative = .5 if kink else float(slow+gap > minimum)
        singular = bool(span <= 0.)
        physical = ([None,None,float(grad[2])] if singular else
                    [float(grad[0]-grad[1]*(1-fraction)*derivative/span),
                     float(grad[1]/span),float(grad[2])])
        return dict(coordinate_names=["alpha_slow","fast_fraction","fast_weight"],
            coordinate_gradient=grad.tolist(),
            physical_names=["alpha_slow","alpha_fast","fast_weight"],
            physical_gradient=physical, nondifferentiable=kink, near_nondifferentiable=near_kink, singular=singular,
            fast_lower=float(lower), fast_span=float(span),
            d_fast_lower_d_slow=derivative,
            notes=(["DT fraction map has a maximum kink; conversion uses JAX's 0.5 tie derivative."] if kink else [])+
                  (["Collapsed fast span prevents recovery of an unconstrained physical gain gradient."] if singular else []))
    names = (["alpha","eta"] if model == "pearce_hall" else
             [] if model in {"no_learning","ideal_observer"} else ["alpha"])
    if len(point) != len(names):
        raise ValueError("Learner coordinate dimension differs from model")
    return dict(coordinate_names=names, coordinate_gradient=grad.tolist(),
                physical_names=names, physical_gradient=grad.tolist(),
                nondifferentiable=False, singular=False, notes=[])


def projected_gradient_diagnostics(point, gradient, bounds, names=None, *, tolerance=1e-8):
    """Box KKT diagnostic in the FULL scientific domain supplied by caller.

    For an eta=0 candidate pass eta's complete [0,1] domain, never the fixed
    optimizer subproblem. DT coupled constraints require a polygon projection
    in physical units rather than applying a physical box independently.
    """
    point, gradient = np.asarray(point,float), np.asarray(gradient,float)
    bounds = np.asarray(bounds,float).reshape((-1,2))
    if point.ndim != 1 or point.shape != gradient.shape or len(point) != len(bounds):
        raise ValueError("Point, gradient, and bounds dimensions differ")
    if not np.isfinite([point,gradient]).all() or np.isnan(bounds).any() or (bounds[:,0] > bounds[:,1]).any():
        raise ValueError("Invalid point, gradient, or bound")
    if ((point < bounds[:,0]-tolerance)|(point > bounds[:,1]+tolerance)).any():
        raise ValueError("Point lies outside supplied full domain")
    names = list(names) if names is not None else [f"x{i}" for i in range(len(point))]
    if len(names) != len(point):
        raise ValueError("Gradient names do not match coordinates")
    lower, upper = point <= bounds[:,0]+tolerance, point >= bounds[:,1]-tolerance
    fixed = bounds[:,0] == bounds[:,1]
    projected = gradient.copy()
    projected[fixed | (lower & (gradient > 0.)) | (upper & (gradient < 0.))] = 0.
    return dict(names=names, raw_gradient=gradient.tolist(), projected_gradient=projected.tolist(),
                raw_inf_norm=float(np.max(np.abs(gradient))) if len(gradient) else 0.,
                projected_inf_norm=float(np.max(np.abs(projected))) if len(projected) else 0.,
                projected_l2_norm=float(np.linalg.norm(projected)),
                at_lower=lower.tolist(), at_upper=upper.tolist(), fixed=fixed.tolist(),
                tolerance=float(tolerance), interpretation="full_domain_box_first_order_KKT_residual")


def bound_aware_finite_difference(function, point, bounds, *, relative_step=1e-5, absolute_step=1e-7):
    """Second-order central/interior or one-sided/edge objective differences.

    Points are never evaluated beyond bounds. The caller supplies its exact
    training objective with readout fixed; this helper cannot choose data or
    compute a likelihood. Fixed coordinates return ``None``, not a misleading
    zero derivative. Duplicate evaluations are cached only within this call.
    """
    point, bounds = np.asarray(point,float), np.asarray(bounds,float).reshape((-1,2))
    if point.ndim != 1 or len(point) != len(bounds) or not np.isfinite(point).all():
        raise ValueError("Point and bounds dimensions differ or point is nonfinite")
    if np.isnan(bounds).any() or (bounds[:,0] > bounds[:,1]).any() or ((point < bounds[:,0])|(point > bounds[:,1])).any():
        raise ValueError("Invalid finite-difference domain")
    if relative_step <= 0 or absolute_step <= 0:
        raise ValueError("Finite-difference steps must be positive")
    cache = {}
    def evaluate(candidate):
        key = tuple(map(float,candidate))
        if key not in cache:
            value = float(function(candidate.copy()))
            if not math.isfinite(value):
                raise ValueError("Finite-difference objective is nonfinite")
            cache[key] = value
        return cache[key]
    gradient, methods, steps = [], [], []
    for axis,(lower,upper) in enumerate(bounds):
        if lower == upper:
            gradient.append(None); methods.append("fixed"); steps.append(0.)
            continue
        h = max(float(absolute_step),float(relative_step)*max(1.,abs(float(point[axis]))))
        left_room, right_room = point[axis]-lower, upper-point[axis]
        shift = np.zeros_like(point)
        if min(left_room,right_room) >= h:
            shift[axis] = h
            derivative = (evaluate(point+shift)-evaluate(point-shift))/(2*h)
            method = "central_second_order"
        else:
            direction = 1. if right_room >= left_room else -1.
            room = max(left_room,right_room)
            h = min(h,room/2.)
            if h <= 0 or point[axis]+direction*h == point[axis]:
                gradient.append(None); methods.append("unresolvable_step"); steps.append(0.)
                continue
            shift[axis] = direction*h
            derivative = direction*(-3*evaluate(point)+4*evaluate(point+shift)-evaluate(point+2*shift))/(2*h)
            method = "forward_second_order" if direction > 0 else "backward_second_order"
        gradient.append(float(derivative)); methods.append(method); steps.append(float(h))
    return dict(gradient=gradient, methods=methods, steps=steps, evaluations=len(cache),
                relative_step=float(relative_step), absolute_step=float(absolute_step),
                interpretation="fixed_readout_exact_supplied_objective_bound_aware_second_order")
