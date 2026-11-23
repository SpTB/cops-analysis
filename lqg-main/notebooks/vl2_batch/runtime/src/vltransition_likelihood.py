"""Learner-independent scoring of competing-hazard transition models.

Both modes describe the SAME finite-interval model: one exit event at most,
with competing destinations. event_exposure factors the score into survival
and event terms; it is not the continuous-time approximation that replaces
the event probability with rate*duration. Soft posterior transition counts,
hard state transitions, and partially masked risk sets are supported.
"""
from __future__ import annotations

import numpy as np

PROBABILITY_FLOOR = 1e-12
LIKELIHOODS = ('discrete', 'event_exposure')


def normalize_likelihood(value):
    value = str(value).strip().lower().replace('-', '_')
    if value not in LIKELIHOODS:
        raise ValueError(f'likelihood must be one of {LIKELIHOODS}, got {value!r}')
    return value


def competing_probabilities(exit_rates, duration, *, xp=np):
    """Return categorical stay/exit probabilities from nonnegative exit rates.

    exit_rates has shape (..., K, K), with zero diagonal; duration broadcasts
    to its leading axes. State identities and learner families are irrelevant.
    """
    exit_rates = xp.asarray(exit_rates)
    duration = xp.asarray(duration)
    total = xp.sum(exit_rates, axis=-1)
    integrated = xp.clip(total*duration[..., None], 0, 50)
    stay = xp.exp(-integrated)
    event = 1-stay
    probability = event[..., None]*exit_rates/xp.maximum(total[..., None], 1e-12)
    probability = probability+stay[..., None]*xp.eye(exit_rates.shape[-1])
    return xp.clip(probability, PROBABILITY_FLOOR, 1)


def conditional_event_exposure_nll(exit_rates, event_counts, stay_counts, duration,
                                   *, weight=None, normalize=True, xp=np,
                                   return_parts=False, probability_floor=PROBABILITY_FLOOR,
                                   maximum_integrated_hazard=50., clip_survival=True,
                                   accumulation_dtype=None):
    """Score conditional risk rows with arbitrary competing destinations.

    Rates/counts have shape (..., destinations); stay_counts and duration
    broadcast to the leading risk-row axes. No self edge belongs in exit_rates.
    This lower-level form also accepts rows conditioned on observed origins,
    avoiding a full transition matrix for known-state simulation recovery.
    Zero-count events are retained safely; their log scores are floored exactly
    like the legacy categorical objective. Counts are expectations, not rounded
    events. No thresholding or event-only sampling is performed.
    """
    total = xp.sum(exit_rates, axis=-1)
    integrated = xp.maximum(total*duration, 0)
    if maximum_integrated_hazard is not None:
        integrated = xp.minimum(integrated, maximum_integrated_hazard)
    # Stable event probability, including extremely short intervals.
    fraction = exit_rates/xp.maximum(total[..., None], probability_floor)
    # Clip the JOINT event/destination probability, not each factor separately.
    log_fraction = xp.log(xp.maximum(fraction, xp.finfo(exit_rates.dtype).tiny))
    # log_event must not be floored on its own: an event probability below the
    # floor still has its exact factor, followed by the joint-probability floor.
    exact_log_event = xp.log(xp.maximum(-xp.expm1(-integrated),
                                      xp.finfo(exit_rates.dtype).tiny))
    log_event_destination = xp.maximum(
        exact_log_event[..., None]+log_fraction, xp.log(probability_floor),
    )
    survival_hazard = (xp.minimum(integrated, -xp.log(probability_floor))
                       if clip_survival else integrated)
    survival = stay_counts*survival_hazard
    events = -xp.sum(event_counts*log_event_destination, axis=-1)
    weight = xp.ones_like(stay_counts) if weight is None else weight
    exposure_loss = xp.sum(weight*survival, dtype=accumulation_dtype)
    event_loss = xp.sum(weight*events, dtype=accumulation_dtype)
    mass = xp.sum(weight*(stay_counts+xp.sum(event_counts, axis=-1)))
    denominator = xp.maximum(mass, 1e-300) if normalize else 1.
    score = (exposure_loss+event_loss)/denominator
    if return_parts:
        return {'loss': score, 'survival_loss': exposure_loss/denominator,
                'event_loss': event_loss/denominator, 'observation_mass': mass}
    return score


def transition_nll(exit_rates, counts, duration, *, likelihood='discrete',
                   weight=None, normalize=True, xp=np, return_parts=False):
    """Score full origin/destination counts, using the same objective for any learner."""
    likelihood = normalize_likelihood(likelihood)
    duration = xp.asarray(duration)
    diagonal = xp.eye(exit_rates.shape[-1])
    stay_counts = xp.sum(counts*diagonal, axis=-1)
    events = counts*(1-diagonal)
    weight = xp.ones_like(duration) if weight is None else weight
    if likelihood == 'event_exposure' or return_parts:
        parts = conditional_event_exposure_nll(
            exit_rates, events, stay_counts, duration[..., None],
            weight=weight[..., None], normalize=normalize, xp=xp,
            return_parts=return_parts,
        )
        if likelihood == 'event_exposure':
            return parts
    probability = competing_probabilities(exit_rates, duration, xp=xp)
    numerator = -xp.sum(counts*weight[..., None, None]*xp.log(probability))
    mass = xp.sum(counts*weight[..., None, None])
    loss = numerator/xp.maximum(mass, 1e-300) if normalize else numerator
    if return_parts:
        return {**parts, 'loss': loss}
    return loss
