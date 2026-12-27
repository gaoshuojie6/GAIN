"""Metrics for evaluating ensemble calibration against a reference state."""

from __future__ import annotations

import math

import numpy as np


def latitude_weights(latitude_deg):
    """Return cosine-area weights for one-dimensional latitude coordinates."""
    latitude = np.asarray(latitude_deg, dtype=np.float64)
    if latitude.ndim != 1:
        raise ValueError("latitude_deg must be one-dimensional")
    return np.cos(np.deg2rad(latitude))


def deterministic_error_metrics(estimate, truth, *, weights=None, mask=None):
    """Compute weighted bias, MAE, and RMSE on a common finite mask.

    Weights and mask may be broadcast to the shared estimate/truth shape.
    Every broadcast weight must be finite and strictly positive.
    """
    prediction = np.asarray(estimate, dtype=np.float64)
    reference = np.asarray(truth, dtype=np.float64)
    if prediction.shape != reference.shape:
        raise ValueError("estimate and truth must have the same shape")

    valid = np.isfinite(prediction) & np.isfinite(reference)
    if mask is not None:
        try:
            valid &= np.broadcast_to(
                np.asarray(mask, dtype=bool), reference.shape
            )
        except ValueError as exc:
            raise ValueError("mask must be broadcastable to estimate shape") from exc

    if weights is None:
        metric_weights = np.ones(reference.shape, dtype=np.float64)
    else:
        try:
            metric_weights = np.broadcast_to(
                np.asarray(weights, dtype=np.float64), reference.shape
            )
        except ValueError as exc:
            raise ValueError(
                "weights must be broadcastable to estimate shape"
            ) from exc
        if not np.all(np.isfinite(metric_weights) & (metric_weights > 0.0)):
            raise ValueError("weights must be finite and strictly positive")

    valid_count = int(np.count_nonzero(valid))
    if valid_count == 0:
        raise ValueError("no points remain in the common valid mask")

    selected_weights = metric_weights[valid]
    weight_sum = float(np.sum(selected_weights))
    errors = prediction[valid] - reference[valid]
    bias = float(np.sum(selected_weights * errors) / weight_sum)
    mae = float(np.sum(selected_weights * np.abs(errors)) / weight_sum)
    rmse = float(
        np.sqrt(np.sum(selected_weights * np.square(errors)) / weight_sum)
    )

    return {
        "valid_count": valid_count,
        "weight_sum": weight_sum,
        "bias": bias,
        "mae": mae,
        "rmse": rmse,
    }


def spread_skill_ratio(
    ensemble,
    truth,
    *,
    weights=None,
    mask=None,
    member_axis=0,
    finite_ensemble_correction=True,
):
    """Compute ensemble-mean RMSE, sample spread, and corrected SSR.

    All three metrics use one common mask requiring finite truth and finite
    values from every ensemble member. ``weights`` and ``mask`` must be
    broadcastable to the truth shape. Spread is the weighted root mean of the
    pointwise sample variance (``ddof=1``). By default SSR is multiplied by
    ``sqrt((M + 1) / M)`` for an ensemble of size ``M``.
    """
    members = np.asarray(ensemble, dtype=np.float64)
    reference = np.asarray(truth, dtype=np.float64)
    members = np.moveaxis(members, member_axis, 0)
    if members.ndim < 2 or members.shape[1:] != reference.shape:
        raise ValueError("ensemble without its member axis must match truth shape")
    ensemble_size = members.shape[0]
    if ensemble_size < 2:
        raise ValueError("at least two ensemble members are required")

    valid = np.isfinite(reference) & np.all(np.isfinite(members), axis=0)
    if mask is not None:
        valid &= np.broadcast_to(np.asarray(mask, dtype=bool), reference.shape)

    if weights is None:
        metric_weights = np.ones(reference.shape, dtype=np.float64)
    else:
        metric_weights = np.broadcast_to(
            np.asarray(weights, dtype=np.float64), reference.shape
        )
        valid &= np.isfinite(metric_weights) & (metric_weights > 0.0)

    valid_count = int(np.count_nonzero(valid))
    if valid_count == 0:
        raise ValueError("no points remain in the common valid mask")
    selected_weights = metric_weights[valid]
    weight_sum = float(np.sum(selected_weights))

    mean = np.mean(members, axis=0)
    sample_variance = np.var(members, axis=0, ddof=1)
    mean_squared_error = np.sum(
        selected_weights * np.square(mean[valid] - reference[valid])
    ) / weight_sum
    mean_variance = np.sum(
        selected_weights * sample_variance[valid]
    ) / weight_sum
    rmse = float(np.sqrt(mean_squared_error))
    spread = float(np.sqrt(mean_variance))
    correction = (
        math.sqrt((ensemble_size + 1) / ensemble_size)
        if finite_ensemble_correction
        else 1.0
    )
    if rmse == 0.0:
        ssr = math.inf if spread > 0.0 else math.nan
    else:
        ssr = correction * spread / rmse

    return {
        "ensemble_size": ensemble_size,
        "valid_count": valid_count,
        "weight_sum": weight_sum,
        "ensemble_mean_rmse": rmse,
        "spread": spread,
        "finite_ensemble_correction": correction,
        "spread_skill_ratio": float(ssr),
    }
