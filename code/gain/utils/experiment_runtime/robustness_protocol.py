"""Nested station networks and physical observation errors."""
from __future__ import annotations

import hashlib
from typing import Any, Optional

import numpy as np

NOISE_FRACTIONS = (0.03, 0.06, 0.09, 0.12)
Q_FLOOR_KG_KG = 1.0e-9
Q_RELATIVE_STD_CAP = 0.20

__all__ = [
    "NOISE_FRACTIONS",
    "Q_FLOOR_KG_KG",
    "Q_RELATIVE_STD_CAP",
    "columns",
    "perturb",
    "perturb_positive_humidity",
    "target_sigma_physical",
]


def _noise_fraction(value: float) -> float:
    fraction = float(value)
    if not np.isfinite(fraction) or fraction < 0.0:
        raise ValueError("noise fraction must be finite and nonnegative")
    return fraction


def target_sigma_physical(field_std: float, noise_fraction: float) -> float:
    """Return the requested physical one-sigma error for one channel."""
    climate_std = float(field_std)
    if not np.isfinite(climate_std) or climate_std <= 0.0:
        raise ValueError("field standard deviation must be finite and positive")
    return climate_std * _noise_fraction(noise_fraction)


def _paired_standard_normal(shape: Any, valid_time: Any, channel: str) -> np.ndarray:
    seed = int.from_bytes(
        hashlib.sha256(f"4242/{valid_time}/{channel}".encode()).digest()[:8],
        "little",
    )
    return np.random.default_rng(seed).standard_normal(shape)


def perturb(
    values: Any,
    normalization_std: Any,
    field_std: float,
    noise_fraction: float,
    valid_time: Any,
    channel: str,
) -> np.ndarray:
    """Add paired Gaussian noise to an affine-normalized non-humidity channel."""
    value_array = np.asarray(values)
    std_array = np.broadcast_to(
        np.asarray(normalization_std, dtype=np.float64), value_array.shape
    )
    if not np.all(np.isfinite(std_array)) or np.any(std_array <= 0.0):
        raise ValueError("invalid normalization standard deviation")
    sigma = target_sigma_physical(field_std, noise_fraction)
    if sigma == 0.0:
        return value_array.copy()
    epsilon = _paired_standard_normal(value_array.shape, valid_time, channel)
    result = value_array + sigma * epsilon / std_array
    return result.astype(value_array.dtype, copy=False)


def perturb_positive_humidity(
    values: Any,
    normalization_mean: Any,
    normalization_std: Any,
    field_std: float,
    noise_fraction: float,
    valid_time: Any,
    channel: str,
    active: Any = None,
    q_floor: float = Q_FLOOR_KG_KG,
    relative_std_cap: float = Q_RELATIVE_STD_CAP,
    allow_floor_truth: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply mean-preserving positive humidity noise in physical space.

    The requested absolute standard deviation is ``noise_fraction * field_std``.
    At each active value it is capped at ``relative_std_cap * (q-q_floor)``.
    A shifted lognormal draw then preserves the conditional physical mean and
    guarantees a physical humidity no smaller than ``q_floor``. The returned
    effective-sigma array contains one value per active element.
    When allow_floor_truth is true, finite active truth values at or below the
    floor are replaced by the floor before the draw; callers must audit and
    record those source values first.
    """
    value_array = np.asarray(values)
    mean_array = np.broadcast_to(
        np.asarray(normalization_mean, dtype=np.float64), value_array.shape
    )
    std_array = np.broadcast_to(
        np.asarray(normalization_std, dtype=np.float64), value_array.shape
    )
    if not np.all(np.isfinite(std_array)) or np.any(std_array <= 0.0):
        raise ValueError("invalid normalization standard deviation")
    if not np.isfinite(q_floor) or q_floor < 0.0:
        raise ValueError("humidity floor must be finite and nonnegative")
    if (
        not np.isfinite(relative_std_cap)
        or relative_std_cap <= 0.0
        or relative_std_cap > 1.0
    ):
        raise ValueError("humidity relative standard-deviation cap must be in (0, 1]")

    if active is None:
        active_array = np.ones(value_array.shape, dtype=bool)
    else:
        active_array = np.broadcast_to(np.asarray(active, dtype=bool), value_array.shape)
    if not np.any(active_array):
        return value_array.copy(), np.empty(0, dtype=np.float64)

    physical_truth = value_array.astype(np.float64) * std_array + mean_array
    selected_truth = physical_truth[active_array]
    if not np.all(np.isfinite(selected_truth)):
        raise ValueError(f"nonfinite physical humidity truth {valid_time} {channel}")
    floor_mask = active_array & (physical_truth <= q_floor)
    if np.any(floor_mask) and not allow_floor_truth:
        minimum = float(np.min(selected_truth))
        raise ValueError(
            f"physical humidity truth must exceed {q_floor:g} kg kg^-1; "
            f"minimum={minimum:g} at {valid_time} {channel}"
        )
    if np.any(floor_mask):
        value_array = value_array.copy()
        physical_truth = physical_truth.copy()
        physical_truth[floor_mask] = q_floor
        floor_normalized = (q_floor - mean_array) / std_array
        value_array[floor_mask] = floor_normalized[floor_mask].astype(
            value_array.dtype,
            copy=False,
        )
        selected_truth = physical_truth[active_array]

    requested_sigma = target_sigma_physical(field_std, noise_fraction)
    available = selected_truth - q_floor
    if requested_sigma == 0.0:
        return value_array.copy(), np.zeros(available.shape, dtype=np.float64)
    effective_sigma = np.minimum(requested_sigma, relative_std_cap * available)
    coefficient_of_variation = np.divide(
        effective_sigma,
        available,
        out=np.zeros_like(effective_sigma),
        where=available > 0.0,
    )
    log_std = np.sqrt(np.log1p(coefficient_of_variation**2))
    epsilon = _paired_standard_normal(value_array.shape, valid_time, channel)[active_array]
    physical_observation = q_floor + available * np.exp(
        log_std * epsilon - 0.5 * log_std**2
    )

    result = value_array.copy()
    normalized = (physical_observation - mean_array[active_array]) / std_array[active_array]
    result[active_array] = normalized.astype(value_array.dtype, copy=False)
    decoded = (
        result.astype(np.float64)[active_array] * std_array[active_array]
        + mean_array[active_array]
    )
    if not np.all(np.isfinite(decoded)):
        raise RuntimeError("humidity positivity was lost during normalization round-trip")
    if np.any(decoded < q_floor) and allow_floor_truth:
        # Float32 normalization can round an exact floor one ulp below it.
        decoded_bad = np.zeros(value_array.shape, dtype=bool)
        decoded_bad[active_array] = decoded < q_floor
        floor_target = float(np.nextafter(np.float32(q_floor), np.float32(np.inf)))
        floor_normalized = (floor_target - mean_array) / std_array
        result[decoded_bad] = floor_normalized[decoded_bad].astype(
            value_array.dtype,
            copy=False,
        )
        decoded = (
            result.astype(np.float64)[active_array] * std_array[active_array]
            + mean_array[active_array]
        )
    if np.any(decoded < q_floor):
        raise RuntimeError("humidity positivity was lost during normalization round-trip")
    return result, effective_sigma


def columns(
    size: int,
    n: int,
    land: Any = None,
    fraction: Optional[float] = None,
) -> np.ndarray:
    """Return a reproducible observation-column pool with optional land split."""
    if fraction is None:
        return np.random.RandomState(42).permutation(size)[:n]
    land_array = np.asarray(land).ravel()
    n_land = int(round(n * fraction))
    land_indices = np.random.RandomState(42).permutation(np.flatnonzero(land_array))
    sea_indices = np.random.RandomState(43).permutation(np.flatnonzero(~land_array))
    if len(land_indices) < n_land or len(sea_indices) < n - n_land:
        raise ValueError("insufficient land/sea pool")
    return np.concatenate((land_indices[:n_land], sea_indices[: n - n_land]))
