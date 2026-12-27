"""Observation construction adapters shared by robustness workflows."""

from __future__ import annotations

from typing import Any

import numpy as np

from .robustness_protocol import (
    Q_FLOOR_KG_KG,
    Q_RELATIVE_STD_CAP,
    perturb,
    perturb_positive_humidity,
    target_sigma_physical,
)

__all__ = [
    "apply_month_support",
    "apply_surface_pressure_support",
    "field_standard_deviation",
    "noisy_observations",
    "apply_q_floor_after_raw_audit",
]

_UNITS = {
    "u": "m s^-1",
    "v": "m s^-1",
    "t": "K",
    "q": "kg kg^-1",
    "z": "m^2 s^-2",
}


def field_standard_deviation(dataset: Any, variable: str, pressure: int) -> float:
    """Read one label-selected scalar from the tiled full-field std asset."""
    key = (str(variable), int(pressure))
    cache = getattr(dataset, "_robustness_field_std_cache", None)
    if cache is None:
        cache = {}
        setattr(dataset, "_robustness_field_std_cache", cache)
    if key in cache:
        return cache[key]

    try:
        source = dataset._ERA5_std_dict["field"]
    except (AttributeError, KeyError) as exc:
        raise ValueError("ERA5 full-field standard-deviation asset is unavailable") from exc
    try:
        profile = source.sel(var=key[0], plev=key[1])
    except (KeyError, ValueError) as exc:
        raise ValueError(f"missing full-field std for {key[0]} at {key[1]} Pa") from exc
    values = np.asarray(profile.values, dtype=np.float64)
    if values.size == 0 or not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError(f"invalid full-field std for {key[0]} at {key[1]} Pa")
    value = float(values.flat[0])
    if not np.all(values == value):
        raise ValueError(
            f"full-field std is not spatially constant for {key[0]} at {key[1]} Pa"
        )
    cache[key] = value
    return value



def apply_q_floor_after_raw_audit(
    truth: Any,
    q_floor: float = Q_FLOOR_KG_KG,
) -> tuple[Any, dict[str, Any]]:
    """Floor finite nonphysical q values after recording the raw audit."""
    base = {
        "policy": "raw_audit_then_floor",
        "q_floor_kg_kg": float(q_floor),
        "applied_q_floor_si": float(q_floor),
        "raw_q_min_si": None,
        "raw_q_below_floor_count": 0,
        "q_min_after_floor_si": None,
    }
    if not hasattr(truth, "dims") or "var" not in truth.dims:
        return truth, base
    try:
        q = truth.sel(var="q")
    except (KeyError, ValueError):
        return truth, base
    values = np.asarray(q.values, dtype=np.float64)
    finite = np.isfinite(values)
    if np.any(finite):
        base["raw_q_min_si"] = float(np.min(values[finite]))
    bad = finite & (values <= q_floor)
    result = truth.copy(deep=True)
    floor_value = float(q_floor)
    if np.issubdtype(q.dtype, np.floating):
        floor_value = float(
            np.nextafter(
                np.asarray(q_floor, dtype=q.dtype),
                np.asarray(np.inf, dtype=q.dtype),
            )
        )
    base["applied_q_floor_si"] = floor_value
    if np.any(bad):
        adjusted = q.copy(deep=True)
        adjusted.values[bad] = floor_value
        result.loc[{"var": "q"}] = adjusted
    after = np.asarray(result.sel(var="q").values, dtype=np.float64)
    finite_after = np.isfinite(after)
    if np.any(finite_after):
        base["q_min_after_floor_si"] = float(np.min(after[finite_after]))
    base["raw_q_below_floor_count"] = int(np.count_nonzero(bad))
    return result, base

def _normalization_field(
    dataset: Any,
    collection: str,
    token: str,
    variable: str,
    pressure: int,
    values: Any,
) -> Any:
    try:
        source = getattr(dataset, collection)[token]
    except (AttributeError, KeyError) as exc:
        raise ValueError(f"missing {token} normalization {collection} for {variable}") from exc
    selected = source.sel(var=variable, plev=pressure, lat=values.lat, lon=values.lon)
    if set(selected.dims) - set(values.dims):
        raise ValueError("normalization dimensions do not match observed values")
    selected = selected.transpose(*(dim for dim in values.dims if dim in selected.dims))
    shape = tuple(selected.sizes.get(dim, 1) for dim in values.dims)
    return np.broadcast_to(selected.values.reshape(shape), values.shape)


def _channel_metadata(
    variable: str,
    pressure: int,
    distribution: str,
    field_std: float,
    requested_sigma: float,
    effective_sigma: np.ndarray,
    physical_error: np.ndarray,
    capped_fraction: float,
) -> dict[str, Any]:
    return {
        "variable": variable,
        "pressure_pa": pressure,
        "physical_unit": _UNITS[variable],
        "distribution": distribution,
        "field_std_si": field_std,
        "requested_sigma_si": requested_sigma,
        "effective_sigma_si_min": float(np.min(effective_sigma)),
        "effective_sigma_si_mean": float(np.mean(effective_sigma)),
        "effective_sigma_si_max": float(np.max(effective_sigma)),
        "capped_fraction": capped_fraction,
        "active_count": int(effective_sigma.size),
        "sample_error_mean_si": float(np.mean(physical_error)),
        "sample_error_std_si": float(np.std(physical_error)),
    }


def noisy_observations(
    dataset: Any,
    truth: Any,
    mask: Any,
    noise_fraction: float,
    valid: Any,
    return_metadata: bool = False,
) -> Any:
    """Perturb active observations from per-variable/per-level field stds."""
    obs = truth.copy(deep=True)
    metadata: dict[str, Any] = {
        "noise_fraction": float(noise_fraction),
        "field_std_contract": "dataset._ERA5_std_dict['field'] selected by var/plev",
        "seed_rule": "sha256(4242/time/channel)",
        "q_floor_kg_kg": Q_FLOOR_KG_KG,
        "q_relative_std_cap": Q_RELATIVE_STD_CAP,
        "q_truth_floor_policy": "raw_audit_then_floor",
        "channels": {},
    }
    for channel_value in obs.C.values:
        channel = str(channel_value)
        active = mask.sel(C=channel) > 0
        if not bool(active.any()):
            continue
        variable = "".join(character for character in channel if character.isalpha())
        pressure = int(channel[len(variable) :])
        try:
            variable_index = list(dataset.ERA5_var).index(variable)
        except ValueError as exc:
            raise ValueError(f"observed variable {variable!r} is absent from ERA5_var") from exc
        token = dataset._ERA5_mode_tokens[variable_index]
        if token == "log":
            raise ValueError("physical robustness noise requires affine normalization")

        values = obs.sel(C=channel)
        active_array = (
            active.broadcast_like(values).transpose(*values.dims).values.astype(bool)
        )
        value_array = values.values
        if not np.all(np.isfinite(value_array[active_array])):
            raise ValueError(f"nonfinite observation truth {valid} {channel}")
        normalization_std = _normalization_field(
            dataset,
            "_ERA5_norm_std_dict",
            token,
            variable,
            pressure,
            values,
        )
        field_std = field_standard_deviation(dataset, variable, pressure)
        requested_sigma = target_sigma_physical(field_std, noise_fraction)

        if variable == "q":
            normalization_mean = _normalization_field(
                dataset,
                "_ERA5_norm_mean_dict",
                token,
                variable,
                pressure,
                values,
            )
            physical_truth = (
                value_array.astype(np.float64) * normalization_std + normalization_mean
            )
            raw_finite = active_array & np.isfinite(physical_truth)
            raw_below_floor = raw_finite & (
                physical_truth <= Q_FLOOR_KG_KG
            )
            raw_min = (
                float(np.min(physical_truth[raw_finite]))
                if np.any(raw_finite)
                else None
            )
            noisy, effective_sigma = perturb_positive_humidity(
                value_array,
                normalization_mean,
                normalization_std,
                field_std,
                noise_fraction,
                str(valid),
                channel,
                active=active_array,
                allow_floor_truth=True,
            )
            physical_truth = np.where(
                raw_below_floor,
                Q_FLOOR_KG_KG,
                physical_truth,
            )
            physical_observation = (
                noisy.astype(np.float64) * normalization_std + normalization_mean
            )
            physical_error = (
                physical_observation[active_array] - physical_truth[active_array]
            )
            capped_fraction = (
                float(np.mean(effective_sigma < requested_sigma))
                if requested_sigma > 0.0
                else 0.0
            )
            channel_metadata = _channel_metadata(
                variable,
                pressure,
                "shifted_lognormal_mean_preserving",
                field_std,
                requested_sigma,
                effective_sigma,
                physical_error,
                capped_fraction,
            )
            channel_metadata["physical_observation_min_si"] = float(
                np.min(physical_observation[active_array])
            )
            channel_metadata["raw_truth_min_si"] = raw_min
            channel_metadata["raw_truth_below_floor_count"] = int(
                np.count_nonzero(raw_below_floor)
            )
            channel_metadata["q_floor_applied_count"] = int(
                np.count_nonzero(raw_below_floor)
            )
            channel_metadata["truth_min_after_floor_si"] = float(
                np.min(physical_truth[active_array])
            )
        else:
            noisy = perturb(
                value_array,
                normalization_std,
                field_std,
                noise_fraction,
                str(valid),
                channel,
            )
            effective_sigma = np.full(
                int(np.count_nonzero(active_array)), requested_sigma, dtype=np.float64
            )
            physical_error = (
                (noisy - value_array) * normalization_std
            )[active_array]
            channel_metadata = _channel_metadata(
                variable,
                pressure,
                "additive_gaussian",
                field_std,
                requested_sigma,
                effective_sigma,
                physical_error,
                0.0,
            )

        obs.loc[{"C": channel}] = noisy
        metadata["channels"][channel] = channel_metadata

    # Multiplication by zero does not remove NaNs; inactive cells are explicit
    # zeros before they enter the observation operator.
    result = obs.where(mask > 0, 0)
    return (result, metadata) if return_metadata else result


def apply_month_support(generator: Any, mask: Any) -> Any:
    """Match the month generator, including its optional terrain asset."""
    if generator.terrain_mask is not None:
        mask = mask * generator.terrain_mask
    return generator._apply_sp_mask(mask, mask_sp=True)


def apply_surface_pressure_support(mask: Any, surface_pressure: Any) -> Any:
    """Exclude pressure-level observations below a fixed surface-pressure field."""
    if not hasattr(mask, "dims") or set(mask.dims) != {"C", "lat", "lon"}:
        raise ValueError("observation mask must have exactly C, lat, and lon dimensions")
    if not hasattr(surface_pressure, "dims") or set(surface_pressure.dims) != {"lat", "lon"}:
        raise ValueError("surface pressure must have exactly lat and lon dimensions")
    try:
        pressure = surface_pressure.sel(
            lat=mask.lat, lon=mask.lon, method="nearest"
        ).transpose("lat", "lon")
    except (AttributeError, KeyError, ValueError) as exc:
        raise ValueError("surface pressure coordinates do not match observation grid") from exc
    pressure_values = np.asarray(pressure.values, dtype=np.float64)
    if pressure_values.shape != (mask.sizes["lat"], mask.sizes["lon"]):
        raise ValueError("surface pressure shape does not match observation grid")
    if not np.all(np.isfinite(pressure_values)) or np.any(pressure_values <= 0.0):
        raise ValueError("surface pressure must be finite and positive")

    result = mask.copy(deep=True)
    for channel_value in result.C.values:
        channel = str(channel_value)
        if channel == "sp":
            result.loc[{"C": channel_value}] = 0
            continue
        digit_index = next(
            (index for index, character in enumerate(channel) if character.isdigit()),
            None,
        )
        if digit_index is None:
            raise ValueError(f"unsupported observation channel without pressure: {channel}")
        pressure_level = int(channel[digit_index:])
        if pressure_level <= 0:
            raise ValueError(f"invalid pressure level in observation channel: {channel}")
        channel_mask = result.sel(C=channel_value)
        result.loc[{"C": channel_value}] = channel_mask.where(
            pressure >= pressure_level, 0
        )
    return result
