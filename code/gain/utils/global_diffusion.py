"""
GlobalDiffusion - 适配 GroupsGlobalUnet 模型的全局扩散类

使用 ddsa_shared.gsj_diffusion.SDE 的高级函数简化采样逻辑
"""

import xarray as xr 
import pandas as pd 
from typing import Literal 
from utils.path import time2path, time2name
from ddsa_shared.gsj_logger import logger 
import numpy as np 
from utils.dataarray import DataArrayManager
from utils.nc import Nc
from utils.mask_generator import MaskGenerator
from utils.gmcore import run_command, run_gmcore , run_gmcore2
from pathlib import Path 
import torch
import os
from ddsa_shared.nnet.SID import SiD2UnetV2, SID_CONFIGS
from ddsa_shared.nnet.SID_forecast import SiD2ForecastUnet, SID_FORECAST_CONFIGS
from scipy.ndimage import gaussian_filter, convolve1d


def load_b0_background_weight(config, template: xr.DataArray) -> xr.DataArray:
    """Load normalized B0 precision weight and align it to a da2 template."""
    path = Path(getattr(config, 'b0_background_weight_path'))
    var_name = getattr(config, 'b0_background_weight_var', 'weight_clipped')
    if not path.exists():
        raise FileNotFoundError(f"B0 background weight file not found: {path}")
    with xr.open_dataset(path) as ds:
        if var_name not in ds:
            raise KeyError(f"{var_name!r} not found in {path}; available={list(ds.data_vars)}")
        weight = ds[var_name].load()
    if 'C' in weight.dims:
        weight = weight.reindex(C=template.C, fill_value=1.0)
    if 'lat' in weight.dims or 'lon' in weight.dims:
        weight = weight.interp(lat=template.lat, lon=template.lon, method='nearest')
    weight = weight.astype('float32').fillna(1.0)
    if 'B' not in weight.dims and 'B' in template.dims:
        weight = weight.expand_dims(B=template.B)
    weight = weight.transpose(*template.dims)

    multiplier = getattr(config, 'b0_background_weight_multiplier', None)
    if multiplier is not None:
        if isinstance(multiplier, xr.DataArray):
            if 'C' not in multiplier.dims:
                raise ValueError('background weight multiplier must include C dimension')
            factor = multiplier.reindex(C=template.C, fill_value=1.0)
            factor = factor.broadcast_like(weight)
            factor_values = np.asarray(factor.values, dtype=np.float64)
            if not np.all(np.isfinite(factor_values)) or np.any(factor_values < 0.0):
                raise ValueError('background weight multiplier must be finite and nonnegative')
        else:
            factor = float(multiplier)
            if not np.isfinite(factor) or factor < 0.0:
                raise ValueError('background weight multiplier must be finite and nonnegative')
        weight = weight * factor
    return weight


def load_background_variance(
        path: Path, var_name: str, template: xr.DataArray
) -> xr.DataArray:
    """Load a normalized diagonal B variance and align it to a da2 template."""
    if not path.exists():
        raise FileNotFoundError(f"3DVar B variance file not found: {path}")
    with xr.open_dataset(path) as ds:
        if var_name not in ds:
            raise KeyError(
                f"{var_name!r} not found in {path}; available={list(ds.data_vars)}"
            )
        variance = ds[var_name].load()
    if 'C' in variance.dims:
        # The normalized B asset covers atmospheric pressure channels; the
        # runtime template may additionally carry an auxiliary surface
        # channel.  Keep that explicit fallback neutral, matching the legacy
        # weight loader, rather than turning the whole likelihood nonfinite.
        variance = variance.reindex(C=template.C, fill_value=1.0)
    if 'lat' in variance.dims or 'lon' in variance.dims:
        variance = variance.interp(lat=template.lat, lon=template.lon, method='nearest')
    variance = variance.astype('float32')
    values = np.asarray(variance.values, dtype=np.float64)
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError('3DVar normalized B variance must be finite and positive')
    if 'B' not in variance.dims and 'B' in template.dims:
        variance = variance.expand_dims(B=template.B)
    return variance.transpose(*template.dims)


def load_three_dvar_background_variance(config, template: xr.DataArray) -> xr.DataArray:
    """Load clipped normalized diagonal B variance for the 3DVar likelihood."""
    return load_background_variance(
        Path(getattr(config, 'three_dvar_b_variance_path')),
        getattr(config, 'three_dvar_b_variance_var', 'background_error_mse_normalized'),
        template,
    )


def load_gamma_channel_reference(
        path: Path, var_name: str, template: xr.DataArray
) -> xr.DataArray:
    """Load the offline channel-wise innovation reference ``S0(C)``."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CHW gamma reference file not found: {path}")
    with xr.open_dataset(path) as ds:
        if var_name not in ds:
            raise KeyError(
                f"{var_name!r} not found in {path}; available={list(ds.data_vars)}"
            )
        reference = ds[var_name].load()
    if 'C' not in reference.dims or reference.ndim != 1:
        raise ValueError('CHW gamma reference must be a one-dimensional C array')
    reference = reference.reindex(C=template.C, fill_value=1.0).astype('float32')
    values = np.asarray(reference.values, dtype=np.float64)
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError('CHW gamma reference must be finite and positive')
    return reference


def load_flow_gamma_reference(path: Path, template: xr.DataArray) -> xr.Dataset:
    """Load a truth-free flow-state gamma reference and align its channels."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"flow gamma reference file not found: {path}")
    with xr.open_dataset(path) as ds:
        required = {"beta", "feature_mean", "feature_std"}
        missing = required.difference(ds.data_vars)
        if missing:
            raise KeyError(f"{path} is missing flow gamma variables: {sorted(missing)}")
        reference = ds[list(required)].load()
    beta = reference["beta"]
    if beta.dims != ("C",):
        raise ValueError("flow gamma beta must have dimensions ('C',)")
    aligned_beta = beta.reindex(
        C=list(template.C.values), fill_value=0.0
    ).fillna(0.0).astype("float32")
    reference = xr.Dataset(
        {
            "beta": aligned_beta,
            "feature_mean": reference["feature_mean"],
            "feature_std": reference["feature_std"],
        },
        attrs=dict(reference.attrs),
    )
    mean = float(reference["feature_mean"].values)
    std = float(reference["feature_std"].values)
    if not np.isfinite(mean) or not np.isfinite(std) or std <= 0.0:
        raise ValueError("flow gamma feature mean/std must be finite with std > 0")
    beta_values = np.asarray(reference["beta"].values, dtype=np.float64)
    if not np.all(np.isfinite(beta_values)):
        raise ValueError("flow gamma beta must be finite")
    return reference


def compute_flow_gamma_field_chw(
        background, reference: xr.Dataset,
        gamma_min=0.75, gamma_max=1.3333333333,
) -> np.ndarray:
    """Compute a truth-free CHW multiplier from normalized 500-hPa wind."""
    if isinstance(background, xr.DataArray):
        channels = [str(value) for value in background.C.values]
        values = background.values
    else:
        raise TypeError("flow gamma background must be an xarray DataArray")
    if values.ndim == 4:
        if values.shape[0] != 1:
            raise ValueError("flow gamma requires a singleton B dimension")
        values = values[0]
    if values.ndim != 3:
        raise ValueError("flow gamma background must have shape (C,H,W)")
    try:
        u = values[channels.index("u50000")]
        v = values[channels.index("v50000")]
    except ValueError as exc:
        raise ValueError("flow gamma requires u50000 and v50000 channels") from exc
    feature = np.hypot(u.astype(np.float32), v.astype(np.float32))
    feature_mean = float(reference["feature_mean"].values)
    feature_std = float(reference["feature_std"].values)
    z_flow = (feature - feature_mean) / feature_std
    beta = reference["beta"].reindex(
        C=channels, fill_value=0.0
    ).fillna(0.0).values.astype(np.float32)
    gamma = np.exp(-beta[:, None, None] * z_flow[None, :, :])
    gamma = np.clip(gamma, float(gamma_min), float(gamma_max))
    if not np.isfinite(gamma).all():
        raise ValueError("flow gamma produced nonfinite values")
    return gamma.astype(np.float32)


def compute_simple_wind_gamma_chw(
        background: xr.DataArray, background_mask: xr.DataArray,
        strength=0.5, smooth_pixels=2.0,
        gamma_min=0.75, gamma_max=4.0 / 3.0,
) -> xr.Dataset:
    """Mean-preserving UV-only pilot; normalized wind is a proxy, not error.

    Use only the current pre-analysis background. Freeze the resulting map
    for the entire sampling call, leaving observation weights unchanged.
    """
    if not (np.isfinite(strength) and strength >= 0.0
            and np.isfinite(smooth_pixels) and smooth_pixels >= 0.0
            and 0.0 < gamma_min <= 1.0 <= gamma_max
            and np.isfinite(gamma_min) and np.isfinite(gamma_max)):
        raise ValueError('invalid simple wind gamma parameters')
    field = background
    mask = background_mask
    if 'B' in field.dims:
        if field.sizes['B'] != 1:
            raise ValueError('simple wind gamma requires singleton B')
        field = field.isel(B=0, drop=True)
    if 'B' in mask.dims:
        if mask.sizes['B'] != 1:
            raise ValueError('simple wind gamma requires singleton mask B')
        mask = mask.isel(B=0, drop=True)
    field, mask = xr.align(field, mask, join='exact')
    field = field.transpose('C', 'lat', 'lon')
    mask = mask.broadcast_like(field).transpose('C', 'lat', 'lon')
    channels = [str(c) for c in field.C.values]
    if not {'u50000', 'v50000'}.issubset(channels):
        raise ValueError('simple wind gamma requires u50000 and v50000')
    values = np.asarray(field.values, dtype=np.float64)
    active = np.isfinite(values) & np.isfinite(mask.values) & (mask.values > 0)
    uv = np.array([c.startswith(('u', 'v')) and c[1:].isdigit() for c in channels])
    uidx, vidx = channels.index('u50000'), channels.index('v50000')
    valid = active[uidx] & active[vidx]
    feature = np.where(valid, np.hypot(values[uidx], values[vidx]), 0.0)
    if smooth_pixels:
        denominator = gaussian_filter(valid.astype(float), smooth_pixels,
                                      mode=('nearest', 'wrap'))
        numerator = gaussian_filter(np.where(valid, feature, 0.0), smooth_pixels,
                                    mode=('nearest', 'wrap'))
        feature = numerator / np.maximum(denominator, 1e-12)
    area = np.maximum(np.cos(np.deg2rad(field.lat.values)), 0.0)[:, None]
    weights = area * active[uv].sum(axis=0) * valid
    total = float(weights.sum())
    gamma_map = np.ones(feature.shape, dtype=np.float64)
    mean = std = 0.0
    if total:
        mean = float(np.sum(weights * np.where(valid, feature, 0.0)) / total)
        std = float(np.sqrt(np.sum(weights * np.where(valid, (feature-mean)**2, 0.0)) / total))
        if std > 1e-12 and strength:
            raw = -float(strength) * np.clip((feature-mean) / std, -4.0, 4.0)
            low, high = -50.0, 50.0
            for _ in range(80):
                offset = (low+high)/2.0
                trial = np.clip(np.exp(np.clip(raw+offset, -60.0, 60.0)), gamma_min, gamma_max)
                if float(np.sum(weights * trial) / total) > 1.0:
                    high = offset
                else:
                    low = offset
            gamma_map = np.where(valid, np.clip(np.exp(raw+(low+high)/2), gamma_min, gamma_max), 1.0)
    gamma = np.ones(values.shape, dtype=np.float32)
    gamma[uv] = gamma_map.astype(np.float32)
    uv_mean = float(np.sum(weights * gamma_map) / total) if total else 1.0
    return xr.Dataset({
        'gamma': (('C', 'lat', 'lon'), gamma),
        'active_uv_weight': (('lat', 'lon'), weights.astype(np.float32)),
        'flow_feature': (('lat', 'lon'), np.where(valid, feature, 0.0).astype(np.float32)),
    }, coords={'C': field.C, 'lat': field.lat, 'lon': field.lon}, attrs={
        'feature_name': 'normalized_500hPa_wind_anomaly_magnitude',
        'uses_truth': 0, 'strength': float(strength), 'smooth_pixels': float(smooth_pixels),
        'feature_mean': mean, 'feature_std': std, 'uv_weighted_mean': uv_mean,
        'gamma_min': float(gamma_min), 'gamma_max': float(gamma_max),
        'timing': 'current background only; fixed within analysis; refreshed each cycle',
    })


def layer_innovation_physical_scale(manager, template):
    """Recover SI increments using the sampler's existing affine normalizer."""
    scale = xr.ones_like(template, dtype=np.float64)
    modes = dict(zip(manager.ERA5_var, manager._ERA5_mode_tokens))
    for channel in template.C.values:
        channel = str(channel)
        if channel == 'sp':
            continue  # Surface pressure is not modulated by this pilot.
        variable, pressure = channel[0], int(channel[1:])
        mode = modes[variable]
        if mode not in ('field', 'point'):
            raise ValueError('layer innovation pilot requires affine model normalization')
        std = manager._ERA5_norm_std_dict[mode].sel(var=variable, plev=pressure)
        std = std.sel(lat=template.lat, lon=template.lon).drop_vars(['var', 'plev'])
        scale.loc[dict(C=channel)] = std.broadcast_like(template.sel(C=channel)).values
    return scale


def compute_layer_innovation_gamma_chw(
        background, observations, observation_mask, background_mask, physical_scale,
        strength=0.5, smooth_pixels=5.0, vertical_logp_sigma=0.20,
        min_effective_columns=3.0, full_confidence_columns=8.0,
        gamma_min=0.75, gamma_max=4.0 / 3.0,
        strategy='current', active_families='uv,t,q,z', temporal_memory=0.0,
        previous_receipt=None, frozen_receipt=None, valid_time=None,
        apply_hour=1, history_namespace='', mean_tolerance=2e-6,
):
    """Pressure-resolved relative innovation tempering, using observed cells only.

    This is a bounded error-proxy hypothesis, not an estimated covariance.
    UV are tied only at the same pressure. No signal/insufficient columns is
    neutral; vertical borrowing does not activate an unsupported layer.
    EMA mixes the current vertically smoothed log ratio with the previous
    applied feature before using current confidence. Frozen-h1 retains h1
    signal diagnostics and gamma, auditing the current background support.
    Frozen-h1-reproject instead projects the cached h1 feature/confidence
    onto current finite background geometry with the same bounded mean rule.
    History must carry exact coordinates, configuration, hourly timing and
    the runtime's own-branch namespace; h1 never consumes a receipt.
    """
    families = active_families.split(',') if isinstance(active_families, str) else list(active_families)
    if (not families or len(set(families)) != len(families)
            or any(f not in ('uv', 't', 'q', 'z') for f in families)):
        raise ValueError('active families must be a distinct subset of uv,t,q,z')
    families = [f for f in ('uv', 't', 'q', 'z') if f in families]
    canonical_families = ','.join(families)
    if (strategy not in ('current', 'ema', 'frozen_h1', 'frozen_h1_reproject') or not np.isfinite(temporal_memory)
            or (strategy == 'ema' and not 0 < temporal_memory < 1)
            or (strategy != 'ema' and temporal_memory != 0)):
        raise ValueError('invalid flow strategy/memory combination')
    if (not isinstance(apply_hour, (int, np.integer)) or apply_hour < 1
            or not np.isfinite(mean_tolerance) or mean_tolerance <= 0):
        raise ValueError('invalid application hour or mean tolerance')
    if (previous_receipt is not None and (strategy != 'ema' or apply_hour == 1)
            or frozen_receipt is not None and
            (strategy not in ('frozen_h1', 'frozen_h1_reproject') or apply_hour == 1)):
        raise ValueError('unexpected history receipt')
    history = previous_receipt if strategy == 'ema' else frozen_receipt
    if strategy != 'current' and apply_hour > 1 and history is None:
        raise ValueError('history receipt required after h1')
    parameters = [strength, smooth_pixels, vertical_logp_sigma,
                  min_effective_columns, full_confidence_columns, gamma_min, gamma_max]
    if (not np.isfinite(parameters).all() or strength < 0 or smooth_pixels <= 0
            or vertical_logp_sigma < 0 or min_effective_columns < 1
            or full_confidence_columns <= min_effective_columns
            or not 0 < gamma_min <= 1 <= gamma_max):
        raise ValueError('invalid layer innovation parameters')
    def chw(value):
        if not isinstance(value, xr.DataArray):
            raise TypeError('layer innovation inputs must be coordinate-labelled arrays')
        if 'B' in value.dims:
            if value.sizes['B'] != 1:
                raise ValueError('layer innovation requires singleton B')
            value = value.isel(B=0, drop=True)
        return value.transpose('C', 'lat', 'lon')
    field, obs, mask, bgmask, scale = xr.align(
        *(chw(a) for a in [background, observations, observation_mask, background_mask, physical_scale]),
        join='exact')
    labels = [str(c) for c in field.C.values]
    if len(set(labels)) != len(labels):
        raise ValueError('duplicate layer channels')
    levels = sorted({int(c[1:]) for c in labels if c[0] in 'uvtqz' and c[1:].isdigit()})
    if not levels or any(p <= 0 for p in levels):
        raise ValueError('positive pressure levels required')
    if any(f'{v}{p}' not in labels for p in levels for v in 'uvtqz'):
        raise ValueError('require U/V/T/Q/Z at every layer')
    if history is not None:
        if not isinstance(history, xr.Dataset) or not history_namespace or valid_time is None:
            raise ValueError('labelled own-branch history and current valid time required')
        for name in ('gamma', 'feature_log_ratio', 'active_area_weight', 'confidence',
                     'innovation_energy', 'observation_valid', 'background_active'):
            if name not in history or history[name].dims != ('C', 'lat', 'lon'):
                raise ValueError('invalid history channel/dimension schema')
            for dim in ('C', 'lat', 'lon'):
                if not np.array_equal(history[name][dim].values, field[dim].values):
                    raise ValueError('history coordinates/channels must match exactly')
            if not np.isfinite(history[name].values).all():
                raise ValueError('nonfinite history receipt')
        if ('reference_energy' not in history or history.reference_energy.dims != ('C',)
                or not np.isfinite(history.reference_energy.values).all()):
            raise ValueError('invalid history reference energy')
        expected_hour = apply_hour-1 if strategy == 'ema' else 1
        expected_time = np.datetime64(str(valid_time)) - np.timedelta64(apply_hour-expected_hour, 'h')
        if (history.attrs.get('history_namespace') != history_namespace
                or history.attrs.get('apply_hour') != expected_hour
                or history.attrs.get('strategy') != strategy
                or history.attrs.get('active_families') != canonical_families
                or history.attrs.get('temporal_memory') != temporal_memory
                or np.datetime64(history.attrs.get('valid_time', 'NaT')) != expected_time
                or np.datetime64(history.attrs.get('signal_valid_time', 'NaT')) != expected_time):
            raise ValueError('history namespace, strategy or causal time mismatch')
        for name, value in zip(('strength', 'smooth_pixels', 'vertical_logp_sigma',
                               'min_effective_columns', 'full_confidence_columns', 'gamma_min', 'gamma_max'),
                              parameters):
            if history.attrs.get(name) != float(value):
                raise ValueError('history configuration mismatch: ' + name)
    bg = np.asarray(field.values, dtype=np.float64)
    y = np.asarray(obs.values, dtype=np.float64)
    std = np.asarray(scale.values, dtype=np.float64)
    active = (np.isfinite(bg) & np.isfinite(bgmask.values) & (bgmask.values > 0))
    valid = (active & np.isfinite(y) & np.isfinite(mask.values) & (mask.values > 0)
             & np.isfinite(std) & (std > 0))
    delta = np.zeros_like(bg)
    if not (strategy == 'frozen_h1_reproject' and history is not None):
        delta[valid] = (y[valid] - bg[valid]) * std[valid]
    area = np.maximum(np.cos(np.deg2rad(field.lat.values)), 0)[:, None]
    radius = int(4 * smooth_pixels + 0.5)
    kernel = np.exp(-0.5 * (np.arange(-radius, radius+1) / smooth_pixels)**2)
    kernel /= kernel.sum()
    def squared_filter(values):
        return convolve1d(convolve1d(values, kernel**2, axis=0, mode='constant', cval=0),
                          kernel**2, axis=1, mode='wrap')
    shape = bg.shape
    gamma = np.ones(shape, dtype=np.float32)
    confidence = np.zeros(shape, dtype=np.float32)
    energy_out = np.zeros(shape, dtype=np.float32)
    valid_out = np.zeros(shape, dtype=np.int8)
    weight_out = np.zeros(shape, dtype=np.float32)
    active_out = np.zeros(shape, dtype=np.int8)
    log_out = np.zeros(shape, dtype=np.float32)
    references = np.zeros(len(labels), dtype=np.float64)
    means = np.ones(len(labels), dtype=np.float64)
    logp = np.log(np.asarray(levels, dtype=np.float64))
    vertical = (np.exp(-0.5 * ((logp[:, None]-logp[None, :])/vertical_logp_sigma)**2)
                if vertical_logp_sigma else np.eye(len(levels)))
    for family in families:
        group_indices = [[labels.index(f'{v}{p}') for v in family] for p in levels]
        logs = []; confs = []; weights = []
        for indices in group_indices:
            observed = np.all(valid[indices], axis=0)
            energy = np.where(observed, np.mean(delta[indices]**2, axis=0), 0.0)
            weights.append(area * active[indices].sum(axis=0))
            ref_weight = area * observed
            total = float(ref_weight.sum())
            reference = float((ref_weight * energy).sum()/total) if total else 0.0
            denominator = gaussian_filter(observed.astype(float), smooth_pixels,
                                          mode=('constant', 'wrap'), cval=0)
            squared = squared_filter(observed.astype(float))
            effective = denominator**2 / np.maximum(squared, np.finfo(float).tiny)
            conf = np.clip((effective-min_effective_columns) /
                           (full_confidence_columns-min_effective_columns), 0, 1)
            log_ratio = np.zeros(energy.shape)
            if int(observed.sum()) >= min_effective_columns and reference > 0:
                local = gaussian_filter(energy, smooth_pixels,
                                        mode=('constant', 'wrap'), cval=0) / np.maximum(denominator, 1e-15)
                log_ratio = np.log(np.clip(local/reference, 0.25, 4.0))
                conf[denominator <= 1e-15] = 0
            else:
                conf[:] = 0
            logs.append(log_ratio);confs.append(conf)
            for index in indices:
                energy_out[index] = energy
                valid_out[index] = observed
                references[index] = reference
        confs = np.asarray(confs);logs = np.asarray(logs)
        numerator = np.einsum('ij,jhw->ihw', vertical, confs*logs)
        denominator = np.einsum('ij,jhw->ihw', vertical, confs)
        smoothed = numerator / np.maximum(denominator, 1e-15)
        if strategy == 'ema' and history is not None:
            prior = np.asarray([history.feature_log_ratio.values[indices[0]] for indices in group_indices])
            for indices in group_indices:
                if any(not np.array_equal(history.feature_log_ratio.values[indices[0]],
                                          history.feature_log_ratio.values[i]) for i in indices):
                    raise ValueError('history UV features must be tied')
            smoothed = (1-temporal_memory)*smoothed + temporal_memory*prior
        if strategy == 'frozen_h1_reproject' and history is not None:
            # Only the h1 signal is used in the action; current O-B is irrelevant.
            for indices in group_indices:
                for name in ('feature_log_ratio', 'confidence'):
                    if any(not np.array_equal(history[name].values[indices[0]],
                                              history[name].values[i]) for i in indices):
                        raise ValueError('history UV features/confidence must be tied')
            smoothed = np.asarray([history.feature_log_ratio.values[indices[0]]
                                   for indices in group_indices], dtype=np.float64)
            confs = np.asarray([history.confidence.values[indices[0]]
                                for indices in group_indices], dtype=np.float64)
            if np.any(confs < 0) or np.any(confs > 1):
                raise ValueError('history confidence must be within [0, 1]')
        for layer, indices in enumerate(group_indices):
            conf = confs[layer];weight = weights[layer]
            info = (conf > 0) & (weight > 0)
            if strategy == 'frozen_h1_reproject' and history is not None:
                # Neutral on either unavailable UV component, preserving ties.
                info &= np.all(active[indices], axis=0)
            raw = -float(strength) * conf * smoothed[layer]
            low, high = -4.0, 4.0
            if info.any() and strength and not (strategy == 'frozen_h1' and history is not None):
                selected_weight = np.where(info, weight, 0.0)
                total = float(selected_weight.sum())
                for _ in range(80):
                    offset = (low+high)/2
                    trial = np.clip(np.exp(raw+conf*offset), gamma_min, gamma_max)
                    if float((selected_weight*trial).sum()/total) > 1:
                        high = offset
                    else:
                        low = offset
                multiplier = np.where(info, np.clip(np.exp(raw+conf*(low+high)/2), gamma_min, gamma_max), 1.0)
            else:
                multiplier = np.ones(raw.shape)
            total = float(weight.sum())
            mean = float((weight*multiplier).sum()/total) if total else 1.0
            for index in indices:
                gamma[index] = multiplier
                confidence[index] = np.where(weight > 0, conf, 0)
                weight_out[index] = weight
                active_out[index] = active[index]
                log_out[index] = smoothed[layer]
                means[index] = mean
    if not np.isfinite(gamma).all():
        raise ValueError('nonfinite layer innovation gamma')
    if strategy == 'frozen_h1' and history is not None:
        frozen = history.gamma.values
        if (not np.array_equal(history.active_area_weight.values, weight_out)
                or not np.array_equal(history.background_active.values, active_out)):
            raise ValueError('frozen gamma incompatible with current active support')
        if (np.any(frozen < np.float32(gamma_min)) or np.any(frozen > np.float32(gamma_max))
                or np.any(frozen[history.confidence.values == 0] != 1)
                or np.any(frozen[weight_out == 0] != 1)):
            raise ValueError('frozen gamma incompatible with h1 confidence, active support or bounds')
        for index, channel in enumerate(labels):
            total = float(weight_out[index].astype(float).sum())
            means[index] = (float(np.sum(weight_out[index].astype(float)*frozen[index])/total)
                            if total else 1.0)
            if abs(means[index]-1) > mean_tolerance:
                raise ValueError('frozen gamma violates current area mean tolerance')
            if channel.startswith('u') and channel[1:].isdigit():
                if not np.array_equal(frozen[index], frozen[labels.index('v'+channel[1:])]):
                    raise ValueError('frozen gamma UV mismatch')
        gamma = frozen.copy()  # Preserve the receipt exactly, including its dtype.
        log_out = history.feature_log_ratio.values.copy()
        confidence = history.confidence.values.copy()
        energy_out = history.innovation_energy.values.copy()
        valid_out = history.observation_valid.values.copy()
        references = history.reference_energy.values.copy()
    if strategy == 'frozen_h1_reproject' and history is not None:
        log_out = history.feature_log_ratio.values.copy()
        confidence = history.confidence.values.copy()  # Source information, not current validity.
        energy_out = history.innovation_energy.values.copy()
        valid_out = history.observation_valid.values.copy()
        references = history.reference_energy.values.copy()
        for index in range(len(labels)):
            weight = weight_out[index].astype(float)
            total = float(weight.sum())
            means[index] = float((weight*gamma[index]).sum()/total) if total else 1.0
            if abs(means[index]-1) > mean_tolerance:
                raise ValueError('reprojected gamma violates current area mean tolerance')
    return xr.Dataset({
        'gamma': (('C','lat','lon'), gamma),
        'active_area_weight': (('C','lat','lon'), weight_out),
        'background_active': (('C','lat','lon'), active_out),
        'confidence': (('C','lat','lon'), confidence),
        'reference_energy': (('C',), references),
        'innovation_energy': (('C','lat','lon'), energy_out),
        'observation_valid': (('C','lat','lon'), valid_out),
        'feature_log_ratio': (('C','lat','lon'), log_out),
        'area_mean': (('C',), means),
    }, coords={'C':field.C,'lat':field.lat,'lon':field.lon}, attrs={
        'feature_name':'observed_physical_innovation_energy_per_variable_pressure',
        'uses_truth':0, 'strength':float(strength), 'smooth_pixels':float(smooth_pixels),
        'vertical_logp_sigma':float(vertical_logp_sigma),
        'min_effective_columns':float(min_effective_columns),
        'full_confidence_columns':float(full_confidence_columns),
        'gamma_min':float(gamma_min), 'gamma_max':float(gamma_max),
        'timing':('current masked observations and background only; fixed within analysis'
                  if strategy == 'current' else
                  'current feature plus immediately previous applied feature; current confidence'
                  if strategy == 'ema' else
                  'own h1 feature/confidence reprojected onto current active support'
                  if strategy == 'frozen_h1_reproject' else 'own h1 signal held exactly; current active support audited'),
        'reference':('own h1 observed per-family/per-pressure area mean energy, no B0'
                     if strategy in ('frozen_h1', 'frozen_h1_reproject') else
                     'current observed per-family/per-pressure area mean energy, no B0'),
        'strategy':strategy, 'active_families':canonical_families,
        'temporal_memory':float(temporal_memory), 'apply_hour':int(apply_hour),
        'history_namespace':history_namespace,
        'valid_time':str(valid_time) if valid_time is not None else '',
        'signal_valid_time':(history.attrs['signal_valid_time']
                             if strategy in ('frozen_h1', 'frozen_h1_reproject') and history is not None
                             else str(valid_time) if valid_time is not None else ''),
        'previous_receipt_path':'', 'previous_receipt_sha256':'', 'previous_valid_time':'',
        'source_gamma_path':'', 'source_gamma_sha256':'',
        **({'signal_diagnostics':'own h1 feature_log_ratio, confidence, innovation_energy, observation_valid, reference_energy',
            'confidence_role':'cached h1 signal information; current validity is background_active',
            'projection_geometry':'current finite background_active and active_area_weight',
            'gamma_application':'bounded mean-one reproject of cached h1 signal',
            } if strategy == 'frozen_h1_reproject' else {}),
    })


def save_layer_innovation_receipt(manager, background, observations, observation_mask,
                                 background_mask, valid_time):
    """Build one own-branch hourly map and bind causal on-disk provenance."""
    import hashlib
    config = manager.config
    valid_time = pd.Timestamp(valid_time)
    elapsed = (valid_time-pd.Timestamp(config.init))/pd.Timedelta(hours=1)
    if not np.isfinite(elapsed) or elapsed < 1 or elapsed != int(elapsed):
        raise ValueError('layer maps require exact positive hourly apply times')
    hour = int(elapsed)
    namespace = Path(manager.workdir).resolve()
    gamma_path = namespace / f'flow_gamma_h{hour:02d}.nc'
    if gamma_path.exists() or gamma_path.is_symlink():
        raise FileExistsError(f'preserve existing layer map: {gamma_path}')
    strategy = getattr(config, 'flow_gamma_strategy', 'current')
    history = None
    history_path = None
    history_hash = ''
    if hour > 1 and strategy in ('ema', 'frozen_h1', 'frozen_h1_reproject'):
        prior_hour = hour-1 if strategy == 'ema' else 1
        history_path = namespace / f'flow_gamma_h{prior_hour:02d}.nc'
        if history_path.is_symlink() or history_path.resolve().parent != namespace:
            raise ValueError('history must be in the own-branch receipt namespace')
        digest = hashlib.sha256()
        with history_path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                digest.update(block)
        history_hash = digest.hexdigest()
        with xr.open_dataset(history_path) as source:
            history = source.load()
    receipt = compute_layer_innovation_gamma_chw(
        background, observations, observation_mask, background_mask,
        layer_innovation_physical_scale(manager, background),
        strength=config.flow_gamma_strength, smooth_pixels=config.flow_gamma_smooth_pixels,
        vertical_logp_sigma=config.flow_gamma_vertical_logp_sigma,
        min_effective_columns=config.flow_gamma_min_effective_columns,
        full_confidence_columns=config.flow_gamma_full_confidence_columns,
        gamma_min=config.flow_gamma_min, gamma_max=config.flow_gamma_max,
        strategy=strategy, active_families=getattr(config, 'flow_gamma_active_families', 'uv,t,q,z'),
        temporal_memory=getattr(config, 'flow_gamma_memory', 0.0),
        previous_receipt=history if strategy == 'ema' else None,
        frozen_receipt=history if strategy in ('frozen_h1', 'frozen_h1_reproject') else None,
        valid_time=str(valid_time), apply_hour=hour, history_namespace=str(namespace),
    )
    if history is not None:
        if strategy == 'ema':
            receipt.attrs.update(previous_receipt_path=str(history_path),
                                 previous_receipt_sha256=history_hash,
                                 previous_valid_time=history.attrs['valid_time'])
        else:
            receipt.attrs.update(source_gamma_path=str(history_path), source_gamma_sha256=history_hash)
    # Exclusive creation also protects receipts if another caller wins the race.
    with gamma_path.open('xb'):
        pass
    receipt.to_netcdf(gamma_path)
    return receipt, str(gamma_path)


def compute_gamma_field(
    obs,          # (B, C, H, W) or (C, H, W) float  — 归一化观测，无效处为 0
    bg,           # (B, C, H, W) or (C, H, W) float  — 归一化背景场，无效处为 0
    obs_mask,     # (B, C, H, W) or (C, H, W) bool   — True = 该通道/格点有有效观测
    
    # ── 可调参数 ──────────────────────────────────────────
    R_norm       = 0.1,   # float  观测误差方差（归一化空间）
    L_pixels     = 5.0,   # float  高斯核影响半径（单位：格点数）
    gamma_min    = 0.2,   # float  gamma 下限（防止步长无限大）
    gamma_max    = 5.0,   # float  gamma 上限（防止步长归零）
    min_n        = 3,     # int    最少有效通道数（低于此值的站点丢弃）
    eps          = 1e-6,  # float  防除零小量
):
    """Compute spatially-varying gamma field from innovation (obs - bg).
    
    Returns:
        gamma: np.ndarray, shape (H, W)
    """
    # ── 退化模式：R_norm < 0 时返回全 1 gamma（等效于关闭加权）
    if R_norm < 0:
        H, W = int(np.asarray(obs).shape[-2]), int(np.asarray(obs).shape[-1])
        return np.ones((H, W), dtype=np.float32)

    def _to_numpy(arr):
        if isinstance(arr, xr.DataArray):
            arr = arr.values
        arr = np.asarray(arr)
        if arr.ndim == 4 and arr.shape[0] == 1:
            arr = arr[0]
        return arr

    obs      = _to_numpy(obs)
    bg       = _to_numpy(bg)
    obs_mask = _to_numpy(obs_mask)
    
    # Robust mask: only where obs_mask is True AND both obs and bg are finite
    finite_mask = np.isfinite(obs) & np.isfinite(bg) & obs_mask.astype(bool)
    finite_mask_f = finite_mask.astype(np.float32)
    
    # ── Step 1：计算 Innovation ───────────────────────────
    # Use np.where to avoid NaN * 0 = NaN propagation
    d = np.where(finite_mask, obs - bg, 0.0)  # (C, H, W)
    
    # ── Step 2：每格点多通道聚合 ─────────────────────────
    n_j = finite_mask_f.sum(axis=0)       # (H, W)
    valid_station = (n_j >= min_n)        # (H, W) bool
    
    d_sq_sum  = (d ** 2).sum(axis=0)      # (H, W)
    mean_d_sq = d_sq_sum / np.maximum(n_j, 1.0)  # (H, W)
    
    # 背景误差估计（减去观测误差本底，取正）
    sigma_hat = np.maximum(mean_d_sq - R_norm, 0.0)  # (H, W)
    sigma_hat = sigma_hat * valid_station.astype(np.float32)  # 非站点处置 0
    
    # ── Step 3：高斯插值到全球格点 ───────────────────────
    numerator   = gaussian_filter(sigma_hat, sigma=L_pixels)
    denominator = gaussian_filter(valid_station.astype(np.float32), sigma=L_pixels)
    
    has_info = (denominator > eps)
    
    valid_values = sigma_hat[valid_station]
    v0 = np.median(valid_values) if valid_values.size > 0 else eps
    v0 = max(v0, eps)
    
    gamma_raw = np.where(
        has_info,
        numerator / np.maximum(denominator, eps),
        v0
    )  # (H, W)
    
    # ── Step 4：归一化 + Clip（取倒数：背景误差大 → gamma 小 → 减弱约束）
    gamma = np.clip(v0 / np.maximum(gamma_raw, eps), gamma_min, gamma_max)  # (H, W)
    
    return gamma


def compute_gamma_field_chw(
        obs, bg, obs_mask, b_variance=None, reference_variance=None,
        R_norm=0.1, L_pixels=5.0,
        gamma_min=0.5, gamma_max=2.0,
        gamma_reference=1.0, deadband_low=0.7, deadband_high=1.3,
        min_n=3, eps=1e-6,
):
    """Return a channel-level filtered gamma field with shape (C, H, W).

    The preferred innovation reference is an offline channel-wise ``S0(C)``
    in normalized state units.  A B0+R reference remains available as a
    compatibility fallback when ``reference_variance`` is omitted.  Gaussian
    filtering is horizontal only and is applied independently for every C.
    Only innovations outside the consistency interval [deadband_low,
    deadband_high] change the background precision.  The square-root mapping
    converts a variance mismatch into a standard-deviation-scale precision
    multiplier, while retaining gamma=1 inside the deadband.
    Locations without a valid channel observation retain gamma=1.
    """
    def _to_chw(value):
        if isinstance(value, xr.DataArray):
            value = value.values
        value = np.asarray(value)
        if value.ndim == 4:
            if value.shape[0] != 1:
                raise ValueError('CHW gamma currently requires a singleton B dimension')
            value = value[0]
        if value.ndim != 3:
            raise ValueError('CHW gamma inputs must have shape (C,H,W)')
        return value.astype(np.float32, copy=False)

    obs = _to_chw(obs)
    bg = _to_chw(bg)
    obs_mask = _to_chw(obs_mask).astype(bool)
    if b_variance is not None:
        b_variance = _to_chw(b_variance).astype(np.float32, copy=False)
    if obs.shape != bg.shape or obs.shape != obs_mask.shape:
        raise ValueError(
            f'CHW gamma shape mismatch: obs={obs.shape} bg={bg.shape} '
            f'mask={obs_mask.shape}'
        )
    if reference_variance is not None:
        if isinstance(reference_variance, xr.DataArray):
            reference_variance = reference_variance.values
        reference_variance = np.asarray(reference_variance, dtype=np.float32)
        if reference_variance.ndim == 1:
            if reference_variance.size != obs.shape[0]:
                raise ValueError(
                    'CHW gamma reference length must match the C dimension'
                )
            reference_variance = reference_variance[:, None, None]
        elif reference_variance.shape != obs.shape:
            raise ValueError(
                'CHW gamma reference must have shape (C,) or (C,H,W)'
            )
        reference_variance = np.broadcast_to(
            reference_variance, obs.shape
        ).astype(np.float32, copy=False)
    else:
        if b_variance is None or b_variance.shape != obs.shape:
            raise ValueError(
                'CHW gamma requires reference_variance or a B variance field '
                'with shape (C,H,W)'
            )
        if not np.isfinite(gamma_reference) or gamma_reference <= 0.0:
            raise ValueError('gamma_reference must be finite and positive')
        reference_variance = b_variance + float(R_norm)
    if not np.isfinite(deadband_low) or not np.isfinite(deadband_high):
        raise ValueError('CHW gamma deadband must be finite')
    if deadband_low <= 0.0 or deadband_low > deadband_high:
        raise ValueError('CHW gamma deadband must satisfy 0 < low <= high')
    if gamma_min < 0.0 or gamma_max <= 0.0 or gamma_min > gamma_max:
        raise ValueError('CHW gamma bounds are invalid')

    finite = obs_mask & np.isfinite(obs) & np.isfinite(bg) & np.isfinite(reference_variance)
    valid_b = finite & (reference_variance > 0.0)
    innovation2 = np.zeros_like(obs, dtype=np.float32)
    innovation2[valid_b] = (
        (obs[valid_b] - bg[valid_b]) ** 2
        / np.maximum(reference_variance[valid_b], eps)
    )
    valid_f = valid_b.astype(np.float32)
    sigma = (0.0, float(L_pixels), float(L_pixels))
    numerator = gaussian_filter(innovation2 * valid_f, sigma=sigma, mode=('nearest', 'nearest', 'wrap'))
    denominator = gaussian_filter(valid_f, sigma=sigma, mode=('nearest', 'nearest', 'wrap'))
    gamma = np.ones_like(innovation2, dtype=np.float32)
    has_info = denominator > eps
    filtered_q = numerator / np.maximum(denominator, eps)
    low = filtered_q < float(deadband_low)
    high = filtered_q > float(deadband_high)
    gamma[has_info & low] = np.sqrt(
        float(deadband_low) / np.maximum(filtered_q[has_info & low], eps)
    )
    gamma[has_info & high] = np.sqrt(
        float(deadband_high) / np.maximum(filtered_q[has_info & high], eps)
    )
    counts = valid_b.sum(axis=(1, 2))
    gamma[counts < int(min_n)] = 1.0
    return np.clip(gamma, float(gamma_min), float(gamma_max)).astype(np.float32)



class GlobalDiffusion(Nc, DataArrayManager):
    """
    全局扩散类，使用单个 GroupsGlobalUnet 模型处理全部27层ERA5数据
    
    功能：
    1. 无条件生成样本 (unconditional_sample)
    2. 后验采样 (posterior_sample) - 使用DPS算法
    
    继承 DataArrayManager 获得数据加载和处理能力
    """
    
    def __init__(self, c, restart: bool = True, load_id: int = -1):
        """ ──────────────────────────────────────────
    # t_switch=0.9, n1=20 (20 SDE Euler steps, dt=0.005)
    # Method: multi-condition-Euler-dpm++2m (stage 2: DPM2M + DPS, 40 LogSNR steps)
    # H0 ≈ 163, speed ≈ 45s (nall=500, MOJIE 2024-09-04)
    # Balanced quality/speed; stage 2 DPM2M 2nd-order > DPM2S 1st-order

        Args:
            c: ExpConfig 配置对象
            restart: 是否强制重新生成。True 时覆盖已有文件，False 时跳过已有文件（断点续跑）。
            load_id: 加载模型权重的 epoch 编号，默认 -1 表示最新。
        """
        # 初始化 DataArrayManager（继承 dataset_ERA5_surface_cache 和 SDE）
        # 从配置中获取 dtype，默认为 float32
        dtype = getattr(c, 'dtype', torch.float32)
        DataArrayManager.__init__(
            self,
            device=c.device,
            dtype=dtype,
            ERA5_var=c.c.var,
            ERA5s_var=c.c.vars,
            time=getattr(c, 'dataset_times', c.c.time_full),
            plev=c.c.plev,
            lat=c.c.lat,
            lon=c.c.lon,
            use_cache=False,
        )
        
        self.config = c
        self.workdir = c.workdir
        self.restart = restart
        self.load_id = load_id
        
        # 补全 Nc.__init__ 中设置但 GlobalDiffusion 遗漏的属性
        # (GlobalDiffusion 未调用 Nc.__init__，导致 pathmode/era5_zs/var 等缺失)
        self.var = c.c.var
        self.vars = c.c.vars
        self.plev = c.c.plev
        self.lat = c.c.lat
        self.lon = c.c.lon
        self.pathmode = getattr(c, 'pathmode', 'oper')
        from ddsa_shared.config import c as pylib_c
        from utils.dataarray import load_era5_surface_geopotential
        self.era5_zs = load_era5_surface_geopotential(pylib_c.statics_dir / 'era5_zs.nc')
        
        # SDEdit 后处理参数
        self.sdedit_n = getattr(c, 'sdedit_n', 0)
        self.sdedit_t = getattr(c, 'sdedit_t', 0.04)
        self.sdedit_dt = getattr(c, 'sdedit_dt', 0.001)
        
        # 初始化 MaskGenerator（组合而非继承）
        self.mask_gen = MaskGenerator(
            C=self.C,
            lat=self.lat,
            lon=self.lon
        )
        
        # 初始化模型
        self.model = self._init_model()
        self.forecast_model = None
    


    def _init_model(self):
        """初始化 SiD2UnetV2 shallow-wide 模型并加载权重"""
        model_path = Path(os.environ.get(
            'DDDA_CHECKPOINT',
            'step_100000_0.0878.pt',
        ))
        model = SiD2UnetV2(
            dim_in=self.config.c.C_in, dim_out=self.config.c.C_out,
            **SID_CONFIGS['shallow_wide'],
            resnet_block_groups=8,
            use_checkpoint=True,
        )
        # 加载模型权重（先在 CPU 加载，避免 GPU 显存碎片）
        checkpoint = torch.load(model_path, map_location='cpu', mmap=True)
        model.load_state_dict(checkpoint['model'], strict=True)
        logger.info(f"[Model] Loaded from {model_path}")
        # 将模型移到指定设备
        model = model.to(self.device)
        # 清空 CUDA 缓存，消除 checkpoint 加载产生的碎片
        torch.cuda.empty_cache()
        return model

    def _init_forecast_model(self):
        """Lazy-load the 1h residual ML forecast model."""
        model_path = Path(getattr(
            self.config,
            'forecast_model_path',
            'latest.pt',
        ))
        model = SiD2ForecastUnet(
            dim_in=self.config.c.C_in,
            dim_out=self.config.c.C_out,
            **SID_FORECAST_CONFIGS['shallow_wide'],
            resnet_block_groups=8,
            use_checkpoint=False,
        )
        checkpoint = torch.load(model_path, map_location='cpu')
        state = checkpoint.get('model', checkpoint)
        model.load_state_dict(state, strict=True)
        model = model.to(self.device).eval()
        logger.info(f'Loaded ML forecast model from {model_path}')
        torch.cuda.empty_cache()
        return model

    def _get_forecast_model(self):
        if self.forecast_model is None:
            self.forecast_model = self._init_forecast_model()
        return self.forecast_model

    def _era5_dataset_to_da2(self, ds: xr.Dataset) -> xr.DataArray:
        """Convert an ERA5-format Dataset from workdir to normalized da2."""
        era5 = ds.drop_vars(['clwc', 'ciwc', 'crwc', 'cswc', 'zs'], errors='ignore')
        renames = {}
        for old, new in [('longitude', 'lon'), ('latitude', 'lat'),
                         ('pressure_level', 'plev'), ('valid_time', 'time')]:
            if old in era5.dims or old in era5.coords:
                renames[old] = new
        if renames:
            era5 = era5.rename(renames)
        era5 = era5.sortby('lat', ascending=True)
        if float(np.nanmax(era5.plev.values)) < 2000:
            era5 = era5.assign_coords(plev=era5.plev.values * 100.0)

        plev_da = era5[self.var].to_array(dim='var').transpose('time', 'var', 'plev', 'lat', 'lon')
        plev_da = plev_da.isel(time=0).sel(var=self.var, plev=self.plev, lat=self.lat, lon=self.lon)
        plev_da = self.ERA5_normalize(plev_da)
        plev_da = plev_da.stack({'C': ['var', 'plev']}).transpose('C', 'lat', 'lon')
        plev_da['C'] = [f'{v}{int(p)}' for v, p in zip(plev_da['var'].values, plev_da.plev.values)]

        surface_da = era5[self.vars].to_array(dim='var').transpose('time', 'var', 'lat', 'lon')
        surface_da = surface_da.isel(time=0).sel(var=self.vars, lat=self.lat, lon=self.lon)
        surface_da = self.ERA5s_normalize(surface_da).rename({'var': 'C'})

        da2 = xr.concat([plev_da, surface_da], dim='C')
        return da2.expand_dims('B')

    def _forecast_step_to_timedelta(self, step) -> pd.Timedelta:
        if isinstance(step, pd.Timedelta):
            return step
        if isinstance(step, np.timedelta64):
            return pd.Timedelta(step)
        if isinstance(step, str):
            return pd.Timedelta(step)
        return pd.Timedelta(hours=float(step))

    def _da2_to_h2_dataset(self, da2: xr.DataArray, init: pd.Timestamp,
                           step: pd.Timedelta) -> xr.Dataset:
        """Write ML forecast da2 as the h2 subset consumed by h2toda2."""
        valid_time = init + step
        era5 = self.da2toera5(da2, valid_time)
        plev_pa = era5.pressure_level.values * 100.0
        lat = era5.latitude.values
        lon = era5.longitude.values
        time = pd.date_range(init, periods=int(step.total_seconds() // 3600) + 1, freq='h')
        target_index = len(time) - 1

        data_vars = {}
        for src, dst in [('u', 'u'), ('v', 'v'), ('t', 't'), ('q', 'qv'), ('z', 'gz')]:
            arr = np.full((len(time), len(plev_pa), len(lat), len(lon)), np.nan, dtype=np.float32)
            arr[target_index] = era5[src].isel(valid_time=0).values.astype(np.float32)
            data_vars[dst] = (['time', 'lev', 'lat', 'lon'], arr)
        data_vars['area'] = (['lat', 'lon'], np.ones((len(lat), len(lon)), dtype=np.float32))

        h2 = xr.Dataset(
            data_vars,
            coords={
                'time': time,
                'lev': plev_pa,
                'lat': lat,
                'lon': lon,
            },
        )
        # This h2-compatible qv already contains ERA5 specific humidity.
        h2['qv'].attrs.update(standard_name='specific_humidity',
                               humidity_representation='specific_humidity',
                               units='kg kg-1')
        h2.attrs['humidity_interface'] = 'gmcore_specific_humidity_v1'
        return h2

    def _ml_forecast(self, init: pd.Timestamp, step: pd.Timedelta, h2_path: Path):
        """Run the supervised 1h residual model and save an h2-compatible file."""
        step = self._forecast_step_to_timedelta(step)
        step_hours = int(step.total_seconds() // 3600)
        if step_hours < 1 or step != pd.Timedelta(hours=step_hours):
            raise ValueError(f'ML forecast only supports whole-hour positive steps, got {step}')

        init_path = time2path(init, 'era5', self.workdir, self.config.pathmode)
        with xr.open_dataset(init_path) as ds:
            da = self._era5_dataset_to_da2(ds.load())

        model = self._get_forecast_model()
        current = pd.Timestamp(init)
        with torch.no_grad():
            for _ in range(step_hours):
                input_dict = {
                    'x': self.tots(da.values),
                    'cond': self.tots(self.extra_channel(current)[None, ...]),
                }
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16,
                                    enabled=str(self.device).startswith('cuda')):
                    residual = model(input_dict)
                x_next = input_dict['x'] + residual.float()
                da = self.arr2da2(x_next.cpu().numpy())
                current += pd.Timedelta(hours=1)

        h2 = self._da2_to_h2_dataset(da, init, step)
        h2_path.parent.mkdir(parents=True, exist_ok=True)
        h2.to_netcdf(h2_path)
        logger.info(f'[forecast] ML forecast saved h2-compatible file: {h2_path}')
        return h2_path
    

    # ------------------------------------------------------------------
    # MaskGenerator 代理方法（保持向后兼容）
    # ------------------------------------------------------------------
    def global_mask(self, n, seed=42, apply_terrain_mask=True, mask_sp=True):
        """代理到 self.mask_gen.global_mask"""
        return self.mask_gen.global_mask(n=n, seed=seed, apply_terrain_mask=apply_terrain_mask, mask_sp=mask_sp)
    
    def land_sea_mask(self, nland, nsea, seed=42, zs=20, apply_terrain_mask=True, mask_sp=True):
        """代理到 self.mask_gen.land_sea_mask"""
        return self.mask_gen.land_sea_mask(
            nland=nland, nsea=nsea, seed=seed, zs=zs, apply_terrain_mask=apply_terrain_mask, mask_sp=mask_sp
        )
    
    def real_mask(self, stations_df=None, buffer_size=0, station_file=None, timestamp=None, apply_terrain_mask=True, mask_sp=True):
        """代理到 self.mask_gen.real_mask"""
        return self.mask_gen.real_mask(
            stations_df=stations_df, buffer_size=buffer_size,
            station_file=station_file, timestamp=timestamp, apply_terrain_mask=apply_terrain_mask, mask_sp=mask_sp
        )
    
    def uniform_grid_mask(self, stride=8, apply_terrain_mask=True, mask_sp=True):
        """代理到 self.mask_gen.uniform_grid_mask"""
        return self.mask_gen.uniform_grid_mask(stride=stride, apply_terrain_mask=apply_terrain_mask, mask_sp=mask_sp)
    
    def _prepare_conditions(self, conditions: list) -> list:
        """
        准备DPS条件，将 xarray DataArray 转换为 tensor
    # ───────────────────────────────────────────────────────────────────────

        Args:
            conditions: [(cond_da, mask_da, guidance), ...]
        
        Returns:
            [(y_tensor, y_mask_tensor, guidance), ...]
        """
        dps_conditions = []
        for cond_da, mask_da, guidance in conditions:
            # 使用 sde.tots 转换为 tensor 并移到设备上
            y_tensor = self.tots(cond_da)
            y_mask_tensor = self.tots(mask_da)
            dps_conditions.append((y_tensor, y_mask_tensor, guidance))
        return dps_conditions
    
    def unconditional_sample(self, time: pd.Timestamp, 
                            t: float = 1.0, 
                            dt: float = None,
                            method: Literal['SDE', 'ODE', 'unconditional_hybrid_SDE_Euler_DPMpp2M', 'unconditional_uniform_SDE_Euler'] = None,
                            *, n1: int = None, n2: int = None,
                            t_switch: float = 0.8, sde_noise_scale: float = 1.0,
                            n_steps: int = None, t_end: float = .0001):
        """
        无条件采样并保存
    # ───────────────────────────────────────────────────────────────────────

        Args:
            time: pd.Timestamp, 用于条件通道
            t: 噪声水平，默认 1.0
            dt: 去噪时间步，默认使用 config.dt
            method: 去噪方法 SDE/ODE，默认使用 config.method
        """
        # 使用配置默认值
        dt = dt if dt is not None else self.config.dt
        method = method if method is not None else self.config.method
        
        # 若传入的是 two-stage 名称，obs_only 退化为单阶段等价方法
        if method == 'two-stage-SDE':
            method = 'SDE'
        elif method == 'two-stage-ODE':
            method = 'ODE'
        
        from .experiment_runtime.prior_sampler import (HYBRID_PRIOR_METHOD, UNIFORM_PRIOR_METHOD,
            sample_unconditional_hybrid, sample_unconditional_uniform)
        from .experiment_runtime.sampler_configuration import validate_sde_noise_scale, resolve_stage_counts
        scale = validate_sde_noise_scale(sde_noise_scale)
        hybrid = method == HYBRID_PRIOR_METHOD
        uniform = method == UNIFORM_PRIOR_METHOD
        if not uniform and n_steps is not None:
            raise ValueError('explicit uniform step count requires the uniform prior method')
        if uniform:
            if type(n_steps) is not int or n_steps<1 or n1 is not None or n2 is not None:
                raise ValueError('uniform prior requires one explicit step count without hybrid stages')
            if self.sdedit_n!=0 or getattr(self.config,'ens_num',1)!=1:
                raise ValueError('uniform prior requires one raw state and sdedit_n=0')
        elif hybrid:
            n1, n2 = resolve_stage_counts(n1, n2)
            if self.sdedit_n != 0 or getattr(self.config, 'ens_num', 1) != 1:
                raise ValueError('unconditional hybrid requires one raw state and sdedit_n=0')
        elif method not in ('SDE', 'ODE'):
            raise ValueError('unknown unconditional sampler method: ' + str(method))
        elif scale != 1.0 or n1 is not None or n2 is not None:
            raise ValueError('explicit stage counts/process noise require the unconditional hybrid method')

        # 提前检查目标文件是否已存在
        era5_path = time2path(time, 'era5', self.workdir, self.config.pathmode)
        if (hybrid or uniform) and era5_path.exists():
            raise FileExistsError('preserve existing unconditional prior output')
        if not self.restart and era5_path.exists():
            logger.info(f'[unconditional_sample] {time} SKIPPED (era5 exists)')
            return None
        
        # 生成噪声
        bigda_xt = self.gen_noise()
        
        # 准备输入
        input_dict = {
            'x': self.tots(bigda_xt),
            'cond': self.tots(self.extra_channel(time))
        }
        
        # 使用 SDE 类的高级函数进行采样
        if method == 'SDE':
            result_dict = self.SDE_Euler(
                self.model, input_dict, t, dt
            )
        elif uniform:
            result_dict = sample_unconditional_uniform(self,self.model,input_dict,
                t_start=t,t_end=t_end,n_steps=n_steps,sde_noise_scale=scale)
            self.last_unconditional_sampler_audit=result_dict.pop('_uniform_timestep_audit')
        elif method == 'ODE':
            result_dict = self.ODE_DPM2M(
                self.model, input_dict, t, dt
            )
        else:
            result_dict = sample_unconditional_hybrid(self, self.model, input_dict,
                t_start=t, dt=dt, t_switch=t_switch, n1=n1, n2=n2, sde_noise_scale=scale)

        # 转回 DataArray
        da = self.arr2da2(result_dict['x'].cpu().numpy())
        da = da.mean(dim='B', keepdims=True)
        
        # SDEdit 细化：对结果加噪后去噪，进一步提升平滑度
        if self.sdedit_n > 0:
            x0_dict = {
                'x': da.values,
                'cond': self.extra_channel(time)
            }
            sdedit_result = self.SDEdit(self.model, x0_dict, n=self.sdedit_n, t_sweat=self.sdedit_t, dt=self.sdedit_dt)
            sdedit_da = self.arr2da2(sdedit_result['x'].cpu().numpy())
            da = sdedit_da
        
        era5 = self.da2toera5(da, time)
        era5.to_netcdf(time2path(time, 'era5', self.workdir, self.config.pathmode))
        return da
    

    # ── Recommended n1=20 + n2=40 guided ────────────────────────────────────
    # t_switch=0.9, n1=20 (20 SDE Euler steps, dt=0.005)
    # Method: multi-condition-Euler-dpm++2m (stage 2: DPM2M + DPS, 40 LogSNR steps)
    # H0 ≈ 163, speed ≈ 45s (nall=500, MOJIE 2024-09-04)
    # Balanced quality/speed; stage 2 DPM2M 2nd-order > DPM2S 1st-order
    # ───────────────────────────────────────────────────────────────────────
    def posterior_sample(self, init: pd.Timestamp, step: pd.Timedelta,
                         mask_type: Literal['global', 'land_sea', 'real', 'uniform'] = 'global',
                         stride: int = 8,
                         ens_num: int = None,
                         t: float = 1.0,
                         dt: float = 0.03,
                         t_switch = 0.2,
                         n1: int = None,
                         n2: int = None,
                         method: Literal['two-stage-SDE', 'two-stage-ODE', 'multi-condition-sde',
                                         'multi-condition-ode', 'multi-condition-dpm++2m',
                                         'multi-condition-dpm++2s', 'repaint-sde', 'repaint-ode'] = 'two-stage-SDE',
                         guidance: float = None,
                         path: str = None,
                         mask_terrain: bool = True,
                         mask_sp: bool = False,
                         repaint_stop_t: float = None,
                         mask: xr.DataArray = None,
                         obs: xr.DataArray = None,
                         use_gamma_field: bool = True,
                         sde_noise_scale: float = 1.5,
                         background_cache = None):
        """
        后验采样并保存（使用背景场和探空观测）
    # ───────────────────────────────────────────────────────────────────────

        Args:
            init: 初始时间
            step: 预报步长
            mask_type: 掩码类型 ('global', 'land_sea', 'real', 'uniform')
            stride: 均匀网格采样间隔（仅当 mask_type='uniform' 时有效）
            ens_num: 集合成员数，默认使用 config.ens_num
            t: 噪声水平，默认 1.0
            dt: 去噪时间步，默认使用 config.dt
            t_switch: 两阶段切换阈值，默认 0.2
            method: 去噪方法 two-stage-SDE/two-stage-ODE/multi-condition-sde/multi-condition-ode/
                     multi-condition-dpm++2m/multi-condition-dpm++2s/repaint-sde/repaint-ode，默认使用 config.method
            guidance: DPS guidance 强度，默认使用 config.guidance_radiosonde_BO
            path: str or Path, optional, 自定义h2文件路径。如果提供，将直接使用该路径作为背景场
            mask_terrain: 是否应用地形掩码
            mask_sp: 是否掩码 sp 通道
            repaint_stop_t: float, 仅当 method='repaint-sde'/'repaint-ode' 时有效。
                            当 t <= repaint_stop_t 时停止 repaint 背景场约束，让观测自由发挥。
                            None 表示始终 repaint 到 t_bound。
            mask: xr.DataArray, optional, 自定义空间观测掩码。
                            形状须与 truth 场一致 (var, plev, lat, lon)。
                            值为 1 的格点被当作观测，值为 0 被忽略。
                            如果提供，将完全覆盖 mask_type 的自动生成逻辑。
                            典型场景：测试 mask_type 不支持的特殊观测分布（环形、径向、自定义区域等）
            obs: xr.DataArray, optional, 自定义观测值，形状须可与 truth 广播。
                            None 时使用 ERA5 truth 作为完美 OSSE 观测。
                            用于带噪声观测或外部观测值消融。
            sde_noise_scale: 非负过程噪声倍率 k；仅混合 DPS 支持非默认值，k=1 保留 e=None。
            use_gamma_field: bool, optional, 是否启用空间自适应 gamma 场。
                             None 时使用 config.use_gamma_field。
                             启用后会在观测条件中加入基于 innovation 的空间权重。
        """
        from .experiment_runtime.sampler_configuration import sde_noise_coefficient
        from .experiment_runtime.timing import record_stage
        process_noise = sde_noise_coefficient(self, sde_noise_scale)
        # 使用配置默认值
        ens_num = ens_num if ens_num is not None else self.config.ens_num
        dt = dt if dt is not None else self.config.dt
        method = method if method is not None else self.config.method
        # 方法名校验
        _valid_methods = {
            'two-stage-SDE', 'two-stage-ODE',
            'multi-condition-sde', 'multi-condition-ode',
            'multi-condition-dpm++2m', 'multi-condition-dpm++2s',
            'multi-condition-Euler-dpm++2s',
            'multi-condition-Euler-dpm++2s-free',
            'multi-condition-Euler-dpm++2m',
            'multi-condition-Euler-dpm++2m-tfg',
            'multi-condition-Euler-dpm++2m-free',
            'forecast-noisy-obs-sde',
            'forecast-noisy-obs-ode',
            'repaint-sde', 'repaint-ode',
        }
        if method not in _valid_methods:
            raise ValueError(f"Unknown method: {method}. Valid methods: {_valid_methods}")
        if process_noise is not None and method != 'multi-condition-Euler-dpm++2m':
            raise ValueError("nondefault sde_noise_scale requires multi-condition-Euler-dpm++2m")
        logger.info("[posterior_sample] SDE process noise scale k=%.6g; e(t)=k*g(t)", sde_noise_scale)
        guidance = guidance if guidance is not None else self.config.guidance_radiosonde_BO
        path = time2path(init, 'h2', self.workdir, self.config.pathmode) if path is None else path

        # 提前检查目标文件是否已存在
        era5_path = time2path(init + step, 'era5', self.workdir, self.config.pathmode)
        if not self.restart and era5_path.exists():
            logger.info(f'[posterior_sample] {init + step} SKIPPED (era5 exists)')
            return None

        start_from_noisy_forecast = method in ('forecast-noisy-obs-sde', 'forecast-noisy-obs-ode')

        # 获取背景场（从 h2 文件）— background guidance 或 noisy-forecast start 需要读取
        if self.config.guidance_background > 0 or start_from_noisy_forecast:
            background = self.h2toda2(init, step, path) if background_cache is None else background_cache.get(self, init, step, path)
            background_mask = xr.where(np.isfinite(background), 1, 0)
            
            # Include water vapor (q) in background guidance by default. Set
            # config.assimilate_background_q=False only for explicit ablations.
            if not getattr(self.config, 'assimilate_background_q', True):
                for c in background_mask.C.values:
                    if c.startswith('q'):
                        background_mask.loc[{'C': c}] = 0
            logger.info(f"[posterior_sample] Valid background grid points: {int(background_mask.max(dim='C').sum().values)}")
        else:
            logger.info("[posterior_sample] guidance_background=0, skipping h2 read")
            background = None
            background_mask = None
        
        # OSSE mode derives observations from ERA5 truth.  Real-observation
        # mode supplies ``obs`` directly and must not require an ERA5 read.
        truth = self.getda2(init + step, read_source=True) if obs is None else None
        
        # 根据掩码类型生成观测，或直接传入自定义 mask
        if mask is not None:
            pass  # 使用传入的 mask
        elif mask_type == 'global':
            mask = self.global_mask(self.config.nall, apply_terrain_mask=mask_terrain ,mask_sp=mask_sp)
        elif mask_type == 'land_sea':
            mask = self.land_sea_mask(self.config.nland, self.config.nsea, apply_terrain_mask=mask_terrain, mask_sp=mask_sp)
        elif mask_type == 'real':
            mask, matched_stations = self.real_mask(timestamp=init + step, mask_sp=mask_sp, apply_terrain_mask=mask_terrain)
            logger.info(f"[real_mask] {init + step} 选中 {len(matched_stations)} 个探空站点作为观测")
        elif mask_type == 'uniform':
            mask = self.uniform_grid_mask(stride=stride, mask_sp=mask_sp, apply_terrain_mask=mask_terrain)  
        else:
            raise ValueError(f"Unknown mask_type: {mask_type}")
        
        # 观测条件（conditional on guidance > 0）
        if guidance > 0:
            obs_source = truth if obs is None else obs
            radiosondes = obs_source * mask
            radiosondes_mask = mask
            logger.info(f"[posterior_sample] Valid radiosonde grid points: {int(radiosondes_mask.max(dim='C').sum().values)}")
        else:
            logger.info("[posterior_sample] observation guidance=0, skipping obs read")
            radiosondes = None
            radiosondes_mask = None
        
        # Build the conditions in normalized model space.  In the explicit
        # 3DVar mode, the same diagonal B precision is used by both terms and
        # alpha=R/B supplies the observation precision ratio; one external
        # guidance scale then multiplies the complete objective.
        three_dvar = bool(getattr(self.config, 'three_dvar_likelihood', False))
        three_dvar_alpha = float(getattr(self.config, 'three_dvar_alpha', 0.1))
        if three_dvar and three_dvar_alpha <= 0.0:
            raise ValueError('three_dvar_alpha must be positive')
        requested_gamma = (
            use_gamma_field
            if use_gamma_field is not None
            else getattr(self.config, 'use_gamma_field', False)
        )
        if three_dvar and requested_gamma:
            raise ValueError('Gaussian gamma is incompatible with fixed 3DVar B/R likelihood')

        cond_bg = None
        cond_obs = None
        bg_weight = None
        if three_dvar:
            if not getattr(self.config, 'use_b0_background_weight', False):
                raise ValueError('3DVar likelihood requires an explicit diagonal B precision weight')
            precision_template = background if background is not None else radiosondes
            if precision_template is None:
                raise ValueError('3DVar likelihood requires background or observation coordinates')
            variance_path = getattr(self.config, 'three_dvar_b_variance_path', None)
            if variance_path:
                b_variance = load_three_dvar_background_variance(
                    self.config, precision_template
                )
                precision_scale = float(
                    getattr(self.config, 'three_dvar_precision_scale', 1.0)
                )
                if precision_scale <= 0.0:
                    raise ValueError('three_dvar_precision_scale must be positive')
                bg_weight = precision_scale / b_variance
                precision_source = (
                    f"variance={variance_path} "
                    f"var={getattr(self.config, 'three_dvar_b_variance_var', 'background_error_mse_normalized')} "
                    f"scale={precision_scale:.6g}"
                )
            else:
                bg_weight = load_b0_background_weight(self.config, precision_template)
                precision_source = (
                    f"weight={getattr(self.config, 'b0_background_weight_path')} "
                    f"var={getattr(self.config, 'b0_background_weight_var', 'weight_clipped')}"
                )
            overall_guidance = float(self.config.guidance_background)
            if overall_guidance <= 0.0:
                # The initial posterior has no GMCORE background.  Keep its
                # observation-only term on the same external scale that will
                # be used for the cycling 3DVar objective.
                overall_guidance = float(
                    getattr(self.config, 'guidance_radiosonde_BO', 0.0)
                )
            common_guidance = 0.5 * overall_guidance
            logger.info(
                '[posterior_sample] 3DVar likelihood: alpha=R/B=%.6g '
                'common_external_guidance=%.6g B_precision_min=%.3g max=%.3g source=%s',
                three_dvar_alpha,
                overall_guidance,
                float(bg_weight.min().values),
                float(bg_weight.max().values),
                precision_source,
            )
            if background is not None and overall_guidance > 0:
                cond_bg = (
                    background, background_mask, common_guidance,
                    None, bg_weight, 'background'
                )
            if radiosondes is not None:
                obs_weight = bg_weight / three_dvar_alpha
                cond_obs = (
                    radiosondes, radiosondes_mask, common_guidance,
                    None, obs_weight, 'obs'
                )
                if background is None:
                    logger.info(
                        '[posterior_sample] 3DVar likelihood initial step: '
                        'observation term only; no background state is available'
                    )
        else:
            obs_weight = None
            if background is not None and self.config.guidance_background > 0:
                applied_weight_path = getattr(self.config, 'applied_background_weight_file', None)
                if applied_weight_path:
                    if getattr(self.config, 'use_b0_background_weight', False) or requested_gamma:
                        raise ValueError('precomputed weight cannot be combined with B0 or gamma adaptation')
                    from utils.experiment_runtime.spread_weights import load_applied_guidance_weights
                    obs_input = (truth if obs is None else obs) if radiosondes is not None else None
                    bg_weight, obs_weight = load_applied_guidance_weights(
                        applied_weight_path, background, obs_input, radiosondes_mask
                    )
                    logger.info('[posterior_sample] exact precomputed background weight: %s min=%.6g max=%.6g',
                                applied_weight_path, float(bg_weight.min()), float(bg_weight.max()))
                elif getattr(self.config, 'use_b0_background_weight', False):
                    bg_weight = load_b0_background_weight(self.config, background)
                    logger.info(
                        f"[posterior_sample] B0 background weight enabled: "
                        f"{getattr(self.config, 'b0_background_weight_path')} "
                        f"var={getattr(self.config, 'b0_background_weight_var', 'weight_clipped')} "
                        f"min={float(bg_weight.min().values):.3g} max={float(bg_weight.max().values):.3g}"
                    )
                if bg_weight is None:
                    cond_bg = (background, background_mask, self.config.guidance_background)
                else:
                    cond_bg = (background, background_mask, self.config.guidance_background, None, bg_weight)
            cond_obs = (radiosondes, radiosondes_mask, guidance) if radiosondes is not None else None
            if obs_weight is not None:
                if method != 'multi-condition-Euler-dpm++2m' or getattr(self, 'dps_grad_mode', 'l2sq') != 'l2sq':
                    raise ValueError('common Flow weights require squared-residual Euler–DPM++2M')
                cond_bg = (*cond_bg, 'background')
                cond_obs = (*cond_obs, None, obs_weight, 'obs')
        
        # ── 空间自适应 gamma 场 ──────────────────────────────
        use_gamma_field = use_gamma_field if use_gamma_field is not None else self.config.use_gamma_field
        gamma_field = None
        flow_gamma_np = None
        if requested_gamma and cond_bg is not None and cond_obs is not None:
            if getattr(self.config, 'flow_gamma_field', False):
                flow_reference_path = getattr(self.config, 'flow_gamma_reference_file', None)
                if getattr(self.config, 'flow_gamma_layer_innovation', False):
                    flow_reference, flow_reference_path = save_layer_innovation_receipt(
                        self,
                        background, radiosondes, radiosondes_mask, background_mask,
                        pd.Timestamp(init + step),
                    )
                    gamma_np = flow_reference.gamma.values
                    logger.info('[posterior_sample] layer innovation gamma area means %.9f..%.9f',
                                float(flow_reference.area_mean.min()), float(flow_reference.area_mean.max()))
                elif getattr(self.config, 'flow_gamma_simple_wind', False):
                    flow_reference = compute_simple_wind_gamma_chw(
                        background, background_mask,
                        strength=self.config.flow_gamma_strength,
                        smooth_pixels=self.config.flow_gamma_smooth_pixels,
                        gamma_min=self.config.flow_gamma_min,
                        gamma_max=self.config.flow_gamma_max,
                    )
                    gamma_np = flow_reference['gamma'].values
                    valid_time = pd.Timestamp(init + step)
                    hour = int((valid_time - pd.Timestamp(self.config.init)) / pd.Timedelta(hours=1))
                    flow_reference.attrs['valid_time'] = str(valid_time)
                    gamma_path = Path(self.workdir) / f'flow_gamma_h{hour:02d}.nc'
                    if gamma_path.exists():
                        raise FileExistsError(f'preserve existing flow map: {gamma_path}')
                    flow_reference.to_netcdf(gamma_path)
                    flow_reference_path = str(gamma_path)
                    logger.info('[posterior_sample] simple wind UV weighted mean=%.9f strength=%.3f',
                                flow_reference.attrs['uv_weighted_mean'], self.config.flow_gamma_strength)
                else:
                    if not flow_reference_path:
                        raise ValueError('flow gamma requires flow_gamma_reference_file')
                    flow_reference = load_flow_gamma_reference(
                        Path(flow_reference_path), background
                    )
                    gamma_np = compute_flow_gamma_field_chw(
                        background,
                        flow_reference,
                        gamma_min=getattr(self.config, 'flow_gamma_min', 0.75),
                        gamma_max=getattr(self.config, 'flow_gamma_max', 1.3333333333),
                    )
                flow_gamma_np = gamma_np
                if getattr(self.config, 'flow_gamma_observation_only', False):
                    gamma_field = np.ones_like(gamma_np)[np.newaxis, ...]
                else:
                    gamma_field = gamma_np[np.newaxis, ...]
                logger.info(
                    '[posterior_sample] flow gamma field computed: shape=%s '
                    'mean=%.3f std=%.3f min=%.3f max=%.3f feature=%s source=%s',
                    gamma_np.shape, float(gamma_np.mean()), float(gamma_np.std()),
                    float(gamma_np.min()), float(gamma_np.max()),
                    flow_reference.attrs.get('feature_name', flow_reference.attrs.get('feature', 'normalized_500hPa_wind_speed')),
                    flow_reference_path,
                )
            elif getattr(self.config, 'gamma_chw', False):
                gamma_variance_path = getattr(self.config, 'gamma_b_variance_path', None)
                gamma_reference_path = getattr(self.config, 'gamma_reference_file', None)
                gamma_variance = None
                gamma_reference = None
                if gamma_reference_path:
                    gamma_reference = load_gamma_channel_reference(
                        Path(gamma_reference_path),
                        getattr(self.config, 'gamma_reference_var', 'S0_innovation'),
                        background,
                    )
                elif gamma_variance_path:
                    gamma_variance = load_background_variance(
                        Path(gamma_variance_path),
                        getattr(self.config, 'gamma_b_variance_var', 'background_error_mse_normalized'),
                        background,
                    )
                else:
                    raise ValueError(
                        'CHW gamma requires gamma_reference_file or gamma_b_variance_path'
                    )
                gamma_np = compute_gamma_field_chw(
                    radiosondes, background, radiosondes_mask, gamma_variance,
                    reference_variance=gamma_reference,
                    R_norm=self.config.gamma_R_norm,
                    L_pixels=self.config.gamma_L_pixels,
                    gamma_min=self.config.gamma_min,
                    gamma_max=self.config.gamma_max,
                    gamma_reference=getattr(self.config, 'gamma_reference', 1.0),
                    deadband_low=getattr(self.config, 'gamma_deadband_low', 0.7),
                    deadband_high=getattr(self.config, 'gamma_deadband_high', 1.3),
                    min_n=self.config.gamma_min_n,
                )
                gamma_field = gamma_np[np.newaxis, ...]  # (1, C, H, W)
                logger.info(
                    '[posterior_sample] CHW gamma field computed: shape=%s '
                    'mean=%.3f std=%.3f min=%.3f max=%.3f deadband=[%.2f,%.2f] source=%s',
                    gamma_np.shape, float(gamma_np.mean()), float(gamma_np.std()),
                    float(gamma_np.min()), float(gamma_np.max()),
                    getattr(self.config, 'gamma_deadband_low', 0.7),
                    getattr(self.config, 'gamma_deadband_high', 1.3),
                    gamma_reference_path or gamma_variance_path,
                )
            else:
                gamma_np = compute_gamma_field(
                    radiosondes, background, radiosondes_mask,
                    R_norm=self.config.gamma_R_norm,
                    L_pixels=self.config.gamma_L_pixels,
                    gamma_min=self.config.gamma_min,
                    gamma_max=self.config.gamma_max,
                    min_n=self.config.gamma_min_n,
                )
                gamma_field = gamma_np[np.newaxis, np.newaxis, ...]  # (1, 1, H, W)
                logger.info(f"[posterior_sample] gamma field computed: mean={gamma_np.mean():.3f}, "
                            f"std={gamma_np.std():.3f}, min={gamma_np.min():.3f}, max={gamma_np.max():.3f}")
            bg_weight = cond_bg[4] if len(cond_bg) > 4 else None
            cond_bg = (cond_bg[0], cond_bg[1], cond_bg[2], gamma_field, bg_weight)
            if (
                flow_gamma_np is not None
                and (
                    getattr(self.config, 'flow_gamma_dual_observation', False)
                    or getattr(self.config, 'flow_gamma_observation_only', False)
                )
            ):
                obs_gamma = 1.0 / np.maximum(flow_gamma_np, 1.0e-6)
                obs_gamma_field = obs_gamma[np.newaxis, ...]
                cond_obs = (
                    cond_obs[0], cond_obs[1], cond_obs[2], obs_gamma_field,
                    *cond_obs[3:],
                )
                logger.info(
                    '[posterior_sample] dual flow gamma observation field: '
                    'mean=%.3f std=%.3f min=%.3f max=%.3f',
                    float(obs_gamma.mean()), float(obs_gamma.std()),
                    float(obs_gamma.min()), float(obs_gamma.max()),
                )
        
        conditions = []
        if cond_bg is not None:
            conditions.append(cond_bg)
        if cond_obs is not None:
            conditions.append(cond_obs)
        
        if len(conditions) == 0:
            raise ValueError(
                "Both background and observation guidance are zero. "
                "At least one must be > 0."
            )

        
        atmlist = []
        for i in range(ens_num):
            logger.info(f"[posterior_sample] ensemble {i+1}/{ens_num} start sampling")
            if start_from_noisy_forecast:
                background_start = xr.where(np.isfinite(background), background, 0)
                x_start, _ = self.noisify(self.tots(background_start), self.tots(t))
            else:
                x_start = self.gen_noise()
            input_dict = {
                'x': x_start,
                'cond': self.extra_channel(init + step)
            }
            
            if method == 'two-stage-SDE':
                if background is not None:
                    result_dict = self.SDE_Euler_DPS_two_stage(
                        self.model, input_dict, t, dt,
                        conditions[0], conditions[1], t_switch
                    )
                    logger.info(f"[posterior_sample] t_switch={t_switch}, method={method}")
                    logger.info(f"[posterior_sample] Stage 1 (t > t_switch): guidance_background={self.config.guidance_background}")
                    logger.info(f"[posterior_sample] Stage 2 (t <= t_switch): guidance_radiosonde={self.config.guidance_radiosonde_BO}")
                else:
                    result_dict = self.SDE_Euler_DPS(
                        self.model, input_dict, t, dt,
                        y=radiosondes,
                        y_mask=radiosondes_mask,
                        guidance=guidance,
                        gamma=gamma_field,
                    )
            elif method == 'forecast-noisy-obs-sde':
                result_dict = self.SDE_Euler_DPS(
                    self.model, input_dict, t, dt,
                    y=radiosondes,
                    y_mask=radiosondes_mask,
                    guidance=guidance,
                    gamma=gamma_field,
                )
                logger.info(
                    f"[posterior_sample] method={method}, start=noisify(forecast, t={float(t):.3f}), "
                    f"guidance_radiosonde={guidance}"
                )
            elif method == 'forecast-noisy-obs-ode':
                result_dict = self.ODE_DPM2M_DPS(
                    self.model, input_dict, t, dt,
                    y=radiosondes,
                    y_mask=radiosondes_mask,
                    guidance=guidance,
                    gamma=gamma_field,
                )
                logger.info(
                    f"[posterior_sample] method={method}, start=noisify(forecast, t={float(t):.3f}), "
                    f"guidance_radiosonde={guidance}"
                )
            elif method == 'two-stage-ODE':
                if background is not None:
                    result_dict = self.ODE_DPM1_DPS_two_stage(
                        self.model, input_dict, t, dt,
                        conditions[0], conditions[1], t_switch
                    )
                    logger.info(f"[posterior_sample] t_switch={t_switch}, method={method}")
                    logger.info(f"[posterior_sample] Stage 1 (t > t_switch): guidance_background={self.config.guidance_background}")
                    logger.info(f"[posterior_sample] Stage 2 (t <= t_switch): guidance_radiosonde={self.config.guidance_radiosonde_BO}")
                else:
                    result_dict = self.ODE_DPM2M_DPS(
                        self.model, input_dict, t, dt,
                        y=radiosondes,
                        y_mask=radiosondes_mask,
                        guidance=guidance,
                        gamma=gamma_field,
                    )
            elif method == 'multi-condition-sde':
                norm_conditions = []
                if cond_bg is not None:
                    norm_conditions.append(cond_bg)
                if cond_obs is not None:
                    norm_conditions.append(cond_obs)
                result_dict = self.SDE_Euler_DPS_multi(
                    self.model, input_dict, t, dt,
                    norm_conditions
                )
            elif method == 'multi-condition-ode':
                norm_conditions = []
                if cond_bg is not None:
                    norm_conditions.append(cond_bg)
                if cond_obs is not None:
                    norm_conditions.append(cond_obs)
                result_dict = self.ODE_DPM1_DPS_multi(
                    self.model, input_dict, t, dt,
                    norm_conditions
                )
            elif method == 'multi-condition-dpm++2m':
                norm_conditions = []
                if cond_bg is not None:
                    norm_conditions.append(cond_bg)
                if cond_obs is not None:
                    norm_conditions.append(cond_obs)
                result_dict = self.ODE_DPM2M_DPS_multi(
                    self.model, input_dict, t, dt,
                    norm_conditions, n2=n2
                )
            elif method == 'multi-condition-dpm++2s':
                # DPM-Solver++ 2S (singlestep midpoint) — no history dependence,
                # may be more stable than 2M for multi-condition guidance.
                norm_conditions = []
                if cond_bg is not None:
                    norm_conditions.append(cond_bg)
                if cond_obs is not None:
                    norm_conditions.append(cond_obs)
                result_dict = self.ODE_DPM2S_DPS_multi(
                    self.model, input_dict, t, dt,
                    norm_conditions
                )
            elif method == 'multi-condition-Euler-dpm++2s':
                # Hybrid: SDE Euler multi for t > t_switch, ODE DPM++2S multi for t <= t_switch.
                norm_conditions = []
                if cond_bg is not None:
                    norm_conditions.append(cond_bg)
                if cond_obs is not None:
                    norm_conditions.append(cond_obs)
                result_dict = self.SDE_Euler_ODE_DPM2S_multi(
                    self.model, input_dict, t, dt,
                    norm_conditions, t_switch=t_switch,
                    n1=n1, n2=n2
                )
                logger.info(f"[posterior_sample] t_switch={t_switch}, method={method}")
                logger.info(f"[posterior_sample] Stage 1 (t > t_switch): SDE-Euler-DPS-multi")
                logger.info(f"[posterior_sample] Stage 2 (t <= t_switch): ODE-DPM2S-DPS-multi")
            elif method == 'multi-condition-Euler-dpm++2s-free':
                # Hybrid: SDE Euler multi for t > t_switch, ODE DPM++2S free for t <= t_switch.
                norm_conditions = []
                if cond_bg is not None:
                    norm_conditions.append(cond_bg)
                if cond_obs is not None:
                    norm_conditions.append(cond_obs)
                result_dict = self.SDE_Euler_ODE_DPM2S_free(
                    self.model, input_dict, t, dt,
                    norm_conditions, t_switch=t_switch,
                    n1=n1, n2=n2
                )
                logger.info(f"[posterior_sample] t_switch={t_switch}, method={method}")
                logger.info(f"[posterior_sample] Stage 1 (t > t_switch): SDE-Euler-DPS-multi")
                logger.info(f"[posterior_sample] Stage 2 (t <= t_switch): ODE-DPM2S-free")
            elif method == 'multi-condition-Euler-dpm++2m':
                from .experiment_runtime.sampler_configuration import resolve_stage_counts
                n1, n2 = resolve_stage_counts(n1, n2)
                # Hybrid: SDE Euler multi for t > t_switch, ODE DPM++2M DPS multi for t <= t_switch.
                norm_conditions = []
                if cond_bg is not None:
                    norm_conditions.append(cond_bg)
                if cond_obs is not None:
                    norm_conditions.append(cond_obs)
                result_dict = self.SDE_Euler_ODE_DPM2M_multi(
                    self.model, input_dict, t, dt,
                    norm_conditions, t_switch=t_switch, n1=n1, n2=n2,
                    e=process_noise,
                )
                logger.info(f"[posterior_sample] t_switch={t_switch}, method={method}")
                logger.info(f"[posterior_sample] Stage 1 (t > t_switch): SDE-Euler-DPS-multi")
                logger.info(f"[posterior_sample] Stage 2 (t <= t_switch): ODE-DPM2M-DPS-multi")
            elif method == 'multi-condition-Euler-dpm++2m-tfg':
                # Hybrid TFG: Euler observation-guided stage followed by DPM++2M.
                norm_conditions = []
                if cond_bg is not None:
                    norm_conditions.append(cond_bg)
                if cond_obs is not None:
                    norm_conditions.append(cond_obs)
                result_dict = self.SDE_Euler_ODE_DPM2M_TFG_multi(
                    self.model, input_dict, t, dt,
                    norm_conditions, t_switch=t_switch, n1=n1, n2=n2,
                    rho=float(getattr(self.config, 'tfg_rho', 1.0)),
                    mu=float(getattr(self.config, 'tfg_mu', 0.0)),
                    sigma=float(getattr(self.config, 'tfg_sigma', 0.0)),
                    iter_steps=int(getattr(self.config, 'tfg_iter_steps', 1)),
                    mc_samples=int(getattr(self.config, 'tfg_mc_samples', 1)),
                    mc_seed=getattr(self.config, 'tfg_mc_seed', None),
                    grad_clip=getattr(self.config, 'tfg_grad_clip', None),
                    rho_schedule=getattr(self.config, 'tfg_rho_schedule', None),
                    mu_schedule=getattr(self.config, 'tfg_mu_schedule', None),
                    sigma_schedule=getattr(self.config, 'tfg_sigma_schedule', None),
                )
                logger.info(f"[posterior_sample] t_switch={t_switch}, method={method}")
                logger.info(f"[posterior_sample] Stage 1 (t > t_switch): TFG Euler multi")
                logger.info(f"[posterior_sample] Stage 2 (t <= t_switch): ODE-DPM2M-TFG-multi")
            elif method == 'multi-condition-Euler-dpm++2m-free':
                # Hybrid: SDE Euler multi for t > t_switch, ODE DPM++2M free for t <= t_switch.
                norm_conditions = []
                if cond_bg is not None:
                    norm_conditions.append(cond_bg)
                if cond_obs is not None:
                    norm_conditions.append(cond_obs)
                result_dict = self.SDE_Euler_ODE_DPM2M_free(
                    self.model, input_dict, t, dt,
                    norm_conditions, t_switch=t_switch, n1=n1, n2=n2
                )
                logger.info(f"[posterior_sample] t_switch={t_switch}, method={method}")
                logger.info(f"[posterior_sample] Stage 1 (t > t_switch): SDE-Euler-DPS-multi")
                logger.info(f"[posterior_sample] Stage 2 (t <= t_switch): ODE-DPM2M-free")
            elif method == 'repaint-sde':
                if background is None or radiosondes is None:
                    raise ValueError("repaint methods require both background and observation guidance > 0")
                result_dict = self.SDE_Euler_DPS_repaint(
                    self.model, input_dict, t, dt,
                    y=radiosondes,
                    y_mask=radiosondes_mask,
                    guidance=guidance,
                    gamma=gamma_field,
                    x_bg=background,
                    bg_mask=background_mask,
                    repaint_stop_t=repaint_stop_t,
                )
                logger.info(f"[posterior_sample] method={method}, repaint_stop_t={repaint_stop_t}")
            elif method == 'repaint-ode':
                if background is None or radiosondes is None:
                    raise ValueError("repaint methods require both background and observation guidance > 0")
                result_dict = self.ODE_DPM1_DPS_repaint(
                    self.model, input_dict, t, dt,
                    y=radiosondes,
                    y_mask=radiosondes_mask,
                    guidance=guidance,
                    gamma=gamma_field,
                    x_bg=background,
                    bg_mask=background_mask,
                    repaint_stop_t=repaint_stop_t,
                )
                logger.info(f"[posterior_sample] method={method}, repaint_stop_t={repaint_stop_t}")
            
            with record_stage(Path(self.workdir)/"runtime_timing.jsonl", "posterior_device_to_host"):
                result_da = self.arr2da2(result_dict['x'].cpu().numpy())
            atmlist.append(result_da)
            
            if torch.cuda.is_available():
                with record_stage(Path(self.workdir)/"runtime_timing.jsonl", "posterior_allocator_release"):
                    torch.cuda.empty_cache()
        
        # 集合平均
        with record_stage(Path(self.workdir)/"runtime_timing.jsonl", "posterior_member_reduction"):
            da = xr.concat(atmlist, dim='B').mean(dim='B', keepdims=True)
        
        # SDEdit 细化：对集合平均结果加噪后去噪，进一步提升平滑度
        if self.sdedit_n > 0:
            x0_dict = {
                'x': da.values,
                'cond': self.extra_channel(init + step)
            }
            sdedit_result = self.SDEdit(self.model, x0_dict, n=self.sdedit_n, t_sweat=self.sdedit_t, dt=self.sdedit_dt)
            sdedit_da = self.arr2da2(sdedit_result['x'].cpu().numpy())
            da = sdedit_da
        
        with record_stage(Path(self.workdir)/"runtime_timing.jsonl", "posterior_format_conversion"):
            era5 = self.da2toera5(da, init + step)
        with record_stage(Path(self.workdir)/"runtime_timing.jsonl", "posterior_output_io",
                          valid_time=str(init + step), output_path=str(era5_path)):
            era5.to_netcdf(era5_path)
        return da
    

    # 便捷方法，保持向后兼容
    def posterior_sample_global_mask(self, init: pd.Timestamp, step: pd.Timedelta, **kwargs):
        """使用全局随机掩码的后验采样"""
        return self.posterior_sample(init, step, mask_type='global', **kwargs)
    
    def posterior_sample_land_sea_mask(self, init: pd.Timestamp, step: pd.Timedelta, **kwargs):
        """使用海陆分离掩码的后验采样"""
        return self.posterior_sample(init, step, mask_type='land_sea', **kwargs)
    
    def posterior_sample_real_mask(self, init: pd.Timestamp, step: pd.Timedelta, **kwargs):
        """使用真实探空站点掩码的后验采样"""
        return self.posterior_sample(init, step, mask_type='real', **kwargs)
    
    def posterior_sample_uniform_mask(self, init: pd.Timestamp, step: pd.Timedelta, 
                                      stride: int = 8, **kwargs):
        """使用均匀网格掩码的后验采样"""
        return self.posterior_sample(init, step, mask_type='uniform', stride=stride, **kwargs)
    
    def forecast(self, init, step):
        """
        运行预报并保存。默认使用 GMCore；config.forecast_method='ml' 时使用
        1h residual ML forecast model 并写出 h2-compatible nc。
    # ───────────────────────────────────────────────────────────────────────

        Args:
            init: 初始时间
            step: run_hours
            bkg_file: str, optional, 自定义背景场文件路径。如果提供，将直接使用该文件作为初始场
            workdir: 工作目录，默认为self.workdir
        """
        workdir = self.workdir
        h2_path = time2path(init, 'h2', workdir, self.config.pathmode)
        
        if not self.restart and h2_path.exists():
            logger.info(f'[forecast] {init} SKIPPED (h2 exists)')
            return

        forecast_method = getattr(self.config, 'forecast_method', 'gmcore')
        if forecast_method in ('ml', 'ml_1h', 'sid_forecast'):
            return self._ml_forecast(pd.Timestamp(init), self._forecast_step_to_timedelta(step), h2_path)
        
        # 删除已存在的h2文件
        run_command(f"rm -f {h2_path}", cwd=workdir)
        
        # 确定背景场文件和case名称
        bkg_file = time2name(init, 'era5', self.config.pathmode)
        case_name = time2name(init, 'case', self.config.pathmode)
        
        run_gmcore2(workdir, bkg_file, case_name, step)
