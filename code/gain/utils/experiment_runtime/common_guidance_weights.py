"""Shared normalized Flow weights for the background and observation DPS terms."""

import hashlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import brentq
from scipy.spatial import cKDTree

from .guidance_policy import COMMON_FLOW_AMPLITUDE
from .observability_weights import EARTH_KM, SCALE_KM, NearestMasks


def observation_packet_sha256(observations, mask):
    """Bind the observed values and their support in canonical channel order."""
    mask = np.asarray(mask, dtype=bool)
    observations = np.asarray(observations)
    if observations.shape != mask.shape:
        raise ValueError("observation packet and mask shapes differ")
    digest = hashlib.sha256(np.packbits(mask).tobytes())
    digest.update(np.asarray(observations[mask], dtype="<f4").tobytes())
    return digest.hexdigest()


def _mean_one_weight(log_score):
    """Apply 1 + a (q-c)/(q+c), solving c on the actual loss support."""
    low, high = float(log_score.min()), float(log_score.max())
    if low == high:
        return np.ones(log_score.shape, dtype=np.float32)

    def departure(center):
        return np.tanh(0.5 * (log_score - center))

    center = brentq(lambda center: departure(center).mean(), low, high, xtol=5e-14)
    weight = (1.0 + COMMON_FLOW_AMPLITUDE * departure(center)).astype(np.float32)
    # Keep the endpoint strictly positive for exceptionally large precision ratios.
    return np.maximum(weight, np.finfo(np.float32).tiny)


def _innovation_neighborhood(xyz):
    """Precompute the leave-one-out taper for stations sharing a support."""
    k = min(8, len(xyz))
    distances, indices = cKDTree(xyz).query(xyz, k=list(range(1, k + 1)), workers=1)
    weights = np.exp(-np.square(distances * (EARTH_KM / SCALE_KM)))
    weights[distances < 1e-9] = 0.0
    return indices, weights


def common_flow_weights(members, observations, observed, nominal_r, active, latitude, longitude,
                        *, workers=1, frozen_geometry=None):
    """Return background/obs loss weights, raw variance, support and per-channel audit.

    Members have shape (M, C, lat, lon), with both targets and nominal R in
    FFFPP model coordinates. C comprises pressure channels only. The masks
    are common across members. Observations and R outside the network are unused.
    """
    if type(workers) is not int or workers < 1:
        raise ValueError('Flow weight workers must be a positive integer')
    members = np.asarray(members)
    shape = members.shape[1:]
    if members.ndim != 4 or len(members) < 2 or shape[1:] != (len(latitude), len(longitude)):
        raise ValueError("expected at least two members on the weight grid")
    y, observed, nominal_r, active = (
        np.broadcast_to(value, shape) for value in (observations, observed, nominal_r, active)
    )
    valid = active.astype(bool) & np.isfinite(members).all(axis=0)
    valid &= (np.abs(latitude) < 90)[None, :, None]
    variance = np.full(shape, np.nan, dtype=np.float64)
    background = np.ones(shape, dtype=np.float32)
    observation = np.ones_like(background)
    xyz = NearestMasks(latitude, longitude).grid
    geometry = {}
    audit = [None] * len(valid)
    coefficient = (len(members) - 1) / len(members)

    def channel(index):
        keep = valid[index]
        sites = keep & observed[index].astype(bool) & np.isfinite(y[index])
        if not keep.any():
            audit[index] = {"loss_grid_mean": 1.0, "observation_weight_mean": 1.0,
                            "weighted_active_points": 0, "weighted_observations": 0}
            return
        field = members[:, index]
        variance[index][keep] = field[:, keep].var(axis=0, dtype=np.float64, ddof=1)
        if not np.isfinite(variance[index][keep]).all():
            raise ValueError("nonfinite Flow variance on the common background support")

        # Separably smooth on the model grid, excluding terrain and missing values.
        options = dict(sigma=2.0, mode=("nearest", "wrap"))
        mass = gaussian_filter(keep.astype(np.float64), **options)
        numerator = gaussian_filter(np.where(keep, variance[index], 0.0), **options)
        spread = np.divide(numerator, mass, out=np.zeros_like(mass), where=mass > 0)
        on_grid = spread[keep]
        positive = on_grid[on_grid > 0]
        if positive.size:
            floor = max(float(positive.min()) * 1e-12, np.finfo(np.float64).tiny)
            background[index][keep] = _mean_one_weight(-np.log(np.maximum(on_grid, floor)))

        if sites.any():
            r = nominal_r[index][sites]
            if not np.all(np.isfinite(r) & (r > 0)):
                raise ValueError("common Flow requires positive finite nominal R at observations")
            innovation = y[index][sites] - field[:, sites].mean(axis=0, dtype=np.float64)
            excess_variance = innovation**2 - r
            spread_mean = float(on_grid.mean())
            scale = max(float(excess_variance.mean()), float(np.median(r))) + coefficient * spread_mean
            texture = (np.clip(spread[sites] / max(spread_mean, 1e-18), 0.2, 5.0)
                       if spread_mean > 0 else np.ones_like(r))
            proxy = scale * (0.25 + 0.75 * texture)
            excess = np.clip(excess_variance / proxy - 1.0, -1.0, 2.0)
            excess -= excess.mean()

            key = np.packbits(sites).tobytes()
            if key not in geometry:
                # The archive records tie resolution by active station set. For
                # a new network, compute its neighborhood with the original rule.
                saved = None if frozen_geometry is None else frozen_geometry.get(key)
                geometry.setdefault(key, saved if saved is not None else _innovation_neighborhood(xyz[sites.ravel()]))
            indices, taper = geometry[key]
            proxy *= 1.0 + 0.25 * (taper * excess[indices]).sum(axis=-1) / (1.0 + taper.sum(axis=-1))
            observation[index][sites] = _mean_one_weight(0.5 * (np.log(proxy) - np.log(r)))

        audit[index] = {
            "loss_grid_mean": float(background[index][keep].mean(dtype=np.float64)),
            "observation_weight_mean": float(observation[index][sites].mean(dtype=np.float64)) if sites.any() else 1.0,
            "weighted_active_points": int(keep.sum()), "weighted_observations": int(sites.sum()),
        }

    if workers == 1 or len(valid) < 2:
        for index in range(len(valid)):
            channel(index)
    else:
        # Each channel writes its own slice and keeps the original reduction order.
        with ThreadPoolExecutor(max_workers=min(workers, len(valid))) as executor:
            list(executor.map(channel, range(len(valid))))
    return background, observation, variance, valid, audit
