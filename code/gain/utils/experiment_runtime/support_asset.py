"""Hash-bound fixed terrain support; stream each ERA5 day once, never a month stack."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import xarray as xr

from .verification import resolve_era5_daily_path

SCHEMA = "ddda-fixed-minimum-surface-pressure-v1"


def _window(init_time, window_hours):
    if isinstance(window_hours, bool) or not isinstance(window_hours, (int, np.integer)) or window_hours < 0:
        raise ValueError("support window must be a nonnegative integer")
    start = pd.Timestamp(init_time)
    if pd.isna(start) or start.tz is not None or start != start.floor("h"):
        raise ValueError("support start must be an exact naive UTC hour")
    return start, int(window_hours)


def _scan(era5_root, init_time, window_hours, lat, lon):
    """Retain at most one day of surface pressure plus the running 2-D minimum."""
    start, hours = _window(init_time, window_hours)
    times = pd.date_range(start, periods=hours + 1, freq="h")
    minimum = None
    sources = []
    for day in times.normalize().unique():
        selected = times[times.normalize() == day]
        path = resolve_era5_daily_path(era5_root, selected[0])
        before = path.stat()
        with xr.open_dataset(path) as dataset:
            if "var134" not in dataset:
                raise ValueError(f"ERA5 surface pressure var134 is missing: {path}")
            try:
                field = dataset.var134.sel(time=selected.values).sel(lat=lat, lon=lon, method="nearest")
            except (KeyError, ValueError) as exc:
                raise ValueError(f"ERA5 surface pressure time/grid is missing: {path}") from exc
            if set(field.dims) != {"time", "lat", "lon"}:
                raise ValueError(f"ERA5 surface pressure has unexpected dimensions: {path}")
            field = field.transpose("time", "lat", "lon").load()
        values = np.asarray(field.values, dtype=np.float64)
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError(f"ERA5 surface pressure is not finite and positive: {path}")
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"ERA5 source changed during support construction: {path}")
        daily = np.min(values, axis=0)
        minimum = daily if minimum is None else np.minimum(minimum, daily)
        sources.append(dict(path=str(path.resolve()), size_bytes=after.st_size,
                            mtime_ns=after.st_mtime_ns, time_start=str(selected[0]),
                            time_end=str(selected[-1]), time_count=len(selected)))
    field = xr.DataArray(minimum, dims=("lat", "lon"),
                         coords=dict(lat=np.asarray(lat), lon=np.asarray(lon)),
                         name="minimum_surface_pressure", attrs=dict(units="Pa"))
    provenance = dict(schema=SCHEMA, support_init=start.isoformat(), support_window_hours=hours,
                      support_time_count=hours + 1, sources=sources)
    return field, provenance


def minimum_surface_pressure(era5_root, init_time, window_hours, lat, lon):
    """Canonical direct-read fallback with the historical (field, paths) interface."""
    field, provenance = _scan(era5_root, init_time, window_hours, lat, lon)
    return field, [Path(source["path"]) for source in provenance["sources"]]
