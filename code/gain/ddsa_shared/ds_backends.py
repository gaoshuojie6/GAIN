"""
Data-source I/O backends.

This module isolates data-layout file-path conventions and read-cut logic
so that the shared data loader remains independent of local file layouts.
"""

import os
import pandas as pd
import xarray as xr


# ═══════════════════════════════════════════════════════════════════════════════
# ERA5
# ═══════════════════════════════════════════════════════════════════════════════

def _era5_time2path_year_partitioned(ERA5dir, t):
    year  = str(t.year).zfill(4)
    month = str(t.month).zfill(2)
    day   = str(t.day).zfill(2)
    hour  = str(t.hour).zfill(2)
    if t.year < 2024:
        path = os.path.join(ERA5dir, year, f"ERA5_{year}_{month}_{day}_{hour}.nc")
    else:
        path = os.path.join(ERA5dir, year, f"{year}{month}{day}.nc")
    return path if os.path.exists(path) else None


def _era5_time2path_daily_candidates(ERA5dir, t):
    year  = str(t.year).zfill(4)
    month = str(t.month).zfill(2)
    day   = str(t.day).zfill(2)
    hour  = str(t.hour).zfill(2)
    stem = f"{year}{month}{day}"
    candidates = (
        os.path.join(ERA5dir, year, f"{stem}{hour}.nc"),
        os.path.join(ERA5dir, year, f"{stem}.nc"),
        os.path.join(ERA5dir, f"{stem}.nc"),
    )
    return next((path for path in candidates if os.path.exists(path)), None)


def _era5_readcut_year_partitioned(ERA5dir, ERA5_var, ERA5_plev, ERA5_lat, ERA5_lon,
                        split_lon_fn, ERA5_nan_placeholder, t):
    from ddsa_shared.gsj_logger import logger
    path = _era5_time2path_year_partitioned(ERA5dir, t)
    if path is None:
        return ERA5_nan_placeholder
    try:
        if t.year < 2024:
            ds = xr.open_dataset(path, engine='netcdf4')
            lon_list = split_lon_fn(ERA5_lon)
            da_list = []
            for lon in lon_list:
                da = (ds[ERA5_var]
                      .sel(plev=ERA5_plev, lon=lon, lat=ERA5_lat, method='nearest')
                      .squeeze('time').to_array().rename({'variable': 'var'}))
                da_list.append(da)
            return xr.concat(da_list, dim='lon')
        else:
            ds0 = xr.open_dataset(path)
            f = (ds0.sel(time=pd.Timestamp(t))
                 .rename({'var131': 'u', 'var132': 'v', 'var130': 't',
                          'var133': 'q', 'var129': 'z'})[ERA5_var]
                 .to_array().rename({'variable': 'var'}))
            return (f.transpose(..., 'var', 'plev', 'lat', 'lon')
                     .sel(plev=ERA5_plev, lon=ERA5_lon,
                          lat=ERA5_lat, method='nearest'))
    except Exception as e:
        logger.warning(f'ERA5_readcut error for {t}: {e}')
        return ERA5_nan_placeholder


def _era5_readcut_daily_candidates(ERA5dir, ERA5_var, ERA5_plev, ERA5_lat, ERA5_lon,
                         split_lon_fn, ERA5_nan_placeholder, t):
    from ddsa_shared.gsj_logger import logger
    path = _era5_time2path_daily_candidates(ERA5dir, t)
    if path is None:
        return ERA5_nan_placeholder
    try:
        ds0 = xr.open_dataset(path)
        rename_map = {
            source: target for source, target in
            {'var131': 'u', 'var132': 'v', 'var130': 't',
             'var133': 'q', 'var129': 'z'}.items()
            if source in ds0.variables
        }
        if 'time' in ds0.dims:
            ds0 = ds0.sel(time=pd.Timestamp(t))
        lon_list = split_lon_fn(ERA5_lon)
        da_list = []
        for lon in lon_list:
            da = (ds0.rename(rename_map)[ERA5_var]
                  .to_array().rename({'variable': 'var'})
                  .sel(plev=ERA5_plev, lon=lon, lat=ERA5_lat, method='nearest'))
            da_list.append(da)
        return xr.concat(da_list, dim='lon')
    except Exception as e:
        logger.warning(f'ERA5_readcut error for {t}: {e}')
        return ERA5_nan_placeholder


# ═══════════════════════════════════════════════════════════════════════════════
# ERA5s
# ═══════════════════════════════════════════════════════════════════════════════

def _era5s_build_path_cache_year_partitioned(ERA5sdir, ERA5s_var, ERA5s_time):
    path_cache = {}
    for t in ERA5s_time:
        year  = str(t.year).zfill(4)
        month = str(t.month).zfill(2)
        day   = str(t.day).zfill(2)
        hour  = str(t.hour).zfill(2)
        for var in ERA5s_var:
            if t.year < 2024:
                if var == 'sp':
                    p = os.path.join(ERA5sdir, year,
                                     f"ERA5_sp_{year}_{month}_{day}_{hour}.grib")
                elif var in ['msl', 'u10', 'v10', 't2m']:
                    p = os.path.join(ERA5sdir, year,
                                     f"ERA5_surface_{year}_{month}_{day}_{hour}.nc")
                else:
                    continue
            else:
                p = os.path.join(ERA5sdir, year, f"{year}{month}{day}.nc")
            path_cache[(t, var)] = p if os.path.exists(p) else None
    return path_cache


def _era5s_build_path_cache_daily_candidates(ERA5sdir, ERA5s_var, ERA5s_time):
    path_cache = {}
    for t in ERA5s_time:
        path = _era5_time2path_daily_candidates(ERA5sdir, t)
        for var in ERA5s_var:
            path_cache[(t, var)] = path
    return path_cache


def _era5s_readcut_year_partitioned(path_cache, ERA5s_var, ERA5s_lat, ERA5s_lon,
                         ERA5s_nan_placeholder, t):
    from ddsa_shared.gsj_logger import logger
    if t.year < 2024:
        da_list = []
        for v in ERA5s_var:
            path = path_cache.get((t, v))
            if path is None:
                return ERA5s_nan_placeholder
            if v == 'sp':
                try:
                    da = xr.open_dataset(path, engine='cfgrib')[v]
                    da = (da.sel(longitude=ERA5s_lon, latitude=ERA5s_lat, method='nearest')
                           .squeeze(drop=True).reset_coords(drop=True).expand_dims(var=[v]))
                    da = da.rename({'longitude': 'lon', 'latitude': 'lat'})
                    da_list.append(da)
                except Exception as e:
                    logger.warning(f'ERA5s_readcut error for {t}, {v}: {e}')
                    return ERA5s_nan_placeholder
            elif v in ['msl', 'u10', 'v10', 't2m']:
                try:
                    ds = xr.open_dataset(path)
                    da = (ds[v].squeeze(drop=True).reset_coords(drop=True)
                           .expand_dims(var=[v])
                           .sel(latitude=ERA5s_lat, longitude=ERA5s_lon, method='nearest'))
                    da = da.rename({'latitude': 'lat', 'longitude': 'lon'})
                    da_list.append(da)
                except Exception as e:
                    logger.warning(f'ERA5s_readcut error for {t}, {v}: {e}')
                    return ERA5s_nan_placeholder
        return xr.concat(da_list, dim='var')
    else:
        path = path_cache.get((t, ERA5s_var[0]))
        if path is None:
            return ERA5s_nan_placeholder
        try:
            ds0 = xr.open_dataset(path)
            rename_map = {'var134': 'sp', 'var151': 'msl',
                          'var165': 'u10', 'var166': 'v10', 'var167': 't2m'}
            f = (ds0.sel(time=pd.Timestamp(t))
                 .rename(rename_map)[ERA5s_var]
                 .to_array().rename({'variable': 'var'}))
            return (f.transpose(..., 'var', 'lat', 'lon')
                     .sel(lat=ERA5s_lat, lon=ERA5s_lon, method='nearest'))
        except Exception as e:
            logger.warning(f'ERA5s_readcut error for {t}: {e}')
            return ERA5s_nan_placeholder


def _era5s_readcut_daily_candidates(path_cache, ERA5s_var, ERA5s_lat, ERA5s_lon,
                          ERA5s_nan_placeholder, t):
    from ddsa_shared.gsj_logger import logger
    path = path_cache.get((t, ERA5s_var[0]))
    if path is None:
        return ERA5s_nan_placeholder
    try:
        ds0 = xr.open_dataset(path)
        rename_map = {
            source: target for source, target in
            {'var134': 'sp', 'var151': 'msl',
             'var165': 'u10', 'var166': 'v10', 'var167': 't2m'}.items()
            if source in ds0.variables
        }
        if 'time' in ds0.dims:
            ds0 = ds0.sel(time=pd.Timestamp(t))
        f = (ds0.rename(rename_map)[ERA5s_var]
             .to_array().rename({'variable': 'var'})
             .transpose(..., 'var', 'lat', 'lon')
             .sel(lat=ERA5s_lat, lon=ERA5s_lon, method='nearest'))
        return f
    except Exception as e:
        logger.warning(f'ERA5s_readcut error for {t}: {e}')
        return ERA5s_nan_placeholder


# ═══════════════════════════════════════════════════════════════════════════════
# Registry
# ═══════════════════════════════════════════════════════════════════════════════

ERA5_BACKENDS = {
    'daily_candidates': {'time2path': _era5_time2path_daily_candidates, 'readcut': _era5_readcut_daily_candidates},
    'year_partitioned': {'time2path': _era5_time2path_year_partitioned, 'readcut': _era5_readcut_year_partitioned},
}

ERA5S_BACKENDS = {
    'daily_candidates': {'build_path_cache': _era5s_build_path_cache_daily_candidates, 'readcut': _era5s_readcut_daily_candidates},
    'year_partitioned': {'build_path_cache': _era5s_build_path_cache_year_partitioned, 'readcut': _era5s_readcut_year_partitioned},
}
