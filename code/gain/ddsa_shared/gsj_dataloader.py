'''
gsj_dataset — speed-optimized version.

Optimizations applied (all public interfaces preserved):
  1. glob.glob → deterministic os.path.join + os.path.exists  (ERA5, ERA5s)
     Hima/MSG/GOES filenames have a wildcard minute component, so they still
     use glob but cache the result in a per-instance dict on first call.
  2. ERA5 / ERA5s normalize: mean/std slices pre-computed in __init__
     (avoids repeated .sel() inside every training step).
  3. condition_class: all time-independent channels pre-concatenated in
     __init__; extra_channel() only computes SZA at runtime.
  4. __getitem__: bounded retry (max 10) instead of while True.
  5. Hima_getitem: return .values so caller always gets ndarray (not DataArray).
  6. FastIndexArray: pre-built coord→int dict replaces xarray .sel(B=t).
     Pure xarray backend — avoids shape-mismatch issues when the cache was
     built with different lat/lon ranges.

MemoryCacheMixin usage (available on all combined datasets):

  # 1. Pure in-memory, no disk persistence (good for one-off experiments)
  ds = dataset_ERA5_GOES_cache(
      time=pd.date_range('2021-01-01', '2021-01-31', freq='H'),
      var=['u', 'v', 't'], plev=[50000, 85000],
      channel=[f'GOES{i}' for i in [8, 9, 13]],
  )
  ds.enable_memory_cache(cache_dir=None)   # builds once, lives until process exits

  # 2. Auto mode — load if exists, otherwise build & save (recommended default)
  ds.enable_memory_cache('/tmp/era5_goes_jan2021', mode='auto')
  #   First run:  reads all source files → saves x.npy / cond.npy / time.npy + meta.json
  #   Later runs: loads npy files directly, skips file I/O entirely

  # 3. Force rebuild (e.g. after changing norm mode, vars, or lat/lon range)
  ds.enable_memory_cache('/tmp/era5_goes_jan2021', mode='build')

  # 4. Load-only (for CI / multi-process training where workers must not build)
  ds.enable_memory_cache('/tmp/era5_goes_jan2021', mode='load')

  # 5. Memory-mapped (good when dataset exceeds RAM but fits on SSD)
  ds.enable_memory_cache('/tmp/era5_goes_jan2021', mode='auto', loading='mmap')

  Parameters
  ----------
  cache_dir : str or Path or None
      Directory for {x,cond,time}.npy and meta.json. None = pure RAM.
  mode : {'auto', 'build', 'load'}
      auto  — load existing cache or build & save if missing.
      build — always rebuild from source (use after config changes).
      load  — fail fast if cache missing.
  loading : {'ram', 'mmap'}
      ram  — np.load() into memory (fastest access).
      mmap — np.load(..., mmap_mode='r') via OS page cache.
  memory_dtype : np.dtype  (default np.float16)
      Storage dtype. float16 halves memory; values are cast back to float32
      on every __getitem__ slice, so training precision is unchanged.
  verify_meta : bool  (default True)
      Compares meta.json fingerprint (C_want, lat/lon shape, mode strings,
      memory_dtype, etc.) against current dataset config. Mismatch raises
      ValueError with a message to rebuild using mode='build'.

  Once enabled, __getitem__(index) returns slices directly from pre-loaded
  arrays and skips the NaN-retry loop. getitem(time) falls back to source
  reading if the requested timestamp is outside the cached range.
'''

import xarray as xr
import numpy as np
import pandas as pd
import glob, os, torch, warnings, math, cftime, logging
from datetime import datetime, timedelta, timezone
from tqdm import tqdm
from multiprocessing import Pool
from numba import njit
from functools import lru_cache
from pathlib import Path
from ddsa_shared.config import c as pc
from typing import Literal, Callable, Tuple, Union, Optional
from ddsa_shared.gsj_logger import logger
from .gsj_save import load_pickle
from .ds_backends import ERA5_BACKENDS, ERA5S_BACKENDS

warnings.filterwarnings("ignore")

''' verification namelist '''
time_default = pd.date_range(start='201601010000', end='202312302300', freq='H')
plev_default_ERA5 = [
    100000, 97500, 95000, 92500, 90000, 87500, 85000, 82500, 80000, 77500,
    75000, 70000, 65000, 60000, 55000, 50000, 45000, 40000, 35000, 30000,
    25000, 22500, 20000, 17500, 15000, 12500, 10000, 7000, 5000, 3000,
    2000, 1000, 700, 500, 300, 200, 100
]

plev_pangu = [100000., 92500., 85000., 70000., 60000., 50000., 40000.,
              30000., 25000., 20000., 15000., 10000., 5000.]

sep = 1
Hima_lat = np.arange(-59, 60.1, sep)
Hima_lon = np.arange(81, 200.1, sep)

GOES_lat = np.arange(-59, 60.1, sep)
GOES_lon_temp = np.arange(-135, -15.1, sep)
GOES_lon = np.where(GOES_lon_temp < 0, GOES_lon_temp + 360, GOES_lon_temp)

MSG_lat  = np.arange(-59, 60.1, sep)
MSG_lon_temp = np.arange(-59, 60.1, sep)
MSG_lon  = np.where(MSG_lon_temp < 0, MSG_lon_temp + 360, MSG_lon_temp)

Sat_lat = np.union1d(np.union1d(Hima_lat, GOES_lat), MSG_lat)
Sat_lon = np.union1d(np.union1d(Hima_lon, GOES_lon), MSG_lon)


# =============================================================================
# Solar calculations  (unchanged)
# =============================================================================

@njit
def calculate_julian_day_corr(year, month, day, hour_frac):
    if month <= 2:
        y = year - 1
        m = month + 12
    else:
        y = year
        m = month
    A = y // 100
    if (year, month, day) >= (1582, 10, 15):
        B = 2 - A + (A // 4)
    else:
        B = 0
    jd0 = math.floor(365.25 * (y + 4716)) \
        + math.floor(30.6001 * (m + 1)) \
        + day + B - 1524.5
    jd = jd0 + hour_frac / 24.0
    return jd


@njit
def solar_elevation_numba(lat, lon, year, month, day, hour_frac):
    jd = calculate_julian_day_corr(year, month, day, hour_frac)
    T = (jd - 2451545.0) / 36525.0
    L0 = math.radians((280.46646 + 36000.76983 * T + 0.0003032 * T**2) % 360)
    M  = math.radians((357.52911 + 35999.05029 * T - 0.0001537 * T**2) % 360)
    C  = math.radians((1.914602 - 0.004817 * T - 0.000014 * T**2) * math.sin(M)
                    + (0.019993 - 0.000101 * T) * math.sin(2 * M)
                    + 0.000289 * math.sin(3 * M))
    true_lon = L0 + C
    epsilon  = math.radians(23.4392911111
                           - 0.0130041667 * T
                           - 0.00000163889 * T**2
                           + 0.00000050361 * T**3)
    alpha    = math.atan2(math.cos(epsilon) * math.sin(true_lon), math.cos(true_lon))
    delta    = math.asin(math.sin(epsilon) * math.sin(true_lon))
    theta0   = math.radians((280.46061837
                            + 360.98564736629 * (jd - 2451545.0)
                            + 0.000387933 * T**2
                            - T**3 / 38710000.0) % 360)
    H        = theta0 + math.radians(lon) - alpha
    lat_rad  = math.radians(lat)
    elevation = math.asin(math.sin(lat_rad) * math.sin(delta)
                        + math.cos(lat_rad) * math.cos(delta) * math.cos(H))
    return math.degrees(elevation)


def solar_elevation(lons, lats, time):
    if lons.ndim == 1 and lats.ndim == 1:
        lons, lats = np.meshgrid(lons, lats)
    elif lons.ndim == 2 and lats.ndim == 2:
        pass
    else:
        raise ValueError("lons and lats must be either both 1D or both 2D")
    lons = np.where(lons > 180, lons - 360, lons)
    if isinstance(time, xr.DataArray):
        time = time.values
    if isinstance(time, (list, tuple, np.ndarray, pd.DatetimeIndex)):
        if len(time) == 0:
            raise ValueError("Time array is empty")
        time = time[0]
    if isinstance(time, np.datetime64):
        time = pd.to_datetime(time).to_pydatetime()
    if hasattr(time, 'to_pydatetime'):
        time = time.to_pydatetime()
    if time.tzinfo is None:
        time = time.replace(tzinfo=timezone.utc)
    year, month, day = time.year, time.month, time.day
    hour_frac = time.hour + time.minute / 60 + time.second / 3600
    result = np.empty_like(lons)
    for i in range(lons.shape[0]):
        for j in range(lons.shape[1]):
            result[i, j] = solar_elevation_numba(lats[i, j], lons[i, j],
                                                 year, month, day, hour_frac)
    return result


def solar_altitude_grid_torch(lats_deg, lons_deg, when_utc: datetime,
                              device=None, dtype=torch.float32):
    if when_utc.tzinfo is None:
        when_utc = when_utc.replace(tzinfo=timezone.utc)
    else:
        when_utc = when_utc.astimezone(timezone.utc)
    if not torch.is_tensor(lats_deg):
        lats_deg = torch.tensor(lats_deg, device=device, dtype=dtype)
    else:
        lats_deg = lats_deg.to(device=device, dtype=dtype)
    if not torch.is_tensor(lons_deg):
        lons_deg = torch.tensor(lons_deg, device=device, dtype=dtype)
    else:
        lons_deg = lons_deg.to(device=device, dtype=dtype)
    device = lats_deg.device
    pi = torch.pi
    def deg2rad(x): return x * pi / 180.0
    def rad2deg(x): return x * 180.0 / pi
    ts  = when_utc.timestamp()
    JD  = ts / 86400.0 + 2440587.5
    T   = (JD - 2451545.0) / 36525.0
    Tt  = torch.tensor(T,  device=device, dtype=dtype)
    JDt = torch.tensor(JD, device=device, dtype=dtype)
    L0  = (280.46646 + Tt * (36000.76983 + Tt * 0.0003032)) % 360.0
    M   = 357.52911 + Tt * (35999.05029 - 0.0001537 * Tt)
    e   = 0.016708634 - Tt * (0.000042037 + 0.0000001267 * Tt)
    Mrad = deg2rad(M)
    C   = (1.914602 - Tt * (0.004817 + 0.000014 * Tt)) * torch.sin(Mrad) \
        + (0.019993 - 0.000101 * Tt) * torch.sin(2 * Mrad) \
        + 0.000289 * torch.sin(3 * Mrad)
    true_long   = L0 + C
    omega       = 125.04 - 1934.136 * Tt
    lambda_sun  = true_long - 0.00569 - 0.00478 * torch.sin(deg2rad(omega))
    eps0 = 23.0 + (26.0 + (21.448 - Tt * (46.815 + Tt * (0.00059 - Tt * 0.001813))) / 60.0) / 60.0
    eps  = eps0 + 0.00256 * torch.cos(deg2rad(omega))
    decl = rad2deg(torch.asin(torch.sin(deg2rad(eps)) * torch.sin(deg2rad(lambda_sun))))
    y    = torch.tan(deg2rad(eps) / 2.0) ** 2
    L0rad = deg2rad(L0)
    Etime = 4.0 * rad2deg(
        y * torch.sin(2 * L0rad) - 2 * e * torch.sin(Mrad)
        + 4 * e * y * torch.sin(Mrad) * torch.cos(2 * L0rad)
        - 0.5 * y * y * torch.sin(4 * L0rad)
        - 1.25 * e * e * torch.sin(2 * Mrad))
    minutes_utc = when_utc.hour * 60.0 + when_utc.minute + when_utc.second / 60.0
    minutes_utc = torch.tensor(minutes_utc, device=device, dtype=dtype)
    Lon, Lat = torch.meshgrid(lons_deg, lats_deg, indexing="xy")
    TST = torch.remainder(minutes_utc + Etime + 4.0 * Lon, 1440.0)
    HA  = TST / 4.0 - 180.0
    HA  = torch.where(HA < -180.0, HA + 360.0, HA)
    lat_rad  = deg2rad(Lat)
    decl_rad = deg2rad(decl)
    ha_rad   = deg2rad(HA)
    alt_rad  = torch.asin(
        torch.sin(lat_rad) * torch.sin(decl_rad)
        + torch.cos(lat_rad) * torch.cos(decl_rad) * torch.cos(ha_rad))
    return alt_rad


# # ---------------------------------------------------------------------------
# #  solar_elevation_grid  ——  带 clamp 修正的新版太阳高度角计算（备用）
# #  如需启用，把下面的注释去掉，并把调用处的 solar_altitude_grid_torch
# #  替换为 solar_elevation_grid 即可。
# # ---------------------------------------------------------------------------
# def solar_elevation_grid(lats_deg, lons_deg, when_utc: datetime,
#                               device=None, dtype=torch.float32):
#     """
#     lats_deg: 1D (nlat) 或 list/np
#     lons_deg: 1D (nlon) 或 list/np
#     when_utc: datetime（建议 tz-aware UTC；naive 则按 UTC 处理）
#     return: alt_rad Tensor, shape [nlat, nlon], 弧度
#     """
#
#     # ---- force UTC ----
#     if when_utc.tzinfo is None:
#         when_utc = when_utc.replace(tzinfo=timezone.utc)
#     else:
#         when_utc = when_utc.astimezone(timezone.utc)
#
#     # ---- to torch ----
#     if not torch.is_tensor(lats_deg):
#         lats_deg = torch.tensor(lats_deg, device=device, dtype=dtype)
#     else:
#         lats_deg = lats_deg.to(device=device, dtype=dtype)
#
#     if not torch.is_tensor(lons_deg):
#         lons_deg = torch.tensor(lons_deg, device=device, dtype=dtype)
#     else:
#         lons_deg = lons_deg.to(device=device, dtype=dtype)
#
#     device = lats_deg.device
#     pi = torch.pi
#
#     def deg2rad(x): return x * pi / 180.0
#     def rad2deg(x): return x * 180.0 / pi
#
#     # ---- Julian Day scalars ----
#     ts = when_utc.timestamp()  # float seconds (UTC)
#     JD = ts / 86400.0 + 2440587.5
#     T = (JD - 2451545.0) / 36525.0
#
#     # 把标量变成 torch scalar（放在同 device 上）
#     Tt = torch.tensor(T, device=device, dtype=dtype)
#     JDt = torch.tensor(JD, device=device, dtype=dtype)
#
#     # ---- Sun coordinates (NOAA) ----
#     L0 = (280.46646 + Tt*(36000.76983 + Tt*0.0003032)) % 360.0
#     M  = 357.52911 + Tt*(35999.05029 - 0.0001537*Tt)
#     e  = 0.016708634 - Tt*(0.000042037 + 0.0000001267*Tt)
#
#     Mrad = deg2rad(M)
#     C = (1.914602 - Tt*(0.004817 + 0.000014*Tt))*torch.sin(Mrad) \
#         + (0.019993 - 0.000101*Tt)*torch.sin(2*Mrad) \
#         + 0.000289*torch.sin(3*Mrad)
#
#     true_long = L0 + C
#     omega = 125.04 - 1934.136*Tt
#     lambda_sun = true_long - 0.00569 - 0.00478*torch.sin(deg2rad(omega))
#
#     eps0 = 23.0 + (26.0 + (21.448 - Tt*(46.815 + Tt*(0.00059 - Tt*0.001813)))/60.0)/60.0
#     eps  = eps0 + 0.00256*torch.cos(deg2rad(omega))
#
#     # clamp 防止 asin 输入超出 [-1,1]
#     decl_sin = torch.clamp(torch.sin(deg2rad(eps)) * torch.sin(deg2rad(lambda_sun)), -1.0, 1.0)
#     decl = rad2deg(torch.asin(decl_sin))
#
#     # ---- Equation of time (minutes) ----
#     y = torch.tan(deg2rad(eps)/2.0) ** 2
#     L0rad = deg2rad(L0)
#     Etime = 4.0 * rad2deg(
#         y*torch.sin(2*L0rad)
#         - 2*e*torch.sin(Mrad)
#         + 4*e*y*torch.sin(Mrad)*torch.cos(2*L0rad)
#         - 0.5*y*y*torch.sin(4*L0rad)
#         - 1.25*e*e*torch.sin(2*Mrad)
#     )  # minutes
#
#     # ---- True Solar Time for each grid point ----
#     minutes_utc = when_utc.hour*60.0 + when_utc.minute + when_utc.second/60.0
#     minutes_utc = torch.tensor(minutes_utc, device=device, dtype=dtype)
#
#     Lon, Lat = torch.meshgrid(lons_deg, lats_deg, indexing="xy")  # Lon/Lat: [nlat, nlon]
#     # 注意：上面 indexing="xy" 时输出 shape 是 [nlat, nlon]（Lon 按列变化）
#
#     TST = torch.remainder(minutes_utc + Etime + 4.0*Lon, 1440.0)  # minutes
#     HA = TST/4.0 - 180.0
#     HA = torch.where(HA < -180.0, HA + 360.0, HA)
#
#     # ---- Altitude ----
#     lat_rad  = deg2rad(Lat)
#     decl_rad = deg2rad(decl)
#     ha_rad   = deg2rad(HA)
#
#     sin_alt = (
#         torch.sin(lat_rad) * torch.sin(decl_rad)
#         + torch.cos(lat_rad) * torch.cos(decl_rad) * torch.cos(ha_rad)
#     )
#     sin_alt = torch.clamp(sin_alt, -1.0, 1.0)  # 防止浮点误差导致 asin NaN
#     alt_rad = torch.asin(sin_alt)
#
#     return alt_rad


# =============================================================================
# base_dataset  (unchanged)
# =============================================================================

class base_dataset:
    def __init__(self):
        pass

    def timelist(self, timerange, dt_timedelta=timedelta(hours=1)):
        current = timerange[0]
        times = []
        while current <= timerange[-1]:
            times.append(current)
            current += dt_timedelta
        return times

    def tonp(self, x):
        if isinstance(x, np.ndarray):
            return x
        elif isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
        elif isinstance(x, xr.DataArray):
            return x.values
        else:
            raise TypeError(f'Unknown type {type(x)}')

    def split_lon(self, arr):
        if len(arr) == 0:
            return []
        sequences = []
        current_seq = [arr[0]]
        for i in range(1, len(arr)):
            if arr[i] == arr[i - 1] + 1:
                current_seq.append(arr[i])
            else:
                sequences.append(current_seq)
                current_seq = [arr[i]]
        if current_seq:
            sequences.append(current_seq)
        return sequences

    @staticmethod
    def collate(batch_list):
        """Collate list of samples into a batch dict (similar to PyTorch DataLoader).
        
        Args:
            batch_list: List of dicts, each dict contains 'x', 'cond', 'time', etc.
        
        Returns:
            dict: Batched dict with arrays stacked on axis 0.
                  - numpy arrays: stacked with np.stack
                  - torch tensors: stacked with torch.stack
                  - other types: kept as list
        
        Example:
            >>> samples = [dataset[i] for i in range(10)]
            >>> batch = dataset.collate(samples)
            >>> batch['x'].shape  # (10, C, H, W)
        """
        import warnings
        
        if len(batch_list) == 0:
            return {}
        
        result = {}
        keys = batch_list[0].keys()
        
        for key in keys:
            values = [sample[key] for sample in batch_list]
            
            # Skip None values
            if all(v is None for v in values):
                result[key] = None
                continue
            
            # Stack numpy arrays
            if isinstance(values[0], np.ndarray):
                # Check if shape is (1, C, H, W) and squeeze the first dim
                if values[0].ndim == 4 and values[0].shape[0] == 1:
                    warnings.warn(f"collate: '{key}' has shape {values[0].shape}, squeezing first dimension")
                    values = [v.squeeze(0) for v in values]
                result[key] = np.stack(values, axis=0)
            # Stack torch tensors
            elif isinstance(values[0], torch.Tensor):
                # Check if shape is (1, C, H, W) and squeeze the first dim
                if values[0].ndim == 4 and values[0].shape[0] == 1:
                    warnings.warn(f"collate: '{key}' has shape {tuple(values[0].shape)}, squeezing first dimension")
                    values = [v.squeeze(0) for v in values]
                result[key] = torch.stack(values, axis=0)
            # Keep other types as list
            else:
                result[key] = values
        
        return result



# =============================================================================
# MemoryCacheMixin  —  optional RAM / disk memory cache for combined datasets
# =============================================================================

def _cache_worker(args):
    """Module-level helper for parallel cache building (pickle-friendly)."""
    instance, t = args
    return instance._source_getitem(t)


class MemoryCacheMixin:
    """
    Mixin that adds ``enable_memory_cache(...)`` to any combined dataset.

    When enabled, ``__getitem__(index)`` and ``getitem(time)`` are served
    directly from pre-loaded NumPy arrays (with on-the-fly float16→float32).
    """

    def enable_memory_cache(
        self,
        cache_dir: Optional[Union[str, Path]] = None,
        mode: Literal['auto', 'build', 'load'] = 'auto',
        loading: Literal['ram', 'mmap'] = 'ram',
        memory_dtype=np.float16,
        parallel: bool = False,
        verify_meta: bool = True,
    ):
        """
        Parameters
        ----------
        cache_dir : str or Path or None
            Directory to store ``{x,cond,time}.npy`` and ``meta.json``.
            ``None`` means pure in-memory (no persistence).
        mode : {'auto', 'build', 'load'}
            *auto* — load if exists, otherwise build & save.
            *build* — force rebuild.
            *load*  — load only, raise if missing.
        loading : {'ram', 'mmap'}
            *ram*  — ``np.load()`` into RAM.
            *mmap* — ``np.load(..., mmap_mode='r')``.
        memory_dtype : np.dtype
            Dtype used for the cached arrays.  Default ``np.float16``.
        parallel : bool
            Use multiprocessing to build the cache.  Linux fork-safe;
            set True when building from source files for the first time.
        verify_meta : bool
            If True, compare ``meta.json`` fingerprint with current config.
        """
        self.memory_dtype = memory_dtype
        self._cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._mem_enabled = False
        self._parallel = parallel

        # Pure RAM mode — always build, never touch disk
        if self._cache_dir is None:
            self._build_cache()
            self._mem_enabled = True
            logger.info("Memory cache enabled (pure RAM, no disk persistence).")
            return

        meta_path = self._cache_dir / 'meta.json'
        files_exist = (
            (self._cache_dir / 'x.npy').exists() and
            (self._cache_dir / 'cond.npy').exists() and
            (self._cache_dir / 'time.npy').exists() and
            meta_path.exists()
        )

        if mode == 'load':
            if not files_exist:
                raise FileNotFoundError(f"Cache files not found in {self._cache_dir}")
            self._load_cache(loading, verify_meta)
            self._mem_enabled = True
            logger.info(f"Memory cache loaded from {self._cache_dir}")
        elif mode == 'build':
            self._build_cache()
            self._save_cache()
            self._mem_enabled = True
            logger.info(f"Memory cache built and saved to {self._cache_dir}")
        elif mode == 'auto':
            if files_exist:
                self._load_cache(loading, verify_meta)
                self._mem_enabled = True
                logger.info(f"Memory cache loaded from {self._cache_dir}")
            else:
                self._build_cache()
                self._save_cache()
                self._mem_enabled = True
                logger.info(f"Memory cache built and saved to {self._cache_dir}")
        else:
            raise ValueError(f"Unknown mode: {mode}")

    # ------------------------------------------------------------------
    # Meta helpers
    # ------------------------------------------------------------------
    def _make_meta(self):
        import json
        meta = {
            'n': len(self.time),
            'time_start': str(self.time[0]),
            'time_end': str(self.time[-1]),
            'C_want': self.C_want,
            'lat_start': float(self.lat[0]) if len(self.lat) else None,
            'lat_end': float(self.lat[-1]) if len(self.lat) else None,
            'lat_len': len(self.lat),
            'lon_start': float(self.lon[0]) if len(self.lon) else None,
            'lon_end': float(self.lon[-1]) if len(self.lon) else None,
            'lon_len': len(self.lon),
            'memory_dtype': str(self.memory_dtype),
        }
        for attr in ['ERA5_mode', 'ERA5s_mode', 'Hima_mode', 'MSG_mode', 'GOES_mode']:
            if hasattr(self, attr):
                meta[attr] = getattr(self, attr)
        return meta

    def _verify_meta(self, meta):
        current = self._make_meta()
        keys = ['n', 'C_want', 'lat_len', 'lon_len', 'memory_dtype']
        for k in keys:
            if meta.get(k) != current.get(k):
                raise ValueError(
                    f"Cache metadata mismatch for '{k}': cache={meta.get(k)}, "
                    f"current={current.get(k)}. Please rebuild with mode='build'."
                )
        for attr in ['ERA5_mode', 'ERA5s_mode', 'Hima_mode', 'MSG_mode', 'GOES_mode']:
            if attr in meta and hasattr(self, attr):
                if meta[attr] != getattr(self, attr):
                    raise ValueError(
                        f"Cache metadata mismatch for '{attr}': cache={meta[attr]}, "
                        f"current={getattr(self, attr)}. Please rebuild with mode='build'."
                    )

    # ------------------------------------------------------------------
    # Save / Load
    # ------------------------------------------------------------------
    def _save_cache(self):
        if self._cache_dir is None:
            return
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        import json
        with open(self._cache_dir / 'meta.json', 'w') as f:
            json.dump(self._make_meta(), f, indent=2, default=str)
        # x/cond 已由 open_memmap 写成标准 .npy，只需 flush
        for name in ['_mem_x', '_mem_cond']:
            arr = getattr(self, name, None)
            if hasattr(arr, 'flush'):
                arr.flush()
        np.save(self._cache_dir / 'time.npy', self._mem_time)
        logger.info(f"Saved memory cache to {self._cache_dir}/{{x,cond,time}}.npy")

    def _load_cache(self, loading='ram', verify_meta=True):
        import json
        meta_path = self._cache_dir / 'meta.json'
        with open(meta_path, 'r') as f:
            meta = json.load(f)
        if verify_meta:
            self._verify_meta(meta)
        kw = {'mmap_mode': 'r'} if loading == 'mmap' else {}
        self._mem_x    = np.load(self._cache_dir / 'x.npy', **kw)
        self._mem_cond = np.load(self._cache_dir / 'cond.npy', **kw)
        self._mem_time = np.load(self._cache_dir / 'time.npy', **kw)

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------
    def _build_cache(self):
        n = len(self.time)
        sample0 = self._source_getitem(self.time[0])
        C, H, W = sample0['x'].shape
        Cc, _, _ = sample0['cond'].shape

        use_disk = self._cache_dir is not None
        if use_disk:
            from numpy.lib.format import open_memmap
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            mem_x_path    = self._cache_dir / 'x.npy'
            mem_cond_path = self._cache_dir / 'cond.npy'
            self._mem_x    = open_memmap(str(mem_x_path), dtype=self.memory_dtype,
                                         mode='w+', shape=(n, C, H, W))
            self._mem_cond = open_memmap(str(mem_cond_path), dtype=self.memory_dtype,
                                         mode='w+', shape=(n, Cc, H, W))
        else:
            self._mem_x    = np.empty((n, C, H, W),  dtype=self.memory_dtype)
            self._mem_cond = np.empty((n, Cc, H, W), dtype=self.memory_dtype)
        self._mem_time = np.empty(n, dtype=np.int64)

        if self._parallel:
            # Use DataLoader's multiprocessing with all available CPUs.
            import torch
            from torch.utils.data import DataLoader, Dataset as _TorchDataset

            class _CacheBuildDataset(_TorchDataset):
                def __init__(inner_self, ds):
                    inner_self.ds = ds
                def __len__(inner_self):
                    return len(inner_self.ds.time)
                def __getitem__(inner_self, idx):
                    # bypass NaN-retry; read the exact time at this index
                    t = inner_self.ds.time[idx]
                    return inner_self.ds._source_getitem(t)

            loader = DataLoader(
                _CacheBuildDataset(self),
                batch_size=1, shuffle=False,
                num_workers=max(1, os.cpu_count() // 3), pin_memory=False,
                collate_fn=lambda batch: batch[0],   # bypass tensor collate
            )
            for i, s in enumerate(tqdm(loader, total=n, desc='Building memory cache (DataLoader)')):
                self._mem_x[i]    = s['x'].astype(self.memory_dtype)
                self._mem_cond[i] = s['cond'].astype(self.memory_dtype)
                self._mem_time[i] = s['time']
        else:
            for i, t in enumerate(tqdm(self.time, desc='Building memory cache')):
                s = self._source_getitem(t)
                self._mem_x[i]    = s['x'].astype(self.memory_dtype)
                self._mem_cond[i] = s['cond'].astype(self.memory_dtype)
                self._mem_time[i] = s['time']

        if use_disk:
            self._mem_x.flush()
            self._mem_cond.flush()
            # 重新以只读方式打开标准 .npy 文件，释放写锁
            self._mem_x    = np.load(str(mem_x_path), mmap_mode='r')
            self._mem_cond = np.load(str(mem_cond_path), mmap_mode='r')

    # ------------------------------------------------------------------
    # Intercepted interfaces
    # ------------------------------------------------------------------
    def getitem(self, time, read_source=False):
        """Fallback to ``_source_getitem`` when cache is disabled or time is missing."""
        if getattr(self, '_mem_enabled', False):
            key = int(pd.Timestamp(time).timestamp())
            idx = int(np.searchsorted(self._mem_time, key))
            if idx < len(self._mem_time) and self._mem_time[idx] == key:
                return {
                    'x':    self._mem_x[idx].astype(np.float32),
                    'cond': self._mem_cond[idx].astype(np.float32),
                    'time': int(self._mem_time[idx]),
                }
        return self._source_getitem(time, read_source)

    def __getitem__(self, index):
        if getattr(self, '_mem_enabled', False) and isinstance(index, int):
            return {
                'x':    self._mem_x[index].astype(np.float32),
                'cond': self._mem_cond[index].astype(np.float32),
                'time': int(self._mem_time[index]),
            }
        return self._source_getitem_index(index)


def _parse_mode_tokens(mode_str):
    token_map = {'f': 'field', 'l': 'lat', 'p': 'point', 'a': 'anomaly'}
    tokens = []
    i = 0
    while i < len(mode_str):
        if mode_str.startswith('log', i):
            tokens.append('log')
            i += 3
        elif mode_str[i] in token_map:
            tokens.append(token_map[mode_str[i]])
            i += 1
        else:
            raise ValueError(
                f"Invalid mode string '{mode_str}' at position {i}: "
                f"unknown token starting with '{mode_str[i]}'. "
                f"Supported: 'f'(field), 'l'(lat), 'p'(point), 'a'(anomaly), 'log'(log)."
            )
    return tokens


def _in_dataloader_worker() -> bool:
    """Return True if the current process is a PyTorch DataLoader worker."""
    try:
        import torch.utils.data as td
        return td.get_worker_info() is not None
    except Exception:
        return False


# =============================================================================
# ERA5_dataset  —  ★ OPT: deterministic path + pre-sliced mean/std
# =============================================================================

def _load_normalization_statistic(path, selection=None):
    """Load only selected immutable model-grid values and close the file."""
    with xr.open_dataarray(path) as source:
        result = source if selection is None else selection(source)
        return result.load()


class ERA5_dataset(base_dataset):
    def __init__(self, ERA5_var=['u', 'v', 'q', 't', 'z'], ERA5_time=time_default,
                 ERA5_plev=plev_default_ERA5, ERA5_lat=np.arange(-89, 90.1),
                 ERA5_lon=np.arange(0, 360),
                 ERA5_mode: str = 'fffpp', statics_grid_only: bool = False):
        # ---- mode validation ----
        self.ERA5_var  = ERA5_var
        self.ERA5_time = ERA5_time
        if max(ERA5_plev) < 1100:
            logger.warning('[ERA5 dataset] Convert plev unit from hPa to Pa')
            self.ERA5_plev = [p * 100 for p in ERA5_plev]
        else:
            self.ERA5_plev = ERA5_plev
        self.ERA5_lat  = ERA5_lat
        self.ERA5_lon  = np.where(ERA5_lon < 0, ERA5_lon + 360, ERA5_lon)
        self.ERA5dir   = pc.ERA5dir
        self.ERA5_nan_placeholder = xr.DataArray(
            np.full((len(self.ERA5_var), len(self.ERA5_plev),
                     len(self.ERA5_lat), len(self.ERA5_lon)), np.nan, dtype=np.float32),
            coords={'var': self.ERA5_var, 'plev': self.ERA5_plev,
                    'lat': self.ERA5_lat,  'lon':  self.ERA5_lon},
            dims=['var', 'plev', 'lat', 'lon'])
        self.all_lat  = np.arange(90, -89.25, -1)
        self.all_lon  = np.arange(0, 359.01, 1)
        self.all_plev = [100000, 97500, 95000, 92500, 90000, 87500, 85000, 82500, 80000, 77500,
                         75000, 70000, 65000, 60000, 55000, 50000, 45000, 40000, 35000, 30000,
                         25000, 22500, 20000, 17500, 15000, 12500, 10000, 7000, 5000, 3000,
                         2000, 1000, 700, 500, 300, 200, 100]
        self.all_var  = ['u', 'v', 't', 'q', 'z']
        self.ERA5_mode = ERA5_mode

        # parse tokens
        self._ERA5_mode_tokens = _parse_mode_tokens(self.ERA5_mode)
        if len(self._ERA5_mode_tokens) != len(self.ERA5_var):
            raise ValueError(
                f"Mode string '{self.ERA5_mode}' parsed into {len(self._ERA5_mode_tokens)} tokens, "
                f"but ERA5_var has {len(self.ERA5_var)} variables. They must match. "
                f"Examples: 'ffpfp' for 5 vars, 'fflogfp' for 5 vars with one 'log'."
            )

        valid_tokens = {'field', 'lat', 'point', 'anomaly', 'log'}
        for i, tok in enumerate(self._ERA5_mode_tokens):
            if tok not in valid_tokens:
                raise ValueError(
                    f"Invalid token '{tok}' at position {i} in mode '{self.ERA5_mode}'. "
                    f"Supported: f(field), l(lat), p(point), a(anomaly), log."
                )

        self._log_eps = 1e-10

        # load required single-mode mean/std (log does not need mean/std)
        required_modes = sorted(set(self._ERA5_mode_tokens) - {'log'})
        self._ERA5_mean_dict = {}
        self._ERA5_std_dict = {}
        self._ERA5_norm_mean_dict = {}
        self._ERA5_norm_std_dict = {}
        self._ERA5_lon_seqs = self.split_lon(self.ERA5_lon)

        # --- shared sampling: if multiple modes need calc, read once and reuse ---
        modes_to_compute = []
        for mode in required_modes:
            mp = pc.statics_dir / f'ERA5_mean_{mode}.nc'
            sp = pc.statics_dir / f'ERA5_std_{mode}.nc'
            if not os.path.exists(mp) or not os.path.exists(sp):
                modes_to_compute.append(mode)

        if statics_grid_only and modes_to_compute:
            raise FileNotFoundError('fixed normalization assets are required for inference: '+', '.join(modes_to_compute))

        shared_results = None
        if len(modes_to_compute) > 1:
            n = 2000
            # field mode needs 0.25° global grid
            if 'field' in modes_to_compute:
                self.all_lat = np.arange(90, -90.01, -0.25)
                self.all_lon = np.arange(0, 360., 0.25)
            time_samples = pd.DatetimeIndex(np.random.choice(self.ERA5_time, n, replace=True))
            logger.info(f'Pre-loading {len(time_samples)} samples for shared mean/std computation...')
            if _in_dataloader_worker():
                _raw = [self.single_ERA5_calc_mean_std(t) for t in tqdm(time_samples,
                            desc='sequential reading ERA5 samples to calc mean and std')]
            else:
                with Pool() as p:
                    _raw = list(tqdm(p.imap(self.single_ERA5_calc_mean_std, time_samples),
                                     total=len(time_samples),
                                     desc='parallel reading ERA5 samples to calc mean and std'))
            _valid = [r for r in _raw if r is not None]
            logger.info(f'Successfully loaded {_valid.__len__()}/{_raw.__len__()} samples')
            if len(_valid) == 0:
                raise RuntimeError(f'No valid data for mean/std calc! Check {self.ERA5dir}')
            shared_results = np.concatenate(_valid, axis=1)
            logger.info(f'Shared results shape={shared_results.shape}, '
                        f'mem={shared_results.nbytes/1024**3:.2f} GB')
            del _raw, _valid
            import gc; gc.collect()

        for mode in required_modes:
            self.ERA5_calc_mean_std(mode=mode, n=2000, shared_results=shared_results)
            selection = None
            if statics_grid_only:
                def selection(data):
                    return xr.concat([
                        data.sel(var=self.ERA5_var, plev=self.ERA5_plev, lat=self.ERA5_lat)
                            .sel(lon=lon, method='nearest')
                        for lon in self._ERA5_lon_seqs], dim='lon')
            mean_da = _load_normalization_statistic(pc.statics_dir / f'ERA5_mean_{mode}.nc', selection)
            std_da  = _load_normalization_statistic(pc.statics_dir / f'ERA5_std_{mode}.nc', selection)
            self._ERA5_mean_dict[mode] = mean_da
            self._ERA5_std_dict[mode]  = std_da

            mean_parts, std_parts = [], []
            for lon_seq in self._ERA5_lon_seqs:
                mean_parts.append(
                    mean_da.sel(var=self.ERA5_var).sel(plev=self.ERA5_plev)
                    .sel(lat=self.ERA5_lat).sel(lon=lon_seq, method='nearest'))
                std_parts.append(
                    std_da.sel(var=self.ERA5_var).sel(plev=self.ERA5_plev)
                    .sel(lat=self.ERA5_lat).sel(lon=lon_seq, method='nearest'))
            self._ERA5_norm_mean_dict[mode] = xr.concat(mean_parts, dim='lon')
            self._ERA5_norm_std_dict[mode]  = xr.concat(std_parts,  dim='lon')

        if shared_results is not None:
            del shared_results
            import gc; gc.collect()

        # backward-compatible aliases (single-mode)
        if len(required_modes) == 1:
            m = required_modes[0]
            self.ERA5_mean_path = pc.statics_dir / f'ERA5_mean_{m}.nc'
            self.ERA5_std_path  = pc.statics_dir / f'ERA5_std_{m}.nc'
            self.ERA5_mean      = self._ERA5_mean_dict[m]
            self.ERA5_std       = self._ERA5_std_dict[m]
            self._ERA5_norm_mean = self._ERA5_norm_mean_dict[m]
            self._ERA5_norm_std  = self._ERA5_norm_std_dict[m]
        else:
            self.ERA5_mean_path = None
            self.ERA5_std_path  = None
            self.ERA5_mean      = None
            self.ERA5_std       = None
            self._ERA5_norm_mean = None
            self._ERA5_norm_std  = None

        self.ERA5_C = [v + str(p) for v in self.ERA5_var for p in self.ERA5_plev]

        _era5_backend = ERA5_BACKENDS.get(pc.data_layout, ERA5_BACKENDS['year_partitioned'])
        self._era5_time2path_fn = _era5_backend['time2path']
        self._era5_readcut_fn   = _era5_backend['readcut']

    def single_ERA5_calc_mean_std(self, t):
        path = self.ERA5_time2path(t)
        if path is None:
            return None
        try:
            ds = xr.open_dataset(path, decode_times=False)
            rename_map = {'var131': 'u', 'var132': 'v', 'var130': 't',
                          'var133': 'q', 'var129': 'z'}
            return (ds.rename(rename_map)[self.all_var]
                    .to_array().rename({'variable': 'var'})
                    .sel(plev=self.all_plev, lat=self.all_lat,
                         lon=self.all_lon, method='nearest').values)
        except Exception as e:
            logger.warning(f'single_ERA5_calc_mean_std error for {t}: {e}')
            return None

    def ERA5_calc_mean_std(self, mode=None, n=None, shared_results=None):
        mode = mode or self.ERA5_mode
        mean_path = pc.statics_dir / f'ERA5_mean_{mode}.nc'
        std_path  = pc.statics_dir / f'ERA5_std_{mode}.nc'

        if os.path.exists(mean_path) and os.path.exists(std_path):
            logger.info(f'Loading existing mean/std for mode={mode}:\n  {mean_path}')
            return

        logger.warning(f'Mean/std files not found for mode={mode}:')
        logger.warning(f'  {mean_path}')
        logger.warning(f'  {std_path}')

        if shared_results is not None:
            results = shared_results
            logger.info(f'Using pre-loaded shared results for mode={mode}...')
        else:
            n = n or min(len(self.ERA5_time), 5000)
            logger.warning(f'Calculating mean/std from {n} random samples...')
            time_samples = pd.DatetimeIndex(np.random.choice(self.ERA5_time, n, replace=True))
            logger.info(f'Sampling {len(time_samples)} time points from {len(self.ERA5_time)} total')

            if _in_dataloader_worker():
                logger.warning('In DataLoader worker: using sequential processing to avoid semaphore leaks')
                results = [self.single_ERA5_calc_mean_std(t) for t in tqdm(time_samples,
                                    desc='sequential reading ERA5 samples to calc mean and std')]
            else:
                import torch
                from torch.utils.data import DataLoader, Dataset as _TorchDataset

                class _MeanStdDataset(_TorchDataset):
                    def __init__(inner_self, ds):
                        inner_self.ds = ds
                    def __len__(inner_self):
                        return len(time_samples)
                    def __getitem__(inner_self, idx):
                        return inner_self.ds.single_ERA5_calc_mean_std(time_samples[idx])

                loader = DataLoader(
                    _MeanStdDataset(self),
                    batch_size=1, shuffle=False,
                    num_workers=max(4, os.cpu_count() // 2),
                    pin_memory=False, collate_fn=lambda b: b[0],
                )
                results = list(tqdm(loader, total=len(time_samples),
                                    desc='parallel reading ERA5 samples to calc mean and std'))

            valid_results = [r for r in results if r is not None]
            logger.info(f'Successfully loaded {len(valid_results)}/{len(results)} samples')

            if len(valid_results) == 0:
                raise RuntimeError(f'No valid data found for mean/std calculation! '
                                   f'Check if ERA5 data files exist in {self.ERA5dir}')

            results = np.concatenate(valid_results, axis=1)
            logger.info(f'Loaded results shape={results.shape}, mem={results.nbytes/1024**3:.2f} GB')

        logger.info(f'Computing mean/std for mode={mode}...')

        if mode == 'field':
            logger.info('  Mode=field: computing spatial mean/std (721x1440)')
            self.all_lat = np.arange(90, -90.01, -0.25)
            self.all_lon = np.arange(0, 360., 0.25)
            mean = np.tile(np.mean(results, axis=(1, 3, 4))[:, :, None, None],
                           [1, 1, len(self.all_lat), len(self.all_lon)])
            std  = np.tile(np.std( results, axis=(1, 3, 4))[:, :, None, None],
                           [1, 1, len(self.all_lat), len(self.all_lon)])
        elif mode == 'lat':
            logger.info('  Mode=lat: computing zonal mean/std (lon-averaged)')
            mean = np.tile(np.mean(results, axis=(1, 4))[:, :, :, None],
                           [1, 1, 1, len(self.all_lon)])
            std  = np.tile(np.std( results, axis=(1, 4))[:, :, :, None],
                           [1, 1, 1, len(self.all_lon)])
        elif mode == 'point':
            logger.info('  Mode=point: computing point-wise mean/std')
            mean = np.mean(results, axis=(1))
            std  = np.std( results, axis=(1))
        elif mode == 'anomaly':
            logger.info('  Mode=anomaly: computing anomaly min-max scale')
            point_mean_path = pc.statics_dir / 'ERA5_mean_point.nc'
            if os.path.exists(point_mean_path):
                point_mean = xr.open_dataarray(point_mean_path).load()
                point_mean = point_mean.sel(
                    var=self.all_var, plev=self.all_plev,
                    lat=self.all_lat, lon=self.all_lon, method='nearest').values
            else:
                point_mean = np.mean(results, axis=(1))
            idx = np.random.randint(0, results.shape[1])
            sample = results[:, idx, :, :, :]
            anomaly = sample - point_mean
            scale = np.max(np.abs(anomaly), axis=(2, 3)) / 2
            scale = np.broadcast_to(scale[:, :, None, None], point_mean.shape)
            mean = point_mean
            std = scale
        elif mode == 'log':
            logger.info('  Mode=log: computing log-transformed point mean/std')
            _log_results = np.log(results + self._log_eps)
            mean = np.mean(_log_results, axis=(1))
            std  = np.std( _log_results, axis=(1))
            del _log_results
        else:
            raise ValueError(f'Unknown ERA5_mode: {mode}')

        logger.info(f'Saving mean/std to:\n  {mean_path}\n  {std_path}')
        xr.DataArray(mean, name='ERA5_mean', dims=['var', 'plev', 'lat', 'lon'],
                     coords={'var': self.all_var, 'plev': self.all_plev,
                             'lat': self.all_lat, 'lon': self.all_lon}
                     ).to_netcdf(mean_path)
        xr.DataArray(std,  name='ERA5_std',  dims=['var', 'plev', 'lat', 'lon'],
                     coords={'var': self.all_var, 'plev': self.all_plev,
                             'lat': self.all_lat, 'lon': self.all_lon}
                     ).to_netcdf(std_path)
        logger.info('Mean/std calculation complete!')

        # clean up only if we loaded results ourselves
        if shared_results is None:
            del results
            import gc; gc.collect()

    def ERA5_normalize(self, da):
        da = da.transpose(..., 'var', 'plev', 'lat', 'lon')
        parts = []
        for i, var in enumerate(self.ERA5_var):
            tok = self._ERA5_mode_tokens[i]
            var_da = da.sel(var=var)
            if tok == 'log':
                parts.append(np.log(var_da + self._log_eps))
            else:
                var_mean = self._ERA5_norm_mean_dict[tok].sel(var=var)
                var_std  = self._ERA5_norm_std_dict[tok].sel(var=var)
                parts.append((var_da - var_mean) / var_std)
        return xr.concat(parts, dim='var')

    def ERA5_denormalize(self, da):
        da = da.transpose(..., 'var', 'plev', 'lat', 'lon')
        lon_list = self.split_lon(da.lon.values)
        parts = []
        for i, var in enumerate(self.ERA5_var):
            tok = self._ERA5_mode_tokens[i]
            var_da = da.sel(var=var)
            if tok == 'log':
                parts.append(np.exp(var_da) - self._log_eps)
            else:
                mean_list, std_list = [], []
                for lon in lon_list:
                    mean_list.append(
                        self._ERA5_mean_dict[tok].sel(var=var, plev=da.plev.values,
                                                       lat=da.lat.values, lon=lon))
                    std_list.append(
                        self._ERA5_std_dict[tok].sel(var=var, plev=da.plev.values,
                                                      lat=da.lat.values, lon=lon))
                mean = xr.concat(mean_list, dim='lon')
                std  = xr.concat(std_list,  dim='lon')
                parts.append(var_da * std + mean)
        out = xr.concat(parts, dim='var')
        if 'B' in out.dims:
            out = out.transpose('B', 'var', 'plev', 'lat', 'lon')
        return out


    def ERA5_readcut(self, t=pd.Timestamp('2021-01-01 00:00:00')):
        return self._era5_readcut_fn(
            self.ERA5dir, self.ERA5_var, self.ERA5_plev,
            self.ERA5_lat, self.ERA5_lon, self.split_lon,
            self.ERA5_nan_placeholder, t
        )

    # ★ OPT: deterministic path, no glob
    def ERA5_time2path(self, t):
        return self._era5_time2path_fn(self.ERA5dir, t)

    def ERA5_getitem(self, t, read_source=False):
        """Returns: np.ndarray, shape (C, lat, lon)"""
        da1 = self.ERA5_readcut(t)
        da1 = self.ERA5_normalize(da1)
        return self.ERA5_da1_to_da2(da1).values

    def ERA5_getda2_cache(self, t, read_source=False):
        """Returns: xr.DataArray, shape (C, lat, lon)"""
        return self.ERA5_arr2da2(self.ERA5_getitem(t, read_source)).squeeze()

    def ERA5_getda2(self, t, read_source=False):
        """Returns: xr.DataArray, shape (B, C, lat, lon)"""
        return self.ERA5_arr2da2(self.ERA5_getitem(t, read_source))

    def ERA5_getdda3(self, t, read_source=False):
        """Returns: xr.DataArray, shape (B, var, plev, lat, lon)"""
        return self.ERA5_arr2dda3(self.ERA5_getitem(t, read_source))

    def ERA5_getda3(self, t, read_source=False):
        """Get single time data as da3 (normalized da3 with var and plev dimensions)
        Returns: xr.DataArray, shape (B, var, plev, lat, lon)"""
        return self.ERA5_arr2da3(self.ERA5_getitem(t, read_source))

    def ERA5_arr2da2(self, arr):
        if arr.ndim == 3:
            return xr.DataArray(arr, dims=['C', 'lat', 'lon'],
                                coords={'C': self.ERA5_C,
                                        'lat': self.ERA5_lat, 'lon': self.ERA5_lon}
                                ).expand_dims('B')
        elif arr.ndim == 4:
            return xr.DataArray(arr, dims=['B', 'C', 'lat', 'lon'],
                                coords={'B': np.arange(arr.shape[0]), 'C': self.ERA5_C,
                                        'lat': self.ERA5_lat, 'lon': self.ERA5_lon})
        else:
            raise ValueError(f'ERA5 arr shape is {arr.shape}')

    def ERA5_arr2dda3(self, arr):
        da2 = self.ERA5_arr2da2(arr)
        return self.ERA5_denormalize(self.ERA5_da2_to_da3(da2)).sel(var=['u', 'v', 't', 'q', 'z'])

    def ERA5_arr2da3(self, arr):
        """Convert numpy array to da3 (normalized da3 with var and plev dimensions)"""
        da2 = self.ERA5_arr2da2(arr)
        return self.ERA5_da2_to_da3(da2).sel(var=['u', 'v', 't', 'q', 'z'])

    def ERA5_da2_to_da3(self, da2):
        da2['C'] = pd.MultiIndex.from_product([self.ERA5_var, self.ERA5_plev],
                                               names=['var', 'plev'])
        return da2.unstack('C').sortby('plev', ascending=False).transpose(..., 'var', 'plev', 'lat', 'lon')

    def ERA5_da1_to_da2(self, da1):
        da2 = da1.stack(C=('var', 'plev'))
        return da2.transpose(..., 'C', 'lat', 'lon')

    def ERA5_get_evaluation_obs(self, n=1000):
        random_time = np.random.choice(self.ERA5_time, n, replace=False)
        with Pool() as pool:
            random_samples = list(tqdm(pool.imap(self.ERA5_readcut, random_time),
                                       desc='para reading obs_ERA5', total=len(random_time)))
        random_samples = [r for r in random_samples if r is not None]
        return xr.concat(random_samples, dim='time').rename({'time': 'B'})


# =============================================================================
# ERA5s_dataset  —  ★ OPT: deterministic path cache + pre-sliced mean/std
# =============================================================================

class ERA5s_dataset(base_dataset):
    def __init__(self, ERA5s_var=['sp'],
                 ERA5s_time=time_default,
                 ERA5s_lat=np.linspace(-89, 90, 180),
                 ERA5s_lon=np.linspace(0, 359, 360),
                 ERA5s_mode: str = 'p', statics_grid_only: bool = False):
        assert isinstance(ERA5s_var, list)
        self.ERA5s_var  = ERA5s_var
        self.ERA5s_time = ERA5s_time
        self.ERA5s_lat  = ERA5s_lat
        self.ERA5s_lon  = np.where(ERA5s_lon < 0, ERA5s_lon + 360, ERA5s_lon)
        self.ERA5sdir   = pc.ERA5sdir

        _era5s_backend = ERA5S_BACKENDS.get(pc.data_layout, ERA5S_BACKENDS['year_partitioned'])
        self._era5s_build_path_cache_fn = _era5s_backend['build_path_cache']
        self._era5s_readcut_fn          = _era5s_backend['readcut']

        self._ERA5s_build_path_cache()
        self.ERA5s_nan_placeholder = xr.DataArray(
            np.full((len(self.ERA5s_var), len(self.ERA5s_lat), len(self.ERA5s_lon)),
                    np.nan, dtype=np.float32),
            dims=['var', 'lat', 'lon'],
            coords={'var': self.ERA5s_var, 'lat': self.ERA5s_lat, 'lon': self.ERA5s_lon})
        self.all_lat  = np.arange(-90, 90.1, 1)
        self.all_lon  = np.arange(0, 360, 1)
        self.all_var  = ['sp', 'msl', 'u10', 'v10', 't2m']
        self.ERA5s_mode = ERA5s_mode

        # parse tokens
        self._ERA5s_mode_tokens = _parse_mode_tokens(self.ERA5s_mode)
        if len(self.ERA5s_var) > 0 and len(self._ERA5s_mode_tokens) != len(self.ERA5s_var):
            raise ValueError(
                f"Mode string '{self.ERA5s_mode}' parsed into {len(self._ERA5s_mode_tokens)} tokens, "
                f"but ERA5s_var has {len(self.ERA5s_var)} variables. They must match."
            )
        valid_tokens = {'field', 'lat', 'point', 'anomaly', 'log'}
        for i, tok in enumerate(self._ERA5s_mode_tokens):
            if tok not in valid_tokens:
                raise ValueError(
                    f"Invalid token '{tok}' at position {i} in mode '{self.ERA5s_mode}'."
                )

        self._log_eps = 1e-10

        # load required single-mode mean/std (log does not need mean/std)
        required_modes = sorted(set(self._ERA5s_mode_tokens) - {'log'})
        self._ERA5s_mean_dict = {}
        self._ERA5s_std_dict = {}
        self._ERA5s_norm_mean_dict = {}
        self._ERA5s_norm_std_dict = {}

        for mode in required_modes:
            if len(self.ERA5s_var) == 0:
                continue
            if statics_grid_only and any(not (pc.statics_dir / f'ERA5s_{kind}_{mode}.nc').is_file() for kind in ('mean','std')):
                raise FileNotFoundError('fixed surface normalization assets are required for inference')
            self.ERA5s_calc_mean_std(mode=mode, n=5000, parallel=True)
            selection = None
            if statics_grid_only:
                selection = lambda data: data.sel(var=self.ERA5s_var, lat=self.ERA5s_lat, lon=self.ERA5s_lon)
            mean_da = _load_normalization_statistic(pc.statics_dir / f'ERA5s_mean_{mode}.nc', selection)
            std_da  = _load_normalization_statistic(pc.statics_dir / f'ERA5s_std_{mode}.nc', selection)
            self._ERA5s_mean_dict[mode] = mean_da
            self._ERA5s_std_dict[mode]  = std_da
            self._ERA5s_norm_mean_dict[mode] = mean_da.sel(
                var=self.ERA5s_var, lat=self.ERA5s_lat, lon=self.ERA5s_lon)
            self._ERA5s_norm_std_dict[mode]  = std_da.sel(
                var=self.ERA5s_var, lat=self.ERA5s_lat, lon=self.ERA5s_lon)

        # backward-compatible aliases
        if len(self.ERA5s_var) > 0 and len(required_modes) == 1:
            m = required_modes[0]
            self.ERA5s_mean_path = pc.statics_dir / f'ERA5s_mean_{m}.nc'
            self.ERA5s_std_path  = pc.statics_dir / f'ERA5s_std_{m}.nc'
            self.ERA5s_mean      = self._ERA5s_mean_dict[m]
            self.ERA5s_std       = self._ERA5s_std_dict[m]
            self._ERA5s_norm_mean = self._ERA5s_norm_mean_dict[m]
            self._ERA5s_norm_std  = self._ERA5s_norm_std_dict[m]
        else:
            self.ERA5s_mean_path = None
            self.ERA5s_std_path  = None
            self.ERA5s_mean      = None
            self.ERA5s_std       = None
            self._ERA5s_norm_mean = None
            self._ERA5s_norm_std  = None

        self.ERA5s_C = self.ERA5s_var

    def _ERA5s_build_path_cache(self):
        self._ERA5s_path_cache = self._era5s_build_path_cache_fn(
            self.ERA5sdir, self.ERA5s_var, self.ERA5s_time
        )
        found = sum(1 for v in self._ERA5s_path_cache.values() if v is not None)
        logger.info(f"ERA5s path cache: {found}/{len(self._ERA5s_path_cache)} files found")

    def single_ERA5s_calc_mean_std(self, t):
        path = self.ERA5s_time2path(t, self.all_var[0])
        if path is None:
            return None
        try:
            ds0 = xr.open_dataset(path, decode_times=False)
            rename_map = {'var134': 'sp', 'var151': 'msl',
                          'var165': 'u10', 'var166': 'v10', 'var167': 't2m'}
            f = (ds0.rename(rename_map)[self.all_var]
                 .to_array().rename({'variable': 'var'})
                 .transpose(..., 'var', 'lat', 'lon')
                 .sel(lat=self.all_lat, lon=self.all_lon, method='nearest')
                 .squeeze('time', drop=True))
            return f.values
        except Exception as e:
            logger.warning(f'single_ERA5s_calc_mean_std error for {t}: {e}')
            return None

    def ERA5s_calc_mean_std(self, mode=None, n=None, parallel: Literal[True, False] = True):
        mode = mode or self.ERA5s_mode
        mean_path = pc.statics_dir / f'ERA5s_mean_{mode}.nc'
        std_path  = pc.statics_dir / f'ERA5s_std_{mode}.nc'

        if not os.path.exists(mean_path) or not os.path.exists(std_path):
            n = n or min(len(self.ERA5s_time), 5000)
            logger.warning(f'ERA5s mean/std files not found for mode={mode}:')
            logger.warning(f'  {mean_path}')
            logger.warning(f'  {std_path}')
            logger.warning(f'Calculating ERA5s mean/std from {n} random samples...')

            time_samples = pd.DatetimeIndex(np.random.choice(self.ERA5s_time, n, replace=True))
            logger.info(f'Sampling {len(time_samples)} time points from {len(self.ERA5s_time)} total')

            if _in_dataloader_worker():
                logger.warning('In DataLoader worker: using sequential processing to avoid semaphore leaks')
                results = [self.single_ERA5s_calc_mean_std(t) for t in tqdm(time_samples,
                                        desc='sequential reading ERA5s for mean/std')]
            elif parallel:
                logger.info('Using DataLoader parallel processing...')
                import torch
                from torch.utils.data import DataLoader, Dataset as _TorchDataset

                class _MeanStdDataset(_TorchDataset):
                    def __init__(inner_self, ds):
                        inner_self.ds = ds
                    def __len__(inner_self):
                        return len(time_samples)
                    def __getitem__(inner_self, idx):
                        return inner_self.ds.single_ERA5s_calc_mean_std(time_samples[idx])

                loader = DataLoader(
                    _MeanStdDataset(self),
                    batch_size=1, shuffle=False,
                    num_workers=max(4, os.cpu_count() // 2),
                    pin_memory=False, collate_fn=lambda b: b[0],
                )
                results = list(tqdm(loader, total=len(time_samples),
                                    desc='parallel reading ERA5s for mean/std'))
            else:
                logger.info('Using sequential processing...')
                results = [self.single_ERA5s_calc_mean_std(t) for t in tqdm(time_samples, desc='reading ERA5s for mean/std')]

            valid_results = [r for r in results if r is not None]
            logger.info(f'Successfully loaded {len(valid_results)}/{len(results)} samples')

            if len(valid_results) == 0:
                raise RuntimeError(f'No valid ERA5s data found for mean/std calculation! '
                                   f'Check if ERA5s data files exist in {self.ERA5sdir}')

            results = np.stack(valid_results)
            logger.info(f'Computing ERA5s mean/std for mode={mode}...')

            # single-mode backward compatibility: sp always point
            is_single_mode = len(set(self._ERA5s_mode_tokens)) == 1 if hasattr(self, '_ERA5s_mode_tokens') else True
            if is_single_mode and self.all_var[0] == 'sp':
                mean_sp = np.mean(results[:, [0]], axis=0)
                std_sp = np.std(results[:, [0]], axis=0)
                start_idx = 1
                results_rest = results[:, 1:]
            else:
                start_idx = 0
                results_rest = results

            if mode == 'field':
                logger.info('  Mode=field: computing spatial mean/std')
                mean_rest = np.tile(np.mean(results_rest, axis=(0, 2, 3))[:, None, None],
                                    (1, len(self.all_lat), len(self.all_lon)))
                std_rest = np.tile(np.std(results_rest, axis=(0, 2, 3))[:, None, None],
                                   (1, len(self.all_lat), len(self.all_lon)))
            elif mode == 'lat':
                logger.info('  Mode=lat: computing zonal mean/std')
                mean_rest = np.tile(np.mean(results_rest, axis=(0, 3))[:, :, None],
                                    (1, 1, len(self.all_lon)))
                std_rest = np.tile(np.std(results_rest, axis=(0, 3))[:, :, None],
                                   (1, 1, len(self.all_lon)))
            elif mode == 'point':
                logger.info('  Mode=point: computing global mean/std')
                mean_rest = np.mean(results_rest, axis=0)
                std_rest = np.std(results_rest, axis=0)
            elif mode == 'anomaly':
                logger.info('  Mode=anomaly: computing anomaly min-max scale')
                # Reuse point mean file if it exists, otherwise compute from results
                point_mean_path = pc.statics_dir / 'ERA5s_mean_point.nc'
                if os.path.exists(point_mean_path):
                    point_mean = xr.open_dataarray(point_mean_path).load()
                    point_mean = point_mean.sel(
                        var=self.all_var, lat=self.all_lat, lon=self.all_lon, method='nearest').values
                else:
                    point_mean = np.mean(results_rest, axis=0)
                # Pick a random sample from existing results (no extra file I/O)
                idx = np.random.randint(0, results_rest.shape[0])
                sample = results_rest[idx, :, :, :]
                anomaly = sample - point_mean
                scale = np.max(np.abs(anomaly), axis=(1, 2)) / 2  # per var
                scale = np.broadcast_to(scale[:, None, None], point_mean.shape)
                mean_rest = point_mean
                std_rest = scale
            elif mode == 'log':
                logger.info('  Mode=log: computing log-transformed point mean/std')
                results_rest = np.log(results_rest + self._log_eps)
                mean_rest = np.mean(results_rest, axis=0)
                std_rest = np.std(results_rest, axis=0)
            else:
                raise ValueError(f'Unknown ERA5s_mode: {mode}')

            if start_idx == 1:
                mean = np.concatenate([mean_sp, mean_rest], axis=0)
                std = np.concatenate([std_sp, std_rest], axis=0)
            else:
                mean = mean_rest
                std = std_rest

            logger.info(f'Saving ERA5s mean/std to:\n  {mean_path}\n  {std_path}')
            xr.DataArray(mean, name='ERA5s_mean', dims=['var', 'lat', 'lon'],
                         coords={'var': self.all_var, 'lat': self.all_lat,
                                 'lon': self.all_lon}).to_netcdf(mean_path)
            xr.DataArray(std, name='ERA5s_std', dims=['var', 'lat', 'lon'],
                         coords={'var': self.all_var, 'lat': self.all_lat,
                                 'lon': self.all_lon}).to_netcdf(std_path)
            logger.info('ERA5s mean/std calculation complete!')
        else:
            logger.info(f'Loading existing ERA5s mean/std for mode={mode}:\n  {mean_path}')

    def ERA5s_normalize(self, da):
        da = da.transpose(..., 'var', 'lat', 'lon')
        parts = []
        for i, var in enumerate(self.ERA5s_var):
            tok = self._ERA5s_mode_tokens[i]
            var_da = da.sel(var=var)
            if tok == 'log':
                parts.append(np.log(var_da + self._log_eps))
            else:
                var_mean = self._ERA5s_norm_mean_dict[tok].sel(var=var)
                var_std  = self._ERA5s_norm_std_dict[tok].sel(var=var)
                parts.append((var_da - var_mean) / var_std)
        return xr.concat(parts, dim='var')

    def ERA5s_denormalize(self, da):
        da = da.transpose(..., 'var', 'lat', 'lon')
        parts = []
        for i, var in enumerate(self.ERA5s_var):
            tok = self._ERA5s_mode_tokens[i]
            var_da = da.sel(var=var)
            if tok == 'log':
                parts.append(np.exp(var_da) - self._log_eps)
            else:
                var_mean = self._ERA5s_mean_dict[tok].sel(var=var, lat=da.lat.values, lon=da.lon.values)
                var_std  = self._ERA5s_std_dict[tok].sel(var=var, lat=da.lat.values, lon=da.lon.values)
                parts.append(var_da * var_std + var_mean)
        out = xr.concat(parts, dim='var')
        if 'B' in out.dims:
            out = out.transpose('B', 'var', 'lat', 'lon')
        return out


    def ERA5s_readcut(self, t):
        return self._era5s_readcut_fn(
            self._ERA5s_path_cache, self.ERA5s_var,
            self.ERA5s_lat, self.ERA5s_lon,
            self.ERA5s_nan_placeholder, t
        )

    def ERA5s_time2path(self, t, var):
        return self._ERA5s_path_cache.get((t, var))

    def ERA5s_getitem(self, t, read_source=False):
        """Returns: np.ndarray, shape (C, lat, lon)"""
        da1 = self.ERA5s_readcut(t)
        da1 = self.ERA5s_normalize(da1)
        return self.ERA5s_da1_to_da2(da1).values

    def ERA5s_getda2_cache(self, t, read_source=False):
        """Returns: xr.DataArray, shape (C, lat, lon)"""
        return self.ERA5s_arr2da2(self.ERA5s_getitem(t, read_source)).squeeze('B')

    def ERA5s_getda2(self, t, read_source=False):
        """Returns: xr.DataArray, shape (C, lat, lon)"""
        return self.ERA5s_arr2da2(self.ERA5s_getitem(t, read_source)).squeeze()

    def ERA5s_getdda3(self, t, read_source=False):
        """Returns: xr.DataArray, shape (B, var, lat, lon)"""
        return self.ERA5s_arr2dda3(self.ERA5s_getitem(t, read_source))

    def ERA5s_getda3(self, t, read_source=False):
        """Get single time data as da3 (normalized da3 with var dimension)
        Returns: xr.DataArray, shape (B, var, lat, lon)"""
        return self.ERA5s_arr2da3(self.ERA5s_getitem(t, read_source))

    def ERA5s_arr2da2(self, arr):
        if arr.ndim == 3:
            return xr.DataArray(arr, dims=['C', 'lat', 'lon'],
                                coords={'C': self.ERA5s_C,
                                        'lat': self.ERA5s_lat, 'lon': self.ERA5s_lon}
                                ).expand_dims('B')
        elif arr.ndim == 4:
            return xr.DataArray(arr, dims=['B', 'C', 'lat', 'lon'],
                                coords={'B': np.arange(arr.shape[0]), 'C': self.ERA5s_C,
                                        'lat': self.ERA5s_lat, 'lon': self.ERA5s_lon})
        else:
            raise ValueError(f'ERA5s arr shape is {arr.shape}')

    def ERA5s_arr2dda3(self, arr):
        return self.ERA5s_denormalize(self.ERA5s_da2_to_da3(self.ERA5s_arr2da2(arr)))

    def ERA5s_arr2da3(self, arr):
        """Convert numpy array to da3 (normalized da3 with var dimension)"""
        return self.ERA5s_da2_to_da3(self.ERA5s_arr2da2(arr))

    def ERA5s_da2_to_da3(self, da2):
        return da2.rename({'C': 'var'}).transpose(..., 'var', 'lat', 'lon')

    def ERA5s_da1_to_da2(self, da1):
        return da1.rename({'var': 'C'}).transpose(..., 'C', 'lat', 'lon')

    def ERA5s_get_evaluation_obs(self, n=1000):
        random_time = np.random.choice(self.ERA5s_time, n, replace=False)
        with Pool() as pool:
            random_samples = list(tqdm(pool.imap(self.ERA5s_readcut, random_time),
                                       desc='Para reading obs_ERA5_surface',
                                       total=len(random_time)))
        random_samples = [r for r in random_samples if r is not None]
        return xr.stack(random_samples, dim='time').rename({'time': 'B'})


# =============================================================================
# Hima_dataset  —  ★ OPT: glob cached + pre-sliced mean/std + ndarray return
# =============================================================================

class Hima_dataset(base_dataset):
    def __init__(self, Hima_channel=np.arange(2, 10), Hima_time=time_default,
                 Hima_lat=Hima_lat, Hima_lon=Hima_lon,
                 Hima_mode: str = 'field'):
        self.Hima_channel1 = Hima_channel
        self.Hima_channel2 = [f'Hima{i}' for i in Hima_channel]
        self.Hima_time     = Hima_time
        self.Hima_lat      = Hima_lat
        self.Hima_lon      = Hima_lon
        self.Himadir       = pc.Himadir
        self.Hima_mode     = Hima_mode

        # parse tokens
        self._Hima_mode_tokens = _parse_mode_tokens(self.Hima_mode)
        if len(self._Hima_mode_tokens) != len(self.Hima_channel2):
            raise ValueError(
                f"Mode string '{self.Hima_mode}' parsed into {len(self._Hima_mode_tokens)} tokens, "
                f"but Hima_channel has {len(self.Hima_channel2)} channels. They must match."
            )
        valid_tokens = {'field', 'lat', 'point', 'anomaly', 'log'}
        for i, tok in enumerate(self._Hima_mode_tokens):
            if tok not in valid_tokens:
                raise ValueError(
                    f"Invalid token '{tok}' at position {i} in mode '{self.Hima_mode}'."
                )

        self._log_eps = 1e-10

        self.Hima_nan_placeholder = xr.DataArray(
            np.full((len(self.Hima_channel2), len(self.Hima_lat), len(self.Hima_lon)),
                    np.nan, dtype=np.float32),
            dims=['channel', 'lat', 'lon'],
            coords={'channel': self.Hima_channel2,
                    'lat': self.Hima_lat, 'lon': self.Hima_lon})

        # load required single-mode mean/std (log does not need mean/std)
        required_modes = sorted(set(self._Hima_mode_tokens) - {'log'})
        self._Hima_mean_dict = {}
        self._Hima_std_dict = {}
        self._Hima_norm_mean_dict = {}
        self._Hima_norm_std_dict = {}

        for mode in required_modes:
            self.Hima_calc_mean_std(mode=mode, n=5000)
            mean_da = xr.open_dataarray(pc.statics_dir / f'Hima_mean_{mode}.nc').load()
            std_da  = xr.open_dataarray(pc.statics_dir / f'Hima_std_{mode}.nc').load()
            self._Hima_mean_dict[mode] = mean_da
            self._Hima_std_dict[mode]  = std_da
            self._Hima_norm_mean_dict[mode] = mean_da.sel(
                channel=self.Hima_channel2, lat=self.Hima_lat, lon=self.Hima_lon)
            self._Hima_norm_std_dict[mode]  = std_da.sel(
                channel=self.Hima_channel2, lat=self.Hima_lat, lon=self.Hima_lon)

        # backward-compatible aliases (single-mode)
        if len(required_modes) == 1:
            m = required_modes[0]
            self.Hima_mean_path = pc.statics_dir / f'Hima_mean_{m}.nc'
            self.Hima_std_path  = pc.statics_dir / f'Hima_std_{m}.nc'
            self.Hima_mean      = self._Hima_mean_dict[m]
            self.Hima_std       = self._Hima_std_dict[m]
            self._Hima_norm_mean = self._Hima_norm_mean_dict[m]
            self._Hima_norm_std  = self._Hima_norm_std_dict[m]
        else:
            self.Hima_mean_path = None
            self.Hima_std_path  = None
            self.Hima_mean      = None
            self.Hima_std       = None
            self._Hima_norm_mean = None
            self._Hima_norm_std  = None

        self._Hima_path_cache: dict = {}

    def single_Hima_calc_mean_std(self, t):
        da = self.Hima_readcut(t)
        return da.values if self.Hima_check(da) else None

    def Hima_calc_mean_std(self, mode=None, n=5000):
        mode = mode or self.Hima_mode
        mean_path = pc.statics_dir / f'Hima_mean_{mode}.nc'
        std_path  = pc.statics_dir / f'Hima_std_{mode}.nc'

        if not os.path.exists(mean_path) or not os.path.exists(std_path):
            time_samples = pd.DatetimeIndex(np.random.choice(self.Hima_time, n, replace=True))
            with Pool(os.cpu_count()) as p:
                results = list(tqdm(p.imap(self.single_Hima_calc_mean_std, time_samples),
                                    total=len(time_samples),
                                    desc='parallel reading Hima samples'))
            results = np.stack([r for r in results if r is not None])
            if mode == 'field':
                mean = np.tile(np.nanmean(results, axis=(0, 2, 3))[:, None, None],
                               [1, len(self.Hima_lat), len(self.Hima_lon)])
                std  = np.tile(np.nanstd( results, axis=(0, 2, 3))[:, None, None],
                               [1, len(self.Hima_lat), len(self.Hima_lon)])
            elif mode == 'lat':
                mean = np.tile(np.nanmean(results, axis=(0, 3))[:, :, None],
                               [1, 1, len(self.Hima_lon)])
                std  = np.tile(np.nanstd( results, axis=(0, 3))[:, :, None],
                               [1, 1, len(self.Hima_lon)])
            elif mode == 'point':
                mean = np.nanmean(results, axis=0)
                std  = np.nanstd( results, axis=0)
            elif mode == 'anomaly':
                # Reuse point mean file if it exists, otherwise compute from results
                point_mean_path = pc.statics_dir / 'Hima_mean_point.nc'
                if os.path.exists(point_mean_path):
                    point_mean = xr.open_dataarray(point_mean_path).load()
                    point_mean = point_mean.sel(
                        channel=self.Hima_channel2, lat=self.Hima_lat, lon=self.Hima_lon, method='nearest').values
                else:
                    point_mean = np.nanmean(results, axis=0)
                # Pick a random sample from existing results (no extra file I/O)
                idx = np.random.randint(0, results.shape[0])
                sample = results[idx, :, :, :]
                anomaly = sample - point_mean
                scale = np.max(np.abs(anomaly), axis=(1, 2)) / 2  # per channel
                scale = np.broadcast_to(scale[:, None, None], point_mean.shape)
                mean = point_mean
                std = scale
            elif mode == 'log':
                results = np.log(results + self._log_eps)
                mean = np.nanmean(results, axis=0)
                std  = np.nanstd( results, axis=0)
            else:
                raise ValueError(f'Unknown Hima_mode: {mode}')
            xr.DataArray(mean, name='Hima_mean', dims=['channel', 'lat', 'lon'],
                         coords={'channel': self.Hima_channel2,
                                 'lat': self.Hima_lat, 'lon': self.Hima_lon}
                         ).to_netcdf(mean_path)
            xr.DataArray(std,  name='Hima_std',  dims=['channel', 'lat', 'lon'],
                         coords={'channel': self.Hima_channel2,
                                 'lat': self.Hima_lat, 'lon': self.Hima_lon}
                         ).to_netcdf(std_path)

    def Hima_normalize(self, da):
        da = da.transpose(..., 'channel', 'lat', 'lon')
        parts = []
        for i, ch in enumerate(self.Hima_channel2):
            tok = self._Hima_mode_tokens[i]
            ch_da = da.sel(channel=ch)
            if tok == 'log':
                parts.append(np.log(ch_da + self._log_eps))
            else:
                ch_mean = self._Hima_norm_mean_dict[tok].sel(channel=ch)
                ch_std  = self._Hima_norm_std_dict[tok].sel(channel=ch)
                parts.append((ch_da - ch_mean) / ch_std)
        return xr.concat(parts, dim='channel')

    def Hima_denormalize(self, da2):
        da2 = da2.transpose(..., 'channel', 'lat', 'lon')
        parts = []
        for i, ch in enumerate(self.Hima_channel2):
            tok = self._Hima_mode_tokens[i]
            ch_da = da2.sel(channel=ch)
            if tok == 'log':
                parts.append(np.exp(ch_da) - self._log_eps)
            else:
                ch_mean = self._Hima_mean_dict[tok].sel(
                    channel=ch, lat=da2.lat.values, lon=da2.lon.values)
                ch_std  = self._Hima_std_dict[tok].sel(
                    channel=ch, lat=da2.lat.values, lon=da2.lon.values)
                parts.append(ch_da * ch_std + ch_mean)
        return xr.concat(parts, dim='channel')

    def Hima_readcut(self, t):
        path = self.Hima_time2path(t)
        if path is None:
            return self.Hima_nan_placeholder
        try:
            ds = (xr.open_dataset(path, engine='netcdf4')
                  .rename({'variable': 'channel', 'longitude': 'lon', 'latitude': 'lat'}))
            da = ds.data[self.Hima_channel1].sel(
                lon=self.Hima_lon, lat=self.Hima_lat, method='nearest').squeeze()
            da['channel'] = self.Hima_channel2
            return da
        except:
            logger.warning(f'error opening {path}')
            return self.Hima_nan_placeholder

    def Hima_check(self, da):
        if da is None:
            return False
        v = da.values
        return np.isfinite(v).all() and np.max(v) <= 400 and np.min(v) >= 150

    def Hima_getdpsda2(self, t=datetime(2021, 1, 1, 1)):
        if (da := self.Hima_readcut(t)) is None:
            logger.warning(f'{self.Hima_time2path(t)} file not found')
            return None
        da = da.values
        da[(~np.isfinite(da)) | (da > 400) | (da < 150)] = np.nan
        return da

    def Hima_time2path(self, t):
        year  = str(t.year).zfill(4)
        month = str(t.month).zfill(2)
        day   = str(t.day).zfill(2)
        hour  = str(t.hour).zfill(2)
        key   = (t.year, t.month, t.day, t.hour)
        if key not in self._Hima_path_cache:
            paths = glob.glob(os.path.join(
                self.Himadir, year, month, f"H8_{year}{month}{day}_{hour}*.nc"))
            self._Hima_path_cache[key] = paths[0] if paths else None
        return self._Hima_path_cache[key]

    def Hima_getitem(self, t, read_source=False):
        """Returns: np.ndarray, shape (C, lat, lon)"""
        da = self.Hima_readcut(t)
        if not self.Hima_check(da):
            return self.Hima_nan_placeholder.values
        return self.Hima_normalize(da).values

    def Hima_getda2_cache(self, t, read_source=False):
        """Returns: xr.DataArray, shape (C, lat, lon)"""
        return self.Hima_arr2da2(self.Hima_getitem(t, read_source=read_source)).squeeze()

    def Hima_getda2(self, t, read_source=False):
        """Returns: xr.DataArray, shape (B, C, lat, lon)"""
        return self.Hima_arr2da2(self.Hima_getitem(t, read_source=read_source))

    def Hima_getdda3(self, t, read_source=False):
        """Returns: xr.DataArray, shape (B, channel, lat, lon)"""
        return self.Hima_arr2dda3(self.Hima_getitem(t, read_source=read_source))

    def Hima_getda3(self, t, read_source=False):
        """Get single time data as da3 (normalized da3 with channel dimension)
        Returns: xr.DataArray, shape (B, channel, lat, lon)"""
        return self.Hima_arr2da3(self.Hima_getitem(t, read_source=read_source))

    def Hima_arr2da2(self, arr):
        if arr.ndim == 3:
            return xr.DataArray(arr, dims=['C', 'lat', 'lon'],
                                coords={'C': self.Hima_channel2,
                                        'lat': self.Hima_lat, 'lon': self.Hima_lon}
                                ).expand_dims('B')
        elif arr.ndim == 4:
            return xr.DataArray(arr, dims=['B', 'C', 'lat', 'lon'],
                                coords={'B': np.arange(arr.shape[0]), 'C': self.Hima_channel2,
                                        'lat': self.Hima_lat, 'lon': self.Hima_lon})
        else:
            raise ValueError(f'Hima arr shape is {arr.shape}')

    def Hima_arr2dda3(self, arr):
        return self.Hima_denormalize(self.Hima_da2_to_da3(self.Hima_arr2da2(arr)))

    def Hima_arr2da3(self, arr):
        """Convert numpy array to da3 (normalized da3 with channel dimension)"""
        return self.Hima_da2_to_da3(self.Hima_arr2da2(arr))

    def Hima_da2_to_da3(self, da2):
        return da2.rename({'C': 'channel'})

    def Hima_get_evaluation_obs(self, sample_num=1000):
        random_time = np.random.choice(self.Hima_time, sample_num, replace=True)
        with Pool(os.cpu_count() // 6) as pool:
            random_samples = list(tqdm(pool.imap(self.Hima_readcut, random_time),
                                       desc='para reading obs_Hima', total=len(random_time)))
        random_samples = [r for r in random_samples
                          if r is not None
                          and np.isfinite(r).all()
                          and np.max(r) <= 400
                          and np.min(r) >= 150]
        return xr.concat(random_samples, dim='time').rename({'time': 'B'})


# =============================================================================
# MSG_dataset  —  ★ OPT: glob cached + pre-sliced mean/std
# =============================================================================

class MSG_dataset(base_dataset):
    def __init__(self, MSG_channel=["IR_087", "IR_097", "IR_108", "IR_120",
                                    "IR_134", "WV_062", "WV_073"],
                 MSG_time=time_default, MSG_lat=MSG_lat, MSG_lon=MSG_lon,
                 MSG_mode: str = 'field'):
        self.MSG_channel = MSG_channel
        self.MSG_time    = MSG_time
        self.MSG_lat     = MSG_lat
        self.MSG_lon     = MSG_lon
        self.MSG_mode    = MSG_mode
        self.MSGdir      = pc.MSGdir

        # parse tokens
        self._MSG_mode_tokens = _parse_mode_tokens(self.MSG_mode)
        if len(self._MSG_mode_tokens) != len(self.MSG_channel):
            raise ValueError(
                f"Mode string '{self.MSG_mode}' parsed into {len(self._MSG_mode_tokens)} tokens, "
                f"but MSG_channel has {len(self.MSG_channel)} channels. They must match."
            )
        valid_tokens = {'field', 'lat', 'point', 'anomaly', 'log'}
        for i, tok in enumerate(self._MSG_mode_tokens):
            if tok not in valid_tokens:
                raise ValueError(
                    f"Invalid token '{tok}' at position {i} in mode '{self.MSG_mode}'."
                )

        self._log_eps = 1e-10

        self.MSG_nan_placeholder = xr.DataArray(
            np.full((len(self.MSG_channel), len(self.MSG_lat), len(self.MSG_lon)),
                    np.nan, dtype=np.float32),
            dims=['channel', 'lat', 'lon'],
            coords={'channel': self.MSG_channel,
                    'lat': self.MSG_lat, 'lon': self.MSG_lon})

        # load required single-mode mean/std (log does not need mean/std)
        required_modes = sorted(set(self._MSG_mode_tokens) - {'log'})
        self._MSG_mean_dict = {}
        self._MSG_std_dict = {}
        self._MSG_norm_mean_dict = {}
        self._MSG_norm_std_dict = {}

        for mode in required_modes:
            self.MSG_calc_mean_std(mode=mode, n=5000)
            mean_da = xr.open_dataarray(pc.statics_dir / f'MSG_mean_{mode}.nc').load()
            std_da  = xr.open_dataarray(pc.statics_dir / f'MSG_std_{mode}.nc').load()
            self._MSG_mean_dict[mode] = mean_da
            self._MSG_std_dict[mode]  = std_da
            self._MSG_norm_mean_dict[mode] = mean_da.sel(
                channel=self.MSG_channel, lat=self.MSG_lat, lon=self.MSG_lon)
            self._MSG_norm_std_dict[mode]  = std_da.sel(
                channel=self.MSG_channel, lat=self.MSG_lat, lon=self.MSG_lon)

        # backward-compatible aliases (single-mode)
        if len(required_modes) == 1:
            m = required_modes[0]
            self.MSG_mean_path = pc.statics_dir / f'MSG_mean_{m}.nc'
            self.MSG_std_path  = pc.statics_dir / f'MSG_std_{m}.nc'
            self.MSG_mean      = self._MSG_mean_dict[m]
            self.MSG_std       = self._MSG_std_dict[m]
            self._MSG_norm_mean = self._MSG_norm_mean_dict[m]
            self._MSG_norm_std  = self._MSG_norm_std_dict[m]
        else:
            self.MSG_mean_path = None
            self.MSG_std_path  = None
            self.MSG_mean      = None
            self.MSG_std       = None
            self._MSG_norm_mean = None
            self._MSG_norm_std  = None

        self._MSG_path_cache: dict = {}

    def single_MSG_calc_mean_std(self, t):
        da = self.MSG_readcut(t)
        return da.values if self.MSG_check(da) else None

    def MSG_calc_mean_std(self, mode=None, n=5000):
        mode = mode or self.MSG_mode
        mean_path = pc.statics_dir / f'MSG_mean_{mode}.nc'
        std_path  = pc.statics_dir / f'MSG_std_{mode}.nc'

        if not os.path.exists(mean_path) or not os.path.exists(std_path):
            time_samples = pd.DatetimeIndex(np.random.choice(self.MSG_time, n, replace=True))
            with Pool() as p:
                results = list(tqdm(p.imap(self.single_MSG_calc_mean_std, time_samples),
                                    total=len(time_samples),
                                    desc='parallel reading MSG samples'))
            results = np.stack([r for r in results if r is not None])
            if mode == 'field':
                mean = np.tile(np.nanmean(results, axis=(0, 2, 3))[:, None, None],
                               [1, len(self.MSG_lat), len(self.MSG_lon)])
                std  = np.tile(np.nanstd( results, axis=(0, 2, 3))[:, None, None],
                               [1, len(self.MSG_lat), len(self.MSG_lon)])
            elif mode == 'lat':
                mean = np.tile(np.nanmean(results, axis=(0, 3))[:, :, None],
                               [1, 1, len(self.MSG_lon)])
                std  = np.tile(np.nanstd( results, axis=(0, 3))[:, :, None],
                               [1, 1, len(self.MSG_lon)])
            elif mode == 'point':
                mean = np.nanmean(results, axis=0)
                std  = np.nanstd( results, axis=0)
            elif mode == 'anomaly':
                # Reuse point mean file if it exists, otherwise compute from results
                point_mean_path = pc.statics_dir / 'MSG_mean_point.nc'
                if os.path.exists(point_mean_path):
                    point_mean = xr.open_dataarray(point_mean_path).load()
                    point_mean = point_mean.sel(
                        channel=self.MSG_channel, lat=self.MSG_lat, lon=self.MSG_lon, method='nearest').values
                else:
                    point_mean = np.nanmean(results, axis=0)
                # Pick a random sample from existing results (no extra file I/O)
                idx = np.random.randint(0, results.shape[0])
                sample = results[idx, :, :, :]
                anomaly = sample - point_mean
                scale = np.max(np.abs(anomaly), axis=(1, 2)) / 2  # per channel
                scale = np.broadcast_to(scale[:, None, None], point_mean.shape)
                mean = point_mean
                std = scale
            elif mode == 'log':
                results = np.log(results + self._log_eps)
                mean = np.nanmean(results, axis=0)
                std  = np.nanstd( results, axis=0)
            else:
                raise ValueError(f'MSG_mode {mode} not implemented')
            xr.DataArray(mean, name='MSG_mean', dims=['channel', 'lat', 'lon'],
                         coords={'channel': self.MSG_channel,
                                 'lat': self.MSG_lat, 'lon': self.MSG_lon}
                         ).to_netcdf(mean_path)
            xr.DataArray(std,  name='MSG_std',  dims=['channel', 'lat', 'lon'],
                         coords={'channel': self.MSG_channel,
                                 'lat': self.MSG_lat, 'lon': self.MSG_lon}
                         ).to_netcdf(std_path)

    def MSG_normalize(self, da):
        da = da.transpose(..., 'channel', 'lat', 'lon')
        parts = []
        for i, ch in enumerate(self.MSG_channel):
            tok = self._MSG_mode_tokens[i]
            ch_da = da.sel(channel=ch)
            if tok == 'log':
                parts.append(np.log(ch_da + self._log_eps))
            else:
                ch_mean = self._MSG_norm_mean_dict[tok].sel(channel=ch)
                ch_std  = self._MSG_norm_std_dict[tok].sel(channel=ch)
                parts.append((ch_da - ch_mean) / ch_std)
        return xr.concat(parts, dim='channel')

    def MSG_denormalize(self, da):
        da = da.transpose(..., 'channel', 'lat', 'lon')
        parts = []
        for i, ch in enumerate(self.MSG_channel):
            tok = self._MSG_mode_tokens[i]
            ch_da = da.sel(channel=ch)
            if tok == 'log':
                parts.append(np.exp(ch_da) - self._log_eps)
            else:
                ch_mean = self._MSG_mean_dict[tok].sel(
                    channel=ch, lat=da.lat.values, lon=da.lon.values)
                ch_std  = self._MSG_std_dict[tok].sel(
                    channel=ch, lat=da.lat.values, lon=da.lon.values)
                parts.append(ch_da * ch_std + ch_mean)
        return xr.concat(parts, dim='channel')

    def MSG_readcut(self, t):
        path = self.MSG_time2path(t)
        if path is None:
            return self.MSG_nan_placeholder
        try:
            ds = xr.open_dataset(path, engine='netcdf4')
            da = ds.BT.sel(channel=self.MSG_channel,
                           lon=self.MSG_lon, lat=self.MSG_lat).squeeze()
            return da
        except:
            logger.warning(f'error opening {path}')
            return self.MSG_nan_placeholder

    def MSG_check(self, da):
        if da is None:
            return False
        v = da.values
        return np.isfinite(v).all() and np.max(v) <= 400 and np.min(v) >= 150

    def MSG_time2path(self, t):
        year  = str(t.year).zfill(4)
        month = str(t.month).zfill(2)
        day   = str(t.day).zfill(2)
        hour  = str(t.hour).zfill(2)
        key   = (t.year, t.month, t.day, t.hour)
        if key not in self._MSG_path_cache:
            paths = glob.glob(os.path.join(
                self.MSGdir, year, month, day, f"SEVI_{year}{month}{day}_{hour}*.nc"))
            self._MSG_path_cache[key] = paths[0] if paths else None
        return self._MSG_path_cache[key]

    def MSG_getitem(self, t, read_source=False):
        """Returns: np.ndarray, shape (C, lat, lon)"""
        da = self.MSG_readcut(t)
        if not self.MSG_check(da):
            return self.MSG_nan_placeholder.values
        da_norm = self.MSG_normalize(da)
        return np.reshape(da_norm.values, (-1, len(self.MSG_lat), len(self.MSG_lon)))

    def MSG_getda2_cache(self, t, read_source=False):
        """Returns: xr.DataArray, shape (C, lat, lon)"""
        return self.MSG_arr2da2(self.MSG_getitem(t, read_source=read_source)).squeeze()

    def MSG_getda2(self, t, read_source=False):
        """Returns: xr.DataArray, shape (B, C, lat, lon)"""
        return self.MSG_arr2da2(self.MSG_getitem(t, read_source=read_source))

    def MSG_getdpsda2(self, t=datetime(2021, 1, 1, 1)):
        """Returns: np.ndarray or None"""
        if (da := self.MSG_readcut(t)) is None:
            logger.warning(f'{self.MSG_time2path(t)} file not found')
            return None
        da = da.values
        da[(~np.isfinite(da)) | (da > 400) | (da < 150)] = np.nan
        return da

    def MSG_getdda3(self, t, read_source=False):
        """Returns: xr.DataArray, shape (B, channel, lat, lon)"""
        return self.MSG_arr2dda3(self.MSG_getitem(t, read_source=read_source))

    def MSG_getda3(self, t, read_source=False):
        """Get single time data as da3 (normalized da3 with channel dimension)
        Returns: xr.DataArray, shape (B, channel, lat, lon)"""
        return self.MSG_arr2da3(self.MSG_getitem(t, read_source=read_source))

    def MSG_arr2da2(self, arr):
        if arr.ndim == 3:
            return xr.DataArray(arr, dims=['C', 'lat', 'lon'],
                                coords={'C': self.MSG_channel,
                                        'lat': self.MSG_lat, 'lon': self.MSG_lon}
                                ).expand_dims('B')
        elif arr.ndim == 4:
            return xr.DataArray(arr, dims=['B', 'C', 'lat', 'lon'],
                                coords={'B': np.arange(arr.shape[0]),
                                        'C': self.MSG_channel,
                                        'lat': self.MSG_lat, 'lon': self.MSG_lon})
        else:
            raise ValueError('Input array shape must be 3 or 4')

    def MSG_arr2dda3(self, arr):
        return self.MSG_denormalize(self.MSG_da2_to_da3(self.MSG_arr2da2(arr)))

    def MSG_arr2da3(self, arr):
        """Convert numpy array to da3 (normalized da3 with channel dimension)"""
        return self.MSG_da2_to_da3(self.MSG_arr2da2(arr))

    def MSG_da2_to_da3(self, da2):
        return da2.rename({'C': 'channel'})

    def MSG_get_evaluation_obs(self, sample_num=1000):
        random_time = np.random.choice(self.MSG_time, sample_num, replace=True)
        with Pool(os.cpu_count() // 6) as pool:
            random_samples = list(tqdm(pool.imap(self.MSG_readcut, random_time),
                                       desc='para reading obs_MSG', total=len(random_time)))
        random_samples = [r for r in random_samples if r is not None]
        return xr.concat(random_samples, dim='time').rename({'time': 'B'})


# =============================================================================
# GOES_dataset  —  ★ OPT: glob cached + pre-sliced mean/std
# =============================================================================

class GOES_dataset(base_dataset):
    def __init__(self,
                 GOES_channel=[f'GOES{i}' for i in [8, 9, 10, 11, 13, 14, 15]],
                 GOES_time=time_default,
                 GOES_lat=GOES_lat,
                 GOES_lon=GOES_lon,
                 GOES_mode: str = 'field'):
        self.GOES_channel = GOES_channel
        self.GOES_time    = GOES_time
        self.GOES_lat     = GOES_lat
        self.GOES_lon     = GOES_lon
        self.GOESdir      = pc.GOESdir

        # parse tokens
        self._GOES_mode_tokens = _parse_mode_tokens(self.GOES_mode)
        if len(self._GOES_mode_tokens) != len(self.GOES_channel):
            raise ValueError(
                f"Mode string '{self.GOES_mode}' parsed into {len(self._GOES_mode_tokens)} tokens, "
                f"but GOES_channel has {len(self.GOES_channel)} channels. They must match."
            )
        valid_tokens = {'field', 'lat', 'point', 'anomaly', 'log'}
        for i, tok in enumerate(self._GOES_mode_tokens):
            if tok not in valid_tokens:
                raise ValueError(
                    f"Invalid token '{tok}' at position {i} in mode '{self.GOES_mode}'."
                )

        self._log_eps = 1e-10

        self.GOES_nan_placeholder = xr.DataArray(
            np.full((len(self.GOES_channel), len(self.GOES_lat), len(self.GOES_lon)),
                    np.nan, dtype=np.float32),
            dims=['C', 'lat', 'lon'],
            coords={'C': self.GOES_channel,
                    'lat': self.GOES_lat, 'lon': self.GOES_lon})

        # load required single-mode mean/std (log does not need mean/std)
        required_modes = sorted(set(self._GOES_mode_tokens) - {'log'})
        self._GOES_mean_dict = {}
        self._GOES_std_dict = {}
        self._GOES_norm_mean_dict = {}
        self._GOES_norm_std_dict = {}

        for mode in required_modes:
            self.GOES_calc_mean_std(mode=mode, n=5000)
            mean_da = xr.open_dataarray(pc.statics_dir / f'GOES_mean_{mode}.nc').load()
            std_da  = xr.open_dataarray(pc.statics_dir / f'GOES_std_{mode}.nc').load()
            self._GOES_mean_dict[mode] = mean_da
            self._GOES_std_dict[mode]  = std_da
            self._GOES_norm_mean_dict[mode] = mean_da.sel(
                channel=self.GOES_channel, lat=self.GOES_lat, lon=self.GOES_lon)
            self._GOES_norm_std_dict[mode]  = std_da.sel(
                channel=self.GOES_channel, lat=self.GOES_lat, lon=self.GOES_lon)

        # backward-compatible aliases (single-mode)
        if len(required_modes) == 1:
            m = required_modes[0]
            self.GOES_mean_path = pc.statics_dir / f'GOES_mean_{m}.nc'
            self.GOES_std_path  = pc.statics_dir / f'GOES_std_{m}.nc'
            self.GOES_mean      = self._GOES_mean_dict[m]
            self.GOES_std       = self._GOES_std_dict[m]
            self._GOES_norm_mean = self._GOES_norm_mean_dict[m]
            self._GOES_norm_std  = self._GOES_norm_std_dict[m]
        else:
            self.GOES_mean_path = None
            self.GOES_std_path  = None
            self.GOES_mean      = None
            self.GOES_std       = None
            self._GOES_norm_mean = None
            self._GOES_norm_std  = None

        self._GOES_path_cache: dict = {}

    def single_GOES_calc_mean_std(self, t):
        da = self.GOES_readcut(t)
        return da.values if self.GOES_check(da) else None

    def GOES_calc_mean_std(self, mode=None, n=5000):
        mode = mode or self.GOES_mode
        mean_path = pc.statics_dir / f'GOES_mean_{mode}.nc'
        std_path  = pc.statics_dir / f'GOES_std_{mode}.nc'

        if not os.path.exists(mean_path) or not os.path.exists(std_path):
            time_samples = pd.DatetimeIndex(np.random.choice(self.GOES_time, n, replace=True))
            with Pool(os.cpu_count() // 8) as p:
                results = list(tqdm(p.imap(self.single_GOES_calc_mean_std, time_samples),
                                    total=len(time_samples),
                                    desc='parallel reading GOES samples'))
            results = np.stack([r for r in results if r is not None])
            if mode == 'field':
                mean = np.tile(np.nanmean(results, axis=(0, 2, 3))[:, None, None],
                               [1, len(self.GOES_lat), len(self.GOES_lon)])
                std  = np.tile(np.nanstd( results, axis=(0, 2, 3))[:, None, None],
                               [1, len(self.GOES_lat), len(self.GOES_lon)])
            elif mode == 'lat':
                mean = np.tile(np.nanmean(results, axis=(0, 3))[:, :, None],
                               [1, 1, len(self.GOES_lon)])
                std  = np.tile(np.nanstd( results, axis=(0, 3))[:, :, None],
                               [1, 1, len(self.GOES_lon)])
            elif mode == 'point':
                mean = np.nanmean(results, axis=0)
                std  = np.nanstd( results, axis=0)
            elif mode == 'anomaly':
                # Reuse point mean file if it exists, otherwise compute from results
                point_mean_path = pc.statics_dir / 'GOES_mean_point.nc'
                if os.path.exists(point_mean_path):
                    point_mean = xr.open_dataarray(point_mean_path).load()
                    point_mean = point_mean.sel(
                        channel=self.GOES_channel, lat=self.GOES_lat, lon=self.GOES_lon, method='nearest').values
                else:
                    point_mean = np.nanmean(results, axis=0)
                # Pick a random sample from existing results (no extra file I/O)
                idx = np.random.randint(0, results.shape[0])
                sample = results[idx, :, :, :]
                anomaly = sample - point_mean
                scale = np.max(np.abs(anomaly), axis=(1, 2)) / 2  # per channel
                scale = np.broadcast_to(scale[:, None, None], point_mean.shape)
                mean = point_mean
                std = scale
            elif mode == 'log':
                results = np.log(results + self._log_eps)
                mean = np.nanmean(results, axis=0)
                std  = np.nanstd( results, axis=0)
            else:
                raise ValueError(f'GOES_mode {mode} not supported')
            xr.DataArray(mean, name='GOES_mean', dims=['channel', 'lat', 'lon'],
                         coords={'channel': self.GOES_channel,
                                 'lat': self.GOES_lat, 'lon': self.GOES_lon}
                         ).to_netcdf(mean_path)
            xr.DataArray(std,  name='GOES_std',  dims=['channel', 'lat', 'lon'],
                         coords={'channel': self.GOES_channel,
                                 'lat': self.GOES_lat, 'lon': self.GOES_lon}
                         ).to_netcdf(std_path)

    def GOES_normalize(self, da):
        da = da.transpose(..., 'channel', 'lat', 'lon')
        parts = []
        for i, ch in enumerate(self.GOES_channel):
            tok = self._GOES_mode_tokens[i]
            ch_da = da.sel(channel=ch)
            if tok == 'log':
                parts.append(np.log(ch_da + self._log_eps))
            else:
                ch_mean = self._GOES_norm_mean_dict[tok].sel(channel=ch)
                ch_std  = self._GOES_norm_std_dict[tok].sel(channel=ch)
                parts.append((ch_da - ch_mean) / ch_std)
        return xr.concat(parts, dim='channel')

    def GOES_denormalize(self, da):
        da = da.transpose(..., 'channel', 'lat', 'lon')
        parts = []
        for i, ch in enumerate(self.GOES_channel):
            tok = self._GOES_mode_tokens[i]
            ch_da = da.sel(channel=ch)
            if tok == 'log':
                parts.append(np.exp(ch_da) - self._log_eps)
            else:
                ch_mean = self._GOES_mean_dict[tok].sel(
                    channel=ch, lat=da.lat.values, lon=da.lon.values)
                ch_std  = self._GOES_std_dict[tok].sel(
                    channel=ch, lat=da.lat.values, lon=da.lon.values)
                parts.append(ch_da * ch_std + ch_mean)
        return xr.concat(parts, dim='channel')

    def GOES_readcut(self, t):
        path = self.GOES_time2path(t)
        if path is None:
            return self.GOES_nan_placeholder
        try:
            ds = xr.open_dataset(path, engine='netcdf4')
            if not isinstance(ds.channel.values[0], str):
                ds['channel'] = [f'GOES{i}' for i in ds.channel.values]
            ds['lon'] = np.where(ds.lon < 0, ds.lon + 360, ds.lon)
            da = ds.Rad.sel(channel=self.GOES_channel,
                            lon=self.GOES_lon, lat=self.GOES_lat).squeeze()
            return da.where(da >= 0, 0)
        except:
            logger.warning(f'error opening {path}')
            return self.GOES_nan_placeholder

    def GOES_check(self, da):
        if da is None:
            return False
        v = da.values
        return np.isfinite(v).all() and np.max(v) <= 300 and np.min(v) >= -20

    def GOES_time2path(self, t):
        year        = str(t.year).zfill(4)
        day_of_year = str(t.timetuple().tm_yday).zfill(3)
        month       = str(t.month).zfill(2)
        day         = str(t.day).zfill(2)
        hour        = str(t.hour).zfill(2)
        key         = (t.year, t.month, t.day, t.hour)
        if key not in self._GOES_path_cache:
            paths = glob.glob(os.path.join(
                self.GOESdir, year, day_of_year, hour,
                f"ABI_{year}{month}{day}_{hour}*.nc"))
            self._GOES_path_cache[key] = paths[0] if paths else None
        return self._GOES_path_cache[key]

    def GOES_getitem(self, t, read_source=False):
        """Returns: np.ndarray, shape (C, lat, lon)"""
        da = self.GOES_readcut(t)
        if not self.GOES_check(da):
            return self.GOES_nan_placeholder.values
        da_norm = self.GOES_normalize(da)
        return np.reshape(da_norm.values, (-1, len(self.GOES_lat), len(self.GOES_lon)))

    def GOES_getda2_cache(self, t, read_source=False):
        """Returns: xr.DataArray, shape (C, lat, lon)"""
        return self.GOES_arr2da2(self.GOES_getitem(t, read_source=read_source)).squeeze()

    def GOES_getda2(self, t, read_source=False):
        """Returns: xr.DataArray, shape (B, C, lat, lon)"""
        return self.GOES_arr2da2(self.GOES_getitem(t, read_source=read_source))

    def GOES_getdpsda2(self, t=datetime(2021, 1, 1, 1)):
        """Returns: np.ndarray or None"""
        if (da := self.GOES_readcut(t)) is None:
            logger.warning(f'{self.GOES_time2path(t)} file not found')
            return None
        da = da.values
        da[(~np.isfinite(da)) | (da > 300) | (da < -20)] = np.nan
        return da

    def GOES_getdda3(self, t, read_source=False):
        """Returns: xr.DataArray, shape (B, channel, lat, lon)"""
        return self.GOES_arr2dda3(self.GOES_getitem(t, read_source=read_source))

    def GOES_getda3(self, t, read_source=False):
        """Get single time data as da3 (normalized da3 with channel dimension)
        Returns: xr.DataArray, shape (B, channel, lat, lon)"""
        return self.GOES_arr2da3(self.GOES_getitem(t, read_source=read_source))

    def GOES_arr2da2(self, arr):
        if arr.ndim == 3:
            return xr.DataArray(arr, dims=['C', 'lat', 'lon'],
                                coords={'C': self.GOES_channel,
                                        'lat': self.GOES_lat, 'lon': self.GOES_lon}
                                ).expand_dims('B')
        elif arr.ndim == 4:
            return xr.DataArray(arr, dims=['B', 'C', 'lat', 'lon'],
                                coords={'B': np.arange(arr.shape[0]),
                                        'C': self.GOES_channel,
                                        'lat': self.GOES_lat, 'lon': self.GOES_lon})
        else:
            raise ValueError(f'arr shape {arr.shape} not in [3, 4]')

    def GOES_arr2dda3(self, arr):
        return self.GOES_denormalize(self.GOES_da2_to_da3(self.GOES_arr2da2(arr)))

    def GOES_arr2da3(self, arr):
        """Convert numpy array to da3 (normalized da3 with channel dimension)"""
        return self.GOES_da2_to_da3(self.GOES_arr2da2(arr))

    def GOES_da2_to_da3(self, da):
        return da.rename({'C': 'channel'})

    def GOES_get_evaluation_obs(self, sample_num=1000):
        random_time = np.random.choice(self.GOES_time, sample_num, replace=True)
        with Pool(os.cpu_count() // 6) as pool:
            random_samples = list(tqdm(pool.imap(self.GOES_readcut, random_time),
                                       desc='para reading obs_GOES', total=len(random_time)))
        random_samples = [r for r in random_samples if r is not None]
        return xr.concat(random_samples, dim='time').rename({'time': 'B'})


# =============================================================================
# condition_class  —  ★ OPT: static channels pre-concatenated in __init__
# =============================================================================

class condition_class:
    def __init__(self, lat: np.ndarray = np.arange(-90, 90),
                 lon: np.ndarray = np.arange(0, 360),
                 cond_opt: Literal['gsj', 'interp', 'clip', 'sza', 'none'] = 'clip'):
        with xr.open_dataarray(pc.statics_dir / 'global_static_features.nc') as da:
            self.static_features = da.sel(lat=lat, lon=lon).values
        with xr.open_dataarray(pc.statics_dir / 'era5_zs.nc') as da:
            self.terrain = da.sel(latitude=lat, longitude=lon).values
        self.cond_lat  = lat
        self.cond_lon  = lon
        self.cond_lons, self.cond_lats = np.meshgrid(self.cond_lon, self.cond_lat)
        self.cond_opt  = cond_opt

        if cond_opt == 'gsj':
            self.C_cond = ['Sza', 'lats', 'lons', 'lonc', 'terrain']
        elif cond_opt == 'interp':
            self.C_cond = ['Sza', 'terrain']
        elif cond_opt == 'clip':
            self.C_cond = ['Sza'] + [f"static{i}" for i in range(self.static_features.shape[0])]
        elif cond_opt == 'sza':
            self.C_cond = ['Sza']
        elif cond_opt == 'none':
            self.C_cond = []

        self._static_cond_cache = self._precompute_static_cond()

    def _precompute_static_cond(self) -> np.ndarray:
        if self.cond_opt == 'none':
            return np.empty((0, len(self.cond_lat), len(self.cond_lon)), dtype=np.float32)
        parts = []
        if self.cond_opt == 'gsj':
            parts.append(self.process_lat(self.cond_lats))
            s, c = self.process_lon(self.cond_lons)
            parts.append(s)
            parts.append(c)
            parts.append(self.process_terrain())
        elif self.cond_opt == 'interp':
            parts.append(self.process_terrain())
        elif self.cond_opt == 'clip':
            parts.append(self.process_clip())
        elif self.cond_opt == 'sza':
            pass
        if parts:
            return np.concatenate(parts, axis=0).astype(np.float32)
        return np.empty((0, len(self.cond_lat), len(self.cond_lon)), dtype=np.float32)

    def process_terrain(self):
        terrain = np.where(self.terrain < 0, 0, self.terrain)
        terrain = np.log1p(terrain)
        return ((terrain - np.mean(terrain)) / np.std(terrain))[None, :, :]

    def process_clip(self):
        return self.static_features

    def process_SZA(self, time):
        """Compute solar zenith angle (sin of elevation).

        Uses the vectorized torch implementation when available (~50x faster
        than the numba fallback), otherwise falls back to solar_elevation.
        The lat/lon tensors are cached on first call to avoid re-allocation.
        """
        if hasattr(self, '_sza_use_torch') and not self._sza_use_torch:
            return np.sin(np.radians(solar_elevation(self.cond_lon, self.cond_lat, time)))[None, :, :]

        try:
            if not hasattr(self, '_sza_use_torch'):
                self._sza_use_torch = True
                self._sza_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                self._sza_lat_t = torch.tensor(self.cond_lat, device=self._sza_device, dtype=torch.float32)
                self._sza_lon_t = torch.tensor(self.cond_lon, device=self._sza_device, dtype=torch.float32)

            if isinstance(time, (pd.Timestamp, np.datetime64)):
                dt = pd.to_datetime(time).to_pydatetime()
            else:
                dt = time

            alt_rad = solar_altitude_grid_torch(
                self._sza_lat_t, self._sza_lon_t, dt,
                device=self._sza_device, dtype=torch.float32)
            # solar_altitude_grid_torch returns elevation in radians
            sza = np.sin(alt_rad.cpu().numpy())
            return sza.astype(np.float32)[None, :, :]
        except Exception:
            # Fallback to numba version on any error
            self._sza_use_torch = False
            return np.sin(np.radians(solar_elevation(self.cond_lon, self.cond_lat, time)))[None, :, :]

    def process_lat(self, lats):
        return np.sin(np.radians(lats))[None, :, :]

    def process_lon(self, lons):
        return np.sin(np.radians(lons))[None, :, :], np.cos(np.radians(lons))[None, :, :]

    def extra_channel(self, time):
        if self.cond_opt == 'none':
            return self._static_cond_cache
        sza = self.process_SZA(time)
        if self._static_cond_cache.shape[0] == 0:
            return sza.astype(np.float32)
        return np.concatenate([sza, self._static_cond_cache], axis=0).astype(np.float32)

    def condition_gsj(self, time):    return self.extra_channel(time)
    def condition_clip(self, time):   return self.extra_channel(time)
    def condition_interp(self, time): return self.extra_channel(time)
    def condition_sza(self, time):    return self.extra_channel(time)
    def condition_none(self, time):   return self.extra_channel(time)


# =============================================================================
# Combined dataset classes  —  ★ OPT: bounded __getitem__ (max 10 retries)
# =============================================================================

plev_default_sat = [100000, 92500, 85000, 77500, 70000, 60000, 50000,
                    40000, 30000, 25000, 20000, 15000, 10000]

_MAX_GETITEM_RETRIES = 10


class dataset_ERA5_Hima_cache(MemoryCacheMixin, ERA5_dataset, Hima_dataset, condition_class):
    def __init__(self, var=['u', 'v', 'q', 't', 'z'], channel=np.arange(2, 10),
                 time=time_default, plev=plev_default_sat,
                 lat=np.arange(-59, 60.1), lon=np.arange(81, 200.1, 1),
                 cond_opt: Literal['gsj', 'interp', 'clip', 'sza', 'none'] = 'clip',
                 # mode tokens: 'f'(field-zscore), 'l'(lat-zscore), 'p'(point-zscore), 'log'(log-transform)
                 # supports combos like 'ffpfp' — one token per variable in order
                 ERA5_mode: str = 'fffpp',
                 Hima_mode: str = 'field'):
        ERA5_dataset.__init__(self, var, time, plev, lat, lon,
                              ERA5_mode=ERA5_mode)
        Hima_dataset.__init__(self, channel, time, lat, lon,
                              Hima_mode=Hima_mode)
        condition_class.__init__(self, lat, lon, cond_opt)
        self.var, self.channel, self.plev, self.time, self.lat, self.lon = \
            var, channel, plev, time, lat, lon
        self.C_ERA5 = [v + str(p) for v in self.var for p in self.plev]
        self.C_Hima = self.Hima_channel2
        self.C_want = self.C_ERA5 + self.C_Hima
        self.C      = self.C_want + self.C_cond
        self.zero_da = xr.DataArray(
            0., dims=['B', 'C', 'lat', 'lon'],
            coords={'B': [0], 'C': self.C_want, 'lat': self.lat, 'lon': self.lon})

    def _source_getitem(self, time, read_source=False):
        """Returns: dict {'x': np.ndarray(C, lat, lon), 'cond': np.ndarray(C_cond, lat, lon), 'time': int}"""
        ERA5_np = self.ERA5_getitem(time, read_source) if self.ERA5_var != [] \
                  else np.empty((0, len(self.lat), len(self.lon)), dtype=np.float32)
        Hima_np = self.Hima_getitem(time, read_source) if len(self.channel) \
                  else np.empty((0, len(self.lat), len(self.lon)), dtype=np.float32)
        cond    = self.extra_channel(time)
        x       = np.concatenate([ERA5_np, Hima_np], axis=0).astype(np.float32)
        return {'x': x, 'cond': cond.astype(np.float32), 'time': int(pd.Timestamp(time).timestamp())}

    def getxT(self, time):
        """Returns: dict {'x': np.ndarray(C, lat, lon), 'cond': np.ndarray(C_cond, lat, lon), 'time': int}"""
        x    = np.random.randn(len(self.C_want), len(self.lat), len(self.lon)).astype(np.float32)
        cond = self.extra_channel(time)
        return {'x': x, 'cond': cond.astype(np.float32), 'time': int(pd.Timestamp(time).timestamp())}

    def getda2(self, time, cut_cond=False, ndim=3, read_source=False):
        """Returns: xr.DataArray, shape (B, C, lat, lon) if ndim=4 else (C, lat, lon)"""
        return self.arr2da2(self.getitem(time, read_source)['x'], cut_cond=cut_cond, ndim=ndim)

    def getdda3(self, time, read_source=False):
        """Returns: tuple (ERA_dda3, None, Hima_dda3) of xr.DataArray"""
        return self.arr2dda3(self.getitem(time, read_source)['x'])

    def getda3(self, time, read_source=False):
        """Get single time data as da3 (normalized da3 with var/plev/channel dimensions)
        Returns: tuple (ERA_da3, None, Hima_da3) of xr.DataArray"""
        return self.arr2da3(self.getitem(time, read_source)['x'])

    def getitems(self, n):
        """Returns: dict {'x': np.ndarray(B, C, lat, lon), 'cond': np.ndarray(B, C_cond, lat, lon), 'time': list[int]}"""
        idxs = np.random.choice(len(self.time), size=n, replace=True) \
               if not isinstance(n, list) else n
        with Pool() as pool:
            results = pool.map(self.__getitem__, idxs)
        return {
            'x':    np.stack([r['x']    for r in results]),
            'cond': np.stack([r['cond'] for r in results]),
            'time': [r['time'] for r in results],
        }

    def __len__(self):
        """Returns: int"""
        return len(self.time)

    def _source_getitem_index(self, index):
        """Returns: dict {'x': np.ndarray, 'cond': np.ndarray, 'time': int}"""
        for attempt in range(_MAX_GETITEM_RETRIES):
            time   = self.time[(index + attempt) % len(self)]
            sample = self.getitem(time)
            if np.isfinite(sample['x']).all():
                return sample
            logger.warning(f'NaN detected at index {index} attempt {attempt}')
        logger.warning(f'{_MAX_GETITEM_RETRIES} consecutive NaN at index {index}, returning NaN')
        return {'x': np.full_like(sample['x'], np.nan), 'cond': sample['cond'], 'time': sample['time']}

    def get_dps_api(self, y_xarray):
        both_C   = [i for i in y_xarray.C.values   if i in self.C_want]
        both_lat = [i for i in y_xarray.lat.values  if i in self.lat]
        both_lon = [i for i in y_xarray.lon.values  if i in self.lon]
        y_dps    = y_xarray.sel(C=both_C, lat=both_lat, lon=both_lon)
        yfull    = self.zero_da.copy()
        yfull.loc[dict(C=both_C, lat=both_lat, lon=both_lon)] = y_dps
        ymask    = self.zero_da.copy()
        ymask.loc[dict(C=both_C, lat=both_lat, lon=both_lon)] = 1
        ymask    = xr.where(yfull.isnull(), 0, ymask)
        yfull    = xr.where(yfull.isnull(), 0, yfull)
        return yfull, ymask

    def arr2da2(self, arr, cut_cond=True, ndim=4):
        """Convert numpy array to da2 (DataArray with C dimension)
        Returns: xr.DataArray, shape (B, C, lat, lon) if ndim=4 else (C, lat, lon)"""
        arr = self.tonp(arr)
        if ndim == 4:
            arr = arr[None, ...] if arr.ndim == 3 else arr
            if not cut_cond:
                return xr.DataArray(arr, dims=['B', 'C', 'lat', 'lon'],
                                    coords={'B': np.arange(arr.shape[0]), 'C': self.C,
                                            'lat': self.lat, 'lon': self.lon})
            else:
                return xr.DataArray(arr[:, :len(self.C_want)], dims=['B', 'C', 'lat', 'lon'],
                                    coords={'B': np.arange(arr.shape[0]), 'C': self.C_want,
                                            'lat': self.lat, 'lon': self.lon})
        elif ndim == 3:
            if not cut_cond:
                return xr.DataArray(arr, dims=['C', 'lat', 'lon'],
                                    coords={'C': self.C, 'lat': self.lat, 'lon': self.lon})
            else:
                return xr.DataArray(arr[:len(self.C_want)], dims=['C', 'lat', 'lon'],
                                    coords={'C': self.C_want, 'lat': self.lat, 'lon': self.lon})
        else:
            raise ValueError(f"arr2da2: unexpected arr shape {arr.shape}")

    def split_da2(self, da2):
        """Split da2 into ERA5 and Hima parts
        Returns: tuple (da_ERA5, da_Hima) of xr.DataArray"""
        nera  = len(self.var) * len(self.plev)
        nhima = len(self.channel)
        da_ERA5 = da2[:, :nera, :, :]
        da_Hima = da2[:, nera:nera + nhima, :, :]
        da_ERA5['C'] = pd.MultiIndex.from_product([self.var, self.plev], names=['var', 'plev'])
        return da_ERA5, da_Hima

    def arr2dda3(self, arr):
        """Convert numpy array to dda3 (denormalized da3 with var/plev/channel dimensions)
        Returns: tuple (ERA_dda3, None, Hima_dda3) of xr.DataArray"""
        arr = self.tonp(arr)
        arr = arr[None, :, :, :] if arr.ndim == 3 else arr
        da2 = self.arr2da2(arr)
        ERA_da2, Hima_da2 = self.split_da2(da2)
        ERA_da3  = self.ERA5_da2_to_da3(ERA_da2)
        Hima_da3 = self.Hima_da2_to_da3(Hima_da2)
        return self.ERA5_denormalize(ERA_da3), None, self.Hima_denormalize(Hima_da3)

    def arr2da3(self, arr):
        """Convert numpy array to da3 (normalized da3 with var/plev/channel dimensions)
        Returns: tuple (ERA_da3, None, Hima_da3) of xr.DataArray"""
        arr = self.tonp(arr)
        arr = arr[None, :, :, :] if arr.ndim == 3 else arr
        da2 = self.arr2da2(arr)
        ERA_da2, Hima_da2 = self.split_da2(da2)
        ERA_da3 = self.ERA5_da2_to_da3(ERA_da2)
        Hima_da3 = self.Hima_da2_to_da3(Hima_da2)
        return ERA_da3, None, Hima_da3


class dataset_ERA5_GOES_cache(MemoryCacheMixin, ERA5_dataset, GOES_dataset, condition_class):
    def __init__(self, var=['u', 'v', 'q', 't', 'z'],
                 channel=[f'GOES{i}' for i in [8, 9, 10, 11, 13, 14, 15]],
                 time=time_default, plev=plev_default_sat,
                 lat=np.arange(-59, 60.1, 1),
                 lon=np.where((lon_ := np.arange(-135, -15.1, 1)) < 0, lon_ + 360, lon_),
                 cond_opt: Literal['gsj', 'interp', 'clip', 'sza', 'none'] = 'clip',
                 # mode tokens: 'f'(field-zscore), 'l'(lat-zscore), 'p'(point-zscore), 'log'(log-transform)
                 # supports combos like 'ffpfp' — one token per variable in order
                 ERA5_mode: str = 'fffpp',
                 GOES_mode: str = 'field'):
        ERA5_dataset.__init__(self, var, time, plev, lat, lon,
                              ERA5_mode=ERA5_mode)
        GOES_dataset.__init__(self, channel, time, lat, lon,
                              GOES_mode=GOES_mode)
        condition_class.__init__(self, lat, lon, cond_opt)
        self.time, self.var, self.channel, self.plev, self.lat, self.lon = \
            time, var, channel, plev, lat, lon
        self.C_ERA5 = [v + str(p) for v in self.var for p in self.plev]
        self.C_GOES = self.channel
        self.C_want = self.C_ERA5 + self.C_GOES
        self.C      = self.C_want + self.C_cond
        self.zero_da = xr.DataArray(
            0., dims=['B', 'C', 'lat', 'lon'],
            coords={'B': [0], 'C': self.C_want, 'lat': self.lat, 'lon': self.lon})

    # =========================================================================
    # Data Acquisition - Get arr/da2/dda3 from time or index
    # =========================================================================
    def _source_getitem(self, time, read_source=False):
        """Get single time data as numpy array dict
        Returns: dict {'x': np.ndarray(C, lat, lon), 'cond': np.ndarray(C_cond, lat, lon), 'time': int}"""
        ERA5_np = self.ERA5_getitem(time, read_source) if self.ERA5_var != [] \
                  else np.empty((0, len(self.lat), len(self.lon)), dtype=np.float32)
        GOES_np = self.GOES_getitem(time, read_source) if self.channel != [] \
                  else np.empty((0, len(self.lat), len(self.lon)), dtype=np.float32)
        cond    = self.extra_channel(time)
        x       = np.concatenate([ERA5_np, GOES_np], axis=0).astype(np.float32)
        return {'x': x, 'cond': cond.astype(np.float32), 'time': int(pd.Timestamp(time).timestamp())}

    def getxT(self, time):
        """Get random noise data as numpy array dict (for testing/placeholder)
        Returns: dict {'x': np.ndarray(C, lat, lon), 'cond': np.ndarray(C_cond, lat, lon), 'time': int}"""
        x    = np.random.randn(len(self.C_want), len(self.lat), len(self.lon)).astype(np.float32)
        cond = self.extra_channel(time)
        return {'x': x, 'cond': cond.astype(np.float32), 'time': int(pd.Timestamp(time).timestamp())}

    def getda2(self, time, cut_cond=False, ndim=4, read_source=False):
        """Get single time data as da2 (DataArray)
        Returns: xr.DataArray, shape (B, C, lat, lon) if ndim=4 else (C, lat, lon)"""
        return self.arr2da2(self.getitem(time, read_source)['x'], cut_cond=cut_cond, ndim=ndim)

    def getdda3(self, time, read_source=False):
        """Get single time data as dda3 (denormalized da3)
        Returns: tuple (ERA_dda3, None, GOES_dda3) of xr.DataArray"""
        return self.arr2dda3(self.getitem(time, read_source)['x'])

    def getda3(self, time, read_source=False):
        """Get single time data as da3 (normalized da3 with var/plev/channel dimensions)
        Returns: tuple (ERA_da3, None, GOES_da3) of xr.DataArray"""
        return self.arr2da3(self.getitem(time, read_source)['x'])

    def getitems(self, n):
        """Get multiple samples in parallel (for batch training)
        Returns: dict {'x': np.ndarray(B, C, lat, lon), 'cond': np.ndarray(B, C_cond, lat, lon), 'time': list[int]}"""
        idxs = np.random.choice(len(self.time), size=n, replace=True) \
               if not isinstance(n, list) else n
        with Pool() as pool:
            results = pool.map(self.__getitem__, idxs)
        return {
            'x':    np.stack([r['x']    for r in results]),
            'cond': np.stack([r['cond'] for r in results]),
            'time': [r['time'] for r in results],
        }

    def _source_getitem_index(self, index):
        """PyTorch dataset interface with NaN retry mechanism
        Returns: dict {'x': np.ndarray, 'cond': np.ndarray, 'time': int}"""
        for attempt in range(_MAX_GETITEM_RETRIES):
            time   = self.time[(index + attempt) % len(self)]
            sample = self.getitem(time)
            if np.isfinite(sample['x']).all():
                return sample
            logger.warning(f'NaN detected at index {index} attempt {attempt}')
        logger.warning(f'{_MAX_GETITEM_RETRIES} NaN consecutive at {index}, returning NaN')
        return {'x': np.full_like(sample['x'], np.nan), 'cond': sample['cond'], 'time': sample['time']}

    def __len__(self):
        """Return length of time series"""
        return len(self.time)



class dataset_ERA5_MSG_cache(MemoryCacheMixin, ERA5_dataset, MSG_dataset, condition_class):
    def __init__(self, var=['u', 'v', 'q', 't', 'z'],
                 channel=["IR_087", "IR_097", "IR_108", "IR_120",
                          "IR_134", "WV_062", "WV_073"],
                 time=time_default, plev=plev_default_sat,
                 lat=np.arange(-59, 60.1),
                 lon=np.where((lon_ := np.arange(-59, 60.1)) < 0, lon_ + 360, lon_),
                 cond_opt: Literal['gsj', 'interp', 'clip', 'sza', 'none'] = 'clip',
                 # mode tokens: 'f'(field-zscore), 'l'(lat-zscore), 'p'(point-zscore), 'log'(log-transform)
                 # supports combos like 'ffpfp' — one token per variable in order
                 ERA5_mode: str = 'fffpp',
                 MSG_mode: str = 'field'):
        ERA5_dataset.__init__(self, var, time, plev, lat, lon,
                              ERA5_mode=ERA5_mode)
        MSG_dataset.__init__(self, MSG_channel=channel, MSG_time=time,
                             MSG_lat=lat, MSG_lon=lon, MSG_mode=MSG_mode)
        condition_class.__init__(self, lat, lon, cond_opt)
        self.time, self.var, self.channel, self.plev, self.lat, self.lon = \
            time, var, channel, plev, lat, lon
        self.C_ERA5 = [v + str(p) for v in self.var for p in self.plev]
        self.C_MSG  = self.channel
        self.C_want = self.C_ERA5 + self.C_MSG
        self.C      = self.C_want + self.C_cond
        self.zero_da = xr.DataArray(
            0., dims=['B', 'C', 'lat', 'lon'],
            coords={'B': [0], 'C': self.C_want, 'lat': self.lat, 'lon': self.lon})

    # =========================================================================
    # Data Acquisition - Get arr/da2/dda3 from time or index
    # =========================================================================
    def _source_getitem(self, time, read_source=False):
        """Get single time data as numpy array dict
        Returns: dict {'x': np.ndarray(C, lat, lon), 'cond': np.ndarray(C_cond, lat, lon), 'time': int}"""
        ERA5_np = self.ERA5_getitem(time, read_source) if self.ERA5_var != [] \
                  else np.empty((0, len(self.lat), len(self.lon)), dtype=np.float32)
        MSG_np  = self.MSG_getitem(time, read_source) if self.channel != [] \
                  else np.empty((0, len(self.lat), len(self.lon)), dtype=np.float32)
        cond    = self.extra_channel(time)
        x       = np.concatenate([ERA5_np, MSG_np], axis=0).astype(np.float32)
        return {'x': x, 'cond': cond.astype(np.float32), 'time': int(pd.Timestamp(time).timestamp())}

    def getxT(self, time):
        """Get random noise data as numpy array dict (for testing/placeholder)
        Returns: dict {'x': np.ndarray(C, lat, lon), 'cond': np.ndarray(C_cond, lat, lon), 'time': int}"""
        x    = np.random.randn(len(self.C_want), len(self.lat), len(self.lon)).astype(np.float32)
        cond = self.extra_channel(time)
        return {'x': x, 'cond': cond.astype(np.float32), 'time': int(pd.Timestamp(time).timestamp())}

    def getda2(self, time, cut_cond=False, ndim=3, read_source=False):
        """Get single time data as da2 (DataArray)
        Returns: xr.DataArray, shape (B, C, lat, lon) if ndim=4 else (C, lat, lon)"""
        return self.arr2da2(self.getitem(time, read_source)['x'], cut_cond=cut_cond, ndim=ndim)

    def getdda3(self, time, read_source=False):
        """Get single time data as dda3 (denormalized da3)
        Returns: tuple (ERA_dda3, None, MSG_dda3) of xr.DataArray"""
        return self.arr2dda3(self.getitem(time, read_source)['x'])

    def getda3(self, time, read_source=False):
        """Get single time data as da3 (normalized da3 with var/plev/channel dimensions)
        Returns: tuple (ERA_da3, None, MSG_da3) of xr.DataArray"""
        return self.arr2da3(self.getitem(time, read_source)['x'])

    def getitems(self, n):
        """Get multiple samples in parallel (for batch training)
        Returns: dict {'x': np.ndarray(B, C, lat, lon), 'cond': np.ndarray(B, C_cond, lat, lon), 'time': list[int]}"""
        idxs = np.random.choice(len(self.time), size=n, replace=True) \
               if not isinstance(n, list) else n
        with Pool() as pool:
            results = pool.map(self.__getitem__, idxs)
        return {
            'x':    np.stack([r['x']    for r in results]),
            'cond': np.stack([r['cond'] for r in results]),
            'time': [r['time'] for r in results],
        }

    def _source_getitem_index(self, index):
        """PyTorch dataset interface with NaN retry mechanism
        Returns: dict {'x': np.ndarray, 'cond': np.ndarray, 'time': int}"""
        for attempt in range(_MAX_GETITEM_RETRIES):
            time   = self.time[(index + attempt) % len(self)]
            sample = self.getitem(time)
            if np.isfinite(sample['x']).all():
                return sample
            logger.warning(f'NaN detected at index {index} attempt {attempt}')
        logger.warning(f'{_MAX_GETITEM_RETRIES} NaN consecutive at {index}, returning NaN')
        return {'x': np.full_like(sample['x'], np.nan), 'cond': sample['cond'], 'time': sample['time']}

    def __len__(self):
        """Return length of time series"""
        return len(self.time)

    # =========================================================================
    # Format Conversion - Convert between arr/da2/dda3
    # =========================================================================
    def arr2da2(self, arr, cut_cond=True, ndim=4):
        """Convert numpy array to da2 (DataArray with C dimension)
        Returns: xr.DataArray, shape (B, C, lat, lon) if ndim=4 else (C, lat, lon)"""
        arr = self.tonp(arr)
        if ndim == 4:
            arr  = arr[None, ...] if arr.ndim == 3 else arr
            C    = self.C_want if cut_cond else self.C
            data = arr[:, :len(self.C_want)] if cut_cond else arr
            return xr.DataArray(data, dims=['B', 'C', 'lat', 'lon'],
                                coords={'B': np.arange(data.shape[0]), 'C': C,
                                        'lat': self.lat, 'lon': self.lon})
        elif ndim == 3:
            C    = self.C_want if cut_cond else self.C
            data = arr[:len(self.C_want)] if cut_cond else arr
            return xr.DataArray(data, dims=['C', 'lat', 'lon'],
                                coords={'C': C, 'lat': self.lat, 'lon': self.lon})

    def da22dda3(self, da2):
        """Convert da2 to dda3 (denormalized da3) - wrapper of arr2dda3
        Returns: tuple (ERA_dda3, None, MSG_dda3) of xr.DataArray"""
        return self.arr2dda3(da2.values)

    def split_da2(self, da2):
        """Split da2 into ERA5 and MSG parts
        Returns: tuple (da_ERA5, da_MSG) of xr.DataArray"""
        nera = len(self.var) * len(self.plev)
        nmsg = len(self.channel)
        da_ERA5 = da2[:, :nera, :, :]
        da_MSG  = da2[:, nera:nera + nmsg, :, :]
        da_ERA5['C'] = pd.MultiIndex.from_product([self.var, self.plev], names=['var', 'plev'])
        return da_ERA5, da_MSG

    def arr2dda3(self, arr):
        """Convert numpy array to dda3 (denormalized da3 with var and plev dimensions)
        Returns: tuple (ERA_dda3, None, MSG_dda3) of xr.DataArray"""
        arr = self.tonp(arr)
        arr = arr[None, :, :, :] if arr.ndim == 3 else arr
        da2 = self.arr2da2(arr)
        ERA_da2, MSG_da2   = self.split_da2(da2)
        ERA_da3, MSG_da3   = self.ERA5_da2_to_da3(ERA_da2), self.MSG_da2_to_da3(MSG_da2)
        ERA_dda3, MSG_dda3 = self.ERA5_denormalize(ERA_da3), self.MSG_denormalize(MSG_da3)
        return ERA_dda3, None, MSG_dda3

    def arr2da3(self, arr):
        """Convert numpy array to da3 (normalized da3 with var/plev/channel dimensions)
        Returns: tuple (ERA_da3, None, MSG_da3) of xr.DataArray"""
        arr = self.tonp(arr)
        arr = arr[None, :, :, :] if arr.ndim == 3 else arr
        da2 = self.arr2da2(arr)
        ERA_da2, MSG_da2 = self.split_da2(da2)
        ERA_da3 = self.ERA5_da2_to_da3(ERA_da2)
        MSG_da3 = self.MSG_da2_to_da3(MSG_da2)
        return ERA_da3, None, MSG_da3

    # =========================================================================
    # DPS Helper - Prepare observation for DPS algorithm
    # =========================================================================
    def get_dps_api(self, da2):
        """
        Prepare da2 observation for DPS algorithm.
        
        Args:
            da2: xr.DataArray with dims (B, C, lat, lon) or (C, lat, lon)
        
        Returns:
            yfull: filled observation with same shape as zero_da
            ymask: mask indicating valid observation points
        """
        both_C   = [i for i in da2.C.values   if i in self.C_want]
        both_lat = [i for i in da2.lat.values  if i in self.lat]
        both_lon = [i for i in da2.lon.values  if i in self.lon]
        y_dps    = da2.sel(C=both_C, lat=both_lat, lon=both_lon)
        yfull    = self.zero_da.copy()
        yfull.loc[dict(C=both_C, lat=both_lat, lon=both_lon)] = y_dps
        ymask    = self.zero_da.copy()
        ymask.loc[dict(C=both_C, lat=both_lat, lon=both_lon)] = 1
        ymask    = xr.where(yfull.isnull(), 0, ymask)
        yfull    = xr.where(yfull.isnull(), 0, yfull)
        return yfull, ymask


class dataset_ERA5_cache(MemoryCacheMixin, ERA5_dataset, condition_class):
    def __init__(self, var=['u', 'v', 'q', 't', 'z'], time=time_default,
                 plev=[85000, 82500, 80000, 77500, 75000, 70000, 65000, 60000],
                 lat=np.arange(-89, 90.1, 1), lon=np.arange(0, 360),
                 cond_opt: Literal['gsj', 'interp', 'clip', 'sza', 'none'] = 'gsj',
                 # mode tokens: 'f'(field-zscore), 'l'(lat-zscore), 'p'(point-zscore), 'log'(log-transform)
                 # supports combos like 'ffpfp' — one token per variable in order
                 mode: str = 'fffpp'):
        ERA5_dataset.__init__(self, var, time, plev, lat, lon,
                              ERA5_mode=mode)
        condition_class.__init__(self, lat, lon, cond_opt=cond_opt)
        self.var, self.time, self.plev, self.lat, self.lon = var, time, plev, lat, lon
        self.C_ERA5 = [v + str(p) for v in self.var for p in self.plev]
        self.C_want = self.C_ERA5
        self.C      = self.C_want + self.C_cond
        self.zero_da = xr.DataArray(
            0., dims=['B', 'C', 'lat', 'lon'],
            coords={'B': [0], 'C': self.C_want, 'lat': self.lat, 'lon': self.lon})

    # =========================================================================
    # Data Acquisition - Get arr/da2/dda3 from time or index
    # =========================================================================
    def _source_getitem(self, time, read_source=False):
        """Get single time data as numpy array dict
        Returns: dict {'x': np.ndarray(C, lat, lon), 'cond': np.ndarray(C_cond, lat, lon), 'time': int}"""
        ERA5_np = self.ERA5_getitem(time, read_source)
        cond    = self.extra_channel(time)
        return {'x': ERA5_np.astype(np.float32), 'cond': cond.astype(np.float32), 'time': int(pd.Timestamp(time).timestamp())}

    def getxT(self, time):
        """Get random noise data as numpy array dict (for testing/placeholder)
        Returns: dict {'x': np.ndarray(C, lat, lon), 'cond': np.ndarray(C_cond, lat, lon), 'time': int}"""
        x    = np.random.randn(len(self.C_want), len(self.lat), len(self.lon)).astype(np.float32)
        cond = self.extra_channel(time)
        return {'x': x, 'cond': cond.astype(np.float32), 'time': int(pd.Timestamp(time).timestamp())}

    def getda2(self, time, cut_cond=False, ndim=4, read_source=False):
        """Get single time data as da2 (DataArray)
        Returns: xr.DataArray, shape (B, C, lat, lon) if ndim=4 else (C, lat, lon)"""
        return self.arr2da2(self.getitem(time, read_source)['x'], cut_cond=cut_cond, ndim=ndim)

    def getdda3(self, time, read_source=False):
        """Get single time data as dda3 (denormalized da3)
        Returns: tuple (ERA_dda3, None, None) of xr.DataArray"""
        return self.arr2dda3(self.getitem(time, read_source)['x'])

    def getda3(self, time, read_source=False):
        """Get single time data as da3 (normalized da3 with var and plev dimensions)
        Returns: tuple (ERA_da3, None, None) of xr.DataArray"""
        return self.arr2da3(self.getitem(time, read_source)['x'])

    def getitems(self, n):
        """Get multiple samples in parallel (for batch training)
        Returns: dict {'x': np.ndarray(B, C, lat, lon), 'cond': np.ndarray(B, C_cond, lat, lon), 'time': list[int]}"""
        idxs = np.random.choice(len(self.time), size=n, replace=True) \
               if not isinstance(n, list) else n
        with Pool() as pool:
            results = pool.map(self.__getitem__, idxs)
        return {
            'x':    np.stack([r['x']    for r in results]),
            'cond': np.stack([r['cond'] for r in results]),
            'time': [r['time'] for r in results],
        }

    def _source_getitem_index(self, index):
        """PyTorch dataset interface with NaN retry mechanism
        Returns: dict {'x': np.ndarray, 'cond': np.ndarray, 'time': int}"""
        for attempt in range(_MAX_GETITEM_RETRIES):
            time   = self.time[(index + attempt) % len(self)]
            sample = self.getitem(time)
            if np.isfinite(sample['x']).all():
                return sample
            logger.warning(f'NaN detected at index {index} attempt {attempt}')
        logger.warning(f'{_MAX_GETITEM_RETRIES} NaN consecutive at {index}, returning NaN')
        return {'x': np.full_like(sample['x'], np.nan), 'cond': sample['cond'], 'time': sample['time']}

    def __len__(self):
        """Return length of time series"""
        return len(self.time)

    # =========================================================================
    # Format Conversion - Convert between arr/da2/dda3
    # =========================================================================
    def arr2da2(self, arr, cut_cond=True, ndim=4):
        """Convert numpy array to da2 (DataArray with C dimension)
        Returns: xr.DataArray, shape (B, C, lat, lon) if ndim=4 else (C, lat, lon)"""
        arr = self.tonp(arr)
        if ndim == 4:
            arr  = arr[None, ...] if arr.ndim == 3 else arr
            C    = self.C_want if cut_cond else self.C
            data = arr[:, :len(self.C_want)] if cut_cond else arr
            return xr.DataArray(data, dims=['B', 'C', 'lat', 'lon'],
                                coords={'B': np.arange(data.shape[0]), 'C': C,
                                        'lat': self.lat, 'lon': self.lon})
        elif ndim == 3:
            C    = self.C_want if cut_cond else self.C
            data = arr[:len(self.C_want)] if cut_cond else arr
            return xr.DataArray(data, dims=['C', 'lat', 'lon'],
                                coords={'C': C, 'lat': self.lat, 'lon': self.lon})
        return None

    def da22dda3(self, da2):
        """Convert da2 to dda3 (denormalized da3) - wrapper of arr2dda3
        Returns: tuple (ERA_dda3, None, None) of xr.DataArray"""
        return self.arr2dda3(da2.values)

    def split_da2(self, da):
        """Split da2 into ERA5 part
        Returns: xr.DataArray"""
        nera    = len(self.var) * len(self.plev)
        da_ERA5 = da[:, :nera, :, :]
        da_ERA5['C'] = pd.MultiIndex.from_product([self.var, self.plev], names=['var', 'plev'])
        return da_ERA5

    def arr2dda3(self, arr):
        """Convert numpy array to dda3 (denormalized da3 with var and plev dimensions)
        Returns: tuple (ERA_dda3, None, None) of xr.DataArray"""
        arr = self.tonp(arr)
        arr = arr[None, :, :, :] if arr.ndim == 3 else arr
        da2     = self.arr2da2(arr)
        ERA_da2 = self.split_da2(da2)
        ERA_da3 = self.ERA5_da2_to_da3(ERA_da2)
        return self.ERA5_denormalize(ERA_da3), None, None

    def arr2da3(self, arr):
        """Convert numpy array to da3 (normalized da3 with var and plev dimensions)
        Returns: tuple (ERA_da3, None, None) of xr.DataArray"""
        arr = self.tonp(arr)
        arr = arr[None, :, :, :] if arr.ndim == 3 else arr
        da2 = self.arr2da2(arr)
        ERA_da2 = self.split_da2(da2)
        ERA_da3 = self.ERA5_da2_to_da3(ERA_da2)
        return ERA_da3, None, None

    # =========================================================================
    # DPS Helper - Prepare observation for DPS algorithm
    # =========================================================================
    def get_dps_api(self, da2):
        """
        Prepare da2 observation for DPS algorithm.
        
        Args:
            da2: xr.DataArray with dims (B, C, lat, lon) or (C, lat, lon)
        
        Returns:
            yfull: filled observation with same shape as zero_da
            ymask: mask indicating valid observation points
        """
        both_C   = [i for i in da2.C.values   if i in self.C_want]
        both_lat = [i for i in da2.lat.values  if i in self.lat]
        both_lon = [i for i in da2.lon.values  if i in self.lon]
        y_dps    = da2.sel(C=both_C, lat=both_lat, lon=both_lon)
        yfull    = self.zero_da.copy()
        yfull.loc[dict(C=both_C, lat=both_lat, lon=both_lon)] = y_dps
        ymask    = self.zero_da.copy()
        ymask.loc[dict(C=both_C, lat=both_lat, lon=both_lon)] = 1
        ymask    = xr.where(yfull.isnull(), 0, ymask)
        yfull    = xr.where(yfull.isnull(), 0, yfull)
        return yfull, ymask


class dataset_ERA5_surface_cache(MemoryCacheMixin, ERA5_dataset, ERA5s_dataset, condition_class):
    """
    Combined ERA5 atmospheric + surface dataset.

    Parameters
    ----------
    ERA5_var : list[str]
        Atmospheric variables to load (e.g. ['u','v','t','q','z']).
    ERA5s_var : list[str]
        Surface variables to load (e.g. ['sp']).
        Pass an empty list ``[]`` if no surface variables are needed.
        Do NOT pass ``None`` — ERA5s_dataset asserts ``isinstance(list)``.
    plev, lat, lon, cond_opt, mode, use_cache, time :
        Standard dataset parameters.
    """
    def __init__(self, ERA5_var=['u', 'v', 'q', 't', 'z'],
                 ERA5s_var=['sp'], time=time_default,
                 plev=[100000, 97500, 95000, 92500, 90000, 87500, 85000, 82500],
                 lat=np.arange(-89, 90.1), lon=np.arange(0, 360),
                 cond_opt: Literal['gsj', 'interp', 'clip', 'sza', 'none'] = 'clip',
                 ERA5_mode: str = 'fffpp',
                 ERA5s_mode: str = 'p', statics_grid_only: bool = False):
        ERA5_dataset.__init__(self, ERA5_var, time, plev, lat, lon,
                              ERA5_mode=ERA5_mode, statics_grid_only=statics_grid_only)
        ERA5s_dataset.__init__(self, ERA5s_var, time, lat, lon,
                               ERA5s_mode=ERA5s_mode, statics_grid_only=statics_grid_only)
        condition_class.__init__(self, lat, lon, cond_opt=cond_opt)
        self.var  = ERA5_var + ERA5s_var
        self.time, self.plev, self.lat, self.lon = time, plev, lat, lon
        self.C_ERA5  = [v + str(p) for v in ERA5_var for p in self.plev]
        self.C_ERA5s = ERA5s_var
        self.C_want  = self.C_ERA5 + self.C_ERA5s
        self.C       = self.C_want + self.C_cond
        self.zero_da = xr.DataArray(
            0., dims=['B', 'C', 'lat', 'lon'],
            coords={'B': [0], 'C': self.C_want, 'lat': self.lat, 'lon': self.lon})

    # =========================================================================
    # Data Acquisition - Get arr/da2/dda3 from time or index
    # =========================================================================

    def _source_getitem(self, time, read_source=False):
        """Get single time data as numpy array dict
        Returns: dict {'x': np.ndarray(C, lat, lon), 'cond': np.ndarray(C_cond, lat, lon), 'time': int}"""
        ERA5_np  = self.ERA5_getitem(time, read_source) if self.ERA5_var != [] \
                   else np.empty((0, len(self.lat), len(self.lon)), dtype=np.float32)
        ERA5s_np = self.ERA5s_getitem(time, read_source) if self.ERA5s_var != [] \
                   else np.empty((0, len(self.lat), len(self.lon)), dtype=np.float32)
        cond     = self.extra_channel(time)
        x        = np.concatenate([ERA5_np, ERA5s_np], axis=0).astype(np.float32)
        return {'x': x, 'cond': cond.astype(np.float32), 'time': int(pd.Timestamp(time).timestamp())}

    def getxT(self, time):
        """Get random noise data as numpy array dict (for testing/placeholder)
        Returns: dict {'x': np.ndarray(C, lat, lon), 'cond': np.ndarray(C_cond, lat, lon), 'time': int}"""
        x    = np.random.randn(len(self.C_want), len(self.lat), len(self.lon)).astype(np.float32)
        cond = self.extra_channel(time)
        return {'x': x, 'cond': cond.astype(np.float32), 'time': int(pd.Timestamp(time).timestamp())}

    def getda2(self, time, cut_cond=True, ndim=3, read_source=False):
        """Get single time data as da2 (DataArray)
        Returns: xr.DataArray, shape (B, C, lat, lon) if ndim=4 else (C, lat, lon)"""
        return self.arr2da2(self.getitem(time, read_source)['x'], cut_cond=cut_cond, ndim=ndim)

    def getdda3(self, time, read_source=False):
        """Get single time data as dda3 (denormalized da3)
        Returns: tuple (ERA_dda3, ERAs_dda3, None) of xr.DataArray"""
        return self.arr2dda3(self.getitem(time, read_source)['x'])

    def getda3(self, time, read_source=False):
        """Get single time data as da3 (normalized da3 with var/plev dimensions)
        Returns: tuple (ERA_da3, ERAs_da3, None) of xr.DataArray"""
        return self.arr2da3(self.getitem(time, read_source)['x'])

    def getitems(self, n):
        """Get multiple samples in parallel (for batch training)
        Returns: dict {'x': np.ndarray(B, C, lat, lon), 'cond': np.ndarray(B, C_cond, lat, lon), 'time': list[int]}"""
        idxs = np.random.choice(len(self.time), size=n, replace=True) \
               if not isinstance(n, list) else n
        with Pool() as pool:
            results = pool.map(self.__getitem__, idxs)
        return {
            'x':    np.stack([r['x']    for r in results]),
            'cond': np.stack([r['cond'] for r in results]),
            'time': [r['time'] for r in results],
        }

    def _source_getitem_index(self, index):
        """PyTorch dataset interface with NaN retry mechanism
        Returns: dict {'x': np.ndarray, 'cond': np.ndarray, 'time': int}"""
        for attempt in range(_MAX_GETITEM_RETRIES):
            time   = self.time[(index + attempt) % len(self)]
            sample = self.getitem(time)
            if np.isfinite(sample['x']).all():
                return sample
            logger.warning(f'NaN detected at index {index} attempt {attempt}')
        logger.warning(f'{_MAX_GETITEM_RETRIES} NaN consecutive at {index}, returning NaN')
        return {'x': np.full_like(sample['x'], np.nan), 'cond': sample['cond'], 'time': sample['time']}

    def __len__(self):
        """Return length of time series"""
        return len(self.time)

    # =========================================================================
    # Format Conversion - Convert between arr/da2/dda3
    # =========================================================================
    def arr2da2(self, arr, cut_cond=True, ndim=4):
        """Convert numpy array to da2 (DataArray with C dimension)
        Returns: xr.DataArray, shape (B, C, lat, lon) if ndim=4 else (C, lat, lon)"""
        arr = self.tonp(arr)
        if ndim == 4:
            arr  = arr[None, :, :, :] if arr.ndim == 3 else arr
            C    = self.C_want if cut_cond else self.C
            data = arr[:, :len(self.C_want), :, :] if cut_cond else arr
            return xr.DataArray(data, dims=['B', 'C', 'lat', 'lon'],
                                coords={'B': np.arange(data.shape[0]), 'C': C,
                                        'lat': self.lat, 'lon': self.lon})
        elif ndim == 3:
            C    = self.C_want if cut_cond else self.C
            data = arr[:len(self.C_want), :, :] if cut_cond else arr
            return xr.DataArray(data, dims=['C', 'lat', 'lon'],
                                coords={'C': C, 'lat': self.lat, 'lon': self.lon})
        return None

    def da22dda3(self, da2):
        """Convert da2 to dda3 (denormalized da3) - wrapper of arr2dda3
        Returns: tuple (ERA_dda3, ERAs_dda3, None) of xr.DataArray"""
        return self.arr2dda3(da2.values)

    def split_da2(self, da):
        """Split da2 into ERA5 and ERA5s parts
        Returns: tuple (da_ERA5, da_ERA5s) of xr.DataArray"""
        nera    = len(self.ERA5_var) * len(self.plev)
        nera_s  = nera + len(self.ERA5s_var)
        da_ERA5  = da[:, :nera, :, :]
        da_ERA5s = da[:, nera:nera_s, :, :]
        da_ERA5['C'] = pd.MultiIndex.from_product([self.ERA5_var, self.plev],
                                                   names=['var', 'plev'])
        return da_ERA5, da_ERA5s

    def arr2dda3(self, arr):
        """Convert numpy array to dda3 (denormalized da3 with var and plev dimensions)
        Returns: tuple (ERA_dda3, ERAs_dda3, None) of xr.DataArray"""
        arr = self.tonp(arr)
        arr = arr[None, :, :, :] if arr.ndim == 3 else arr
        da2          = self.arr2da2(arr)
        ERA_da2, ERAs_da2 = self.split_da2(da2)
        ERA_da3      = self.ERA5_da2_to_da3(ERA_da2)
        ERA_dda3     = self.ERA5_denormalize(ERA_da3)
        ERAs_da3     = self.ERA5s_da2_to_da3(ERAs_da2)
        ERAs_dda3    = self.ERA5s_denormalize(ERAs_da3) if ERAs_da3.size != 0 else ERAs_da3
        return ERA_dda3, ERAs_dda3, None

    def arr2da3(self, arr):
        """Convert numpy array to da3 (normalized da3 with var/plev dimensions)
        Returns: tuple (ERA_da3, ERAs_da3, None) of xr.DataArray"""
        arr = self.tonp(arr)
        arr = arr[None, :, :, :] if arr.ndim == 3 else arr
        da2 = self.arr2da2(arr)
        ERA_da2, ERAs_da2 = self.split_da2(da2)
        ERA_da3 = self.ERA5_da2_to_da3(ERA_da2)
        ERAs_da3 = self.ERA5s_da2_to_da3(ERAs_da2)
        return ERA_da3, ERAs_da3, None

    # =========================================================================
    # DPS Helper - Prepare observation for DPS algorithm
    # =========================================================================
    def get_dps_api(self, da2):
        """
        Prepare da2 observation for DPS algorithm.
        
        Args:
            da2: xr.DataArray with dims (B, C, lat, lon) or (C, lat, lon)
        
        Returns:
            yfull: filled observation with same shape as zero_da
            ymask: mask indicating valid observation points
        """
        both_C   = [i for i in da2.C.values   if i in self.C_want]
        both_lat = [i for i in da2.lat.values  if i in self.lat]
        both_lon = [i for i in da2.lon.values  if i in self.lon]
        y_dps    = da2.sel(C=both_C, lat=both_lat, lon=both_lon)
        yfull    = self.zero_da.copy()
        yfull.loc[dict(C=both_C, lat=both_lat, lon=both_lon)] = y_dps
        ymask    = self.zero_da.copy()
        ymask.loc[dict(C=both_C, lat=both_lat, lon=both_lon)] = 1
        ymask    = xr.where(yfull.isnull(), 0, ymask)
        yfull    = xr.where(yfull.isnull(), 0, yfull)
        return yfull, ymask



# =============================================================================
# surface_dataloader  (unchanged)
# =============================================================================

class surface_dataloader:
    def __init__(self, time=pd.date_range(start='201501100000',
                                          end='202301010100', freq='h')):
        self.data_dir          = Path(os.environ.get('DDSA_SURFACE_ROOT', str(Path.home() / '.cache' / 'ddsa' / 'surface_data')))
        self.time              = time
        self.input_timedeltas  = [pd.Timedelta(days=-1 * i) for i in range(8)]
        self.truth_timedeltas  = [pd.Timedelta(days=30 * i) for i in range(1, 11)]

    def t2name(self, t):
        return self.data_dir / f"Surface_{t.year}_{t.month:02d}_{t.day:02d}_{t.hour:02d}.pkl"

    def getitem(self, t=pd.Timestamp('202101010000'), mode='norm'):
        pkl  = load_pickle(self.t2name(t))
        norm = pkl['data'][[-1], :-1].astype(np.float32)
        mean, std = pkl['statistics']['sea_surface_temperature']
        ori  = norm * std + mean
        if mode == 'norm': return norm
        if mode == 'mean': return mean
        if mode == 'std':  return std
        if mode == 'ori':  return ori

    def __getitem__(self, i):
        t0  = self.time[i]
        inn = np.concatenate([self.getitem(t0 + dt) for dt in self.input_timedeltas],  axis=0)
        out = np.concatenate([self.getitem(t0 + dt) for dt in self.truth_timedeltas],  axis=0)
        return inn, out

    def __len__(self):
        return len(self.time)
