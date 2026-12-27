''' 几种nc格式的转换 dda3 -> h2 -> full_h2 -> dda3 '''
import xarray as xr 
import pandas as pd 
from typing import Literal 
from utils.path import time2path
from ddsa_shared.gsj_logger import logger
import numpy as np 
from ddsa_shared.config import c
from ddsa_shared.gsj_dataloader import dataset_ERA5_surface_cache
from pathlib import Path
from ddsa_shared.gsj_diffusion import SDE
from ddsa_shared.config import c
import torch
import requests
import os 


class Nc(dataset_ERA5_surface_cache):
    ''' 
    NC格式转换类，支持以下格式转换：
    Real World types: ori, era5, h2, h0
    Diffusion Types:  da2, dda3
    
    主要功能：
    1. 各种格式(ori, era5, h2)与dda3格式之间的双向转换
    2. era5与h2格式之间的转换
    3. 统一接口获取各种格式的数据
    4. 支持转换为da2格式（用于diffusion模型）
    
    继承 dataset_ERA5_surface_cache 以获得完整的数据加载和处理能力
    '''
    def __init__(self, 
                 var=c.var, 
                 vars=c.vars,
                 plev=[
                     100000, 97500, 95000, 92500, 90000, 87500, 85000, 82500, 80000, 77500,
                     75000, 70000, 65000, 60000, 55000, 50000, 45000, 40000, 35000, 30000,
                     25000, 22500, 20000, 17500, 15000, 12500, 10000
                 ],
                 lat=c.lat if hasattr(c, 'lat') else np.arange(-89, 91, 1),
                 lon=c.lon if hasattr(c, 'lon') else np.arange(0, 360, 1),
                 time=None,
                 ERA5_mode='fffpp',
                 workdir=None,
                 pathmode='oper',
                 statics_grid_only=True):
        '''
        Args:
            var: 高空变量列表
            vars: 地表变量列表
            plev: 气压层列表（单位Pa）
            lat: 纬度坐标
            lon: 经度坐标
            time: 时间范围，默认为None（使用c.time）
            ERA5_mode: 归一化模式 ('field', 'lat', 'lon', 'point')
            workdir: 数据文件所在目录，如果为None则使用c.workdir
        '''
        # 使用c的时间范围作为默认值
        if time is None:
            time = c.time if hasattr(c, 'time') else pd.date_range('2016-01-01', '2024-12-30', freq='H')
        
        # 兼容性转换：旧版模式名 -> 新版 per-variable 模式字符串
        mode_map = {'field': 'f', 'lat': 'l', 'lon': 'l', 'point': 'p'}
        if ERA5_mode in mode_map:
            ERA5_mode = mode_map[ERA5_mode] * len(var)
        
        # 初始化 dataset_ERA5_surface_cache
        dataset_ERA5_surface_cache.__init__(
            self,
            ERA5_var=var,
            ERA5s_var=vars,
            time=time,
            plev=plev,
            lat=lat,
            lon=lon,
            cond_opt='clip',
            ERA5_mode=ERA5_mode,
            statics_grid_only=statics_grid_only
        )

        self.var = var 
        self.vars = vars 
        self.plev = plev
        self.lat = lat
        self.lon = lon
        self.workdir = workdir if workdir is not None else (c.workdir if hasattr(c, 'workdir') else Path('.'))
        self.pathmode = pathmode
        with xr.open_dataset(c.statics_dir/'era5_zs.nc') as ds:
            self.era5_zs = ds.zs.load()
        
        # IFS dataset initialization (lazy loading)
        self._ifs_dataset = None
    
    def dda3toera5(self, plev_dda3, surface_dda3, time: pd.Timestamp):
        ''' 
        dda3格式转回era5格式
        
        Args:
            plev_dda3: 包含 ['u','v','t','q','z'] 变量，维度为 (B, var, plev, lat, lon)
            surface_dda3: 包含 ['sp'] 变量，维度为 (B, var, lat, lon)
            time: pd.Timestamp 或 pd.DatetimeIndex，用于替换B维度
        Returns:
            era5格式的xarray Dataset
        '''
        # 将B维度重命名为time，并设置坐标值
        plev_dda3 = plev_dda3.rename({'B': 'time'})
        plev_dda3 = plev_dda3.assign_coords(time=[time] if not hasattr(time, '__iter__') else time)
        
        surface_dda3 = surface_dda3.rename({'B': 'time'})
        surface_dda3 = surface_dda3.assign_coords(time=[time] if not hasattr(time, '__iter__') else time)
        # 将plev从array转回Dataset
        plev_ds = plev_dda3.to_dataset(dim='var')
        # 将surface从array转回Dataset
        surface_ds = surface_dda3.to_dataset(dim='var')
        # 合并plev和surface
        era5 = xr.merge([plev_ds, surface_ds])
        # 转换维度名称
        era5 = era5.rename({'lon': 'longitude', 'lat': 'latitude', 'plev': 'pressure_level', 'time': 'valid_time'})
        # 气压层从Pa转回hPa
        era5['pressure_level'] = era5.pressure_level / 100
        # 气压层也是降序
        era5 = era5.sortby('pressure_level', ascending=False)
        # 按纬度降序排列（era5原始格式是降序）
        era5 = era5.sortby('latitude', ascending=False)
        era5['zs'] = self.era5_zs
        return era5
    
    def getera5(self, time: pd.Timestamp) -> xr.Dataset:
        '''
        获取era5格式的数据
        
        Args:
            time: 时间戳
        Returns:
            era5格式的xarray Dataset
        '''
        return xr.open_dataset(time2path(time, 'era5', self.workdir, self.pathmode))
    
    def _fix_h2_time_units(self, ds: xr.Dataset) -> xr.Dataset:
        """修复 GMCORE h2 文件中的非标准时间 units 格式（下划线 -> 冒号）"""
        if 'time' in ds.coords and 'units' in ds.time.attrs:
            units = ds.time.attrs['units']
            if 'since' in units and '_' in units:
                ds.time.attrs['units'] = units.replace('_', ':')
                try:
                    tmp_ds = ds.time.to_dataset(name='_tmp')
                    tmp_ds = xr.decode_cf(tmp_ds)
                    ds['time'] = tmp_ds['_tmp']
                except Exception as e:
                    logger.warning(f'[_fix_h2_time_units] 手动 decode time 失败: {e}')
        return ds

    def geth2(self, init: pd.Timestamp) -> xr.Dataset:
        '''
        获取h2格式的数据
        
        Args:
            init: 预报起始时间
        Returns:
            h2格式的xarray Dataset
        '''
        path = time2path(init, 'h2', self.workdir, self.pathmode)
        ds = xr.open_dataset(path, decode_times=False)
        return self._fix_h2_time_units(ds)
    
    def geth0(self, init: pd.Timestamp) -> xr.Dataset:
        '''
        获取h0格式的数据
        
        Args:
            init: 预报起始时间
        Returns:
            h0格式的xarray Dataset
        '''
        return xr.open_dataset(time2path(init, 'h0', self.workdir, self.pathmode))
    
    ## ----------
    #  For evaluation
    ## ----------

    def era5todda3(self, time: pd.Timestamp):
        '''
        era5格式转到dda3检验格式

        Args:
            time: 时间戳
        Returns:
            plev_dda3, surface_dda3
        '''
        era5 = self.getera5(time).drop_vars(['clwc','ciwc','crwc','cswc','zs'], errors='ignore')
        # Some ERA5 writers retain a scalar time coordinate alongside the
        # valid_time data dimension.  It is redundant and blocks the canonical
        # valid_time -> time rename used by the evaluator.
        if 'valid_time' in era5.dims and 'time' in era5.coords and 'time' not in era5.dims:
            era5 = era5.drop_vars('time')
        # 安全rename：仅重命名实际存在的维度/坐标
        renames = {}
        for old, new in [('longitude', 'lon'), ('latitude', 'lat'),
                         ('pressure_level', 'plev'), ('valid_time', 'time')]:
            if (old in era5.dims or old in era5.coords) and not (new in era5.dims or new in era5.coords):
                renames[old] = new
        if renames:
            era5 = era5.rename(renames)
        era5 = era5.sortby('lat', ascending=True)
        era5['plev'] = era5.plev*100
        plev = era5[c.var].to_array(dim='var').transpose('time','var','plev','lat','lon')
        surface = era5[['sp']].to_array(dim='var').transpose('time','var','lat','lon')
        return plev, surface 
    
    def h2todda3(self, init: pd.Timestamp, step: pd.Timedelta = None, *,
                 humidity_interface="gmcore_specific_humidity_v1"):
        ''' 
        h2格式转到dda3检验格式，原生 qv 按 q=r/(1+r) 转为比湿。
        
        Args:
            init: pd.Timestamp, 预报起始时间
            humidity_interface: corrected by default; legacy_qv_as_q only for historical replay.
            step: pd.Timedelta, 预报步长。h2文件包含7个时间：init + [0, 1, 2, 3, 4, 5, 6]小时。
                  如果为None，默认选择第一个时间（init）。
                  如果提供，选择 init+step 对应的时间索引。
        Returns:
            plev_dda3, None (h2格式没有surface变量)
        
        Note:
            由于某些h2文件的时间戳可能有误（如12:00初始化的文件时间从00:00开始），
            这里使用step计算时间索引，而不是依赖文件中的时间戳。
        '''
        from utils.humidity import gmcore_humidity_to_specific_humidity

        ds = gmcore_humidity_to_specific_humidity(
            self.geth2(init), interface=humidity_interface)
        plev = ds.rename({'gz':'z','qv':'q','lev':'plev'}).drop_vars('area').to_array(dim='var').transpose('time','var','plev','lat','lon')
        
        # 修复 GMCORE h2 文件中 plev 值被放大 100 倍的问题
        # GMCORE 输出的是 10000000 (实际应为 100000 Pa = 1000 hPa)
        if plev.plev.values[0] > 1000000:  # 判断是否需要修复
            plev['plev'] = plev.plev.values / 100
        
        # h2文件包含7个时间步（0-6小时），使用step计算正确的时间索引
        if step is not None:
            # 将step转换为小时数
            step_hours = int(step.total_seconds() / 3600)
            # 使用isel选择正确的时间索引
            plev = plev.isel(time=step_hours)
            logger.info(f'h2todda3: init={init}, step={step_hours}h, 选择时间索引 {step_hours}')
        else:
            # 默认选择第一个时间（0小时）
            plev = plev.isel(time=0)
            logger.info(f'h2todda3: init={init}, 选择时间索引 0 (init时刻)')
        
        # 添加B维度以符合dda3格式
        plev = plev.expand_dims('B').sel(lat=self.lat, lon=self.lon, method='nearest').sel(var=self.var)
        from utils.experiment_runtime.background_physics import validate_background_field
        validate_background_field(plev, source=ds.encoding.get("source"))
        
        plev.attrs['humidity_interface'] = humidity_interface
        logger.warning('h2 格式没有 surface 变量')
        return plev, None

    # =========================================================================
    # Posterior Sampling 相关方法
    # =========================================================================

    def h2toda2(self, init, step, h2path=None, *,
                humidity_interface="gmcore_specific_humidity_v1"):
        ''' 
        gmcoreh2文件转换为da2格式，归一化前将原生 qv 转为比湿。
        
        Goal: gmcoreh2 file -> choose uvtqz -> interp south pole -> normalize -> bigda_coords.
        
        Args:
            init: pd.Timestamp, initial time of the forecast
            humidity_interface: corrected by default; legacy_qv_as_q only for historical replay.
            step: pd.Timedelta, forecast step (h2 file contains init and init+step two times)
            path: str or Path, optional, path to gmcore h2 output file. If provided, will use this path instead of constructing from init
        Returns:
            da2: xr.DataArray with coords (B, C, lat, lon)
        '''
        # 打开h2文件并重命名变量
        if h2path is not None:
            ds = xr.open_dataset(h2path, decode_times=False)
            ds = self._fix_h2_time_units(ds)
        else:
            ds = self.geth2(init)
        from utils.humidity import gmcore_humidity_to_specific_humidity

        ds = gmcore_humidity_to_specific_humidity(ds, interface=humidity_interface)
        da_gmcoreh2 = ds.rename({'gz':'z','qv':'q','lev':'plev'}).to_array().rename({'variable':'var'})
        
        # h2文件包含多个时间步，使用step计算正确的时间索引
        if step is not None:
            step_hours = int(step.total_seconds() / 3600)
            da_gmcoreh2 = da_gmcoreh2.isel(time=step_hours)
        else:
            # 默认选择第一个时间（0小时）
            da_gmcoreh2 = da_gmcoreh2.isel(time=0)
        
        # 插值到标准网格（添加极点处理）
        da_gmcoreh2 = da_gmcoreh2.interp(lat=self.lat, lon=self.lon, method='linear')
        
        # 处理经度范围（负经度转为正经度）
        da_gmcoreh2['lon'] = da_gmcoreh2['lon'].where(da_gmcoreh2['lon']>=0, da_gmcoreh2['lon']+360)
        # 按经度排序
        da_gmcoreh2 = da_gmcoreh2.sortby('lon', ascending=True)
        
        # 选择需要的变量
        da_gmcoreh2 = da_gmcoreh2.loc[c.var]
        from utils.experiment_runtime.background_physics import validate_background_field
        validate_background_field(da_gmcoreh2, source=ds.encoding.get("source"))
        
        # 归一化并堆叠为da2格式
        da_gmcoreh2 = self.ERA5_normalize(da_gmcoreh2).stack({'C':['var','plev']}).transpose('C',...)
        
        # 更新C维度的坐标值
        da_gmcoreh2['C'] = [f'{v}{int(l)}' for v, l in zip(da_gmcoreh2['var'].values, da_gmcoreh2.plev.values)]
        
        # 添加B维度以符合bigda格式
        da_gmcoreh2 = da_gmcoreh2.expand_dims('B')
        
        # 添加 sp (surface pressure) channel，填充为 np.nan
        # h2 文件不包含 surface 变量，但 da2 格式需要 sp 以保持与其他模块兼容
        n_lat = len(self.lat)
        n_lon = len(self.lon)
        sp_data = np.full((1, 1, n_lat, n_lon), np.nan, dtype=np.float32)
        sp_da = xr.DataArray(
            sp_data,
            dims=['B', 'C', 'lat', 'lon'],
            coords={
                'B': da_gmcoreh2['B'],
                'C': ['sp'],
                'lat': self.lat,
                'lon': self.lon
            }
        )
        
        # 合并 plev 变量和 sp 变量
        da_gmcoreh2 = xr.concat([da_gmcoreh2, sp_da], dim='C')
        
        da_gmcoreh2.attrs['humidity_interface'] = humidity_interface
        return da_gmcoreh2

    def da2toera5(self, da2: xr.DataArray, valid_time: pd.Timestamp = None) -> xr.Dataset:
        '''
        将 da2 格式的 DataArray 转换为 ERA5 格式的 Dataset。
        
        da2toera5 是 era5todda3 / h2toda2 的逆操作：
          - 反归一化（ERA5_denormalize）
          - 拆分 C 维度 → (var, plev)
          - 翻转纬度：南→北 变为 北→南
          - 气压层单位：Pa → hPa
          - 输出 ERA5 格式 Dataset，含 u/v/t/q/z (4D) + sp (3D) + zs (2D)
        
        Args:
            da2: xr.DataArray，dims=(C, lat, lon) 或 (B, C, lat, lon)
                 C 维度格式：'u100000', 't97500', ..., 'sp'
            valid_time: 输出的时间戳，默认为 None（写入 NaT）
        
        Returns:
            xr.Dataset，ERA5 格式，与 getera5() 返回值结构一致
        '''
        # ------------------------------------------------------------------ #
        # 1. 处理 B 维度：若存在则取第一个 batch
        # ------------------------------------------------------------------ #
        if 'B' in da2.dims:
            da2 = da2.isel(B=0)
        # da2 现在 dims = (C, lat, lon)

        # ------------------------------------------------------------------ #
        # 2. 反归一化
        # ------------------------------------------------------------------ #
        # 分离 plev 变量通道（C 中含 var+plev 信息）和 surface 通道（sp）
        plev_channels = [c for c in da2.C.values if c != 'sp']
        sp_channel    = [c for c in da2.C.values if c == 'sp']

        # 构造 (var, plev) MultiIndex 以便反归一化
        # C 格式：'u100000' → var='u', plev=100000
        var_list  = [c[0]    for c in plev_channels]   # 'u', 'v', ...
        plev_list = [int(c[1:]) for c in plev_channels] # 100000, 97500, ...

        da_plev = da2.sel(C=plev_channels)
        da_plev = da_plev.assign_coords(
            var  =('C', var_list),
            plev =('C', plev_list),
        )

        # 反归一化（ERA5_denormalize 接受 (var, plev, lat, lon) 的 DataArray）
        # 先 unstack C → (var, plev)，反归一化后再重新处理
        da_plev = da_plev.set_index(C=['var', 'plev']).unstack('C')
        # 现在 dims = (var, plev, lat, lon)
        da_plev = da_plev.transpose('var', 'plev', 'lat', 'lon')
        da_plev = self.ERA5_denormalize(da_plev)

        # 物理约束：比湿 q 不能为负，强制截断到极小正数
        q_min = 1e-9  # kg/kg
        da_plev.loc[{'var': 'q'}] = da_plev.sel(var='q').clip(min=q_min)

        # ------------------------------------------------------------------ #
        # 3. 拆分为各变量，翻转纬度（南→北 → 北→南），气压单位 Pa → hPa
        # ------------------------------------------------------------------ #
        lat_era5  = da2.lat.values[::-1]                        # 90 → -89
        # 统一按气压从高到低排列（1000hPa → 100hPa），并确保 plev_hpa 与实际数据顺序一致
        da_plev  = da_plev.isel(plev=slice(None, None, -1))
        plev_hpa = da_plev.plev.values / 100.0                  # hPa

        valid_time_val = pd.Timestamp(valid_time) if valid_time is not None else pd.NaT
        if valid_time_val is not pd.NaT and valid_time_val.tzinfo is not None:
            valid_time_val = valid_time_val.tz_localize(None)
        time_coord = [valid_time_val]

        data_vars = {}
        for v in self.var:
            if v == 'sp':
                continue
            arr = (
                da_plev
                .sel(var=v)                          # (plev, lat, lon)
                .isel(lat=slice(None, None, -1))     # 翻转纬度
                .values
            )  # shape: (27, 180, 360)
            data_vars[v] = xr.DataArray(
                arr[np.newaxis],                     # 增加 valid_time 维
                dims=['valid_time', 'pressure_level', 'latitude', 'longitude'],
                coords={
                    'valid_time'     : time_coord,
                    'pressure_level' : plev_hpa,
                    'latitude'       : lat_era5,
                    'longitude'      : da2.lon.values,
                }
            )

        # ------------------------------------------------------------------ #
        # 4. 地面气压 sp：(valid_time, latitude, longitude)
        # ------------------------------------------------------------------ #
        if sp_channel:
            # sp 需要反归一化（使用 ERA5s_denormalize，与 gsj_dataloader 一致）
            sp_da = da2.sel(C='sp').expand_dims(var=['sp']).transpose('var', 'lat', 'lon')
            sp_da = self.ERA5s_denormalize(sp_da)
            sp_arr = sp_da.isel(lat=slice(None, None, -1)).values.squeeze()  # 翻转纬度
            data_vars['sp'] = xr.DataArray(
                sp_arr[np.newaxis],
                dims=['valid_time', 'latitude', 'longitude'],
                coords={
                    'valid_time': time_coord,
                    'latitude'  : lat_era5,
                    'longitude' : da2.lon.values,
                }
            )
        else:
            data_vars['sp'] = xr.DataArray(
                np.full((1, len(lat_era5), len(da2.lon)), np.nan, dtype=np.float32),
                dims=['valid_time', 'latitude', 'longitude'],
                coords={
                    'valid_time': time_coord,
                    'latitude'  : lat_era5,
                    'longitude' : da2.lon.values,
                }
            )

        # ------------------------------------------------------------------ #
        # 5. 地表位势 zs：直接从 era5_zs 读取（与 getera5 格式保持一致）
        # ------------------------------------------------------------------ #
        data_vars['zs'] = (
            self.era5_zs
            .sel(latitude=lat_era5, longitude=da2.lon.values, method='nearest')
        )

        # ------------------------------------------------------------------ #
        # 6. 组装 ERA5 格式 Dataset
        # ------------------------------------------------------------------ #
        ds_era5 = xr.Dataset(data_vars)

        # 添加坐标属性（与 getera5() 返回值保持一致）
        ds_era5['latitude'].attrs  = {'standard_name': 'latitude',  'units': 'degrees_north', 'axis': 'Y'}
        ds_era5['longitude'].attrs = {'standard_name': 'longitude', 'units': 'degrees_east',  'axis': 'X'}

        return ds_era5


    # =========================================================================
    # IFS 相关方法 (使用 ECMWF AWS S3 下载)
    # =========================================================================
    
    def _get_ifs_path(self, init: pd.Timestamp, step: pd.Timedelta = None) -> Path:
        '''
        获取 IFS 数据文件的本地路径
        
        Args:
            init: 初始时间
            step: 预报步长
        Returns:
            Path 对象
        '''
        if step is None:
            step = pd.Timedelta(hours=0)
        step_hours = int(step.total_seconds() / 3600)
        cache_dir = Path(os.environ.get('DDSA_IFS_CACHE', str(Path.home() / '.cache' / 'ddsa' / 'ifs_cache'))) / 'nc'
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir / f'{init.strftime("%Y%m%d%H")}.ifs_f{step_hours:03d}.nc'
    
    def _download_ifs_grib(self, init: pd.Timestamp, fxx: int) -> Path:
        '''
        使用 Herbie 从 ECMWF AWS S3 下载 IFS GRIB2 文件
        自动检测并使用可用的最高分辨率（0.25° 13层 或 0.4° 9层）
        
        Args:
            init: 初始时间
            fxx: 预报时效（小时）
        Returns:
            下载的本地文件路径
        '''
        import os
        os.environ["CURL_CA_BUNDLE"] = "/etc/pki/tls/certs/ca-bundle.crt"
        os.environ["REQUESTS_CA_BUNDLE"] = "/etc/pki/tls/certs/ca-bundle.crt"
        from herbie import Herbie
        
        date_str = init.strftime('%Y%m%d')
        hour_str = init.strftime('%Hz')
        
        # 创建缓存目录
        ifs_cache_dir = Path(os.environ.get('DDSA_IFS_CACHE', str(Path.home() / '.cache' / 'ddsa' / 'ifs_cache'))) / 'grib'
        ifs_cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Herbie 下载的文件路径
        herbie_subdir = ifs_cache_dir / 'ifs' / date_str
        expected_file = herbie_subdir / f'subset_*__{date_str}{init.strftime("%H")}0000-{fxx}h-oper-fc.grib2'
        
        # 检查是否已存在（查找匹配的文件）
        import glob
        existing_files = glob.glob(str(expected_file))
        if existing_files:
            logger.info(f'IFS GRIB file already exists: {existing_files[0]}')
            return Path(existing_files[0])
        
        # 使用 Herbie 下载
        logger.info(f'Downloading IFS {date_str} {hour_str} fxx={fxx} using Herbie...')
        try:
            H = Herbie(init, model="ifs", product="oper", fxx=fxx)
            
            # 检查可用的分辨率
            sources = H.SOURCES
            aws_url = sources.get('aws', '')
            if '0p25' in aws_url:
                logger.info(f'  -> Using 0.25° resolution (13 levels)')
            elif '0p4' in aws_url:
                logger.info(f'  -> Using 0.4° resolution (9 levels)')
            
            local_file = H.download(":u:|:v:|:t:|:q:|:gh:", save_dir=ifs_cache_dir)
            
            if local_file and Path(local_file).exists():
                logger.info(f'Downloaded IFS to {local_file}')
                return Path(local_file)
            else:
                raise RuntimeError("Herbie download failed")
            
        except Exception as e:
            logger.error(f'Failed to download IFS: {e}')
            raise
    
    def _read_ifs_grib(self, filepath: Path) -> xr.Dataset:
        '''
        读取 IFS GRIB2 文件并转换为标准格式
        
        Args:
            filepath: GRIB2 文件路径
        Returns:
            标准化的 xarray Dataset
        '''
        # 读取所有气压层数据集（Herbie 可能返回多个 hypercubes）
        import cfgrib
        datasets = cfgrib.open_datasets(
            str(filepath),
            backend_kwargs={
                'filter_by_keys': {'typeOfLevel': 'isobaricInhPa'},
                'indexpath': '',
            },
        )
        
        # 合并数据集
        ds = xr.merge(datasets, compat='override')
        
        # 重命名变量和维度
        ds = ds.rename({
            'u': 'u',
            'v': 'v',
            't': 't',
            'q': 'q',
            'gh': 'z',  # 位势高度 -> 重力位势（稍后乘以 g）
            'isobaricInhPa': 'plev',
            'latitude': 'lat',
            'longitude': 'lon'
        })
        
        # 将经度从 -180~180 转换为 0~360
        import numpy as np
        longitude = np.mod(np.asarray(ds.lon.values, dtype=np.float64), 360.0)
        # CFGRIB's regular-grid arithmetic can put the encoded zero meridian
        # about1e-12 degrees above/below zero. Snap only this cyclic seam.
        seam = np.isclose(longitude, 0.0, rtol=0, atol=1e-6) | np.isclose(longitude, 360.0, rtol=0, atol=1e-6)
        longitude[seam] = 0.0
        if len(np.unique(longitude)) != len(longitude):
            raise ValueError('IFS longitude normalization produced duplicate cells')
        ds = ds.assign_coords(lon=longitude).sortby('lon', ascending=True)
        
        # 按纬度升序排序（-90 到 90），便于插值
        ds = ds.sortby('lat', ascending=True)
        
        # 将 plev 从 hPa 转换为 Pa
        ds['plev'] = ds['plev'] * 100
        
        # 将 z 从位势高度（geopotential height）转换为重力位势（geopotential）
        g = 9.80665
        ds['z'] = ds['z'] * g
        
        # 选择需要的变量并按顺序排列
        ds = ds[c.var]
        
        return ds
    
    def getifs(self, init: pd.Timestamp, step: pd.Timedelta = None) -> xr.Dataset:
        '''
        获取 IFS 预报数据，如果不存在则下载
        
        Args:
            init: 初始时间
            step: 预报步长，如果为 None 则返回 init 时刻的数据（lead=0）
        Returns:
            IFS 数据的 xarray Dataset
        '''
        if step is None:
            step = pd.Timedelta(hours=0)
        
        # 检查本地 NetCDF 缓存是否存在
        ifs_path = self._get_ifs_path(init, step)
        if ifs_path.exists():
            logger.info(f'Loading cached IFS NetCDF from {ifs_path}')
            return xr.open_dataset(ifs_path)
        
        # 下载 GRIB 文件并读取
        fxx = int(step.total_seconds() / 3600)
        grib_path = self._download_ifs_grib(init, fxx)
        
        # 读取并转换为标准格式
        logger.info(f'Reading IFS GRIB file...')
        ds = self._read_ifs_grib(grib_path)
        
        # 保存为 NetCDF 缓存
        logger.info(f'Saving IFS to NetCDF cache: {ifs_path}')
        ds.to_netcdf(ifs_path)
        
        return ds
    
    def ifstodda3(self, init: pd.Timestamp, step: pd.Timedelta = None):
        '''
        IFS 格式转到 dda3 检验格式
        
        Args:
            init: 初始时间
            step: 预报步长，如果为 None 则使用 0 小时
        Returns:
            plev_dda3, None (IFS 没有 surface 变量)
        
        Note:
            IFS 数据会自动下载/读取，如果本地不存在则从 ECMWF AWS S3 获取
            IFS 有 9 层气压层（1000, 925, 850, 700, 500, 300, 250, 200, 50 hPa）
            后续分析可选取 850hPa、500hPa、200hPa 等特定层级进行对比
        '''
        if step is None:
            step = pd.Timedelta(hours=0)
        
        # 获取 IFS 数据（会自动下载和缓存）
        ds = self.getifs(init, step)
        
        # 删除不需要的坐标，只保留维度坐标
        # 这样可以避免 to_array 后产生额外的维度
        coords_to_drop = [c for c in ds.coords if c not in ds.dims]
        ds = ds.drop_vars(coords_to_drop, errors='ignore')
        
        # 转换为 dda3 格式 (B, var, plev, lat, lon)
        # ds 的维度是 (plev, lat, lon)，变量是 u, v, t, q, z
        plev = ds.to_array(dim='var')  # -> (var, plev, lat, lon)
        plev = plev.expand_dims('B')    # -> (B, var, plev, lat, lon)
        plev = plev.transpose('B', 'var', 'plev', 'lat', 'lon')
        
        logger.warning('IFS 格式没有 surface 变量')
        return plev, None
    
    def save_ifs(self, init: pd.Timestamp, step: pd.Timedelta = None):
        '''
        下载并保存 IFS 数据到本地缓存
        
        Args:
            init: 初始时间
            step: 预报步长，如果为 None 则保存 0 和 6 小时的预报时效
        Returns:
            保存的文件路径列表
        '''
        if step is None:
            # 保存 0 和 6 小时的预报时效（与 gmcore 一致）
            steps = [pd.Timedelta(hours=h) for h in [0, 6]]
        else:
            steps = [step]
        
        saved_paths = []
        for s in steps:
            ifs_path = self._get_ifs_path(init, s)
            if ifs_path.exists():
                logger.info(f'IFS data already exists: {ifs_path}')
                saved_paths.append(ifs_path)
                continue
            
            # 下载并保存
            logger.info(f'Downloading IFS data for init={init}, step={s}')
            try:
                ds = self.getifs(init, s)
                saved_paths.append(ifs_path)
            except Exception as e:
                logger.error(f'Failed to download IFS data for step={s}: {e}')
        
        return saved_paths
