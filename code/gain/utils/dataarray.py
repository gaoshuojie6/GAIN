''' DataArray management utilities for unified GlobalDiffusion model '''
import xarray as xr 
import pandas as pd 
from typing import Literal 
import numpy as np 
from ddsa_shared.config import c
from ddsa_shared.gsj_dataloader import dataset_ERA5_surface_cache
from ddsa_shared.gsj_diffusion import SDE
import torch 


def load_era5_surface_geopotential(path):
    """Load the migrated ERA5 surface-geopotential field.

    Historical static files use ``zs`` while another copy stores the same
    field as ``z``.  Keep the internal name stable for callers.
    """
    with xr.open_dataset(path) as ds:
        for name in ("zs", "z"):
            if name in ds.data_vars:
                return ds[name].load()
    raise KeyError(f"Neither 'zs' nor 'z' found in ERA5 terrain file: {path}")


class DataArrayManager(dataset_ERA5_surface_cache, SDE):
    """
    DataArray 管理类 - 统一大模型版本
    
    直接继承 dataset_ERA5_surface_cache，获得完整的数据加载和处理能力
    用于处理 136 通道的全球数据 (u,v,t,q,z 各27层 + sp 1层)
    """
    
    def __init__(self, device=None, dtype=torch.float32, **kwargs):
        """
        Args:
            device: torch.device, 计算设备
            dtype: torch.dtype, 数据类型，默认为 torch.float32
            **kwargs: 其他参数传递给 dataset_ERA5_surface_cache
        """
        # 设备设置
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.dtype = dtype
        
        # 默认配置
        default_kwargs = {
            'ERA5_var': c.var,
            'ERA5s_var': c.vars,
            'time': c.time,
            'plev': c.plev,
            'lat': c.lat,
            'lon': c.lon,
            'cond_opt': c.cond_opt,
            'mode': 'fffpp',
            'statics_grid_only': True
        }
        # 用户传入的参数覆盖默认参数
        default_kwargs.update(kwargs)
        
        # 初始化 dataset_ERA5_surface_cache
        dataset_ERA5_surface_cache.__init__(
            self,
            ERA5_var=default_kwargs['ERA5_var'],
            ERA5s_var=default_kwargs['ERA5s_var'],
            time=default_kwargs['time'],
            plev=default_kwargs['plev'],
            lat=default_kwargs['lat'],
            lon=default_kwargs['lon'],
            cond_opt=default_kwargs['cond_opt'],
            ERA5_mode=default_kwargs['mode'],
            statics_grid_only=default_kwargs['statics_grid_only'],
        )
        
        # 初始化 SDE
        SDE.__init__(self, device=self.device, dtype=self.dtype)
        
        # 设置通道信息（与 C_want 一致）
        self.C_atm = self.C_want  # u,v,t,q,z 各27层 + sp 1层 = 136
        self.C = self.C_want
        
        # 设置形状
        self.shape = (1, len(self.C), len(self.lat), len(self.lon))
        self.zero_bigda = xr.DataArray(
            np.zeros(self.shape), 
            dims=['B', 'C', 'lat', 'lon'],
            coords={'B': [0], 'C': self.C, 'lat': self.lat, 'lon': self.lon}
        )
        
        # 创建索引映射，用于快速查找
        self.C_to_idx = {c_name: i for i, c_name in enumerate(self.C)}
        self.lat_to_idx = {lat: i for i, lat in enumerate(self.lat)}
        self.lon_to_idx = {lon: i for i, lon in enumerate(self.lon)}
        
        # 加载地形数据
        self.era5_zs = load_era5_surface_geopotential(c.statics_dir / 'era5_zs.nc')

    def gen_noise(self):
        """生成随机噪声 DataArray"""
        return xr.DataArray(
            torch.randn(self.shape).numpy(),
            dims=['B', 'C', 'lat', 'lon'],
            coords={'B': [0], 'C': self.C, 'lat': self.lat, 'lon': self.lon}
        )

    def gen_zero(self):
        """生成零值 DataArray"""
        return xr.DataArray(
            np.zeros(self.shape), 
            dims=['B', 'C', 'lat', 'lon'],
            coords={'B': [0], 'C': self.C, 'lat': self.lat, 'lon': self.lon}
        )

    def fill(self, *sub_da):
        """
        合并多个子 DataArray（用于重叠区域）
        注意：对于统一大模型，通常不需要此方法
        """
        big_weight_np = np.zeros(self.shape, dtype=np.float32)
        big_da_np = np.zeros(self.shape, dtype=np.float32)
        for da in sub_da:
            c_idx = np.array([self.C_to_idx[c] for c in da.C.values])
            lat_idx = np.array([self.lat_to_idx[lat] for lat in da.lat.values])
            lon_idx = np.array([self.lon_to_idx[lon] for lon in da.lon.values])
            val = da.values
            mask_good = ~np.isnan(val)
            wgt = mask_good.astype(np.float32)
            big_weight_np[:, c_idx[:, None, None], lat_idx[None, :, None], lon_idx[None, None, :]] += wgt
            big_da_np[:, c_idx[:, None, None], lat_idx[None, :, None], lon_idx[None, None, :]] += np.nan_to_num(val)
        with np.errstate(divide='ignore', invalid='ignore'):
            result_np = np.divide(
                big_da_np, big_weight_np, 
                out=np.zeros_like(big_da_np), 
                where=big_weight_np != 0
            )
        return xr.DataArray(result_np, coords=self.zero_bigda.coords, dims=self.zero_bigda.dims)

    def weight(self, sub_da):
        """生成权重数组"""
        weight_np = np.zeros(self.shape, dtype=np.float32)
        c_idx = np.array([self.C_to_idx[c] for c in sub_da.C.values])
        lat_idx = np.array([self.lat_to_idx[lat] for lat in sub_da.lat.values])
        lon_idx = np.array([self.lon_to_idx[lon] for lon in sub_da.lon.values])
        weight_np[0, c_idx[:, None, None], lat_idx[None, :, None], lon_idx[None, None, :]] = 1.0
        return xr.DataArray(weight_np, coords=self.zero_bigda.coords, dims=self.zero_bigda.dims)

    def expand(self, sub_da):
        """扩展子数组到全局"""
        expand_np = np.zeros(self.shape, dtype=np.float32)
        c_idx = np.array([self.C_to_idx[c] for c in sub_da.C.values])
        lat_idx = np.array([self.lat_to_idx[lat] for lat in sub_da.lat.values])
        lon_idx = np.array([self.lon_to_idx[lon] for lon in sub_da.lon.values])
        expand_np[0, c_idx[:, None, None], lat_idx[None, :, None], lon_idx[None, None, :]] = sub_da.values
        return xr.DataArray(expand_np, coords=self.zero_bigda.coords, dims=self.zero_bigda.dims)

    # Note: arr2da2, arr2dda3 methods are inherited from dataset_ERA5_surface_cache
    # which uses C_want (135/136 channels) instead of C (136 channels including cond)
    # This avoids dimension mismatch when working with data that doesn't have sp channel

    def da_noisify(self, da, t):
        ''' noisify da to t-level '''
        x0, t = self.tots(da, t) 
        noise_ = torch.randn_like(x0)
        xt_ = self.alpha(t) * x0 + self.sigma(t) * noise_
        return xr.DataArray(xt_.cpu().numpy(), coords=da.coords, dims=da.dims) if isinstance(da, xr.DataArray) else xt_.numpy()
