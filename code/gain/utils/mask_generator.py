"""
MaskGenerator - 专门用于生成各种观测掩码的类

从 OSSE 中提取的 mask 相关方法，通过组合方式供 GlobalDiffusion 等类使用
"""

import xarray as xr
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent


class MaskGenerator:
    """
    观测掩码生成器
    
    功能：
    1. global_mask - 全球随机采样
    2. land_sea_mask - 分别在大陆/海洋上随机采样
    3. real_mask - 基于真实探空站点位置
    4. uniform_grid_mask - 均匀网格采样
    """
    
    def __init__(self, C, lat, lon,
                 terrain_mask_path=PROJECT_ROOT / 'data/terrain_mask.nc',
                 era5_zs_path=PROJECT_ROOT / 'data/era5_zs.nc'):
        """
        Args:
            C : list or array
                通道列表（如 u100000, v100000, ...）
            lat : array
                纬度坐标
            lon : array
                经度坐标
            terrain_mask_path : Path, optional
                terrain_mask 文件路径
            era5_zs_path : Path, optional
                地形高度文件路径（用于 land_sea_mask）
        """
        self.C = C
        self.lat = lat
        self.lon = lon
        
        self.terrain_mask = xr.open_dataarray(terrain_mask_path) if terrain_mask_path.exists() else None
        self.era5_zs = xr.open_dataset(era5_zs_path).zs if era5_zs_path.exists() else None
        
        # 预计算 sp 通道的索引
        self._sp_mask = self._compute_sp_mask()
    
    def global_mask(self, n, seed=42, apply_terrain_mask=True, mask_sp=True):
        """从全球 lat/lon 网格中随机采样 n 个点作为掩码"""
        if seed is not None:
            np.random.seed(seed)
        
        n_lat = len(self.lat)
        n_lon = len(self.lon)
        total = n_lat * n_lon
        
        if n > total:
            raise ValueError(f"n ({n}) 不能超过总网格数 ({total})")
        
        flat_idx = np.random.choice(total, size=n, replace=False)
        mask_2d = np.zeros((n_lat, n_lon), dtype=np.float32)
        mask_2d.flat[flat_idx] = 1.0
        
        n_C = len(self.C)
        mask_3d = np.broadcast_to(mask_2d[None, :, :], (n_C, n_lat, n_lon)).copy()
        
        mask = xr.DataArray(
            mask_3d,
            dims=['C', 'lat', 'lon'],
            coords={'C': self.C, 'lat': self.lat, 'lon': self.lon}
        )
        
        if apply_terrain_mask and self.terrain_mask is not None:
            mask = mask * self.terrain_mask
        
        # 应用 sp 通道 mask
        mask = self._apply_sp_mask(mask, mask_sp=mask_sp)
        
        return mask
    
    def land_sea_mask(self, nland, nsea, seed=42, zs=20, apply_terrain_mask=True, mask_sp=True):
        """分别在大陆和海洋上随机采样 nland 和 nsea 个点作为掩码"""
        if seed is not None:
            np.random.seed(seed)
        
        n_lat = len(self.lat)
        n_lon = len(self.lon)
        n_C = len(self.C)
        
        zs_interp = self.era5_zs.interp(latitude=self.lat, longitude=self.lon, method='nearest')
        zs_2d = zs_interp.values
        
        land_mask = zs_2d > zs
        sea_mask = ~land_mask
        
        land_indices = np.where(land_mask.flat)[0]
        sea_indices = np.where(sea_mask.flat)[0]
        
        if nland > len(land_indices):
            raise ValueError(f"nland ({nland}) 不能超过陆地网格数 ({len(land_indices)})")
        if nsea > len(sea_indices):
            raise ValueError(f"nsea ({nsea}) 不能超过海洋网格数 ({len(sea_indices)})")
        
        sampled_land = np.random.choice(land_indices, size=nland, replace=False)
        sampled_sea = np.random.choice(sea_indices, size=nsea, replace=False)
        
        mask_2d = np.zeros((n_lat, n_lon), dtype=np.float32)
        mask_2d.flat[sampled_land] = 1.0
        mask_2d.flat[sampled_sea] = 1.0
        
        mask_3d = np.broadcast_to(mask_2d[None, :, :], (n_C, n_lat, n_lon)).copy()
        
        mask = xr.DataArray(
            mask_3d,
            dims=['C', 'lat', 'lon'],
            coords={'C': self.C, 'lat': self.lat, 'lon': self.lon}
        )
        
        if apply_terrain_mask and self.terrain_mask is not None:
            mask = mask * self.terrain_mask
        
        # 应用 sp 通道 mask
        mask = self._apply_sp_mask(mask, mask_sp=mask_sp)
        
        return mask
    
    def real_mask(self, stations_df=None, buffer_size=0, station_file=None, timestamp=None, apply_terrain_mask=True, mask_sp=True):
        """根据真实业务化探空站点位置生成掩码
        
        Args:
            timestamp : pd.Timestamp, datetime, str or None, optional
                如果提供，则从完整 IGRA2 站点列表中筛选该时刻仍然存在的观测站点。
                时间会被转换为年份，与站点的起止年份进行比较。
        """
        if timestamp is not None:
            # 从完整IGRA2列表中筛选当前时刻存在的站点
            full_station_file = PROJECT_ROOT / 'data/igra2-station-list.txt'
            stations_df = self._read_station_file(full_station_file, parse_period=True)
            
            # 提取年份
            year = pd.Timestamp(timestamp).year
            
            # 筛选存在的站点：start_year <= year <= end_year
            stations_df = stations_df[
                (stations_df['start_year'] <= year) & 
                (stations_df['end_year'] >= year)
            ].copy()
            
        elif station_file is not None or stations_df is None:
            if station_file is None:
                station_file = PROJECT_ROOT / 'data/igra2-station-list.txt'
            stations_df = self._read_station_file(station_file)
        
        stations_df = stations_df.copy()
        if 'latitude' in stations_df.columns:
            stations_df['lat'] = stations_df['latitude']
        if 'longitude' in stations_df.columns:
            stations_df['lon'] = stations_df['longitude']
        
        stations_df['lon'] = stations_df['lon'] % 360
        
        n_lat = len(self.lat)
        n_lon = len(self.lon)
        n_C = len(self.C)
        
        mask_2d = np.zeros((n_lat, n_lon), dtype=np.float32)
        matched_info = []
        
        for idx, row in stations_df.iterrows():
            station_lat = row['lat']
            station_lon = row['lon']
            
            lat_idx = np.argmin(np.abs(self.lat - station_lat))
            lon_idx = np.argmin(np.abs(self.lon - station_lon))
            
            matched_info.append({
                'station_id': row.get('station_id', idx),
                'name': row.get('name', ''),
                'lat': station_lat,
                'lon': station_lon,
                'lat_idx': lat_idx,
                'lon_idx': lon_idx,
                'lat_grid': float(self.lat[lat_idx]),
                'lon_grid': float(self.lon[lon_idx]),
                'lat_diff': abs(float(self.lat[lat_idx]) - station_lat),
                'lon_diff': abs(float(self.lon[lon_idx]) - station_lon)
            })
            
            if buffer_size == 0:
                mask_2d[lat_idx, lon_idx] = 1.0
            else:
                lat_min = max(0, lat_idx - buffer_size)
                lat_max = min(n_lat, lat_idx + buffer_size + 1)
                lon_min = max(0, lon_idx - buffer_size)
                lon_max = min(n_lon, lon_idx + buffer_size + 1)
                mask_2d[lat_min:lat_max, lon_min:lon_max] = 1.0
        
        mask_3d = np.broadcast_to(mask_2d[None, :, :], (n_C, n_lat, n_lon)).copy()
        
        mask_da = xr.DataArray(
            mask_3d,
            dims=['C', 'lat', 'lon'],
            coords={'C': self.C, 'lat': self.lat, 'lon': self.lon}
        )
        
        if apply_terrain_mask and self.terrain_mask is not None:
            mask_da = mask_da * self.terrain_mask
        
        # 应用 sp 通道 mask
        mask_da = self._apply_sp_mask(mask_da, mask_sp=mask_sp)
        
        matched_df = pd.DataFrame(matched_info)
        
        return mask_da, matched_df
    
    def uniform_grid_mask(self, stride=8, apply_terrain_mask=True, mask_sp=True):
        """从全球 lat/lon 网格中均匀采样，每隔 stride 个点取一个"""
        n_C = len(self.C)
        n_lat = len(self.lat)
        n_lon = len(self.lon)
        
        mask_2d = np.zeros((n_lat, n_lon), dtype=np.float32)
        
        lat_indices = np.arange(0, n_lat, stride)
        lon_indices = np.arange(0, n_lon, stride)
        
        mask_2d[np.ix_(lat_indices, lon_indices)] = 1.0
        
        mask_3d = np.broadcast_to(mask_2d[None, :, :], (n_C, n_lat, n_lon)).copy()
        
        mask = xr.DataArray(
            mask_3d,
            dims=['C', 'lat', 'lon'],
            coords={'C': self.C, 'lat': self.lat, 'lon': self.lon}
        )
        
        if apply_terrain_mask and self.terrain_mask is not None:
            mask = mask * self.terrain_mask
        
        # 应用 sp 通道 mask
        mask = self._apply_sp_mask(mask, mask_sp=mask_sp)
        
        return mask
    
    def _compute_sp_mask(self):
        """
        计算 sp 通道的 mask，用于屏蔽地表气压通道
        
        Returns:
            xr.DataArray: sp 通道为 0，其他通道为 1 的 mask
        """
        n_C = len(self.C)
        n_lat = len(self.lat)
        n_lon = len(self.lon)
        
        # 创建 mask：sp 通道为 0，其他为 1
        mask_values = np.ones((n_C, n_lat, n_lon), dtype=np.float32)
        
        # 找到 sp 通道的索引
        for i, c in enumerate(self.C):
            if str(c) == 'sp' or str(c).endswith('sp'):
                mask_values[i] = 0.0
        
        sp_mask = xr.DataArray(
            mask_values,
            dims=['C', 'lat', 'lon'],
            coords={'C': self.C, 'lat': self.lat, 'lon': self.lon}
        )
        
        return sp_mask
    
    def _apply_sp_mask(self, mask, mask_sp=True):
        """
        应用 sp 通道 mask 到输入 mask
        
        Args:
            mask : xr.DataArray
                输入 mask
            mask_sp : bool, default=True
                是否自动屏蔽 sp（地表气压）通道，避免 NaN 数据影响 DPS
        Returns:
            xr.DataArray: 屏蔽 sp 通道后的 mask
        """
        if mask_sp and self._sp_mask is not None:
            mask = mask * self._sp_mask
        return mask
    
    def _read_station_file(self, file_path, parse_period=False):
        """从IGRA2站点列表文件读取探空站点信息
        
        Args:
            parse_period : bool, default=False
                是否解析站点的起止年份（仅适用于完整 IGRA2 列表格式）
        """
        file_path = Path(file_path)
        
        station_ids = []
        lats = []
        lons = []
        start_years = []
        end_years = []
        
        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                parts = line.split()
                if len(parts) < 3:
                    continue
                
                station_id = parts[0]
                lat = float(parts[1])
                lon = float(parts[2])
                
                station_ids.append(station_id)
                lats.append(lat)
                lons.append(lon)
                
                if parse_period and len(parts) >= 6:
                    try:
                        start_years.append(int(parts[-3]))
                        end_years.append(int(parts[-2]))
                    except (ValueError, IndexError):
                        start_years.append(np.nan)
                        end_years.append(np.nan)
                else:
                    start_years.append(np.nan)
                    end_years.append(np.nan)
        
        data = {
            'station_id': station_ids,
            'lat': lats,
            'lon': lons,
        }
        if parse_period:
            data['start_year'] = start_years
            data['end_year'] = end_years
            
        stations_df = pd.DataFrame(data)
        
        return stations_df
