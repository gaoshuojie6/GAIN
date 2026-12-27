'''
 For 项目    MSE   ACC   ME    二分类：TS,漏报，空报    功率谱
  MET 系统的调用： 尺度分离检验+领域空间检验

For diffuision:
    input: ERA_DataArray Hima_DataArray
    output: 1. 功率谱图 2. 空间分布图
'''


import numpy as np 
import os,torch,tqdm
from .gsj_plot import see,create_subplots
from pysteps.utils.spectral import rapsd
from tqdm import tqdm
import torch
import torch_harmonics as th
import matplotlib.pyplot as plt
from multiprocessing import Pool
from .gsj_dataloader import ERA5_dataset
from .gsj_diffusion import SDE
import seaborn as sns
from datetime import datetime
from properscoring import crps_ensemble
from .gsj_logger import logger 
from typing import List, Union
import xarray as xr 
import pandas as pd
from scipy import stats
from scipy.ndimage import gaussian_filter
from typing import Optional
from pathlib import Path 
from .BalanceDiagnostics import plot_all_diagnostics

try:
    import cartopy.crs as ccrs
    from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
    import matplotlib.ticker as mticker
    HAS_CARTOPY = True
except ImportError:
    HAS_CARTOPY = False


##########################   Here is Specific Verification metrics   ###################

def to_nparray(*args):  # 正确语法
    result = []
    for arg in args:
        if hasattr(arg, 'values'):
            arg = arg.values
        if isinstance(arg, torch.Tensor):
            arg = arg.detach().cpu().numpy()
        result.append(arg)  # 存储转换后的值
    return result[0] if len(result) == 1 else tuple(result)  # 返回正确结果


def to_tensor(*args, device='cpu', dtype=torch.float32 ):
    """
    将输入转换为torch.Tensor并移动到指定设备
    Args:
        *args: 任意数量的输入 (numpy, list, pandas, tensor等)
        device: 目标设备 ('cpu', 'cuda', 'cuda:0'等)
        dtype: 目标数据类型 (torch.float32, torch.long等)
    Returns:
        单个输入返回单个tensor，多个输入返回tuple
    """
    result = []
    for arg in args:
        # pandas DataFrame/Series
        if hasattr(arg, 'values'):
            arg = arg.values
        # 转换为tensor
        if not isinstance(arg, torch.Tensor):
            arg = torch.from_numpy(arg) if isinstance(arg, np.ndarray) else torch.tensor(arg)
        # 设置dtype和device
        if dtype is not None:
            arg = arg.to(dtype=dtype, device=device)
        else:
            arg = arg.to(device=device)
        result.append(arg)
    return result[0] if len(result) == 1 else tuple(result)


def calculate_pcc(x, y):
    """
    计算 PCC（Pearson correlation coefficient）。
    支持：
        · 1D/2D 数组
        · numpy.ndarray / torch.Tensor / xarray.DataArray
    返回：
        float 类型的标量 PCC
    """
    x,y = to_nparray(x,y)
    # 2. 统一转 1D（忽略 NaN）
    x = x.ravel()
    y = y.ravel()
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 2:          # 样本不足
        print('有效样本不足，finite样本数小于2')
        return np.nan

    # 3. 计算 PCC
    return np.corrcoef(x[mask], y[mask])[0, 1]


def calculate_crps(ensemble, observations):
    """
    计算多个点的 CRPS 评分（向量化版本）
    
    参数：
    ------
    ensemble : ndarray, shape (n_members, ...)
        集合预报，第一维是成员数
        例如：(10, 100, 100) = 10个成员 × 100×100 网格
    
    observations : ndarray, shape (...)
        观测值，形状需与 ensemble[0] 一致
        例如：(100, 100) 网格
    注意：
    ------
    - 自动过滤 NaN 值
    - 使用向量化计算（比循环快 10-100 倍）
    """
    # 转为数组
    ensemble = np.asarray(ensemble)
    observations = np.asarray(observations)
    
    # 获取维度
    n_members = ensemble.shape[0]
    
    # 重塑为 2D：(n_members, n_points)
    ensemble_2d = ensemble.reshape(n_members, -1)
    observations_1d = observations.ravel()
    
    # 转置为 (n_points, n_members) 以适配 properscoring
    ensemble_transposed = ensemble_2d.T
    
    # 批量计算（向量化，返回 n_points 个 CRPS 值）
    crps_values = crps_ensemble(observations_1d, ensemble_transposed)
    
    # 返回平均值（忽略 NaN）
    return np.nanmean(crps_values)


def lamda_psd_region(data2d,d_km=20):
    '''
    计算功率谱和波长
    input: data2d 标准格距的2d数据 ; d_km 格点实际物理距离
    output: lamda lamda_km    psd: power spectral density
    '''
    # r,psd 都是 一维序列
    psd,r = rapsd(
        data2d, 
        fft_method=np.fft, 
        return_freq=True, 
        normalize=False, 
        d=d_km # 像素所代表的实际物理距离；比如空间距离
    )
    return 1./r,psd


def lamda_psd_global(data, device='cpu', l_truncation_factor=1.0):
    """
    球面谐波功率谱计算（支持单时刻和多时刻输入）
    
    Args:
        data: (nlat, nlon) 或 (ntime, nlat, nlon)，numpy数组或tensor
        device: 'cpu' 或 'cuda'
        l_truncation_factor: 球谐度数截断系数 (0, 1]，默认 0.8
            用于控制保留的高频范围，避免网格截断误差和混叠效应。
            - 值越小，保留的低频越多，高频被截断越多
            - 值越大，保留的频率范围越宽，但可能包含不可靠的高频
            - 建议取值：0.7-1.0
            - 对于高分辨率网格（nlat > 512），可以设为 1.0（不截断）
            - 对于低分辨率网格（nlat < 128），建议设为 0.7-0.8
    
    Returns:
        lamda: 波长(km)，从大到小
        psd: 功率谱，shape=(ntime, nfreq) 或 (nfreq,)
    """
    earth_radius_km = 6371.0
    
    # 自动选择精度
    dtype = torch.float64 if device == 'cpu' else torch.float32
    
    # 转换为tensor
    data = to_tensor(data, device=device, dtype=dtype)
    
    # 处理维度
    if data.ndim == 2:
        data = data.unsqueeze(0)  # (1, nlat, nlon)
        squeeze_output = True
    elif data.ndim == 3:
        squeeze_output = False
    else:
        raise ValueError(f"输入必须是2D或3D，得到{data.ndim}D")
    
    ntime, nlat, nlon = data.shape
    
    # 去均值
    x = data - data.mean(dim=(1, 2), keepdim=True)
    
    # 球谐变换（使用 backward 归一化，与气象传统一致）
    lmax = min(nlat - 1, nlon // 2)
    sht = th.RealSHT(nlat, nlon, lmax=lmax, mmax=lmax, grid='equiangular', norm='backward').to(device)
    coeffs = sht(x)  # (ntime, lmax+1, mmax+1)
    
    # 功率谱：P_l = |c_l0|^2 + 2*Σ|c_lm|^2 (m≥1)
    # 注：RealSHT 使用半谱存储(m≥0)，m>0 需要乘2来补偿负m的贡献
    L, M = coeffs.shape[1] - 1, coeffs.shape[2] - 1
    P_l = coeffs[:, :, 0].abs().square()  # m=0 部分
    
    if M >= 1:
        l = torch.arange(L+1, device=device)[None, :, None]
        m = torch.arange(1, M+1, device=device)[None, None, :]
        mask = (m <= l).to(dtype=dtype)  # 保持dtype一致
        P_l += 2 * (coeffs[:, :, 1:].abs().square() * mask).sum(dim=2)
    
    # 波长映射（去除l=0，对应无穷大波长）
    degrees = torch.arange(1, L+1, dtype=dtype, device=device)
    lamda = 2 * torch.pi * earth_radius_km / degrees
    psd = P_l[:, 1:]  # (ntime, L)，去除l=0
    
    # 有效范围截断：避免高频混叠和网格截断误差
    # l_truncation_factor 控制保留的高频比例
    max_l = min(int(L * l_truncation_factor), nlat // 2 - 1)
    valid = degrees <= max_l
    
    lamda = lamda[valid].cpu().numpy()
    psd = psd[:, valid].cpu().numpy()
    
    # 如果输入是2D，输出也压缩为1D
    if squeeze_output:
        psd = psd.squeeze(0)
    
    return lamda, psd
    

def lw_rmse(A, B, lat):
    """
    latitude weighted rmse ( only on valid area )
    计算纬度加权 RMSE（仅按纬度余弦加权，不考虑经度方向面积差异）
    
    参数
    ----
    A : np.ndarray, 2D
        模型输出场
    B : np.ndarray, 2D
        真实值场
    lat : np.ndarray, 1D
        纬度向量，单位度，如 np.arange(-89, 90, 1)
    
    返回
    ----
    float
        纬度加权 RMSE
    """

    A,B,lat = to_nparray(A,B,lat)

    lat_rad = np.deg2rad(lat)
    # 纬度权重：cos(φ)
    weight = np.cos(lat_rad)[:, np.newaxis]      # shape (nlat, 1)
    error = A - B
    mask = ~np.isnan(A) & ~np.isnan(B)
    print('lw_rmse: Nan detected') if not mask.all() else None

    error = np.where(mask, error, np.nan)
    weight = np.where(mask, weight, np.nan)

    weighted_squared_error = np.nansum(weight * (error ** 2))
    total_weight = np.nansum(weight)

    mean_weighted_squared_error = weighted_squared_error / total_weight
    rmse = np.sqrt(mean_weighted_squared_error)
    return rmse


def aw_rmse(A, B, lat, lon, R=6371000, mask=None):
    ''' area weighted rmse (only valid area: Not nan area)
    
    Args:
        A: 模型输出 (支持 2D, 3D 或 4D)
        B: 真实值   (支持 2D, 3D 或 4D)
        lat: 纬度数组 (1D), np.arange(-89,90,1)
        lon: 经度数组 (1D), np.arange(0,360,1)
        R: 地球半径，默认6371000m
        mask: 可选，外部传入的 bool mask，形状与 A/B 最后两维一致或为广播兼容形状。
              若传入，则只在该 mask 为 True 的位置计算 RMSE，忽略 NaN 判断。
    Returns:
        如果输入是 2D，返回标量 RMSE。
        如果输入是 3D (e.g., Time, Lat, Lon)，返回 1D 数组。
        如果输入是 4D (e.g., Time, Level, Lat, Lon)，返回 2D 数组。
    '''
    # 转换为 numpy 数组
    A = np.asarray(A)
    B = np.asarray(B)
    lat = np.asarray(lat)
    lon = np.asarray(lon)

    # 确保形状匹配
    if A.shape != B.shape:
        raise ValueError(f"Shape mismatch: A {A.shape} vs B {B.shape}")

    ndim = A.ndim
    
    # --- 检查维度并规范化输入 ---
    # 目标是让 A 和 B 的形状变为 (..., n_lat, n_lon)
    # 其中 ... 代表任意数量的前导维度
    
    if ndim < 2:
        raise ValueError("Input arrays must be at least 2D (Lat, Lon)")
        
    # 检查最后两个维度是否与 lat 和 lon 的长度匹配
    # 这里假设 A 的最后一个维度是 Lon，倒数第二个是 Lat
    n_lat = len(lat)
    n_lon = len(lon)
    
    if A.shape[-2] != n_lat or A.shape[-1] != n_lon:
        raise ValueError(
            f"Dimension mismatch: Array shape {A.shape} does not match Lat ({n_lat}) and Lon ({n_lon}) in the last two dimensions."
        )

    # --- 计算权重 ---
    # 权重仅取决于经纬度网格，形状为 (n_lat, n_lon)，可以被广播到 A 的形状
    lat_rad = np.deg2rad(lat)
    lon_rad = np.deg2rad(lon)
    dlat = np.abs(lat_rad[1] - lat_rad[0])
    dlon = np.abs(lon_rad[1] - lon_rad[0])

    # area 的形状是
    # 使用 newaxis 将 (lat,) 和 (lon,) 变成 (lat, 1) 和 (lon,) 以便广播计算
    area = (R ** 2) * dlon * np.cos(lat_rad[:, np.newaxis]) * dlat
    
    # --- 计算误差 ---
    error = A - B
    
    # --- 处理掩膜 ---
    if mask is None:
        # mask 的形状需要与 A/B 一致
        # ~np.isnan 自动广播维度 (n_lat, n_lon) 到 A 的形状 (..., n_lat, n_lon)
        mask = ~np.isnan(A) & ~np.isnan(B)
    else:
        mask = np.asarray(mask) & ~np.isnan(A) & ~np.isnan(B)
    
    if not mask.any():
        print('aw_rmse: Warning - No valid (non-NaN) data points found.')
        # 根据需求返回 NaN 或 0，这里为了保持形状一致返回 NaN
        return np.nan

    # --- 计算加权 RMSE ---
    # 公式: sqrt( sum(area * error^2 * mask) / sum(area * mask) )
    # 使用 np.where 将无效区域的误差设为 0，权重设为 0 (或者在 mask 为 False 的地方设为 0)
    
    # 将无效区域的值置为 0，避免影响求和
    error_valid = np.where(mask, error, 0.0)
    area_valid  = np.where(mask, area,  0.0)
    
    # 沿着最后两个轴 求和
    sum_squared_error = np.sum(area_valid * (error_valid ** 2), axis=(-2, -1))
    sum_area = np.sum(area_valid, axis=(-2, -1))
    
    # 避免除以 0
    with np.errstate(divide='ignore', invalid='ignore'):
        mean_weighted_squared_error = sum_squared_error / sum_area
    
    rmse = np.sqrt(mean_weighted_squared_error)
    
    return rmse


def rmse(A,B, nan=False):
    '''
    A,B 都是2D 数组  
    nan 意思是数组中是否存在nan
    '''
    A,B = to_nparray(A,B)
    mask = (~np.isnan(A)) & (~np.isnan(B))
    print('rmse: Nan detected, using np.nanmean to calc rmse') if not mask.all() else None

    if nan==True:
        return np.sqrt(np.mean(np.square(A-B)))
    else:
        return np.sqrt(np.nanmean(np.square(A-B)))


def CI(data: np.ndarray, confidence: float = 0.95) -> tuple:
    """
    Calculate the confidence interval for the mean of a dataset.

    Parameters
    ----------
    data : array_like
        1D array of observations.
    confidence : float, optional
        Confidence level, by default 0.95 (95% CI).
        Common values: 0.90, 0.95, 0.99.

    Returns
    -------
    mean : float
        Sample mean of the data.
    ci : tuple[float, float]
        (lower, upper) bounds of the confidence interval.

    Examples
    --------
    >>> data = [1.2, 1.5, 1.3, 1.8, 1.4, 1.6]
    >>> mean, ci = confidence_interval(data)
    >>> print(f"Mean: {mean:.4f}, 95% CI: ({ci[0]:.4f}, {ci[1]:.4f})")
    Mean: 1.4667, 95% CI: (1.2736, 1.6598)
    """
    data = np.asarray(data, dtype=float)

    if data.ndim != 1:
        raise ValueError(f"data must be 1D, got shape {data.shape}")
    if len(data) < 2:
        raise ValueError("data must have at least 2 observations")
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be between 0 and 1, got {confidence}")

    mean = np.mean(data)
    ci = stats.t.interval(
        confidence=confidence,
        df=len(data) - 1,
        loc=mean,
        scale=stats.sem(data)
    )
    return mean, ci








##########################   Below is Application ##################

class Checker:
    def __init__(self,lat,lon):
        self.lat = lat
        self.lon = lon

    def check_dda3(self, *dds):
        results = []
        for da in dds:
            if 'time' in da.dims:
                da = da.rename({'time': 'B'})  # 返回新的对象
            if 'valid_time' in da.dims:
                da = da.rename({'valid_time': 'B'})  # 返回新的对象
            if 'B' not in da.dims:
                da = da.expand_dims('B').transpose('B',...)  # 增加新的维度
            da = da.sel(lat=self.lat,lon=self.lon, method='nearest')
            da['lat'] = self.lat
            da['lon'] = self.lon
            results.append(da)
        return tuple(results)  if len(results)!=1 else results[0]


class EvaluationERA5(Checker):
    def __init__(self,var,plev,lat,lon,savedir:Optional[Path]=None):
        ''' 输入评估范围,是全部无条件子集 '''
        Checker.__init__(self,lat,lon)
        if isinstance(var,list):
            self.var = var
        else:
            logger.warning(f'Convert var-{var} from str to list')
            self.var = [var]
        if max(plev)<1100:
            print('plev should be in Pa, now is hPa, already convert automalically')
            self.plev = [p*100 for p in plev]
        else:
            self.plev = plev
        self.lat = lat
        self.lon = lon
        # 处理 savedir 类型转换
        if savedir is not None and isinstance(savedir, str):
            logger.warning(f'savedir is str, converting to Path: {savedir}')
            savedir = Path(savedir)
        self.savedir = savedir
        os.makedirs(self.savedir, exist_ok=True) if savedir is not None else None

    def mean(self,obs,smp):
        obs,smp = self.check_dda3(obs,smp)
        # 调整inf 或 nan
        for plev in self.plev:
            fig,axes = create_subplots(len(self.var)*3,3,figtitle=None, top=0.93)
            for j, var in enumerate(self.var):  
                # data prepare
                obs_mean = obs.sel(plev=plev,var=var,lat=self.lat,lon=self.lon).mean(dim='B').values
                smp_mean = smp.sel(plev=plev,var=var,lat=self.lat,lon=self.lon).mean(dim='B').values
                dif_mean = smp_mean-obs_mean
                rmse = np.sqrt(np.mean(np.square(dif_mean)))
                global_min = min(obs_mean[np.isfinite(obs_mean)].min(), smp_mean[np.isfinite(smp_mean)].min())
                global_max = max(obs_mean[np.isfinite(obs_mean)].max(), smp_mean[np.isfinite(smp_mean)].max())
                level = np.linspace(global_min, global_max,31)
                level_dif = np.linspace(np.min(dif_mean[np.isfinite(dif_mean)]),np.max(dif_mean[np.isfinite(dif_mean)]),31)
                # obs contourf
                im0 = axes[j, 0].contourf(obs_mean,cmap='viridis',levels=level)
                axes[j, 0].set_title(f'ERA5_mean - {var} - {plev/100}')
                axes[j, 0].axis('off')
                fig.colorbar(im0,ax=axes[j, 0])
                # sample contourf
                im1 = axes[j, 1].contourf(smp_mean,cmap='viridis',levels=level)
                axes[j, 1].set_title(f'Ensemble_mean - {var} - {plev/100}')
                axes[j, 1].axis('off')
                fig.colorbar(im1,ax=axes[j, 1])
                # diff contourf
                im2 = axes[j, 2].contourf(dif_mean,cmap='RdBu',levels=level_dif)
                axes[j, 2].set_title(f'Diff_of_mean - rmse:{rmse}')
                axes[j, 2].axis('off')
                fig.colorbar(im2,ax=axes[j, 2])
            plt.tight_layout()
            fig.show()
            fig.savefig(self.savedir / f'Eva_ERA5_mean_{plev/100}_{len(smp.B.values)}.png') if self.savedir is not None else None


    def variance(self,obs,smp):
        obs,smp = self.check_dda3(obs,smp)
        for plev in self.plev:
            fig,axes = create_subplots(len(self.var)*2,2,figtitle=f'Atmosphere var obs{len(obs.B)} Ensemble{len(smp.B)}', top=0.9)
            for j,var in enumerate(self.var):
                # data prepare
                obs_var = obs.sel(plev=plev,var=var,lat=self.lat,lon=self.lon).var(dim='B').values
                smp_var = smp.sel(plev=plev,var=var,lat=self.lat,lon=self.lon).var(dim='B').values
                global_min = np.nanmin([obs_var, smp_var])
                global_max = np.nanmax([obs_var, smp_var])
                level = np.linspace(global_min, global_max,51)
                # obs contourf
                im0 = axes[j, 0].contourf(obs_var,cmap='viridis',levels=level)
                axes[j, 0].set_title(f'ERA5_var - {var} - {plev/100}')
                axes[j, 0].axis('off')
                # sample contourf
                im1 = axes[j, 1].contourf(smp_var,cmap='viridis',levels=level)
                axes[j, 1].set_title(f'Ensemble_var - {var} - {plev/100}')
                axes[j, 1].axis('off')
                # colorbar 
                fig.colorbar(im0,ax=axes[j, 0])
                fig.colorbar(im1,ax=axes[j, 1])
            plt.tight_layout()
            fig.savefig(self.savedir / f'Eva_ERA5_var_{plev/100}_{len(smp.B.values)}.png') if self.savedir is not None else None



    def dps(self,obs,smp):
        obs,smp = self.check_dda3(obs,smp)
        for plev in self.plev:
            fig,axes = create_subplots(len(self.var)*5,5,figtitle=f'Atmosphere from Sat —— DPS evaluation obs{len(obs.B)} Ensemble{len(smp.B)}', top=0.93)
            for j, var in enumerate(self.var):  
                # data prepare
                obs_mean = obs.sel(plev=plev,var=var,lat=self.lat,lon=self.lon).mean(dim='B').values
                smp_ens  = smp.sel(plev=plev,var=var,lat=self.lat,lon=self.lon).values
                smp_mean = smp.sel(plev=plev,var=var,lat=self.lat,lon=self.lon).mean(dim='B').values
                smp_var = smp.sel(plev=plev,var=var,lat=self.lat,lon=self.lon).var(dim='B').values
                dif_mean = smp_mean-obs_mean
                rmse  = np.sqrt(np.mean(np.square(dif_mean)))
                armse = aw_rmse(obs_mean,smp_mean,self.lat,self.lon)
                # colorbar level
                global_min = min(obs_mean[np.isfinite(obs_mean)].min(), smp_mean[np.isfinite(smp_mean)].min())
                global_max = max(obs_mean[np.isfinite(obs_mean)].max(), smp_mean[np.isfinite(smp_mean)].max())
                level = np.linspace(global_min, global_max,31)
                level_dif = np.linspace(np.min(dif_mean[np.isfinite(dif_mean)]),np.max(dif_mean[np.isfinite(dif_mean)]),31)
                level_var = None if np.min(smp_var[np.isfinite(smp_var)])==np.max(smp_var[np.isfinite(smp_var)]) else np.linspace(np.min(smp_var[np.isfinite(smp_var)]),np.max(smp_var[np.isfinite(smp_var)]),31)
                # obs contourf
                im0 = axes[j, 0].contourf(obs_mean,cmap='viridis',levels=level)
                axes[j, 0].set_title(f'ERA5_mean - {var} - {plev/100}')
                axes[j, 0].axis('off')
                fig.colorbar(im0,ax=axes[j, 0])
                # sample contourf
                im1 = axes[j, 1].contourf(smp_mean,cmap='viridis',levels=level)
                axes[j, 1].set_title(f'Ensemble_mean - {var} - {plev/100}') 
                axes[j, 1].axis('off')
                fig.colorbar(im1,ax=axes[j, 1])
                # var contourf
                # 算一下CRPS
                crps = calculate_crps(smp_ens,obs_mean)
                im2 = axes[j,2].contourf(smp_var,cmap='viridis',levels=level_var)
                axes[j,2].set_title(f'Ensemble_var - {var} - {plev/100} - crps:{crps:.3f}')   
                axes[j,2].axis('off')
                fig.colorbar(im2,ax=axes[j, 2])
                # rmse contourf
                im3 = axes[j, 3].contourf(dif_mean,cmap='viridis',levels=level_dif)
                axes[j, 3].set_title(f'Ensemble_mean - Obs')
                axes[j, 3].axis('off')
                fig.colorbar(im3,ax=axes[j, 3])
                # gen-obs scatter (简洁版)
                obs_flat = obs_mean.flatten()
                smp_flat = smp_mean.flatten()
                mask = np.isfinite(obs_flat) & np.isfinite(smp_flat)
                # 计算场相关系数，【0，1】是为了取y和x的相关系数，最终结果是一个协相关矩阵。
                corr = np.corrcoef(obs_flat[mask], smp_flat[mask])[0,1]  
                im4 = axes[j,4].scatter(obs_flat[mask], smp_flat[mask], alpha=0.6, s=15, c='steelblue')
                lims = [min(obs_flat[mask].min(), smp_flat[mask].min()), 
                        max(obs_flat[mask].max(), smp_flat[mask].max())]
                axes[j,4].plot(lims, lims, 'r--', alpha=0.8)
                axes[j,4].set_xlim(lims)
                axes[j,4].set_ylim(lims)
                axes[j,4].set_xlabel('ERA5')
                axes[j,4].set_ylabel('Ensemble')
                axes[j,4].set_title(f'pcc={corr:.3f},rmse={rmse:.2f},armse={armse:.2f}')
                axes[j,4].grid(True, alpha=0.3)
            plt.tight_layout()
            fig.savefig(self.savedir / f'Eva_ERA5_DPS_{plev/100}.png') if self.savedir is not None else None



    def psd_region(self,obs,smp):
        obs,smp = self.check_dda3(obs,smp)
        ''' get psd '''
        obs = obs.where(np.isfinite(obs), 0)
        smp = smp.where(np.isfinite(smp), 0)
        fig,axes = create_subplots(len(self.var)*len(self.plev),len(self.plev),subfig_scale=(5,3),figtitle=f'power spectral evaluation of Atmosphere obs{len(obs.B)} Ensemble{len(smp.B)}')
        for j,var in enumerate(tqdm(self.var)):
            for i,plev in enumerate(self.plev):
                # 观测  数据
                obs_psd = obs.sel(plev=plev,var=var,lat=self.lat,lon=self.lon).values
                lamda,psd = [],[]
                for b in range(obs_psd.shape[0]):
                    lamda_, psd_ = lamda_psd_region(obs_psd[b])
                    lamda.append(lamda_)
                    psd.append(psd_)
                lamda_obs = np.stack(lamda).mean(axis=0)
                psd_obs = np.stack(psd).mean(axis=0)

                # 生成 数据
                smp_psd = smp.sel(plev=plev,var=var,lat=self.lat,lon=self.lon).values
                lamda,psd = [],[]
                for b in range(smp_psd.shape[0]):
                    lamda_, psd_ = lamda_psd_region(smp_psd[b])
                    lamda.append(lamda_)
                    psd.append(psd_)
                lamda_smp = np.stack(lamda).mean(axis=0)
                psd_smp = np.stack(psd).mean(axis=0)
                # 绘图
                axes[j,i].loglog(lamda_obs,psd_obs,color='blue', linestyle='-',linewidth=0.8,label='obs')
                axes[j,i].loglog(lamda_smp,psd_smp,color='red', linestyle='-',linewidth=0.8,label='smp')
                axes[j,i].set_title(f'var:{var} plev:{plev}')
                axes[j,i].set_xlabel('lamda')
                axes[j,i].set_ylabel('PSD')
                axes[j,i].set_xlim(50, 80000)
                axes[j,i].set_xticks([100, 1000, 10000])
                axes[j,i].set_xticklabels(['10$^2$', '10$^3$', '10$^4$'])
                axes[j,i].legend()
        plt.tight_layout()
        fig.savefig(self.savedir / f'Eva_ERA5_psd_region_obs{len(obs.B.values)}_smp{len(smp.B.values)}.png') if self.savedir is not None else None



    def psd_global(self,obs,smp):
        obs,smp = self.check_dda3(obs,smp)
        obs = obs.where(np.isfinite(obs), 0)
        smp = smp.where(np.isfinite(smp), 0)
        ''' get psd '''
        fig,axes = create_subplots(len(self.var)*len(self.plev),len(self.plev),subfig_scale=(5,3),figtitle=f'power spectral evaluation of Atmosphere obs{len(obs.B)} Ensemble{len(smp.B)}')
        for j,var in enumerate(tqdm(self.var,desc='Calculationg global PSD')):
            for i,plev in enumerate(self.plev):
                # 观测  数据
                obs_psd = obs.sel(plev=plev,var=var,lat=self.lat,lon=self.lon).values
                lamda,psd = [],[]
                for b in range(obs_psd.shape[0]):
                    lamda_, psd_ = lamda_psd_global(obs_psd[b],device='cpu',l_truncation_factor=1.0)
                    lamda.append(lamda_)
                    psd.append(psd_)
                lamda_obs = np.stack(lamda).mean(axis=0)
                psd_obs = np.stack(psd).mean(axis=0)
                # 生成 数据
                smp_psd = smp.sel(plev=plev,var=var,lat=self.lat,lon=self.lon).values
                lamda,psd = [],[]

                for b in range(smp_psd.shape[0]):
                    lamda_, psd_ = lamda_psd_global(smp_psd[b],device='cpu',l_truncation_factor=1.0)
                    lamda.append(lamda_)
                    psd.append(psd_)

                lamda_smp = np.stack(lamda).mean(axis=0)
                psd_smp = np.stack(psd).mean(axis=0)
                # 绘图
                axes[j,i].loglog(lamda_obs,psd_obs,color='blue', linestyle='-',linewidth=0.8,label='obs')
                axes[j,i].loglog(lamda_smp,psd_smp,color='red', linestyle='-',linewidth=0.8,label='smp')
                axes[j,i].set_title(f'var:{var} plev:{plev}')
                axes[j,i].set_xlabel('lamda')
                axes[j,i].set_ylabel('PSD')
                axes[j,i].legend()
                axes[j,i].set_xlim(50, 80000)
                axes[j,i].set_xticks([100, 1000, 10000])
                axes[j,i].set_xticklabels(['10$^2$', '10$^3$', '10$^4$'])
                axes[j,i].invert_xaxis()
        plt.tight_layout()
        return fig


    def minmax(self,obs,smp):
        obs,smp = self.check_dda3(obs,smp)
        obs = obs.where(np.isfinite(obs), 0)
        smp = smp.where(np.isfinite(smp), 0)
        fig,axes = create_subplots(len(self.var),1,subfig_scale=(7, 3),figtitle=f'minmax evaluation of Atmospher obs{len(obs.B)} Ensemble{len(smp.B)}')
        for j,var in enumerate(tqdm(self.var)):
            obs_min_list,obs_max_list,smp_min_list,smp_max_list = [],[],[],[]
            for i,plev in enumerate(self.plev):
                obs_min_list.append(obs.sel(plev=plev,var=var,lat=self.lat,lon=self.lon).values.min())
                obs_max_list.append(obs.sel(plev=plev,var=var,lat=self.lat,lon=self.lon).values.max())
                smp_min_list.append(smp.sel(plev=plev,var=var,lat=self.lat,lon=self.lon).values.min())
                smp_max_list.append(smp.sel(plev=plev,var=var,lat=self.lat,lon=self.lon).values.max())
            axes[j].set_title(f'var:{var}')
            axes[j].plot(self.plev,obs_min_list,marker='o',color='green', markersize=3, linestyle='-',linewidth=1,label='obs_min')
            axes[j].plot(self.plev,obs_max_list,marker='o',color='green', markersize=3, linestyle='-',linewidth=1,label='obs_max')
            axes[j].plot(self.plev,smp_min_list,marker='s',color='blue', markersize=3, linestyle='-',linewidth=1,label='smp_min')
            axes[j].plot(self.plev,smp_max_list,marker='s',color='blue', markersize=3, linestyle='-',linewidth=1,label='smp_max')
            axes[j].legend()
        plt.tight_layout()
        fig.savefig(self.savedir / f'Eva_ERA5_minmax_obs{len(obs.B.values)}_smp{len(smp.B.values)}.png') if self.savedir is not None else None


    def pcc_heatmap(self,obs,smp,title=''):
        obs,smp = self.check_dda3(obs,smp)
        obs = obs.sel(plev=self.plev,var=self.var,lat=self.lat,lon=self.lon).mean(dim='B')
        smp = smp.sel(plev=self.plev,var=self.var,lat=self.lat,lon=self.lon).mean(dim='B')
        coor_matrix = np.zeros((obs.shape[0],obs.shape[1]))
        for j in range(obs.shape[0]):
            for i in range(obs.shape[1]):
                coor_matrix[j,i] = np.corrcoef(obs[j,i].values.flatten(), smp[j,i].values.flatten())[0, 1]
        fig,ax = plt.subplots(figsize=(20, 5))
        sns.heatmap(coor_matrix, ax=ax, cmap='coolwarm', center=0, annot=True, fmt=".2f", linewidths=.5)
        ax.set_title(f'PCC heatmap {title}')
        ax.set_xlabel('Plev')
        ax.set_xticklabels(self.plev)
        ax.set_ylabel('var')
        ax.set_yticklabels(self.var)
        plt.tight_layout()
        fig.savefig(self.savedir / f'Eva_ERA5_pcc_heatmap_{title}.png') if self.savedir is not None else None


    def rmse_heatmap(self,obs,smp,title=''):
        obs,smp = self.check_dda3(obs,smp)
        obs = obs.sel(plev=self.plev,var=self.var,lat=self.lat,lon=self.lon).mean(dim='B')
        smp = smp.sel(plev=self.plev,var=self.var,lat=self.lat,lon=self.lon).mean(dim='B')
        rmse_matrix = np.zeros((obs.shape[0],obs.shape[1]))
        for j in range(obs.shape[0]):
            for i in range(obs.shape[1]):
                rmse_matrix[j,i] = aw_rmse(obs[j,i].values, smp[j,i].values, self.lat, self.lon)
        fig,ax = plt.subplots(figsize=(20, 5))
        sns.heatmap(rmse_matrix, ax=ax, cmap='coolwarm', center=0, annot=True, fmt=".2f", linewidths=.5)
        ax.set_title(f'RMSE heatmap {title}')
        ax.set_xlabel('Plev')
        ax.set_xticklabels(self.plev)
        ax.set_ylabel('var')
        ax.set_yticklabels(self.var)
        plt.tight_layout()
        fig.savefig(self.savedir / f'Eva_ERA5_rmse_heatmap_{title}.png') if self.savedir is not None else None


    def improvement_heatmap(self, obs, bkg, ana, title='', figsize=(20, 5), mask_mode='common'):
        """
        绘制 analysis 相对于 background 的 RMSE 误差降低率热力图。

        Parameters
        ----------
        obs, bkg, ana : xr.DataArray
            观测、背景场、分析场，dda3 格式。
        title : str
            图标题后缀（如 t_switch 值）。
        figsize : tuple
        mask_mode : str, default 'common'
            - 'common': 只用 obs/bkg/ana 三者都有数据的位置计算，保证公平比较。
            - 'obs_only': bkg 和 ana 各自独立用与 obs 的有效重叠区域计算。

        Returns
        -------
        improvement_matrix : np.ndarray, shape (n_var, n_plev)
            Error Reduction (%) 矩阵。正值表示 analysis 优于 background。
        df : pd.DataFrame
            每个 (var, plev) 对应的 rmse_bkg、rmse_ana、error_reduction(%)。
        """
        obs, bkg, ana = self.check_dda3(obs, bkg, ana)

        # 统一选取评估子集并做 ensemble mean
        kwargs = dict(plev=self.plev, var=self.var, lat=self.lat, lon=self.lon)
        obs = obs.sel(**kwargs).mean(dim='B')
        bkg = bkg.sel(**kwargs).mean(dim='B')
        ana = ana.sel(**kwargs).mean(dim='B')

        n_var, n_plev = obs.shape[0], obs.shape[1]
        bkg_rmse = np.zeros((n_var, n_plev))
        ana_rmse = np.zeros((n_var, n_plev))
        improvement = np.zeros((n_var, n_plev))

        for j in range(n_var):
            for i in range(n_plev):
                obs_2d = obs[j, i].values
                bkg_2d = bkg[j, i].values
                ana_2d = ana[j, i].values
                if mask_mode == 'common':
                    # 统一公共区域：obs、bkg、ana 三者均有效才参与计算
                    common_mask = np.isfinite(obs_2d) & np.isfinite(bkg_2d) & np.isfinite(ana_2d)
                    bkg_rmse[j, i] = aw_rmse(obs_2d, bkg_2d, self.lat, self.lon, mask=common_mask)
                    ana_rmse[j, i] = aw_rmse(obs_2d, ana_2d, self.lat, self.lon, mask=common_mask)
                elif mask_mode == 'obs_only':
                    # 各自独立与 obs 比较，mask 由 aw_rmse 内部根据各自有效区域决定
                    bkg_rmse[j, i] = aw_rmse(obs_2d, bkg_2d, self.lat, self.lon)
                    ana_rmse[j, i] = aw_rmse(obs_2d, ana_2d, self.lat, self.lon)
                else:
                    raise ValueError(f"Unknown mask_mode: {mask_mode}, choose 'common' or 'obs_only'")
                if bkg_rmse[j, i] == 0 or not np.isfinite(bkg_rmse[j, i]):
                    improvement[j, i] = np.nan
                else:
                    improvement[j, i] = (bkg_rmse[j, i] - ana_rmse[j, i]) / bkg_rmse[j, i] * 100.0

        # 生成带 % 的标注文字
        annot = np.empty_like(improvement, dtype=object)
        for j in range(n_var):
            for i in range(n_plev):
                if np.isfinite(improvement[j, i]):
                    annot[j, i] = f"{improvement[j, i]:+.1f}%"
                else:
                    annot[j, i] = "N/A"

        # 对称 colorbar
        vmax = np.nanmax(np.abs(improvement))
        if not np.isfinite(vmax) or vmax == 0:
            vmax = 1.0

        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(
            improvement, ax=ax, cmap='RdYlGn', center=0,
            vmin=-vmax, vmax=vmax,
            annot=annot, fmt='', linewidths=.5,
            cbar_kws={'label': 'Error Reduction (%)'}
        )

        mean_improvement = np.nanmean(improvement)
        ax.set_title(f'Analysis Improvement (ER) {title} | Mean: {mean_improvement:+.1f}%')
        ax.set_xlabel('Plev')
        ax.set_xticklabels(self.plev)
        ax.set_ylabel('var')
        ax.set_yticklabels(self.var, rotation=0)
        plt.tight_layout()


        safe_title = str(title).replace('/', '_').replace(' ', '_')
        if self.savedir is not None:
            fig.savefig(self.savedir / f'Eva_ERA5_improvement_heatmap_{safe_title}.png')

        df = pd.DataFrame({
            'var': np.repeat(self.var, n_plev),
            'plev': np.tile(self.plev, n_var),
            'rmse_bkg': bkg_rmse.ravel(),
            'rmse_ana': ana_rmse.ravel(),
            'error_reduction(%)': improvement.ravel(),
        })

        return improvement, df


    def var_plev_plot(self, obs: xr.DataArray, smps: Union[xr.DataArray, List[xr.DataArray]]):
        if isinstance(smps, xr.DataArray): smps = [smps]
        if not smps: return
        obs = self.check_dda3(obs)
        smps = [self.check_dda3(s) for s in smps]

        n_vars = len(self.var)
        fig, axes = create_subplots(n_vars, 1, subfig_scale=(9, 3))
        
        obs_loc = obs.sel(var=self.var, lat=self.lat, lon=self.lon)
        smps_loc = [s.sel(var=self.var, lat=self.lat, lon=self.lon) for s in smps]

        for j, v in enumerate(self.var):
            rmse_list = []
            for smp_loc in smps_loc:
                rmse_list.append(aw_rmse(obs_loc.sel(var=v, plev=self.plev).values, smp_loc.sel(var=v, plev=self.plev).values, self.lat, self.lon).squeeze())
            
            ax = axes[j, 0]
            if len(smps) > 1:
                for i, rmse in enumerate(rmse_list):
                    ax.plot(self.plev, rmse, marker='s', color=plt.cm.tab10(i), markersize=3, linestyle='-', linewidth=1, label=f'Sample {i+1}')
            else:
                ax.plot(self.plev, rmse_list[0], marker='s', color='blue', markersize=3, linestyle='-', linewidth=1, label=v)

            ax.set_title(f'Variable: {v}')
            ax.set_xlabel('Pressure (hPa)')
            ax.set_ylabel('RMSE')
            ax.invert_xaxis()
            ax.grid(True, linestyle='--', alpha=0.6)
            ax.legend()

        plt.tight_layout()
        if self.savedir:
            obs_b = obs.B.values[0] if hasattr(obs, 'B') and obs.B.size > 0 else 'N'
            smp_b = smps[0].B.values[0] if hasattr(smps[0], 'B') and smps[0].B.size > 0 else 'N'
            fig.savefig(f'{self.savedir}/var_plev_plot_{obs_b}_smp{smp_b}.png', dpi=150)


        return fig


    # def BMO_vs_AMO

    def plot_circulation_500z_t850_uv850(
        self, obs, smp, title='',
        extent=None, z_interval=40,
        wind_skip=8, wind_scale=200,
        smooth_z=False, sigma=1.5,
        figsize=(12, 6), save=True,
    ):
        """
        绘制大尺度环流对比图: T850 填色 + Z500 等值线 + UV850 风矢
        
        Parameters
        ----------
        obs, smp : xr.DataArray
            dda3 格式的观测场和样本场 (var, plev, lat, lon)
        title : str
            图标题后缀
        extent : list, optional
            [lon_min, lon_max, lat_min, lat_max], 默认使用数据范围
        z_interval : int
            Z500 等值线间隔 (gpm)
        wind_skip : int
            风矢跳过间隔 (每隔 n 格画一个箭头)
        wind_scale : int
            quiver scale 参数
        smooth_z : bool
            是否对 Z500 做高斯平滑 (posterior sampling 结果建议开启)
        sigma : float
            高斯平滑参数
        figsize : tuple
        save : bool
            是否保存图片到 self.savedir
        
        Returns
        -------
        fig : matplotlib Figure
        """
        if not HAS_CARTOPY:
            raise ImportError("cartopy is required for plot_circulation_500z_t850_uv850")
        
        obs, smp = self.check_dda3(obs, smp)
        
        # 提取需要的变量和层次 (Pa)
        t_obs = obs.sel(var='t', plev=85000).isel(B=0)
        z_obs = obs.sel(var='z', plev=50000).isel(B=0)
        u_obs = obs.sel(var='u', plev=85000).isel(B=0)
        v_obs = obs.sel(var='v', plev=85000).isel(B=0)
        
        t_smp = smp.sel(var='t', plev=85000).isel(B=0)
        z_smp = smp.sel(var='z', plev=50000).isel(B=0)
        u_smp = smp.sel(var='u', plev=85000).isel(B=0)
        v_smp = smp.sel(var='v', plev=85000).isel(B=0)
        
        # 统一 colorbar 范围
        t_min = float(min(t_obs.min().values, t_smp.min().values))
        t_max = float(max(t_obs.max().values, t_smp.max().values))
        t_pad = (t_max - t_min) * 0.05
        t_levels = np.linspace(t_min - t_pad, t_max + t_pad, 25)
        
        # Z500 等值线范围 (转为 gpm)
        z_obs_gpm = z_obs / 9.80665
        z_smp_gpm = z_smp / 9.80665
        z_min = float(min(z_obs_gpm.min().values, z_smp_gpm.min().values))
        z_max = float(max(z_obs_gpm.max().values, z_smp_gpm.max().values))
        z_contour_min = np.floor(z_min / z_interval) * z_interval
        z_contour_max = np.ceil(z_max / z_interval) * z_interval
        z_contour_levels = np.arange(z_contour_min, z_contour_max + z_interval, z_interval)
        
        # 自动计算 extent
        if extent is None:
            lon_vals = obs.lon.values
            lat_vals = obs.lat.values
            extent = [float(lon_vals.min()), float(lon_vals.max()),
                      float(lat_vals.min()), float(lat_vals.max())]
        
        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(
            1, 2,
            hspace=0.0, wspace=0.08,
            left=0.05, right=0.88, top=0.90, bottom=0.10,
        )
        
        cf = None
        panels = [
            ('ERA5 Truth', t_obs, z_obs_gpm, u_obs, v_obs),
            ('Sample',     t_smp, z_smp_gpm, u_smp, v_smp),
        ]
        
        for col_idx, (name, t_field, z_gpm, u_field, v_field) in enumerate(panels):
            ax = fig.add_subplot(gs[0, col_idx], projection=ccrs.PlateCarree())
            ax.set_extent(extent, crs=ccrs.PlateCarree())
            ax.coastlines(resolution='50m', color='#2d2d2d', linewidth=0.35, zorder=5)
            
            # T850 填色
            cf = ax.contourf(t_field.lon, t_field.lat, t_field,
                             levels=t_levels, cmap='RdYlBu_r', extend='both',
                             transform=ccrs.PlateCarree())
            
            # Z500 等值线
            if smooth_z:
                z_gpm_smooth = xr.apply_ufunc(
                    lambda x: gaussian_filter(x, sigma=sigma, mode='nearest'),
                    z_gpm,
                    dask='allowed',
                )
                cs = ax.contour(z_gpm_smooth.lon, z_gpm_smooth.lat, z_gpm_smooth,
                                levels=z_contour_levels,
                                colors='k', linewidths=0.5,
                                transform=ccrs.PlateCarree(), zorder=3)
            else:
                cs = ax.contour(z_gpm.lon, z_gpm.lat, z_gpm,
                                levels=z_contour_levels,
                                colors='k', linewidths=0.5,
                                transform=ccrs.PlateCarree(), zorder=3)
            ax.clabel(cs, inline=True, fontsize=5.5, fmt='%d', colors='k')
            
            # UV850 风矢
            u_sub = u_field[::wind_skip, ::wind_skip]
            v_sub = v_field[::wind_skip, ::wind_skip]
            qv = ax.quiver(u_sub.lon.values, u_sub.lat.values,
                           u_sub.values, v_sub.values,
                           scale=wind_scale, color='darkgreen', width=0.0035,
                           transform=ccrs.PlateCarree())
            if col_idx == 0:
                ax.quiverkey(qv, 0.88, 0.12, 10, '10 m/s', labelpos='E',
                             coordinates='axes', color='darkgreen',
                             fontproperties={'size': 5.5})
            
            # 标注
            ws_max = float(np.sqrt(u_field**2 + v_field**2).max().values)
            z_min_val = float(z_gpm.min().values)
            ax.text(0.02, 0.98, name,
                    transform=ax.transAxes, fontsize=7,
                    verticalalignment='top', color='k',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                              edgecolor='none', alpha=0.85))
            ax.text(0.98, 0.02, f'WS={ws_max:.1f}\nZmin={z_min_val:.0f}',
                    transform=ax.transAxes, fontsize=5.5,
                    verticalalignment='bottom', horizontalalignment='right',
                    color='k',
                    bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                              edgecolor='none', alpha=0.85))
            
            # 经纬度网格
            gl = ax.gridlines(draw_labels=True, linewidth=0.3, color='gray',
                              alpha=0.5, linestyle='--')
            gl.top_labels = False
            gl.right_labels = False
            if col_idx != 0:
                gl.left_labels = False
            gl.xlocator = mticker.MultipleLocator(10)
            gl.ylocator = mticker.MultipleLocator(10)
            gl.xformatter = LONGITUDE_FORMATTER
            gl.yformatter = LATITUDE_FORMATTER
        
        # colorbar
        cbar_ax = fig.add_axes([0.90, 0.20, 0.015, 0.55])
        cbar = fig.colorbar(cf, cax=cbar_ax)
        cbar.set_label('T @ 850 hPa (K)', fontsize=6.5)
        cbar.ax.tick_params(labelsize=5.5)
        
        fig.suptitle(
            f'Circulation (T850+Z500+UV850) {title}',
            fontsize=9, y=0.97, fontweight='bold',
        )
        
        if save and self.savedir is not None:
            safe_title = str(title).replace('/', '_').replace(' ', '_') if title else 'circulation'
            outpath = self.savedir / f'circulation_500z_t850_uv850_{safe_title}.png'
            fig.savefig(outpath, dpi=300, bbox_inches='tight', pad_inches=0.02)
            print(f'  Saved circulation figure: {outpath}')
        
        return fig

    def plot_z500(
        self, obs, smp, title='',
        extent=None, z_interval=400,
        smooth_z=False, sigma=1.5,
        figsize=(18, 10), save=True,
    ):
        """
        绘制 Z500 填色+等值线对比图（仅 Z500，不依赖 850hPa 数据）
        
        Parameters
        ----------
        obs, smp : xr.DataArray
            dda3 格式的观测场和样本场
        title : str
            图标题
        extent : list, optional
            [lon_min, lon_max, lat_min, lat_max]
        z_interval : int
            等值线间隔 (位势，m²/s²)
        smooth_z : bool
            是否做高斯平滑
        sigma : float
            平滑参数
        figsize : tuple
        save : bool
        
        Returns
        -------
        fig : matplotlib Figure
        """
        if not HAS_CARTOPY:
            raise ImportError("cartopy is required for plot_z500")
        
        obs, smp = self.check_dda3(obs, smp)
        
        z_obs = obs.sel(var='z', plev=50000).isel(B=0)
        z_smp = smp.sel(var='z', plev=50000).isel(B=0)
        
        # 保持位势单位（m²/s²），不转为位势高度
        z_min = float(min(z_obs.min().values, z_smp.min().values))
        z_max = float(max(z_obs.max().values, z_smp.max().values))
        z_contour_min = np.floor(z_min / z_interval) * z_interval
        z_contour_max = np.ceil(z_max / z_interval) * z_interval
        z_contour_levels = np.arange(z_contour_min, z_contour_max + z_interval, z_interval)
        
        if extent is None:
            extent = [60, 150, 0, 90]    # 东亚区域默认范围
        
        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(
            1, 2,
            hspace=0.0, wspace=0.08,
            left=0.05, right=0.88, top=0.90, bottom=0.10,
        )
        
        panels = [('ERA5 Truth', z_obs), ('Sample', z_smp)]
        
        # 统一 cmap 与 norm，确保两图色标一致
        cmap = plt.cm.RdBu_r
        norm = plt.Normalize(vmin=z_contour_min, vmax=z_contour_max)
        
        for col_idx, (name, z_data) in enumerate(panels):
            ax = fig.add_subplot(gs[0, col_idx], projection=ccrs.PlateCarree())
            ax.set_extent(extent, crs=ccrs.PlateCarree())
            ax.coastlines(resolution='50m', color='#2d2d2d', linewidth=0.35, zorder=5)
            
            if smooth_z:
                z_smooth = xr.apply_ufunc(
                    lambda x: gaussian_filter(x, sigma=sigma, mode='nearest'),
                    z_data,
                    dask='allowed',
                )
                cs = ax.contourf(z_smooth.lon, z_smooth.lat, z_smooth,
                                 levels=z_contour_levels,
                                 cmap=cmap, norm=norm,
                                 transform=ccrs.PlateCarree(), zorder=3)
                ct = ax.contour(z_smooth.lon, z_smooth.lat, z_smooth,
                                levels=z_contour_levels,
                                colors='k', linewidths=0.5,
                                transform=ccrs.PlateCarree(), zorder=4)
            else:
                cs = ax.contourf(z_data.lon, z_data.lat, z_data,
                                 levels=z_contour_levels,
                                 cmap=cmap, norm=norm,
                                 transform=ccrs.PlateCarree(), zorder=3)
                ct = ax.contour(z_data.lon, z_data.lat, z_data,
                                levels=z_contour_levels,
                                colors='k', linewidths=0.5,
                                transform=ccrs.PlateCarree(), zorder=4)
            
            ax.clabel(ct, inline=True, fontsize=5, fmt='%d', colors='k')
            
            z_min_val = float(z_data.min().values)
            ax.text(0.02, 0.98, name,
                    transform=ax.transAxes, fontsize=7,
                    verticalalignment='top', color='k',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                              edgecolor='none', alpha=0.85))
            ax.text(0.98, 0.02, f'Zmin={z_min_val:.0f}',
                    transform=ax.transAxes, fontsize=5.5,
                    verticalalignment='bottom', horizontalalignment='right',
                    color='k',
                    bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                              edgecolor='none', alpha=0.85))
            
            gl = ax.gridlines(draw_labels=True, linewidth=0.3, color='gray',
                              alpha=0.5, linestyle='--')
            gl.top_labels = False
            gl.right_labels = False
            if col_idx != 0:
                gl.left_labels = False
            gl.xlocator = mticker.MultipleLocator(10)
            gl.ylocator = mticker.MultipleLocator(10)
            gl.xformatter = LONGITUDE_FORMATTER
            gl.yformatter = LATITUDE_FORMATTER
        
        # 共享 colorbar
        cbar_ax = fig.add_axes([0.90, 0.15, 0.015, 0.60])
        fig.colorbar(cs, cax=cbar_ax, orientation='vertical', label='Z500 (m²/s²)')
        
        fig.suptitle(
            f'Z500 {title}',
            fontsize=9, y=0.97, fontweight='bold',
        )
        
        if save and self.savedir is not None:
            safe_title = str(title).replace('/', '_').replace(' ', '_') if title else 'z500'
            outpath = self.savedir / f'z500_{safe_title}.png'
            fig.savefig(outpath, dpi=300, bbox_inches='tight', pad_inches=0.02)
            print(f'  Saved Z500 figure: {outpath}')
        
        return fig

    def plot_z500_analysis(self, obs, smp, title='',
                           zonal_lat=45, meridional_lon=180,
                           extent=None, z_interval=400,
                           figsize=(20, 12), save=True):
        """
        绘制 Z500 综合分析图：Contour + Zonal PSD + Meridional PSD

        Parameters
        ----------
        obs, smp : xr.DataArray
            dda3 格式的观测场和样本场
        zonal_lat : float
            绘制 zonal PSD 的纬度（默认 45°N）
        meridional_lon : float
            绘制 meridional PSD 的经度（默认 180°E）
        extent : list, optional
            Contour 图范围 [lon_min, lon_max, lat_min, lat_max]
        z_interval : int
            Z500 等值线间隔（位势，m²/s²）
        figsize : tuple
        save : bool

        Returns
        -------
        fig : matplotlib Figure
        """
        if not HAS_CARTOPY:
            raise ImportError("cartopy is required for plot_z500_analysis")

        obs, smp = self.check_dda3(obs, smp)

        z_obs = obs.sel(var='z', plev=50000).isel(B=0)
        z_smp = smp.sel(var='z', plev=50000).isel(B=0)

        # --- 1. Contour 参数 ---
        z_min = float(min(z_obs.min().values, z_smp.min().values))
        z_max = float(max(z_obs.max().values, z_smp.max().values))
        z_contour_min = np.floor(z_min / z_interval) * z_interval
        z_contour_max = np.ceil(z_max / z_interval) * z_interval
        z_contour_levels = np.arange(z_contour_min, z_contour_max + z_interval, z_interval)
        if extent is None:
            extent = [60, 150, 0, 90]
        cmap = plt.cm.RdBu_r
        norm = plt.Normalize(vmin=z_contour_min, vmax=z_contour_max)

        # --- 2. Zonal PSD（固定纬度，沿经度 FFT）---
        z_obs_lat = z_obs.sel(lat=zonal_lat, method='nearest').values
        z_smp_lat = z_smp.sel(lat=zonal_lat, method='nearest').values
        nlon = len(z_obs_lat)
        fft_z_obs = np.fft.rfft(z_obs_lat)
        fft_z_smp = np.fft.rfft(z_smp_lat)
        psd_z_obs = np.abs(fft_z_obs)**2 / nlon
        psd_z_smp = np.abs(fft_z_smp)**2 / nlon
        k_zonal = np.arange(len(psd_z_obs))
        mre_zonal = np.mean(np.abs(psd_z_smp[1:] - psd_z_obs[1:]) / (np.abs(psd_z_obs[1:]) + 1e-10))

        # --- 3. Meridional PSD（固定经度，沿纬度 FFT）---
        z_obs_lon = z_obs.sel(lon=meridional_lon, method='nearest').values
        z_smp_lon = z_smp.sel(lon=meridional_lon, method='nearest').values
        nlat = len(z_obs_lon)
        fft_m_obs = np.fft.rfft(z_obs_lon)
        fft_m_smp = np.fft.rfft(z_smp_lon)
        psd_m_obs = np.abs(fft_m_obs)**2 / nlat
        psd_m_smp = np.abs(fft_m_smp)**2 / nlat
        k_merid = np.arange(len(psd_m_obs))
        mre_merid = np.mean(np.abs(psd_m_smp[1:] - psd_m_obs[1:]) / (np.abs(psd_m_obs[1:]) + 1e-10))

        # --- 4. 绘图布局 ---
        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(
            2, 2,
            hspace=0.25, wspace=0.18,
            left=0.05, right=0.88, top=0.92, bottom=0.08,
            height_ratios=[1.2, 1],
        )

        # 上排：Z500 Contour（左右对比）
        panels = [('ERA5 Truth', z_obs), ('Sample', z_smp)]
        for col_idx, (name, z_data) in enumerate(panels):
            ax = fig.add_subplot(gs[0, col_idx], projection=ccrs.PlateCarree())
            ax.set_extent(extent, crs=ccrs.PlateCarree())
            ax.coastlines(resolution='50m', color='#2d2d2d', linewidth=0.35, zorder=5)

            cs = ax.contourf(z_data.lon, z_data.lat, z_data,
                             levels=z_contour_levels,
                             cmap=cmap, norm=norm,
                             transform=ccrs.PlateCarree(), zorder=3)
            ct = ax.contour(z_data.lon, z_data.lat, z_data,
                            levels=z_contour_levels,
                            colors='k', linewidths=0.5,
                            transform=ccrs.PlateCarree(), zorder=4)
            ax.clabel(ct, inline=True, fontsize=5, fmt='%d', colors='k')

            z_min_val = float(z_data.min().values)
            ax.text(0.02, 0.98, name,
                    transform=ax.transAxes, fontsize=8,
                    verticalalignment='top', color='k',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                              edgecolor='none', alpha=0.85))
            ax.text(0.98, 0.02, f'Zmin={z_min_val:.0f}',
                    transform=ax.transAxes, fontsize=6,
                    verticalalignment='bottom', horizontalalignment='right',
                    color='k',
                    bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                              edgecolor='none', alpha=0.85))

            gl = ax.gridlines(draw_labels=True, linewidth=0.3, color='gray',
                              alpha=0.5, linestyle='--')
            gl.top_labels = False
            gl.right_labels = False
            if col_idx != 0:
                gl.left_labels = False
            gl.xlocator = mticker.MultipleLocator(10)
            gl.ylocator = mticker.MultipleLocator(10)
            gl.xformatter = LONGITUDE_FORMATTER
            gl.yformatter = LATITUDE_FORMATTER

        # 共享 colorbar（contour）
        cbar_ax = fig.add_axes([0.90, 0.56, 0.012, 0.32])
        fig.colorbar(cs, cax=cbar_ax, orientation='vertical', label='Z500 (m²/s²)')

        # 下排左：Zonal PSD
        ax_z = fig.add_subplot(gs[1, 0])
        ax_z.semilogy(k_zonal[1:], psd_z_obs[1:], 'b-', label='ERA5 Truth', alpha=0.8, linewidth=1.5)
        ax_z.semilogy(k_zonal[1:], psd_z_smp[1:], 'r-', label='Sample', alpha=0.8, linewidth=1.5)
        ax_z.axvline(x=0, color='gray', linestyle='--', alpha=0.3)
        ax_z.set_xlabel('Zonal Wavenumber k (cycles per 360°)')
        ax_z.set_ylabel('PSD (per wavenumber)')
        ax_z.set_title(f'Zonal PSD @ {zonal_lat}°N  MRE={mre_zonal:.4f}')
        ax_z.legend(fontsize=8)
        ax_z.grid(True, alpha=0.3)

        # 下排右：Meridional PSD
        ax_m = fig.add_subplot(gs[1, 1])
        ax_m.semilogy(k_merid[1:], psd_m_obs[1:], 'b-', label='ERA5 Truth', alpha=0.8, linewidth=1.5)
        ax_m.semilogy(k_merid[1:], psd_m_smp[1:], 'r-', label='Sample', alpha=0.8, linewidth=1.5)
        ax_m.axvline(x=0, color='gray', linestyle='--', alpha=0.3)
        ax_m.set_xlabel('Meridional Wavenumber k (cycles per 180°)')
        ax_m.set_ylabel('PSD (per wavenumber)')
        ax_m.set_title(f'Meridional PSD @ {meridional_lon}°E  MRE={mre_merid:.4f}')
        ax_m.legend(fontsize=8)
        ax_m.grid(True, alpha=0.3)

        fig.suptitle(
            f'Z500 Analysis {title}',
            fontsize=11, y=0.97, fontweight='bold',
        )

        if save and self.savedir is not None:
            safe_title = str(title).replace('/', '_').replace(' ', '_') if title else 'z500_analysis'
            outpath = self.savedir / f'z500_analysis_{safe_title}.png'
            fig.savefig(outpath, dpi=300, bbox_inches='tight', pad_inches=0.02)
            print(f'  Saved Z500 analysis figure: {outpath}')

        return fig


class EvaluationERA5s(Checker):

    def __init__(self,var,lat,lon,savedir=None):
        Checker.__init__(self,lat,lon)
        if isinstance(var,list):
            self.var = var
        else:
            logger.warning(f'Convert var-{var} from str to list')
            self.var = [var]
        self.lat = lat
        self.lon = lon
        # 处理 savedir 类型转换
        if savedir is not None and isinstance(savedir, str):
            logger.warning(f'savedir is str, converting to Path: {savedir}')
            savedir = Path(savedir)
        self.savedir = savedir
        os.makedirs(self.savedir,exist_ok=True) if self.savedir is not None else None

    def dps(self,obs,smp):
        '''  对DPS结果进行评估, 实际应用场景即这个场景
        Input: 
            obs: 观测的dda3格式, 维度为(B,var,lat,lon)
            smp: 生成的dda3格式, 维度为(B,var,lat,lon)
        '''
        obs,smp = self.check_dda3(obs,smp)
        obs_mean,smp_mean = obs.mean(dim='B',keepdims=False),smp.mean(dim='B',keepdims=False)
        fig,axes = create_subplots(len(self.var)*5,5, subfig_scale=(5, 3), figtitle=None, top=0.9)
        for j,v in enumerate(self.var):
            obs_mean.sel(var=v,lat=self.lat,lon=self.lon).plot.contourf(ax=axes[j*5,0])
            smp_mean.sel(var=v,lat=self.lat,lon=self.lon).plot.contourf(ax=axes[j*5,1])
            (obs_mean-smp_mean).sel(var=v,lat=self.lat,lon=self.lon).plot.contourf(ax=axes[j*5,2])
            smp.var(dim='B',keepdims=False).sel(var=v,lat=self.lat,lon=self.lon).plot.contourf(ax=axes[j*5,3])
            # sacatter plot
            axes[j*5,4].plot(obs.sel(var=v,lat=self.lat,lon=self.lon).values.flatten(),
                           smp.sel(var=v,lat=self.lat,lon=self.lon).values.flatten(),
                           marker='o',color='blue', markersize=3, linestyle='-',linewidth=1)
            axes[j*5,4].set_title(f"aw_rmse:{aw_rmse(obs_mean.sel(var=v,lat=self.lat,lon=self.lon).values,smp_mean.sel(var=v,lat=self.lat,lon=self.lon).values,self.lat,self.lon):.2f}")
        fig.savefig(self.savedir+f'Eva_ERA5_dps_obs{len(obs.B.values)}_smp{len(smp.B.values)}.png') if self.savedir is not None else None



class EvaluationHima(Checker):
    def __init__(self,channel,lat,lon,savedir=None):
        ''' 输入评估范围,是全部无条件子集 '''
        Checker.__init__(self,lat,lon)
        if not isinstance(channel[0],str):
            channel = [f'Hima{i}' for i in channel]
        self.channel = channel
        self.lat = lat
        self.lon = lon
        # 处理 savedir 类型转换
        if savedir is not None and isinstance(savedir, str):
            logger.warning(f'savedir is str, converting to Path: {savedir}')
            savedir = Path(savedir)
        self.savedir = savedir
        os.makedirs(self.savedir,exist_ok=True) if self.savedir is not None else None

    def mean(self,obs,smp):
        obs,smp = self.check_dda3(obs,smp)
        for channel in self.channel:
            fig,axes = create_subplots(3,3,figtitle=f'HIMA mean channel{channel}')
            obs_mean = obs.sel(channel=channel,lat=self.lat,lon=self.lon).mean(dim='B').values
            smp_mean = smp.sel(channel=channel,lat=self.lat,lon=self.lon).mean(dim='B').values
            dif_mean = smp_mean-obs_mean
            rmse = np.sqrt(np.mean(np.square(dif_mean)))
            global_min = min(obs_mean[np.isfinite(obs_mean)].min(), smp_mean[np.isfinite(smp_mean)].min())
            global_max = max(obs_mean[np.isfinite(obs_mean)].max(), smp_mean[np.isfinite(smp_mean)].max())
            level = np.linspace(global_min, global_max,31)
            level_dif = np.linspace(np.min(dif_mean[np.isfinite(dif_mean)]),np.max(dif_mean[np.isfinite(dif_mean)]),31)
            im0 = axes[0].contourf(obs_mean,cmap='viridis',levels=level)
            im1 = axes[1].contourf(smp_mean,cmap='viridis',levels=level)
            im2 = axes[2].contourf(dif_mean,cmap='RdBu',levels=level_dif)
            axes[0].set_title(f'ERA5_mean - channel{channel}')
            axes[1].set_title(f'Ensemble_mean - channel{channel}')
            axes[2].set_title(f'Diff - rmse{rmse}')
            # 去axis
            axes[0].axis('off')
            axes[1].axis('off')
            axes[2].axis('off')
            fig.colorbar(im0,ax=axes[0])
            fig.colorbar(im1,ax=axes[1])
            fig.colorbar(im2,ax=axes[2])
            plt.tight_layout()
            fig.savefig(self.savedir+f'Eva_HIMA_mean_{channel}.png') if self.savedir is not None else None

        return fig

    def var(self,obs,smp):
        obs,smp = self.check_dda3(obs,smp)
        for channel in self.channel:
            fig,axes = create_subplots(2,2,figtitle=f'HIMA var channel{channel}')
            obs_var = obs.sel(channel=channel,lat=self.lat,lon=self.lon).var(dim='B').values
            smp_var = smp.sel(channel=channel,lat=self.lat,lon=self.lon).var(dim='B').values
            global_min = min(obs_var[np.isfinite(obs_var)].min(), smp_var[np.isfinite(smp_var)].min())
            global_max = max(obs_var[np.isfinite(obs_var)].max(), smp_var[np.isfinite(smp_var)].max())
            im0 = axes[0].contourf(obs_var,cmap='viridis',levels=100,vmin=global_min,vmax=global_max)
            im1 = axes[1].contourf(smp_var,cmap='viridis',levels=100,vmin=global_min,vmax=global_max)
            axes[0].set_title(f'ERA5_var - channel{channel}')
            axes[1].set_title(f'Ensemble_var - channel{channel}')
            # 去axis
            axes[0].axis('off')
            axes[1].axis('off')
            fig.colorbar(im0,ax=axes[0])
            fig.colorbar(im1,ax=axes[1])
            plt.tight_layout()
            fig.savefig(self.savedir+f'Eva_HIMA_var_{channel}.png') if self.savedir is not None else None


    def psd_region(self,obs,smp):
        obs,smp = self.check_dda3(obs,smp)
        obs = obs.where(np.isfinite(obs), 0)
        smp = smp.where(np.isfinite(smp), 0)
        ''' get psd '''
        fig,axes = create_subplots(len(self.channel), len(self.channel), figtitle='power spectral evaluation of HIMA')
        for j,channel in enumerate(self.channel):
            # 观测  数据
            obs_psd = obs.sel(channel=channel,lat=self.lat,lon=self.lon).values
            lamda,psd = [],[]
            for b in range(obs_psd.shape[0]):
                lamda_, psd_ = lamda_psd_region(obs_psd[b])
                lamda.append(lamda_)
                psd.append(psd_)
            lamda_obs = np.stack(lamda).mean(axis=0)    
            psd_obs = np.stack(psd).mean(axis=0)

            # 生成 数据
            smp_psd = smp.sel(channel=channel,lat=self.lat,lon=self.lon).values
            lamda,psd = [],[]
            for b in range(smp_psd.shape[0]):
                lamda_, psd_ = lamda_psd_region(smp_psd[b])
                lamda.append(lamda_)
                psd.append(psd_)
            lamda_smp = np.stack(lamda).mean(axis=0)
            psd_smp = np.stack(psd).mean(axis=0)

            # 绘图
            axes[j].loglog(lamda_obs,psd_obs,marker='o',color='blue', markersize=3, linestyle='-',linewidth=1,label='obs')
            axes[j].loglog(lamda_smp,psd_smp, marker='o',color='red' ,markersize=3, linestyle='-', linewidth=1,label='smp')
            axes[j].set_title(f'channel:{channel}')
            axes[j].set_xlabel('lamda')         
            axes[j].set_ylabel('PSD')
            axes[j].legend()
            axes[j].set_xlim(50, 80000)
            axes[j].set_xticks([100, 1000, 10000])
            axes[j].set_xticklabels(['10$^2$', '10$^3$', '10$^4$'])
        plt.tight_layout()
        fig.savefig(self.savedir+f'Eva_HIMA_psd_{channel}.png') if self.savedir is not None else None
        


class SingleCaseEvaluator:
    """
    单样本扩散生成评估器。
    
    负责从真实样本加噪到指定时间步，然后去噪生成，
    并保存可视化图片、nc 文件和 PSD 分析图。
    """
    
    def __init__(self, sde, savedir,
                 var=None, plev=None, lat=None, lon=None, dt=0.005):
        self.sde = sde
        self.device = sde.device
        self.savedir = Path(savedir) if isinstance(savedir, str) else savedir
        self.dt = dt
        
        # EvaluationERA5 参数
        self.var = var if var is not None else ['u', 'v', 't', 'q', 'z']
        self.plev = plev if plev is not None else [100000, 85000, 50000, 20000]
        self.lat = lat
        self.lon = lon
        
        os.makedirs(self.savedir, exist_ok=True) if self.savedir is not None else None
    
    def _plot_corr_heatmap(self, dda3_gen, dda3_real, step, name, time_str):
        """绘制生成样本和ERA5样本的层-变量空间相关系数热力图"""
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        avail_vars = [v for v in self.var 
                      if v in dda3_gen.coords.get('var', []) 
                      and v in dda3_real.coords.get('var', [])]
        avail_plev = [p for p in self.plev 
                      if p in dda3_gen.coords.get('plev', []) 
                      and p in dda3_real.coords.get('plev', [])]
        
        if not avail_vars or not avail_plev:
            print("  [Warning] No common vars or plevs for correlation heatmap")
            return
        
        labels = [f"{v}_{int(p/100)}hPa" for v in avail_vars for p in avail_plev]
        n = len(labels)
        
        def _calc_corr(dda3):
            vectors = []
            for v in avail_vars:
                for p in avail_plev:
                    data = dda3.sel(var=v, plev=p)
                    # 去掉可能的 B 维度
                    if 'B' in data.dims:
                        data = data.isel(B=0)
                    flat = data.values.flatten()
                    vectors.append(flat)
            mat = np.zeros((n, n))
            for i in range(n):
                for j in range(n):
                    vi, vj = vectors[i], vectors[j]
                    mask = np.isfinite(vi) & np.isfinite(vj)
                    if mask.sum() < 2:
                        mat[i, j] = np.nan
                    else:
                        mat[i, j] = np.corrcoef(vi[mask], vj[mask])[0, 1]
            return mat
        
        try:
            corr_gen = _calc_corr(dda3_gen)
            corr_real = _calc_corr(dda3_real)
        except Exception as e:
            print(f"  [Warning] Correlation heatmap calculation failed: {e}")
            return
        
        figsize_w = max(26, n * 1.2)
        figsize_h = max(18, n * 0.85)
        fig, axes = plt.subplots(1, 3, figsize=(figsize_w, figsize_h))
        
        vmax = np.nanmax(np.abs([corr_gen, corr_real]))
        if not np.isfinite(vmax) or vmax == 0:
            vmax = 1.0
        
        for ax, corr, title in [(axes[0], corr_gen, 'Generated'), 
                                (axes[1], corr_real, 'ERA5'),
                                (axes[2], corr_gen - corr_real, 'Diff (Gen - ERA5)')]:
            if title == 'Diff (Gen - ERA5)':
                vmax_diff = np.nanmax(np.abs(corr))
                if not np.isfinite(vmax_diff) or vmax_diff == 0:
                    vmax_diff = 0.5
                vmin, vmax_plot = -vmax_diff, vmax_diff
            else:
                vmin, vmax_plot = -vmax, vmax
            
            sns.heatmap(
                corr, ax=ax, cmap='coolwarm', center=0,
                vmin=vmin, vmax=vmax_plot,
                annot=True, fmt=".2f", linewidths=.5,
                xticklabels=labels, yticklabels=labels,
                annot_kws={'size': 9, 'weight': 'bold'},
                cbar=False, square=True
            )
            ax.set_title(f'{title}', fontsize=14, pad=12)
            ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
            ax.set_yticklabels(labels, rotation=0, fontsize=8)
        
        plt.tight_layout()
        heatmap_path = self.savedir / f'step{step:06d}_{name}_{time_str}_corr_heatmap.png'
        plt.savefig(heatmap_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved correlation heatmap: {heatmap_path}")

    def evaluate(self, model, dataset, idx, step, name="Main", t_max=1.0, from_noise=False):
        """
        对 dataset 的第 idx 个样本进行单样本生成评估。
        
        Args:
            model: 要评估的模型 (nn.Module)
            dataset: 数据集，需支持 __getitem__ 和 arr2dda3 方法
            idx: 样本索引
            step: 当前 global step
            name: 模型名称标识 (如 "Main" 或 "EMA")
            t_max: 起始去噪时间步，默认 1.0
            from_noise: 若为 True，则从纯标准正态噪声开始生成（无条件采样）；
                        若为 False（默认），则将真实样本加噪到 t_max 作为起点。
        
        Returns:
            dda3_gen: 生成的 DataArray
            dda3_real: 真实值的 DataArray
        """
        from .gsj_plot import see, dda3_to_chw
        import matplotlib.pyplot as plt
        
        raw_batch = dataset[idx]
        # 处理 batch (兼容 dict / tuple / tensor)
        def _to_device(v):
            if isinstance(v, torch.Tensor):
                return v.to(self.device, non_blocking=True)
            elif isinstance(v, np.ndarray):
                return torch.from_numpy(v).to(self.device, non_blocking=True)
            else:
                return v

        if isinstance(raw_batch, dict):
            batch = {k: _to_device(v) for k, v in raw_batch.items()}
            x0 = batch['x'].clamp(-20., 20.)
            cond = batch.get('cond', None)
        elif isinstance(raw_batch, (list, tuple)):
            x0 = _to_device(raw_batch[0]).clamp(-20., 20.)
            cond = _to_device(raw_batch[1]) if len(raw_batch) > 1 else None
        else:
            x0 = _to_device(raw_batch).clamp(-20., 20.)
            cond = None
        
        # 确保有 batch 维度 (dataset 返回的是 3D, model 需要 4D)
        if x0.dim() == 3:
            x0 = x0.unsqueeze(0)
        if cond is not None and cond.dim() == 3:
            cond = cond.unsqueeze(0)

        # 初始化去噪起点
        if from_noise:
            xt = torch.randn_like(x0)
            print(f"[evaluate] Unconditional generation from pure noise (from_noise=True)")
        else:
            xt, _ = self.sde.noisify(x0, torch.full((x0.size(0),), t_max, device=self.device))
        
        # Model wrapper for SDE
        class ModelWrapper(torch.nn.Module):
            def __init__(self, model):
                super().__init__()
                self.model = model
                self.model.eval()
            
            def forward(self, input_dict, t):
                return self.model(input_dict, t)
        
        wrapped_model = ModelWrapper(model).to(self.device)
        
        # Pre-compute time_str and target_plev (used by both check and generation)
        test_time = dataset.time[idx] if hasattr(dataset, 'time') else None
        if test_time is not None:
            if hasattr(test_time, 'strftime'):
                time_str = test_time.strftime("%Y%m%d%H")
            elif isinstance(test_time, (int, float)):
                from datetime import datetime
                time_str = datetime.utcfromtimestamp(int(test_time)).strftime("%Y%m%d%H")
            else:
                import pandas as pd
                time_str = pd.Timestamp(test_time).strftime("%Y%m%d%H")
        else:
            time_str = f"idx{idx}"
        
        target_plev = [100000, 85000, 70000, 50000, 20000]

        def take_plev(da, targets):
            """从 da 中选取 targets 里实际存在的 plev 层级"""
            actual = [p for p in targets if p in da.coords.get('plev', [])]
            return da.sel(plev=actual) if actual else da
        
        # --- Check model direct output at t=0.02 (as a diagnostic criterion) ---
        t_check = 0.02
        with torch.no_grad():
            xt_check, target_check = self.sde.noisify(
                x0, torch.full((x0.size(0),), t_check, device=self.device)
            )
            input_dict_check = self.sde.tots_dict({'x': xt_check})
            if cond is not None:
                input_dict_check['cond'] = cond
            output_check = wrapped_model(input_dict_check, torch.full((x0.size(0),), t_check, device=self.device))
        
        # Helper: convert tensor -> da3/dda3 -> target plev -> CHW for visualization
        def _to_target_chw(tensor_arr, denormalize=False):
            arr = tensor_arr.cpu().numpy()
            if denormalize:
                da3 = dataset.arr2dda3(arr)[0]
            else:
                da3 = dataset.arr2da3(arr)[0]
            da3 = take_plev(da3, target_plev)
            return dda3_to_chw(da3)
        
        chw_input = _to_target_chw(xt_check, denormalize=False)
        chw_pred  = _to_target_chw(output_check, denormalize=False)
        
        # Put input (slightly noisified x0) and pred side-by-side in one figure
        chw_pred_input = np.concatenate([chw_input, chw_pred], axis=2)
        n_plev = len(target_plev)
        check_fig_path_pred_input = self.savedir / f'step{step:06d}_{name}_{time_str}_t{t_check:.2f}_pred_input.png'
        see(chw_pred_input, ncols=n_plev, savepath=str(check_fig_path_pred_input),
            title=f'Input (noisified x0) | Model direct output @ t={t_check}')
        print(f"  Saved check pred+input figure: {check_fig_path_pred_input}")
        
        # Generate from t_max
        # 注意：模型内部会自己处理 cond，所以 input_dict 里要单独传 cond
        input_dict = {'x': xt}
        if cond is not None:
            input_dict['cond'] = cond
        gen_result = self.sde.ODE_DPM1(wrapped_model, input_dict, t=t_max, dt=self.dt)
        gen_x = gen_result['x']
        print(f"[DEBUG] gen_x stats: shape={gen_x.shape} min={gen_x.min():.4f} max={gen_x.max():.4f} mean={gen_x.mean():.4f} std={gen_x.std():.4f}")
        
        dda3_gen = take_plev(dataset.arr2dda3(gen_x.cpu())[0], target_plev)

        if hasattr(dataset, 'getdda3') and test_time is not None:
            dda3_real = take_plev(dataset.getdda3(test_time)[0], target_plev)
        else:
            dda3_real = take_plev(dataset.arr2dda3(x0.cpu())[0], target_plev)
        
        # Visualize generated result, observed truth, and diff
        chw_gen = dda3_to_chw(dda3_gen)
        chw_real = dda3_to_chw(dda3_real)
        chw_diff = chw_gen - chw_real
        
        see_fig_path = self.savedir / f'step{step:06d}_{name}_{time_str}_gen.png'
        see(chw_gen, ncols=n_plev, savepath=str(see_fig_path),
            title=f'Generated {time_str}')
        print(f"  Saved generated figure: {see_fig_path}")
        
        obs_fig_path = self.savedir / f'step{step:06d}_{name}_{time_str}_obs.png'
        see(chw_real, ncols=n_plev, savepath=str(obs_fig_path),
            title=f'Observed {time_str}')
        print(f"  Saved observed figure: {obs_fig_path}")
        
        diff_fig_path = self.savedir / f'step{step:06d}_{name}_{time_str}_diff.png'
        see(chw_diff, ncols=n_plev, savepath=str(diff_fig_path),
            title=f'Diff (Gen - Obs) {time_str}')
        print(f"  Saved diff figure: {diff_fig_path}")
        
        # 取生成数据和观测数据都有的 plev，避免后续 sel 报 KeyError
        avail_gen  = set(dda3_gen.plev.values)  if 'plev' in dda3_gen.coords  else set()
        avail_real = set(dda3_real.plev.values) if 'plev' in dda3_real.coords else set()
        common_plev = sorted(list(avail_gen & avail_real))

        # PSD analysis and save figure
        eva = EvaluationERA5(
            var=self.var,
            plev=common_plev,
            lat=self.lat if self.lat is not None else dda3_gen.lat,
            lon=self.lon if self.lon is not None else dda3_gen.lon,
            savedir=self.savedir
        )
        fig_psd = eva.psd_global(dda3_real, dda3_gen)
        psd_fig_path = self.savedir / f'step{step:06d}_{name}_{time_str}_psd.png'
        try:
            fig_psd.savefig(str(psd_fig_path), dpi=150, bbox_inches='tight')
            print(f"  Saved PSD figure: {psd_fig_path}")
        except Exception as e:
            print(f"  [Warning] PSD figure failed: {e}")
        plt.close(fig_psd)

        # --- 8. Z500 综合分析（Contour + Zonal PSD + Meridional PSD）---
        try:
            fig_z500a = eva.plot_z500_analysis(dda3_real, dda3_gen, title=f'{name}_{time_str}')
            z500a_path = self.savedir / f'z500_analysis_{name}_{time_str}.png'
            fig_z500a.savefig(z500a_path, dpi=200, bbox_inches='tight')
            plt.close(fig_z500a)
            print(f"  Saved Z500 analysis figure: {z500a_path}")
        except Exception as e:
            print(f"  [Warning] Z500 analysis figure failed: {e}")

        # --- Save generated sample as netCDF ---
        nc_path = self.savedir / f'step{step:06d}_{name}_{time_str}_gen.nc'
        dda3_gen.to_netcdf(nc_path)
        print(f"  Saved generated nc: {nc_path}")

        # --- Plot layer-variable correlation heatmap for both gen and real ---
        self._plot_corr_heatmap(dda3_gen, dda3_real, step, name, time_str)

        # --- Plot z variable profiles at target plevs (lat=45) ---
        if 'z' in dda3_gen.coords.get('var', []) and 'z' in dda3_real.coords.get('var', []) and 'plev' in dda3_gen.coords:
            try:
                z_gen = dda3_gen.sel(var='z')
                z_real = dda3_real.sel(var='z')
                n_plevs = len(self.plev)
                ncols = 2
                nrows = (n_plevs + ncols - 1) // ncols
                fig, axes = plt.subplots(nrows, ncols, figsize=(7 * ncols, 4 * nrows),
                                         squeeze=False)
                axes = axes.flatten()
                for i, plev in enumerate(self.plev):
                    ax = axes[i]
                    has_gen = plev in z_gen.plev
                    has_real = plev in z_real.plev
                    if not has_gen and not has_real:
                        ax.set_visible(False)
                        continue
                    if has_gen:
                        z_line_gen = z_gen.squeeze().sel(plev=plev, lat=45, method='nearest')
                        z_line_gen.plot(ax=ax, color='tab:red', linestyle='-', label='Generated', linewidth=1.5)
                    if has_real:
                        z_line_real = z_real.squeeze().sel(plev=plev, lat=45, method='nearest')
                        z_line_real.plot(ax=ax, color='tab:blue', linestyle='-', label='ERA5', linewidth=1.5)
                    ax.set_title(f"z @ {int(plev / 100)} hPa, lat = 45°")
                    ax.set_xlabel('lon')
                    ax.set_ylabel('z')
                    ax.legend()
                # Hide unused subplots
                for j in range(i + 1, len(axes)):
                    axes[j].set_visible(False)
                plt.tight_layout()
                z_fig_path = self.savedir / f'step{step:06d}_{name}_{time_str}_z_profiles.png'
                plt.savefig(z_fig_path, dpi=150, bbox_inches='tight')
                plt.close()
                print(f"  Saved z profile figure: {z_fig_path}")
            except Exception as e:
                print(f"  [Warning] z-profile plotting failed: {e}")

        # --- Plot t variable profiles at target plevs (lat=45) ---
        if 't' in dda3_gen.coords.get('var', []) and 't' in dda3_real.coords.get('var', []) and 'plev' in dda3_gen.coords:
            try:
                t_gen = dda3_gen.sel(var='t')
                t_real = dda3_real.sel(var='t')
                n_plevs = len(self.plev)
                ncols = 2
                nrows = (n_plevs + ncols - 1) // ncols
                fig, axes = plt.subplots(nrows, ncols, figsize=(7 * ncols, 4 * nrows),
                                         squeeze=False)
                axes = axes.flatten()
                for i, plev in enumerate(self.plev):
                    ax = axes[i]
                    has_gen = plev in t_gen.plev
                    has_real = plev in t_real.plev
                    if not has_gen and not has_real:
                        ax.set_visible(False)
                        continue
                    if has_gen:
                        t_line_gen = t_gen.squeeze().sel(plev=plev, lat=45, method='nearest')
                        t_line_gen.plot(ax=ax, color='tab:red', linestyle='-', label='Generated', linewidth=1.5)
                    if has_real:
                        t_line_real = t_real.squeeze().sel(plev=plev, lat=45, method='nearest')
                        t_line_real.plot(ax=ax, color='tab:blue', linestyle='-', label='ERA5', linewidth=1.5)
                    ax.set_title(f"t @ {int(plev / 100)} hPa, lat = 45°")
                    ax.set_xlabel('lon')
                    ax.set_ylabel('t')
                    ax.legend()
                for j in range(i + 1, len(axes)):
                    axes[j].set_visible(False)
                plt.tight_layout()
                t_fig_path = self.savedir / f'step{step:06d}_{name}_{time_str}_t_profiles.png'
                plt.savefig(t_fig_path, dpi=150, bbox_inches='tight')
                plt.close()
                print(f"  Saved t profile figure: {t_fig_path}")
            except Exception as e:
                print(f"  [Warning] t-profile plotting failed: {e}")

        # --- Balance Diagnostics for all available target levels ---
        def _selplev(da, var, plev):
            out = da.sel(var=var, plev=plev)
            if 'B' in out.dims:
                out = out.isel(B=0)
            return out.values

        avail_gen  = set(dda3_gen.plev.values) if 'plev' in dda3_gen.coords else set()
        avail_real = set(dda3_real.plev.values) if 'plev' in dda3_real.coords else set()
        common_plevs = sorted([p for p in target_plev if p in avail_gen and p in avail_real])

        lat_arr = dda3_gen.lat.values
        lon_arr = dda3_gen.lon.values

        for plev in common_plevs:
            try:
                u_gen    = _selplev(dda3_gen,  'u', plev)
                v_gen    = _selplev(dda3_gen,  'v', plev)
                phi_gen  = _selplev(dda3_gen,  'z', plev)

                u_real   = _selplev(dda3_real, 'u', plev)
                v_real   = _selplev(dda3_real, 'v', plev)
                phi_real = _selplev(dda3_real, 'z', plev)

                fig = plot_all_diagnostics(
                    u_gen, v_gen, phi_gen, lat_arr, lon_arr,
                    phi_ref=phi_real
                )
                hpa = int(plev / 100)
                bal_path = self.savedir / f'step{step:06d}_{name}_{time_str}_balance_{hpa}hPa.png'
                fig.savefig(str(bal_path), dpi=150, bbox_inches='tight')
                plt.close(fig)
                print(f"  Saved balance diagnostic: {bal_path}")
            except Exception as e:
                print(f"  [Warning] BalanceDiagnostics failed for {plev} Pa ({int(plev/100)} hPa): {e}")
        
        # --- Plot Z500 contour comparison ---
        if 'z' in dda3_gen.coords.get('var', []) and 'z' in dda3_real.coords.get('var', []) and 'plev' in dda3_gen.coords:
            try:
                # eva 实例在 PSD 分析部分已创建，复用它来调用 plot_z500
                eva.plot_z500(dda3_real, dda3_gen, title=f'{name}_{time_str}')
            except Exception as e:
                print(f"  [Warning] plot_z500 failed: {e}")
        
        plt.close('all')
        return dda3_gen, dda3_real

    def evaluate_typhoon_dps(self, model, dataset,
                             typhoon_time='2024-09-04 12:00',
                             mask_type='random',
                             n_columns=1000,
                             nland=500,
                             nsea=500,
                             stride=8,
                             buffer_size=0,
                             station_file=None,
                             terrain_mask_path=None,
                             era5_zs_path=None,
                             guidance=0.5,
                             t_max=1.0,
                             t_start=None,
                             from_noise=False,
                             dt=None,
                             seed=42,
                             step=0,
                             name="TyphoonDPS"):
        """
        对台风 case 进行稀疏观测 DPS 后验采样（支持多种 mask 类型）。

        流程:
        1. 加载指定时间的完整场作为真实状态
        2. 根据 mask_type 生成观测掩码 (random/global/land_sea/real/uniform_grid)
        3. 使用 SDE_Euler_DPS 进行后验采样
        4. 保存生成结果、观测、diff、mask 可视化、RMSE 图及 z500 平衡诊断

        Args:
            model: 训练好的扩散模型
            dataset: 数据集实例，需支持 getitem(time), get_dps_api(da2), arr2dda3, getdda3
            typhoon_time: 目标时间，默认 '2024-09-04 12:00' (UTC)
            mask_type: 掩码类型，'random'|'global'|'land_sea'|'real'|'uniform_grid'
            n_columns: random/global 模式下的采样点数，默认 1000
            nland: land_sea 模式下陆地采样点数，默认 500
            nsea: land_sea 模式下海洋采样点数，默认 500
            stride: uniform_grid 模式下的采样步长，默认 8
            buffer_size: real 模式下站点缓冲半径（格点数），默认 0
            station_file: real 模式下探空站点列表路径，默认 DDDA/data/igra2-station-list.txt
            terrain_mask_path: 地形掩码路径（可选）
            era5_zs_path: 地形高度文件路径，land_sea 模式需要
            guidance: DPS guidance 强度，默认 0.5
            t_max: 起始去噪时间，默认 1.0
            t_start: 自定义起始时间（None 则使用 t_max），用于从半噪声状态开始
            from_noise: 若为 True，则从纯标准正态噪声开始；若为 False（默认），从真实场加噪到 t_start/t_max 开始
            dt: 采样步长，默认使用 self.dt
            seed: 随机种子，保证可复现
            step: 当前全局步数，用于文件名
            name: 模型名称标识，用于文件名

        Returns:
            dda3_gen: 生成的 DataArray
            dda3_real: 真实值的 DataArray
        """
        from .gsj_plot import see, dda3_to_chw
        import matplotlib.pyplot as plt
        import pandas as pd

        if dt is None:
            dt = self.dt

        # --- 1. 解析时间并加载数据 ---
        typhoon_time = pd.Timestamp(typhoon_time)
        time_str = typhoon_time.strftime("%Y%m%d%H")
        print(f"[TyphoonDPS] Loading data for {time_str} UTC ...")

        raw = dataset.getitem(typhoon_time)
        if isinstance(raw, dict):
            x0_np = raw['x']
            cond_np = raw.get('cond', None)
        elif isinstance(raw, (list, tuple)):
            x0_np = raw[0]
            cond_np = raw[1] if len(raw) > 1 else None
        else:
            x0_np = raw
            cond_np = None

        x0 = torch.from_numpy(x0_np).to(self.device, dtype=torch.float32).clamp(-20., 20.)
        if x0.dim() == 3:
            x0 = x0.unsqueeze(0)

        cond = None
        if cond_np is not None:
            cond = torch.from_numpy(cond_np).to(self.device, dtype=torch.float32)
            if cond.dim() == 3:
                cond = cond.unsqueeze(0)

        # --- 2. 准备 DPS 观测 y 和 mask ---
        da2 = dataset.getda2(typhoon_time)
        yfull, ymask = dataset.get_dps_api(da2)

        nlat = len(ymask.lat)
        nlon = len(ymask.lon)
        total_pixels = nlat * nlon
        lat_vals = ymask.lat.values
        lon_vals = ymask.lon.values
        C_vals = ymask.C.values if hasattr(ymask, 'C') else da2.C.values

        # 根据 mask_type 生成空间掩码
        spatial_mask_2d, mask_info = _build_dps_mask(
            lat_vals, lon_vals, C_vals,
            mask_type=mask_type,
            n_columns=n_columns,
            nland=nland, nsea=nsea,
            stride=stride,
            buffer_size=buffer_size,
            station_file=station_file,
            era5_zs_path=era5_zs_path,
            seed=seed
        )

        # 构造空间 mask: (1, 1, nlat, nlon)
        spatial_mask = spatial_mask_2d[None, None, ...].astype(np.float32)
        spatial_mask_tensor = torch.from_numpy(spatial_mask).to(self.device)

        # 应用到 ymask: ymask 形状为 (B, C, lat, lon)
        ymask_np = ymask.values.astype(np.float32)
        if ymask_np.ndim == 3:
            ymask_np = ymask_np[None, ...]  # (1, C, lat, lon)
        ymask_masked = ymask_np * spatial_mask

        yfull_np = yfull.values.astype(np.float32)
        if yfull_np.ndim == 3:
            yfull_np = yfull_np[None, ...]

        y_tensor = torch.from_numpy(yfull_np).to(self.device)
        ymask_tensor = torch.from_numpy(ymask_masked).to(self.device)

        n_observed = int(spatial_mask_2d.sum())
        print(f"[TyphoonDPS] mask_type={mask_type}, grid={nlat}x{nlon}={total_pixels}, "
              f"observed pixels: {n_observed} ({n_observed/total_pixels*100:.4f}%), "
              f"info={mask_info}")

        # --- 3. 初始噪声状态 ---
        t0 = t_start if t_start is not None else t_max
        if from_noise:
            xt = torch.randn_like(x0)
            print(f"[TyphoonDPS] Starting from pure noise (from_noise=True), t={t0:.4f}")
        else:
            xt, _ = self.sde.noisify(x0, torch.full((x0.size(0),), t0, device=self.device))
            print(f"[TyphoonDPS] Starting from noisified truth (from_noise=False), t={t0:.4f}")
        input_dict = {'x': xt}
        if cond is not None:
            input_dict['cond'] = cond

        # Model wrapper
        # 注意: DPS backward 需要较大显存，临时启用 training 以激活 use_checkpoint
        class ModelWrapper(torch.nn.Module):
            def __init__(self, model):
                super().__init__()
                self.model = model

            def forward(self, input_dict, t):
                was_training = self.model.training
                # 若模型支持 checkpoint，临时切到 training 以减少激活显存
                if getattr(self.model, 'use_checkpoint', False):
                    self.model.train()
                try:
                    return self.model(input_dict, t)
                finally:
                    if not was_training:
                        self.model.eval()

        wrapped_model = ModelWrapper(model).to(self.device)

        # --- 4. ODE DPM2M + DPS 采样 ---
        print(f"[TyphoonDPS] Running ODE_DPM2M_DPS with t={t0:.4f}, dt={dt}, guidance={guidance} ...")
        torch.cuda.empty_cache()  # 清理缓存，为 DPS backward 预留连续显存
        gen_result = self.sde.ODE_DPM2M_DPS(
            wrapped_model, input_dict,
            t=t0, dt=dt,
            y=y_tensor, y_mask=ymask_tensor,
            guidance=guidance
        )
        gen_x = gen_result['x']
        print(f"[DEBUG] gen_x stats: shape={gen_x.shape} min={gen_x.min():.4f} "
              f"max={gen_x.max():.4f} mean={gen_x.mean():.4f} std={gen_x.std():.4f}")

        # --- 5. 转换为 dda3 并可视化 ---
        target_plev = [100000, 85000, 70000, 50000, 20000]

        def take_plev(da, targets):
            actual = [p for p in targets if p in da.coords.get('plev', [])]
            return da.sel(plev=actual) if actual else da

        dda3_gen = take_plev(dataset.arr2dda3(gen_x.cpu())[0], target_plev)
        dda3_real = take_plev(dataset.getdda3(typhoon_time)[0], target_plev)

        chw_gen = dda3_to_chw(dda3_gen)
        chw_real = dda3_to_chw(dda3_real)
        chw_diff = chw_gen - chw_real

        see_fig_path = self.savedir / f'step{step:06d}_{name}_{time_str}_gen.png'
        see(chw_gen, ncols=len(target_plev), savepath=str(see_fig_path),
            title=f'TyphoonDPS Generated {time_str}')
        print(f"  Saved generated figure: {see_fig_path}")

        obs_fig_path = self.savedir / f'step{step:06d}_{name}_{time_str}_obs.png'
        see(chw_real, ncols=len(target_plev), savepath=str(obs_fig_path),
            title=f'TyphoonDPS Observed {time_str}')
        print(f"  Saved observed figure: {obs_fig_path}")

        diff_fig_path = self.savedir / f'step{step:06d}_{name}_{time_str}_diff.png'
        see(chw_diff, ncols=len(target_plev), savepath=str(diff_fig_path),
            title=f'TyphoonDPS Diff (Gen - Obs) {time_str}')
        print(f"  Saved diff figure: {diff_fig_path}")

        # --- 6. 保存 mask 可视化 ---
        try:
            mask_2d = spatial_mask[0, 0]  # (nlat, nlon)
            fig, ax = plt.subplots(figsize=(10, 5))
            im = ax.imshow(mask_2d, origin='lower', cmap='Reds', aspect='auto',
                           extent=[ymask.lon.min(), ymask.lon.max(),
                                   ymask.lat.min(), ymask.lat.max()])
            ax.set_title(f'Observed Columns Mask ({n_columns} / {total_pixels})')
            ax.set_xlabel('lon')
            ax.set_ylabel('lat')
            fig.colorbar(im, ax=ax, label='mask')
            mask_fig_path = self.savedir / f'step{step:06d}_{name}_{time_str}_mask.png'
            fig.savefig(mask_fig_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            print(f"  Saved mask figure: {mask_fig_path}")
        except Exception as e:
            print(f"  [Warning] Mask figure failed: {e}")

        # --- 7. PSD 分析 ---
        avail_gen = set(dda3_gen.plev.values) if 'plev' in dda3_gen.coords else set()
        avail_real = set(dda3_real.plev.values) if 'plev' in dda3_real.coords else set()
        common_plev = sorted(list(avail_gen & avail_real))

        eva = EvaluationERA5(
            var=self.var,
            plev=common_plev,
            lat=self.lat if self.lat is not None else dda3_gen.lat,
            lon=self.lon if self.lon is not None else dda3_gen.lon,
            savedir=self.savedir
        )
        fig_psd = eva.psd_global(dda3_real, dda3_gen)
        psd_fig_path = self.savedir / f'step{step:06d}_{name}_{time_str}_psd.png'
        fig_psd.savefig(str(psd_fig_path), dpi=150, bbox_inches='tight')
        plt.close(fig_psd)
        print(f"  Saved PSD figure: {psd_fig_path}")

        # --- 8. 保存 netCDF ---
        nc_path = self.savedir / f'step{step:06d}_{name}_{time_str}_gen.nc'
        dda3_gen.to_netcdf(nc_path)
        print(f"  Saved generated nc: {nc_path}")

        # --- 9. z500 动热力平衡诊断 ---
        _plot_z500_balance(self.savedir, dda3_gen, dda3_real, time_str, step, name)

        plt.close('all')
        return dda3_gen, dda3_real




# ============================================================================
# DPS 辅助函数：Mask 生成、RMSE 绘图、平衡诊断
# Mask and scoring helpers used by the evaluation routines.
# ============================================================================

def _read_igra2_stations(file_path):
    """读取 IGRA2 站点列表"""
    file_path = Path(file_path)
    station_ids, lats, lons = [], [], []
    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            station_ids.append(parts[0])
            lats.append(float(parts[1]))
            lons.append(float(parts[2]))
    return pd.DataFrame({'station_id': station_ids, 'lat': lats, 'lon': lons})


def _build_dps_mask(lat, lon, C,
                    mask_type='random',
                    n_columns=1000,
                    nland=500,
                    nsea=500,
                    stride=8,
                    buffer_size=0,
                    station_file=None,
                    era5_zs_path=None,
                    seed=42):
    """
    生成 DPS 空间掩码 (nlat, nlon)。
    返回: (mask_2d, info_dict)
    """
    n_lat = len(lat)
    n_lon = len(lon)
    total_pixels = n_lat * n_lon
    rng = np.random.RandomState(seed)

    if mask_type in ('random', 'global'):
        n_columns = min(n_columns, total_pixels)
        flat_idx = rng.choice(total_pixels, size=n_columns, replace=False)
        mask_2d = np.zeros((n_lat, n_lon), dtype=np.float32)
        mask_2d.flat[flat_idx] = 1.0
        return mask_2d, {'type': mask_type, 'n': n_columns}

    elif mask_type == 'land_sea':
        zs_path = era5_zs_path or os.environ.get('DDSA_TERRAIN_FILE', str(Path.home() / '.cache' / 'ddsa' / 'era5_zs.nc'))
        if not Path(zs_path).exists():
            raise FileNotFoundError(f"land_sea_mask 需要地形高度文件: {zs_path}")
        zs_da = xr.open_dataset(zs_path).zs
        zs_interp = zs_da.interp(latitude=lat, longitude=lon, method='nearest')
        zs_2d = zs_interp.values
        land_mask = zs_2d > 20
        sea_mask = ~land_mask
        land_indices = np.where(land_mask.flat)[0]
        sea_indices = np.where(sea_mask.flat)[0]
        if nland > len(land_indices):
            raise ValueError(f"nland ({nland}) 超过陆地格点数 ({len(land_indices)})")
        if nsea > len(sea_indices):
            raise ValueError(f"nsea ({nsea}) 超过海洋格点数 ({len(sea_indices)})")
        sampled_land = rng.choice(land_indices, size=nland, replace=False)
        sampled_sea = rng.choice(sea_indices, size=nsea, replace=False)
        mask_2d = np.zeros((n_lat, n_lon), dtype=np.float32)
        mask_2d.flat[sampled_land] = 1.0
        mask_2d.flat[sampled_sea] = 1.0
        return mask_2d, {'type': mask_type, 'nland': nland, 'nsea': nsea}

    elif mask_type == 'real':
        if station_file is None:
            station_file = os.environ.get('DDSA_STATION_FILE', str(Path.home() / '.cache' / 'ddsa' / 'igra2-station-list.txt'))
        stations_df = _read_igra2_stations(station_file)
        stations_df['lon'] = stations_df['lon'] % 360
        mask_2d = np.zeros((n_lat, n_lon), dtype=np.float32)
        matched = 0
        for _, row in stations_df.iterrows():
            lat_idx = np.argmin(np.abs(lat - row['lat']))
            lon_idx = np.argmin(np.abs(lon - row['lon']))
            if buffer_size == 0:
                if mask_2d[lat_idx, lon_idx] == 0:
                    mask_2d[lat_idx, lon_idx] = 1.0
                    matched += 1
            else:
                lat_min = max(0, lat_idx - buffer_size)
                lat_max = min(n_lat, lat_idx + buffer_size + 1)
                lon_min = max(0, lon_idx - buffer_size)
                lon_max = min(n_lon, lon_idx + buffer_size + 1)
                block = mask_2d[lat_min:lat_max, lon_min:lon_max]
                new_pixels = (block == 0).sum()
                block[...] = 1.0
                matched += int(new_pixels)
        return mask_2d, {'type': mask_type, 'n_stations': len(stations_df),
                         'buffer': buffer_size, 'matched_pixels': matched}

    elif mask_type == 'uniform_grid':
        lat_indices = np.arange(0, n_lat, stride)
        lon_indices = np.arange(0, n_lon, stride)
        mask_2d = np.zeros((n_lat, n_lon), dtype=np.float32)
        mask_2d[np.ix_(lat_indices, lon_indices)] = 1.0
        n_obs = int(mask_2d.sum())
        return mask_2d, {'type': mask_type, 'stride': stride, 'n': n_obs}

    else:
        raise ValueError(f"Unknown mask_type: {mask_type}")


def _get_terrain_mask(var, plev_val=None):
    """读取地形掩码（排除地形遮蔽区域）"""
    key = f"{var}{plev_val}" if plev_val is not None else var
    tm = xr.open_dataarray(os.environ.get('DDSA_TERRAIN_MASK', str(Path.home() / '.cache' / 'ddsa' / 'terrain_mask.nc')))
    return tm.sel(C=key)


def _compute_rmse(pred_da, true_da, var, plev_val=None):
    """计算单个变量-层级的 RMSE（应用地形掩码）"""
    if plev_val is not None:
        p = pred_da.sel(var=var, plev=plev_val)
        t = true_da.sel(var=var, plev=plev_val)
    else:
        p = pred_da.sel(var=var)
        t = true_da.sel(var=var)
    diff = p - t
    try:
        tmask = _get_terrain_mask(var, plev_val)
        tmask_aligned = tmask.reindex_like(diff, method='nearest')
        masked_diff = diff.where(tmask_aligned > 0)
        return float(np.sqrt((masked_diff ** 2).mean(skipna=True)))
    except Exception:
        return float(np.sqrt((diff ** 2).mean(skipna=True)))


_DPS_PLOT_CONFIG = [
    (r"$Z$ @ 500 hPa", "z", 50000),
    (r"$T$ @ 850 hPa", "t", 85000),
    (r"$u$ @ 500 hPa", "u", 50000),
    (r"$q$ @ 850 hPa", "q", 85000),
    (r"$Z$ @ 200 hPa", "z", 20000),
    (r"$T$ @ 500 hPa", "t", 50000),
]

_VAR_UNITS = {
    "u": "m s$^{-1}$",
    "v": "m s$^{-1}$",
    "t": "K",
    "q": "kg kg$^{-1}$",
    "z": "m$^2$ s$^{-2}$",
    "sp": "Pa",
}


def _plot_dps_rmse(savedir, dda3_gen, dda3_real, time_str, step, name):
    """
    绘制 DPS 生成场与 ERA5 真值的多变量误差分布图。
    每个 panel 展示一个变量-层级的 |gen - real| 空间分布，标题包含 RMSE。
    """
    n_plots = len(_DPS_PLOT_CONFIG)
    n_cols = 3
    n_rows = 2

    fig = plt.figure(figsize=(9, 5.5))
    gs = fig.add_gridspec(n_rows, n_cols, wspace=0.35, hspace=0.45)
    axes = []

    for r in range(n_rows):
        for c_idx in range(n_cols):
            if len(axes) < n_plots:
                ax = fig.add_subplot(gs[r, c_idx])
                axes.append(ax)

    for idx, (title, var, plev_val) in enumerate(_DPS_PLOT_CONFIG):
        ax = axes[idx]
        try:
            if plev_val is not None:
                gen_slice = dda3_gen.sel(var=var, plev=plev_val)
                real_slice = dda3_real.sel(var=var, plev=plev_val)
            else:
                gen_slice = dda3_gen.sel(var=var)
                real_slice = dda3_real.sel(var=var)

            if 'B' in gen_slice.dims:
                gen_slice = gen_slice.isel(B=0)
            if 'B' in real_slice.dims:
                real_slice = real_slice.isel(B=0)

            diff = gen_slice - real_slice
            rmse = _compute_rmse(dda3_gen, dda3_real, var, plev_val)

            vmax = float(np.nanpercentile(np.abs(diff.values), 98))
            if not np.isfinite(vmax) or vmax == 0:
                vmax = 1.0

            im = ax.pcolormesh(
                diff.lon.values, diff.lat.values, diff.values,
                cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='auto'
            )
            plt.colorbar(im, ax=ax, label=_VAR_UNITS.get(var, ''), shrink=0.7)
            ax.set_title(f"{title}\nRMSE={rmse:.2e}")
            ax.set_xlabel('lon')
            ax.set_ylabel('lat')
        except Exception as e:
            ax.set_title(f"{title}\nError")
            ax.text(0.5, 0.5, str(e), transform=ax.transAxes, ha='center')
            print(f"  [Warning] RMSE panel {title} failed: {e}")

    fig.suptitle(f'DPS Error Maps (Gen - ERA5) {time_str}', fontsize=9, fontweight='bold')
    outpath = Path(savedir) / f'step{step:06d}_{name}_{time_str}_rmse_maps.png'
    fig.savefig(outpath, dpi=150, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print(f"  Saved RMSE maps: {outpath}")


def _plot_z500_balance(savedir, dda3_gen, dda3_real, time_str, step, name):
    """对 500hPa 位势高度场做动热力平衡诊断"""
    try:
        gen_500 = dda3_gen.sel(plev=50000)
        real_500 = dda3_real.sel(plev=50000)

        lat = gen_500.lat.values
        lon = gen_500.lon.values

        def _extract(da, var):
            d = da.sel(var=var)
            return d.isel(B=0).values if 'B' in d.dims else d.values

        u_g = _extract(gen_500, 'u')
        v_g = _extract(gen_500, 'v')
        z_g = _extract(gen_500, 'z')
        z_r = _extract(real_500, 'z')

        fig = plot_all_diagnostics(u_g, v_g, z_g, lat, lon, phi_ref=z_r)
        outpath = Path(savedir) / f'step{step:06d}_{name}_{time_str}_z500_balance.png'
        fig.savefig(outpath, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved z500 balance diagnostic: {outpath}")
    except Exception as e:
        print(f"  [Warning] z500 balance diagnostic failed: {e}")
