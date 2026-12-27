import pickle,os
import xarray as xr
import numpy as np
from pathlib import Path
# import torch 
import pandas as pd 


_GSJ_SAVE_DIR = Path(__file__).parent.resolve()


def _is_utility_frame(name):
    """判断该 frame 是否属于 ddsa_shared 内部工具模块，应被跳过。"""
    if not name:
        return True
    fname = Path(name).name
    if fname in ('gsj_path.py', 'gsj_save.py'):
        return True
    try:
        frame_dir = Path(name).parent.resolve()
        if frame_dir == _GSJ_SAVE_DIR:
            return True
    except Exception:
        pass
    return False


def get_script_name(default='exp'):
    '''自动获取当前 Jupyter notebook 或 Python 脚本的文件名（含扩展名）'''
    try:
        from IPython import get_ipython
        return Path(get_ipython().user_ns['__vsc_ipynb_file__']).name
    except Exception:
        import inspect
        for f in inspect.stack():
            name = f.frame.f_globals.get('__file__')
            if name and not _is_utility_frame(name):
                return Path(name).name
        return default

def get_script_stem(default='exp'):
    '''自动获取当前 Jupyter notebook 或 Python 脚本的文件名（不含扩展名）'''
    try:
        from IPython import get_ipython
        return Path(get_ipython().user_ns['__vsc_ipynb_file__']).stem
    except Exception:
        import inspect
        for f in inspect.stack():
            name = f.frame.f_globals.get('__file__')
            if name and not _is_utility_frame(name):
                return Path(name).stem
        return default

def get_script_dir(default='.'):
    '''自动获取当前 Jupyter notebook 或 Python 脚本所在的目录'''
    try:
        from IPython import get_ipython
        return Path(get_ipython().user_ns['__vsc_ipynb_file__']).parent
    except Exception:
        import inspect
        for f in inspect.stack():
            name = f.frame.f_globals.get('__file__')
            if name and not _is_utility_frame(name):
                return Path(name).parent
        return Path(default)


def save_pickle(data, save_path):
    """将数据保存为pickle文件
    参数:
        data: 要保存的数据
        save_path: 保存路径，需以.pkl结尾
    """
    # 确保目录存在
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # 保存为pickle文件
    with open(save_path, 'wb') as f:
        pickle.dump(data, f)


def load_pickle(load_path):
    """从pickle文件中加载数据
    参数:
        load_path: 加载路径，需以.pkl结尾
    返回:
        加载的数据
    """
    # 确保文件存在
    if not os.path.exists(load_path):
        raise FileNotFoundError(f"File not found: {load_path}")
    # 加载pickle文件
    with open(load_path, 'rb') as f:
        data = pickle.load(f)
    return data


def save_dataset(ds, output_path):
    """
    保存数据集（去除偏移信息，避免数值错乱，保持中等压缩. 时间维度只要是pd.Timestamp/datetime类型，就会被转换为CF标准的。
    Args:
        ds: xarray.Dataset
        output_path: 输出文件路径
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    ds = ds.copy(deep=True)
    encoding = {}

    for var in ds.data_vars:
        # 显式排除 object、datetime、timedelta 类型
        if (ds[var].dtype == np.dtype('O') or
            np.issubdtype(ds[var].dtype, np.datetime64) or
            np.issubdtype(ds[var].dtype, np.timedelta64)):
            encoding[var] = {'_FillValue': None}
        # 真正的浮点/整型才走压缩分支
        elif np.issubdtype(ds[var].dtype, np.integer) or np.issubdtype(ds[var].dtype, np.floating):
            dtype = 'float32' if np.issubdtype(ds[var].dtype, np.floating) else ds[var].dtype
            encoding[var] = {
                'dtype': dtype,
                'zlib': True,
                'complevel': 4,
                'shuffle': True,
                '_FillValue': None,
            }
        else:
            # 其余类型（如 bool、string）直接无填充
            encoding[var] = {'_FillValue': None}

        # 统一清理属性
        for attr in ['scale_factor', 'add_offset', '_FillValue', 'missing_value']:
            ds[var].attrs.pop(attr, None)

    # 坐标变量处理
    for coord in ds.coords:
        if np.issubdtype(ds[coord].dtype, np.datetime64):
            encoding[coord] = {
                'units': 'hours since 2000-01-01 00:00:00',
                'calendar': 'gregorian'
            }
        else:
            dtype = ds[coord].dtype if not np.issubdtype(ds[coord].dtype, np.floating) else 'float64'
            encoding[coord] = {'dtype': dtype, '_FillValue': None}
        # 清理坐标属性
        for attr in ['scale_factor', 'add_offset', '_FillValue']:
            ds[coord].attrs.pop(attr, None)

    ds.to_netcdf(
        output_path,
        encoding=encoding
    )

    file_size = Path(output_path).stat().st_size / (1024 * 1024)
    print(f"✓ 已保存为 CF-NetCDF: {output_path} ({file_size:.2f} MB)")


def save_dataarray(da: xr.DataArray, output_path: str):
    """
    保存单个 DataArray（复用 save_dataset 的逻辑）, 保存成dataset
    Args:
        da: xarray.DataArray
        output_path: 输出文件路径，需以 .nc 结尾
    """
    # 把 DataArray 包装成只有一个变量的 Dataset
    ds = da.to_dataset(name=da.name or 'data')
    save_dataset(ds, output_path)
    


# def ts2nc(ts_sf:torch.tensor, ts_up:torch.tensor, ts_wind100, ts_sw ,time: datetime):
#     '''  A template to save array to nc.
#     Args:
#         ts_up: upper tensor shape: var_plev_lat_lon  
#         ts:  surface tensor   shape: var_lat_lon 
#         ts_wind: 100m velocity tesnor
#         ts_sw  : short_wave tensor
#         path: output nc path (ends with .nc)
#     '''
    
#     assert ts_sf.ndim==3 and ts_up.ndim==4 
#     tonp = lambda x: x.detach().cpu().numpy()
#     directory = './gsj'
#     path_up = time.strftime(directory+'/Up_china_amip_Ens_'+str(member)+'_%Y_%m_%d_%H.nc')
#     path_sf = time.strftime(directory+'/Surface_china_amip_Ens_'+str(member)+'_%Y_%m_%d_%H.nc')
#     data_sf, data_up, data_wind, data_sw = tonp(ts_sf), tonp(ts_up), tonp(ts_wind100), tonp(ts_sw)

#     # Coords
#     china = [[120,360], [260,580]]
#     lat = np.linspace(90,-90,721).astype(np.float32)[china[0][0]:china[0][1]]
#     lon = np.linspace(0,360,1440).astype(np.float32)[china[1][0]:china[1][1]]
#     plevels = np.array([100000.,  97500.,  95000.,  92500.,  90000.,  87500.,  85000.,  82500.,
#           80000.,  77500.,  75000.,  70000.,  65000.,  60000.,  55000.,  50000.,
#           45000.,  40000.,  35000.,  30000.,  25000.,  22500.,  20000.,  17500.,
#           15000.,  12500.,  10000.,   7000.,   5000.,   3000.,   2000.,   1000.,
#           700.,    500.,    300.,    200.,    100.])
#     inx = [ 0, 3, 6, 11, 13, 15, 17, 19, 20, 22, 24, 26, 28]
#     plev = plevels[inx]
#     var_pl = ['z','q','t','u','v']
#     var_sf = ['msl','u10','v10','t2','precipitation_1h']
    
#     sw_time = pd.date_range(start=time, freq='10min', periods=6)
#     sw_lat  =  
#     sw_lon  =  

#     wind100_time = time
#     wind100_lat  = 
#     wind100_lon  = 

#     # dataset 
#     ds_sf = xr.DataArray(data_sf, name='surface output', dims=['var','lat','lon'], coords={'var':var_sf,'lat':lat, 'lon':lon}).to_dataset(dim='var')
#     ds_up = xr.DataArray(data_up, name='upper output', dims=['var','plev','lat','lon'], coords={'var':var_pl,'plev':plev,'lat':lat, 'lon':lon}).to_dataset(dim='var')
#     da_wind = xr.DataArray(data_wind, name='wind100', dims=['wind100_time','wind100_lat','wind100_lon'], 
#                             coords={'wind100_time': wind100_time,'wind100_lat':wind100_lat, 'wind100_lon':wind100_lon })
#     da_sw   = xr.DataArray(data_sw, name='sw', dims=['sw_time','sw_lat','sw_lon'], coords={'sw_time': sw_time,'sw_lat':sw_lat, 'sw_lon':sw_lon })
    
#     ds_sf['sw'] = da_sw 
#     ds_sf['wind100'] = da_wind 
#     ds_sf.precipitation_1h.attrs['units'] = 'mm/h'
#     ds_sf.sw.attrs['units'] = "W/m^2"

#     ds_sf.to_netcdf(path_sf)
#     ds_up.to_netcdf(path_up)
