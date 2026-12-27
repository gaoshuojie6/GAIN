from typing import Literal 
import pandas as pd 
from ddsa_shared.gsj_logger import logger
from pathlib import Path 




def time2name(
        time: pd.Timestamp,
        type: Literal['ori', 'era5', 'h0', 'h1', 'h2', 'h3','case'],
        mode: Literal['oper', 'era5','persistence'] = 'oper',
        suffix: bool = True,
    ) -> str:
    """根据 type / time / mode 返回 workdir 后面接的文件名字符串"""
    if not isinstance(time, pd.Timestamp):
        time = pd.Timestamp(time)
    ts = time.strftime("%Y%m%d%H")
    if type == 'era5':
        name = f'{mode}_{ts}.era5.nc'
    elif type == 'ori':
        name = f'{mode}_era5_{ts}.nc'
    elif type == 'h0':
        name = f'{mode}_{ts}.h0.nc'
    elif type == 'h1':
        name = f'{mode}_{ts}.h1.nc'
    elif type == 'h2':
        name = f'{mode}_{ts}.h2.nc'
    elif type == 'h3':
        name = f'{mode}_{ts}.h3.nc'
    elif type=='case':
        name = f'{mode}_{ts}'
    else:
        raise ValueError(f'Unknown type {type}')
    if not suffix:
        name = name.replace('.nc', '')
    return name


def time2path(
        time: pd.Timestamp, 
        type:Literal['ori','era5','h0', 'h1','h2', 'h3'],
        workdir: Path,
        mode:Literal['oper','era5','persistence'] = 'oper'
    ):
    workdir = Path(workdir)
    name = time2name(time, type, mode)
    path = workdir / name
    if not path.exists():
        logger.warning(f'{path} not exists')
    return path
