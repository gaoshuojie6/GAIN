import numpy as np, pandas as pd, xarray as xr, os
from .guidance_policy import COMMON_FLOW_WEIGHTING,COMMON_FLOW_AMPLITUDE
VARS=['u','v','q','t','z']
LEVELS=[100000,97500,95000,92500,90000,87500,85000,82500,80000,77500,75000,70000,65000,60000,55000,50000,45000,40000,35000,30000,25000,22500,20000,17500,15000,12500,10000]
LAT=np.arange(-89,91);LON=np.arange(360)
def normalized_flow_backgrounds(model,forecasts,start,interval,channels):
 """Read the same member targets, in the same coordinates, as the sampler."""
 step=pd.Timedelta(hours=interval)
 return np.stack([
    model.h2toda2(start,step,h2path=path).sel(C=channels,lat=LAT,lon=LON)
    .transpose('B','C','lat','lon').isel(B=0).values
    for path in forecasts
 ])

def common_flow_dataset(fields,packet,minimum_sp,*,frozen_geometry=None):
 """Store both loss weights together, with physical and observation support."""
 from utils.experiment_runtime.common_guidance_weights import common_flow_weights,observation_packet_sha256
 y,seen,variance=packet
 pressure_active=np.asarray(LEVELS)[:,None,None]<=minimum_sp.values[None]
 terrain=np.tile(pressure_active,(len(VARS),1,1))
 available=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else 1
 wb,wo,spread,_,audit=common_flow_weights(
    fields,y[:-1],seen[:-1],variance[:-1],terrain,LAT,LON,workers=min(4,available),frozen_geometry=frozen_geometry)
 active=terrain & np.isfinite(fields).all(axis=0)
 shape=(1,len(LAT),len(LON))
 ones=np.ones(shape,dtype=np.float32)
 channels=[f'{v}{p}' for v in VARS for p in LEVELS]+['sp']
 dims=('C','lat','lon')
 maps=xr.Dataset({
    'weight':(dims,np.concatenate([wb,ones])),
    'observation_weight':(dims,np.concatenate([wo,ones])),
    'ensemble_variance':(dims,np.concatenate([spread,np.full(shape,np.nan)])),
    'background_active':(dims,np.concatenate([active,np.zeros(shape,dtype=bool)]).astype('int8')),
 },coords={'C':channels,'lat':LAT,'lon':LON},attrs={
    'flow_weighting':COMMON_FLOW_WEIGHTING,
    'flow_amplitude':COMMON_FLOW_AMPLITUDE,
    'observation_packet_sha256':observation_packet_sha256(y,seen),
 })
 report=dict(zip(channels[:-1],audit))
 report['sp']={'loss_grid_mean':1.0,'observation_weight_mean':1.0}
 return maps,report
