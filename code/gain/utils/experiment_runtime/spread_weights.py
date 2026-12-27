"""Read both loss-weight fields on the exact member and observation grids."""
from pathlib import Path
import numpy as np
import xarray as xr
from .guidance_policy import COMMON_FLOW_AMPLITUDE, COMMON_FLOW_WEIGHTING

def _as_sampler_weight(weight, template, term):
    if weight.dims != ('C', 'lat', 'lon'):
        raise ValueError(f'applied {term} weight must have dimensions C,lat,lon')
    for dimension in weight.dims:
        if not np.array_equal(weight[dimension].values, template[dimension].values):
            raise ValueError(f'applied {term} weight grid/channel mismatch: {dimension}')
    values = weight.values
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError(f'applied {term} weight must be finite and positive')
    weight = weight.astype('float32')
    if 'B' in template.dims:
        weight = weight.expand_dims(B=template.B)
    return weight.transpose(*template.dims)


def load_applied_guidance_weights(path, background, observations, observation_mask):
    """Load a frozen background-only map or its paired Flow observation weights."""
    with xr.open_dataset(Path(path)) as source:
        background_weight = _as_sampler_weight(source['weight'].load(), background, 'background')
        common = source.attrs.get('flow_weighting') == COMMON_FLOW_WEIGHTING
        if ('observation_weight' in source) != common:
            raise ValueError('applied map does not match the declared Flow weighting')
        if not common:
            return background_weight, None

        from .common_guidance_weights import observation_packet_sha256
        if (source.attrs.get('flow_amplitude') != COMMON_FLOW_AMPLITUDE
                or observations is None or observation_mask is None):
            raise ValueError('common Flow requires the frozen amplitude and its observation packet')

        order = dict(C=source.C, lat=source.lat, lon=source.lon)
        dims = ('C', 'lat', 'lon')
        obs = observations.sel(**order)
        if 'B' in obs.dims:
            obs = obs.squeeze('B', drop=True)
        obs = obs.transpose(*dims)
        mask = observation_mask.sel(**order).transpose(*dims)
        if observation_packet_sha256(obs.values, mask.values) != source.attrs.get('observation_packet_sha256'):
            raise ValueError('sampled observations differ from the Flow weight inputs')

        observation_weight = source['observation_weight'].sel(C=observations.C).load()
        observation_weight = _as_sampler_weight(observation_weight, observations, 'observation')
        if float(background_weight.max()) > 2.0 or float(observation_weight.max()) > 2.0:
            raise ValueError('common Flow weights exceeded their frozen amplitude')
        return background_weight, observation_weight
