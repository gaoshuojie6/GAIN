"""An observation-reach proxy and arithmetic-mean-preserving positivity blend."""
import numpy as np
from scipy.spatial import cKDTree

EARTH_KM=6371.
SCALE_KM=500.


class NearestMasks:
    def __init__(self,lat,lon):
        a,b=np.meshgrid(np.deg2rad(lat),np.deg2rad(lon),indexing="ij")
        self.grid=np.column_stack((np.cos(a).ravel()*np.cos(b).ravel(),
                                   np.cos(a).ravel()*np.sin(b).ravel(),np.sin(a).ravel()))
        self.cache={}
        self.lookups=0
        self.misses=0
    def query(self,mask):
        key=np.packbits(mask.ravel()).tobytes()
        self.lookups+=1
        if key not in self.cache:
            site=np.flatnonzero(mask.ravel())
            if len(site)==0:
                raise ValueError("empty site mask must use unit weights")
            d,k=cKDTree(self.grid[site]).query(self.grid,workers=1)
            self.cache[key]=(k,np.exp(-np.square(d*(EARTH_KM/SCALE_KM))))
            self.misses+=1
        return self.cache[key]


def blend_observable(baseline,valid,channels,by_site,nearest):
    weights=np.ones_like(baseline)
    W=baseline.reshape(len(channels),*baseline.shape[-2:])
    V=valid.reshape(W.shape)
    out=weights.reshape(W.shape)
    audit={}
    for i,c in enumerate(channels):
        ok=V[i]
        if c not in by_site or not ok.any():
            audit[c]={"mean_weight":1.,"min_weight":1.,"max_weight":1.,"max_gate":0.,"gate_mean":0.,
                      "fallback":True}
            continue
        stations,reliability=by_site[c]
        index,decay=nearest.query(stations)
        gate=(decay*reliability[index]).reshape(ok.shape)[ok]
        source=np.asarray(W[i][ok],dtype=float)
        normalizer=gate.sum()
        if not normalizer>0.:
            audit[c]={"mean_weight":1.,"min_weight":1.,"max_weight":1.,"max_gate":0.,"gate_mean":0.,
                      "fallback":True}
            continue
        center=float(np.dot(gate,source)/normalizer)
        new=(1.-gate)+gate*(source/center)
        assert np.isfinite(new).all() and new.min()>0. and abs(new.mean()-1.)<5.e-12
        out[i][ok]=new
        rounded=out[i][ok].astype(float)
        audit[c]={"mean_weight":float(rounded.mean()),"min_weight":float(rounded.min()),"max_weight":float(rounded.max()),
                  "max_gate":float(gate.max()),"gate_mean":float(gate.mean()),"weighted_center":center,
                  "deviation_rms":float(np.sqrt(np.mean((rounded-1.)**2))),
                  "old_deviation_rms":float(np.sqrt(np.mean((source-1.)**2))),"fallback":False}
    return weights,dict(channels=audit,geometry_unique=nearest.misses,geometry_lookups=nearest.lookups)


def observability_flow_weights(backgrounds, observations, observed,
                               observation_variance, active, latitude,
                               longitude, channels, *, geometry=None):
    """Compute shared mean-one weights in normalized pressure-channel coordinates.

    Backgrounds are (member, channel, latitude, longitude). Remaining
    field inputs broadcast to the trailing shape. Observation variance
    is nominal R in the same coordinates as the normalized innovations.
    """
    members = np.asarray(backgrounds, dtype=np.float64)
    if members.ndim != 4 or members.shape[0] < 2:
        raise ValueError("expected at least two normalized background members")
    count = len(members)
    shape = members.shape[1:]
    channels = tuple(channels)
    if shape != (len(channels), len(latitude), len(longitude)):
        raise ValueError("background shape differs from channel and grid coordinates")
    y, observed, variance, active = [
        np.broadcast_to(value, shape)
        for value in (observations, observed, observation_variance, active)
    ]
    valid = active.astype(bool) & np.isfinite(members).all(axis=0)
    eligible = valid & observed.astype(bool) & np.isfinite(y)
    if np.any(eligible & (~np.isfinite(variance) | (variance <= 0))):
        raise ValueError("observability Flow requires finite positive nominal R at eligible observations")
    with np.errstate(invalid="ignore"):
        spread = members.var(axis=0, ddof=1)
    factor = (count - 1) / count
    inverse = np.ones(shape, dtype=np.float32)
    by_site = {}
    for i, channel in enumerate(channels):
        sites = eligible[i]
        if not sites.any():
            continue
        r = variance[i][sites]
        innovation = y[i][sites] - members[:, i, sites].mean(axis=0)
        floor = max(float(np.mean(innovation**2 - r)), float(np.median(r)))
        background_variance = floor + factor * spread[i][valid[i]]
        precision = 1. / background_variance
        inverse[i][valid[i]] = precision / precision.mean()
        site_variance = floor + factor * spread[i][sites]
        by_site[channel] = (sites, site_variance / (site_variance + r))
    if geometry is None:
        geometry = NearestMasks(latitude, longitude)
    return blend_observable(inverse, valid, channels, by_site, geometry)
