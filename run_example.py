"""Single-site GAIN example using the paper kernels and a May 2024 ERA5 subset."""
import argparse
import json
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'code/gain'
ERA5 = ROOT / 'example/data/era5'
NATIVE = ROOT / 'native'
MODEL = ROOT / 'model/model_checkpoints_sid2_shallow_wide/step_100000_0.0878.pt'
SPEC = json.loads((ROOT / 'example/config.json').read_text())


def configure(out):
    os.environ.update(
        DDSA_SHARED_DATA_DIR=str(ROOT), DDDA_STATICS_DIR=str(ROOT/'statics'),
        DDDA_CHECKPOINT=str(MODEL), DDDA_ROOT=str(SRC), DDDA_OUTPUT_ROOT=str(out),
        DDSA_ERA5_LAYOUT='daily_candidates', ERA5_PRESSURE_ROOT=str(ERA5),
        DDDA_LAND_MASK=str(ROOT/'example/data/land_mask.nc'),
        GMCORE_ROOT=str(NATIVE), GMCORE_NAMELIST=str(NATIVE/'runtime/namelist'),
        GMCORE_ETOPO=str(NATIVE/'assets/ETOPO1_Ice_g_gmt4.grd'),
        GMCORE_BIN=str(NATIVE/'build/gmcore_driver.exe'),
        GMCORE_MPIEXEC=str(NATIVE/'run_mpi.sh'),
        GMCORE_PREBUILT_ENV=str(NATIVE/'runtime/library_env.sh'),
        GMCORE_NPROC=str(SPEC['gmcore_nproc']), OMP_NUM_THREADS='1',
        MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    sys.path.insert(0, str(SRC))


def make_network(model, start):
    import numpy as np
    import xarray as xr
    from utils.experiment_runtime.support_asset import minimum_surface_pressure
    from utils.experiment_runtime.robustness_protocol import columns
    from utils.experiment_runtime.observations import apply_month_support, apply_surface_pressure_support
    from utils.experiment_runtime.paired_backgrounds import LAT, LON, VARS, LEVELS
    pressure, _ = minimum_surface_pressure(ERA5, start, SPEC['support_window_hours'], LAT, LON)
    names = [f'{v}{level}' for v in VARS for level in LEVELS] + ['sp']
    if names != list(model.C) or SPEC['mask_seed'] != 42 or SPEC['land_fraction'] is not None:
        raise ValueError('This example requires the original reference network and channel order')
    sites = columns(len(LAT)*len(LON), SPEC['nall'])
    grid = np.zeros((len(LAT), len(LON)), np.float32)
    grid.flat[sites] = 1
    mask = xr.DataArray(np.broadcast_to(grid, (len(names), *grid.shape)).copy(),
                        dims=['C','lat','lon'], coords=dict(C=names, lat=LAT, lon=LON))
    mask = apply_surface_pressure_support(apply_month_support(model.mask_gen, mask), pressure)
    if int(mask.max('C').sum()) != SPEC['nall'] or mask.sel(C='sp').any():
        raise ValueError('Unexpected observation support')
    return mask, pressure


def packet(model, valid, mask):
    import numpy as np
    from utils.experiment_runtime.observations import (
        noisy_observations, field_standard_deviation, _normalization_field)
    observations = noisy_observations(model, model.getda2(valid, read_source=True),
                                      mask, SPEC['noise_fraction'], valid)
    observations = observations.transpose('C','lat','lon')
    if not np.isfinite(observations.values).all():
        raise ValueError('Nonfinite observation')
    variance = np.zeros(mask.shape, dtype=np.float64)
    for index, channel in enumerate(list(model.C)[:-1]):
        var, level = channel[0], int(channel[1:])
        token = model._ERA5_mode_tokens[list(model.ERA5_var).index(var)]
        std = _normalization_field(model, '_ERA5_norm_std_dict', token,
                                   var, level, observations.isel(C=index))
        variance[index] = (SPEC['noise_fraction'] * field_standard_deviation(model,var,level)/std)**2
    return observations, variance


def verified_geometry():
    """Verify original neighbor membership, chord distance and taper, including ties."""
    import hashlib
    import numpy as np
    from scipy.spatial import cKDTree
    from utils.experiment_runtime.observability_weights import NearestMasks, EARTH_KM, SCALE_KM
    from utils.experiment_runtime.paired_backgrounds import LAT, LON
    xyz = NearestMasks(LAT,LON).grid
    result = {}
    with np.load(ROOT/'example/geometry_archive.npz',allow_pickle=False) as data:
        for key in sorted(k.split('_')[0] for k in data if k.endswith('_sites')):
            sites = data[key+'_sites']
            mask = np.zeros(len(xyz),bool)
            mask[sites] = True
            signature = np.packbits(mask).tobytes()
            if hashlib.sha256(signature).hexdigest() != key or not np.array_equal(np.flatnonzero(mask),sites):
                raise ValueError('Invalid neighborhood support')
            cells = xyz[sites]
            ix = data[key+'_indices']
            if ix.min()<0 or ix.max()>=len(sites) or np.any(np.diff(np.sort(ix,axis=1),axis=1)==0):
                raise ValueError('Invalid neighbor index')
            distances,_ = cKDTree(cells).query(cells,k=min(8,len(sites)))
            km = np.linalg.norm(cells[:,None,:]-cells[ix],axis=-1)*EARTH_KM
            np.testing.assert_allclose(km, distances*EARTH_KM, atol=1e-9, rtol=0)
            np.testing.assert_allclose(km, data[key+'_chord_km'], atol=1e-9, rtol=0)
            taper = np.exp(-(km/SCALE_KM)**2)
            taper[km<1e-9*EARTH_KM] = 0
            np.testing.assert_allclose(taper,data[key+'_taper'],atol=2e-13,rtol=0)
            result[signature] = (ix,data[key+'_taper'])
    print(f'Verified {len(result)} distinct masks against nearest-neighbor distances')
    return result


def compare_archived_weights(obs, mask, variance, pressure, geometry):
    """Recompute the two Figure 9 channels from the original ten 1-hour forecasts."""
    import numpy as np
    from utils.experiment_runtime.common_guidance_weights import common_flow_weights
    from utils.experiment_runtime.paired_backgrounds import LAT, LON
    with np.load(ROOT/'example/h1_backgrounds.npz',allow_pickle=False) as sample:
        names = sample['names'].tolist()
        fields = sample['members']
    if names != ['z50000','u85000'] or fields.shape != (10,2,180,360):
        raise ValueError('Unexpected background sample')
    rows = [list(obs.C.values).index(name) for name in names]
    active = np.stack([pressure.values >= p for p in (50000,85000)])
    wb, wo, _, _, _ = common_flow_weights(fields,obs.values[rows],mask.values[rows],
                                           variance[rows],active,LAT,LON,frozen_geometry=geometry)
    with np.load(ROOT/'figures/fig09/data/guidance_weights.npz',allow_pickle=False) as ref:
        for i, key in enumerate(('z500','u850')):
            for term, array in [('background',wb[i]),('observation',wo[i])]:
                delta = np.max(np.abs(array-ref[key+'_'+term]))
                print(f'Figure 9 {key} {term} max absolute difference {delta:.3g}')
                np.testing.assert_allclose(array,ref[key+'_'+term],atol=2e-6,rtol=1e-6)


def forecast(inputs, target):
    from utils.gmcore import run_gmcore2
    paths = []
    for index, analysis in enumerate(inputs):
        path = target / f'forecast_{index:02d}'
        path.mkdir()
        shutil.copyfile(analysis, path/'input.nc')
        run_gmcore2(path, 'input.nc', 'cycle', 1)
        result = path/'cycle.h2.nc'
        if not result.is_file():
            raise FileNotFoundError(result)
        paths.append(result)
    return paths


def execute(args, out):
    configure(out)
    import numpy as np
    import pandas as pd
    import torch
    from ddsa_shared.config import c
    from utils.global_diffusion import GlobalDiffusion
    from utils.experiment_runtime.inference_runtime import inference_context
    from utils.experiment_runtime.cycle_seeds import posterior_member_seeds
    from utils.experiment_runtime.paired_backgrounds import normalized_flow_backgrounds, common_flow_dataset
    from utils.experiment_runtime.rotary_noise import PAPER_CENTERED_NOISE, posterior_group_noise, rotary_basis_seed
    from utils.experiment_runtime.common_guidance_weights import observation_packet_sha256
    from utils.experiment_runtime.guidance_policy import PAPER_POLICY_ID
    from utils.path import time2path
    if SPEC['guidance_policy_id'] != PAPER_POLICY_ID or SPEC['member_count'] != 10:
        raise ValueError('Unknown ensemble recipe')
    geometry = verified_geometry()
    start = pd.Timestamp(SPEC['date'])
    times = pd.date_range(start,periods=SPEC['window_hours']+1,freq='h')
    check = args.action == 'check'
    if not check:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('A BF16-compatible CUDA device is required')
        if args.method != 'obs_only' and args.hours:
            from utils.gmcore import resolve_gmcore_assets
            resolve_gmcore_assets()
            if not shutil.which('docker'):
                raise RuntimeError('Build the supplied native environment with Docker first')
    cfg = SimpleNamespace(c=c, device=torch.device('cpu' if check else 'cuda:0'),
        workdir=out, dataset_times=times, init=start, pathmode='oper', sdedit_n=0,
        guidance_background=0., use_gamma_field=False, nall=SPEC['nall'], ens_num=1,
        method='multi-condition-Euler-dpm++2m', dt=SPEC['dt'], t_switch=SPEC['t_switch'])
    model = GlobalDiffusion(cfg)
    if model.dps_grad_mode != 'l2sq' or model.shape != (1,136,180,360):
        raise ValueError('Unexpected sampler shape or loss')
    mask, pressure = make_network(model,start)
    archive = json.loads((ROOT/'example/observation_keys.json').read_text())
    previous = []
    for h, valid in enumerate(times[:args.hours+1]):
        obs, variance = packet(model,valid,mask)
        group_seed = rotary_basis_seed(valid)
        seeds = posterior_member_seeds(SPEC,h) if h else SPEC['initial_member_seeds']
        print(f'h{h} {valid}  columns={int(mask.max("C").sum())}  active={int(mask.sum())}  '
              f'group_seed={group_seed}  observation_sha256={observation_packet_sha256(obs.values,mask.values)}',
              flush=True)
        if int(archive[h]['group_basis_seed']) != group_seed:
            raise ValueError('Centered noise seed mismatch')
        if h and archive[h]['observation_packet_sha256'] != observation_packet_sha256(obs.values,mask.values):
            raise ValueError('Observation packet differs from archived values. Check precision and dependency versions.')
        if check:
            if h == 1:
                compare_archived_weights(obs, mask, variance, pressure, geometry)
            if model.extra_channel(valid).shape != (5,180,360):
                raise ValueError('Missing geographic or solar conditioning')
            continue
        stepdir = out/f'h{h:02d}'
        stepdir.mkdir()
        backgrounds = forecast(previous,stepdir) if h and args.method != 'obs_only' else []
        cfg.guidance_background = SPEC['analysis_gbg'] if backgrounds else 0.
        cfg.applied_background_weight_file = None
        if backgrounds and args.method == 'flow':
            fields = normalized_flow_backgrounds(model, backgrounds, times[h-1], 1, list(model.C)[:-1])
            weights,_ = common_flow_dataset(fields,(obs.values, mask.values, variance),pressure,frozen_geometry=geometry)
            cfg.applied_background_weight_file = stepdir/'weights.nc'
            weights.to_netcdf(cfg.applied_background_weight_file)
            del fields, weights
        previous = []
        for i,seed in enumerate(seeds):
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)
            cfg.workdir = model.workdir = stepdir/f'member_{i:02d}'
            model.workdir.mkdir()
            init = times[h-1] if backgrounds else valid
            cfg.init = init
            with inference_context(inference_dtype=SPEC['inference_dtype']), \
                 posterior_group_noise(model,i,group_seed,PAPER_CENTERED_NOISE) as draws:
                model.posterior_sample(init, valid-init, ens_num=1, mask=mask, obs=obs,
                    path=backgrounds[i] if backgrounds else None, method=cfg.method,
                    guidance=SPEC['analysis_gobs'], dt=cfg.dt, t_switch=cfg.t_switch,
                    n1=SPEC['n1'], n2=SPEC['n2'], use_gamma_field=False,
                    sde_noise_scale=SPEC['cycle_sde_noise_scale' if backgrounds else 'coldstart_sde_noise_scale'])
            if draws != dict(initial=1,euler=SPEC['n1']):
                raise RuntimeError(f'Incomplete random draw sequence {draws}')
            target = time2path(valid,'era5',model.workdir,'oper')
            if not target.is_file():
                raise FileNotFoundError(target)
            previous.append(target)
    if check:
        print('Checked the trained model and observation packets. No reverse sampling or forecasts ran.')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('check','run'))
    parser.add_argument('--method',choices=('obs_only','uniform','flow'),default='flow')
    parser.add_argument('--hours',type=int,choices=range(7),default=1)
    parser.add_argument('--output',type=Path,help='New directory outside this package for a run')
    args=parser.parse_args()
    if not MODEL.exists() or not (ROOT / "example/geometry_archive.npz").exists():
        parser.error("Model weights and example inputs are required. See docs/README.md for the data bundle.")
    if args.action=='check':
        with tempfile.TemporaryDirectory() as temp:
            execute(args, Path(temp))
    else:
        out = args.output.resolve() if args.output else None
        if not out or out==ROOT or ROOT in out.parents or out.exists():
            parser.error('run requires --output with an unused path outside this package')
        out.mkdir(parents=True)
        execute(args,out)
