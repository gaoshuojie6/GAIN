from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import threading
import time

HYBRID_PRIOR_METHOD = 'unconditional_hybrid_SDE_Euler_DPMpp2M'
UNIFORM_PRIOR_METHOD = 'unconditional_uniform_SDE_Euler'
ODE_PRIOR_METHOD = 'ODE'
def sample_unconditional_hybrid(sde, model, input_dict, *, t_start=1., dt=.001,
                                t_switch=.8, n1=100, n2=50, sde_noise_scale=1.5):
    """Coordinate canonical no-DPS Euler steps and the existing free ODE tail."""
    import torch
    from .sampler_configuration import two_stage_counts, sde_noise_coefficient
    from ddsa_shared.gsj_diffusion_v2 import Sampler, DPMSolver2M, LogSNRSchedule, NoGuidance
    n1, n2 = two_stage_counts(dict(n1=n1, n2=n2))
    if (isinstance(t_switch, bool) or not math.isfinite(float(t_switch))
            or not float(sde.t_bound) < float(t_switch) < float(t_start) <= 1.):
        raise ValueError('unconditional hybrid requires t_bound < switch < start <=1')
    if set(input_dict) - {'x', 'cond'}:
        raise ValueError('unconditional inputs contain only noise and model auxiliary channels')
    process_noise = sde_noise_coefficient(sde, sde_noise_scale)
    model, current, dt = sde.tots(model, t_start, dt)
    input_dict['x'] = sde.tots(input_dict['x'])
    if 'cond' in input_dict:
        input_dict['cond'] = sde.tots(input_dict['cond'])
    # Match the existing hybrid's repeated subtraction and exact n1 count.
    delta = (current - t_switch) / n1
    with torch.no_grad():
        for _ in range(n1):
            input_dict = sde.single_SDE_Euler(model, input_dict, current, delta,
                                            tots_opt=False, e=process_noise)
            current = current - delta
        tail = Sampler(sde=sde, solver=DPMSolver2M(), schedule=LogSNRSchedule(n_steps=n2),
                       guidance=NoGuidance())
        # Do not pass e to Sampler: its original g/PF and ODE behavior stay intact.
        # Retain its existing normalized-state clamp [-20,20]; this is not new
        # physical-output clipping and must be disclosed in later raw-CDF work.
        return tail.sample(model, input_dict, t_start=current, n_steps=n2,
                           desc='ODE-DPM2M-unconditional')


def sample_unconditional_uniform(sde, model, input_dict, *, t_start=1.,
                                  t_end=.0001, n_steps=100, sde_noise_scale=1.5):
    """ExactlyN equal-time classic Euler updates; no DPM/logSNR tail or DPS."""
    import torch
    from .sampler_configuration import sde_noise_coefficient
    if type(n_steps) is not int or n_steps < 1:
        raise ValueError("uniform Euler requires a positive integer step count")
    if not math.isfinite(float(t_end)) or not 0 < float(t_end) < float(t_start) <= 1:
        raise ValueError("uniform Euler requires0 < end < start <=1")
    if abs(float(sde.t_bound)-float(t_end)) > 1e-9:
        raise ValueError("uniform endpoint must equal the shared numerical lower bound")
    if set(input_dict)-{'x','cond'}:
        raise ValueError("unconditional inputs contain only noise and model auxiliary channels")
    process_noise=sde_noise_coefficient(sde,sde_noise_scale)
    effective_start=float(sde.tots(t_start))
    if effective_start<=float(t_end):raise ValueError("clamped start must exceed the endpoint")
    dt=(effective_start-float(t_end))/n_steps
    times=[effective_start-i*dt for i in range(n_steps+1)]
    times[-1]=float(t_end)
    model=sde.tots(model)
    input_dict['x']=sde.tots(input_dict['x'])
    if 'cond' in input_dict: input_dict['cond']=sde.tots(input_dict['cond'])
    actual_times=[]
    with torch.no_grad():
        for i in range(n_steps):
            current,delta=sde.tots(times[i],dt)
            actual_times.append(float(current))
            input_dict=sde.single_SDE_Euler(model,input_dict,current,delta,
                tots_opt=False,e=process_noise)
    input_dict['_uniform_timestep_audit']=dict(
        solver='classic single_SDE_Euler',schedule='uniform diffusion time',
        timesteps=times,step_size=dt,model_evaluations=n_steps,
        requested_t_start=float(t_start),effective_t_start=effective_start,
        effective_model_timesteps=actual_times,effective_step_size=float(delta),
        ode_model_evaluations=0,dps_calls=0,pf_coefficient='original unchanged g(t)')
    return input_dict
