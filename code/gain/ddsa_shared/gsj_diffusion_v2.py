"""
gsj_diffusion_v2.py — SDE / ODE / DPS 扩散推理框架 (解耦重构版)

核心设计变更 (vs gsj_diffusion.py):
1. Solver / Guidance / Projector 解耦:
   - Solver:  只负责"给定 model_output, 如何更新 sample" (DPM1/2S/2M/Euler)
   - Guidance: 只负责"如何修正 model_output 或 sample" (DPS/SAIP/multi)
   - TimestepSchedule: 只负责"生成 t 序列" (uniform_t / logsnr / karras)
   加法替代乘法: 新增 solver/guidance/schedule 自动适配所有组合。

2. λ 空间步长:
   - 所有 Solver 内部使用 half-logSNR (λ) 计算步长 h = Δλ/2.
   - TimestepSchedule 支持在 λ 空间均匀采样或 Karras ρ-schedule,
     通过二分反演得到标量 t 网格。

3. 2 阶 Solver:
   - DPMSolver2S: DPM-Solver-2S (singlestep midpoint, 2 NFE/step).
   - DPMSolver2M: DPM-Solver++(2M) (multistep, 1 NFE/step, data-prediction).
   - 同 NFE 下 2M 通常优于 2S，推荐作为默认 ODE solver.

4. 兼容层:
   - 保留旧 SDE 类的所有公共方法签名 (ODE_DPM1, SDE_Euler_DPS, ...),
     内部转发到新架构，用户无需修改现有脚本.

参考设计: HuggingFace diffusers (scheduler.step 统一接口 + pipeline 层 guidance)
"""

import torch, math
from torch import nn
import torch.nn.functional as F
import os, sys
from functools import partial
import numpy as np
import xarray as xr
from typing import Callable, Optional, Literal, List, Tuple, Union
from collections import defaultdict
from tqdm import tqdm
from scipy.ndimage import distance_transform_edt

# Reuse existing plotting / logging from ddsa_shared
try:
    from .gsj_plot import see
    from .gsj_logger import logger
except ImportError:
    # Fallback for standalone usage
    see = lambda x: None
    import logging
    logger = logging.getLogger(__name__)


# =========================================================================
# qc_of_input — 类型转换工具 (与原版完全一致)
# =========================================================================

class qc_of_input:
    def __init__(self, device, dtype=torch.float32):
        self.device = torch.device(device)
        self.dtype = dtype

    def tots(self, *args):
        results = []
        for arg in args:
            if isinstance(arg, torch.nn.Module):
                results.append(arg.to(self.device, dtype=self.dtype))
                continue
            if isinstance(arg, xr.DataArray):
                arg = torch.from_numpy(arg.values).to(self.device, dtype=self.dtype)
            if isinstance(arg, np.ndarray):
                if arg.ndim <= 1:
                    arg = arg.reshape(-1, 1, 1, 1) if arg.ndim == 1 else arg.reshape(1, 1, 1, 1)
                    arg = torch.from_numpy(arg).to(self.device, dtype=torch.float32).clamp_max(0.9999)
                else:
                    if arg.ndim == 3: arg = arg[None, ...]
                    arg = torch.from_numpy(arg).to(device=self.device, dtype=self.dtype)
            elif isinstance(arg, (int, float)):
                arg = torch.tensor((arg,), dtype=torch.float32, device=self.device)[:, None, None, None].clamp_max(0.9999)
            elif isinstance(arg, torch.Tensor):
                if arg.ndim == 3: arg = arg.unsqueeze(0).to(self.device, dtype=self.dtype)
                elif arg.ndim == 4: arg = arg.to(self.device, dtype=self.dtype)
                elif arg.ndim <= 1:
                    arg = arg.view(-1, 1, 1, 1) if arg.ndim == 1 else arg.view(1, 1, 1, 1)
                    arg = arg.to(self.device, dtype=torch.float32).clamp_max(0.9999)
            else:
                raise TypeError(f'tots: Unsupported input type {type(arg)}')
            assert arg.ndim == 4, f'tots: arg must be 3D/4D tensor, got {arg.ndim}D'
            results.append(arg)
        if len(results) == 0:
            return None
        return tuple(results) if len(results) > 1 else results[0]

    def tots_dict(self, input_dict):
        out = {}
        for k, v in input_dict.items():
            if k in ('x', 'cond'):
                out[k] = self.tots(v)
            else:
                out[k] = v
        return out

    def smooth_mask_inward(self, mask, transition_width=10, method='erosion'):
        original_shape = mask.shape
        squeeze_batch = squeeze_channel = False
        if mask.ndim == 2:
            mask = mask.unsqueeze(0).unsqueeze(0)
            squeeze_batch = squeeze_channel = True
        elif mask.ndim == 3:
            mask = mask.unsqueeze(0)
            squeeze_batch = True
        N, C, H, W = mask.shape
        smooth_masks = []
        for b in range(N):
            batch_masks = []
            for c in range(C):
                binary_mask = (mask[b, c] > 0.5).cpu().numpy()
                if method == 'edt':
                    dist = distance_transform_edt(binary_mask)
                else:
                    dist = self._fast_distance_transform(mask[b, c])
                if isinstance(dist, np.ndarray):
                    dist = torch.from_numpy(dist).float()
                batch_masks.append(torch.clamp(dist / transition_width, 0, 1))
            smooth_masks.append(torch.stack(batch_masks))
        result = torch.stack(smooth_masks)
        if squeeze_channel: result = result.squeeze(1)
        if squeeze_batch: result = result.squeeze(0)
        return result

    def _fast_distance_transform(self, mask):
        device = mask.device
        binary = (mask > 0.5).float().unsqueeze(0).unsqueeze(0)
        kernel = torch.ones(1, 1, 3, 3, device=device)
        dist = torch.zeros_like(mask)
        eroded = binary.clone()
        for i in range(1, 100):
            eroded = F.conv2d(eroded, kernel, padding=1)
            eroded = (eroded >= 9).float()
            if eroded.sum() == 0: break
            dist = torch.where(eroded[0, 0] > 0, float(i), dist)
        return dist


# =========================================================================
# Scheduler — 灵活调度器基类及全部子类 (与原版完全一致)
# =========================================================================

class Scheduler:
    """扩散模型/流匹配调度器基类."""
    def __init__(self, device='cpu', dtype=torch.float32, target_type='v'):
        self.device = torch.device(device)
        self.dtype = dtype
        self.target_type = target_type

    def _ensure_tensor(self, t):
        if not isinstance(t, torch.Tensor):
            t = torch.tensor([t], dtype=torch.float32, device=self.device)
        return t.float().to(self.device)

    def _broadcast_t(self, t, ndim):
        t = self._ensure_tensor(t)
        return t.view(-1, *([1] * (ndim - 1)))

    def _grad(self, fn, t):
        t_ = self._ensure_tensor(t).detach().requires_grad_(True)
        with torch.enable_grad():
            val = fn(t_)
            if val.sum().grad_fn is None:
                return torch.zeros_like(t_)
            grad = torch.autograd.grad(val.sum(), t_, create_graph=False, retain_graph=False)[0]
        return grad.detach()

    def logsnr(self, t):
        a = self.alpha(t)
        s = self.sigma(t)
        return torch.log(a ** 2 / (s ** 2).clamp(min=1e-12))

    def alpha(self, t):
        return torch.sqrt(torch.sigmoid(self.logsnr(t)))

    def sigma(self, t):
        return torch.sqrt(torch.sigmoid(-self.logsnr(t)))

    def _has_analytic_dlogsnr(self):
        return type(self).dlogsnr is not Scheduler.dlogsnr

    def dalpha(self, t):
        if self._has_analytic_dlogsnr():
            a = self.alpha(t)
            s = self.sigma(t)
            dl = self.dlogsnr(t)
            return a * s ** 2 / 2.0 * dl
        return self._grad(self.alpha, t)

    def dsigma(self, t):
        if self._has_analytic_dlogsnr():
            a = self.alpha(t)
            s = self.sigma(t)
            dl = self.dlogsnr(t)
            return -s * a ** 2 / 2.0 * dl
        return self._grad(self.sigma, t)

    def dlogsnr(self, t):
        return self._grad(self.logsnr, t)

    def drift_coeff(self, t):
        if self._has_analytic_dlogsnr():
            s = self.sigma(t)
            dl = self.dlogsnr(t)
            return s ** 2 / 2.0 * dl
        return self._grad(lambda s: torch.log(self.alpha(s).clamp(min=1e-12)), t)

    def diffusion_coeff(self, t):
        g2 = -self.dlogsnr(t)
        return self.sigma(t) * torch.sqrt(g2.clamp(min=1e-12))


# =============================================================================
# VectorScheduler 向量化内核
# =============================================================================

def _params_cosine(ss, d, dt):
    return dict(a=torch.tensor([s._a for s in ss], device=d, dtype=dt),
                b=torch.tensor([s._b for s in ss], device=d, dtype=dt),
                off=torch.tensor([s._logsnr_offset for s in ss], device=d, dtype=dt))

def _ls_cosine(t, p):
    u = p['a'][None, :] * t[:, None] + p['b'][None, :]
    return -2.0 * torch.log(torch.tan(u).clamp(min=1e-12)) + p['off'][None, :]

def _dls_cosine(t, p):
    u = p['a'][None, :] * t[:, None] + p['b'][None, :]
    return -2.0 * p['a'][None, :] / (torch.sin(u) * torch.cos(u)).clamp(min=1e-12)

def _as_cosine(t, p):
    ls = _ls_cosine(t, p)
    return torch.sqrt(torch.sigmoid(ls)), torch.sqrt(torch.sigmoid(-ls))

def _das_cosine(t, p):
    ls = _ls_cosine(t, p)
    dls = _dls_cosine(t, p)
    a, s = torch.sqrt(torch.sigmoid(ls)), torch.sqrt(torch.sigmoid(-ls))
    return a * s ** 2 / 2.0 * dls, -s * a ** 2 / 2.0 * dls


def _params_sigmoid(ss, d, dt):
    return dict(start=torch.tensor([s.start for s in ss], device=d, dtype=dt),
                end=torch.tensor([s.end for s in ss], device=d, dtype=dt),
                tau=torch.tensor([s.tau for s in ss], device=d, dtype=dt),
                off=torch.tensor([s._logsnr_offset for s in ss], device=d, dtype=dt))

def _ls_sigmoid(t, p):
    t_ = t[:, None]
    start = p['start'][None, :]
    end = p['end'][None, :]
    tau = p['tau'][None, :]
    sig = lambda x: torch.sigmoid(x / tau)
    e_t = torch.sigmoid(end / tau)
    s_t = torch.sigmoid(start / tau)
    num = -sig(t_ * (end - start) + start) + e_t
    den = e_t - s_t
    abar = (num / den).clamp(1e-10, 1 - 1e-10)
    return torch.log(abar / (1 - abar)) + p['off'][None, :]

def _dls_sigmoid(t, p):
    t_ = t[:, None]
    start = p['start'][None, :]
    end = p['end'][None, :]
    tau = p['tau'][None, :]
    u = t_ * (end - start) + start
    sig_u = torch.sigmoid(u / tau)
    sig_e = torch.sigmoid(end / tau)
    sig_s = torch.sigmoid(start / tau)
    num = -sig_u + sig_e
    den = sig_e - sig_s
    abar = (num / den).clamp(1e-10, 1 - 1e-10)
    dnum_dt = -sig_u * (1 - sig_u) * (end - start) / tau
    return dnum_dt / (den * abar * (1 - abar))

def _as_sigmoid(t, p):
    ls = _ls_sigmoid(t, p)
    return torch.sqrt(torch.sigmoid(ls)), torch.sqrt(torch.sigmoid(-ls))

def _das_sigmoid(t, p):
    ls = _ls_sigmoid(t, p)
    dls = _dls_sigmoid(t, p)
    a, s = torch.sqrt(torch.sigmoid(ls)), torch.sqrt(torch.sigmoid(-ls))
    return a * s ** 2 / 2.0 * dls, -s * a ** 2 / 2.0 * dls


def _params_nichol(ss, d, dt):
    return dict(s=torch.tensor([s.s for s in ss], device=d, dtype=dt),
                f0=torch.tensor([s._f0 for s in ss], device=d, dtype=dt))

def _ls_nichol(t, p):
    sv = p['s'][None, :]
    f0 = p['f0'][None, :]
    theta = ((t[:, None] + sv) / (1 + sv)) * (math.pi / 2)
    ft = torch.cos(theta) ** 2
    abar = (ft / f0).clamp(1e-10, 1 - 1e-10)
    return torch.log(abar / (1 - abar))

def _dls_nichol(t, p):
    sv = p['s'][None, :]
    f0 = p['f0'][None, :]
    theta = ((t[:, None] + sv) / (1 + sv)) * (math.pi / 2)
    ft = torch.cos(theta) ** 2
    abar = (ft / f0).clamp(1e-10, 1 - 1e-10)
    dft = -torch.sin(2 * theta) * (math.pi / (2 * (1 + sv)))
    return dft / (f0 * abar * (1 - abar))

def _as_nichol(t, p):
    ls = _ls_nichol(t, p)
    return torch.sqrt(torch.sigmoid(ls)), torch.sqrt(torch.sigmoid(-ls))

def _das_nichol(t, p):
    ls = _ls_nichol(t, p)
    dls = _dls_nichol(t, p)
    a, s = torch.sqrt(torch.sigmoid(ls)), torch.sqrt(torch.sigmoid(-ls))
    return a * s ** 2 / 2.0 * dls, -s * a ** 2 / 2.0 * dls


def _params_lddpm(ss, d, dt):
    return dict(b0=torch.tensor([s.beta_start for s in ss], device=d, dtype=dt),
                b1=torch.tensor([s.beta_end for s in ss], device=d, dtype=dt))

def _ls_lddpm(t, p):
    t_ = t[:, None]
    la = -0.5 * (p['b0'][None, :] * t_ + 0.5 * (p['b1'] - p['b0'])[None, :] * t_ ** 2)
    aq = torch.exp(2 * la)
    return torch.log(aq / (1 - aq).clamp(min=1e-10))

def _dls_lddpm(t, p):
    t_ = t[:, None]
    bt = p['b0'][None, :] + (p['b1'] - p['b0'])[None, :] * t_
    la = -0.5 * (p['b0'][None, :] * t_ + 0.5 * (p['b1'] - p['b0'])[None, :] * t_ ** 2)
    aq = torch.exp(2 * la)
    return -bt / (1 - aq).clamp(min=1e-10)

def _as_lddpm(t, p):
    ls = _ls_lddpm(t, p)
    return torch.sqrt(torch.sigmoid(ls)), torch.sqrt(torch.sigmoid(-ls))

def _das_lddpm(t, p):
    ls = _ls_lddpm(t, p)
    dls = _dls_lddpm(t, p)
    a, s = torch.sqrt(torch.sigmoid(ls)), torch.sqrt(torch.sigmoid(-ls))
    return a * s ** 2 / 2.0 * dls, -s * a ** 2 / 2.0 * dls


def _params_flow(ss, d, dt):
    return dict(n=len(ss))

def _ls_flow(t, p):
    t_ = t[:, None].expand(-1, p['n'])
    return torch.log((1 - t_) ** 2 / (t_ ** 2).clamp(min=1e-12))

def _dls_flow(t, p):
    t_ = t[:, None].expand(-1, p['n'])
    return -2.0 / (t_ * (1 - t_)).clamp(min=1e-12)

def _as_flow(t, p):
    t_ = t[:, None].expand(-1, p['n'])
    return 1 - t_, t_

def _das_flow(t, p):
    n = p['n']
    return (torch.full((t.shape[0], n), -1., device=t.device, dtype=t.dtype),
            torch.full((t.shape[0], n), 1., device=t.device, dtype=t.dtype))


def _params_trig(ss, d, dt):
    return dict(n=len(ss))

def _ls_trig(t, p):
    t_ = t[:, None].expand(-1, p['n'])
    u = t_ * math.pi / 2
    return torch.log(torch.cos(u) ** 2 / (torch.sin(u) ** 2).clamp(min=1e-12))

def _dls_trig(t, p):
    t_ = t[:, None].expand(-1, p['n'])
    u = t_ * math.pi / 2
    return -math.pi / (torch.sin(u) * torch.cos(u)).clamp(min=1e-12)

def _as_trig(t, p):
    t_ = t[:, None].expand(-1, p['n'])
    return torch.cos(t_ * math.pi / 2), torch.sin(t_ * math.pi / 2)

def _das_trig(t, p):
    t_ = t[:, None].expand(-1, p['n'])
    return (-math.pi / 2 * torch.sin(t_ * math.pi / 2),
            math.pi / 2 * torch.cos(t_ * math.pi / 2))


def _params_edm(ss, d, dt):
    return dict(smax=torch.tensor([s.sigma_max for s in ss], device=d, dtype=dt))

def _ls_edm(t, p):
    t_ = t[:, None]
    s2 = (t_ * p['smax'][None, :]) ** 2
    return torch.log(1.0 / s2.clamp(min=1e-12))

def _dls_edm(t, p):
    t_ = t[:, None]
    return (-2.0 / t_.clamp(min=1e-12)).expand(-1, p['smax'].shape[0])

def _as_edm(t, p):
    t_ = t[:, None]
    sm = p['smax'][None, :]
    return torch.ones(t_.shape[0], sm.shape[1], device=t.device, dtype=t.dtype), t_ * sm

def _das_edm(t, p):
    n = p['smax'].shape[0]
    return (torch.zeros(t.shape[0], n, device=t.device, dtype=t.dtype),
            p['smax'][None, :].expand(t.shape[0], -1))


class VectorScheduler(Scheduler):
    """Per-channel noise schedule (向量化版)。"""
    def __init__(self, schedulers, device='cpu', dtype=torch.float32, target_type='v'):
        super().__init__(device=device, dtype=dtype, target_type=target_type)
        self.C = len(schedulers)
        self.schedulers = schedulers
        type_map = defaultdict(list)
        for i, s in enumerate(schedulers):
            type_map[type(s)].append((i, s))
        self._groups = []
        self._fallback = []
        for stype, pairs in type_map.items():
            idxs = [p[0] for p in pairs]
            ss = [p[1] for p in pairs]
            if stype in _VS_REG:
                pf, lf, dlf, af, daf = _VS_REG[stype]
                pm = pf(ss, self.device, dtype)
                pm = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v)
                      for k, v in pm.items()}
                self._groups.append((idxs, pm, lf, dlf, af, daf))
            else:
                for i, s in zip(idxs, ss):
                    s.device, s.dtype, s.target_type = self.device, self.dtype, target_type
                    self._fallback.append((i, s))
        if self._fallback:
            types = {type(s).__name__ for _, s in self._fallback}
            logger.info(f"[VectorScheduler] fallback to loop for: {types}")

    def _t(self, t):
        t = self._ensure_tensor(t)
        return t.view(-1) if t.dim() > 0 else t.unsqueeze(0)

    def _assemble(self, ch):
        return torch.stack([ch[i] for i in range(self.C)], dim=1).unsqueeze(-1).unsqueeze(-1)

    def logsnr(self, t):
        t = self._t(t)
        ch = {}
        for idxs, pm, lf, _, _, _ in self._groups:
            ls = lf(t, pm)
            for li, gi in enumerate(idxs):
                ch[gi] = ls[:, li]
        for gi, s in self._fallback:
            ch[gi] = s.logsnr(t).view(-1)
        return self._assemble(ch)

    def dlogsnr(self, t):
        t = self._t(t)
        ch = {}
        for idxs, pm, _, dlf, _, _ in self._groups:
            dls = dlf(t, pm)
            for li, gi in enumerate(idxs):
                ch[gi] = dls[:, li]
        for gi, s in self._fallback:
            ch[gi] = s.dlogsnr(t).view(-1)
        return self._assemble(ch)

    def alpha(self, t):
        t = self._t(t)
        ch = {}
        for idxs, pm, _, _, af, _ in self._groups:
            a, _ = af(t, pm)
            for li, gi in enumerate(idxs):
                ch[gi] = a[:, li]
        for gi, s in self._fallback:
            ch[gi] = s.alpha(t).view(-1)
        return self._assemble(ch)

    def sigma(self, t):
        t = self._t(t)
        ch = {}
        for idxs, pm, _, _, af, _ in self._groups:
            _, s = af(t, pm)
            for li, gi in enumerate(idxs):
                ch[gi] = s[:, li]
        for gi, s in self._fallback:
            ch[gi] = s.sigma(t).view(-1)
        return self._assemble(ch)

    def dalpha(self, t):
        t = self._t(t)
        ch = {}
        for idxs, pm, _, _, _, daf in self._groups:
            da, _ = daf(t, pm)
            for li, gi in enumerate(idxs):
                ch[gi] = da[:, li]
        for gi, s in self._fallback:
            ch[gi] = s.dalpha(t).view(-1)
        return self._assemble(ch)

    def dsigma(self, t):
        t = self._t(t)
        ch = {}
        for idxs, pm, _, _, _, daf in self._groups:
            _, ds = daf(t, pm)
            for li, gi in enumerate(idxs):
                ch[gi] = ds[:, li]
        for gi, s in self._fallback:
            ch[gi] = s.dsigma(t).view(-1)
        return self._assemble(ch)


# -------------------------------------------------------------
# VP schedules
# -------------------------------------------------------------

class CosineScheduler(Scheduler):
    def __init__(self, device='cpu', dtype=torch.float32, target_type='v',
                 cosine_range=10.0, input_scale=1.0):
        super().__init__(device=device, dtype=dtype, target_type=target_type)
        if input_scale <= 0:
            raise ValueError(f"input_scale must be > 0, got {input_scale}")
        self.cosine_range = cosine_range
        self.input_scale = input_scale
        self._logsnr_offset = 2.0 * math.log(input_scale)
        self._b = math.atan(math.exp(-cosine_range))
        self._a = math.atan(math.exp(cosine_range)) - self._b

    def logsnr(self, t):
        t = self._ensure_tensor(t)
        return (-2.0 * torch.log(torch.tan(self._a * t + self._b).clamp(min=1e-12))
                + self._logsnr_offset)

    def dlogsnr(self, t):
        t = self._ensure_tensor(t)
        u = self._a * t + self._b
        return -2.0 * self._a / (torch.sin(u) * torch.cos(u)).clamp(min=1e-12)


class CosineVDMScheduler(Scheduler):
    def __init__(self, device='cpu', dtype=torch.float32, target_type='v', cosine_range=10.0):
        super().__init__(device=device, dtype=dtype, target_type=target_type)
        self.cosine_range = cosine_range
        self._b = math.atan(math.exp(-cosine_range))
        self._a = math.atan(math.exp(cosine_range)) - self._b

    def logsnr(self, t):
        t = self._ensure_tensor(t)
        return -2 * torch.log(torch.tan(self._a * t + self._b).clamp(min=1e-12))

    def dlogsnr(self, t):
        t = self._ensure_tensor(t)
        u = self._a * t + self._b
        return -2.0 * self._a / (torch.sin(u) * torch.cos(u)).clamp(min=1e-12)


class CosineNicholScheduler(Scheduler):
    def __init__(self, device='cpu', dtype=torch.float32, target_type='v', s=0.008):
        super().__init__(device=device, dtype=dtype, target_type=target_type)
        self.s = s
        self._f0 = math.cos((s / (1 + s)) * math.pi / 2) ** 2

    def logsnr(self, t):
        t = self._ensure_tensor(t)
        ft = torch.cos(((t + self.s) / (1 + self.s)) * math.pi / 2) ** 2
        abar = (ft / self._f0).clamp(1e-10, 1 - 1e-10)
        return torch.log(abar / (1 - abar))

    def dlogsnr(self, t):
        t = self._ensure_tensor(t)
        theta = ((t + self.s) / (1 + self.s)) * math.pi / 2
        ft = torch.cos(theta) ** 2
        abar = (ft / self._f0).clamp(1e-10, 1 - 1e-10)
        dft = -torch.sin(2 * theta) * (math.pi / (2 * (1 + self.s)))
        return dft / (self._f0 * abar * (1 - abar))


class LinearDDPMScheduler(Scheduler):
    def __init__(self, device='cpu', dtype=torch.float32, target_type='v', beta_start=0.1, beta_end=20.0):
        super().__init__(device=device, dtype=dtype, target_type=target_type)
        self.beta_start = beta_start
        self.beta_end = beta_end

    def logsnr(self, t):
        t = self._ensure_tensor(t)
        log_alpha = -0.5 * (self.beta_start * t + 0.5 * (self.beta_end - self.beta_start) * t ** 2)
        alpha_sq = torch.exp(2 * log_alpha)
        return torch.log(alpha_sq / (1 - alpha_sq).clamp(min=1e-10))

    def dlogsnr(self, t):
        t = self._ensure_tensor(t)
        beta_t = self.beta_start + (self.beta_end - self.beta_start) * t
        log_alpha = -0.5 * (self.beta_start * t + 0.5 * (self.beta_end - self.beta_start) * t ** 2)
        alpha_sq = torch.exp(2 * log_alpha)
        return -beta_t / (1 - alpha_sq).clamp(min=1e-10)


class SigmoidScheduler(Scheduler):
    def __init__(self, device='cpu', dtype=torch.float32, target_type='v',
                 start=-3.0, end=3.0, tau=1.0, input_scale=1.0):
        super().__init__(device=device, dtype=dtype, target_type=target_type)
        if input_scale <= 0:
            raise ValueError(f"input_scale must be > 0, got {input_scale}")
        self.start, self.end, self.tau = start, end, tau
        self.input_scale = input_scale
        self._logsnr_offset = 2.0 * math.log(input_scale)

    def logsnr(self, t):
        t = self._ensure_tensor(t)
        sig = lambda x: torch.sigmoid(x / self.tau)
        s, e = self.start, self.end
        e_t = torch.tensor(e, dtype=t.dtype, device=t.device)
        s_t = torch.tensor(s, dtype=t.dtype, device=t.device)
        num = -sig(t * (e - s) + s) + sig(e_t)
        den = sig(e_t) - sig(s_t)
        abar = (num / den).clamp(1e-10, 1 - 1e-10)
        return torch.log(abar / (1 - abar)) + self._logsnr_offset

    def dlogsnr(self, t):
        t = self._ensure_tensor(t)
        u = t * (self.end - self.start) + self.start
        sig_u = torch.sigmoid(u / self.tau)
        sig_e = torch.sigmoid(torch.tensor(self.end, dtype=t.dtype, device=t.device) / self.tau)
        sig_s = torch.sigmoid(torch.tensor(self.start, dtype=t.dtype, device=t.device) / self.tau)
        num = -sig_u + sig_e
        den = sig_e - sig_s
        abar = (num / den).clamp(1e-10, 1 - 1e-10)
        dnum_dt = -sig_u * (1 - sig_u) * (self.end - self.start) / self.tau
        return dnum_dt / (den * abar * (1 - abar))


class LogisticScheduler(Scheduler):
    def __init__(self, device='cpu', dtype=torch.float32, target_type='v', k=10.0, t0=0.5):
        super().__init__(device=device, dtype=dtype, target_type=target_type)
        self.k, self.t0 = k, t0

    def logsnr(self, t):
        t = self._ensure_tensor(t)
        abar = torch.sigmoid(-self.k * (t - self.t0))
        abar = abar.clamp(1e-10, 1 - 1e-10)
        return torch.log(abar / (1 - abar))


# -------------------------------------------------------------
# General schedules
# -------------------------------------------------------------

class LinearFlowScheduler(Scheduler):
    def __init__(self, device='cpu', dtype=torch.float32, target_type='v'):
        super().__init__(device=device, dtype=dtype, target_type=target_type)

    def alpha(self, t):
        t = self._ensure_tensor(t)
        return 1 - t

    def sigma(self, t):
        t = self._ensure_tensor(t)
        return t

    def dalpha(self, t):
        t = self._ensure_tensor(t)
        return torch.full_like(t, -1.0)

    def dsigma(self, t):
        t = self._ensure_tensor(t)
        return torch.full_like(t, 1.0)


class TrigFlowScheduler(Scheduler):
    def __init__(self, device='cpu', dtype=torch.float32, target_type='v'):
        super().__init__(device=device, dtype=dtype, target_type=target_type)

    def alpha(self, t):
        t = self._ensure_tensor(t)
        return torch.cos(t * math.pi / 2)

    def sigma(self, t):
        t = self._ensure_tensor(t)
        return torch.sin(t * math.pi / 2)

    def dalpha(self, t):
        t = self._ensure_tensor(t)
        return -math.pi / 2.0 * torch.sin(t * math.pi / 2)

    def dsigma(self, t):
        t = self._ensure_tensor(t)
        return math.pi / 2.0 * torch.cos(t * math.pi / 2)


class EDMScheduler(Scheduler):
    def __init__(self, device='cpu', dtype=torch.float32, target_type='v', sigma_max=80.0):
        super().__init__(device=device, dtype=dtype, target_type=target_type)
        self.sigma_max = sigma_max

    def alpha(self, t):
        t = self._ensure_tensor(t)
        return torch.ones_like(t)

    def sigma(self, t):
        t = self._ensure_tensor(t)
        return t * self.sigma_max

    def dalpha(self, t):
        t = self._ensure_tensor(t)
        return torch.zeros_like(t)

    def dsigma(self, t):
        t = self._ensure_tensor(t)
        return torch.full_like(t, self.sigma_max)


class CustomScheduler(Scheduler):
    def __init__(self, device='cpu', dtype=torch.float32, target_type='v',
                 alpha_fn=None, sigma_fn=None, beta_fn=None, logsnr_fn=None):
        super().__init__(device=device, dtype=dtype, target_type=target_type)
        self._alpha_fn = alpha_fn
        self._sigma_fn = sigma_fn
        self._beta_fn = beta_fn
        self._logsnr_fn = logsnr_fn

    def alpha(self, t):
        if self._alpha_fn is not None:
            return self._alpha_fn(self._ensure_tensor(t))
        return super().alpha(t)

    def sigma(self, t):
        if self._sigma_fn is not None:
            return self._sigma_fn(self._ensure_tensor(t))
        return super().sigma(t)

    def beta(self, t):
        if self._beta_fn is not None:
            return self._beta_fn(self._ensure_tensor(t))
        return super().beta(t)

    def logsnr(self, t):
        if self._logsnr_fn is not None:
            return self._logsnr_fn(self._ensure_tensor(t))
        return super().logsnr(t)


_VS_REG = {
    CosineScheduler:       (_params_cosine, _ls_cosine, _dls_cosine, _as_cosine, _das_cosine),
    CosineVDMScheduler:    (_params_cosine, _ls_cosine, _dls_cosine, _as_cosine, _das_cosine),
    CosineNicholScheduler: (_params_nichol, _ls_nichol, _dls_nichol, _as_nichol, _das_nichol),
    LinearDDPMScheduler:   (_params_lddpm,  _ls_lddpm,  _dls_lddpm,  _as_lddpm,  _das_lddpm),
    LinearFlowScheduler:   (_params_flow,   _ls_flow,   _dls_flow,   _as_flow,   _das_flow),
    TrigFlowScheduler:     (_params_trig,   _ls_trig,   _dls_trig,   _as_trig,   _das_trig),
    EDMScheduler:          (_params_edm,    _ls_edm,    _dls_edm,    _as_edm,    _das_edm),
    SigmoidScheduler:      (_params_sigmoid, _ls_sigmoid, _dls_sigmoid, _as_sigmoid, _das_sigmoid),
}


# =========================================================================
# 新架构: TimestepSchedule / Prediction / Guidance / Solver / Sampler
# =========================================================================

class TimestepSchedule:
    """生成从 t_start → t_end 的标量时间步序列."""
    def make(self, sde, t_start=1.0, t_end=None, n_steps=None, dt=None) -> List[torch.Tensor]:
        raise NotImplementedError


class UniformTSchedule(TimestepSchedule):
    """t 空间均匀步进 (与原行为一致的对照)."""
    def __init__(self, dt=1e-2):
        self.dt = dt

    def make(self, sde, t_start=1.0, t_end=None, n_steps=None, dt=None):
        dt = dt if dt is not None else self.dt
        t_end = t_end if t_end is not None else sde.t_bound.item()
        ts = []
        t = float(t_start)
        while t > t_end + 1e-9:
            ts.append(t)
            t -= dt
        if not ts or ts[-1] > t_end + 1e-9:
            ts.append(float(t_end))
        return [sde.tots(ti) for ti in ts]


class LogSNRSchedule(TimestepSchedule):
    """λ 空间均匀步进 (σ 几何递减). 等价于 uniform Δλ."""
    def __init__(self, n_steps=50, n_iter=60):
        self.n_steps = n_steps
        self.n_iter = n_iter

    def _invert_logsnr(self, sde, target, t_min=0.0, t_max=1.0):
        lo, hi = t_min, t_max
        for _ in range(self.n_iter):
            mid = (lo + hi) / 2.0
            lam = sde.lamda(sde.tots(mid))
            # scalar reference: mean over all dims
            lam_val = lam.mean().item()
            if lam_val > target:
                lo = mid
            else:
                hi = mid
        return sde.tots((lo + hi) / 2.0)

    def make(self, sde, t_start=1.0, t_end=None, n_steps=None, dt=None):
        n_steps = n_steps if n_steps is not None else self.n_steps
        t_end = t_end if t_end is not None else sde.t_bound.item()
        lam_start = sde.lamda(sde.tots(t_start)).mean().item()
        lam_end = sde.lamda(sde.tots(t_end)).mean().item()
        lams = np.linspace(lam_start, lam_end, n_steps + 1)
        return [self._invert_logsnr(sde, l) for l in lams]


class UniformNStepSchedule(TimestepSchedule):
    """Uniform ``t`` spacing with an exact, caller-specified step count."""

    def __init__(self, n_steps=100):
        self.n_steps = n_steps

    def make(self, sde, t_start=1.0, t_end=None, n_steps=None, dt=None):
        del dt
        n_steps = int(n_steps if n_steps is not None else self.n_steps)
        n_steps = max(1, n_steps)
        t_end = t_end if t_end is not None else sde.t_bound.item()
        values = np.linspace(float(t_start), float(t_end), n_steps + 1)
        return [sde.tots(float(value)) for value in values]


class HybridTLogSNRSchedule(TimestepSchedule):
    """Uniform high-noise ``t`` steps followed by low-noise log-SNR steps."""

    def __init__(self, t_switch=0.8, n1=200, n2=100):
        self.t_switch = float(t_switch)
        self.n1 = max(0, int(n1))
        self.n2 = max(0, int(n2))

    def make(self, sde, t_start=1.0, t_end=None, n_steps=None, dt=None):
        del n_steps, dt
        t_start = float(t_start)
        t_end = float(t_end if t_end is not None else sde.t_bound.item())
        t_switch = min(max(self.t_switch, t_end), t_start)

        high = []
        if self.n1 > 0 and t_start > t_switch:
            high = UniformNStepSchedule(self.n1).make(
                sde, t_start=t_start, t_end=t_switch, n_steps=self.n1
            )

        low = []
        if self.n2 > 0 and t_switch > t_end:
            low = LogSNRSchedule(self.n2).make(
                sde, t_start=t_switch, t_end=t_end, n_steps=self.n2
            )

        if high and low:
            return high + low[1:]
        if high:
            if float(high[-1].mean()) > t_end + 1e-9:
                high.append(sde.tots(t_end))
            return high
        if low:
            if t_start > t_switch:
                return [sde.tots(t_start)] + low
            return low
        return [sde.tots(t_start), sde.tots(t_end)]


class KarrasSchedule(TimestepSchedule):
    """Karras ρ-schedule (ρ=7), 低 σ 端更密."""
    def __init__(self, n_steps=50, rho=7.0, sigma_min=1e-3, n_iter=60):
        self.n_steps = n_steps
        self.rho = rho
        self.sigma_min = sigma_min
        self.n_iter = n_iter

    def _invert_sigma(self, sde, target_sigma, t_min=0.0, t_max=1.0):
        lo, hi = t_min, t_max
        for _ in range(self.n_iter):
            mid = (lo + hi) / 2.0
            sig = sde.sigma(sde.tots(mid)).mean().item()
            if sig > target_sigma:
                hi = mid
            else:
                lo = mid
        return sde.tots((lo + hi) / 2.0)

    def make(self, sde, t_start=1.0, t_end=None, n_steps=None, dt=None):
        n_steps = n_steps if n_steps is not None else self.n_steps
        t_end = t_end if t_end is not None else sde.t_bound.item()
        sigma_start = sde.sigma(sde.tots(t_start)).mean().item()
        sigma_end = max(sde.sigma(sde.tots(t_end)).mean().item(), self.sigma_min)
        ramp = torch.linspace(0, 1, n_steps + 1)
        min_inv_rho = sigma_end ** (1.0 / self.rho)
        max_inv_rho = sigma_start ** (1.0 / self.rho)
        sigmas = (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** self.rho
        return [self._invert_sigma(sde, float(s)) for s in sigmas]


class Prediction:
    """封装一次 model forward 的结果，支持在 autograd 图内懒转换.

    在 enable_grad 环境下构造时，x0()/score() 等结果保留 grad_fn,
    可被 Guidance 用于反向传播.
    """
    def __init__(self, raw_output: torch.Tensor, sde, x_t: torch.Tensor, t: torch.Tensor):
        self.raw = raw_output
        self.sde = sde
        self.x_t = x_t
        self.t = t
        self._cache: dict = {}

    def get(self, target_type: str) -> torch.Tensor:
        if target_type not in self._cache:
            # Guidance may replace one canonical representation. Convert
            # lazily from that replacement so each solver pays for only the
            # representation it actually consumes.
            source_type = next(
                (name for name in ('x0', 'score', 'noise', 'v', 'ortho')
                 if name in self._cache),
                None,
            )
            if source_type is None:
                self._cache[target_type] = self.sde.converter(
                    self.raw, self.t, self.x_t, target_type=target_type
                )
            else:
                self._cache[target_type] = self.sde.converter(
                    self._cache[source_type], self.t, self.x_t,
                    pred_type=source_type, target_type=target_type,
                )
        return self._cache[target_type]

    def override(self, value: torch.Tensor, prediction_type: str) -> None:
        """Replace one prediction representation and invalidate stale caches."""
        self._cache.clear()
        self._cache[prediction_type] = value

    def override_x0(self, x0: torch.Tensor) -> None:
        self.override(x0, 'x0')

    def x0(self) -> torch.Tensor:
        return self.get('x0')

    def eps(self) -> torch.Tensor:
        return self.get('noise')

    def score(self) -> torch.Tensor:
        return self.get('score')

    def v(self) -> torch.Tensor:
        return self.get('v')

    def ortho(self) -> torch.Tensor:
        return self.get('ortho')


class Guided:
    """Independent prediction replacement and post-solver correction."""
    __slots__ = ('pred_delta', 'sample_delta', 'x0_override')
    def __init__(self, pred_delta=None, sample_delta=None, x0_override=None):
        self.pred_delta = pred_delta   # 加到 solver 用的 prediction 上 (score空间等)
        self.sample_delta = sample_delta  # 加到 solver step 后的 sample 上 (DPS式)
        self.x0_override = x0_override  # mean guidance 直接替换 clean estimate


class Guidance:
    """引导基类. 在每一步 enable_grad 环境下被调用."""
    def apply(self, prediction: Prediction, sample: torch.Tensor,
              t: torch.Tensor, sde) -> Guided:
        return Guided()


class NoGuidance(Guidance):
    pass


class DPSGuidance(Guidance):
    """标准 DPS: sample_delta = -guidance * ∇_x ||y - x0||²."""
    def __init__(self, y, y_mask, guidance=0.5, smooth=False, dps_grad_mode='l2sq', gamma=None):
        self.y = y
        self.y_mask = y_mask
        self.guidance = guidance
        self.smooth = smooth
        self.dps_grad_mode = dps_grad_mode
        self.gamma = gamma

    def apply(self, prediction, sample, t, sde):
        y_mask = self.y_mask
        if self.smooth:
            y_mask = sde.smooth_mask_inward(y_mask)
        x0 = prediction.x0()
        diff = (x0 - self.y) * y_mask
        if self.dps_grad_mode == 'l2sq':
            if self.gamma is not None:
                loss = (self.gamma * diff.float() * diff.float()).sum(dtype=torch.float32)
            else:
                loss = (diff.float() * diff.float()).sum(dtype=torch.float32)
            loss = _reduce_dps_loss(loss, y_mask, sde)
        else:
            loss = torch.linalg.norm(diff.float())
        grad = torch.autograd.grad(loss, sample)[0]
        return Guided(sample_delta=-self.guidance * grad.detach())


@torch.no_grad()
def _matrix_free_gmres(operator, rhs, maxiter=1, eps=1e-7):
    """Solve ``operator(x) = rhs`` with a tiny matrix-free GMRES basis.

    MMPS only needs one to three iterations.  Keeping the implementation here
    avoids materializing the observation covariance and avoids a SciPy CPU
    round-trip.  All Krylov arithmetic is performed in float32.
    """
    maxiter = max(1, int(maxiter))
    rhs = rhs.float()
    beta = torch.linalg.vector_norm(rhs)
    if not torch.isfinite(beta) or beta <= eps:
        return torch.zeros_like(rhs)

    basis = [rhs / beta]
    hessenberg = torch.zeros(
        (maxiter + 1, maxiter), device=rhs.device, dtype=torch.float32
    )
    used = 0
    for j in range(maxiter):
        vector = operator(basis[j]).float()
        if not torch.isfinite(vector).all():
            raise FloatingPointError("MMPS covariance operator returned NaN/Inf")
        for i in range(j + 1):
            coefficient = torch.sum(vector * basis[i])
            hessenberg[i, j] = coefficient
            vector = vector - coefficient * basis[i]
        next_norm = torch.linalg.vector_norm(vector)
        hessenberg[j + 1, j] = next_norm
        used = j + 1
        if j + 1 < maxiter:
            if next_norm <= eps:
                break
            basis.append(vector / next_norm)

    h = hessenberg[:used + 1, :used]
    target = torch.zeros(used + 1, device=rhs.device, dtype=torch.float32)
    target[0] = beta
    coefficients = torch.linalg.lstsq(h, target.unsqueeze(-1)).solution.squeeze(-1)
    return sum(coefficients[i] * basis[i] for i in range(used))


class MMPSGuidance(Guidance):
    """Moment-matching posterior guidance for a sparse grid-selection operator.

    This is the VP-SDE form of Rozet et al. (2024).  For
    ``x_t = alpha_t x_0 + sigma_t eps``, Tweedie's conditional covariance is
    applied implicitly as ``(sigma_t**2 / alpha_t) * J_denoiser``.  The
    observation-space system is solved by a few GMRES iterations; no Jacobian
    or covariance matrix is materialized.
    """
    def __init__(self, y, y_mask, obs_noise_std=1e-3, maxiter=1,
                 guidance=1.0, damping=1e-6, smooth=False):
        self.y = y
        self.y_mask = y_mask
        self.obs_noise_std = float(obs_noise_std)
        self.maxiter = max(1, int(maxiter))
        self.guidance = float(guidance)
        self.damping = float(damping)
        self.smooth = bool(smooth)
        self._step = 0

    def apply(self, prediction, sample, t, sde):
        x0 = prediction.x0().float()
        y = self.y.to(device=x0.device, dtype=torch.float32)
        mask = self.y_mask.to(device=x0.device)
        if self.smooth:
            mask = sde.smooth_mask_inward(mask)
        observed = (mask > 0) & torch.isfinite(y)
        if not observed.any():
            raise ValueError("MMPS received an empty finite observation mask")

        # A is a gather and A^T is a scatter for sparse atmospheric columns.
        def forward_operator(state):
            return state[observed]

        def transpose_operator(values):
            state = torch.zeros_like(x0)
            state[observed] = values.to(state)
            return state

        alpha = sde.alpha(t).to(device=x0.device, dtype=torch.float32)
        sigma = sde.sigma(t).to(device=x0.device, dtype=torch.float32)
        while alpha.ndim < x0.ndim:
            alpha = alpha.unsqueeze(-1)
            sigma = sigma.unsqueeze(-1)
        covariance_scale = sigma.square() / alpha.clamp_min(1e-8)
        observation_variance = max(
            self.obs_noise_std ** 2, self.damping, 1e-12
        )

        def denoiser_vjp(state_vector):
            return torch.autograd.grad(
                x0, sample, grad_outputs=state_vector.to(x0),
                retain_graph=True, create_graph=False,
            )[0].float()

        def observation_covariance(values):
            state_vector = transpose_operator(values)
            conditional_covariance = covariance_scale * denoiser_vjp(state_vector)
            return observation_variance * values + forward_operator(
                conditional_covariance
            )

        residual = forward_operator(y - x0)
        solution = _matrix_free_gmres(
            observation_covariance, residual, maxiter=self.maxiter
        )
        correction = covariance_scale * denoiser_vjp(
            transpose_operator(solution)
        )
        corrected_x0 = x0 + self.guidance * correction
        corrected_score = sde.converter(
            corrected_x0.to(sample.dtype), t, sample,
            pred_type='x0', target_type='score',
        )

        self._step += 1
        interval = int(getattr(sde, 'mmps_monitor_interval', 20))
        if self._step == 1 or (
            getattr(sde, 'mmps_monitor', False) and self._step % interval == 0
        ):
            linear_residual = observation_covariance(solution) - residual
            logger.info(
                '[MMPS] step=%04d nobs=%d maxiter=%d obs_std=%.4g '
                'innovation_rms=%.6e solve_relative_residual=%.6e',
                self._step, int(observed.sum()), self.maxiter,
                self.obs_noise_std,
                float(torch.sqrt(torch.mean(residual.square())).detach().cpu()),
                float(
                    torch.linalg.vector_norm(linear_residual)
                    / torch.linalg.vector_norm(residual).clamp_min(1e-12)
                ),
            )
        return Guided(
            pred_delta=(corrected_score - prediction.score()).detach()
        )


class DDNMGuidance(Guidance):
    """Gradient-free DDNM-style data consistency for grid-space masks.

    The clean estimate is projected onto the observed values and then converted
    back to the sampler's prediction space. No denoiser-input VJP is computed.
    This is an analytic consistency update, not an exact posterior score for a
    general nonlinear observation operator.
    """
    def __init__(self, y, y_mask, guidance=1.0):
        self.y = y
        self.y_mask = y_mask
        self.guidance = float(guidance)

    def apply(self, prediction, sample, t, sde):
        mask = self.y_mask.to(dtype=sample.dtype, device=sample.device)
        x0 = prediction.x0()
        projected_x0 = (1.0 - mask) * x0 + mask * self.y.to(x0)
        target_score = sde.converter(
            projected_x0, t, sample, pred_type='x0', target_type='score'
        )
        prior_score = prediction.score()
        pred_delta = self.guidance * (target_score - prior_score)
        return Guided(pred_delta=pred_delta.detach())


class DDNMPlusGuidance(Guidance):
    """Noise-aware DDNM+ approximation for a diagonal/grid mask.

    The observed clean state is fused with the denoiser estimate using the
    diffusion-time uncertainty ``sigma(t)^2`` and observation variance
    ``obs_noise_std^2``. This is the diagonal Gaussian approximation used by
    the noisy DDNM-style update; it is not a general nonlinear posterior.
    """
    def __init__(self, y, y_mask, obs_noise_std=0.0, guidance=1.0):
        self.y = y
        self.y_mask = y_mask
        self.obs_noise_std = float(obs_noise_std)
        self.guidance = float(guidance)

    def apply(self, prediction, sample, t, sde):
        mask = self.y_mask.to(dtype=sample.dtype, device=sample.device)
        x0 = prediction.x0()
        y = self.y.to(dtype=x0.dtype, device=x0.device)
        sigma2 = sde.sigma(t).pow(2).reshape((-1,) + (1,) * (x0.ndim - 1))
        obs_var = max(self.obs_noise_std ** 2, 1e-12)
        # Gaussian precision fusion on observed coordinates.
        fused = (obs_var * x0 + sigma2 * y) / (obs_var + sigma2)
        projected_x0 = (1.0 - mask) * x0 + mask * fused
        target_score = sde.converter(
            projected_x0, t, sample, pred_type='x0', target_type='score'
        )
        return Guided(pred_delta=(self.guidance *
                                  (target_score - prediction.score())).detach())


class DDRMMaskGuidance(DDNMPlusGuidance):
    """DDRM's diagonal/SVD special case for a same-grid binary mask.

    For a selection mask, the SVD has singular values 1 on observed entries
    and 0 elsewhere, so the diagonal Gaussian conditioning reduces to the
    same per-coordinate update implemented by :class:`DDNMPlusGuidance`.
    """
    pass


class NRLGGuidance(Guidance):
    """No-Jacobian likelihood guidance approximation for a grid mask.

    This uses the residual in observation space and the diffusion-time
    diagonal uncertainty to build a score correction, while explicitly
    avoiding the denoiser-input Jacobian. It is a research approximation,
    not an exact posterior identity.
    """
    def __init__(self, y, y_mask, obs_noise_std=0.0, guidance=1.0):
        self.y = y
        self.y_mask = y_mask
        self.obs_noise_std = float(obs_noise_std)
        self.guidance = float(guidance)

    def apply(self, prediction, sample, t, sde):
        mask = self.y_mask.to(dtype=sample.dtype, device=sample.device)
        residual = (self.y.to(sample) - prediction.x0()) * mask
        sigma2 = sde.sigma(t).pow(2).reshape((-1,) + (1,) * (sample.ndim - 1))
        denom = sigma2 + max(self.obs_noise_std ** 2, 1e-12)
        # Straight-through/no-Jacobian approximation: residual is mapped
        # directly into score space rather than backpropagated through x0.
        pred_delta = self.guidance * residual / denom
        return Guided(pred_delta=pred_delta.detach())


class DPS_SAIP_Guidance(Guidance):
    """DPS + SAIP: 在 score 空间做 SAIP 修正, 再叠加 DPS sample_delta.

    SAIP 修正作用于 prediction (score空间), DPS 梯度作用于 sample.
    """
    def __init__(self, y, y_mask, guidance=0.5, smooth=False, dps_grad_mode='l2sq'):
        self.y = y
        self.y_mask = y_mask
        self.guidance = guidance
        self.smooth = smooth
        self.dps_grad_mode = dps_grad_mode

    def apply(self, prediction, sample, t, sde):
        y_mask = self.y_mask
        if self.smooth:
            y_mask = sde.smooth_mask_inward(y_mask)

        # 1. DPS gradient (sample-space)
        x0 = prediction.x0()
        diff = (x0 - self.y) * y_mask
        if self.dps_grad_mode == 'l2sq':
            loss = (diff.float() * diff.float()).sum(dtype=torch.float32)
        else:
            loss = torch.linalg.norm(diff.float())
        grad = torch.autograd.grad(loss, sample)[0]
        sample_delta = -self.guidance * grad.detach()

        # 2. SAIP correction (prediction-space score)
        with torch.no_grad():
            prior_score = prediction.score()
            posterior_score = prior_score - self.guidance * grad.detach()
            # s = <posterior, prior> / ||prior||^2
            B = prior_score.shape[0]
            prior_flat = prior_score.reshape(B, -1).float()
            post_flat = posterior_score.reshape(B, -1).float()
            dot = (post_flat * prior_flat).sum(dim=1)
            norm_sq = (prior_flat * prior_flat).sum(dim=1)
            s = (dot / norm_sq.clamp_min(1e-12)).view(B, 1, 1, 1).to(prior_score.dtype)
            correction = (s - 1) * (1 - self.guidance) * prior_score
            pred_delta = correction
        return Guided(pred_delta=pred_delta, sample_delta=sample_delta)


class MultiDPSGuidance(Guidance):
    """多条件 DPS: 多个 (y, mask, guidance, gamma?, weight?) 加权求和."""
    def __init__(self, conditions, smooth=False, dps_grad_mode='l2sq'):
        """conditions: list of (y, y_mask, guidance[, gamma[, weight]])"""
        self.conditions = conditions
        self.smooth = smooth
        self.dps_grad_mode = dps_grad_mode

    def apply(self, prediction, sample, t, sde):
        x0 = prediction.x0()
        total_loss = 0.0
        obs_ref = None
        bg_ref = None
        named_losses = {}
        guidance_by_name = {}
        loss_terms = []
        for i, cond in enumerate(self.conditions):
            y, y_mask, guidance = cond[:3]
            gamma = cond[3] if len(cond) > 3 else None
            weight = cond[4] if len(cond) > 4 else None
            name = cond[5] if len(cond) > 5 else f"cond{i}"
            m = sde.smooth_mask_inward(y_mask) if self.smooth else y_mask
            if name == "obs":
                obs_ref = (y.float(), m.float())
            elif name == "background":
                bg_ref = (y.float(), m.float())
            diff = (x0 - y) * m
            if self.dps_grad_mode == 'l2sq':
                sq = diff.float() * diff.float()
                if weight is not None:
                    sq = weight.float() * sq
                if gamma is not None:
                    raw_loss = (gamma * sq).sum(dtype=torch.float32)
                else:
                    raw_loss = sq.sum(dtype=torch.float32)
                loss = _reduce_dps_loss(raw_loss, m, sde)
                _log_dps_loss(sde, name, raw_loss, loss, guidance, m)
            else:
                loss = torch.linalg.norm(diff.float())
            named_losses[name] = loss
            guidance_by_name[name] = guidance
            loss_terms.append((name, guidance, loss))
        guidance_scale_by_name = _dps_bg_ratio_cap_scale(sde, guidance_by_name, named_losses)
        for name, guidance, loss in loss_terms:
            total_loss = total_loss + guidance * guidance_scale_by_name.get(name, 1.0) * loss
        _log_obs_location_rmse(sde, x0.float(), obs_ref, bg_ref)
        _log_score_conflict(sde, named_losses, sample)
        grad = torch.autograd.grad(total_loss, sample)[0]
        return Guided(sample_delta=-grad.detach())


class TFGGuidance(Guidance):
    """Unified training-free guidance for DDDA-style quadratic conditions.

    This implements the two guidance locations in Ye et al. (2024): ``rho``
    updates the noisy state through the denoiser, while ``mu`` performs one or
    more gradient steps directly on the predicted clean state.  The optional
    ``mu_background`` independently weights the named ``background`` condition
    in that clean-state step; it defaults to ``mu`` for legacy behaviour.
    ``sigma`` and ``mc_samples`` optionally smooth the target energy with
    Monte Carlo noise.

    Conditions use the same tuples as :class:`MultiDPSGuidance`::
        (target, mask, scale[, gamma[, weight[, name]]])

    The target is represented as a positive energy to minimize, so both TFG
    updates follow the negative energy gradient.  With ``mu=0``, ``sigma=0``,
    ``mc_samples=1``, and ``rho=1``, this reduces to MultiDPS guidance.
    """
    def __init__(self, conditions, rho=1.0, mu=0.0, sigma=0.0,
                 iter_steps=1, mc_samples=1, smooth=False,
                 dps_grad_mode='l2sq', grad_clip=None,
                 rho_schedule=None, mu_schedule=None, sigma_schedule=None,
                 *, mu_background=None, mc_generator=None,
                 gradient_monitor=False, gradient_monitor_interval=10,
                 background_gradient_floor=0.0,
                 background_gradient_floor_max_scale=1.0):
        self.conditions = conditions
        self.rho = float(rho)
        self.mu = float(mu)
        self.mu_background = (
            self.mu if mu_background is None else float(mu_background)
        )
        self.sigma = float(sigma)
        self.iter_steps = max(1, int(iter_steps))
        self.mc_samples = max(1, int(mc_samples))
        self.smooth = bool(smooth)
        self.mc_generator = mc_generator
        self.dps_grad_mode = dps_grad_mode
        self.grad_clip = None if grad_clip is None else float(grad_clip)
        self.rho_schedule = rho_schedule
        self.mu_schedule = mu_schedule
        self.sigma_schedule = sigma_schedule
        self.gradient_monitor = bool(gradient_monitor)
        self.gradient_monitor_interval = max(1, int(gradient_monitor_interval))
        self.background_gradient_floor = float(background_gradient_floor)
        self.background_gradient_floor_max_scale = max(
            1.0, float(background_gradient_floor_max_scale)
        )

    @staticmethod
    def _scheduled(value, schedule, t, sde):
        if schedule is None or schedule == 'constant':
            return value
        if callable(schedule):
            return value * float(schedule(t, sde))
        if schedule == 'increase':
            return value * float(sde.alpha(t).mean().detach().cpu())
        if schedule == 'decrease':
            return value * float(sde.sigma(t).mean().detach().cpu())
        raise ValueError(
            "TFG schedule must be None, 'constant', 'increase', 'decrease', "
            "or a callable"
        )

    def _clip_gradient(self, gradient):
        if self.grad_clip is None:
            return gradient
        flat = gradient.reshape(gradient.shape[0], -1)
        norm = torch.linalg.vector_norm(flat.float(), dim=1)
        scale = (self.grad_clip / norm.clamp_min(1e-12)).clamp(max=1.0)
        return gradient * scale.reshape(
            (-1,) + (1,) * (gradient.ndim - 1)
        ).to(gradient)

    def _energy(self, state, sde, noise_std=0.0, condition_scales=None,
                monitor_phase=None):
        if noise_std > 0.0:
            states = state.unsqueeze(0) + noise_std * torch.randn(
                (self.mc_samples,) + tuple(state.shape),
                device=state.device, dtype=state.dtype,
                generator=self.mc_generator,
            )
        else:
            states = state.unsqueeze(0)

        # TFG smooths the positive target density f=exp(-E), not E itself:
        #   -log E_eps[exp(-E(x0 + eps))].
        # Keep one complete multi-condition energy per Monte Carlo draw and
        # combine the draws with log-mean-exp after all conditions are added.
        named_energies = {}
        energy_terms = []
        for i, condition in enumerate(self.conditions):
            target, mask, scale = condition[:3]
            gamma = condition[3] if len(condition) > 3 else None
            weight = condition[4] if len(condition) > 4 else None
            # GlobalDiffusion's production condition tuples carry no explicit
            # names and place background before observations.  Recover that
            # convention for component diagnostics and gradient balancing.
            if len(condition) > 5:
                name = condition[5]
            elif len(self.conditions) == 2:
                name = 'background' if i == 0 else 'obs'
            else:
                name = f'cond{i}'
            condition_scale = 1.0
            if condition_scales is not None:
                condition_scale = float(
                    condition_scales.get(name, condition_scales.get(None, 1.0))
                )
            effective_scale = float(scale) * condition_scale
            mask = sde.smooth_mask_inward(mask) if self.smooth else mask
            mask = mask.to(device=state.device, dtype=state.dtype)
            target = target.to(device=state.device, dtype=state.dtype)
            difference = (states - target.unsqueeze(0)) * mask.unsqueeze(0)
            if self.dps_grad_mode == 'l2sq':
                square = difference.float().square()
                if weight is not None:
                    square = square * weight.to(square).unsqueeze(0)
                if gamma is not None:
                    square = square * gamma.to(square).unsqueeze(0)
                raw_energy = square.reshape(states.shape[0], -1).sum(dim=1)
                energy = _reduce_dps_loss(raw_energy, mask, sde)
                _log_dps_loss(
                    sde, f'tfg_{name}', raw_energy.mean(), energy.mean(),
                    effective_scale, mask,
                )
            else:
                per_sample = torch.linalg.vector_norm(
                    difference.float().reshape(states.shape[0], -1), dim=1
                )
                energy = per_sample
            energy_terms.append((name, effective_scale * energy))
            named_energies[name] = (
                named_energies.get(name, 0.0) + effective_scale * energy.mean()
            )

        background_scale = self._background_gradient_floor_scale(
            sde, named_energies, state, monitor_phase,
        )
        if background_scale != 1.0:
            named_energies['background'] = (
                named_energies['background'] * background_scale
            )
        per_sample_energy = states.new_zeros(
            states.shape[0], dtype=torch.float32
        )
        for name, energy in energy_terms:
            per_sample_energy = per_sample_energy + (
                background_scale * energy if name == 'background' else energy
            )

        if monitor_phase is not None and self.gradient_monitor:
            _log_tfg_smoothing(
                sde, per_sample_energy, monitor_phase,
                interval=self.gradient_monitor_interval,
            )

        if monitor_phase is not None and self.gradient_monitor:
            _log_tfg_gradient_components(
                sde, named_energies, state, monitor_phase,
                interval=self.gradient_monitor_interval,
            )

        return (
            -torch.logsumexp(-per_sample_energy, dim=0)
            + math.log(per_sample_energy.shape[0])
        )

    def _background_gradient_floor_scale(
            self, sde, named_energies, state, phase):
        """Set one bounded background multiplier from the initial norm ratio."""
        if (
                self.background_gradient_floor <= 0.0
                or 'background' not in named_energies
                or 'obs' not in named_energies
        ):
            return 1.0
        scales = getattr(sde, '_tfg_background_gradient_floor_scales', {})
        key = str(phase)
        if key in scales:
            return scales[key]
        grad_background = torch.autograd.grad(
            named_energies['background'], state, retain_graph=True,
        )[0].detach().float()
        grad_observation = torch.autograd.grad(
            named_energies['obs'], state, retain_graph=True,
        )[0].detach().float()
        bg_norm = torch.linalg.vector_norm(
            grad_background.reshape(grad_background.shape[0], -1), dim=1
        )
        obs_norm = torch.linalg.vector_norm(
            grad_observation.reshape(grad_observation.shape[0], -1), dim=1
        )
        ratio = float(
            (bg_norm / obs_norm.clamp_min(1e-12)).mean().detach().cpu()
        )
        scale = min(
            self.background_gradient_floor_max_scale,
            max(1.0, self.background_gradient_floor / max(ratio, 1e-12)),
        )
        scales[key] = scale
        setattr(sde, '_tfg_background_gradient_floor_scales', scales)
        logger.info(
            '[TFGGradientFloor] phase=%s initial_ratio=%.6e floor=%.6e '
            'scale=%.6e max_scale=%.6e',
            phase, ratio, self.background_gradient_floor, scale,
            self.background_gradient_floor_max_scale,
        )
        return scale

    def apply(self, prediction, sample, t, sde):
        rho = self._scheduled(self.rho, self.rho_schedule, t, sde)
        mu = self._scheduled(self.mu, self.mu_schedule, t, sde)
        mu_background = self._scheduled(
            self.mu_background, self.mu_schedule, t, sde
        )
        sigma = self._scheduled(self.sigma, self.sigma_schedule, t, sde)
        has_clean_guidance = mu != 0.0 or mu_background != 0.0
        x0 = prediction.x0()

        sample_delta = None
        if rho != 0.0:
            noisy_energy = self._energy(
                x0, sde, noise_std=sigma, monitor_phase='noisy',
            )
            noisy_gradient = torch.autograd.grad(
                noisy_energy, sample, retain_graph=has_clean_guidance
            )[0]
            if self.gradient_monitor:
                _log_tfg_update(
                    sde, noisy_gradient, 'noisy',
                    interval=self.gradient_monitor_interval,
                )
            sample_delta = -rho * self._clip_gradient(noisy_gradient).detach()

        guided_x0 = None
        if has_clean_guidance:
            # Factor the overall step size out before clipping. This preserves
            # the legacy ``mu * clip(raw_gradient)`` contract when both clean
            # strengths are equal, while their ratio still controls each
            # condition contribution when the strengths differ.
            clean_step_scale = max(abs(mu), abs(mu_background))
            clean_scales = {
                None: mu / clean_step_scale,
                'obs': mu / clean_step_scale,
                'background': mu_background / clean_step_scale,
            }
            guided_x0 = x0.detach()
            for _ in range(self.iter_steps):
                guided_x0 = guided_x0.requires_grad_(True)
                clean_energy = self._energy(
                    guided_x0, sde, noise_std=sigma,
                    condition_scales=clean_scales,
                    monitor_phase='clean',
                )
                clean_gradient = torch.autograd.grad(
                    clean_energy, guided_x0
                )[0]
                if self.gradient_monitor:
                    _log_tfg_update(
                        sde, clean_gradient, 'clean',
                        interval=self.gradient_monitor_interval,
                    )
                guided_x0 = (
                    guided_x0
                    - clean_step_scale * self._clip_gradient(clean_gradient)
                ).detach()
            guided_x0 = guided_x0.to(sample.dtype)

        return Guided(x0_override=guided_x0, sample_delta=sample_delta)


class MMPSMultiGuidance(Guidance):
    """Use MMPS for sparse observations and DPS for all other conditions.

    The intended DDDA use is an MMPS radiosonde likelihood plus the existing
    physical-B0 background loss.  A full-field background is deliberately not
    inserted into the MMPS observation-space solve.
    """
    def __init__(self, conditions, obs_noise_std=1e-3, maxiter=1,
                 obs_guidance=1.0, damping=1e-6,
                 smooth=False, dps_grad_mode='l2sq'):
        self.conditions = conditions
        self.obs_noise_std = float(obs_noise_std)
        self.maxiter = max(1, int(maxiter))
        self.obs_guidance = float(obs_guidance)
        self.damping = float(damping)
        self.smooth = bool(smooth)
        self.dps_grad_mode = dps_grad_mode
        self._mmps = None

    def apply(self, prediction, sample, t, sde):
        obs_condition = None
        dps_conditions = []
        for i, condition in enumerate(self.conditions):
            name = condition[5] if len(condition) > 5 else f'cond{i}'
            if name == 'obs':
                if obs_condition is not None:
                    raise ValueError("MMPSMultiGuidance supports one obs condition")
                obs_condition = condition
            else:
                dps_conditions.append(condition)
        if obs_condition is None:
            raise ValueError(
                "MMPSMultiGuidance requires a condition named 'obs'"
            )

        y_obs, mask_obs = obs_condition[:2]
        if self._mmps is None:
            self._mmps = MMPSGuidance(
                y_obs, mask_obs,
                obs_noise_std=self.obs_noise_std,
                maxiter=self.maxiter,
                guidance=self.obs_guidance,
                damping=self.damping,
                smooth=self.smooth,
            )
        mmps_update = self._mmps.apply(prediction, sample, t, sde)

        if not dps_conditions:
            return mmps_update

        x0 = prediction.x0()
        total_loss = 0.0
        for i, condition in enumerate(dps_conditions):
            y, y_mask, guidance = condition[:3]
            gamma = condition[3] if len(condition) > 3 else None
            weight = condition[4] if len(condition) > 4 else None
            name = condition[5] if len(condition) > 5 else f'cond{i}'
            mask = sde.smooth_mask_inward(y_mask) if self.smooth else y_mask
            difference = (x0 - y) * mask
            if self.dps_grad_mode == 'l2sq':
                square = difference.float().square()
                if weight is not None:
                    square = weight.float() * square
                raw_loss = (
                    (gamma * square).sum(dtype=torch.float32)
                    if gamma is not None else square.sum(dtype=torch.float32)
                )
                loss = _reduce_dps_loss(raw_loss, mask, sde)
                _log_dps_loss(sde, name, raw_loss, loss, guidance, mask)
            else:
                loss = torch.linalg.norm(difference.float())
            total_loss = total_loss + guidance * loss
        dps_gradient = torch.autograd.grad(total_loss, sample)[0]
        return Guided(
            pred_delta=mmps_update.pred_delta,
            sample_delta=-dps_gradient.detach(),
        )


def _dps_bg_ratio_cap_scale(sde, guidance_by_name, named_losses):
    """Optionally shrink background guidance once so step-0 bg/obs energy is capped.

    Disabled by default.  When ``sde.dps_bg_ratio_cap_enabled`` is true, the
    first step computes ``gbg * L_bg / (gobs * L_obs)`` and linearly scales down
    background guidance if that ratio exceeds ``dps_bg_ratio_cap_target``.
    """
    if not getattr(sde, 'dps_bg_ratio_cap_enabled', False):
        return {}
    if 'background' not in named_losses or 'obs' not in named_losses:
        return {}
    if hasattr(sde, '_dps_bg_ratio_cap_scale_value'):
        return {'background': getattr(sde, '_dps_bg_ratio_cap_scale_value')}

    target = float(getattr(sde, 'dps_bg_ratio_cap_target', 0.2))
    eps = float(getattr(sde, 'dps_bg_ratio_cap_eps', 1e-12))
    bg_guidance = float(guidance_by_name.get('background', 0.0))
    obs_guidance = float(guidance_by_name.get('obs', 0.0))
    weighted_bg = bg_guidance * named_losses['background'].detach().float()
    weighted_obs = obs_guidance * named_losses['obs'].detach().float()
    ratio = float((weighted_bg / weighted_obs.clamp_min(eps)).detach().cpu())
    scale = min(1.0, target / max(ratio, eps))
    setattr(sde, '_dps_bg_ratio_cap_scale_value', scale)
    setattr(sde, '_dps_bg_ratio_cap_initial_ratio', ratio)
    logger.info(
        "[DPSBgRatioCap] initial_ratio=%.6e target=%.6e "
        "scale=%.6e effective_gbg=%.6e base_gbg=%.6e",
        ratio,
        target,
        scale,
        bg_guidance * scale,
        bg_guidance,
    )
    if getattr(sde, 'dps_bg_ratio_cap_exit_after_log', False):
        raise RuntimeError("DPS_BG_RATIO_CAP_EXIT_AFTER_LOG")
    return {'background': scale}


def _reduce_dps_loss(loss, mask, sde):
    """Apply the optional DPS-loss normalization used by guidance ablations.

    Legacy behavior is ``dps_loss_reduction='sum'``:
        loss = sum(error_i ** 2)
    This is the original code path and remains the default.  Set the
    attribute back to ``sum`` on the SDE/GlobalDiffusion object to disable
    this helper's effect.

    Ablation modes:
        ``element_mean`` divides by the number of valid observed dimensions
        (point x channel/level), so the outer guidance means per-dimension
        guidance.

        ``point_mean`` divides by the number of valid spatial observation
        points, keeping the channel/level sum inside each point.
    """
    reduction = getattr(sde, 'dps_loss_reduction', 'sum')
    if reduction == 'sum':
        return loss
    mask_f = mask.float()
    if reduction == 'element_mean':
        denom = mask_f.sum().clamp_min(1.0)
    elif reduction == 'point_mean':
        if mask_f.ndim >= 4:
            denom = (mask_f.max(dim=1).values > 0).float().sum().clamp_min(1.0)
        else:
            denom = (mask_f > 0).float().sum().clamp_min(1.0)
    else:
        raise ValueError(f"Unknown dps_loss_reduction: {reduction}")
    return loss / denom


def _log_dps_loss(sde, name, raw_loss, reduced_loss, guidance, mask):
    """Log DPS loss scales when ``sde.dps_loss_monitor`` is enabled."""
    if not getattr(sde, 'dps_loss_monitor', False):
        return
    counters = getattr(sde, '_dps_loss_monitor_counters', {})
    step = counters.get(name, 0)
    interval = max(1, int(getattr(sde, 'dps_loss_monitor_interval', 10)))
    if step % interval == 0:
        valid_dims = mask.float().sum().detach()
        weighted = guidance * reduced_loss
        logger.info(
            "[DPSLoss] step=%04d condition=%s reduction=%s "
            "raw_sum=%.6e reduced=%.6e guidance=%.6e weighted=%.6e valid_dims=%.0f",
            step,
            name,
            getattr(sde, 'dps_loss_reduction', 'sum'),
            float(raw_loss.detach().cpu()),
            float(reduced_loss.detach().cpu()),
            float(guidance),
            float(weighted.detach().cpu()),
            float(valid_dims.cpu()),
        )
    counters[name] = step + 1
    setattr(sde, '_dps_loss_monitor_counters', counters)


def _log_obs_location_rmse(sde, x0, obs_ref, bg_ref):
    """Log predictor RMSE against obs and background at observation dimensions."""
    if not getattr(sde, 'dps_obs_rmse_monitor', False):
        return
    if obs_ref is None:
        return
    counters = getattr(sde, '_dps_obs_rmse_monitor_counters', {})
    step = counters.get('obs_location', 0)
    interval = max(1, int(getattr(sde, 'dps_obs_rmse_monitor_interval',
                                  getattr(sde, 'dps_loss_monitor_interval', 10))))
    if step % interval == 0:
        obs_y, obs_mask = obs_ref
        valid = obs_mask.float()
        obs_dims = valid.sum().clamp_min(1.0)
        pred_obs_rmse = torch.sqrt((((x0 - obs_y.float()) * valid) ** 2).sum(dtype=torch.float32) / obs_dims)
        if bg_ref is not None:
            bg_y, bg_mask = bg_ref
            bg_valid = valid * (bg_mask.float() > 0).float()
            bg_dims = bg_valid.sum().clamp_min(1.0)
            pred_bg_rmse = torch.sqrt((((x0 - bg_y.float()) * bg_valid) ** 2).sum(dtype=torch.float32) / bg_dims)
        else:
            bg_dims = torch.tensor(0.0, device=x0.device)
            pred_bg_rmse = torch.tensor(float('nan'), device=x0.device)
        logger.info(
            "[DPSObsRMSE] step=%04d pred_obs_rmse=%.6e pred_bg_rmse=%.6e "
            "obs_dims=%.0f bg_dims=%.0f",
            step,
            float(pred_obs_rmse.detach().cpu()),
            float(pred_bg_rmse.detach().cpu()),
            float(obs_dims.detach().cpu()),
            float(bg_dims.detach().cpu()),
        )
    counters['obs_location'] = step + 1
    setattr(sde, '_dps_obs_rmse_monitor_counters', counters)


def _log_score_conflict(sde, named_losses, sample):
    """Log cosine similarity between background and observation DPS gradients."""
    if not getattr(sde, 'dps_score_conflict_monitor', False):
        return
    if 'background' not in named_losses or 'obs' not in named_losses:
        return
    counters = getattr(sde, '_dps_score_conflict_monitor_counters', {})
    step = counters.get('score_conflict', 0)
    interval = max(1, int(getattr(sde, 'dps_score_conflict_monitor_interval',
                                  getattr(sde, 'dps_loss_monitor_interval', 10))))
    if step % interval == 0:
        grad_bg = torch.autograd.grad(
            named_losses['background'], sample, retain_graph=True, allow_unused=False
        )[0].detach().float()
        grad_obs = torch.autograd.grad(
            named_losses['obs'], sample, retain_graph=True, allow_unused=False
        )[0].detach().float()
        bg_flat = grad_bg.reshape(grad_bg.shape[0], -1)
        obs_flat = grad_obs.reshape(grad_obs.shape[0], -1)
        dot = (bg_flat * obs_flat).sum(dim=1)
        bg_norm = torch.linalg.norm(bg_flat, dim=1)
        obs_norm = torch.linalg.norm(obs_flat, dim=1)
        cos = dot / (bg_norm * obs_norm).clamp_min(1e-12)
        logger.info(
            "[DPSScoreConflict] step=%04d cos_bg_obs=%.6e "
            "dot=%.6e bg_grad_norm=%.6e obs_grad_norm=%.6e",
            step,
            float(cos.mean().detach().cpu()),
            float(dot.mean().detach().cpu()),
            float(bg_norm.mean().detach().cpu()),
            float(obs_norm.mean().detach().cpu()),
        )
    counters['score_conflict'] = step + 1
    setattr(sde, '_dps_score_conflict_monitor_counters', counters)


def _log_tfg_gradient_components(sde, named_energies, state, phase, interval):
    """Log the observation/background energy-gradient geometry for one TFG phase."""
    if 'background' not in named_energies or 'obs' not in named_energies:
        return
    counters = getattr(sde, '_tfg_gradient_monitor_counters', {})
    key = str(phase)
    step = counters.get(key, 0)
    if step % interval == 0:
        grad_background = torch.autograd.grad(
            named_energies['background'], state, retain_graph=True,
        )[0].detach().float()
        grad_observation = torch.autograd.grad(
            named_energies['obs'], state, retain_graph=True,
        )[0].detach().float()
        bg_flat = grad_background.reshape(grad_background.shape[0], -1)
        obs_flat = grad_observation.reshape(grad_observation.shape[0], -1)
        bg_norm = torch.linalg.vector_norm(bg_flat, dim=1)
        obs_norm = torch.linalg.vector_norm(obs_flat, dim=1)
        cosine = (bg_flat * obs_flat).sum(dim=1) / (
            bg_norm * obs_norm
        ).clamp_min(1e-12)
        logger.info(
            '[TFGGradient] phase=%s step=%04d bg_grad_norm=%.6e '
            'obs_grad_norm=%.6e bg_to_obs_norm=%.6e cos_bg_obs=%.6e',
            phase, step, float(bg_norm.mean().cpu()),
            float(obs_norm.mean().cpu()),
            float((bg_norm / obs_norm.clamp_min(1e-12)).mean().cpu()),
            float(cosine.mean().cpu()),
        )
    counters[key] = step + 1
    setattr(sde, '_tfg_gradient_monitor_counters', counters)


def _log_tfg_smoothing(sde, per_sample_energy, phase, interval):
    """Log effective sample size of the TFG log-mean-exp smoothing."""
    counters = getattr(sde, '_tfg_smoothing_monitor_counters', {})
    key = str(phase)
    step = counters.get(key, 0)
    if step % interval == 0:
        weights = torch.softmax(-per_sample_energy.detach().float(), dim=0)
        ess = 1.0 / weights.square().sum().clamp_min(1e-12)
        logger.info(
            '[TFGSmooth] phase=%s step=%04d energy_min=%.6e '
            'energy_mean=%.6e energy_max=%.6e ess=%.6e',
            phase, step, float(per_sample_energy.min().detach().cpu()),
            float(per_sample_energy.mean().detach().cpu()),
            float(per_sample_energy.max().detach().cpu()),
            float(ess.detach().cpu()),
        )
    counters[key] = step + 1
    setattr(sde, '_tfg_smoothing_monitor_counters', counters)


def _log_tfg_update(sde, gradient, phase, interval):
    """Log the first un-clipped TFG update norm in each sampling phase."""
    counters = getattr(sde, '_tfg_update_monitor_counters', {})
    key = str(phase)
    step = counters.get(key, 0)
    if step % interval == 0:
        flat = gradient.detach().float().reshape(gradient.shape[0], -1)
        norm = torch.linalg.vector_norm(flat, dim=1)
        logger.info(
            '[TFGUpdate] phase=%s step=%04d grad_norm=%.6e',
            phase, step, float(norm.mean().cpu()),
        )
    counters[key] = step + 1
    setattr(sde, '_tfg_update_monitor_counters', counters)


# -------------------------------------------------------------------------
# Projector 层
# -------------------------------------------------------------------------

class Projector:
    """投影/后处理基类. 在 Solver 步进 + Guidance sample_delta 之后执行.

    典型用途:
      - Repaint: 将背景场加噪到当前 t 后硬替换到 mask 区域
      - LMC: Locality-constrained Monte Carlo 投影
      - 其他硬约束: 物理边界、非负性等
    """
    def project(self, sample: torch.Tensor, input_dict: dict,
                t_cur: torch.Tensor, t_next: torch.Tensor, sde) -> torch.Tensor:
        """返回投影后的 sample."""
        return sample


class NoProjector(Projector):
    pass


class RepaintProjector(Projector):
    """Repaint: 将背景场加噪到 t_next，然后硬替换到 sample 的对应区域.

    Args:
        x_bg: (B, C, H, W) 背景场（干净数据），None 则退化为无操作
        bg_mask: (B, C, H, W) 0/1 mask，1 表示背景场覆盖的区域
        t_stop: float, 当 t_next <= t_stop 时停止 repaint. None 表示始终 repaint.
    """
    def __init__(self, x_bg, bg_mask, t_stop=None):
        self.x_bg = x_bg
        self.bg_mask = bg_mask
        self.t_stop = t_stop

    def project(self, sample, input_dict, t_cur, t_next, sde):
        if self.x_bg is None or self.bg_mask is None:
            return sample
        if t_next <= sde.t_bound:
            return sample
        if self.t_stop is not None and t_next <= self.t_stop:
            return sample
        x_bg_noisy, _ = sde.noisify(self.x_bg, t_next)
        sample = self.bg_mask * x_bg_noisy + (1 - self.bg_mask) * sample
        return sample


class RepaintObservationProjector(Projector):
    """RePaint-style forward-only replacement at observed grid points.

    At every reverse step, observed values are re-noised to ``t_next`` and
    replace the corresponding sample entries. The projector uses only forward
    noising and tensor operations; it does not differentiate the model or
    observation operator.
    """
    def __init__(self, y, y_mask, t_stop=None):
        self.y = y
        self.y_mask = y_mask
        self.t_stop = t_stop

    def project(self, sample, input_dict, t_cur, t_next, sde):
        if self.y is None or self.y_mask is None:
            return sample
        if t_next <= sde.t_bound:
            return sample
        if self.t_stop is not None and t_next <= self.t_stop:
            return sample
        mask = self.y_mask.to(dtype=sample.dtype, device=sample.device)
        y = self.y.to(dtype=sample.dtype, device=sample.device)
        y_noisy, _ = sde.noisify(y, t_next)
        return mask * y_noisy + (1.0 - mask) * sample


class GuessAndGuideProjector(RepaintObservationProjector):
    """Sparse scheduled observation replacement after a warm start.

    ``guide_every`` controls how often the observation replacement is applied;
    ``t_start`` delays guidance until the reverse trajectory reaches a chosen
    diffusion time. The warm start is supplied by ``y``/``y_mask`` and no
    denoiser-input VJP is used. This is the mask-specialized Guess & Guide
    consistency mechanism, not the full general-operator algorithm.
    """
    def __init__(self, y, y_mask, t_stop=None, t_start=None, guide_every=1):
        super().__init__(y, y_mask, t_stop=t_stop)
        self.t_start = t_start
        self.guide_every = max(1, int(guide_every))
        self._step = 0

    def project(self, sample, input_dict, t_cur, t_next, sde):
        step = self._step
        self._step += 1
        if step % self.guide_every != 0:
            return sample
        if self.t_start is not None and t_cur > self.t_start:
            return sample
        return super().project(sample, input_dict, t_cur, t_next, sde)


# -------------------------------------------------------------------------
# Gradient-free inverse-problem samplers for a binary selection operator
# -------------------------------------------------------------------------

def _vp_coeff(value, sample):
    """Broadcast a scalar/channel VP coefficient to ``sample``."""
    value = value.to(device=sample.device, dtype=sample.dtype)
    while value.ndim < sample.ndim:
        value = value.unsqueeze(-1)
    return value


def _ddim_update(x0, eps, alpha_cur, sigma_cur, alpha_next, sigma_next,
                 eta=0.0):
    """Generalized DDIM transition between two points of a VP schedule."""
    eta = float(eta)
    if eta <= 0.0:
        return alpha_next * x0 + sigma_next * eps

    # Standard DDIM stochastic variance for a strided VP transition.
    variance = (
        sigma_next.square()
        / sigma_cur.square().clamp_min(1e-12)
        * (1.0 - (alpha_cur / alpha_next.clamp_min(1e-12)).square())
    ).clamp_min(0.0)
    stochastic_std = min(eta, 1.0) * variance.sqrt()
    direction_std = (sigma_next.square() - stochastic_std.square()).clamp_min(0.0).sqrt()
    return (alpha_next * x0 + direction_std * eps
            + stochastic_std * torch.randn_like(x0))


class MaskPosteriorSampler:
    """Equation-faithful samplers for same-grid sparse observations.

    The observation operator is the binary selection ``A(x) = mask * x``.
    Its pseudoinverse is a scatter into the selected coordinates, and its
    nonzero singular values are all one.  This lets the published DDNM/DDRM
    equations be evaluated without forming a global dense matrix.

    Implemented methods:
      * ``ddnm`` / ``ddnmplus``: official DDNM/DDNM+ null-space updates.
      * ``ddrm``: official DDRM SVD-coordinate transition, specialized to a
        selection mask.
      * ``nrlg``: DD-NRLG Algorithms 1/Eqs. 25-30, with the Gaussian
        likelihood gradient's mathematically consistent sign.
      * ``repaint``: official RePaint observation injection and forward-jump
        schedule, adapted to the continuous VP schedule.
      * ``guessguide`` / ``spin``: SPIN Algorithms 1-2, specialized to the
        closed-form mask data-consistency solve.

    NRLG and SPIN currently have paper algorithms but no released official
    implementation.  Their branches are paper-faithful reimplementations;
    DDNM, DDRM, and RePaint were checked against their official repositories.
    """

    METHODS = {'ddnm', 'ddnmplus', 'ddrm', 'nrlg', 'repaint',
               'guessguide', 'spin'}

    def __init__(
        self,
        sde,
        schedule,
        y,
        y_mask,
        method='ddnm',
        obs_noise_std=0.0,
        eta=0.85,
        ddrm_eta_b=1.0,
        nrlg_mu=1.0,
        nrlg_zeta=1.0,
        repaint_jump_length=10,
        repaint_jump_n_sample=10,
        spin_t_star=0.75,
        spin_warm_steps=10,
        spin_guidance_steps=30,
        spin_anchor=0.0,
        spin_interleave_eta=1.0,
    ):
        method = method.lower().replace('-', '')
        if method not in self.METHODS:
            raise ValueError(f'Unsupported mask posterior method: {method}')
        self.sde = sde
        self.schedule = schedule
        self.y = y
        self.y_mask = y_mask
        self.method = method
        self.obs_noise_std = float(obs_noise_std)
        self.eta = float(eta)
        self.ddrm_eta_b = float(ddrm_eta_b)
        self.nrlg_mu = float(nrlg_mu)
        self.nrlg_zeta = float(nrlg_zeta)
        self.repaint_jump_length = max(1, int(repaint_jump_length))
        self.repaint_jump_n_sample = max(1, int(repaint_jump_n_sample))
        self.spin_t_star = float(spin_t_star)
        self.spin_warm_steps = max(0, int(spin_warm_steps))
        self.spin_guidance_steps = max(1, int(spin_guidance_steps))
        self.spin_anchor = max(0.0, float(spin_anchor))
        self.spin_interleave_eta = float(spin_interleave_eta)
        self.nfe = 0

    def _prepare(self, model, input_dict):
        sde = self.sde
        model = sde.tots(model).eval()
        input_dict['x'] = sde.tots(input_dict['x'])
        if 'cond' in input_dict:
            input_dict['cond'] = sde.tots(input_dict['cond'])
        self.y, self.y_mask = sde.tots(self.y, self.y_mask)
        self.y_mask = (self.y_mask > 0).to(dtype=input_dict['x'].dtype)
        self.y = torch.where(self.y_mask.bool(), self.y, torch.zeros_like(self.y))
        if not bool(self.y_mask.any()):
            raise ValueError('MaskPosteriorSampler received an empty observation mask')
        return model

    def _predict(self, model, input_dict, x, t):
        d = dict(input_dict)
        d['x'] = x
        with torch.autocast(device_type=self.sde.device.type,
                            dtype=self.sde.infer_dtype):
            raw = model(d, t)
        self.nfe += 1
        pred = Prediction(raw, self.sde, x, t)
        return pred.x0().float(), pred.eps().float()

    def _coeffs(self, t, x):
        return (_vp_coeff(self.sde.alpha(t), x),
                _vp_coeff(self.sde.sigma(t), x))

    def _ddnm_step(self, x0, eps, t_next, noisy):
        alpha_next, sigma_next = self._coeffs(t_next, x0)
        mask = self.y_mask
        y = self.y
        if self.method == 'ddnm' or self.obs_noise_std <= 0.0:
            lambda_t = torch.ones_like(alpha_next)
            noise_std = sigma_next
        else:
            obs_std = self.obs_noise_std
            lambda_t = torch.minimum(
                torch.ones_like(alpha_next),
                sigma_next / (alpha_next * obs_std).clamp_min(1e-12),
            )
            noise_std_obs = (
                sigma_next.square()
                - (alpha_next * lambda_t * obs_std).square()
            ).clamp_min(0.0).sqrt()
            noise_std = (1.0 - mask) * sigma_next + mask * noise_std_obs
        x0_hat = x0 + mask * lambda_t * (y - x0)
        mixed_noise = ((1.0 - self.eta ** 2) ** 0.5 * eps
                       + self.eta * noisy)
        return alpha_next * x0_hat + noise_std * mixed_noise

    def _ddrm_initial(self, noise, t_start):
        alpha, sigma = self._coeffs(t_start, noise)
        obs_std = self.obs_noise_std
        if obs_std <= 0.0:
            observed = alpha * self.y + sigma * noise
            return self.y_mask * observed + (1.0 - self.y_mask) * sigma * noise
        sigma_bar = sigma / alpha.clamp_min(1e-12)
        usable = (sigma_bar > obs_std).to(noise.dtype)
        observed_std = (
            sigma.square() - (alpha * obs_std).square()
        ).clamp_min(0.0).sqrt()
        observed = alpha * self.y + observed_std * noise
        use_obs = self.y_mask * usable
        return use_obs * observed + (1.0 - use_obs) * sigma * noise

    def _ddrm_step(self, x0, eps, t_next):
        alpha_next, sigma_next = self._coeffs(t_next, x0)
        sigma_bar = sigma_next / alpha_next.clamp_min(1e-12)
        obs_std = self.obs_noise_std
        eta_a = min(max(self.eta, 0.0), 1.0)
        eta_b = min(max(self.ddrm_eta_b, 0.0), 1.0)

        # Missing singular coordinates: Eq. 8, case C in the official code.
        std_c = sigma_bar * eta_a
        value = x0 + (sigma_bar.square() - std_c.square()).clamp_min(0.0).sqrt() * eps
        value = value + std_c * torch.randn_like(x0)

        if obs_std <= 0.0:
            # All observed singular coordinates are in DDRM's "before" case.
            obs_value = (eta_b * self.y + (1.0 - eta_b) * x0
                         + sigma_bar * torch.randn_like(x0))
        else:
            before = (sigma_bar > obs_std).to(x0.dtype)
            before_std = (
                sigma_bar.square() - (eta_b * obs_std) ** 2
            ).clamp_min(0.0).sqrt()
            before_value = (eta_b * self.y + (1.0 - eta_b) * x0
                            + before_std * torch.randn_like(x0))

            std_a = sigma_bar * eta_a
            residual_noise = (self.y - x0) / max(obs_std, 1e-12)
            after_value = (
                x0
                + (sigma_bar.square() - std_a.square()).clamp_min(0.0).sqrt()
                * residual_noise
                + std_a * torch.randn_like(x0)
            )
            obs_value = before * before_value + (1.0 - before) * after_value

        value = (1.0 - self.y_mask) * value + self.y_mask * obs_value
        return alpha_next * value

    def _nrlg_step(self, x, x0, eps, t_cur, t_next):
        alpha_cur, sigma_cur = self._coeffs(t_cur, x)
        alpha_next, sigma_next = self._coeffs(t_next, x)
        obs_var = self.obs_noise_std ** 2

        # For A being a selection mask, A A^T = I in observation space.
        # The positive sign is the derivative of log N(y; A x0, C).  A minus
        # sign printed in Eq. 25 would increase the Gaussian residual.
        denom = (sigma_cur.square()
                 + alpha_cur.square() * obs_var).clamp_min(1e-10)
        likelihood_score = (
            self.y_mask * alpha_cur * (self.y - x0) / denom
        )
        eps_hat = eps - self.nrlg_mu * sigma_cur * likelihood_score
        x0_hat = (x - sigma_cur * eps_hat) / alpha_cur.clamp_min(1e-8)
        zeta = min(max(self.nrlg_zeta, 0.0), 1.0)
        mixed_noise = ((1.0 - zeta) ** 0.5 * eps_hat
                       + zeta ** 0.5 * torch.randn_like(x))
        return alpha_next * x0_hat + sigma_next * mixed_noise

    def _ddpm_reverse(self, model, input_dict, x, t_cur, t_next):
        """Ancestral VP transition used by RePaint."""
        alpha_cur, sigma_cur = self._coeffs(t_cur, x)
        alpha_next, sigma_next = self._coeffs(t_next, x)
        known = alpha_cur * self.y + sigma_cur * torch.randn_like(x)
        x_in = self.y_mask * known + (1.0 - self.y_mask) * x
        x0, _ = self._predict(model, input_dict, x_in, t_cur)

        alpha_rel = (alpha_cur / alpha_next.clamp_min(1e-12)).clamp(0.0, 1.0)
        beta_rel = (1.0 - alpha_rel.square()).clamp_min(0.0)
        denom = sigma_cur.square().clamp_min(1e-12)
        mean = (alpha_next * beta_rel / denom) * x0
        mean = mean + (alpha_rel * sigma_next.square() / denom) * x_in
        variance = (sigma_next.square() * beta_rel / denom).clamp_min(0.0)
        return mean + variance.sqrt() * torch.randn_like(x)

    def _forward_jump(self, x, t_low, t_high):
        alpha_low, _ = self._coeffs(t_low, x)
        alpha_high, _ = self._coeffs(t_high, x)
        alpha_rel = (alpha_high / alpha_low.clamp_min(1e-12)).clamp(0.0, 1.0)
        return (alpha_rel * x
                + (1.0 - alpha_rel.square()).clamp_min(0.0).sqrt()
                * torch.randn_like(x))

    def _sample_repaint(self, model, input_dict, ts, clamp_range):
        x = input_dict['x']
        n = len(ts) - 1
        index = 0
        pbar = tqdm(total=n, desc='RePaint-mask')
        while index < n:
            x = self._ddpm_reverse(model, input_dict, x, ts[index], ts[index + 1])
            index += 1
            pbar.update(1)
            if clamp_range is not None:
                x = x.clamp(*clamp_range)

            should_jump = (
                index < n
                and index % self.repaint_jump_length == 0
                and self.repaint_jump_n_sample > 1
            )
            if not should_jump:
                continue
            jump_to = max(0, index - self.repaint_jump_length)
            for _ in range(self.repaint_jump_n_sample - 1):
                while index > jump_to:
                    x = self._forward_jump(x, ts[index], ts[index - 1])
                    index -= 1
                while index < jump_to + self.repaint_jump_length:
                    x = self._ddpm_reverse(
                        model, input_dict, x, ts[index], ts[index + 1]
                    )
                    index += 1
                    if clamp_range is not None:
                        x = x.clamp(*clamp_range)
        pbar.close()
        input_dict['x'] = x
        return input_dict

    def _mask_optimize(self, x0, anchored):
        if not anchored or self.spin_anchor <= 0.0:
            observed = self.y
        else:
            observed = (self.y + self.spin_anchor * x0) / (1.0 + self.spin_anchor)
        return (1.0 - self.y_mask) * x0 + self.y_mask * observed

    def _sample_spin(self, model, input_dict, t_end, n_steps, clamp_range):
        sde = self.sde
        t_star = min(max(self.spin_t_star, float(t_end)), 0.9999)
        t_star_tensor = sde.tots(t_star)
        alpha_star, sigma_star = self._coeffs(t_star_tensor, input_dict['x'])

        # Algorithm 2, Phase 1: pseudoinverse/zero-fill initialization.
        x_init = self.y_mask * self.y
        x = alpha_star * x_init + sigma_star * input_dict['x']
        for _ in tqdm(range(self.spin_warm_steps), desc='SPIN-warm'):
            x0, eps = self._predict(model, input_dict, x, t_star_tensor)
            x0_opt = self._mask_optimize(x0, anchored=False)
            mean_inner = alpha_star * x0_opt + sigma_star * x0 + sigma_star * eps
            x = alpha_star * mean_inner + sigma_star.square() * torch.randn_like(x)
            if clamp_range is not None:
                x = x.clamp(*clamp_range)

        ts = self.schedule.make(
            sde, t_start=t_star, t_end=t_end, n_steps=n_steps
        )
        n = len(ts) - 1
        guide_count = min(self.spin_guidance_steps, n)
        guide_indices = set(np.linspace(1, n, guide_count, dtype=int).tolist())
        pbar = tqdm(total=n, desc='SPIN-reverse')

        for index in range(n):
            t_cur, t_next = ts[index], ts[index + 1]
            alpha_cur, sigma_cur = self._coeffs(t_cur, x)
            alpha_next, sigma_next = self._coeffs(t_next, x)

            if index + 1 in guide_indices:
                # Probe the lower-noise state, optimize x0, conservatively
                # re-noise to t_cur, then accept a DDIM step to t_next.
                x0_cur, eps_cur = self._predict(model, input_dict, x, t_cur)
                probe = _ddim_update(
                    x0_cur, eps_cur, alpha_cur, sigma_cur,
                    alpha_next, sigma_next, eta=self.spin_interleave_eta,
                )
                x0_probe, eps_probe = self._predict(
                    model, input_dict, probe, t_next
                )
                x0_opt = self._mask_optimize(x0_probe, anchored=True)
                x = (alpha_cur * x0_opt + sigma_cur * alpha_cur * eps_probe
                     + sigma_cur.square() * torch.randn_like(x))
                x0_cur, eps_cur = self._predict(model, input_dict, x, t_cur)
            else:
                x0_cur, eps_cur = self._predict(model, input_dict, x, t_cur)

            x = _ddim_update(
                x0_cur, eps_cur, alpha_cur, sigma_cur,
                alpha_next, sigma_next, eta=self.spin_interleave_eta,
            )
            if clamp_range is not None:
                x = x.clamp(*clamp_range)
            pbar.update(1)
        pbar.close()
        input_dict['x'] = x
        return input_dict

    def sample(self, model, input_dict, t_start=1.0, t_end=None,
               n_steps=100, clamp_range=(-20.0, 20.0)):
        model = self._prepare(model, input_dict)
        sde = self.sde
        t_end = float(sde.t_bound.item()) if t_end is None else float(t_end)
        n_steps = max(1, int(n_steps))
        self.nfe = 0

        with torch.no_grad():
            if self.method in ('guessguide', 'spin'):
                result = self._sample_spin(
                    model, input_dict, t_end, n_steps, clamp_range
                )
            else:
                ts = self.schedule.make(
                    sde, t_start=t_start, t_end=t_end, n_steps=n_steps
                )
                if self.method == 'repaint':
                    result = self._sample_repaint(
                        model, input_dict, ts, clamp_range
                    )
                else:
                    x = input_dict['x']
                    if self.method == 'ddrm':
                        x = self._ddrm_initial(x, ts[0])
                    pbar = tqdm(total=len(ts) - 1,
                                desc=f'{self.method.upper()}-mask')
                    for t_cur, t_next in zip(ts[:-1], ts[1:]):
                        x0, eps = self._predict(model, input_dict, x, t_cur)
                        if self.method in ('ddnm', 'ddnmplus'):
                            x = self._ddnm_step(
                                x0, eps, t_next, torch.randn_like(x)
                            )
                        elif self.method == 'ddrm':
                            x = self._ddrm_step(x0, eps, t_next)
                        elif self.method == 'nrlg':
                            x = self._nrlg_step(
                                x, x0, eps, t_cur, t_next
                            )
                        if clamp_range is not None:
                            x = x.clamp(*clamp_range)
                        pbar.update(1)
                    pbar.close()
                    input_dict['x'] = x
                    result = input_dict

        logger.info(
            '[MaskPosteriorSampler] method=%s n_steps=%d nfe=%d '
            'obs_noise_std=%.4g eta=%.3f',
            self.method, n_steps, self.nfe, self.obs_noise_std, self.eta,
        )
        return result


# -------------------------------------------------------------------------
# Solver 层
# -------------------------------------------------------------------------

class Solver:
    """求解器基类. 只负责"给定 prediction 和当前 sample, 输出下一步 sample".

    input_space: solver 需要的 prediction 类型 (x0, noise, score, v).
                 Sampler 会自动通过 prediction.get() 提供.
    """
    input_space = 'score'
    name = 'base'

    def step(self, prediction: Prediction, sample: torch.Tensor,
             t_cur: torch.Tensor, t_next: torch.Tensor, sde,
             model_fn=None) -> torch.Tensor:
        raise NotImplementedError


class DPMSolver1(Solver):
    """DPM-Solver-1 (singlestep, 1st order). 等价于 Euler in logSNR space.

    使用 score 形式: x_next = α_next/α_cur * x + σ_next*σ_cur*(exp(h)-1)*score
    其中 h = (λ_next - λ_cur)/2 = half-logSNR 差.
    """
    input_space = 'score'
    name = 'dpm1'

    def step(self, prediction, sample, t_cur, t_next, sde, model_fn=None):
        score = prediction.score()
        alpha_cur = sde.alpha(t_cur)
        alpha_next = sde.alpha(t_next)
        sigma_cur = sde.sigma(t_cur)
        sigma_next = sde.sigma(t_next)
        # half-logSNR difference (lamda = full logSNR)
        h = (sde.lamda(t_next) - sde.lamda(t_cur)) / 2.0
        exp_h_m1 = torch.exp(h) - 1.0
        sample = (alpha_next / alpha_cur) * sample + sigma_next * sigma_cur * exp_h_m1 * score
        return sample


class DPMSolver2S(Solver):
    """DPM-Solver-2S (singlestep midpoint, 2nd order).

    2 NFE/step: 先在 λ-space 中点做一次中间评估,
    再用中间 prediction 做完整步进.
    使用与训练一致的 prediction 空间 (通过 Prediction 自动转换),
    中点结果 clamp 防止数值爆炸.
    """
    input_space = 'x0'
    name = 'dpm2s'

    def __init__(self, midpoint_ratio=0.5, clamp_range=(-40., 40.)):
        self.midpoint_ratio = midpoint_ratio
        self.clamp_range = clamp_range

    def _invert_logsnr(self, sde, lam_target, t_lo, t_hi, n_iter=30):
        """二分查找: 给定目标 λ, 反解 t. t_lo/t_hi 可以是 tensor 或 float."""
        lo = float(t_lo) if not isinstance(t_lo, torch.Tensor) else t_lo.item()
        hi = float(t_hi) if not isinstance(t_hi, torch.Tensor) else t_hi.item()
        for _ in range(n_iter):
            mid = (lo + hi) / 2.0
            lam_mid = sde.lamda(sde.tots(mid)).mean().item()
            if lam_mid > lam_target:
                lo = mid
            else:
                hi = mid
        return sde.tots((lo + hi) / 2.0)

    def step(self, prediction, sample, t_cur, t_next, sde, model_fn=None):
        if model_fn is None:
            raise ValueError(
                "DPMSolver2S requires model_fn for the second evaluation. "
                "Use DPMSolver2M (1 NFE/step, recommended) if you don't need 2S."
            )

        x0_cur = prediction.x0()
        alpha_cur = sde.alpha(t_cur)
        alpha_next = sde.alpha(t_next)
        sigma_cur = sde.sigma(t_cur)
        sigma_next = sde.sigma(t_next)
        h = (sde.lamda(t_next) - sde.lamda(t_cur)) / 2.0

        # ---- midpoint in λ-space ----
        # Per-channel lambda (VectorScheduler) or scalar (standard scheduler)
        lam_cur = sde.lamda(t_cur)
        lam_next = sde.lamda(t_next)
        lam_mid = lam_cur + (lam_next - lam_cur) * self.midpoint_ratio

        # Compute alpha_mid / sigma_mid directly from per-channel lam_mid
        # to stay consistent with per-channel h1 below.  Works for both
        # scalar and (B,C,1,1) shapes.
        alpha_mid = torch.sqrt(torch.sigmoid(lam_mid))
        sigma_mid = torch.sqrt(torch.sigmoid(-lam_mid))

        # t_mid for model time embedding: always scalar (mean across channels)
        t_mid = self._invert_logsnr(sde, lam_mid.mean().item(), t_cur, t_next)

        h1 = h * self.midpoint_ratio

        # DPM-Solver++ midpoint update with clamp for stability
        phi_11 = torch.expm1(-h1)
        sample_mid = (sigma_mid / sigma_cur) * sample - alpha_mid * phi_11 * x0_cur
        if self.clamp_range is not None:
            sample_mid = sample_mid.clamp(*self.clamp_range)

        # ---- second forward at midpoint ----
        # model_fn may return a raw tensor (old API) or a Prediction object
        # (new API, with pred_delta already applied for SAIP correction).
        result = model_fn(sample_mid, t_mid)
        if isinstance(result, Prediction):
            prediction_mid = result
        else:
            prediction_mid = Prediction(result, sde, sample_mid, t_mid)
        x0_mid = prediction_mid.x0()

        # DPM-Solver++ second-order singlestep (dpmsolver type, r1=0.5)
        # x_t = (σ_t/σ_s)*x - α_t*phi_1*x0_s - (0.5/r1)*α_t*phi_1*(x0_s1 - x0_s)
        # With r1=0.5 this simplifies to: x_t = (σ_t/σ_s)*x - α_t*phi_1*x0_s1
        phi_1 = torch.expm1(-h)
        sample_next = (sigma_next / sigma_cur) * sample - alpha_next * phi_1 * x0_mid
        if self.clamp_range is not None:
            sample_next = sample_next.clamp(*self.clamp_range)
        return sample_next


class DPMSolver2M(Solver):
    """DPM-Solver++(2M) (multistep, 2nd order, data-prediction).

    1 NFE/step, 利用上一步的 x0 预测做二阶外推.
    首步自动退化为一阶 (1M).

    公式 (data-prediction):
        h = λ_next - λ_cur   (half-logSNR difference)
        x_next = (σ_next/σ_cur) * x_cur - α_next * (exp(-h)-1) * D
        D = (1 + 1/(2r)) * x0_cur - (1/(2r)) * x0_prev
        r = h_prev / h
    """
    input_space = 'x0'
    name = 'dpm2m'

    def __init__(self):
        self._last_x0: Optional[torch.Tensor] = None
        self._last_h: Optional[torch.Tensor] = None

    def reset(self):
        self._last_x0 = None
        self._last_h = None

    def step(self, prediction, sample, t_cur, t_next, sde, model_fn=None):
        x0_cur = prediction.x0()
        alpha_cur = sde.alpha(t_cur)
        alpha_next = sde.alpha(t_next)
        sigma_cur = sde.sigma(t_cur)
        sigma_next = sde.sigma(t_next)
        h = (sde.lamda(t_next) - sde.lamda(t_cur)) / 2.0

        if self._last_x0 is None or self._last_h is None:
            # 1st order (1M)
            d = x0_cur
        else:
            # 2nd order (2M) with adaptive r
            # h, last_h may be per-channel (B,C,1,1). compute r elementwise.
            r = self._last_h / h.clamp_min(1e-12)
            d = (1.0 + 1.0 / (2.0 * r)) * x0_cur - (1.0 / (2.0 * r)) * self._last_x0

        exp_mh_m1 = torch.exp(-h) - 1.0
        sample = (sigma_next / sigma_cur) * sample - alpha_next * exp_mh_m1 * d
        sample = sample.clamp(-20., 20.)

        self._last_x0 = x0_cur.detach()
        self._last_h = h.detach()
        return sample


class EulerSolver(Solver):
    """Euler-Maruyama: ODE (stochastic=False) or SDE (stochastic=True).

    stochastic=False: dx = (f*x - 0.5*g^2*score) dt
    stochastic=True:  dx = (f*x - 0.5*g^2*score) dt + g*sqrt(dt)*noise + 0.5*g^2*score*dt
                      = f*x*dt + g*sqrt(dt)*noise   [if using score-based drift]
    Actually using the formulation from gsj_diffusion:
        v = f*x - 0.5*g^2*score
        x = x - dt*v + dt*0.5*g^2*score + g*sqrt(dt)*noise
          = x - dt*f*x + dt*g^2*score + g*sqrt(dt)*noise
    """
    input_space = 'score'
    name = 'euler'

    def __init__(self, stochastic=False, e=None):
        self.stochastic = stochastic
        self.e = e  # custom diffusion coeff override

    def step(self, prediction, sample, t_cur, t_next, sde, model_fn=None):
        score = prediction.score()
        dt = t_cur - t_next  # positive
        f = sde.f(t_cur)
        g = self.e(t_cur) if self.e is not None else sde.g(t_cur)
        if self.stochastic:
            noise = torch.randn_like(sample)
            sample = sample - dt * (f * sample - 0.5 * g ** 2 * score) + dt * 0.5 * g ** 2 * score + g * torch.sqrt(dt) * noise
        else:
            sample = sample - dt * (f * sample - 0.5 * g ** 2 * score)
        return sample


# -------------------------------------------------------------------------
# Sampler: 主循环, 组合 Schedule + Solver + Guidance
# -------------------------------------------------------------------------

class Sampler:
    """采样器: 统一步进循环, 解耦 schedule / solver / guidance.

    用法:
        sampler = Sampler(sde, solver=DPMSolver2M(), schedule=LogSNRSchedule(50))
        result = sampler.sample(model, input_dict, t_start=1.0, guidance=DPSGuidance(y, mask))
    """
    def __init__(self, sde, solver: Solver, schedule: TimestepSchedule,
                 guidance: Optional[Guidance] = None,
                 projector: Optional[Projector] = None):
        self.sde = sde
        self.solver = solver
        self.schedule = schedule
        self.guidance = guidance if guidance is not None else NoGuidance()
        self.projector = projector if projector is not None else NoProjector()

    def sample(self, model, input_dict, t_start=1.0, t_end=None,
               n_steps=None, dt=None, noise=None, e=None, debug=False, desc=None,
               clamp_range=(-20., 20.)):
        """
        Args:
            model: nn.Module, signature model(input_dict, t)
            input_dict: dict with 'x', optionally 'cond'
            t_start: starting diffusion timestep
            t_end: ending timestep (default sde.t_bound)
            n_steps, dt: passed to schedule
            noise: optional external noise (for SDE)
            e: optional custom diffusion coeff callable
            debug: bool, record xlist for visualization
            desc: str, tqdm description
            clamp_range: tuple, clamp sample after each step
        Returns:
            input_dict (updated)
        """
        sde = self.sde
        solver = self.solver
        guidance = self.guidance

        model = sde.tots(model)
        input_dict['x'] = sde.tots(input_dict['x'])
        if 'cond' in input_dict:
            input_dict['cond'] = sde.tots(input_dict['cond'])

        ts = self.schedule.make(sde, t_start=t_start, t_end=t_end,
                                n_steps=n_steps, dt=dt)
        if len(ts) < 2:
            return input_dict

        if hasattr(solver, 'reset'):
            solver.reset()

        # temporarily override sde.g for custom e (compatibility)
        orig_g = sde.g
        if e is not None:
            sde.g = lambda t: e(t)

        desc = desc or f"{solver.name} ({str(sde.dtype).split('.')[-1]})"
        pbar = tqdm(total=len(ts) - 1, desc=desc)
        xlist = [] if debug else None

        needs_grad = not isinstance(guidance, NoGuidance)

        for i in range(len(ts) - 1):
            t_cur = ts[i]
            t_next = ts[i + 1]

            def _step():
                x_cur = input_dict['x']
                if needs_grad:
                    x_cur = x_cur.detach().requires_grad_(True)
                    input_dict['x'] = x_cur

                with torch.autocast(device_type=sde.device.type, dtype=sde.infer_dtype):
                    predictor = model(input_dict, t_cur)

                prediction = Prediction(predictor, sde, x_cur, t_cur)
                guided = guidance.apply(prediction, x_cur, t_cur, sde)

                if (guided.x0_override is not None
                        and guided.pred_delta is not None):
                    raise ValueError(
                        "Guidance must return either x0_override or pred_delta, "
                        "not both"
                    )
                if guided.x0_override is not None:
                    prediction.override_x0(guided.x0_override)

                if guided.pred_delta is not None:
                    corrected_score = prediction.score() + guided.pred_delta
                    prediction.override(corrected_score, 'score')

                # model_fn for solvers that need intermediate evaluations (e.g. DPMSolver2S)
                # Returns a Prediction object so that pred_delta (SAIP correction)
                # is also applied to the midpoint evaluation.
                def model_fn(x_mid, t_mid):
                    d = dict(input_dict)
                    d['x'] = x_mid
                    with torch.autocast(device_type=sde.device.type, dtype=sde.infer_dtype):
                        predictor_mid = model(d, t_mid)
                    prediction_mid = Prediction(predictor_mid, sde, x_mid, t_mid)
                    if guided.pred_delta is not None:
                        prediction_mid.override(
                            prediction_mid.score() + guided.pred_delta,
                            'score',
                        )
                    return prediction_mid

                with torch.autocast(device_type=sde.device.type, dtype=sde.infer_dtype):
                    next_sample = solver.step(prediction, x_cur, t_cur, t_next, sde, model_fn=model_fn)

                if guided.sample_delta is not None:
                    next_sample = next_sample + guided.sample_delta

                if self.projector is not None:
                    next_sample = self.projector.project(next_sample, input_dict, t_cur, t_next, sde)

                if clamp_range is not None:
                    next_sample = next_sample.clamp(*clamp_range)

                input_dict['x'] = next_sample.detach() if needs_grad else next_sample

            if needs_grad:
                with torch.enable_grad():
                    _step()
            else:
                with torch.no_grad():
                    _step()

            if pbar.n % 10 == 0:
                pbar.set_postfix({'t': f'{t_next.item():.4f}'})
            pbar.update(1)

            if debug:
                xlist.append(input_dict['x'][0, 0].clone().cpu())

        pbar.close()
        if e is not None:
            sde.g = orig_g
        if debug and xlist:
            see(torch.stack(xlist, dim=0))
        return input_dict


# =========================================================================
# SDE — 兼容层 (保留全部旧 API, 内部优先使用新架构)
# =========================================================================

class SDE(qc_of_input):
    """SDE 扩散模型推理框架 v2.

    相比 v1 (gsj_diffusion.py), 内部引入 Solver/Guidance/Schedule 解耦架构,
    但保留所有公共方法签名, 现有脚本无需修改即可使用.

    新增推荐 API:
        sde.sample(model, input_dict, solver=DPMSolver2M(), schedule=LogSNRSchedule(50))
        sde.sample(model, input_dict, solver=DPMSolver2M(), guidance=DPSGuidance(y, mask))
    """
    def __init__(self, device=torch.device('cpu'), scheduler=None,
                 pred_type='ortho', ODE_V_type='score', dtype=torch.float32,
                 dps_grad_mode='l2sq', infer_dtype=torch.bfloat16):
        super().__init__(device, dtype=dtype)
        self.t_bound = self.tots(1e-4)
        self.pred_type = pred_type
        self.ODE_V_type = ODE_V_type
        self.dps_grad_mode = dps_grad_mode
        self.infer_dtype = infer_dtype if infer_dtype is not None else dtype
        self.dps_loss_reduction = 'sum'
        self.dps_loss_monitor = False
        self.dps_loss_monitor_interval = 10
        assert pred_type in ['noise', 'v', 'x0', 'ortho', 'score']
        assert dps_grad_mode in ['l2sq', 'l2norm']

        if scheduler is None:
            scheduler = CosineScheduler(device=device, dtype=dtype, target_type=pred_type)
        self.scheduler = scheduler
        self.scheduler.device = self.device
        self.scheduler.dtype = self.dtype
        self.scheduler.target_type = self.pred_type

        self.alpha = self.scheduler.alpha
        self.sigma = self.scheduler.sigma
        self.dalpha = self.scheduler.dalpha
        self.dsigma = self.scheduler.dsigma
        self.lamda = self.scheduler.logsnr
        self.f = self.scheduler.drift_coeff
        self.g = lambda t: self.scheduler.diffusion_coeff(t)

        self._bind_converter()

    def _bind_converter(self):
        p = self.pred_type
        if p == 'noise':
            def _to_x0_noise(pred, a, s, da, ds, x):
                return (x - s * pred) / a, pred
        elif p == 'x0':
            def _to_x0_noise(pred, a, s, da, ds, x):
                return pred, (x - a * pred) / s.clamp_min(5e-2)
        elif p == 'ortho':
            def _to_x0_noise(pred, a, s, da, ds, x):
                x0 = a * x - s * pred
                return x0, (x - a * x0) / s.clamp_min(5e-2)
        elif p == 'score':
            def _to_x0_noise(pred, a, s, da, ds, x):
                noise = -s * pred
                return (x - s * noise) / a, noise
        elif p == 'v':
            def _to_x0_noise(pred, a, s, da, ds, x):
                denom = da - ds * a / s
                x0 = (pred - ds * x / s) / denom
                noise = (da * x / a - pred) / (da * s / a - ds)
                return x0, noise
        else:
            def _to_x0_noise(pred, a, s, da, ds, x):
                raise ValueError(f"Unknown pred_type: {p}")
        self._to_x0_noise = _to_x0_noise

    def beta(self, t):
        return self.scheduler.beta(t)

    def check_derivatives(self, t=0.5):
        dalpha_t = self.dalpha(t)
        dsigma_t = self.dsigma(t)
        def nd(func, t, eps=1e-5):
            return (func(t + eps) - func(t - eps)) / (2 * eps)
        print(f"t: {t:.2f}")
        print(f"Numeric dalpha: {nd(self.alpha, t).item():.6f}, Analytical: {dalpha_t.item():.6f}")
        print(f"Numeric dsigma: {nd(self.sigma, t).item():.6f}, Analytical: {dsigma_t.item():.6f}")

    def noisify(self, x0, t, noise=None):
        x0, t = self.tots(x0, t)
        if noise is None:
            noise = torch.randn_like(x0)
        xt = self.alpha(t) * x0 + self.sigma(t) * noise
        if self.pred_type == 'noise':
            return xt, noise
        elif self.pred_type == 'ortho':
            return xt, self.alpha(t) * noise - self.sigma(t) * x0
        elif self.pred_type == 'x0':
            return xt, x0
        elif self.pred_type == 'score':
            return xt, -noise / self.sigma(t)
        elif self.pred_type == 'v':
            return xt, self.dalpha(t) * x0 + self.dsigma(t) * noise

    def converter(self, predictor, t, x_t, pred_type=None, target_type=None):
        if target_type is None:
            raise ValueError("target_type must be specified")
        if pred_type is None:
            pred_type = self.pred_type
        if pred_type == target_type:
            return predictor
        predictor, x_t, t = self.tots(predictor, x_t, t)
        alpha_t = self.alpha(t)
        sigma_t = self.sigma(t)
        if pred_type == 'x0' and target_type == 'v-jit':
            return (predictor - x_t) / sigma_t.clamp_min(5e-2)
        if pred_type != self.pred_type:
            if pred_type == 'noise':
                noise = predictor
                x0 = (x_t - sigma_t * noise) / alpha_t
            elif pred_type == 'x0':
                x0 = predictor
                noise = (x_t - alpha_t * x0) / sigma_t.clamp_min(5e-2)
            elif pred_type == 'ortho':
                x0 = alpha_t * x_t - sigma_t * predictor
                noise = (x_t - alpha_t * x0) / sigma_t.clamp_min(5e-2)
            elif pred_type == 'score':
                noise = -sigma_t * predictor
                x0 = (x_t - sigma_t * noise) / alpha_t
            elif pred_type == 'v':
                dsigma_t = self.dsigma(t)
                dalpha_t = self.dalpha(t)
                x0 = (predictor - dsigma_t * x_t / sigma_t) / (dalpha_t - dsigma_t * alpha_t / sigma_t)
                noise = (dalpha_t * x_t / alpha_t - predictor) / (dalpha_t * sigma_t / alpha_t - dsigma_t)
            else:
                raise ValueError(f"Unknown pred_type: {pred_type}")
        else:
            dalpha_t = self.dalpha(t)
            dsigma_t = self.dsigma(t)
            x0, noise = self._to_x0_noise(predictor, alpha_t, sigma_t, dalpha_t, dsigma_t, x_t)
        if target_type == 'noise': return noise
        if target_type == 'x0': return x0
        if target_type == 'ortho': return alpha_t * noise - sigma_t * x0
        if target_type == 'score': return -noise / sigma_t
        if target_type == 'v': return self.dalpha(t) * x0 + self.dsigma(t) * noise
        raise ValueError(f"Unknown target_type: {target_type}")

    def ODE_V(self, x, t, predictor, score):
        if self.ODE_V_type == 'v':
            return self.converter(predictor, t, x, target_type='v')
        elif self.ODE_V_type == 'v-jit':
            return self.converter(predictor, t, x, target_type='v-jit')
        else:
            return self.f(t) * x - 0.5 * self.g(t)**2 * score

    @torch.no_grad()
    def model_predict(self, model, input_dict, t):
        model = self.tots(model)
        model.eval()
        t = self.tots(t)
        input_dict['x'] = self.tots(input_dict['x'])
        if 'cond' in input_dict: input_dict['cond'] = self.tots(input_dict['cond'])
        return model(input_dict, t).squeeze().cpu().detach().numpy()

    # -----------------------------------------------------------------
    # SAIP
    # -----------------------------------------------------------------
    def compute_saip_s(self, prior_score, posterior_score):
        B = prior_score.shape[0]
        prior_flat = prior_score.reshape(B, -1).float()
        posterior_flat = posterior_score.reshape(B, -1).float()
        dot = (posterior_flat * prior_flat).sum(dim=1)
        norm_sq = (prior_flat * prior_flat).sum(dim=1)
        s = dot / norm_sq.clamp_min(1e-12)
        return s.view(B, 1, 1, 1).to(prior_score.dtype)

    def apply_saip_correction(self, prior_score, posterior_score, guidance):
        s = self.compute_saip_s(prior_score, posterior_score)
        correction = (s - 1) * (1 - guidance) * prior_score
        return correction, s

    # -----------------------------------------------------------------
    # DPS helpers
    # -----------------------------------------------------------------
    def _check_nan_in_y(self, y, y_mask, context=""):
        y_nan_mask = torch.isnan(y)
        if not y_nan_mask.any():
            return y
        nan_not_masked = y_nan_mask & (y_mask > 0)
        if nan_not_masked.any():
            nan_count = nan_not_masked.sum().item()
            logger.error(
                f"{context}: y contains {nan_count} NaN values at positions where y_mask > 0. "
                f"Please check your input data."
            )
            sys.exit(1)
        else:
            logger.warning(
                f"{context}: y contains {y_nan_mask.sum().item()} NaN values, all covered by mask=0. "
                f"Replacing with 0."
            )
            return torch.nan_to_num(y, nan=0.0)

    def dps_grad(self, input_dict, t, model, y, y_mask, smooth=False):
        if smooth: y_mask = self.smooth_mask_inward(y_mask)
        with torch.enable_grad():
            x_grad = input_dict['x'].detach().requires_grad_(True)
            d = dict(input_dict)
            d['x'] = x_grad
            with torch.autocast(device_type=self.device.type, dtype=self.infer_dtype):
                predictor = model(d, t)
                x0 = self.converter(predictor, t, x_grad, target_type='x0')
            diff = (x0.float() - y.float()) * y_mask.float()
            if self.dps_grad_mode == 'l2sq':
                loss = (diff * diff).sum(dtype=torch.float32)
                loss = _reduce_dps_loss(loss, y_mask, self)
            else:
                loss = torch.linalg.norm(diff.float())
            grad = torch.autograd.grad(loss, x_grad)[0]
            return grad.detach()

    def dps_grad_multi(self, input_dict, t, model, conditions, smooth=False):
        total = 0
        for y, y_mask, guidance in conditions:
            total = total + guidance * self.dps_grad(input_dict, t, model, y, y_mask, smooth)
        return total

    def _dps_grad_and_predictor(self, input_dict, t, model, y, y_mask, smooth=False):
        if smooth: y_mask = self.smooth_mask_inward(y_mask)
        with torch.enable_grad():
            x_grad = input_dict['x'].detach().requires_grad_(True)
            d = dict(input_dict)
            d['x'] = x_grad
            with torch.autocast(device_type=self.device.type, dtype=self.infer_dtype):
                predictor = model(d, t)
                x0 = self.converter(predictor, t, x_grad, target_type='x0')
                diff = (x0.float() - y.float()) * y_mask.float()
            if self.dps_grad_mode == 'l2sq':
                loss = (diff * diff).sum(dtype=torch.float32)
                loss = _reduce_dps_loss(loss, y_mask, self)
            else:
                loss = torch.linalg.norm(diff.float())
            grad = torch.autograd.grad(loss, x_grad)[0]
        return predictor.detach(), grad.detach()

    def _dps_grad_multi_and_predictor(self, input_dict, t, model, conditions, smooth=False):
        with torch.enable_grad():
            x_grad = input_dict['x'].detach().requires_grad_(True)
            d = dict(input_dict)
            d['x'] = x_grad
            with torch.autocast(device_type=self.device.type, dtype=self.infer_dtype):
                predictor = model(d, t)
                x0 = self.converter(predictor, t, x_grad, target_type='x0')
            x0_f = x0.float()
            total_loss = 0.0
            for y, y_mask, guidance in conditions:
                m = self.smooth_mask_inward(y_mask) if smooth else y_mask
                diff = (x0_f - y.float()) * m.float()
                if self.dps_grad_mode == 'l2sq':
                    loss = (diff * diff).sum(dtype=torch.float32)
                    loss = _reduce_dps_loss(loss, m, self)
                else:
                    loss = torch.linalg.norm(diff.float())
                total_loss = total_loss + guidance * loss
            grad = torch.autograd.grad(total_loss, x_grad)[0]
        return predictor.detach(), grad.detach()

    def _tots_conditions(self, conditions):
        out = []
        for cond in conditions:
            y, m, g = cond[:3]
            y_t, m_t = self.tots(y, m)
            extras = []
            for x in cond[3:]:
                if x is None or isinstance(x, str):
                    extras.append(x)
                else:
                    extras.append(self.tots(x))
            extras = tuple(extras)
            out.append((y_t, m_t, g, *extras))
        return out

    # -----------------------------------------------------------------
    # 新 API: sample (解耦入口)
    # -----------------------------------------------------------------
    def sample(self, model, input_dict, solver=None, schedule=None,
               guidance=None, projector=None, t_start=1.0, t_end=None, n_steps=None, dt=None,
               noise=None, e=None, debug=False, desc=None, clamp_range=(-20., 20.)):
        """统一采样入口 (新架构).

        Args:
            solver: Solver instance (default DPMSolver2M)
            schedule: TimestepSchedule instance (default LogSNRSchedule(50))
            guidance: Guidance instance (default NoGuidance)
            projector: Projector instance (default NoProjector)
            e: optional custom diffusion coeff callable
            ... (其余同 Sampler.sample)
        """
        if solver is None:
            solver = DPMSolver2M()
        if schedule is None:
            schedule = LogSNRSchedule(n_steps=50)
        sampler = Sampler(self, solver, schedule, guidance, projector)
        return sampler.sample(model, input_dict, t_start=t_start, t_end=t_end,
                              n_steps=n_steps, dt=dt, noise=noise, e=e, debug=debug,
                              desc=desc, clamp_range=clamp_range)

    # -----------------------------------------------------------------
    # Integrators (兼容层: 完整循环方法转发到新架构)
    # -----------------------------------------------------------------

    def single_ODE_DPM1(self, model, input_dict, t, dt, tots_opt=True):
        model.eval()
        if tots_opt:
            model, t, dt = self.tots(model, t, dt)
            input_dict['x'] = self.tots(input_dict['x'])
            if 'cond' in input_dict:
                input_dict['cond'] = self.tots(input_dict['cond'])
        x = input_dict['x']
        with torch.no_grad():
            with torch.autocast(device_type=self.device.type, dtype=self.infer_dtype):
                dt_ = dt if t - dt >= self.t_bound else t - self.t_bound
                t_next = t - dt_
                if t_next <= self.t_bound:
                    return input_dict
                predictor = model(input_dict, t)
                score = self.converter(predictor, t, x, target_type='score')
                if self.ODE_V_type == 'v':
                    x = x - dt_ * self.ODE_V(x, t, predictor, score)
                else:
                    d_lambda = (self.lamda(t_next) - self.lamda(t)) / 2
                    x = (self.alpha(t_next) / self.alpha(t) * x +
                         self.sigma(t_next) * self.sigma(t) * (torch.exp(d_lambda) - 1) * score)
                x = x.clamp(-20., 20.)
        input_dict['x'] = x
        return input_dict

    @torch.no_grad()
    def ODE_DPM1(self, model, input_dict, t=1.0, dt=1e-2, debug=False):
        return self.sample(model, input_dict,
                           solver=DPMSolver1(),
                           schedule=UniformTSchedule(dt=dt),
                           t_start=t, dt=dt, debug=debug,
                           desc='ODE-DPM1')

    def single_SDE_Euler(self, model, input_dict, t, dt, noise=None, tots_opt=True, e=None):
        model.eval()
        if tots_opt:
            model, t, dt = self.tots(model, t, dt)
            input_dict['x'] = self.tots(input_dict['x'])
            if 'cond' in input_dict:
                input_dict['cond'] = self.tots(input_dict['cond'])
        x = input_dict['x']
        with torch.no_grad():
            with torch.autocast(device_type=self.device.type, dtype=self.infer_dtype):
                dt_ = dt if t - dt >= 0 else t
                predictor = model(input_dict, t)
                if noise is None:
                    noise = self.tots(torch.randn_like(x))
                else:
                    noise = self.tots(noise)
                score = self.converter(predictor, t, x, target_type='score')
                v = self.ODE_V(x, t, predictor, score)
                g_val = self.g(t) if e is None else e(t)
                g_coeff = g_val
                half_g2 = 0.5 * g_val ** 2
                x = x - dt_ * v + dt_ * half_g2 * score + g_coeff * torch.sqrt(dt_) * noise
        input_dict['x'] = x
        return input_dict

    @torch.no_grad()
    def SDE_Euler(self, model, input_dict, t=1.0, dt=1e-3, n_steps=None, e=None, debug=False):
        """SDE Euler 采样.
        
        Args:
            n_steps: 如果传入, 使用 LogSNRSchedule(n_steps) 在 logSNR 空间均匀选点,
                     覆盖 dt 参数.
        """
        if n_steps is not None:
            schedule = LogSNRSchedule(n_steps=n_steps)
        else:
            schedule = UniformTSchedule(dt=dt)
        return self.sample(model, input_dict,
                           solver=EulerSolver(stochastic=True, e=e),
                           schedule=schedule,
                           t_start=t, dt=dt, e=e, debug=debug,
                           desc='SDE-Euler')

    @torch.no_grad()
    def SDEdit(self, model, x0, n, t_sweat, dt=1e-3, collate_fn=None, e=None, debug=False, return_mean=True):
        def _default_collate(batch_list):
            if len(batch_list) == 0:
                return {}
            result = {}
            keys = batch_list[0].keys()
            for key in keys:
                values = [sample[key] for sample in batch_list]
                if all(v is None for v in values):
                    result[key] = None
                    continue
                if isinstance(values[0], np.ndarray):
                    v0 = values[0]
                    if v0.ndim >= 1 and v0.shape[0] == 1:
                        values = [vv.squeeze(0) for vv in values]
                    result[key] = np.stack(values, axis=0)
                elif isinstance(values[0], torch.Tensor):
                    v0 = values[0]
                    if v0.ndim >= 1 and v0.shape[0] == 1:
                        values = [vv.squeeze(0) for vv in values]
                    result[key] = torch.stack(values, axis=0)
                else:
                    result[key] = values
            return result

        _collate = collate_fn if collate_fn is not None else _default_collate
        batch_list = [x0 for _ in range(n)]
        x00 = _collate(batch_list)
        xt = {k: v.copy() if hasattr(v, 'copy') else v for k, v in x00.items()}
        xt['x'] = self.noisify(x00['x'], t_sweat)[0]
        results = []
        total_steps = int(self.tots(t_sweat).item() / self.tots(dt).item())
        pbar = tqdm(total=n, desc=f'SDEdit (n={n}, steps~={total_steps})')
        for i in range(n):
            single_dict = {}
            for key, val in xt.items():
                if isinstance(val, (np.ndarray, torch.Tensor)):
                    single_dict[key] = val[i:i+1]
                elif isinstance(val, list):
                    single_dict[key] = val[i]
                else:
                    single_dict[key] = val
            denoised = self.SDE_Euler(model, single_dict, t_sweat, dt, e=e, debug=debug)
            results.append(denoised)
            pbar.update(1)
        pbar.close()
        out = _collate(results)
        if return_mean:
            for key, val in out.items():
                if isinstance(val, torch.Tensor):
                    out[key] = val.mean(dim=0, keepdim=True)
                elif isinstance(val, np.ndarray):
                    out[key] = val.mean(axis=0, keepdims=True)
        return out

    # --- ODE DPM1 + DPS (兼容层) ---

    def single_ODE_DPM1_DPS(self, model, input_dict, t, dt, y, y_mask, guidance=0.5, tots_opt=True):
        model.eval()
        if tots_opt:
            model, t, dt, y, y_mask = self.tots(model, t, dt, y, y_mask)
            input_dict['x'] = self.tots(input_dict['x'])
            if 'cond' in input_dict:
                input_dict['cond'] = self.tots(input_dict['cond'])
        x = input_dict['x']
        dt_ = dt if t - dt >= 0 else t
        tnext = t - dt_
        predictor, dps_grad_val = self._dps_grad_and_predictor(input_dict, t, model, y, y_mask)
        with torch.no_grad():
            with torch.autocast(device_type=self.device.type, dtype=self.infer_dtype):
                score = self.converter(predictor, t, x, target_type='score')
                if self.ODE_V_type == 'v':
                    x = x - dt_ * self.ODE_V(x, t, predictor, score) - guidance * dps_grad_val
                else:
                    d_lambda = (self.lamda(tnext) - self.lamda(t)) / 2
                    x = (self.alpha(tnext) / self.alpha(t) * x +
                         self.sigma(tnext) * self.sigma(t) * (torch.exp(d_lambda) - 1) * score - guidance * dps_grad_val)
        input_dict['x'] = x
        return input_dict

    @torch.no_grad()
    def ODE_DPM1_DPS(self, model, input_dict, t, dt, y, y_mask, guidance=0.5, debug=False):
        model, t, dt, y, y_mask = self.tots(model, t, dt, y, y_mask)
        input_dict['x'] = self.tots(input_dict['x'])
        if 'cond' in input_dict:
            input_dict['cond'] = self.tots(input_dict['cond'])
        y = self._check_nan_in_y(y, y_mask, context="ODE_DPM1_DPS")
        return self.sample(model, input_dict,
                           solver=DPMSolver1(),
                           schedule=UniformTSchedule(dt=dt),
                           guidance=DPSGuidance(y, y_mask, guidance),
                           t_start=t, dt=dt, debug=debug,
                           desc='ODE-DPM1-DPS')

    @torch.no_grad()
    def ODE_DPM1_DPS_SAIP(self, model, input_dict, t, dt, y, y_mask, guidance=0.5, debug=False):
        model, t, dt, y, y_mask = self.tots(model, t, dt, y, y_mask)
        input_dict['x'] = self.tots(input_dict['x'])
        if 'cond' in input_dict:
            input_dict['cond'] = self.tots(input_dict['cond'])
        y = self._check_nan_in_y(y, y_mask, context="ODE_DPM1_DPS_SAIP")
        return self.sample(model, input_dict,
                           solver=DPMSolver1(),
                           schedule=UniformTSchedule(dt=dt),
                           guidance=DPS_SAIP_Guidance(y, y_mask, guidance),
                           t_start=t, dt=dt, debug=debug,
                           desc='ODE-DPM1-DPS-SAIP')

    @torch.no_grad()
    def ODE_DPM1_DPS_multi(self, model, input_dict, t, dt, conditions, debug=False):
        model, t, dt = self.tots(model, t, dt)
        input_dict['x'] = self.tots(input_dict['x'])
        if 'cond' in input_dict:
            input_dict['cond'] = self.tots(input_dict['cond'])
        conditions = self._tots_conditions(conditions)
        conditions = [(self._check_nan_in_y(y, m, context="ODE_DPM1_DPS_multi"), m, g) for y, m, g in conditions]
        return self.sample(model, input_dict,
                           solver=DPMSolver1(),
                           schedule=UniformTSchedule(dt=dt),
                           guidance=MultiDPSGuidance(conditions),
                           t_start=t, dt=dt, debug=debug,
                           desc='ODE-DPM1-DPS-multi')

    @torch.no_grad()
    def ODE_DPM1_DPS_two_stage(self, model, input_dict, t, dt,
                                cond_bg, cond_obs, t_switch=0.5,
                                debug=False):
        model, t, dt = self.tots(model, t, dt)
        input_dict['x'] = self.tots(input_dict['x'])
        if 'cond' in input_dict:
            input_dict['cond'] = self.tots(input_dict['cond'])
        y_bg, m_bg, g_bg = cond_bg
        y_obs, m_obs, g_obs = cond_obs
        y_bg, m_bg = self.tots(y_bg, m_bg)
        y_obs, m_obs = self.tots(y_obs, m_obs)
        y_bg = self._check_nan_in_y(y_bg, m_bg, context="ODE_DPM1_DPS_two_stage_bg")
        y_obs = self._check_nan_in_y(y_obs, m_obs, context="ODE_DPM1_DPS_two_stage_obs")
        g_bg = self.tots(g_bg)[0] if not isinstance(g_bg, torch.Tensor) else g_bg
        g_obs = self.tots(g_obs)[0] if not isinstance(g_obs, torch.Tensor) else g_obs

        total_steps = int(t / dt)
        pbar = tqdm(range(total_steps), desc='ODE-DPM1-DPS-two-stage')
        if debug: xlist = []
        while t > self.t_bound:
            if t > t_switch:
                input_dict = self.single_ODE_DPM1_DPS(
                    model, input_dict, t, dt, y_bg, m_bg, g_bg, tots_opt=False
                )
            else:
                input_dict = self.single_ODE_DPM1_DPS(
                    model, input_dict, t, dt, y_obs, m_obs, g_obs, tots_opt=False
                )
            t = t - dt
            stage = "BG" if t > t_switch else "OBS"
            if pbar.n % 10 == 0:
                pbar.set_postfix({'t': f'{t.item():.4f}', 'stage': stage})
            pbar.update(1)
            if debug: xlist.append(input_dict['x'][0, 0].clone().cpu())
        pbar.close()
        if debug:
            see(torch.stack(xlist, dim=0))
        return input_dict

    # --- SDE Euler + DPS (兼容层) ---

    def single_SDE_Euler_DPS(self, model, input_dict, t, dt, y, y_mask, guidance=0.5, noise=None, tots_opt=True, e=None):
        model.eval()
        if tots_opt:
            model, t, dt, y, y_mask = self.tots(model, t, dt, y, y_mask)
            input_dict['x'] = self.tots(input_dict['x'])
            if 'cond' in input_dict:
                input_dict['cond'] = self.tots(input_dict['cond'])
        x = input_dict['x']
        dt_ = dt if t - dt >= 0 else t
        predictor, dps_grad_val = self._dps_grad_and_predictor(input_dict, t, model, y, y_mask)
        with torch.no_grad():
            with torch.autocast(device_type=self.device.type, dtype=self.infer_dtype):
                if noise is None:
                    noise = self.tots(torch.randn_like(x))
                else:
                    noise = self.tots(noise)
                score = self.converter(predictor, t, x, target_type='score')
                v = self.ODE_V(x, t, predictor, score)
                g_val = self.g(t) if e is None else e(t)
                g_coeff = g_val
                half_g2 = 0.5 * g_val ** 2
                x = x - dt_ * v + dt_ * half_g2 * score + g_coeff * torch.sqrt(dt_) * noise - guidance * dps_grad_val
        input_dict['x'] = x
        return input_dict

    @torch.no_grad()
    def SDE_Euler_DPS(self, model, input_dict, t, dt, y, y_mask, guidance=0.5, noise=None, e=None, debug=False):
        model, t, dt, y, y_mask = self.tots(model, t, dt, y, y_mask)
        input_dict['x'] = self.tots(input_dict['x'])
        if 'cond' in input_dict:
            input_dict['cond'] = self.tots(input_dict['cond'])
        y = self._check_nan_in_y(y, y_mask, context="SDE_Euler_DPS")
        return self.sample(model, input_dict,
                           solver=EulerSolver(stochastic=True, e=e),
                           schedule=UniformTSchedule(dt=dt),
                           guidance=DPSGuidance(y, y_mask, guidance),
                           t_start=t, dt=dt, e=e, debug=debug,
                           desc='SDE-Euler-DPS')

    @torch.no_grad()
    def SDE_Euler_DPS_SAIP(self, model, input_dict, t, dt, y, y_mask, guidance=0.5, noise=None, e=None, debug=False):
        model, t, dt, y, y_mask = self.tots(model, t, dt, y, y_mask)
        input_dict['x'] = self.tots(input_dict['x'])
        if 'cond' in input_dict:
            input_dict['cond'] = self.tots(input_dict['cond'])
        y = self._check_nan_in_y(y, y_mask, context="SDE_Euler_DPS_SAIP")
        return self.sample(model, input_dict,
                           solver=EulerSolver(stochastic=True, e=e),
                           schedule=UniformTSchedule(dt=dt),
                           guidance=DPS_SAIP_Guidance(y, y_mask, guidance),
                           t_start=t, dt=dt, e=e, debug=debug,
                           desc='SDE-Euler-DPS-SAIP')

    @torch.no_grad()
    def SDE_Euler_DPS_multi(self, model, input_dict, t, dt, conditions, noise=None, e=None, debug=False):
        model, t, dt = self.tots(model, t, dt)
        input_dict['x'] = self.tots(input_dict['x'])
        if 'cond' in input_dict:
            input_dict['cond'] = self.tots(input_dict['cond'])
        conditions = self._tots_conditions(conditions)
        conditions = [(self._check_nan_in_y(y, m, context="SDE_Euler_DPS_multi"), m, g) for y, m, g in conditions]
        return self.sample(model, input_dict,
                           solver=EulerSolver(stochastic=True, e=e),
                           schedule=UniformTSchedule(dt=dt),
                           guidance=MultiDPSGuidance(conditions),
                           t_start=t, dt=dt, e=e, debug=debug,
                           desc='SDE-Euler-DPS-multi')

    @torch.no_grad()
    def SDE_Euler_DPS_two_stage(self, model, input_dict, t, dt,
                                cond_bg, cond_obs, t_switch=0.5,
                                noise=None, e=None, debug=False):
        model, t, dt = self.tots(model, t, dt)
        input_dict['x'] = self.tots(input_dict['x'])
        if 'cond' in input_dict:
            input_dict['cond'] = self.tots(input_dict['cond'])
        y_bg, m_bg, g_bg = cond_bg
        y_obs, m_obs, g_obs = cond_obs
        y_bg, m_bg = self.tots(y_bg, m_bg)
        y_obs, m_obs = self.tots(y_obs, m_obs)
        y_bg = self._check_nan_in_y(y_bg, m_bg, context="SDE_Euler_DPS_two_stage_bg")
        y_obs = self._check_nan_in_y(y_obs, m_obs, context="SDE_Euler_DPS_two_stage_obs")
        g_bg = self.tots(g_bg)[0] if not isinstance(g_bg, torch.Tensor) else g_bg
        g_obs = self.tots(g_obs)[0] if not isinstance(g_obs, torch.Tensor) else g_obs

        total_steps = int(t / dt)
        pbar = tqdm(range(total_steps), desc='SDE-Euler-DPS-two-stage')
        if debug: xlist = []
        while t > self.t_bound:
            if t > t_switch:
                input_dict = self.single_SDE_Euler_DPS(
                    model, input_dict, t, dt, y_bg, m_bg, g_bg,
                    noise=noise, tots_opt=False, e=e
                )
            else:
                input_dict = self.single_SDE_Euler_DPS(
                    model, input_dict, t, dt, y_obs, m_obs, g_obs,
                    noise=noise, tots_opt=False, e=e
                )
            t = t - dt
            stage = "BG" if t > t_switch else "OBS"
            if pbar.n % 10 == 0:
                pbar.set_postfix({'t': f'{t.item():.4f}', 'stage': stage})
            pbar.update(1)
            if debug: xlist.append(input_dict['x'][0, 0].clone().cpu())
        pbar.close()
        if debug:
            see(torch.stack(xlist, dim=0))
        return input_dict

    # -----------------------------------------------------------------
    # Repaint (硬替换背景场)
    # -----------------------------------------------------------------

    def _apply_repaint(self, x, x_bg, bg_mask, t, t_stop=None):
        if x_bg is None or bg_mask is None:
            return x
        if t <= self.t_bound:
            return x
        if t_stop is not None and t <= t_stop:
            return x
        x_bg_noisy, _ = self.noisify(x_bg, t)
        return bg_mask * x_bg_noisy + (1 - bg_mask) * x

    def single_ODE_DPM1_DPS_repaint(self, model, input_dict, t, dt, y, y_mask, guidance=0.5,
                                     x_bg=None, bg_mask=None, repaint_stop_t=None, tots_opt=True):
        model.eval()
        if tots_opt:
            model, t, dt, y, y_mask = self.tots(model, t, dt, y, y_mask)
            input_dict['x'] = self.tots(input_dict['x'])
            if 'cond' in input_dict:
                input_dict['cond'] = self.tots(input_dict['cond'])
            if x_bg is not None: x_bg = self.tots(x_bg)
            if bg_mask is not None: bg_mask = self.tots(bg_mask)
        x = input_dict['x']
        dt_ = dt if t - dt >= self.t_bound else t - self.t_bound
        tnext = t - dt_
        predictor, dps_grad_val = self._dps_grad_and_predictor(input_dict, t, model, y, y_mask)
        with torch.no_grad():
            with torch.autocast(device_type=self.device.type, dtype=self.infer_dtype):
                score = self.converter(predictor, t, x, target_type='score')
                if self.ODE_V_type == 'v':
                    x = x - dt_ * self.ODE_V(x, t, predictor, score) - guidance * dps_grad_val
                else:
                    d_lambda = (self.lamda(tnext) - self.lamda(t)) / 2
                    x = (self.alpha(tnext) / self.alpha(t) * x +
                         self.sigma(tnext) * self.sigma(t) * (torch.exp(d_lambda) - 1) * score - guidance * dps_grad_val)
        x = self._apply_repaint(x, x_bg, bg_mask, tnext, t_stop=repaint_stop_t)
        x = x.clamp(-20., 20.)
        input_dict['x'] = x
        return input_dict

    @torch.no_grad()
    def ODE_DPM1_DPS_repaint(self, model, input_dict, t, dt, y, y_mask, guidance=0.5,
                              x_bg=None, bg_mask=None, repaint_stop_t=None, debug=False):
        model, t, dt, y, y_mask = self.tots(model, t, dt, y, y_mask)
        input_dict['x'] = self.tots(input_dict['x'])
        if 'cond' in input_dict:
            input_dict['cond'] = self.tots(input_dict['cond'])
        if x_bg is not None: x_bg = self.tots(x_bg)
        if bg_mask is not None: bg_mask = self.tots(bg_mask)
        y = self._check_nan_in_y(y, y_mask, context="ODE_DPM1_DPS_repaint")
        return self.sample(model, input_dict,
                           solver=DPMSolver1(),
                           schedule=UniformTSchedule(dt=dt),
                           guidance=DPSGuidance(y, y_mask, guidance),
                           projector=RepaintProjector(x_bg, bg_mask, repaint_stop_t),
                           t_start=t, dt=dt, debug=debug,
                           desc='ODE-DPM1-DPS-repaint')

    def single_SDE_Euler_DPS_repaint(self, model, input_dict, t, dt, y, y_mask, guidance=0.5,
                                      x_bg=None, bg_mask=None, repaint_stop_t=None, noise=None, tots_opt=True, e=None):
        model.eval()
        if tots_opt:
            model, t, dt, y, y_mask = self.tots(model, t, dt, y, y_mask)
            input_dict['x'] = self.tots(input_dict['x'])
            if 'cond' in input_dict:
                input_dict['cond'] = self.tots(input_dict['cond'])
            if x_bg is not None: x_bg = self.tots(x_bg)
            if bg_mask is not None: bg_mask = self.tots(bg_mask)
        x = input_dict['x']
        dt_ = dt if t - dt >= 0 else t
        predictor, dps_grad_val = self._dps_grad_and_predictor(input_dict, t, model, y, y_mask)
        with torch.no_grad():
            with torch.autocast(device_type=self.device.type, dtype=self.infer_dtype):
                if noise is None: noise = self.tots(torch.randn_like(x))
                else: noise = self.tots(noise)
                score = self.converter(predictor, t, x, target_type='score')
                v = self.ODE_V(x, t, predictor, score)
                g_val = self.g(t) if e is None else e(t)
                g_coeff = g_val
                half_g2 = 0.5 * g_val ** 2
                x = x - dt_ * v + dt_ * half_g2 * score + g_coeff * torch.sqrt(dt_) * noise - guidance * dps_grad_val
        t_next = t - dt_
        x = self._apply_repaint(x, x_bg, bg_mask, t_next, t_stop=repaint_stop_t)
        x = x.clamp(-20., 20.)
        input_dict['x'] = x
        return input_dict

    @torch.no_grad()
    def SDE_Euler_DPS_repaint(self, model, input_dict, t, dt, y, y_mask, guidance=0.5,
                               x_bg=None, bg_mask=None, repaint_stop_t=None, noise=None, e=None, debug=False):
        model, t, dt, y, y_mask = self.tots(model, t, dt, y, y_mask)
        input_dict['x'] = self.tots(input_dict['x'])
        if 'cond' in input_dict:
            input_dict['cond'] = self.tots(input_dict['cond'])
        if x_bg is not None: x_bg = self.tots(x_bg)
        if bg_mask is not None: bg_mask = self.tots(bg_mask)
        y = self._check_nan_in_y(y, y_mask, context="SDE_Euler_DPS_repaint")
        return self.sample(model, input_dict,
                           solver=EulerSolver(stochastic=True, e=e),
                           schedule=UniformTSchedule(dt=dt),
                           guidance=DPSGuidance(y, y_mask, guidance),
                           projector=RepaintProjector(x_bg, bg_mask, repaint_stop_t),
                           t_start=t, dt=dt, e=e, debug=debug,
                           desc='SDE-Euler-DPS-repaint')

    # -----------------------------------------------------------------
    # RED-diff
    # -----------------------------------------------------------------

    def RED_diff(self, model, input_dict, y, y_mask, reg_weight=0.25, lr=0.05, L=500, mode='noise'):
        model.eval()
        model, y, y_mask = self.tots(model, y, y_mask)
        x0 = torch.ones_like(y).requires_grad_(True)
        opt = torch.optim.Adam([x0], lr=lr)
        for i in tqdm(range(L), desc='RED-diff'):
            opt.zero_grad()
            t = torch.rand(1).to(self.device)
            noise = torch.randn_like(x0)
            xt = self.alpha(t) * x0 + self.sigma(t) * noise
            input_dict['x'] = xt
            predictor = model(input_dict, t)
            obs_loss = torch.mean(((x0 - y) ** 2) * y_mask)
            if mode == 'x0':
                x0_pred = self.converter(predictor, t, xt, self.pred_type, target_type='x0')
                reg_loss = torch.mean((x0 - x0_pred).detach() * x0)
                loss = obs_loss + reg_weight * reg_loss
            elif mode == 'noise':
                noise_pred = self.converter(predictor, t, xt, self.pred_type, target_type='noise')
                reg_loss = torch.mean((noise_pred - noise).detach() * x0)
                loss = obs_loss + reg_weight * reg_loss * self.sigma(t) / self.alpha(t)
            loss.backward()
            opt.step()
        return x0

    def RED_diff2(self, model, input_dict, y, y_mask, reg_weight=0.25, lr=0.05, L=500):
        model, y, y_mask = self.tots(model, y, y_mask)
        for param in model.parameters():
            param.requires_grad = False
        mu = torch.zeros_like(y).requires_grad_(True)
        opt = torch.optim.Adam([mu], lr=lr)
        for i in tqdm(range(L), desc='RED-diff'):
            opt.zero_grad()
            t = torch.rand(1).to(self.device)
            noise = torch.randn_like(mu)
            xt = self.alpha(t) * mu + self.sigma(t) * noise
            input_dict['x'] = xt
            x0_pred = self.converter(model(input_dict, t), t, xt, pred_type=self.pred_type, target_type='x0')
            data_loss = torch.mean(((x0_pred - y) ** 2) * y_mask)
            reg_loss = torch.mean((x0_pred - mu) ** 2)
            loss = data_loss + reg_weight * reg_loss
            loss.backward()
            opt.step()
        return mu

    # -----------------------------------------------------------------
    # DMAP
    # -----------------------------------------------------------------

    def DMAP(self, model, input_dict, t, dt, y, y_mask, guidance=0.1, K=1, noise=None, e=None, debug=False, t_end=None):
        model, t, dt, y, y_mask = self.tots(model, t, dt, y, y_mask)
        input_dict['x'] = self.tots(input_dict['x'])
        if 'cond' in input_dict:
            input_dict['cond'] = self.tots(input_dict['cond'])
        y = self._check_nan_in_y(y, y_mask, context="DMAP")
        model.eval()
        d = input_dict['x'][0].numel()
        sqrt_d = math.sqrt(d)
        if t_end is not None:
            t_end = self.tots(t_end)
            total_steps = int((t - t_end) / dt)
        else:
            t_end = self.t_bound
            total_steps = int(t / dt)
        pbar = tqdm(total=total_steps, desc=f'DMAP (K={K})')
        if debug: xlist = []
        while t > t_end:
            x = input_dict['x']
            dt_ = dt if t - dt >= 0 else t
            tnext = t - dt_
            if K == 1:
                predictor, dps_g = self._dps_grad_and_predictor(input_dict, t, model, y, y_mask)
                dps_g = dps_g.float()
                with torch.no_grad():
                    with torch.autocast(device_type=self.device.type, dtype=self.infer_dtype):
                        noise_ = torch.randn_like(x) if noise is None else noise
                        score = self.converter(predictor, t, x, target_type='score')
                        v = self.ODE_V(x, t, predictor, score)
                        g_t = self.g(t) if e is None else e(t)
                        half_g2 = 0.5 * g_t ** 2
                        mu = x - dt_ * v + dt_ * half_g2 * score
                        x_prev = mu + g_t * torch.sqrt(dt_) * noise_
                    mu_f32 = mu.detach().float()
                    sphere_radius = (g_t * torch.sqrt(dt_) * sqrt_d).float()
                x_cur = x_prev.detach().float()
                x_cur = (x_cur - guidance * dps_g).detach()
                delta = x_cur - mu_f32
                norm = torch.linalg.norm(delta.view(delta.shape[0], -1), dim=1).view(-1, 1, 1, 1).clamp_min(1e-8)
                x_cur = mu_f32 + sphere_radius * delta / norm
            else:
                with torch.no_grad():
                    with torch.autocast(device_type=self.device.type, dtype=self.infer_dtype):
                        noise_ = torch.randn_like(x) if noise is None else noise
                        predictor = model(input_dict, t)
                        score = self.converter(predictor, t, x, target_type='score')
                        v = self.ODE_V(x, t, predictor, score)
                        g_t = self.g(t) if e is None else e(t)
                        half_g2 = 0.5 * g_t ** 2
                        mu = x - dt_ * v + dt_ * half_g2 * score
                        x_prev = mu + g_t * torch.sqrt(dt_) * noise_
                    mu_f32 = mu.detach().float()
                    sphere_radius = (g_t * torch.sqrt(dt_) * sqrt_d).float()
                x_cur = x_prev.detach().float()
                for _ in range(K):
                    input_dict['x'] = x_cur.to(self.dtype)
                    dps_g = self.dps_grad(input_dict, tnext, model, y, y_mask).float()
                    x_cur = (x_cur - guidance * dps_g).detach()
                    delta = x_cur - mu_f32
                    norm = torch.linalg.norm(delta.view(delta.shape[0], -1), dim=1).view(-1, 1, 1, 1).clamp_min(1e-8)
                    x_cur = mu_f32 + sphere_radius * delta / norm
            input_dict['x'] = x_cur.to(self.dtype)
            t = tnext
            if pbar.n % 10 == 0:
                pbar.set_postfix({'t': f'{t.item():.4f}', 'guide': f'{guidance:.3f}'})
            pbar.update(1)
            if debug: xlist.append(input_dict['x'][0, 0].clone().cpu())
        pbar.close()
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
        if debug: see(torch.stack(xlist, dim=0))
        return input_dict

    def DMAP_SAIP(self, model, input_dict, t, dt, y, y_mask, guidance=0.1, K=1, noise=None, e=None, debug=False):
        model, t, dt, y, y_mask = self.tots(model, t, dt, y, y_mask)
        input_dict['x'] = self.tots(input_dict['x'])
        if 'cond' in input_dict:
            input_dict['cond'] = self.tots(input_dict['cond'])
        y = self._check_nan_in_y(y, y_mask, context="DMAP_SAIP")
        model.eval()
        d = input_dict['x'][0].numel()
        sqrt_d = math.sqrt(d)
        total_steps = int(t / dt)
        pbar = tqdm(total=total_steps, desc=f'DMAP-SAIP (K={K})')
        if debug:
            xlist = []
            slist = []
        while t > self.t_bound:
            x = input_dict['x']
            dt_ = dt if t - dt >= 0 else t
            tnext = t - dt_
            predictor, dps_g = self._dps_grad_and_predictor(input_dict, t, model, y, y_mask)
            with torch.no_grad():
                with torch.autocast(device_type=self.device.type, dtype=self.infer_dtype):
                    noise_ = torch.randn_like(x) if noise is None else noise
                    prior_score = self.converter(predictor, t, x, target_type='score')
                    posterior_score = prior_score - guidance * dps_g
                    saip_correction, s = self.apply_saip_correction(prior_score, posterior_score, guidance)
                    final_score = posterior_score + saip_correction
                    v = self.f(t) * x - 0.5 * self.g(t)**2 * final_score
                    g_t = self.g(t) if e is None else e(t)
                    half_g2 = 0.5 * g_t ** 2
                    mu = x - dt_ * v + dt_ * half_g2 * final_score
                    x_prev = mu + g_t * torch.sqrt(dt_) * noise_
                mu_f32 = mu.detach().float()
                sphere_radius = (g_t * torch.sqrt(dt_) * sqrt_d).float()
            x_cur = x_prev.detach().float()
            for _ in range(K):
                input_dict['x'] = x_cur.to(self.dtype)
                dps_g = self.dps_grad(input_dict, tnext, model, y, y_mask).float()
                x_cur = (x_cur - guidance * dps_g).detach()
                delta = x_cur - mu_f32
                norm = torch.linalg.norm(delta.view(delta.shape[0], -1), dim=1).view(-1, 1, 1, 1).clamp_min(1e-8)
                x_cur = mu_f32 + sphere_radius * delta / norm
            input_dict['x'] = x_cur.to(self.dtype)
            input_dict['_saip_s'] = s
            t = tnext
            if pbar.n % 10 == 0:
                s_str = f'{s.mean().item():.4f}'
                pbar.set_postfix({'t': f'{t.item():.4f}', 's': s_str, 'guide': f'{guidance:.3f}'})
            pbar.update(1)
            if debug:
                xlist.append(input_dict['x'][0, 0].clone().cpu())
                slist.append(s.mean().item())
        pbar.close()
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
        if debug:
            see(torch.stack(xlist, dim=0))
            input_dict['_saip_s_history'] = slist
        return input_dict
