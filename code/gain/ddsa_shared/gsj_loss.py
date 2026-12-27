"""
模块化 Loss 系统
================
支持灵活组合：MSE + 物理约束（散度、涡度、静力平衡等）

使用方式：
    from gsj_loss import CompositeLoss
    loss_fn = CompositeLoss(c, dataset)
    total_loss, loss_dict = loss_fn(pred, target, xt=xt, t=t, sde=sde)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional
import numpy as np


class BaseDiffusionLoss(nn.Module):
    """扩散模型 Loss 统一接口

    所有用于 DiffusionTrainer 的 Loss 都应继承此类。

    forward 签名: (pred, target, xt=None, t=None, sde=None)
    返回:
        total_loss: scalar Tensor, 用于 backward
        per_sample_loss: [B,] Tensor, 逐样本 loss（用于 FreqLossTracker）
        loss_dict: dict[str, float], 各子 loss 明细（用于日志）
    """

    def __init__(self, c=None, dataset=None):
        super().__init__()
        self.c = c
        self.dataset = dataset

    def forward(self, pred, target, xt=None, t=None, sde=None):
        raise NotImplementedError


# 保留旧名以便向后兼容
BaseLoss = BaseDiffusionLoss


# ── 共用工具函数 ─────────────────────────────────────────────

def _build_sphere_grid(lat, lon):
    """
    计算球面格距 dx, dy (单位: m)，并返回自适应 clamp 阈值。

    Fix: dx_clamp 根据实际格距动态确定，而非硬编码 1e3 m。
    这避免了高分辨率下极地格距被错误截断的问题。
    """
    R = 6371000.0
    dlon = np.radians(np.gradient(lon))
    dlat = np.radians(np.gradient(lat))
    lat_rad = np.radians(lat)
    dx = R * np.cos(lat_rad)[:, None] * dlon[None, :]    # (H, W)
    dy = R * dlat[:, None] * np.ones_like(dlon)[None, :]  # (H, W)

    # Fix: 自适应 clamp 阈值 = 85° 纬度处格距的 10%，下限 100 m
    dx_85 = R * np.cos(np.radians(85.0)) * float(np.radians(np.mean(np.abs(np.gradient(lon)))))
    dy_min = R * float(np.radians(np.mean(np.abs(np.gradient(lat)))))
    dx_clamp = max(dx_85 * 0.1, 100.0)
    dy_clamp = max(dy_min * 0.1, 100.0)

    return dx, dy, dx_clamp, dy_clamp


def _central_diff_x(field, dx, dx_clamp):
    """经向（x 方向）中心差分，边界单侧差分"""
    dx = dx.clamp(min=dx_clamp)
    out = torch.zeros_like(field)
    out[..., 1:-1] = (field[..., 2:] - field[..., :-2]) / (2.0 * dx[:, 1:-1])
    out[..., 0]    = (field[..., 1]  - field[..., 0])   / dx[:, 0]
    out[..., -1]   = (field[..., -1] - field[..., -2])  / dx[:, -1]
    return out


def _central_diff_y(field, dy, dy_clamp):
    """纬向（y 方向）中心差分，边界单侧差分"""
    dy = dy.clamp(min=dy_clamp)
    out = torch.zeros_like(field)
    out[..., 1:-1, :] = (field[..., 2:, :] - field[..., :-2, :]) / (2.0 * dy[1:-1, :])
    out[..., 0, :]    = (field[..., 1, :]  - field[..., 0, :])   / dy[0, :]
    out[..., -1, :]   = (field[..., -1, :] - field[..., -2, :])  / dy[-1, :]
    return out


# ── 1. 基础 MSE Loss（含通道加权）────────────────────────────

class DiffusionMSELoss(BaseDiffusionLoss):
    """扩散模型基础 MSE Loss，支持逐通道加权"""

    def __init__(self, c, dataset=None):
        super().__init__(c, dataset)
        self.loss_fn = nn.MSELoss(reduction='none').to(c.device)
        self.weights = None
        if getattr(c, 'loss_weights', None) is not None:
            w = torch.tensor(c.loss_weights, dtype=torch.float32, device=c.device)
            self.register_buffer('weights', w.view(1, -1, 1, 1))

    def forward(self, pred, target, xt=None, t=None, sde=None):
        # 直接算 MSE，不做 pixel-level mask（sample-level NaN 已在 trainer 过滤）
        loss_all = self.loss_fn(pred, target)
        if self.weights is not None:
            per_sample = (loss_all * self.weights).sum(dim=(1, 2, 3)) / self.weights.sum()
        else:
            per_sample = loss_all.mean(dim=(1, 2, 3))
        total = per_sample.mean()
        return total, per_sample, {'mse': total.item()}


# ── 1.5 纬度加权 MSE Loss ───────────────────────────────────

class LatWeightedMSELoss(BaseDiffusionLoss):
    """
    纬度加权 MSE Loss。

    使用 cos(lat) 作为空间权重，赤道附近格点面积更大、权重更高。
    权重会归一化到均值 1.0，保证量级与普通 MSE 相当。
    """

    def __init__(self, c, dataset=None):
        super().__init__(c, dataset)
        self.has_lat = False

        if dataset is None:
            return

        lat = getattr(dataset, 'lat', getattr(c, 'lat', None))
        if lat is None:
            return

        self.has_lat = True
        lat_rad = np.radians(lat)
        weight = np.cos(lat_rad).astype(np.float32)
        # shape: (H, 1) -> (1, 1, H, 1) 用于广播到 (B, C, H, W)
        w = torch.tensor(weight[:, None], dtype=torch.float32)
        self.register_buffer('weight', w)

    def forward(self, pred, target, xt=None, t=None, sde=None):
        loss_all = F.mse_loss(pred, target, reduction='none')
        if not self.has_lat:
            per_sample = loss_all.mean(dim=(1, 2, 3))
            total = per_sample.mean()
            return total, per_sample, {'latw': total.item()}

        # 归一化权重使均值为 1，保持量级与普通 MSE 一致
        w_norm = self.weight / self.weight.mean()
        weighted = loss_all * w_norm
        per_sample = weighted.mean(dim=(1, 2, 3))
        total = per_sample.mean()
        return total, per_sample, {'latw': total.item()}


# ── 2. 散度约束 Loss ────────────────────────────────────────

class DivergenceLoss(BaseDiffusionLoss):
    """
    散度一致性约束：要求预测风场的散度接近真实风场的散度。

    实现细节：
      - 在 x0 物理场上计算（通过 sde.converter 转换）
      - 自动反归一化（需要 dataset 提供 ERA5_mean/std）
      - 球面坐标中心差分
      - Fix: dx_clamp 自适应，避免高分辨率极地截断问题
    """

    def __init__(self, c, dataset=None):
        super().__init__(c, dataset)
        self.has_uv = False
        self.n_plev = 0

        if dataset is None:
            return

        lat = getattr(dataset, 'lat', getattr(c, 'lat', None))
        lon = getattr(dataset, 'lon', getattr(c, 'lon', None))
        if lat is None or lon is None:
            return

        # Fix: 使用共用工具函数，dx_clamp 自适应
        dx, dy, dx_clamp, dy_clamp = _build_sphere_grid(lat, lon)
        self.register_buffer('dx', torch.tensor(dx, dtype=torch.float32))
        self.register_buffer('dy', torch.tensor(dy, dtype=torch.float32))
        self.dx_clamp = dx_clamp
        self.dy_clamp = dy_clamp

        var = getattr(dataset, 'ERA5_var', getattr(c, 'var', ['u', 'v', 't', 'q', 'z']))
        plev = getattr(dataset, 'ERA5_plev', getattr(c, 'plev', []))
        self.n_plev = len(plev)
        if 'u' not in var or 'v' not in var:
            return
        self.has_uv = True

        if hasattr(dataset, 'ERA5_mean') and hasattr(dataset, 'ERA5_std'):
            try:
                mean = dataset.ERA5_mean.sel(var=['u', 'v']) \
                    .sel(plev=plev, method='nearest') \
                    .sel(lat=lat, method='nearest') \
                    .sel(lon=lon, method='nearest')
                std = dataset.ERA5_std.sel(var=['u', 'v']) \
                    .sel(plev=plev, method='nearest') \
                    .sel(lat=lat, method='nearest') \
                    .sel(lon=lon, method='nearest')
                self.register_buffer('mean_uv', torch.tensor(mean.values, dtype=torch.float32))
                self.register_buffer('std_uv',  torch.tensor(std.values,  dtype=torch.float32))
            except Exception as e:
                print(f"[WARN] DivergenceLoss: failed to load mean/std: {e}")
                self.mean_uv = None
                self.std_uv  = None
        else:
            self.mean_uv = None
            self.std_uv  = None

    def _compute_div(self, x0):
        """
        从 x0 物理场计算水平散度。

        Args:
            x0: (B, C, H, W)，已反归一化或未归一化
        Returns:
            div: (B, nlev, H, W)
        """
        n = self.n_plev
        u = x0[:, 0:n, :, :]
        v = x0[:, n:2 * n, :, :]

        if self.std_uv is not None:
            u = u * self.std_uv[0:1] + self.mean_uv[0:1]
            v = v * self.std_uv[1:2] + self.mean_uv[1:2]

        # Fix: 使用共用差分函数，clamp 阈值自适应
        du_dx = _central_diff_x(u, self.dx, self.dx_clamp)
        dv_dy = _central_diff_y(v, self.dy, self.dy_clamp)

        return du_dx + dv_dy

    def forward(self, pred, target, xt=None, t=None, sde=None):
        if not self.has_uv or sde is None or xt is None:
            return torch.tensor(0.0, device=pred.device)

        loss_target = getattr(self.c, 'loss_target', None)
        x0_pred = sde.converter(pred, t, xt, pred_type=loss_target, target_type='x0')
        x0_true = sde.converter(target, t, xt, pred_type=loss_target, target_type='x0')

        div_pred = self._compute_div(x0_pred)
        div_true = self._compute_div(x0_true)

        # Fix: 按参考散度 DIV_ref 归一化，使量级与 MSE 相当
        DIV_ref = 1e-5  # s^-1，典型大尺度散度量级
        loss = F.mse_loss(div_pred, div_true) / (DIV_ref ** 2)
        # Fix: 返回 (scalar, per_sample, dict) 统一接口，per_sample 用于 FreqLossTracker
        per_sample = (div_pred - div_true).pow(2).mean(dim=(1, 2, 3)).detach() / (DIV_ref ** 2)
        return loss, per_sample, {'div': loss.item()}


# ── 2.5 地转平衡约束 Loss ────────────────────────────────────

class GeostrophicLoss(BaseDiffusionLoss):
    """
    地转平衡一致性约束：要求预测风场的地转偏差接近真实风场的地转偏差。

    地转风（z 为位势 m^2/s^2）：
        u_g = -(1/f) * ∂z/∂y
        v_g =  (1/f) * ∂z/∂x

    约束: (u - u_g)_pred ≈ (u - u_g)_true

    Fix:
      - U_ref 改为由 ERA5 std 的均值驱动，而非硬编码 10 m/s
      - dx_clamp 自适应
    """

    def __init__(self, c, dataset=None):
        super().__init__(c, dataset)
        self.has_uvz = False
        self.n_plev = 0

        if dataset is None:
            return

        lat = getattr(dataset, 'lat', getattr(c, 'lat', None))
        lon = getattr(dataset, 'lon', getattr(c, 'lon', None))
        if lat is None or lon is None:
            return

        # Fix: 自适应格距 clamp
        dx, dy, dx_clamp, dy_clamp = _build_sphere_grid(lat, lon)
        self.register_buffer('dx', torch.tensor(dx, dtype=torch.float32))
        self.register_buffer('dy', torch.tensor(dy, dtype=torch.float32))
        self.dx_clamp = dx_clamp
        self.dy_clamp = dy_clamp

        Omega = 7.2921e-5
        lat_rad = np.radians(lat)
        f = 2 * Omega * np.sin(lat_rad)
        self.register_buffer('f', torch.tensor(f, dtype=torch.float32))
        geo_mask = (np.abs(f) > 3e-5).astype(np.float32)
        self.register_buffer('geo_mask', torch.tensor(geo_mask, dtype=torch.float32))

        var = getattr(dataset, 'ERA5_var', getattr(c, 'var', ['u', 'v', 't', 'q', 'z']))
        plev = getattr(dataset, 'ERA5_plev', getattr(c, 'plev', []))
        self.n_plev = len(plev)
        self.ivar = {v: i for i, v in enumerate(var)}
        if not all(v in self.ivar for v in ['u', 'v', 'z']):
            return
        self.has_uvz = True

        self.U_ref = 10.0  # 默认值，下面会尝试从数据推断

        if hasattr(dataset, 'ERA5_mean') and hasattr(dataset, 'ERA5_std'):
            try:
                mean = dataset.ERA5_mean.sel(var=['u', 'v', 'z']) \
                    .sel(plev=plev, method='nearest') \
                    .sel(lat=lat, method='nearest') \
                    .sel(lon=lon, method='nearest')
                std = dataset.ERA5_std.sel(var=['u', 'v', 'z']) \
                    .sel(plev=plev, method='nearest') \
                    .sel(lat=lat, method='nearest') \
                    .sel(lon=lon, method='nearest')
                self.register_buffer('mean_uvz', torch.tensor(mean.values, dtype=torch.float32))
                self.register_buffer('std_uvz',  torch.tensor(std.values,  dtype=torch.float32))

                # Fix: U_ref 用 u, v 两个变量 std 的全局均值，比硬编码 10 m/s 更合理
                # std_uvz shape: (3, nlev, H, W)，前两个是 u, v
                uv_std_mean = float(std.values[:2].mean())
                self.U_ref = uv_std_mean if uv_std_mean > 0 else 10.0
                print(f"[GeostrophicLoss] U_ref (data-driven) = {self.U_ref:.2f} m/s")

            except Exception as e:
                print(f"[WARN] GeostrophicLoss: failed to load mean/std: {e}")
                self.mean_uvz = None
        else:
            self.mean_uvz = None

    def _slice(self, x0, var_name):
        i = self.ivar[var_name]
        n = self.n_plev
        return x0[:, i * n:(i + 1) * n, :, :]

    def _compute_geostrophic(self, x0):
        u = self._slice(x0, 'u')
        v = self._slice(x0, 'v')
        z = self._slice(x0, 'z')

        if getattr(self, 'mean_uvz', None) is not None:
            u = u * self.std_uvz[0:1] + self.mean_uvz[0:1]
            v = v * self.std_uvz[1:2] + self.mean_uvz[1:2]
            z = z * self.std_uvz[2:3] + self.mean_uvz[2:3]

        # Fix: 使用共用差分函数
        dz_dx = _central_diff_x(z, self.dx, self.dx_clamp)
        dz_dy = _central_diff_y(z, self.dy, self.dy_clamp)

        f = self.f.abs().clamp(min=1e-6)[None, None, :, None]
        u_g = -(1.0 / f) * dz_dy
        v_g =  (1.0 / f) * dz_dx

        return u, v, u_g, v_g

    def forward(self, pred, target, xt=None, t=None, sde=None):
        if not self.has_uvz or sde is None or xt is None:
            return torch.tensor(0.0, device=pred.device)

        loss_target = getattr(self.c, 'loss_target', None)
        x0_pred = sde.converter(pred, t, xt, pred_type=loss_target, target_type='x0')
        x0_true = sde.converter(target, t, xt, pred_type=loss_target, target_type='x0')

        u_pred, v_pred, u_g_pred, v_g_pred = self._compute_geostrophic(x0_pred)
        u_true, v_true, u_g_true, v_g_true = self._compute_geostrophic(x0_true)

        # Fix: U_ref 数据驱动
        mask = self.geo_mask[None, None, :, None]
        u_diff = (u_pred - u_g_pred) - (u_true - u_g_true)
        v_diff = (v_pred - v_g_pred) - (v_true - v_g_true)
        n_valid = mask.sum() * u_diff.size(1) * u_diff.size(3)
        loss_geo = (((u_diff * mask) ** 2).sum() / n_valid +
                    ((v_diff * mask) ** 2).sum() / n_valid) / (self.U_ref ** 2)

        # Fix: 返回 per_sample 供 FreqLossTracker 使用
        per_sample = (
            (u_diff * mask).pow(2).mean(dim=(1, 2, 3)) +
            (v_diff * mask).pow(2).mean(dim=(1, 2, 3))
        ).detach() / (self.U_ref ** 2)

        return loss_geo, per_sample, {'geo': loss_geo.item()}


# ── 2.6 静力平衡约束 Loss ────────────────────────────────────

class HydrostaticLoss(BaseDiffusionLoss):
    """
    静力平衡一致性约束：要求预测的静力温度偏差接近真实值的静力温度偏差。

    静力方程（离散层间差分）:
        T_k^{hydro} = -(1/R) * (z_{k+1} - z_k) / ln(p_{k+1}/p_k)

    约束: (t - t^{hydro})_pred ≈ (t - t^{hydro})_true

    Fix: 加入 plev 单调性断言，避免气压层顺序混乱导致静默错误
    """

    def __init__(self, c, dataset=None):
        super().__init__(c, dataset)
        self.has_zt = False
        self.n_plev = 0

        if dataset is None:
            return

        lat = getattr(dataset, 'lat', getattr(c, 'lat', None))
        lon = getattr(dataset, 'lon', getattr(c, 'lon', None))
        if lat is None or lon is None:
            return

        var = getattr(dataset, 'ERA5_var', getattr(c, 'var', ['u', 'v', 't', 'q', 'z']))
        plev = getattr(dataset, 'ERA5_plev', getattr(c, 'plev', []))
        self.n_plev = len(plev)
        self.ivar = {v: i for i, v in enumerate(var)}
        if not all(v in self.ivar for v in ['z', 't']):
            return
        self.has_zt = True

        plev_arr = np.array(plev, dtype=np.float32)

        # Fix: 检查 plev 单调性，避免层序混乱导致 T_hydro 符号错误
        diffs = np.diff(plev_arr)
        assert np.all(diffs > 0) or np.all(diffs < 0), (
            f"[HydrostaticLoss] plev must be strictly monotonic, got: {plev_arr}"
        )

        self.register_buffer('plev', torch.tensor(plev_arr))

        if hasattr(dataset, 'ERA5_mean') and hasattr(dataset, 'ERA5_std'):
            try:
                mean = dataset.ERA5_mean.sel(var=['z', 't']) \
                    .sel(plev=plev, method='nearest') \
                    .sel(lat=lat, method='nearest') \
                    .sel(lon=lon, method='nearest')
                std = dataset.ERA5_std.sel(var=['z', 't']) \
                    .sel(plev=plev, method='nearest') \
                    .sel(lat=lat, method='nearest') \
                    .sel(lon=lon, method='nearest')
                self.register_buffer('mean_zt', torch.tensor(mean.values, dtype=torch.float32))
                self.register_buffer('std_zt',  torch.tensor(std.values,  dtype=torch.float32))
            except Exception as e:
                print(f"[WARN] HydrostaticLoss: failed to load mean/std: {e}")
                self.mean_zt = None
        else:
            self.mean_zt = None

    def _slice(self, x0, var_name):
        i = self.ivar[var_name]
        n = self.n_plev
        return x0[:, i * n:(i + 1) * n, :, :]

    def _compute_hydrostatic_T(self, z_phys):
        """
        从位势 z (m^2/s^2) 计算层间静力温度 T_hydro (K)。
        T_k = -(1/R) * (z_{k+1} - z_k) / ln(p_{k+1}/p_k)

        无论 plev 是升序还是降序，公式符号均自洽。
        """
        R = 287.05
        dz   = z_phys[:, 1:, :, :] - z_phys[:, :-1, :, :]
        ln_p = torch.log(self.plev[1:] / self.plev[:-1]).view(1, -1, 1, 1)
        T_hydro = -dz / (R * ln_p)
        return T_hydro

    def forward(self, pred, target, xt=None, t=None, sde=None):
        if not self.has_zt or sde is None or xt is None:
            return torch.tensor(0.0, device=pred.device)

        loss_target = getattr(self.c, 'loss_target', None)
        x0_pred = sde.converter(pred, t, xt, pred_type=loss_target, target_type='x0')
        x0_true = sde.converter(target, t, xt, pred_type=loss_target, target_type='x0')

        z_pred = self._slice(x0_pred, 'z')
        z_true = self._slice(x0_true, 'z')
        t_pred = self._slice(x0_pred, 't')
        t_true = self._slice(x0_true, 't')

        if getattr(self, 'mean_zt', None) is not None:
            z_pred = z_pred * self.std_zt[0:1] + self.mean_zt[0:1]
            z_true = z_true * self.std_zt[0:1] + self.mean_zt[0:1]
            t_pred = t_pred * self.std_zt[1:2] + self.mean_zt[1:2]
            t_true = t_true * self.std_zt[1:2] + self.mean_zt[1:2]

        T_hydro_pred = self._compute_hydrostatic_T(z_pred)
        T_hydro_true = self._compute_hydrostatic_T(z_true)

        residual_pred = t_pred[:, :-1, :, :] - T_hydro_pred
        residual_true = t_true[:, :-1, :, :] - T_hydro_true

        # Fix: 按参考温度偏差 T_ref 归一化，使量级与 MSE 相当
        T_ref = 5.0  # K，典型静力偏差量级
        loss_hydro = F.mse_loss(residual_pred, residual_true) / (T_ref ** 2)

        # Fix: 返回 per_sample 供 FreqLossTracker 使用
        per_sample = (residual_pred - residual_true).pow(2).mean(dim=(1, 2, 3)).detach() / (T_ref ** 2)
        return loss_hydro, per_sample, {'hydro': loss_hydro.item()}


# ── 3. 组合 Loss（核心）─────────────────────────────────────

class CompositeLoss(BaseDiffusionLoss):
    """
    组合多个子 Loss，统一接口。

    当前支持：
      - mse:   基础扩散 MSE（DiffusionMSELoss）
      - div:   散度一致性约束（DivergenceLoss）
      - geo:   地转平衡约束（GeostrophicLoss）
      - hydro: 静力平衡约束（HydrostaticLoss）

    后续可扩展：涡度约束、谱约束等。

    Fix: per_sample 现在包含所有物理约束的加权贡献，
         FreqLossTracker 追踪的分布与实际训练信号一致。
    """

    def __init__(self, c, dataset=None):
        super().__init__(c, dataset)
        self.losses = nn.ModuleDict()
        self.weights = {}
        self._loss_names = []

        if getattr(c, 'use_lat_weighted_mse', False):
            self.losses['mse'] = LatWeightedMSELoss(c, dataset)
            print(f"[CompositeLoss] LatWeightedMSELoss enabled")
        else:
            self.losses['mse'] = DiffusionMSELoss(c, dataset)
        self.weights['mse'] = 1.0

        if getattr(c, 'div_loss_weight', 0.0) > 0.0:
            self.losses['div'] = DivergenceLoss(c, dataset)
            self.weights['div'] = c.div_loss_weight
            self._loss_names.append('div')
            print(f"[CompositeLoss] DivergenceLoss  enabled, weight={c.div_loss_weight}")

        if getattr(c, 'geo_loss_weight', 0.0) > 0.0:
            self.losses['geo'] = GeostrophicLoss(c, dataset)
            self.weights['geo'] = c.geo_loss_weight
            self._loss_names.append('geo')
            print(f"[CompositeLoss] GeostrophicLoss enabled, weight={c.geo_loss_weight}")

        if getattr(c, 'hydro_loss_weight', 0.0) > 0.0:
            self.losses['hydro'] = HydrostaticLoss(c, dataset)
            self.weights['hydro'] = c.hydro_loss_weight
            self._loss_names.append('hydro')
            print(f"[CompositeLoss] HydrostaticLoss enabled, weight={c.hydro_loss_weight}")

    def forward(self, pred, target, xt=None, t=None, sde=None, loss_all=None):
        """
        Args:
            pred, target: 模型预测与目标（如 noise/x0/v/ortho）
            xt, t, sde:   SDE 相关上下文
            loss_all:     如果外部已经算好了逐元素 MSE [B,C,H,W]，可传入避免重复计算（向后兼容）
        Returns:
            total_loss:      标量 Tensor，用于 backward
            per_sample_loss: [B,] Tensor，逐样本 loss（包含物理约束贡献）
            loss_dict:       dict[str, float]，各子 loss 明细
        """
        # MSE
        if loss_all is not None and 'mse' in self.losses:
            mse_module = self.losses['mse']
            if mse_module.weights is not None:
                per_sample = (loss_all * mse_module.weights).sum(dim=(1, 2, 3)) / \
                             mse_module.weights.sum() / (loss_all.shape[2] * loss_all.shape[3])
            else:
                per_sample = loss_all.mean(dim=(1, 2, 3))
            mse = per_sample.mean()
        else:
            mse, per_sample, _ = self.losses['mse'](pred, target, xt, t, sde)

        total   = mse
        details = {'mse': mse.item()}

        for name in self._loss_names:
            w      = self.weights[name]
            result = self.losses[name](pred, target, xt, t, sde)

            # Fix: 物理约束 loss 现在统一返回 (scalar, per_sample, dict)
            if isinstance(result, tuple):
                l, phys_per_sample, sub_dict = result
                # 如果物理约束 loss 产生 NaN，直接跳过（不污染总 loss）
                if not torch.isfinite(l):
                    continue
                # Fix: details 显示加权后的值，方便调参时直接观察贡献
                for k, v in sub_dict.items():
                    details[k] = w * (v.item() if isinstance(v, torch.Tensor) else float(v))
                # Fix: per_sample 累加物理约束的加权贡献
                per_sample = per_sample + w * phys_per_sample
            else:
                l = result
                if not torch.isfinite(l):
                    continue
                # Fix: 显示加权值
                details[name] = (w * l).item() if isinstance(l, torch.Tensor) else w * float(l)

            total = total + w * l

        return total, per_sample.detach(), details
