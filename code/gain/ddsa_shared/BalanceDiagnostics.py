"""
动热力平衡诊断绘图函数
======================
依赖: numpy, matplotlib, scipy
变量说明:
    u, v   : 水平风速 (m/s),        shape: (nlat, nlon)
    phi    : 位势 (m²/s²),          shape: (nlat, nlon) 或 (nlev, nlat, nlon)
    T      : 温度 (K),              shape: (nlev, nlat, nlon)
    p      : 气压层 (Pa),           shape: (nlev,)
    lat    : 纬度 (degrees),        shape: (nlat,)
    lon    : 经度 (degrees),        shape: (nlon,)
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy.ndimage import uniform_filter


# ── 工具函数 ────────────────────────────────────────────────────────────────

def _dx_dy(lat, lon):
    """返回格距 dx (m), dy (m)，shape: (nlat, nlon)

    Args:
        lat (np.ndarray): 纬度数组，单位 degrees，shape (nlat,)
        lon (np.ndarray): 经度数组，单位 degrees，shape (nlon,)

    Returns:
        tuple: (dx, dy)，每个元素的 shape 均为 (nlat, nlon)，单位 m
    """
    R = 6371000.0
    dlon = np.radians(np.gradient(lon))          # (nlon,)
    dlat = np.radians(np.gradient(lat))          # (nlat,)
    lat_rad = np.radians(lat)
    dx = R * np.cos(lat_rad)[:, None] * dlon[None, :]
    dy = R * dlat[:, None] * np.ones_like(dlon)[None, :]
    # 极点保护：|lat| >= 89.5° 时经向格距 dx -> 0，导数无定义，设为 NaN
    pole_mask = np.abs(lat_rad)[:, None] >= np.radians(89.5)
    dx = np.where(pole_mask, np.nan, dx)
    return dx, dy


def _coriolis(lat):
    """科里奥利参数 f，shape: (nlat, 1)

    Args:
        lat (np.ndarray): 纬度数组，单位 degrees，shape (nlat,)

    Returns:
        np.ndarray: 科里奥利参数 f，shape (nlat, 1)，单位 s⁻¹
    """
    return 2 * 7.2921e-5 * np.sin(np.radians(lat))[:, None]


# ── 1. 散度场 ───────────────────────────────────────────────────────────────

def plot_divergence(u, v, lat, lon, title="Divergence (s⁻¹)", ax=None, robust=None):
    """计算并绘制水平散度场。

    正常大尺度平衡场量级 ~1e-6 s⁻¹；若出现 ~1e-5 则警示不平衡。

    Args:
        u (np.ndarray): 纬向风速，单位 m/s，shape (nlat, nlon)
        v (np.ndarray): 经向风速，单位 m/s，shape (nlat, nlon)
        lat (np.ndarray): 纬度数组，单位 degrees，shape (nlat,)
        lon (np.ndarray): 经度数组，单位 degrees，shape (nlon,)
        title (str, optional): 图像标题，默认 "Divergence (s⁻¹)"
        ax (matplotlib.axes.Axes, optional): 外部传入的 Axes 对象。
            若为 None，则内部新建一个 figsize=(8, 4) 的 Axes
        robust (float, optional): colorbar robust 百分位数，默认 95。
            若为 None 则使用 95。

    Returns:
        np.ndarray: 水平散度场，shape (nlat, nlon)，单位 s⁻¹
    """
    dx, dy = _dx_dy(lat, lon)
    du_dx = np.gradient(u, axis=1) / dx
    dv_dy = np.gradient(v, axis=0) / dy
    div = du_dx + dv_dy

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))

    _robust = 95 if robust is None else robust
    vmax = np.nanpercentile(np.abs(div), _robust)
    norm = TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax)
    im = ax.pcolormesh(lon, lat, div, cmap="RdBu_r", norm=norm, shading='auto')
    plt.colorbar(im, ax=ax, label="s⁻¹", extend='both')
    ax.set_title(title)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")

    print(f"[Divergence] max={np.nanmax(div):.2e}  min={np.nanmin(div):.2e}  "
          f"RMS={np.sqrt(np.nanmean(div**2)):.2e} s⁻¹")
    return div


# ── 2. 相对涡度场 ────────────────────────────────────────────────────────────

def plot_vorticity(u, v, lat, lon, title="Relative Vorticity (s⁻¹)", ax=None, robust=None):
    """计算并绘制相对涡度场 ζ = ∂v/∂x − ∂u/∂y。

    Args:
        u (np.ndarray): 纬向风速，单位 m/s，shape (nlat, nlon)
        v (np.ndarray): 经向风速，单位 m/s，shape (nlat, nlon)
        lat (np.ndarray): 纬度数组，单位 degrees，shape (nlat,)
        lon (np.ndarray): 经度数组，单位 degrees，shape (nlon,)
        title (str, optional): 图像标题，默认 "Relative Vorticity (s⁻¹)"
        ax (matplotlib.axes.Axes, optional): 外部传入的 Axes 对象。
            若为 None，则内部新建一个 figsize=(8, 4) 的 Axes
        robust (float, optional): colorbar robust 百分位数，默认 95。
            若为 None 则使用 95。

    Returns:
        np.ndarray: 相对涡度场，shape (nlat, nlon)，单位 s⁻¹
    """
    dx, dy = _dx_dy(lat, lon)
    dv_dx = np.gradient(v, axis=1) / dx
    du_dy = np.gradient(u, axis=0) / dy
    vort = dv_dx - du_dy

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))

    _robust = 95 if robust is None else robust
    vmax = np.nanpercentile(np.abs(vort), _robust)
    norm = TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax)
    im = ax.pcolormesh(lon, lat, vort, cmap="RdBu_r", norm=norm, shading='auto')
    plt.colorbar(im, ax=ax, label="s⁻¹", extend='both')
    ax.set_title(title)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")

    print(f"[Vorticity] max={np.nanmax(vort):.2e}  min={np.nanmin(vort):.2e}  "
          f"RMS={np.sqrt(np.nanmean(vort**2)):.2e} s⁻¹")
    return vort


# ── 3. 非地转风 ─────────────────────────────────────────────────────────────

def plot_ageostrophic_wind(u, v, phi, lat, lon,
                           title="Ageostrophic Wind Speed (m/s)", ax=None, robust=None):
    """计算并绘制非地转风风速。

    v_ag = v - v_g，其中 v_g = (1/f) k×∇Φ。
    |v_ag| / |v_total| 应远小于 1 才算平衡。

    Args:
        u (np.ndarray): 纬向风速，单位 m/s，shape (nlat, nlon)
        v (np.ndarray): 经向风速，单位 m/s，shape (nlat, nlon)
        phi (np.ndarray): 位势，单位 m²/s²，shape (nlat, nlon)
        lat (np.ndarray): 纬度数组，单位 degrees，shape (nlat,)
        lon (np.ndarray): 经度数组，单位 degrees，shape (nlon,)
        title (str, optional): 图像标题，默认 "Ageostrophic Wind Speed (m/s)"
        ax (matplotlib.axes.Axes, optional): 外部传入的 Axes 对象。
            若为 None，则内部新建一个 figsize=(8, 4) 的 Axes
        robust (float, optional): colorbar robust 百分位数，默认 95。
            若为 None 则使用 95。

    Returns:
        tuple: (u_ag, v_ag)
            - u_ag (np.ndarray): 纬向非地转风，shape (nlat, nlon)，单位 m/s
            - v_ag (np.ndarray): 经向非地转风，shape (nlat, nlon)，单位 m/s
    """
    dx, dy = _dx_dy(lat, lon)
    f = _coriolis(lat)                           # (nlat, 1)

    # 地转风（避免赤道奇点，|f| < 1e-5 掩掉）
    f_safe = np.where(np.abs(f) < 1e-5, np.nan, f)
    ug = -np.gradient(phi, axis=0) / dy / f_safe
    vg =  np.gradient(phi, axis=1) / dx / f_safe

    u_ag = u - ug
    v_ag = v - vg
    spd_ag = np.sqrt(u_ag**2 + v_ag**2)
    spd_total = np.sqrt(u**2 + v**2)
    ratio = spd_ag / (spd_total + 1e-3)

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))

    _robust = 95 if robust is None else robust
    vmax = np.nanpercentile(spd_ag, _robust)
    levels = np.linspace(0, vmax, 21)
    im = ax.contourf(lon, lat, spd_ag, levels=levels, cmap="Purples")
    plt.colorbar(im, ax=ax, label="m/s")
    ax.set_title(title)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")

    print(f"[Ageostrophic]  speed RMS={np.nanmean(spd_ag**2)**0.5:.2f} m/s  "
          f"ratio(ag/total) mean={np.nanmean(ratio):.3f}")
    return u_ag, v_ag


# ── 4. 地转平衡残差 fζ - ∇²Φ ────────────────────────────────────────────────

def plot_geostrophic_residual(u, v, phi, lat, lon,
                              title="Geostrophic Residual fζ − ∇²Φ", ax=None, robust=None):
    """计算并绘制地转平衡残差 fζ - ∇²Φ。

    平衡场中 fζ ≈ ∇²Φ，残差应接近零。
    大值区 → 位势场与涡度场不匹配。

    Args:
        u (np.ndarray): 纬向风速，单位 m/s，shape (nlat, nlon)
        v (np.ndarray): 经向风速，单位 m/s，shape (nlat, nlon)
        phi (np.ndarray): 位势，单位 m²/s²，shape (nlat, nlon)
        lat (np.ndarray): 纬度数组，单位 degrees，shape (nlat,)
        lon (np.ndarray): 经度数组，单位 degrees，shape (nlon,)
        title (str, optional): 图像标题，默认 "Geostrophic Residual fζ − ∇²Φ"
        ax (matplotlib.axes.Axes, optional): 外部传入的 Axes 对象。
            若为 None，则内部新建一个 figsize=(8, 4) 的 Axes
        robust (float, optional): colorbar robust 百分位数，默认 85。
            若为 None 则使用 85。

    Returns:
        np.ndarray: 地转平衡残差，shape (nlat, nlon)，单位 s⁻²
    """
    dx, dy = _dx_dy(lat, lon)
    f = _coriolis(lat)

    # 涡度
    vort = np.gradient(v, axis=1) / dx - np.gradient(u, axis=0) / dy

    # ∇²Φ（拉普拉斯）
    d2phi_dx2 = np.gradient(np.gradient(phi, axis=1) / dx, axis=1) / dx
    d2phi_dy2 = np.gradient(np.gradient(phi, axis=0) / dy, axis=0) / dy
    lap_phi = d2phi_dx2 + d2phi_dy2

    residual = f * vort - lap_phi

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))

    _robust = 75 if robust is None else robust
    vmax = np.nanpercentile(np.abs(residual), _robust)
    norm = TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax)
    im = ax.pcolormesh(lon, lat, residual, cmap="RdBu_r", norm=norm, shading='auto')
    plt.colorbar(im, ax=ax, label="s⁻²", extend='both')
    ax.set_title(title)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")

    print(f"[Geostrophic Residual]  RMS={np.nanmean(residual**2)**0.5:.2e} s⁻²")
    return residual


# ── 5. 功率谱 ───────────────────────────────────────────────────────────────

def plot_power_spectrum(field, field_ref=None,
                        label="Forecast", label_ref="ERA5",
                        title="Zonal Power Spectrum", ax=None,
                        lat=None):
    """比较场与参考场（ERA5）的纬向功率谱。

    谱斜率与 ERA5 一致 → 尺度结构合理；高波数能量不足 → 过度平滑。

    Args:
        field (np.ndarray): 待分析的二维场，shape (nlat, nlon)
        field_ref (np.ndarray, optional): 参考二维场（如 ERA5），shape (nlat, nlon)。
            若为 None，则不绘制参考谱线。
        label (str, optional): 待分析场在图例中的标签，默认 "Forecast"
        label_ref (str, optional): 参考场在图例中的标签，默认 "ERA5"
        title (str, optional): 图像标题，默认 "Zonal Power Spectrum"
        ax (matplotlib.axes.Axes, optional): 外部传入的 Axes 对象。
            若为 None，则内部新建一个 figsize=(7, 4) 的 Axes
        lat (np.ndarray, optional): 纬度数组，单位 degrees，shape (nlat,)。
            若提供，则按 cos(lat) 对各纬圈功率做加权平均。

    Returns:
        np.ndarray: 纬向功率谱，shape (nlon//2 + 1,)
    """
    def _spectrum(f):
        fft = np.fft.rfft(f, axis=1)
        power = np.abs(fft)**2
        if lat is not None:
            lat_rad = np.radians(lat)
            weights = np.cos(lat_rad)
            weights = weights / weights.sum()
            power = np.average(power, axis=0, weights=weights)
        else:
            power = np.mean(power, axis=0)
        return power

    power = _spectrum(field)
    wavenumber = np.arange(len(power))

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))

    ax.loglog(wavenumber[1:], power[1:], label=label, linewidth=2)

    if field_ref is not None:
        power_ref = _spectrum(field_ref)
        ax.loglog(wavenumber[1:], power_ref[1:],
                  label=label_ref, linestyle="--", linewidth=2)

    # 参考 k^-3 斜率线
    k = wavenumber[2:20]
    ax.loglog(k, power[2] * (k / k[0])**(-3),
              "k:", alpha=0.4, label="k⁻³ ref")

    ax.set_xlabel("Zonal Wavenumber")
    ax.set_ylabel("Power")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    return power


# ── 6. 静力平衡残差 ─────────────────────────────────────────────────────────

def plot_hydrostatic_residual(phi, T, p,
                              title="Hydrostatic Residual ∂Φ/∂lnp + RdT",
                              ax=None):
    """计算并绘制静力平衡残差 ∂Φ/∂lnp + Rd·T。

    静力方程: ∂Φ/∂(lnp) = -Rd·Tv，理想情况下残差应接近 0。
    残差大 → 位势场与温度场静力不平衡。

    **注意**: 本函数沿 axis=0 计算数值梯度，要求 phi 与 T 在垂直方向
    上至少包含 2 个层级（即 nlev ≥ 2）。

    Args:
        phi (np.ndarray): 位势，单位 m²/s²，shape (nlev, nlat, nlon)
        T (np.ndarray): 温度，单位 K，shape (nlev, nlat, nlon)
        p (np.ndarray): 气压层，单位 Pa，shape (nlev,)
        title (str, optional): 图像标题，默认 "Hydrostatic Residual ∂Φ/∂lnp + RdT"
        ax (matplotlib.axes.Axes, optional): 外部传入的 Axes 对象。
            若为 None，则内部新建一个 figsize=(6, 5) 的 Axes

    Returns:
        np.ndarray: 静力平衡残差，shape (nlev, nlat, nlon)，单位 m²/s²
    """
    Rd = 287.05
    ln_p = np.log(p)

    dphi_dlnp = np.gradient(phi, ln_p, axis=0)
    residual = dphi_dlnp + Rd * T   # 应接近 0

    rms_per_level = np.sqrt(np.mean(residual**2, axis=(1, 2)))

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))

    ax.plot(rms_per_level, p / 100, marker="o", linewidth=2)
    ax.invert_yaxis()
    ax.set_xlabel("RMS Residual (m²/s²)")
    ax.set_ylabel("Pressure (hPa)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    print(f"[Hydrostatic]  max RMS level={np.nanmax(rms_per_level):.2f} m²/s²  "
          f"at p={p[np.nanargmax(rms_per_level)]/100:.0f} hPa")
    return residual


# ── 一键全图 ────────────────────────────────────────────────────────────────

def plot_all_diagnostics(u, v, phi, lat, lon,
                         T=None, p=None, phi_ref=None, robust=None):
    """一次性绘制所有平衡诊断图（2D 场传单层，3D 场传体积）。

    依次调用:
        1. plot_divergence
        2. plot_vorticity
        3. plot_ageostrophic_wind
        4. plot_geostrophic_residual
        5. plot_power_spectrum
        6. plot_hydrostatic_residual（仅当 T 和 p 均不为 None 时）

    Args:
        u (np.ndarray): 纬向风速，单位 m/s，shape (nlat, nlon)
        v (np.ndarray): 经向风速，单位 m/s，shape (nlat, nlon)
        phi (np.ndarray): 位势，单位 m²/s²，shape (nlat, nlon) 或 (nlev, nlat, nlon)
        lat (np.ndarray): 纬度数组，单位 degrees，shape (nlat,)
        lon (np.ndarray): 经度数组，单位 degrees，shape (nlon,)
        T (np.ndarray, optional): 温度，单位 K，shape (nlev, nlat, nlon)。
            若为 None，则不绘制静力平衡残差子图。
        p (np.ndarray, optional): 气压层，单位 Pa，shape (nlev,)。
            必须和 T 同时提供，才能绘制静力平衡残差。
        phi_ref (np.ndarray, optional): ERA5 位势场（用于功率谱对比），
            shape (nlat, nlon)。若为 None，则不绘制参考谱线。
        robust (float, optional): 统一控制所有 colorbar 的 robust 百分位数。
            例如 robust=95 表示用 95% 分位数作为 colorbar 上限。
            若为 None，则各子图使用各自的默认值（散度/涡度/非地转风默认 95，
            地转残差默认 85）。

    Returns:
        matplotlib.figure.Figure: 包含 6 个子图的 Figure 对象
    """
    n_panels = 5 + (1 if T is not None and p is not None else 0)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()

    plot_divergence(u, v, lat, lon, ax=axes[0], robust=robust)
    plot_vorticity(u, v, lat, lon, ax=axes[1], robust=robust)
    plot_ageostrophic_wind(u, v, phi, lat, lon, ax=axes[2], robust=robust)
    plot_geostrophic_residual(u, v, phi, lat, lon, ax=axes[3], robust=robust)
    plot_power_spectrum(phi, field_ref=phi_ref, ax=axes[4], lat=lat)

    if T is not None and p is not None:
        plot_hydrostatic_residual(phi if phi.ndim == 3 else np.expand_dims(phi, axis=0),
                                  T, p, ax=axes[5])
    else:
        axes[5].axis("off")

    fig.suptitle("Balance Diagnostics", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()
    return fig
