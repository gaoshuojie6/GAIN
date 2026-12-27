from pathlib import Path
import sys

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"plot_style"))
from mpl_style import map_style, set_publication_style

root = Path(__file__).resolve().parent
data = np.load(root/"fields.npz", allow_pickle=False)
lat, lon = data["lat"], data["lon"]
area = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], (len(lat), len(lon)))
projection = ccrs.Robinson(central_longitude=.5)
order = np.argsort((lon+179)%360-179)
lon_edges = np.arange(-179.5, 181., 1.)
lon_edges[[0,-1]] += [1e-6,-1e-6]
lat_edges = np.clip(np.r_[lat-.5,lat[-1]+.5],-90,90)
geographic = ccrs.PlateCarree()
blue = "#23678d"
dot = dict(s=1.15, facecolors="white", edgecolors="#393939", linewidths=.16)
set_publication_style()
fig = plt.figure(figsize=(6.614173228346457, 4.35), facecolor="white")
grid = fig.add_gridspec(3, 4, left=.073, right=.973, top=.89, bottom=.135,
                        hspace=.50, wspace=.10)
row_specs = [
    (r"$Z_{500}$", "gpm", "viridis", (4400, 6000), [4400,4800,5200,5600,6000]),
    (r"$T_{850}$", "K", "RdBu_r", (235,310), [240,255,270,285,300]),
    (r"$u_{850}$", r"m s$^{-1}$", "RdBu_r", (-30,30), [-30,-15,0,15,30]),
]

titles = ("ERA5", "Ensemble mean", "Ensemble spread", "Absolute error")
limits_error = (40, 5, 8)
for i, (name, unit, color, limits, ticks) in enumerate(row_specs):
    members = data["ensemble"][i].astype(float)
    truth = data["truth"][i].astype(float)
    valid = data["support"][i] & np.isfinite(truth) & np.isfinite(members).all(0) & (abs(lat[:, None]) < 90)
    mean = members.mean(0)
    spread = members.std(0, ddof=1)
    error = np.abs(mean-truth)
    rmse = np.sqrt(np.average(error[valid]**2, weights=area[valid]))
    rms_spread = np.sqrt(np.average(spread[valid]**2, weights=area[valid]))
    axes, meshes = [], []
    for j, field in enumerate((truth, mean, spread, error)):
        ax = fig.add_subplot(grid[i,j], projection=projection)
        ax.set_global()
        ax.spines["geo"].set_linewidth(.4)
        ax.set_facecolor("#ededed")
        lo, hi = limits if j<2 else (0,limits_error[i])
        mesh = ax.pcolormesh(lon_edges,lat_edges,np.ma.masked_invalid(np.where(valid,field,np.nan)[:,order]),
                             transform=geographic,cmap=color if j<2 else "YlOrRd",
                             vmin=lo,vmax=hi,shading="auto",rasterized=True)
        if i == 0 and j < 2:
            ax.contour(
                (lon_edges[:-1] + lon_edges[1:]) / 2, lat,
                np.where(valid, field, np.nan)[:, order],
                levels=np.arange(4400, 6001, 80), colors="#252525",
                linewidths=.34, alpha=.75, transform=geographic,
            )
        ax.coastlines(**map_style()["coastline"],alpha=.55).set_rasterized(True)
        if j in (2, 3):
            y,x=np.where(data["obs"][i]&valid)
            ax.scatter(lon[x],lat[y],transform=geographic,zorder=5,**dot)
        if j in (2, 3):
            label = f"RMS spread = {rms_spread:.2f}" if j == 2 else f"RMSE = {rmse:.2f}"
            ax.text(.5, 1.045, label, transform=ax.transAxes,
                    ha="center", va="bottom", fontsize=8.4)
        if i==0:
            box=ax.get_position()
            fig.text((box.x0+box.x1)/2,.956,titles[j],ha="center",fontsize=9,fontweight="bold")
        axes.append(ax)
        meshes.append(mesh)
    boxes=[ax.get_position() for ax in axes]
    for left,right in ((0,1),(2,3)):
        x0=boxes[left].x0+.012
        width=boxes[right].x1-.012-x0
        cb_ax=fig.add_axes([x0,boxes[left].y0-.029,width,.011])
        cb=fig.colorbar(meshes[right],cax=cb_ax,orientation="horizontal",
                        ticks=ticks if left==0 else np.linspace(0,limits_error[i],5),
                        extend="both" if left==0 else "max")
        cb.ax.tick_params(labelsize=8,length=2,pad=2)
        cb.outline.set_linewidth(.35)
    fig.text(.042,(boxes[0].y0+boxes[0].y1)/2,f"{name} ({unit})",rotation=90,ha="center",va="center")
    fig.text(.018,boxes[0].y1+.015,"abc"[i],fontweight="bold",fontsize=12)
    print(name, rmse, int(valid.sum()))
fig.legend(handles=[Line2D([],[],marker="o",color="none",markerfacecolor="white",markeredgecolor="#393939",
                           markersize=4,label="Assimilated locations")],loc="lower center",
           bbox_to_anchor=(.52,.018),frameon=False,fontsize=8)
for ext in ("png","pdf"):
    fig.savefig(root/f"fig4_coldstart_four_maps_contours.{ext}",dpi=320,facecolor="white")
