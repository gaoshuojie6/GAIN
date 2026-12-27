"""Reproduce the measured spatial layout with the accepted Figure 9 values."""
from hashlib import sha256
from pathlib import Path
import csv
import importlib.util
import json

import cartopy.crs as ccrs
from cartopy.mpl.feature_artist import FeatureArtist
from cartopy.mpl.gridliner import Gridliner
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

HERE = Path(__file__).resolve().parent
from cartopy.util import add_cyclic_point
import mpl_style as style

def map_panels(axes, data, key, norm, cmap):
    map_options = style.map_style()
    for ax in axes:
        ax.set_global()
        ax.set_facecolor(".94")
        ax.gridlines(crs=ccrs.PlateCarree(), xlocs=style.geographic_ticks(-180, 180, 60),
                     ylocs=style.geographic_ticks(-60, 60, 30), color=".57", alpha=.45,
                     linewidth=.28, linestyle=(0, (1, 3)), zorder=2)
        coast = ax.coastlines(**map_options["coastline"], alpha=.56, zorder=3)
        coast.set_rasterized(True)
        ax.spines["geo"].set_linewidth(.5)
    active = data[key+"_active"]
    field = np.ma.masked_where(~active, data[key+"_background"])
    wrapped, x = add_cyclic_point(field, coord=data["longitude"])
    mesh = axes[0].pcolormesh(x, data["latitude"], wrapped, transform=ccrs.PlateCarree(),
                              shading="auto", cmap=cmap, norm=norm, rasterized=True, zorder=1)
    axes[1].set_facecolor("white")
    iy, ix = np.nonzero(data[key+"_observed"])
    axes[1].scatter(data["longitude"][ix], data["latitude"][iy], c=data[key+"_observation"][iy, ix],
                    cmap=cmap, norm=norm, s=5., edgecolors=".20", linewidths=.17,
                    transform=ccrs.PlateCarree(), zorder=4)
    return mesh


table=HERE/"data/profiles.csv"
map_file=HERE/"data/guidance_weights.npz"
with table.open() as stream:
    rows=list(csv.DictReader(stream))
with np.load(map_file) as fields:
    guidance=dict(fields)
assert len(rows)==405 and all(int(row["updates"])==24 for row in rows)
pressure=np.array(sorted({int(row["pressure_hpa"]) for row in rows}))
assert len(pressure)==27

ref=json.loads((HERE/"reference_geometry.json").read_text())
W,H=ref["dimensions"]
def rect(box):
    left,top,right,bottom=box
    return [left/W,1-bottom/H,(right-left)/W,(bottom-top)/H]
def text_y(pixels):
    return 1-pixels/H

ranges={
    "u":((-1.46,1.46),(-1,0,1)),
    "v":((-1.46,1.46),(-1,0,1)),
    "T":((-2.46,3.14),(-2,0,2)),
    "q":((-3.34,8.65),(-3,0,5)),
    "Z":((-3.34,8.65),(-3,0,5)),
}
styles={
    "low":("Bottom 20% spread regions","#487ba2",1.05),
    "middle":("Middle 60%","#c97949",1.05),
    "high":("Top 20% spread regions","#b01b45",2.10),
}
profiles={}
for row in rows:
    key=(row["variable"],row["stratum"],int(row["pressure_hpa"]))
    assert key not in profiles
    profiles[key]=tuple(float(row[name]) for name in ("median_reduction_pct","ci_lower_pct","ci_upper_pct"))
width=168/25.4
with style.publication_context():
    fig=plt.figure(figsize=(width,width*H/W))
    panel_labels=[
        fig.text(36/W,text_y(68),"a",fontsize=9.4,weight="bold",va="baseline"),
        fig.text(38/W,text_y(851),"b",fontsize=9.4,weight="bold",va="baseline"),
    ]
    fig.text(90/W,text_y(68),"Flow guidance vs. static guidance",fontsize=8.8,weight="bold",va="baseline")
    fig.text(91/W,text_y(851),"Flow guidance weights",fontsize=8.8,weight="bold",va="baseline")

    axes=[]
    for (v,(limits,ticks)),box in zip(ranges.items(),ref["profile_axes"],strict=True):
        ax=fig.add_axes(rect(box),sharey=axes[0] if axes else None)
        axes.append(ax)
        series={band:np.array([profiles[v,band,int(p)] for p in pressure]) for band in styles}
        content=np.concatenate([series["high"][:,1:].ravel(),*[values[:,0] for values in series.values()]])
        assert content.min()>=limits[0] and content.max()<=limits[1],v
        ax.fill_betweenx(pressure,series["high"][:,1],series["high"][:,2],color="#dc4466",
                         alpha=.17,linewidth=0,zorder=1)
        ax.axvline(0,color=".57",linestyle="--",linewidth=.69,zorder=.8)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color=".76",linestyle="--",linewidth=.48)
        for band,(label,color,lw) in styles.items():
            ax.plot(series[band][:,0],pressure,color=color,linewidth=lw,label=label,
                    solid_capstyle="butt",zorder=3 if band=="high" else 2)
        ax.set_ylim(1050,50)
        ax.set_xlim(*limits)
        ax.set_yticks((100,250,500,700,850,1000))
        ax.set_xticks(ticks,[f"{n:g}%".replace("-","−") for n in ticks])
        ax.tick_params(which="major",length=2.45,pad=1.65,labelsize=8.1)
        ax.spines[["top","right"]].set_visible(False)
        ax.spines[["bottom","left"]].set_linewidth(.59)
        ax.spines[["bottom","left"]].set_color("#202020")
        if v!="u":
            ax.tick_params(axis="y",labelleft=False)
        else:
            ax.tick_params(axis="y",pad=1.1)
        fig.text((box[0]+box[2])/(2*W),text_y(142),rf"$\mathit{{{v}}}$",
                 fontsize=9.2,ha="center",va="baseline")

    pressure_label=fig.text(44/W,text_y(379),"Pressure (hPa)",fontsize=8.65,ha="center",va="center",rotation=90)
    xlabel=fig.text(1422/W,text_y(688),"RMSE reduction relative to static guidance",fontsize=8.4,ha="center",va="baseline")
    handles,names=axes[0].get_legend_handles_labels()
    legend=fig.legend(handles,names,loc="center",bbox_to_anchor=(.50,text_y(750)),
                      ncol=3,fontsize=8.0,frameon=False,handlelength=1.55,
                      handletextpad=.55,columnspacing=1.33,borderpad=0)

    maps, headings, terms = [], [], []
    weight_norm=Normalize(vmin=0,vmax=2)
    for group,(channel,symbol) in enumerate((("z500",r"$Z_{500}$"),("u850",r"$u_{850}$"))):
        boxes=ref["map_axes"][group*2:group*2+2]
        pair=[fig.add_axes(rect(box),projection=ccrs.Robinson()) for box in boxes]
        mesh=map_panels(pair,guidance,channel,weight_norm,"RdBu_r")
        for box,ax,term in zip(boxes,pair,("Background","Obs."),strict=True):
            for artist in ax.get_children():
                if isinstance(artist,Gridliner):
                    artist.remove()
                elif isinstance(artist,FeatureArtist):
                    artist.set_edgecolor("#202020")
                    artist.set_alpha(.85)
                    artist.set_linewidth(.43)
            ax.spines["geo"].set_edgecolor("#202020")
            ax.spines["geo"].set_linewidth(.55)
            terms.append(fig.text((box[0]+box[2])/(2*W),text_y(976),term,
                                  fontsize=8.45,ha="center",va="baseline"))
        center=(boxes[0][0]+boxes[-1][2])/(2*W)
        headings.append(fig.text(center,text_y(922),symbol,fontsize=9.6,ha="center",va="baseline"))
        maps.extend(pair)

    bar_ax=fig.add_axes(rect(ref["colorbar"]))
    cb=fig.colorbar(mesh,cax=bar_ax,orientation="horizontal",ticks=np.linspace(0,2,5))
    cb.outline.set_linewidth(.55)
    cb.ax.tick_params(length=2.25,pad=2.0,labelsize=8.15)
    figure_bar_label=fig.text(.50,text_y(1488),"Guidance weight",fontsize=8.65,ha="center",va="baseline")

    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    def box(artist):
        return artist.get_window_extent(renderer)
    tick_boxes=[box(t) for ax in axes for t in ax.get_xticklabels()]
    assert all(not b.overlaps(other) for i,b in enumerate(tick_boxes) for other in tick_boxes[i+1:])
    clearance=1.1*fig.dpi/72

    def clear_below(text, boxes):
        current=box(text)
        relevant=[x for x in boxes if x.x1>=current.x0 and x.x0<=current.x1]
        shift=max(0.,current.y1+clearance-min(x.y0 for x in relevant)) if relevant else 0.
        text.set_y(text.get_position()[1]-shift/fig.bbox.height)
        return shift*H/fig.bbox.height

    x_adjustment=clear_below(xlabel,tick_boxes)
    bar_adjustment=clear_below(figure_bar_label,[box(t) for t in cb.ax.get_xticklabels()])
    above=box(xlabel)
    key_box=box(legend)
    key_adjustment=max(0.,key_box.y1+clearance-above.y0)
    if key_adjustment:
        legend.set_bbox_to_anchor((.50,text_y(750)-key_adjustment/fig.bbox.height),transform=fig.transFigure)
    fig.canvas.draw()
    bad=[b for b in tick_boxes if b.overlaps(box(xlabel))]
    assert not bad
    assert not box(legend).overlaps(box(xlabel))
    assert not box(legend).overlaps(box(panel_labels[1]))
    assert all(box(term).y0>box(ax).y1 for term,ax in zip(terms,maps,strict=True))
    for i,heading in enumerate(headings):
        assert all(not box(heading).overlaps(box(term)) for term in terms[2*i:2*i+2])
    assert not any(box(t).overlaps(box(figure_bar_label)) for t in cb.ax.get_xticklabels())

    def normalized_box(ax):
        x0,y0,x1,y1=ax.get_position().extents
        return np.array([x0*W,(1-y1)*H,x1*W,(1-y0)*H])
    error={group:float(np.max(np.abs(np.array([normalized_box(ax) for ax in subset])-np.asarray(ref[key]))))
           for group,subset,key in (("profiles",axes,"profile_axes"),("maps",maps,"map_axes"),
                                    ("colorbar",[bar_ax],"bar_boxes"))}
    assert error["profiles"]<.1 and error["maps"]<8 and error["colorbar"]<.1,error

    style.save_figure(fig,HERE/"fig9_spatial_match",final_width_in=width,
                     creator="GAIN paired guidance experiments",
                     layout={"data_axes":[*axes,*maps],"logical_panel_count":2,"panel_labels":panel_labels,
                             "legend_groups":{"Spread":(legend,tuple(axes))},
                             "legend_collision_artists":{"RMSE axis title":xlabel,"Panel b label":panel_labels[1]}})
    plt.close(fig)
