from pathlib import Path
import json,sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import csv,hashlib

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/"plot_style"))
from mpl_style import set_publication_style,save_figure
set_publication_style()
report=json.loads((root/"diagnostics.json").read_text())
calendar=[f"2024{month:02}14{hour:02}" for month in range(1,13) for hour in (0,14)]
assert list(report)==calendar and all(set(x)=={"era5",*map(str,range(10))} for x in report.values())
with (root/"summary.csv").open(newline="") as f:
    rows=list(csv.DictReader(f))
assert len(rows)==63
flow="#2f6f9f"
base="#666666"
sample=next(iter(report.values()))["era5"]
metrics=[("spt",np.arange(5,180,10)/60,"Surface pressure\ntendency",r"hPa h$^{-1}$"),
         ("hydro",sample["layers"],"Hydrostatic balance","Equivalent temperature residual (K)"),
         ("geo",sample["levels"],"Geostrophic balance",r"Ageostrophic wind RMS (m s$^{-1}$)")]
fig,axes=plt.subplots(1,3,figsize=(6.614173228346457,3.55))
fig.subplots_adjust(left=.10,right=.985,bottom=.29,top=.81,wspace=.49)
summaries={}
for i,(key,coord,title,label) in enumerate(metrics):
    ax=axes[i]
    data=np.array([[date[str(k)][key] for k in range(10)] for date in report.values()])
    era=np.array([d["era5"][key] for d in report.values()])
    assert np.isfinite(data).all() and np.isfinite(era).all() and data.shape==(24,10,len(coord)) and era.shape==(24,len(coord))
    lower,upper=np.quantile(data.reshape(240,len(coord)),[.025,.975],axis=0)
    assert np.all(lower<=upper)
    a=data.mean(axis=1).mean(axis=0)
    b=era.mean(axis=0)
    source=[row for row in rows if row['diagnostic']==key]
    for field,measured in (('coordinate',coord),('flow_mean',a),('era5_mean',b),
                             ('flow_member_p025',lower),('flow_member_p975',upper)):
        np.testing.assert_allclose([float(r[field]) for r in source],measured,atol=1e-12,rtol=0)
    summaries[key]=dict(coordinate=list(coord),flow_mean=a.tolist(),era5_mean=b.tolist(),
                        member_p025=lower.tolist(),member_p975=upper.tolist())
    if i==0:
        ax.fill_between(coord,lower,upper,color=flow,alpha=.22,lw=0)
        ax.plot(coord,b,color=base,ls="--",lw=1.35)
        ax.plot(coord,a,color=flow,lw=1.55)
        ax.set(xlim=(0,3),xticks=[0,1,2,3],xlabel="Hours after initialization",ylabel=label)
        ax.yaxis.set_major_locator(MaxNLocator(5))
    else:
        ax.fill_betweenx(coord,lower,upper,color=flow,alpha=.22,lw=0)
        ax.plot(b,coord,color=base,ls="--",lw=1.35)
        ax.plot(a,coord,color=flow,lw=1.55)
        ax.set(ylim=(1000,100),yticks=[1000,850,700,500,300,200,100],
               xlabel=label.replace(" residual","\nresidual") if i==1 else label.replace(" (","\n("),ylabel="Pressure (hPa)")
        ax.xaxis.set_major_locator(MaxNLocator(4))
    assert len(ax.lines)==2 and len(ax.collections)==1
    # Verify the displayed coordinates, including both boundaries of the empirical band.
    for line,values in zip(ax.lines,[b,a],strict=True):
        xy=line.get_xydata()
        np.testing.assert_allclose(xy[:,int(i>0)],coord,atol=1e-12,rtol=0)
        np.testing.assert_allclose(xy[:,int(i==0)],values,atol=1e-12,rtol=0)
    vertices=ax.collections[0].get_paths()[0].vertices
    for j,c in enumerate(coord):
        loc=vertices[vertices[:,int(i>0)]==c,int(i==0)]
        np.testing.assert_allclose([loc.min(),loc.max()],[lower[j],upper[j]],atol=1e-12,rtol=0)
    lo,hi=sorted(ax.get_ylim() if i==0 else ax.get_xlim())
    assert lo<=min(lower.min(),a.min(),b.min())<=max(upper.max(),a.max(),b.max())<=hi
    ax.set_title(title,loc="left",fontsize=9,weight="bold")
    ax.text(-.17,1.05,"abc"[i],transform=ax.transAxes,fontsize=12,fontweight="bold",va="bottom")
    ax.grid(axis="y",color=".88",lw=.5)
    ax.tick_params(labelsize=8,length=2.3,pad=2)
    ax.xaxis.label.set_size(8)
    ax.yaxis.label.set_size(8)
    ax.spines[["right","top"]].set_visible(False)
legend=[Line2D([],[],color=base,ls="--",lw=1.35,label="ERA5 mean"),
        Line2D([],[],color=flow,lw=1.55,label="Flow guidance mean")]
fig.legend(handles=legend,loc="lower center",bbox_to_anchor=(.54,.053),ncol=2,
           columnspacing=1.15,handletextpad=.45,frameon=False,fontsize=8)
fig.canvas.draw()
all_labels=[]
for ax in axes:
    all_labels.extend([ax.xaxis.label,ax.yaxis.label,ax._left_title,*ax.texts])
    for axis,limits in ((ax.xaxis,ax.get_xlim()),(ax.yaxis,ax.get_ylim())):
        lo,hi=sorted(limits)
        all_labels.extend(tick.label1 for tick in axis.get_major_ticks() if lo<=tick.get_loc()<=hi)
boxes=[(t.get_text(),t.get_window_extent()) for t in all_labels if t.get_text()]
for j,(name,bb) in enumerate(boxes):
    assert fig.bbox.contains(bb.x0,bb.y0) and fig.bbox.contains(bb.x1,bb.y1), name
    assert not any(bb.overlaps(other) for _,other in boxes[j+1:]),(name,[s for s,bx in boxes[j+1:] if bb.overlaps(bx)])
out=save_figure(fig,root/'fig10_physical_balance',dpi=320,final_width_in=168/25.4,
   creator='GAIN physical balance diagnostics',
   layout=dict(data_axes=list(axes),logical_panel_count=3,panel_labels=[ax.texts[0] for ax in axes],
      legend_groups={'Initial states':(fig.legends[0],tuple(axes))},
      legend_collision_artists={f'x-axis title {i}':ax.xaxis.label for i,ax in enumerate(axes)}))
plt.close(fig)
