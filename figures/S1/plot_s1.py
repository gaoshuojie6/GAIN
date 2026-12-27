"""Reproduce Figure S1 with python plot_s1.py and the adjacent CSV.

Requires numpy, pandas and matplotlib. Only the 300 dpi PNG is written.
Each CSV record gives one quantity at one hour, pressure level or degree.
a: A2_error_budget, global Flow MSE over 24 cases. Hour 0 uses mse_previous.
b: A3_innovation, actual_sd is RMS O minus B and predicted_sd is total spread.
c: A4_spectra, use the ratio of flow to observation-only analysis error powers.
Reference and spread powers are retained for completeness and are not plotted.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
data = pd.read_csv(ROOT / "figS1_cycling_diagnostics.csv", float_precision="round_trip")

def panel(letter, coordinate, count):
    d = data[data.panel == letter]
    if len(d) != count or not d.coordinate.eq(coordinate).all() or not np.isfinite(d.value).all():
        raise ValueError(f"Invalid input for panel {letter}")
    return d.pivot(index=["variable", "position"], columns="quantity", values="value")

steps = panel("a", "hour", 52).rename(columns={"analysis_mse": "analysis", "background_mse": "background"})
profile = panel("b", "pressure_hPa", 108 * 2)
spectra = panel("c", "degree", 178 * 4)
fields = {"Z500": r"$Z_{500}$ (gpm)", "T850": r"$T_{850}$ (K)",
          "u850": r"$u_{850}$ (m s$^{-1}$)", "q850": r"$q_{850}$ (g kg$^{-1}$)"}
profiles = {"Z": r"$Z$ (gpm)", "T": r"$T$ (K)", "u": r"$u$ (m s$^{-1}$)", "q": r"$q$ (g kg$^{-1}$)"}
levels = [1000,975,950,925,900,875,850,825,800,775,750,700,650,600,550,500,
          450,400,350,300,250,225,200,175,150,125,100]

def verify():
    # Report of 25 December 2026, A2, A3 and A4.
    checks = {"Z500":[19.03,20.48,20.45,21.78,21.73,22.88],
              "T850":[1.83,1.25,1.13,.96,1.11,.90],
              "u850":[2.16,1.66,1.30,1.32,1.52,1.62],
              "q850":[.41,.32,.04,.09,-.19,-.30]}
    for v, target in checks.items():
        d=steps.loc[v].sort_index()
        if d.index.tolist()!=list(range(7)) or not np.isfinite(d.analysis).all() or not (d.analysis>0).all() or not (d.background.iloc[1:]>0).all():
            raise ValueError(v)
        removed=100*(1-d.analysis.iloc[1:]/d.background.iloc[1:])
        np.testing.assert_allclose(removed,target,atol=.02,rtol=0)
        print(f"PASS a {v} MSE reduction (%)",removed.round(4).tolist())
    for v,p,actual,predicted in [('Z',500,12.261,11.910),('T',850,.682,.503),('u',850,.843,.586),('q',850,.370,.249)]:
        d=profile.loc[v]
        if sorted(d.index)!=sorted(levels) or not np.isfinite(d.to_numpy()).all() or not (d.actual_sd>d.predicted_sd).all():
            raise ValueError(f"Innovation checks failed for {v}")
        x=d.loc[p,['actual_sd','predicted_sd']].to_numpy()
        np.testing.assert_allclose(x,[actual,predicted],atol=.0011,rtol=0)
        print(f"PASS b {v}{p} RMS innovation and total spread", x.tolist(), "all 27 levels checked")
    for v,targets in [('Z500',[.873,.941]),('u250',[.930,.973])]:
        d=spectra.loc[v].sort_index()
        if d.index.tolist()!=list(range(1,90)) or not (d[['flow','obs_only']]>0).all().all():
            raise ValueError(v)
        ratios=np.sqrt(d.flow/d.obs_only)
        if not ratios.between(.78,1.02).all():
            raise ValueError(f"Clipping risk for {v}")
        band=[np.sqrt(g.flow.sum()/g.obs_only.sum()) for g in (d.loc[:20],d.loc[21:])]
        np.testing.assert_allclose(band,targets,atol=.0011,rtol=0)
        print(f"PASS c {v} amplitude ratios, degrees 1–20 and 21–89", *band)
verify()

NAVY,GREY,INK="#1F507A","#8A9299","#212830"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.labelsize":9,"axes.titlesize":9,
    "legend.fontsize":8.5,"legend.frameon":False,"xtick.labelsize":8,"ytick.labelsize":8,
    "axes.linewidth":.5,"axes.edgecolor":"#56616B","axes.spines.top":False,"axes.spines.right":False,
    "axes.grid":True,"grid.color":"#D5DADF","grid.linewidth":.5,"axes.axisbelow":True,
    "xtick.major.width":.5,"ytick.major.width":.5,"xtick.major.size":2.5,"ytick.major.size":2.5})
W,H=168/25.4*72,425
fig=plt.figure(figsize=(W/72,H/72))

def row(y,letter,title,handles=None):
    fig.text(4/W,1-y/H,letter,weight='bold',size=12,color=INK,va='center')
    fig.text(19/W,1-y/H,title,weight='bold',size=9,color=INK,va='center')
    if handles:
        fig.legend(handles=handles,loc="center right",bbox_to_anchor=(.991,1-y/H),
                   ncols=2,borderaxespad=0,borderpad=0,handlelength=2.25,
                   columnspacing=1.55,handletextpad=.75)

def axes(top,bottom,n,gap):
    width=(W-44-7.25-(n-1)*gap)/n
    return [fig.add_axes([(44+j*(width+gap))/W,1-bottom/H,width/W,(bottom-top)/H]) for j in range(n)]

row(12,'a','Background and analysis RMSE',[
    Line2D([],[],color=NAVY,ls='none',marker='o',mfc=face,ms=4.5,label=name)
    for face,name in [('white','Background'),(NAVY,'Analysis')]])
ticks=[[9.6,10.2,10.8],[1.260,1.275,1.290,1.305],[2.375,2.400,2.425,2.450],[1.453,1.456,1.459,1.462]]
for j,(ax,v) in enumerate(zip(axes(41.5,109.5,4,34.2),fields)):
    d=steps.loc[v].sort_index()
    x=np.r_[0,np.repeat(np.arange(1,7),2)]
    y=np.sqrt(np.r_[d.loc[0,'analysis'],d.loc[1:6,['background','analysis']].values.ravel()])
    ax.plot(x,y,lw=1.05,color=NAVY)
    ax.plot(x[1::2],y[1::2],'o',color=NAVY,mfc='white',ms=4,mew=1.05)
    ax.plot(x[::2],y[::2],'o',color=NAVY,ms=3.9)
    ax.set_xticks([0,2,4,6])
    ax.set_yticks(ticks[j])
    ax.set_xlim(-.36,6.36)
    pad=.1*np.ptp(y)
    ax.set_ylim(min(y.min()-pad,ticks[j][0]-.018*np.ptp(y)),y.max()+pad)
    ax.set_title(fields[v],pad=4)
    if not j: ax.set_ylabel('RMSE')
fig.text(.539,1-130/H,'Assimilation hour',ha='center',va='center',fontsize=8.5)

dash=(0,(4,1.8))
row(152,'b','Innovation statistics',[
    Line2D([],[],color=INK,lw=1.4,label='RMS innovation (O − B)'),
    Line2D([],[],color=NAVY,ls=dash,lw=1.4,label='Total spread')])
for j,(ax,v) in enumerate(zip(axes(182,271.3,4,18.5),profiles)):
    d=profile.loc[v].sort_index()
    ax.plot(d.actual_sd,d.index,color=INK,lw=1.45)
    ax.plot(d.predicted_sd,d.index,color=NAVY,ls=dash,lw=1.4)
    ax.set_title(profiles[v],pad=4)
    ax.set_ylim(1000,100)
    ax.set_yticks([1000,850,700,500,300,100])
    ax.tick_params(labelleft=(j==0))
    if not j: ax.set_ylabel('Pressure (hPa)')
    ax.set_xlim(left=0)
    ax.xaxis.set_major_locator(MaxNLocator(4))

row(301,'c','Error amplitude at hour 6, flow guidance / observations only')
for j,(ax,v) in enumerate(zip(axes(330.7,390.3,2,24.5),('Z500','u250'))):
    d=spectra.loc[v].sort_index()
    ax.set_xscale('log')
    ax.axhline(1,color='#56616B',lw=.8)
    ax.axvline(20,color=GREY,ls=':',lw=1)
    ax.plot(d.index,np.sqrt(d.flow/d.obs_only),color=NAVY,lw=1.35)
    ax.set_xlim(1,89)
    ax.set_xticks([1,2,5,10,20,50])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'))
    ax.set_yticks([.8,.9,1.])
    ax.set_ylim(.78,1.02)
    ax.tick_params(labelleft=(j==0))
    if not j: ax.set_ylabel('Ratio')
    ax.set_title([r'$Z_{500}$',r'$u_{250}$'][j],pad=4)
fig.text(.539,1-412/H,'Spherical harmonic degree',ha='center',va='center',fontsize=8.5)

fig.savefig(ROOT / "figS1_cycling_diagnostics.png", dpi=300)
