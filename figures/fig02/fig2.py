"""GAIN Fig. 2. Replot archived 200-time comparisons with the same data order in a, b and c.
Run with Python 3, numpy, Matplotlib, cartopy, netCDF4 and a Natural Earth 10m coastline.
The included style snapshot checks physical text sizes and layout at 168 mm.
"""
from pathlib import Path
import os,sys,hashlib,json
from math import floor,ceil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import LogLocator,NullFormatter
from netCDF4 import Dataset
import cartopy.crs as crs
import cartopy.io.shapereader as shp
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'plot_style'))
import mpl_style as style
style.set_publication_style(overrides={'axes.spines.top':True,'axes.spines.right':True,'axes.labelpad':2.0,'xtick.major.pad':2,'ytick.major.pad':2})
def load(name,sha):
    path=ROOT/'data'/('comparison_'+name+'.nc')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
    with Dataset(str(path)) as ds:
        assert list(ds['dataset'][:])==['Generated','ERA5']
        return {k:np.asarray(v[:]) for k,v in ds.variables.items()}
maps=load('maps','4ffc47628a8a061aaddf7014c83c75bea479142d246dadbb36ec132897c584e1')
wind=load('zonal_wind','ab1969a44472f1114b037e7f67610f4c58750ec0d3c6ae954954744c02070fe3')
sp=load('spectra','f8ff7a373731916ab594e281c0490722d462370a602bbdaea5e9098c09513d19')
assert sp['sample_time'].shape==(2,200) and np.array_equal(*sp['sample_time'])
def limits(arr,low,high,step):
    return (step*floor(min(low,arr.min())/step),step*ceil(max(high,arr.max())/step))
W,H=168/25.4*72,417
fig=plt.figure(figsize=(W/72,H/72),dpi=144)
def pos(x,y,w,h):return (x/W,1-(y+h)/H,w/W,h/H)
def text(x,y,s,**kw):return fig.text(x/W,1-y/H,s,va='center',ha='center',**kw)
labels=[text(x,y,s,fontsize=12,fontweight='bold') for x,y,s in [(8,9,'a'),(8,216,'b'),(165,216,'c')]]
axes=[];specax=[];colors=[]
coastline=style.map_style()['coastline']
coastpath=shp.natural_earth(resolution=coastline['resolution'],category='physical',name='coastline')
# Preserve the published projections, limits, pressure levels and native comparison arrays.
varc=LinearSegmentedColormap.from_list('white_to_red',[(1,1,1),(1,.90,.80),(1,.6,.4),(.90,.20,.10),(.60,0,0)])
info=[('t850_mean','RdBu_r',(240,300,10),r'$T_{850}$ (K)',10),('z500_mean','viridis',(4900,5900,100),r'$Z_{500}$ (gpm)',200),('t850_variance',varc,(0,250,50),r'$T_{850}$ variance (K$^2$)',50),('z500_variance','YlGnBu',(0,26000,5000),r'$Z_{500}$ variance (gpm$^2$)',15000)]
names=['Generated','ERA5']
for row in [0,1]:
    y=19+row*94
    text(12,y+26.5,['Mean','Variance'][row],rotation=90)
    for col in [0,1]:
        key,cm,lim,title,step=info[2*row+col];var=maps[key]
        vmin,vmax=limits(var,*lim)
        x=26+col*228
        for i,name in enumerate(names):
            X=x+i*111
            ax=fig.add_axes(pos(X,y,106,54),projection=crs.Robinson())
            axes.append(ax)
            im=ax.pcolormesh(maps['lon'],maps['lat'],var[i],transform=crs.PlateCarree(),cmap=cm,vmin=vmin,vmax=vmax,rasterized=True)
            ax.coastlines(resolution=coastline['resolution'],linewidth=.31,color='0.23',rasterized=True)
            ax.set_global()
            ax.spines['geo'].set_linewidth(.45)
            if row==0:text(X+53,10,name)
        cax=fig.add_axes(pos(x+10,y+58,196,4.6))
        ticks=np.arange(vmin,vmax+0.01,step)
        if ticks[-1]!=vmax:ticks=np.append(ticks,vmax)
        bar=fig.colorbar(im,cax=cax,orientation='horizontal',ticks=ticks)
        cax.tick_params(labelsize=8,length=2.2,pad=1.5)
        cax.set_xlabel(title,fontsize=8.5,labelpad=1.0)
        colors.append((key,vmin,vmax))
for j,(name,lab,unit) in enumerate([('z500',r'$Z_{500}$','gpm'),('t850',r'$T_{850}$','K')]):
    ax=fig.add_axes(pos(40,230+89*j,111,54))
    axes.append(ax);specax.append(ax)
    power=sp[name+'_power_mean']
    wave=sp['wavelength_km']
    for k in (0,1):
        ax.loglog(wave,power[k],color=['#286ea4','#1e2124'][k],lw=[1.1,1.05][k],
                  linestyle=['-',(0,(4,2.8))][k],label=names[k])
    ax.set_title(lab,fontsize=9,pad=3)
    ax.invert_xaxis()
    ax.set_xticks([1e3,1e4])
    ax.set_ylabel('Power ('+unit+r'$^2$)',fontsize=8.5)
    ax.set_yticks([1,1e3,1e6] if j==0 else [.1,1e2,1e5])
    ax.tick_params(axis='both',labelsize=8,length=2.8)
    ax.tick_params(axis='both',which='minor',length=1.5)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(True,alpha=.28,which='major',linewidth=.35)
    if j==1:ax.set_xlabel('Wavelength (km)',fontsize=8.5)
peaks={}
wmin,wmax=limits(wind['u_mean'],-14,35,7)
for i,name in enumerate(names):
    ax=fig.add_axes(pos(199+114*i,230,106,143))
    axes.append(ax)
    field=wind['u_mean'][i];lat=wind['lat'];p=wind['plev']
    im=ax.contourf(lat,p,field,levels=np.linspace(wmin,wmax,50),cmap='RdBu_r',extend='both')
    im.set_rasterized(True)
    ax.set_title(name,fontsize=9,pad=3)
    ax.set_ylim(1000,100);ax.set_xlim(-80,80);ax.set_xticks([-60,0,60]);ax.set_yticks([100,300,500,700,900,1000])
    ax.set_xlabel('Latitude',fontsize=8.5)
    ax.tick_params(labelsize=8,length=3,labelleft=i==0)
    if i==0:ax.set_ylabel('Pressure (hPa)',fontsize=8.5)
    peaks[name]={}
    for h,sgn in [('NH',1),('SH',-1)]:
        ij=np.unravel_index(np.nanargmax(np.where((sgn*lat>0)[None,:],field,np.nan)),field.shape)
        peaks[name][h]=[int(lat[ij[1]]),int(p[ij[0]]),float(field[ij])]
cbar=fig.colorbar(im,cax=fig.add_axes(pos(427,230,6.8,143)),ticks=np.arange(wmin,wmax+.1,7))
cbar.ax.set_ylabel(r'Zonal wind (m s$^{-1}$)',fontsize=8.5,labelpad=2.5)
cbar.ax.tick_params(labelsize=8,length=2.5)
leg=fig.legend(*specax[0].get_legend_handles_labels(),loc='center',bbox_to_anchor=(95.5/W,9.4/H),ncol=2,frameon=False,borderpad=0,handlelength=2.6,handletextpad=.6)
fig.canvas.draw()
from matplotlib.text import Text
for t in fig.findobj(Text):
    box=t.get_window_extent()
    if t.get_visible() and t.get_text() and (box.x0<0 or box.x1>fig.bbox.width):
        print("Check text bounds", t.get_text(),box.bounds)
print('MAP LIMITS',colors,'WIND',wmin,wmax,peaks)
style.save_figure(fig,ROOT/'fig2_prior',dpi=360,final_width_in=W/72,
    layout=dict(data_axes=axes,logical_panel_count=3,panel_labels=labels,legend_groups={'power':(leg,specax)}))
