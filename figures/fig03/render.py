"""Render accepted Figure 3 responses in the original print layout."""
import json,sys
from pathlib import Path
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
CONTOUR_LEVELS = (0.5, 1.0, 2.0)
CONTOUR_STYLES = (':', '--', '-')
CONTOUR_WIDTHS = (0.65, 0.67, 0.72)
CONTOUR_COLOR = '#783a53'
HEIGHT_LIMIT = 3
WEAK_CONTOURS = False
SHOW_PEAKS = False
CLOSEUP = False
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.io.shapereader as shp

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'plot_style'))
import mpl_style as academic
SOURCE=HERE/'metrics'
LIMITS=json.loads((SOURCE/'limits.json').read_text())
LIMITS['height']=HEIGHT_LIMIT
DATA={n:np.load(HERE/(n+'_paired.npz')) for n in ('jet','yagi')}
META={n:json.loads((SOURCE/(n+'.json')).read_text()) for n in DATA}
for meta in META.values():
 assert meta['members']==10
coast=Path(shp.natural_earth(resolution='10m',category='physical',name='coastline'))
geometries=list(shp.Reader(coast).geometries());pc=ccrs.PlateCarree()
from scipy.interpolate import PchipInterpolator
data = np.genfromtxt(HERE / "yagi_t500_section.csv", delimiter=",", names=True)
lat = np.unique(data["latitude"])
p = np.unique(data["pressure_hpa"])
data.sort(order=["pressure_hpa", "latitude"])
temp = data["delta_t"].reshape(len(p), len(lat))
height = data["delta_z_relative"].reshape(temp.shape)
# Shape-preserving interpolation for visual display on latitude and log-pressure.
lat_dense = np.linspace(lat[0], lat[-1], 401)
p_dense = np.exp(np.linspace(np.log(p[0]), np.log(p[-1]), 241))
def display_grid(field):
    columns = PchipInterpolator(lat, field, axis=1)(lat_dense)
    return PchipInterpolator(np.log(p), columns, axis=0)(np.log(p_dense))

temp_dense = display_grid(temp)
height_dense = display_grid(height)


def continuous_fill(axis, x, y, values, limit, colormap, **kwargs):
    norm = Normalize(vmin=-limit, vmax=limit)
    axis.contourf(x, y, values, levels=np.linspace(-limit, limit, 121),
                  cmap=colormap, norm=norm, extend="both", **kwargs)
    return ScalarMappable(norm=norm, cmap=colormap)


def continuous_colorbar(figure, mappable, axis, limit, label):
    bar = figure.colorbar(mappable, cax=axis, extend="both",
                          ticks=np.linspace(-limit, limit, 5))
    bar.ax.tick_params(labelsize=7.2, pad=1.7, length=2)
    bar.set_label(label, labelpad=2, fontsize=7.6)
    return bar

with academic.publication_context():
 fig=plt.figure(figsize=(6.614173228346457,86.09/25.4))
 axs=np.empty((2,2),dtype=object)
 for row,y in enumerate((.575,.042)):
  for col,x in enumerate((.047,.338)):
   axs[row,col]=fig.add_axes([x,y,.239,.400],projection=pc)
 section=fig.add_axes([.735,axs[0,1].get_position().y0,.169,.374])
 maps={};arrows=None
 for row in range(2):
  for col,name in enumerate(('jet','yagi')):
   d=DATA[name];meta=META[name];lat=d['lat'];lon=d['lon'];ext=meta['extent'];point=meta['point'];ax=axs[row,col]
   if row == 0 and CLOSEUP:
    local_lat_scale = 111.195
    cos_lat = np.cos(np.deg2rad(point[0]))
    half_lat = 550 / local_lat_scale
    half_lon = 700 / (local_lat_scale * cos_lat)
    ext = [point[1]-half_lon, point[1]+half_lon, point[0]-half_lat, point[0]+half_lat]
   key='z_response_gpm' if row==0 else 'q_response_percent';limit=LIMITS['height' if row==0 else 'humidity']
   maps[row]=continuous_fill(ax,lon,lat,d[key],limit,'RdBu_r' if row==0 else 'BrBG',transform=pc)
   if row == 0 and WEAK_CONTOURS:
    ax.contour(lon,lat,d[key],levels=CONTOUR_LEVELS,colors=CONTOUR_COLOR,
               linewidths=CONTOUR_WIDTHS,linestyles=CONTOUR_STYLES,zorder=5,transform=pc)
   z=d['control_z_gpm'];levels=np.arange(np.floor(np.nanmin(z)/40)*40,np.ceil(np.nanmax(z)/40)*40+1,40)
   ax.contour(lon,lat,z,levels=levels,colors='.55',linewidths=.25,alpha=.40,transform=pc)
   if row==0:
    stride=2
    arrows=ax.quiver(lon[::stride],lat[::stride],d['u_response_ms'][::stride,::stride],d['v_response_ms'][::stride,::stride],
     scale=1.8,scale_units='width',width=.0021,headwidth=3.6,headlength=4.8,headaxislength=4.2,pivot='middle',color='#101010',alpha=.95,zorder=6,transform=pc)
   ax.plot(point[1],point[0],marker='p',ms=5.3,mec='white',mfc='#111111',mew=.65,zorder=8,transform=pc)
   if row == 0 and SHOW_PEAKS:
    ax.text(.05,.94,f"{meta['height_gpm']:+.2f} gpm at site",transform=ax.transAxes,
            ha='left',va='top',fontsize=8.0,color='#35242e',zorder=9,
            bbox=dict(facecolor='white',edgecolor='none',alpha=.9,boxstyle='square,pad=.22'))
   shapes=[g for g in geometries if not(g.bounds[2]<ext[0] or g.bounds[0]>ext[1] or g.bounds[3]<ext[2] or g.bounds[1]>ext[3])]
   ax.add_geometries(shapes,pc,facecolor='none',edgecolor='.4',linewidth=.6,zorder=3)
   ax.set_extent(ext,crs=pc)
   if row == 0 and CLOSEUP:
    ax.set_aspect(1 / cos_lat,adjustable='box')
   xt=academic.geographic_ticks(ext[0],ext[1],5 if row==0 and CLOSEUP else 10)
   yt=academic.geographic_ticks(ext[2],ext[3],3 if row==0 and CLOSEUP else 10)
   ax.tick_params(labelsize=7.2, pad=1.7, length=2)
   ax.set_xticks(xt,crs=pc);ax.set_yticks(yt,crs=pc)
   ax.set_xticklabels([academic.format_geographic_tick(x,'lon') for x in xt]);ax.set_yticklabels([academic.format_geographic_tick(x,'lat') for x in yt])
   ax.gridlines(xlocs=xt,ylocs=yt,color='.7',linestyle=':',linewidth=.35)
 fig.canvas.draw()
 for row,limit in enumerate((LIMITS['height'],LIMITS['humidity'])):
  box=axs[row,1].get_position()
  cax=fig.add_axes([box.x1+.012,box.y0,.010,box.height])
  continuous_colorbar(fig,maps[row],cax,limit,r'$\Delta Z_{500}$ (gpm)' if row==0 else r'$100\,\Delta q_{500}/q_{\mathrm{ref}}$ (%)')
 top=axs[0,1].get_position()
 section.set_position([.735,top.y0,.169,top.height])
 shade=continuous_fill(section,lat_dense,p_dense,temp_dense,LIMITS['temperature'],'RdBu_r')
 for values,style in (([-1.25,-1,-.75,-.5,-.25],'dashed'),([.25,.5,.75,1,1.25],'solid')):
  section.contour(lat_dense,p_dense,height_dense,levels=values,colors='.36',linewidths=.52,linestyles=style)
 section.plot(20,500,marker='p',ms=5.3,mec='white',mfc='#111111',mew=.65)
 section.set(xlim=(15,25),ylim=(650,350),xticks=[15,20,25],yticks=[350,450,550,650],
             ylabel='Pressure (hPa)',xlabel='Latitude at 115°E')
 section.yaxis.label.set_size(8.0)
 section.xaxis.label.set_size(8.0)
 section.set_xticklabels(['15°N','20°N','25°N'])
 section.spines[['top','right']].set_visible(True)
 section.grid(color='.65',linestyle=':',linewidth=.35)
 cax=fig.add_axes([.914,top.y0,.010,top.height])
 section.tick_params(labelsize=7.2,pad=1.7,length=2)
 continuous_colorbar(fig,shade,cax,LIMITS['temperature'],r'$\Delta T$ (K)')
 for name, ax in zip(("Jet", "Typhoon"), axs[1], strict=True):
  box=ax.get_position()
  fig.text((box.x0+box.x1)/2,box.y1+.02,name,ha="center",va="bottom",fontsize=8.0)
 data_axes=[axs[0,0],axs[0,1],section,axs[1,0],axs[1,1]]
 labels=[academic.add_group_label(fig,name,xy=coordinate,label_size=9) for name,coordinate in
         zip(('a','b','c'),((.027,.995),(.725,.995),(.027,.462)),strict=True)]
 key=axs[0,1].quiverkey(arrows,.98,1.045,.1,r'0.1 m s$^{-1}$',coordinates='axes',labelpos='W',labelsep=.04,fontproperties={'size':7.2})
 if WEAK_CONTOURS:
  lines=[Line2D([],[],color=CONTOUR_COLOR,lw=w,ls=s,label=f"{z:g} gpm")
         for z,w,s in zip(CONTOUR_LEVELS,CONTOUR_WIDTHS,CONTOUR_STYLES)]
  weak_response_legend=fig.legend(handles=lines,loc='center',bbox_to_anchor=(.315,.505),ncol=3,
             frameon=False,fontsize=8,handlelength=1.55,handletextpad=.45,columnspacing=.8,borderpad=0)
 products=academic.save_figure(fig,HERE/'fig8_local_response',layout={'data_axes':data_axes,'logical_panel_count':3,'panel_labels':labels,'legend_groups':{'Height contour levels':(weak_response_legend,list(axs[0]))} if WEAK_CONTOURS else {}},minimum_font_pt=7.2,
     font_size_exception='Retain the author-approved geographic tick spacing at the 168 mm print width.')
 print(products)
