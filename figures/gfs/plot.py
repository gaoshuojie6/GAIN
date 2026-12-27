"""Plot verified global RMSE only, on the common finite above-ground mask."""
from pathlib import Path
import sys,csv,json,hashlib
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'plot_style'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import mpl_style as academic, geometry_qa as qa
import numpy as np
academic.set_publication_style()
r=list(csv.DictReader((here/'scores.csv').open()))
fields={'Z500':r'$Z_{500}$ RMSE (gpm)','T850':r'$T_{850}$ RMSE (K)','u850':r'$u_{850}$ RMSE (m s$^{-1}$)','q850':r'$q_{850}$ RMSE (g kg$^{-1}$)'}
methods={'GAIN':('GAIN analysis','primary','o'),'GFS':('GFS','reference','s'),'Free':('Free run','control','^')}
fig,axs=plt.subplots(2,2,figsize=(7.2,4.84),dpi=150)
fig.subplots_adjust(left=.089,right=.981,top=.924,bottom=.198,wspace=.283,hspace=.407)
lines={};labels=[];row=[]
for j,(ax,(k,title)) in enumerate(zip(axs.flat,fields.items())):
    vals={}
    for m,(name,role,marker) in methods.items():
        z=sorted([(int(x['hour']),float(x['rmse'])) for x in r if x['region']=='global' and x['field']==k and x['method']==m])
        assert [i for i,y in z]==list(range(6))
        x,y=map(np.array,zip(*z));vals[m]=y
        sty=academic.series_style(role)
        if m=='GAIN':sty.update(linewidth=1.5,color='#1F5688')
        lines[k+m],=ax.plot(x,y,marker=marker,ms=4 if m=='GAIN' else 3.7,mfc='white' if m!='GAIN' else sty['color'],mew=.9,label=name,zorder=4 if m=='GAIN' else 3,**sty)
    for i in range(6):
        a,g,f=[vals[m][i] for m in methods]
        row.append(dict(hour=i,field=k,GAIN=a,GFS=g,Free=f,gain_error_reduction_vs_GFS_pct=100*(1-a/g),gain_error_reduction_vs_Free_pct=100*(1-a/f)))
    ax.set_xticks(range(6));ax.set_xlim(-.12,5.12);ax.margins(y=.13)
    ax.yaxis.set_major_locator(MaxNLocator(5,min_n_ticks=3))
    ax.set_axisbelow(True);ax.grid(axis='y',color='#d9dfe4',lw=.5)
    ax.set_title(title,pad=6)
    if j>1:ax.set_xlabel('Hours since 00 UTC',labelpad=3)
    academic.strip_spines(ax)
    bb=ax.get_position()
    labels.append(academic.add_group_label(fig,'abcd'[j],xy=(bb.x0-.081,bb.y1+.049)))
leg=fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',ncol=3,bbox_to_anchor=(.5,.009),frameon=False,handlelength=2.8,columnspacing=2.4)
fig.canvas.draw()
rend=fig.canvas.get_renderer()
boxes={str(i):a.get_tightbbox(rend) for i,a in enumerate(axs.flat)}
boxes['legend']=leg.get_window_extent(rend)
for i,t in enumerate(labels):boxes['label'+str(i)]=t.get_window_extent(rend)
qa.assert_bboxes_inside_canvas(fig,boxes)
qa.assert_no_bbox_overlaps(boxes)
qa.assert_legends_clear_of_data(fig,{'legend':leg},lines)
manifest=academic.save_figure(fig,here/'GFS_GAIN_5h',final_width_in=7.2)
manifest.update(scores_sha256=hashlib.sha256((here/'scores.csv').read_bytes()).hexdigest())
(here/'plot_check.json').write_text(json.dumps(manifest,indent=2))
with (here/'comparison.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(row[0]));writer.writeheader();writer.writerows(row)

