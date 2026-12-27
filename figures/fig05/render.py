#!/usr/bin/env python
"""Render GAIN Figure 5 with recursive hourly Pangu-Weather forecasts through 6 h on the matched verification grid."""
from __future__ import annotations

import argparse,importlib.util,sys,subprocess,shutil,tempfile
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from date_blocks import mean_ci
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIGS = ROOT / "results"
OUT_STEM = FIGS / "fig3_gmcore"

VAR_ORDER = ["u", "v", "t", "q", "z"]
VAR_LABELS = {"u": "U", "v": "V", "t": "T", "q": "q", "z": "Z"}
VAR_UNITS = {
    "u": r"m s$^{-1}$",
    "v": r"m s$^{-1}$",
    "t": "K",
    "q": r"g kg$^{-1}$",
    "z": "gpm",
}
TARGET_PLEVS = [85000, 50000, 20000]
IFS_NATIVE_PLEVS = [100000,92500,85000,70000,60000,50000,40000,30000,25000,20000,15000,10000]
STYLE_KERNEL = None
PANGU = "#00856d"
COLORS = {}
LINE_WIDTHS = {}



def set_style(kernel_path=None) -> None:
    """Load shared publication styles."""
    global STYLE_KERNEL,COLORS,LINE_WIDTHS
    path=Path(kernel_path) if kernel_path is not None else Path(__file__).with_name("mpl_style.py")
    if not path.is_file():
        raise FileNotFoundError("provide --style-kernel from the shared style directory: "+str(path))
    spec=importlib.util.spec_from_file_location("gain_plot_style",path)
    STYLE_KERNEL=importlib.util.module_from_spec(spec);sys.modules[spec.name]=STYLE_KERNEL;spec.loader.exec_module(STYLE_KERNEL)
    STYLE_KERNEL.set_publication_style(overrides={"svg.hashsalt":"GAIN-FIG3"})
    roles={"GMCORE":"primary","IFS":"reference","Persistence":"control","NeuralGCM":"enhanced"}
    COLORS={name.lower():STYLE_KERNEL.series_style(role)["color"] for name,role in roles.items()}
    LINE_WIDTHS={name:STYLE_KERNEL.series_style(role)["linewidth"] for name,role in roles.items()}


def load_da(path: Path) -> xr.DataArray | None:
    if not path.exists():
        return None
    da = xr.open_dataarray(path)
    loaded = da.load()
    da.close()
    return loaded


def finite_xy(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    return x[mask], y[mask]


def symbol(label):
    if label == "Pangu-Weather":
        return dict(markerfacecolor=PANGU,markeredgecolor="white",markeredgewidth=.26,markersize=3.55,zorder=3.5)
    if label == 'NeuralGCM':
        return dict(markerfacecolor='white', markeredgewidth=.8, markersize=2.75, zorder=3.1)
    return {}


def plot_profile(ax, da, var, color, label, *, plev_subset=None, marker="o", linestyle="-"):
    if da is None or 0 not in da.lead:
        return
    prof = da.sel(lead=0, var=var)
    if plev_subset is not None:
        available = [p for p in plev_subset if p in prof.plev.values]
        prof = prof.sel(plev=available)
    vals = prof.transpose("init", "plev").values
    mean, low, high = mean_ci(vals)
    pressure = prof.plev.values / 100.0
    px, my = finite_xy(pressure, mean)
    options=symbol(label)
    if label=="NeuralGCM":
        # The entire 27-level line is drawn. Thin only the marker symbols where levels are close.
        options.update(markevery=2, markersize=2.45)
    ax.plot(px, my, color=color, marker=marker, linestyle=linestyle, label=label,linewidth=LINE_WIDTHS[label], **options)
    if len(px) > 1 and np.any(np.isfinite(low)) and np.any(np.isfinite(high)):
        _, lo = finite_xy(pressure, low)
        _, hi = finite_xy(pressure, high)
        if len(lo) == len(px) and len(hi) == len(px):
            ax.fill_between(px, lo, hi, color=color, alpha=0.12, linewidth=0)


def plot_lead_curve(ax, da, var, plev, color, label, *, marker="o", linestyle="-", shade=True):
    if da is None:
        return
    curve = da.sel(var=var, plev=plev)
    vals = curve.transpose("init", "lead").values
    mean, low, high = mean_ci(vals)
    leads = curve.lead.values
    lx, my = finite_xy(leads, mean)
    ax.plot(lx, my, color=color, marker=marker, linestyle=linestyle, label=label,linewidth=LINE_WIDTHS[label], **symbol(label))
    if shade and len(lx) > 1:
        ax.fill_between(leads, low, high, color=color, alpha=0.12, linewidth=0)


def geometry_audit(fig, axes, labels, legend, helper_path, footer_in):
    spec=importlib.util.spec_from_file_location("gmcore_figure_geometry",helper_path)
    qa=importlib.util.module_from_spec(spec);sys.modules[spec.name]=qa;spec.loader.exec_module(qa)
    rows={f"row{i}":qa.RowSpec("primary",.9 if i==0 else 1.,43) for i in range(4)}
    qa.normalized_height_ratios(rows)
    heights=qa.assert_rendered_row_heights(fig,{f"row{i}":list(axes[i]) for i in range(4)},rows)
    layout={};data={}
    for i,ax in enumerate(axes.ravel()):
        layout[f"axes{i}"]=ax
        for name,obj in (("title",ax.title),("xlabel",ax.xaxis.label),("ylabel",ax.yaxis.label)):
            if obj.get_text():layout[f"{i}_{name}"]=obj
        for direction,axis,limits in (("x",ax.xaxis,ax.get_xlim()),("y",ax.yaxis,ax.get_ylim())):
            low,high=sorted(limits)
            for j,tick in enumerate(axis.get_major_ticks()):
                if low<=tick.get_loc()<=high and tick.label1.get_visible() and tick.label1.get_text():
                    layout[f"{i}_{direction}{j}"]=tick.label1
        for j,line in enumerate(ax.lines):data[f"line{i}_{j}"]=line
    for i,label in enumerate(labels):layout[f"group{i}"]=label
    for i,obj in enumerate(fig.texts):layout[f"figure_text{i}"]=obj
    layout["legend"]=legend
    boxes=qa.rendered_artist_bboxes(fig,layout)
    # The footer legend is outside the original canvas and included in export.
    qa.assert_bboxes_inside_canvas(fig,{k:v for k,v in boxes.items() if k!="legend"},margin_px=1)
    if boxes["legend"].y1 >= boxes["figure_text1"].y0:
        raise AssertionError("legend must sit below the Lead label")
    lb = boxes["legend"]
    if lb.x0 < 1 or lb.x1 > fig.get_figwidth() * fig.dpi - 1:
        raise AssertionError("legend extends outside the exported width")
    if lb.y0 < -footer_in * fig.dpi + 1:
        raise AssertionError("legend extends below the exported footer")
    qa.assert_no_bbox_overlaps(boxes,min_overlap_px=1)
    qa.assert_legends_clear_of_data(fig,{"main":legend},data)
    sizes=qa.assert_readable_text(fig, final_width_in=168/25.4, minimum_font_pt=8.)
    print("Minimum effective text size: %.2f pt" % sizes["minimum_effective_pt"])
    return dict(status="passed",row_heights_pixels=heights,canvas_clipping=False,layout_overlap=False,legend_data_overlap=False,
                boxes={k:[float(x) for x in (v.x0,v.y0,v.x1,v.y1)] for k,v in boxes.items()})


def main(argv=None):
    global DATA,FIGS,OUT_STEM
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=DATA)
    parser.add_argument("--output-dir",type=Path,default=FIGS)
    parser.add_argument("--qa-helper",type=Path,default=ROOT.parent/"plot_style/geometry_qa.py")
    parser.add_argument("--style-kernel",type=Path,default=ROOT.parent/"plot_style/mpl_style.py")
    parser.add_argument("--reference-limits",type=Path,default=DATA/"reference_limits.json")
    args=parser.parse_args(argv)
    DATA=args.data_dir.resolve();FIGS=args.output_dir.resolve();OUT_STEM=FIGS/"fig3_gmcore"
    FIGS.mkdir(parents=True,exist_ok=True);set_style(args.style_kernel)
    gmcore=load_da(DATA/"spatial_rmse_gmcore.nc")
    persistence=load_da(DATA/"spatial_rmse_persistence.nc")
    ifs=load_da(DATA/"spatial_rmse_ifs.nc")
    ng=load_da(DATA/"spatial_rmse_neuralgcm.nc")
    summary=json.loads((DATA/"summary.json").read_text())
    for name,value in (("gmcore",gmcore),("neuralgcm",ng),("persistence",persistence),("ifs",ifs)):
        if value is None or set(value.dims)!={"init","lead","var","plev"}:
            raise ValueError("missing or incomplete dataset: "+name)
        np.testing.assert_array_equal(value.init.values,gmcore.init.values)
        np.testing.assert_array_equal(value.lead.values,[0,6] if name=="ifs" else np.arange(7))
        np.testing.assert_array_equal(value.plev.values,gmcore.plev.values)
        assert value.sizes["plev"]==27 and len(set(value.plev.values))==27
        assert set(value["var"].values)==set(VAR_ORDER) and value.sizes["var"]==5
        assert np.isfinite(value.values).all() and (value.values>=0).all()
    assert np.all(persistence.sel(lead=0).values==0)
    np.testing.assert_array_equal(gmcore.init.values.astype('datetime64[h]'),
                                  np.asarray([f"2024-{m:02}-14T00" for m in range(1,13)],dtype='datetime64[h]'))
    pg=load_da(DATA/"spatial_rmse_pangu.nc")
    np.testing.assert_array_equal(pg.init.values,gmcore.init.values)
    np.testing.assert_array_equal(pg.lead.values,np.arange(7))
    np.testing.assert_array_equal(pg.plev.values,TARGET_PLEVS)
    assert np.isfinite(pg.values).all() and pg.shape==(12,7,5,3) and np.min(pg.values)>=0
    assert np.all(pg.sel(lead=0).values==0)
    profile=summary.get("ifs_profile_plev_pa",IFS_NATIVE_PLEVS)
    fig,axes=plt.subplots(4,5,figsize=STYLE_KERNEL.fig_size("double",aspect=5.5/7.2),gridspec_kw={"height_ratios":[.9,1,1,1]},constrained_layout=False)
    fig.subplots_adjust(left=.093,right=.980,bottom=.090,top=.890,hspace=.75,wspace=.40)
    for col,var in enumerate(VAR_ORDER):
        axes[0,col].set_title(f"{VAR_LABELS[var]} ({VAR_UNITS[var]})",pad=3,fontsize=9)
        plot_profile(axes[0,col],gmcore,var,COLORS["gmcore"],"GMCORE")
        plot_profile(axes[0,col],ifs,var,COLORS["ifs"],"IFS",plev_subset=profile,marker="s")
        plot_profile(axes[0,col],ng,var,COLORS["neuralgcm"],"NeuralGCM",marker="D")
        ax=axes[0,col];ax.set_xlim(1018,82);ax.set_xticks([1000,500,100]);ax.set_xticks([700,300],minor=True)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3));ax.grid(True,color="0.90",linewidth=.35,alpha=.8)
        ax.set_ylabel("RMSE" if col==0 else "",labelpad=3)
    LINE_WIDTHS["Pangu-Weather"]=1.08
    for row,plev in enumerate(TARGET_PLEVS,1):
        for col,var in enumerate(VAR_ORDER):
            ax=axes[row,col]
            plot_lead_curve(ax,gmcore,var,plev,COLORS["gmcore"],"GMCORE")
            plot_lead_curve(ax,persistence,var,plev,COLORS["persistence"],"Persistence",marker="^",linestyle="--")
            plot_lead_curve(ax,ifs,var,plev,COLORS["ifs"],"IFS",marker="s",shade=False)
            plot_lead_curve(ax,ng,var,plev,COLORS["neuralgcm"],"NeuralGCM",marker="D")
            plot_lead_curve(ax,pg,var,plev,PANGU,"Pangu-Weather",marker="v")
            ax.set_xlim(-.18,6.18);ax.set_xticks(range(7));ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
            ax.grid(True,color="0.90",linewidth=.35,alpha=.8)
            ax.tick_params(labelbottom=row==3)
            ax.set_ylabel("RMSE" if col==0 else "",labelpad=3)
    reference = json.loads(args.reference_limits.read_text())
    reference_ylim = reference["ylim"]
    if len(reference_ylim) != axes.size:
        raise ValueError("reference limits do not match the twenty data axes")
    axis_changes = []
    for index, (ax, limits) in enumerate(zip(axes.ravel(), reference_ylim)):
        low, high = sorted(map(float, limits))
        series = [np.asarray(line.get_ydata(), dtype=float) for line in ax.lines]
        for collection in ax.collections:
            series.extend(path.vertices[:, 1] for path in collection.get_paths())
        finite = np.concatenate(series)
        finite = finite[np.isfinite(finite)]
        padding = .048 * max(high-low, np.ptp(finite))
        display_low = low if finite.min() >= low+padding else finite.min() - padding
        display_high = high if finite.max() <= high-padding else finite.max() + padding
        if (display_low, display_high) != (low, high):
            axis_changes.append({"panel": index, "approved_limits": [low, high],
                                 "output_limits": [float(display_low), float(display_high)]})
        ax.set_ylim(display_low, display_high)
    (FIGS/"axis_compatibility.json").write_text(json.dumps(axis_changes,indent=2)+"\n")
    fig.text(.55,axes[0,2].get_position().y0-.047,"Pressure (hPa)",ha="center",va="top",fontsize=9)
    fig.text(.55,axes[3,2].get_position().y0-.061,"Lead (h)",ha="center",va="top",fontsize=9)
    conditions=["Initialization (0 h)","850 hPa","500 hPa","200 hPa"]
    labels=[STYLE_KERNEL.add_group_label(
        fig,chr(97+row),condition,
        xy=(.012,axes[row,0].get_position().y1 + (.092 if row == 0 else .056)),
        condition_size=9, include_condition=True,
    ) for row,condition in enumerate(conditions)]
    handles=[Line2D([0],[0],color=COLORS["gmcore"],marker="o",linewidth=LINE_WIDTHS["GMCORE"],label="GMCORE (1°)")]
    handles.append(Line2D([0],[0],color=COLORS["neuralgcm"],marker="D",linewidth=LINE_WIDTHS["NeuralGCM"],label="NeuralGCM (1.4°)",**symbol("NeuralGCM")))
    handles.append(Line2D([0],[0],color=COLORS["ifs"],marker="s",linewidth=LINE_WIDTHS["IFS"],label="IFS (operational)"))
    handles.append(Line2D([0],[0],color=COLORS["persistence"],marker="^",linestyle="--",linewidth=LINE_WIDTHS["Persistence"],label="Persistence"))
    handles.insert(2,Line2D([0],[0],marker="v",color=PANGU,linewidth=1.08,label="Pangu-Weather (0.25°)",**symbol("Pangu-Weather")))
    legend=fig.legend(handles=handles,loc="upper center",ncol=len(handles),frameon=False,
                      bbox_to_anchor=(.50,-.006),fontsize=9,handlelength=1.4,columnspacing=1.0,handletextpad=.42,borderaxespad=0.)
    footer_in = .35
    audit=geometry_audit(fig,axes,labels,legend,args.qa_helper,footer_in) if args.qa_helper else dict(status="not_requested")
    # A drawn series must reproduce every date-averaged ordinate without cropping a bound.
    datasets = {"GMCORE":gmcore,"NeuralGCM":ng,"Persistence":persistence,"IFS":ifs,"Pangu-Weather":pg}
    for (r,c),ax in np.ndenumerate(axes):
        assert len(ax.lines)==(3 if r==0 else 5)
        assert len(ax.collections)==(3 if r==0 else 4)
        for line in ax.lines:
            name=line.get_label()
            arr=datasets[name].sel(var=VAR_ORDER[c])
            if r==0:
                data=arr.sel(lead=0)
                if name=="IFS":data=data.sel(plev=profile)
                abscissa=data.plev.values/100.
            else:
                data=arr.sel(plev=TARGET_PLEVS[r-1])
                abscissa=data.lead.values
            np.testing.assert_allclose(line.get_ydata(),data.mean("init").values,rtol=1e-13)
            np.testing.assert_array_equal(line.get_xdata(),abscissa)
            assert min(ax.get_xlim())<=min(abscissa)<=max(abscissa)<=max(ax.get_xlim())
        if r:
            vals=pg.sel(var=VAR_ORDER[c],plev=TARGET_PLEVS[r-1]).transpose("init","lead").values
            mu,lb,ub=mean_ci(vals)
            path=ax.collections[-1].get_paths()[0].vertices
            for hour in range(7):
                y=path[path[:,0]==hour,1]
                np.testing.assert_allclose([min(y),max(y)],[lb[hour],ub[hour]],atol=1e-12)
        for band in ax.collections:
            for polygon in band.get_paths():
                y=polygon.vertices[:,1]
                assert min(ax.get_ylim())<=y.min()<=y.max()<=max(ax.get_ylim())
    print("All 20 panels, 90 lines, 75 uncertainty bands and 105 hourly Pangu-Weather points checked.")
    # Expand the export below the fixed original canvas. This preserves every
    # axes transformation and rasterized point location at the original scale.
    from matplotlib.transforms import Bbox
    bounds = Bbox.from_bounds(0., -footer_in, 7.2, 5.5+footer_in)
    fig.savefig(OUT_STEM.with_suffix(".pdf"), bbox_inches=bounds,
                metadata={"Creator":"GAIN Fig3", "CreationDate":None, "ModDate":None})
    fig.savefig(OUT_STEM.with_suffix(".svg"), bbox_inches=bounds,
                metadata={"Creator":"GAIN Fig3", "Date":None})
    fig.savefig(OUT_STEM.with_suffix(".png"), dpi=300, bbox_inches=bounds,
                metadata={"Software":"GAIN Fig3 deterministic renderer"})
    plt.close(fig)
    with tempfile.TemporaryDirectory() as tmp:
        temp=Path(tmp)
        shutil.copyfile(OUT_STEM.with_suffix(".pdf"),temp/"fig3_gmcore.pdf")
        shutil.copyfile(ROOT/"fig3_gmcore_168mm.tex",temp/"fig3_gmcore_168mm.tex")
        subprocess.run(["pdftex","-no-shell-escape","-halt-on-error","fig3_gmcore_168mm.tex"],
                       cwd=temp,check=True,stdout=subprocess.DEVNULL)
        shutil.copyfile(temp/"fig3_gmcore_168mm.pdf",OUT_STEM.with_suffix(".pdf"))
    print(OUT_STEM.with_suffix(".pdf"))

if __name__=="__main__":
    main()
