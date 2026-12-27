
"""Redraw the Figure 10 print panel grid with the accepted cadence row."""
from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent / "plot_style"))
from mpl_style import publication_context, save_figure

source = json.loads((root / "source.json").read_text())
assert source["start_members"] == 10 and source["final_hour"] == 6
cases = source["cases"]
columns = [("z500", r"$Z_{500}$ (gpm)"),
           ("t850", r"$T_{850}$ (K)"),
           ("wind_speed850", r"$\mathrm{Wind}_{850}$ (m s$^{-1}$)")]
rows = [
    ("Observation density", "Columns", [
        ("fig6_may14_density_35", "35", 0), ("fig6_may14_density_100", "100", 2),
        ("fig6_may14_density_250", "250", 3), ("baseline", "500", 4),
    ]),
    ("Observation noise", "Noise", [
        ("fig6_may14_noise_0", "0%", 0), ("baseline", "3%", 1),
        ("fig6_may14_noise_0p06", "6%", 2), ("fig6_may14_noise_0p09", "9%", 3),
    ]),
    ("Land fraction", "Land", [
        ("baseline", "33%", 0), ("fig6_may14_land_0p75", "75%", 2),
        ("fig6_may14_land_0p9", "90%", 3), ("fig6_may14_land_1", "100%", 4),
    ]),
    ("Assimilation interval", "Interval", [
        ("baseline", "1 h", 0), ("fig6_may14_cadence_2h", "2 h", 1),
        ("fig6_may14_cadence_3h", "3 h", 2),
    ]),
]
assert set(cases) == {case for _, _, treatments in rows for case, _, _ in treatments}
assert cases["baseline"]["time"] == [0, 1, 2, 3, 4, 5, 6]
assert cases["fig6_may14_cadence_2h"]["time"] == [0, 2, 4, 6]
assert cases["fig6_may14_cadence_3h"]["time"] == [0, 3, 6]

# Preserve the broad and noise references. Set a local range for each
# assimilation-interval variable and record the endpoint spans.
scale_sets = {"broad": (0, 2), "focused": (1, 3)}
group_kind = {i: kind for kind, indices in scale_sets.items() for i in indices}
shared_limits = {}
for kind, indices in scale_sets.items():
    for metric, _ in columns:
        values = np.concatenate([
            cases[case]["rmse"][metric]
            for i in indices for case, _, _ in rows[i][2]
        ])
        lo, hi = float(np.min(values)), float(np.max(values))
        span = hi - lo
        assert span > 0
        lower_pad = .06 * span
        upper_pad = (.08 if kind == "broad" else .34) * span
        shared_limits[kind, metric] = (lo - lower_pad, hi + upper_pad)

cadence_limits = {
    "z500": (8.3, 9.7),
    "t850": (1.325, 1.365),
    "wind_speed850": (2.28, 2.48),
}
cadence_ticks = {
    "z500": (8.5, 9.0, 9.5),
    "t850": (1.33, 1.34, 1.35, 1.36),
    "wind_speed850": (2.30, 2.35, 2.40, 2.45),
}
for metric, bounds in cadence_limits.items():
    values = np.concatenate([cases[case]["rmse"][metric] for case, _, _ in rows[3][2]])
    assert bounds[0] < np.min(values) <= np.max(values) < bounds[1]
    shared_limits["cadence", metric] = bounds
group_kind[3] = "cadence"
scale_sets["focused"] = (1,)
scale_sets["cadence"] = (3,)
row_headings = ("Observation columns", "Observation noise", "Land fraction", "Assimilation interval")
row_colors = (
    ("#6ca9bf", "#2888a6", "#125c7b", "#1c354c"),
    ("#d3947b", "#b95f63", "#a33648", "#6c2437"),
    ("#b07f29", "#c4712b", "#ae5140", "#743932"),
    ("#388b79", "#377b96", "#214d6d"),
)
row_markers = ("o", "^", "D", "s")
height_pt = 394
h6_ranges = {}
right_legend_report = {}
with publication_context():
    fig = plt.figure(figsize=(168 / 25.4, height_pt / 72))
    grid = fig.add_gridspec(4, 4, width_ratios=(1,1,1,.78),
                           left=.100, right=.981, bottom=33/height_pt,
                           top=347/height_pt, hspace=.51, wspace=.31)
    axes = []
    letters = []
    pairs = {}
    group_legends = {}
    for i, (_, _, treatments) in enumerate(rows):
        kind = group_kind[i]
        row_axes = []
        for j, (metric, heading) in enumerate(columns):
            ax = fig.add_subplot(grid[i,j], sharey=pairs.get((kind,metric)))
            pairs.setdefault((kind,metric), ax)
            axes.append(ax)
            row_axes.append(ax)
            handles = []
            for treatment_idx,(case,label,_) in enumerate(treatments):
                values = np.asarray(cases[case]["rmse"][metric])
                hours = cases[case]["time"]
                assert values.shape == (len(hours),) and np.isfinite(values).all()
                color = row_colors[i][treatment_idx]
                reference = case == "baseline"
                series_label = label
                if reference:
                    series_label += " (ref.)"
                line, = ax.plot(hours, values, color=color, lw=1.30 if reference else 1.13,
                                ls=(0,(3.0,1.8)) if reference else "-",
                                marker=row_markers[treatment_idx], ms=3.15,
                                mfc="white" if reference else color, mew=.85 if reference else .5,
                                label=series_label, zorder=5 if reference else 4)
                np.testing.assert_array_equal(line.get_xdata(),hours)
                np.testing.assert_array_equal(line.get_ydata(),values)
                handles.append(line)
            ax.set(xlim=(-.16,6.16),xticks=list(range(7)))
            low,high=shared_limits[kind,metric]
            if kind == "cadence":
                ax.set_yticks(cadence_ticks[metric])
            else:
                locator = MaxNLocator(3, min_n_ticks=3)
                ax.set_yticks([tick for tick in locator.tick_values(low, high) if low <= tick <= high])
            ax.set_ylim(low,high)
            ax.set_axisbelow(True)
            ax.grid(axis="y",color="#dee4e9",lw=.47)
            ax.tick_params(axis="both",labelsize=8.25,length=2.45,pad=2)
            ax.spines[["right","top"]].set_visible(False)
            ax.spines[["bottom","left"]].set_color("#586575")
            if i<len(rows)-1:
                ax.tick_params(labelbottom=False)
            if kind in ("focused", "cadence"):
                final_values=[cases[case]["rmse"][metric][-1] for case,_,_ in treatments]
                span=max(final_values)-min(final_values)
                h6_ranges[f"{rows[i][0]}/{metric}"]=span
            pos=ax.get_position()
            if j==0:
                y=pos.y1+4.4/height_pt
                letters.append(fig.text(.032,y,"abcd"[i],weight="bold",fontsize=12,va="bottom"))
                fig.text(pos.x0,y,row_headings[i],weight="bold",fontsize=9,va="bottom",color="#222b36")
            if i==0:
                fig.text((pos.x0+pos.x1)/2,383/height_pt,heading,
                         ha="center",va="top",fontsize=8.6,color="#253140")
        legend_slot=fig.add_subplot(grid[i,3])
        legend_slot.set_axis_off()
        legend=legend_slot.legend(handles,[line.get_label() for line in handles],
                                  bbox_to_anchor=(0,.5),loc="center left",
                                  frameon=False,fontsize=8.05,handlelength=1.28,
                                  handletextpad=.42,labelspacing=.44,
                                  borderaxespad=0,borderpad=0)
        group_legends[row_headings[i]]=(legend,row_axes)
    for i in range(len(rows)):
        for j,(metric,_) in enumerate(columns):
            np.testing.assert_array_equal(axes[i*len(columns)+j].get_ylim(),
                                          shared_limits[group_kind[i],metric])
    fig.supylabel("RMSE",x=.015,y=.52,fontsize=9,color="#242d39")
    fig.supxlabel("Simulation window (h)",y=7/height_pt,fontsize=9)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    pt=72/fig.dpi
    for label,(legend,row_axes) in group_legends.items():
        bbox=legend.get_window_extent(renderer)
        boundary=max(x.get_tightbbox(renderer).x1 for x in row_axes)
        chart_bottom=min(x.get_window_extent(renderer).y0 for x in row_axes)
        chart_top=max(x.get_window_extent(renderer).y1 for x in row_axes)
        assert (bbox.x0-boundary)*pt>=3.0,(label,bbox.x0,boundary)
        assert (fig.bbox.x1-bbox.x1)*pt>=2.0,(label,"legend width exceeds page")
        assert bbox.y0>=chart_bottom and bbox.y1<=chart_top,(label,"legend outside its row")
        right_legend_report[label]=dict(gap_from_row_pt=(bbox.x0-boundary)*pt,
                                        right_margin_pt=(fig.bbox.x1-bbox.x1)*pt)
    (root/"display_scales_right.json").write_text(json.dumps(
        {"scale_groups":{k:[row_headings[i] for i in ind] for k,ind in scale_sets.items()},
         "shared_y_limits_within_groups":{f"{g}/{m}":bounds for (g,m),bounds in shared_limits.items()},
         "h6_max_minus_min":h6_ranges,"legend_layout_pt":right_legend_report},indent=2)+"\n")
    from geometry_qa import assert_legends_clear_of_data, assert_panel_label_policy, rendered_layout_report
    assert_legends_clear_of_data(
        fig,{label:pair[0] for label,pair in group_legends.items()},
        {f"panel {i} series {j}":line for i,ax in enumerate(axes) for j,line in enumerate(ax.lines)})
    geometry=rendered_layout_report(fig,axes)
    assert not geometry["outside_data_axes"]
    count=assert_panel_label_policy(fig,len(rows),letters,policy="auto")
    report=dict(geometry=geometry,logical_panel_count=len(rows),panel_label_count=count,
                right_legend_placement=right_legend_report)
    stem=root/"fig6_observation_sensitivity"
    print(save_figure(fig,stem,dpi=350))
    stem.with_suffix(".layout.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
