"""Draw Figure 6 from the adjacent Figure6.csv with Python, NumPy, pandas and Matplotlib.

a,b: equal means over 24 starts, 10 members, hours 0-6. The four series use
the B1/B2 common finite support (GAIN-review/joint_*.npz). CRPS is empirical.
No assimilation is a continuous GMCORE forecast initialized from the shared
ensemble. Its hour 0 is the diagnostic after conversion to the model grid.
c,d: original Flow-only spread bins and rank probabilities from the
ensemble-evolution archive (GAIN_Figure5_Attribution/figure/fig5_plotted_values.json).
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter

ROOT = Path(__file__).resolve().parent
table = pd.read_csv(ROOT / "Figure6.csv", float_precision="round_trip")
mpl.rcdefaults()
mpl.rcParams.update(
    {
        "axes.labelsize": 9.0,
        "axes.linewidth": 0.5,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.titlesize": 9.0,
        "figure.titlesize": 9.0,
        "font.family": "DejaVu Sans",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 9.0,
        "legend.fontsize": 9.0,
        "legend.frameon": False,
        "lines.linewidth": 1.0,
        "lines.markersize": 2.6,
        "pdf.fonttype": 42,
        "savefig.dpi": 300,
        "savefig.pad_inches": 0.02,
        "xtick.labelsize": 9.0,
        "xtick.major.size": 2.5,
        "xtick.major.width": 0.5,
        "xtick.minor.width": 0.4,
        "ytick.labelsize": 9.0,
        "ytick.major.size": 2.5,
        "ytick.major.width": 0.5,
        "ytick.minor.width": 0.4,
    }
)
HOURS = tuple(range(7))
FIELDS = {
    "Z500": r"$Z_{500}$ (gpm)",
    "T850": r"$T_{850}$ (K)",
    "u850": r"$u_{850}$ (m s$^{-1}$)",
    "q850": r"$q_{850}$ (g kg$^{-1}$)",
}
BLUE = "#1F507A"
ARM_LINES = {
    "Obs-only reconstruction": dict(color="#BA7E3E", ls="--", marker="^"),
    "Static guidance": dict(color="#5E7781", ls="-.", marker="s"),
    "Flow guidance": dict(color=BLUE, ls="-", marker="o"),
    "No assimilation": dict(color="#292D33", ls=(0, (0.15, 2.15)), dash_capstyle="round"),
}
METHODS = ("Obs-only", "Static", "Flow", "No assimilation")
FLOW_HOURS = (0, 1, 6)
FLOW_TIME_LINES = {
    0: {"color": "#168772", "ls": (0, (1.0, 1.7)), "marker": "s"},
    1: {"color": "#CE792B", "ls": (0, (4.0, 2.0)), "marker": "^"},
    6: {"color": BLUE, "ls": "-", "marker": "o"},
}
REFERENCE = {"color": "#B6BBC1", "ls": (0, (3.0, 2.0))}
GRID = "#D5DADF"
WIDTH = 168 / 25.4
HEIGHT_PT = 442

fig = plt.figure(figsize=(WIDTH, HEIGHT_PT / 72))
grid = fig.add_gridspec(
    7,
    4,
    height_ratios=(53, 35, 53, 61, 57, 36, 56),
    left=0.107,
    right=0.981,
    top=408 / HEIGHT_PT,
    bottom=57 / HEIGHT_PT,
    hspace=0,
    wspace=0.40,
)
axes = np.asarray([[fig.add_subplot(grid[row, col]) for col in range(4)] for row in (0, 2, 4, 6)])

rank_upper = 0.0
for column, (name, title) in enumerate(FIELDS.items()):
    data = table[table.field == name]
    head = axes[0, column].get_position()
    fig.text((head.x0 + head.x1) / 2, 436 / HEIGHT_PT, title, ha="center", va="top", fontsize=9.2)
    for row_index, key in enumerate(("rmse", "crps")):
        ax = axes[row_index, column]
        starts = []
        for i, (method, line) in enumerate(zip(METHODS, ARM_LINES.values())):
            s = data[(data.panel == "ab") & (data.method == method)].sort_values("hour")
            assert tuple(s.hour) == HOURS and np.isfinite(s[key]).all()
            y = s[key].to_numpy()
            ax.plot(
                HOURS,
                y,
                **line,
                lw=1.4 if i == 3 else 1.18,
                ms=2.85,
                mew=0.76,
                zorder=2 if i == 3 else i + 3,
            )
            starts.append(y[0])
        np.testing.assert_allclose(starts[:3], starts[0])
        ax.plot(0, starts[0], "o", color="#587D98", mfc="white", mew=0.9, ms=3.55, zorder=7)
        ax.set_xlim(-0.20, 6.20)
        ax.set_xticks(HOURS)
        ax.yaxis.set_major_locator(MaxNLocator(4, min_n_ticks=3, prune="both"))
        ax.grid(axis="both", color=GRID, lw=0.46)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(True)
        ax.margins(y=0.10)
    ax = axes[2, column]

    def series(panel, h, keys):
        t = data[(data.panel == panel) & (data.hour == h)].sort_values("bin_or_rank")
        assert t.bin_or_rank.tolist() == list(range(1, 31 if panel == "c" else 12))
        return t[keys].to_numpy()

    binned_xy = np.array([series("c", h, ["rms_spread", "rmse"]) for h in FLOW_HOURS])
    upper = float(np.nanmax(binned_xy)) * 1.07
    ax.plot((0, upper), (0, upper), **REFERENCE, lw=0.90, zorder=2)
    for i, hour in enumerate(FLOW_HOURS):
        line = FLOW_TIME_LINES[hour]
        x, y = binned_xy[i].T
        (drawn,) = ax.plot(x, y, **line, lw=1.12, ms=2.6, markevery=(5, 5), zorder=4 + i)
        np.testing.assert_array_equal(drawn.get_xdata(), x)
        np.testing.assert_array_equal(drawn.get_ydata(), y)
        first = np.flatnonzero(np.isfinite(x) & np.isfinite(y))[0]
        ax.plot(
            x[first],
            y[first],
            linestyle="none",
            marker=line["marker"],
            color=line["color"],
            markeredgecolor="white",
            markeredgewidth=0.4,
            markersize=(5.1, 4.7, 3.6)[i],
            zorder=11 + i,
        )
        if np.isfinite(x[-1]) and np.isfinite(y[-1]):
            ax.scatter(
                x[-1],
                y[-1],
                s=25,
                facecolors="white",
                edgecolors=line["color"],
                linewidths=0.95,
                zorder=8 + i,
            )
    ax.grid(axis="both", color=GRID, lw=0.46)
    ax.set_axisbelow(True)
    ax.set(xlim=(0, upper), ylim=(0, upper))
    locator = MaxNLocator(4, min_n_ticks=3)
    visible_ticks = [value for value in locator.tick_values(0.0, upper) if 0 <= value <= upper]
    ax.set_xticks(visible_ticks)
    ax.set_yticks(visible_ticks)

    ax = axes[3, column]
    rank_centers = np.arange(1, 12)
    for hour, offset in zip(FLOW_HOURS, (-0.247, 0.0, 0.247), strict=True):
        ranks = series("d", hour, "rank_probability")
        bars = ax.bar(
            rank_centers + offset,
            ranks,
            width=0.232,
            color=FLOW_TIME_LINES[hour]["color"],
            linewidth=0.0,
            zorder=3,
        )
        np.testing.assert_array_equal([bar.get_height() for bar in bars], ranks)
        rank_upper = max(rank_upper, ranks.max())
    ax.axhline(1 / 11, **REFERENCE, lw=0.9, zorder=4)
    ax.grid(axis="y", color=GRID, lw=0.46)
    ax.set_axisbelow(True)
    ax.set_xlim(0.47, 11.53)
    ax.set_xticks([1, 3, 5, 7, 9, 11])

rank_max = np.ceil(1.07 * rank_upper / 0.04) * 0.04
for ax in axes[3]:
    ax.set_ylim(0, rank_max)
    ax.set_yticks(np.arange(0, rank_max + 0.001, 0.04))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))

panel_labels = []
row_titles = []
for i, (heading, metric) in enumerate(
    zip(
        ("Ensemble-mean accuracy", "Probabilistic skill", "Spread–error diagram", "Rank histogram"),
        ("RMSE", "CRPS", "RMSE", "Frequency"),
    )
):
    ax = axes[i, 0]
    ax.set_ylabel(metric, fontsize=9)
    ax.yaxis.set_label_coords((23.5 - 50.95559) / 80.04167, 0.5)
    y = ax.get_position().y1 + 5.8 / HEIGHT_PT
    panel_labels.append(fig.text(0.0135, y, "abcd"[i], weight="bold", fontsize=12, va="baseline"))
    row_titles.append(
        fig.text(
            0.0135 + (12.60, 13.05, 11.61, 13.05)[i] / (WIDTH * 72),
            y,
            heading,
            weight="bold",
            fontsize=9,
            va="baseline",
            color="#171D23",
        )
    )
for ax in axes.flat:
    ax.tick_params(labelsize=8.05, length=2.3, pad=2.1)
    for spine in ax.spines.values():
        spine.set_linewidth(0.55)
        spine.set_color("#56616B")
for ax in axes[:3].flat:
    ax.yaxis.get_major_formatter().set_useOffset(False)

row_texts = []
for row, label in ((1, "Assimilation window (h)"), (2, "RMS spread"), (3, "ERA5 rank")):
    row_texts.append(
        fig.text(
            0.544,
            axes[row, 0].get_position().y0 - 15.7 / HEIGHT_PT,
            label,
            ha="center",
            va="top",
            fontsize=8.75,
        )
    )

method_handles = [
    Line2D([], [], **line, lw=1.4 if label == "No assimilation" else 1.22, ms=3.45, label=label)
    for label, line in ARM_LINES.items()
]
time_handles = [
    Patch(facecolor=FLOW_TIME_LINES[hour]["color"], edgecolor="none", label=rf"$h_{{{hour}}}$")
    for hour in FLOW_HOURS
]
key_style = dict(
    fancybox=False,
    framealpha=1.0,
    fontsize=8.05,
    borderpad=0.32,
    handlelength=1.7,
    columnspacing=1.36,
    handletextpad=0.47,
)
method_legend_y = axes[1, 0].get_position().y0 - 33.5 / HEIGHT_PT
method_legend = fig.legend(
    handles=method_handles,
    bbox_to_anchor=(0.544, method_legend_y),
    loc="center",
    ncol=4,
    frameon=False,
    **key_style,
)
time_legend = fig.legend(
    handles=time_handles,
    bbox_to_anchor=(0.544, 7.5 / HEIGHT_PT),
    loc="lower center",
    ncol=3,
    frameon=False,
    **key_style,
)

fig.savefig(
    ROOT / "Figure6.pdf",
    metadata={"Creator": "Academic plotting kernel", "CreationDate": None, "ModDate": None},
)
