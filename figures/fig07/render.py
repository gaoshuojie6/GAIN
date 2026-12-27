"""Validate and render the ten-day GAIN Figure 7 from archived hourly scores."""

import json
from datetime import datetime, timedelta
from pathlib import Path
from sys import path as module_path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np


ROOT = Path(__file__).resolve().parent

ARTIFACT = ROOT / "fig7_long_term_cycling"
module_path.insert(0, str(ROOT.parent / "plot_style"))
import mpl_style as style

PANELS = (
    ("u850", r"$u_{850}$", r"m s$^{-1}$"),
    ("v850", r"$v_{850}$", r"m s$^{-1}$"),
    ("q700", r"$q_{700}$", r"g kg$^{-1}$"),
    ("t850", r"$T_{850}$", "K"),
    ("z500", r"$Z_{500}$", "gpm"),
)


def load_checked_scores():
    records = json.loads((ROOT/"scores.json").read_text())
    assert [r["hour"] for r in records] == list(range(241))
    start = datetime(2024, 5, 14)
    series = {}
    for t, r in enumerate(records):
        assert r["valid_utc"].rstrip("Z") == (start + timedelta(hours=t)).isoformat()
    for key, _, _ in PANELS:
        members = np.array([r["members"][key] for r in records])
        mean = np.array([r["mean"][key] for r in records])
        assert members.shape == (241,10) and mean.shape == (241,)
        assert np.isfinite(members).all() and np.isfinite(mean).all()
        series[key] = members, mean
    return np.arange(241), series


def render(hours, series):
    style.set_publication_style(overrides={"axes.grid": False})
    fig, axes = plt.subplots(5, 1, sharex=True, figsize=(6.614173228346457, 6.70))
    fig.subplots_adjust(left=.168, right=.982, top=.974, bottom=.13, hspace=.255)
    day = hours / 24

    member_color = "#79ACC5"
    mean_color = "#066B9E"
    initial_color = "#646464"
    initial_median_color = "#737373"
    for ax, (key, symbol, unit) in zip(axes, PANELS, strict=True):
        members, mean = series[key]
        ax.axhline(mean[0], color=initial_color, linestyle=":", linewidth=.93, zorder=2)
        ax.axhline(
            np.median(members[0]), color=initial_median_color, linestyle="-.",
            linewidth=.93, zorder=2,
        )
        ax.plot(day, members, color=member_color, linewidth=.62, alpha=.62, zorder=3)
        ax.plot(day, mean, color=mean_color, linestyle="--", linewidth=1.48, zorder=4)
        ax.set_ylabel(f"{symbol} RMSE\n({unit})", labelpad=7)
        ax.set_xlim(0, 10)
        ax.set_xticks(np.arange(0, 11, 2))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        ax.margins(y=.12)
        ax.grid(axis="y", color="#E0E6E9", linewidth=.5)
        ax.set_axisbelow(True)
    fig.align_ylabels(axes)
    xlabel = axes[-1].set_xlabel("Assimilation Window (days)", labelpad=6)
    labels = style.label_panel_groups(
        axes, y=1.04, gap_pt=4,
        left_artists=[[ax.yaxis.label] for ax in axes],
    )
    label_positions = [
        label.get_bbox_to_anchor().transformed(fig.transFigure.inverted())
        for label in labels
    ]
    label_x = min(position.x0 for position in label_positions)
    for label, position in zip(labels, label_positions, strict=True):
        label.set_bbox_to_anchor((label_x, position.y0), transform=fig.transFigure)
    legend = fig.legend(
        handles=[
            Line2D([], [], color=member_color, linewidth=.9, label="Members"),
            Line2D([], [], color=mean_color, linestyle="--", linewidth=1.48, label="Ensemble mean"),
            Line2D([], [], color=initial_color, linestyle=":", linewidth=.93, label="Initial ensemble mean"),
            Line2D([], [], color=initial_median_color, linestyle="-.", linewidth=.93,
                   label="Initial ensemble median"),
        ],
        loc="lower center", bbox_to_anchor=(.515, .013), ncol=4, frameon=False,
        columnspacing=1.15, handlelength=1.85, handletextpad=.55,
    )
    style.save_figure(
        fig, ARTIFACT, dpi=400, final_width_in=6.614173228346457,
        layout={
            "data_axes": axes,
            "logical_panel_count": len(axes),
            "panel_labels": labels,
            "legend_groups": {"RMSE series": (legend, axes)},
            "legend_collision_artists": {"time axis label": xlabel},
        },
    )
    plt.close(fig)


if __name__ == "__main__":
    render(*load_checked_scores())
