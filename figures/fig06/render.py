"""Compare the three methods in A–B and trace calibration along the Flow path in C–D."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "plot_style"))
import mpl_style as style
from geometry_qa import assert_left_to_right_order

HOURS = tuple(range(7))
ROSTER = {f"2024{month:02d}14{utc}" for month in range(1, 13) for utc in ("00", "14")}
CHANNELS = (
    ("z500", "z500_rmse_gpm", r"$Z_{500}$ (gpm)"),
    ("t850", "t850_rmse_K", r"$T_{850}$ (K)"),
    ("u850", "u850_rmse_m_s", r"$u_{850}$ (m s$^{-1}$)"),
    ("q850", "q850_rmse_g_kg", r"$q_{850}$ (g kg$^{-1}$)"),
)
BLUE = "#1F507A"

def read(path):
    return json.loads(path.read_text())

def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def hourly_records(rows, name, cases):
    by_hour = []
    for h in HOURS:
        subset = [row for row in rows if row["hour"] == h and row["channel"] == name]
        assert len(subset) == len(cases) and {r["case"] for r in subset} == cases
        by_hour.append(subset)
    return by_hour

def spread_curves(groups, rules, bin_indices=None):
    nbin = int(rules["nbins"])
    step = float(rules["step"])
    case_count = len(groups[0])
    assert all(len(g) == case_count for g in groups)
    moments = np.zeros((len(groups), nbin, 3))
    for h, cases in enumerate(groups):
        for row in cases:
            hist = np.asarray(row["hist"], dtype=float)
            indices, weights = hist[:, 0].astype(int), hist[:, 1:]
            assert np.all((indices >= 0) & (indices < nbin)) and indices.size > 0
            assert np.all(np.isfinite(weights)) and np.all(weights >= 0)
            np.testing.assert_allclose(weights[:, 0].sum(), 1., atol=2e-12)
            np.testing.assert_allclose(weights[:, 1].sum(), row["corrected_rms_spread"] ** 2, rtol=2e-11, atol=2e-12)
            np.testing.assert_allclose(weights[:, 2].sum(), row["rmse"] ** 2, rtol=2e-11, atol=2e-12)
            np.add.at(moments[h], indices, weights)
    if bin_indices is None:
        pooled_weight = moments[:, :, 0].sum(axis=0)
        cumulative = np.cumsum(pooled_weight)
        boundaries = np.searchsorted(cumulative, np.arange(1, 30) * cumulative[-1] / 30) + 1
        bin_indices = np.unique(np.r_[0, boundaries, nbin])
        assert len(bin_indices) == 31, "fine spread bins must resolve 30 common groups"
    binned = np.zeros((len(groups), len(bin_indices) - 1, 3))
    for i, (start, end) in enumerate(zip(bin_indices[:-1], bin_indices[1:], strict=True)):
        binned[:, i, :] = moments[:, start:end, :].sum(axis=1)
    mass = binned[:, :, 0]
    np.testing.assert_allclose(mass.sum(axis=1), float(case_count), atol=2e-10)
    np.testing.assert_allclose(binned.sum(axis=1), moments.sum(axis=1), rtol=2e-12, atol=1e-10)
    xy = np.sqrt(np.divide(binned[:, :, 1:], mass[:, :, None],
                           out=np.full_like(binned[:, :, 1:], np.nan),
                           where=mass[:, :, None] > 0))
    return xy, mass / case_count, bin_indices * step

ARM_NAMES = {"obs_only": "Obs-only reconstruction", "uniform": "Static guidance",
             "flow": "Flow guidance"}
ARM_LINES = {
    "obs_only": {"color": "#BA7E3E", "ls": "--", "marker": "^"},
    "uniform": {"color": "#5E7781", "ls": "-.", "marker": "s"},
    "flow": {"color": BLUE, "ls": "-", "marker": "o"},
}
FLOW_HOURS = (0, 1, 6)
FLOW_TIME_LINES = {
    0: {"color": "#168772", "ls": (0, (1., 1.7)), "marker": "s"},
    1: {"color": "#CE792B", "ls": (0, (4., 2.)), "marker": "^"},
    6: {"color": BLUE, "ls": "-", "marker": "o"},
}
REFERENCE = {"color": "#B6BBC1", "ls": (0, (3., 2.0))}
GRID = "#D5DADF"
WIDTH = 168 / 25.4
HEIGHT_PT = 442

source = ROOT / "inputs/paired_scores.json.gz"
with gzip.open(source, "rt") as stream:
    calibration = json.load(stream)
cases = set(calibration["cases"])
n = len(cases)
assert n == 24 and cases == ROSTER and calibration["members_per_case"] == 10
member_count = calibration["members_per_case"]
spread_scale = np.sqrt(member_count / (member_count + 1))
flow_rows = calibration["rows"]["flow"]
initial_rows = [row for row in flow_rows if row["hour"] == 0]
all_rows = {arm: (rows if arm == "flow" else [*rows, *initial_rows])
            for arm, rows in calibration["rows"].items()}
assert len(all_rows) == 3
assert all(len(rows) == n * 7 * 4 for rows in all_rows.values())

style.set_publication_style(overrides={"axes.grid": False})
fig = plt.figure(figsize=(WIDTH, HEIGHT_PT / 72))
grid = fig.add_gridspec(7, 4, height_ratios=(53, 35, 53, 61, 57, 36, 56),
                        left=.107, right=.981, top=408/HEIGHT_PT, bottom=57/HEIGHT_PT,
                        hspace=0, wspace=.40)
axes = np.asarray([[fig.add_subplot(grid[row, col]) for col in range(4)] for row in (0, 2, 4, 6)])
out_data = {}
rank_upper = 0.
for column, (name, key, title) in enumerate(CHANNELS):
    groups = {arm: hourly_records(rows, name, cases) for arm, rows in all_rows.items()}
    for group_set in groups.values():
        assert all(r["metric_key"] == key for group in group_set for r in group)
    members = np.array([[row["member_rmse"] for row in hour] for hour in groups["flow"]])
    assert members.shape == (7, n, 10) and np.all(np.isfinite(members))
    member_p05 = np.quantile(members, .05, axis=2).mean(axis=1)
    member_p95 = np.quantile(members, .95, axis=2).mean(axis=1)
    head = axes[0, column].get_position()
    fig.text((head.x0 + head.x1)/2, 436/HEIGHT_PT, title, ha="center", va="top", fontsize=9.2, gid=f"column-{column}")

    curves = {}
    for arm, group_set in groups.items():
        rmse = np.array([[r["rmse"] for r in g] for g in group_set])
        crps = np.array([[r["crps"] for r in g] for g in group_set])
        assert np.all(np.isfinite(rmse)) and np.all(rmse > 0)
        assert np.all(np.isfinite(crps)) and np.all(crps > 0)
        probabilities = np.array([[r["rank_probabilities"] for r in g] for g in group_set])
        assert probabilities.shape == (7, n, 11) and np.all(probabilities >= 0)
        np.testing.assert_allclose(probabilities.sum(axis=2), 1., rtol=0., atol=5e-12)
        curves[arm] = dict(rmse=rmse.mean(axis=1), crps=crps.mean(axis=1), ranks=probabilities.mean(axis=1))

    for row_index, key in enumerate(("rmse", "crps")):
        ax = axes[row_index, column]
        for zorder, (arm, line) in enumerate(ARM_LINES.items(), start=3):
            drawn, = ax.plot(HOURS, curves[arm][key], **line, lw=1.22, ms=3.45, zorder=zorder)
            np.testing.assert_array_equal(drawn.get_xdata(), HOURS)
            np.testing.assert_array_equal(drawn.get_ydata(), curves[arm][key])
        h0 = curves["flow"][key][0]
        np.testing.assert_equal([curves[arm][key][0] for arm in ARM_LINES], [h0] * 3)
        ax.plot(0, h0, "o", color="#587D98", mfc="white", mew=.95, ms=3.8, zorder=7)
        ax.set_xlim(-.20, 6.20)
        ax.set_xticks(HOURS)
        ax.yaxis.set_major_locator(MaxNLocator(4, min_n_ticks=3, prune="both"))
        ax.grid(axis="both", color=GRID, lw=.46)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(True)
        ax.margins(y=.14)

    ax = axes[2, column]
    rule = calibration["bin_rules"][name]
    flow_groups = [groups["flow"][hour] for hour in FLOW_HOURS]
    binned_xy, binned_mass, edges = spread_curves(flow_groups, rule)
    assert binned_xy.shape == (len(FLOW_HOURS), 30, 2) and len(edges) == 31
    # The stored moments include a finite-member factor. A common scale
    # changes spread magnitudes and edges while preserving bin membership.
    binned_xy[:, :, 0] *= spread_scale
    edges *= spread_scale
    upper = float(np.nanmax(binned_xy)) * 1.07
    ax.plot((0, upper), (0, upper), **REFERENCE, lw=.90, zorder=2)
    for i, hour in enumerate(FLOW_HOURS):
        line = FLOW_TIME_LINES[hour]
        x, y = binned_xy[i].T
        drawn, = ax.plot(x, y, **line, lw=1.12, ms=2.6, markevery=(5, 5), zorder=4+i)
        np.testing.assert_array_equal(drawn.get_xdata(), x)
        np.testing.assert_array_equal(drawn.get_ydata(), y)
        first = np.flatnonzero(np.isfinite(x) & np.isfinite(y))[0]
        ax.plot(x[first], y[first], linestyle="none", marker=line["marker"],
                color=line["color"], markeredgecolor="white", markeredgewidth=.4,
                markersize=(5.1, 4.7, 3.6)[i], zorder=11+i)
        if np.isfinite(x[-1]) and np.isfinite(y[-1]):
            ax.scatter(x[-1], y[-1], s=25, facecolors="white", edgecolors=line["color"],
                       linewidths=.95, zorder=8+i)
    ax.grid(axis="both", color=GRID, lw=.46)
    ax.set_axisbelow(True)
    ax.set(xlim=(0, upper), ylim=(0, upper))
    locator = MaxNLocator(4, min_n_ticks=3)
    visible_ticks = [value for value in locator.tick_values(0., upper) if 0 <= value <= upper]
    ax.set_xticks(visible_ticks)
    ax.set_yticks(visible_ticks)

    ax = axes[3, column]
    rank_centers = np.arange(1, 12)
    for hour, offset in zip(FLOW_HOURS, (-.247, 0., .247), strict=True):
        ranks = curves["flow"]["ranks"][hour]
        bars = ax.bar(rank_centers + offset, ranks, width=.232,
                      color=FLOW_TIME_LINES[hour]["color"], linewidth=0., zorder=3)
        np.testing.assert_array_equal([bar.get_height() for bar in bars], ranks)
        rank_upper = max(rank_upper, ranks.max())
    ax.axhline(1 / 11, **REFERENCE, lw=.9, zorder=4)
    ax.grid(axis="y", color=GRID, lw=.46)
    ax.set_axisbelow(True)
    ax.set_xlim(.47, 11.53)
    ax.set_xticks([1, 3, 5, 7, 9, 11])

    def points(data):
        return [p.tolist() if np.isfinite(p).all() else None for p in data]

    out_data[name] = dict(title=title, metrics={arm: {k: v.tolist() for k, v in curve.items()}
                                               for arm, curve in curves.items()},
                          member_rmse_p05=member_p05.tolist(), member_rmse_p95=member_p95.tolist(),
                          flow_spread_bin_edges=edges.tolist(),
                          flow_spread_error={str(hour): points(binned_xy[i]) for i, hour in enumerate(FLOW_HOURS)},
                          flow_spread_bin_mass={str(hour): binned_mass[i].tolist() for i, hour in enumerate(FLOW_HOURS)})

rank_max = np.ceil(1.07 * rank_upper / .04) * .04
for ax in axes[3]:
    ax.set_ylim(0, rank_max)
    ax.set_yticks(np.arange(0, rank_max + .001, .04))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
# Column headers carry the physical units shared by the first three rows.
ROW_TITLES = ("Ensemble-mean accuracy", "Probabilistic skill", "Spread–error diagram", "Rank histogram")
Y_LABELS = ("RMSE", "CRPS", "RMSE", "Frequency")
for ax, ylabel in zip(axes[:, 0], Y_LABELS, strict=True):
    ax.set_ylabel(ylabel, fontsize=9, weight="normal")
    ax.yaxis.set_label_coords(23.5/(WIDTH*72), (ax.get_position().y0+ax.get_position().y1)/2,
                              transform=fig.transFigure)
panel_labels = []
row_titles = []
for i, heading in enumerate(ROW_TITLES):
    box = axes[i, 0].get_position()
    y = box.y1 + 5.8 / HEIGHT_PT
    panel_labels.append(fig.text(.0135, y, "abcd"[i], weight="bold", fontsize=12, va="baseline"))
    row_titles.append(fig.text(box.x0, y, heading, fontsize=9.0, weight="bold", va="baseline", color="#171D23"))
for ax in axes.flat:
    ax.tick_params(labelsize=8.05, length=2.3, pad=2.1)
    for spine in ax.spines.values():
        spine.set_linewidth(.55)
        spine.set_color("#56616B")
for ax in axes[:3].flat:
    ax.yaxis.get_major_formatter().set_useOffset(False)

fig.canvas.draw()
renderer = fig.canvas.get_renderer()
gap_pt = 4.5
for label, title in zip(panel_labels, row_titles, strict=True):
    right = label.get_window_extent(renderer).x1
    target = right + gap_pt * fig.dpi / 72
    title.set_x(fig.transFigure.inverted().transform((target, 0))[0])
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
label_gaps_pt = [(title.get_window_extent(renderer).x0 - label.get_window_extent(renderer).x1)
                 * 72 / fig.dpi for label, title in zip(panel_labels, row_titles, strict=True)]
np.testing.assert_allclose(label_gaps_pt, gap_pt, rtol=0, atol=.05)
assert_left_to_right_order(fig, dict(zip("abcd", panel_labels)), dict(zip("abcd", row_titles)),
                           min_gap_pt=4.4, max_gap_pt=4.6)
for row, ax in enumerate(axes[:, 0]):
    ticks = [t for t in ax.get_yticklabels() if t.get_visible() and t.get_text()]
    left = min(ticks, key=lambda t: t.get_window_extent(renderer).x0)
    assert_left_to_right_order(fig, {"axis":ax.yaxis.label}, {"axis":left}, min_gap_pt=2.0)
    print(ROW_TITLES[row], "Y clearance (pt)", round((left.get_window_extent(renderer).x0 -
          ax.yaxis.label.get_window_extent(renderer).x1)*72/fig.dpi,2))
row_texts = []
for row, label in ((1, "Assimilation window (h)"),
                   (2, "RMS spread"),
                   (3, "ERA5 rank")):
    row_texts.append(fig.text(.544, axes[row, 0].get_position().y0 - 15.7/HEIGHT_PT,
                               label, ha="center", va="top", fontsize=8.75))
method_handles = [Line2D([], [], **line, lw=1.22, ms=3.45, label=ARM_NAMES[arm])
                  for arm, line in ARM_LINES.items()]
time_handles = [Patch(facecolor=FLOW_TIME_LINES[hour]["color"], edgecolor="none",
                      label=rf"$h_{{{hour}}}$") for hour in FLOW_HOURS]
key_style = dict(fancybox=False, framealpha=1., fontsize=8.05, borderpad=.32,
                 handlelength=1.7, columnspacing=1.36, handletextpad=.47)
method_legend_y = axes[1, 0].get_position().y0 - 33.5 / HEIGHT_PT
method_legend = fig.legend(handles=method_handles, bbox_to_anchor=(.544, method_legend_y),
                           loc="center", ncol=3, frameon=False, **key_style)
time_legend = fig.legend(handles=time_handles, bbox_to_anchor=(.544, 7.5 / HEIGHT_PT),
                         loc="lower center", ncol=3, frameon=False, **key_style)
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
for row, title in enumerate(row_titles):
    bb=title.get_window_extent(renderer)
    for artist in fig.texts:
        if artist.get_gid() and artist.get_gid().startswith("column-"):
            other=artist.get_window_extent(renderer)
            if min(bb.x1,other.x1) > max(bb.x0,other.x0) and row == 0:
                print('Column title clearance (pt)',round((other.y0-bb.y1)*72/fig.dpi,2))
                assert other.y0 > bb.y1 + 1.5*fig.dpi/72
style.save_figure(
    fig, ROOT / "fig5_ensemble_evolution", dpi=380, final_width_in=WIDTH,
    layout=dict(data_axes={f"panel_{r}_{c}": axes[r, c] for r in range(4) for c in range(4)},
                logical_panel_count=4, panel_labels=panel_labels,
                legend_groups={"methods in a–b": (method_legend, list(axes[:2].flat)),
                               "Flow times in c–d": (time_legend, list(axes[2:].flat))},
                legend_collision_artists={f"row_xlabel_{i}": label for i, label in enumerate(row_texts)}),
)
