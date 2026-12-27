"""GAIN Figure 8. Run python render.py with the CSV in the same directory.

Dependencies: NumPy and Matplotlib. The CSV contains the plotted values for
24 starts. Panel a uses the 1 h analysis as the initial state for a three-hour
forecast. Panels b and c show the difference between the mean of the ten
member RMS values and the time-matched ERA5 RMS at each pressure.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
from matplotlib.ticker import FormatStrFormatter
import numpy as np

STEM = Path(__file__).with_name("fig8_physical_balance")
HOURS = (0, 1, 6)


def panel_label(fig, letter, x, y):
    text = TextArea(letter, textprops={"fontsize": 12, "fontweight": "bold",
                                      "fontfamily": "DejaVu Sans"})
    group = HPacker(children=[text], align="baseline", pad=0, sep=4)
    fig.add_artist(AnchoredOffsetbox(
        loc="upper left", child=group, frameon=False, pad=0, borderpad=0,
        bbox_to_anchor=(x, y), bbox_transform=fig.transFigure))


def values(rows, key):
    return np.array([float(row[key]) for row in rows])


def draw():
    with STEM.with_suffix(".csv").open(newline="", encoding="utf-8") as handle:
        data = list(csv.DictReader(handle))
    spt = sorted((row for row in data if row["diagnostic"] == "spt"),
                 key=lambda row: float(row["lead_h"]))
    profiles = [row for row in data if row["diagnostic"] in ("hydro", "geo")]
    if len(spt) != 18 or len(profiles) != 135:
        raise ValueError("Expected 18 forecast intervals and 135 profile points.")
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titleweight": "normal",
        "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 9,
        "ytick.labelsize": 9, "legend.fontsize": 9, "axes.linewidth": 0.5,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": None,
    })
    width = 168 / 25.4
    fig = plt.figure(figsize=(width, 3.50), dpi=144)
    tendency = fig.add_axes([.094, .277, .244, .594])
    hydro = fig.add_axes([.462, .277, .235, .594])
    geo = fig.add_axes([.749, .277, .227, .594], sharey=hydro)
    blue = "#2f6f9f"

    titles = ["Surface pressure\ntendency", "Hydrostatic balance", "Geostrophic balance"]
    for i, ax in enumerate((tendency, hydro, geo)):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d9dce0", lw=.48)
        ax.tick_params(pad=2.5)
        ax.set_title(titles[i], loc="center", fontsize=9, weight="bold",
                     pad=8 if i else 5, linespacing=1.02)
        panel_label(fig, "abc"[i], [.016, .38, .714][i], .965 if i == 0 else .944)

    # Panel a. Each point lies at the midpoint of a ten-minute interval.
    lead = values(spt, "lead_h")
    np.testing.assert_allclose(lead, np.arange(5, 180, 10) / 60, atol=1e-12)
    tendency.fill_between(lead, values(spt, "member_p025"), values(spt, "member_p975"),
                          color=blue, alpha=.22, lw=0)
    flow, = tendency.plot(lead, values(spt, "analysis"), color=blue, lw=1.45, label="1 h analysis")
    era5, = tendency.plot(lead, values(spt, "era5"), color="#606060", ls="--", lw=1.35, label="ERA5")
    tendency.set(xlim=(0, 3), ylim=(.42, 1.88), xticks=[0, 1, 2, 3],
                 yticks=[.6, .9, 1.2, 1.5, 1.8], xlabel="Forecast lead (h)", ylabel=r"hPa h$^{-1}$")
    tendency.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))

    # Panels b and c. Pressure is the band midpoint for hydro and the level for geo.
    hydro.set(ylim=(1000, 100), yticks=[1000, 850, 700, 500, 300, 200, 100], ylabel="Pressure (hPa)")
    geo.tick_params(axis="y", labelleft=False, length=0)
    styles = [("#51555a", (0, (3.9, 2.2)), 1.15), (blue, "-", 1.25), ("#cc6310", (0, (1.6, 1.3)), 1.2)]
    handles = []
    for ax, metric in [(hydro, "hydro"), (geo, "geo")]:
        ax.axvline(0, color="#767676", lw=.72, zorder=1)
        lo = hi = 0
        for hour, (color, dash, width) in zip(HOURS, styles):
            rows = [r for r in profiles if r["diagnostic"] == metric and int(r["hour"]) == hour]
            rows.sort(key=lambda r: float(r["pressure_hPa"]), reverse=True)
            pressure = values(rows, "pressure_hPa")
            delta = values(rows, "difference")
            if len(delta) != (18 if metric == "hydro" else 27) or not np.all(np.diff(pressure) < 0):
                raise ValueError(f"Invalid {metric} pressure grid at {hour} h")
            np.testing.assert_allclose(delta, values(rows, "analysis") - values(rows, "era5"),
                                       atol=1e-12, rtol=0)
            line, = ax.plot(delta, pressure, color=color, ls=dash, lw=width, label=f"{hour} h",
                            marker="o" if hour == 6 else None, markevery=(1, 3),
                            markersize=3.1, markerfacecolor="white", markeredgewidth=.9)
            if ax is hydro:
                handles.append(line)
            lo = min(lo, delta.min())
            hi = max(hi, delta.max())

        step = .2 if metric == "hydro" else .5
        start = int(np.floor(lo / step))
        stop = int(np.ceil(hi / step))
        ax.set_xlim(min(-step * .28, start * step - step * .08), stop * step + step * .08)
        ax.set_xticks(np.arange(start, stop + 1) * step)
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))

    hydro.set_xlabel("RMS residual (K)\nAnalysis − ERA5", linespacing=1.2)
    geo.set_xlabel("Ageostrophic wind RMS\n" + r"Analysis − ERA5 (m s$^{-1}$)", linespacing=1.2)
    fig.legend(handles=[flow, era5], loc="lower center", bbox_to_anchor=(.216, .027),
               ncol=2, columnspacing=.95, handlelength=1.55, handletextpad=.45, borderaxespad=0)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.724, .027),
               ncol=3, columnspacing=1.45, handlelength=2.1, handletextpad=.44, borderaxespad=0)
    fig.savefig(STEM.with_suffix(".pdf"), metadata={
        "Creator": "Academic plotting kernel", "CreationDate": None, "ModDate": None,
    })
    plt.close(fig)


if __name__ == "__main__":
    draw()
