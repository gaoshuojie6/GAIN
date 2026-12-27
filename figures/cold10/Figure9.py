"""Reproduce Figure 9 from Figure9.csv. Run python Figure9.py.
Requires numpy, pandas and matplotlib. No server or project files needed.

Panel a contains case means and pointwise 95% intervals (lo, hi).
At hour 6, pct and its interval give GAIN relative to LETKF.
Intervals were computed by date-block bootstrap (10,000 draws, seed 20261209).
Panel b contains RMS errors and RMS spreads at hour 6 after case aggregation.
Bin 0 is observed. Bins 1–5 have upper bounds 200 to 1000 km, 6 is >1000 km.
Each method uses its retained observations from the same prescribed network.
"""

from pathlib import Path
from matplotlib.offsetbox import AnchoredOffsetbox, TextArea
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter, MaxNLocator
from matplotlib.transforms import ScaledTranslation

root = Path(__file__).resolve().parent
df = pd.read_csv(root / "Figure9.csv")
S = df.query("panel=='a'")
B = df.query("panel=='b'")
P = S.query("hour==6 and method=='gain'").set_index("variable")
assert df.cases.nunique() == 1 and len(P) == 4
n = int(df.cases.iloc[0])
expected = 24
names = {
    "Z500": r"$Z_{500}$ (gpm)",
    "T850": r"$T_{850}$ (K)",
    "u850": r"$u_{850}$ (m s$^{-1}$)",
    "q850": r"$q_{850}$ (g kg$^{-1}$)",
}
styles = {
    "gain": ("#1F4F7A", "o", "GAIN, 10 members"),
    "letkf": ("#2A9D8F", "^", "LETKF, 20 members"),
    "obs_only": ("#BA7D3D", None, "Observation-only analysis"),
}

# Frozen plot style for the final 7.2-inch page.
matplotlib.rcdefaults()
matplotlib.rcParams.update(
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
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "lines.linewidth": 1.0,
        "lines.markersize": 2.6,
        "pdf.fonttype": 42,
        "savefig.dpi": 300,
        "savefig.pad_inches": 0.02,
        "xtick.labelsize": 8,
        "xtick.major.pad": 2.5,
        "xtick.major.size": 2.5,
        "xtick.major.width": 0.5,
        "xtick.minor.width": 0.4,
        "ytick.labelsize": 8,
        "ytick.major.pad": 2.5,
        "ytick.major.size": 2.5,
        "ytick.major.width": 0.5,
        "ytick.minor.width": 0.4,
    }
)
fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.7), dpi=150)
fig.subplots_adjust(left=0.092, right=0.976, top=0.841, bottom=0.185, wspace=0.318, hspace=0.354)
ink = "#212830"
texts = {}


def label(k, x, y, s, **kw):
    texts[k] = fig.text(x, y, s, ha="center", va="center", **kw)


def ticks(ax, low, high):
    for seq in (
        (1, 2, 5),
        (1, 2, 3, 4, 5, 6, 8),
        (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8),
        np.arange(10, 100, 2) / 10,
        np.arange(100, 1000, 5) / 100,
    ):
        t = [v for p in range(-3, 4) for v in np.multiply(seq, 10.0**p) if low <= v <= high]
        if len(t) >= 4:
            break
    ax.yaxis.set_major_locator(FixedLocator(t))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}"))


if n < expected:
    label(
        "preliminary",
        0.5,
        0.976,
        f"PRELIMINARY: {n} of {expected} cases",
        fontsize=9,
        color="#A52532",
        weight="bold",
    )
for letter, y in [("a", 0.945), ("b", axes[1, 0].get_position().y1 + 0.022)]:
    text = TextArea(letter, textprops={"fontsize": 12, "fontweight": "bold"})
    fig.add_artist(
        AnchoredOffsetbox(
            loc="upper left",
            child=text,
            frameon=False,
            pad=0,
            borderpad=0,
            bbox_to_anchor=(0.008, y),
            bbox_transform=fig.transFigure,
        )
    )
label("reference", 0.048, 0.879, "vs LETKF", fontsize=8, color=ink)
for j, (v, name) in enumerate(names.items()):
    a, b = axes[:, j]
    cx = a.get_position().x0 + a.get_position().width / 2
    label("title" + v, cx, 0.925, name, fontsize=9)
    r = P.loc[v]

    def f(x):
        return f"{x:+.0f}".replace("-", "−")

    label(
        "ci" + v, cx, 0.879, f"{f(r.pct)}%  [{f(r.pct_lo)}, {f(r.pct_hi)}]", fontsize=8.5, color=ink
    )
    sub = S[S.variable == v]
    low, high = sub.lo.min(), sub.hi.max()
    pad = (high / low) ** 0.083
    a.set(yscale="log", ylim=(low / pad, high * pad), xlim=(-0.54, 6.29), xticks=np.arange(7))
    ticks(a, low / pad, high * pad)
    for m in ("obs_only", "letkf", "gain"):
        color, mk, _ = styles[m]
        t = sub[sub.method == m].sort_values("hour")
        if t.empty:
            continue
        h = t.hour.to_numpy()
        x = t.rmse.to_numpy()
        a.fill_between(h, t.lo, t.hi, color=color, alpha=0.19, lw=0)
        a.plot(
            h, x, color=color, ls="-" if mk else (0, (3.6, 2)), lw=1.23 if mk else 1.15, zorder=3
        )
        if mk:
            a.plot(
                h[1:],
                x[1:],
                ls="none",
                marker=mk,
                color=color,
                ms=3.15 if m == "gain" else 3.65,
                mew=0.55,
                zorder=4,
            )
            # Keep time and values unchanged. Displace only the hollow glyphs in print points.
            dx = -2.5 if m == "gain" else 2.5
            a.plot(
                [0],
                [x[0]],
                marker=mk,
                ls="none",
                ms=3.8 if m == "gain" else 4.35,
                mew=1.0,
                color=color,
                mfc="white",
                zorder=5,
                transform=a.transData + ScaledTranslation(dx / 72, 0, fig.dpi_scale_trans),
            )
    q = B[B.variable == v]
    ymax = q[["rmse", "spread"]].to_numpy().max() * 1.07
    b.set(xlim=(-0.36, 6.37), ylim=(0, ymax))
    b.set_xticks([0, 2, 4, 6], ["0", "400", "800", ">1000"])
    b.set_xticks([1, 3, 5], minor=True)
    b.tick_params(axis="x", which="minor", length=2)
    b.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    b.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}"))
    for m in ("letkf", "gain"):
        color, mk, _ = styles[m]
        t = q[q.method == m].sort_values("bin")
        ms = 3.25 if m == "gain" else 3.8
        b.plot(t.bin, t.rmse, marker=mk, color=color, ms=ms, lw=1.2, mew=0.55, zorder=3)
        b.plot(
            t.bin,
            t.spread,
            ls=(0, (3.5, 2)),
            marker=mk,
            mfc="white",
            color=color,
            ms=ms,
            lw=1.0,
            mew=0.95,
            zorder=4,
            clip_on=False,
        )
for i, s in enumerate(["RMSE (log scale)", "RMSE or spread"]):
    ax = axes[i, 0]
    ax.set_ylabel(s)
    ax.yaxis.set_label_coords(-0.291, 0.5)
label("time", 0.534, 0.496, "Hour")
label("distance", 0.534, 0.121, "Distance to nearest observation, upper bin limit (km)")
methods = [
    Line2D([], [], color=c, marker=m, ls="-" if m else (0, (3.6, 2)), lw=1.2, ms=3.7, label=t)
    for method, (c, m, t) in styles.items()
    if method in set(S.method)
]
neutral = "#4C535A"
types = [
    Line2D(
        [],
        [],
        color=neutral,
        marker="o",
        mfc="white",
        ls="none",
        ms=4,
        label="Initial ensemble (a)",
    ),
    Line2D([], [], color=neutral, marker="o", lw=1.1, ms=3.3, label="RMSE (b)"),
    Line2D(
        [],
        [],
        color=neutral,
        marker="o",
        mfc="white",
        ls="--",
        lw=1,
        ms=3.3,
        label="RMS spread (b)",
    ),
]
for k, items, y in [("methods", methods, 0.073), ("symbols", types, 0.029)]:
    fig.legend(
        handles=items,
        loc="center",
        bbox_to_anchor=(0.525, y),
        ncol=len(items),
        handlelength=2.15,
        handletextpad=0.6,
        columnspacing=2.2,
        borderaxespad=0,
        borderpad=0.05,
    )

fig.savefig(
    root / "Figure9.pdf",
    metadata={"Creator": "Academic plotting kernel", "CreationDate": None, "ModDate": None},
)
plt.close(fig)
