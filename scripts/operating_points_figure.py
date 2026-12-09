# -*- coding: utf-8 -*-
"""Is our matcher's threshold the thing holding it back? No.

    python scripts/operating_points_figure.py

Our footprint matcher finds more pairs than UnitMatch and a smaller share of
them survive the response check. The obvious suspicion is that our operating
point is simply too loose, so this plots three of them on one plane.

The x axis is how many responsive-to-responsive pairs the matcher produced,
summed over five session pairs spanning one to three days. The y axis is the
share of those that beat their OWN null -- the 95th percentile of that unit
against every other candidate in the other session. Multiply the two and you
get the pairs you could actually defend, which is what the grey curves are:
every point on one curve delivers the same number of supported pairs.

Moving up and to the right is better. Moving along a grey curve is a trade
that gains nothing.
"""
from __future__ import print_function
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(
    __file__))), "outputs", "unit_matching")

# name, pairs scored, pairs that beat their own null, colour
PTS = [("our matcher,\nstandard cut", 222, 147, "#c0392b"),
       ("our matcher,\nstrict cut", 129, 89, "#e59866"),
       ("UnitMatch", 209, 153, "#1f78b4")]

fig = plt.figure(figsize=(11.6, 7.4))
fig.suptitle("Tightening our matcher's threshold does not buy anything",
             fontsize=14, y=0.972)
fig.text(0.072, 0.915,
         "Each dot is one MATCHER AT ONE SETTING, summed over five session "
         "pairs one to three days apart."
         + chr(10) +
         "Right = finds more responsive pairs. Up = a larger share of them "
         "beat their own null, the 95th"
         + chr(10) +
         "percentile of that unit against every other candidate. Grey "
         "curves join settings delivering the same"
         + chr(10) +
         "number of defensible pairs, labelled with that number: a move "
         "ALONG a curve is pure trade, and only"
         + chr(10) +
         "a move to a higher curve is progress. The matcher never sees a "
         "response, so the vertical axis judges it.",
         fontsize=9.4, va="top", color="#111")

ax = fig.add_axes([0.095, 0.115, 0.845, 0.715])
xs = np.linspace(80, 260, 200)
for k in (80, 110, 147):
    ys = 100.0 * k / xs
    ok = ys <= 100
    ax.plot(xs[ok], ys[ok], color="#d8d8d8", lw=1.2, zorder=1)
    # label each curve low down, where the plane is empty
    xlab = 100.0 * k / 57.8
    if 95 < xlab < 270:
        ax.text(xlab, 57.4, "%d supported" % k, fontsize=8.5,
                color="#999", ha="center", va="top", rotation=-30)

for name, n, good, col in PTS:
    y = 100.0 * good / n
    ax.scatter([n], [y], s=260, color=col, zorder=4,
               edgecolor="white", linewidth=1.5)
    ax.annotate("%s\n%d pairs x %.0f%% = %d supported" % (name, n, y, good),
                (n, y), textcoords="offset points",
                xytext=(0, -58 if "strict" in name else 26),
                ha="center", fontsize=10, color=col, weight="bold")

ax.set_xlim(95, 272)
ax.set_ylim(54, 79)
ax.set_xlabel("responsive-to-responsive pairs found (five session pairs "
              "pooled)")
ax.set_ylabel("% of those pairs that beat their own null")
ax.grid(alpha=0.12)

png = os.path.join(MDIR, "operating_points.png")
fig.savefig(png, dpi=140); plt.close(fig)
print("wrote %s" % png)
for name, n, good, col in PTS:
    print("   %-28s %3d pairs, %3d supported (%.1f%%)"
          % (name.replace(chr(10), " "), n, good, 100.0 * good / n))
