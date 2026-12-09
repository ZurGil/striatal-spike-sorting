# -*- coding: utf-8 -*-
"""Our footprint matcher against UnitMatch, consecutive days vs skipping days.

    python scripts/matcher_vs_gap_figure.py

Our matcher scores three features of the raw mean waveform -- the amplitude
footprint across channels, the correlation of the whole time x channel
matrix, and the distance between centroids -- weighted by a discriminant fit
on each session's own split-half control. UnitMatch scores five, adding how
the footprint's centre of mass TRAVELS during the spike, and corrects drift
explicitly. Neither ever sees a response.

So response agreement is an independent referee for both, and the question
here is whether either degrades when sessions are further apart.

One dot is one PAIR OF SESSIONS. Left: the share of the first session's
responsive neurons given a responsive partner. Right: the share of those
pairs whose response correlation beats the 95th percentile of the same unit
against every other candidate in the first session -- a per-unit null, so a
neuron with a bland profile cannot pass by being generic.
"""
from __future__ import print_function
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(
    __file__))), "outputs", "unit_matching")

# label, gap, ours(%A, beats-null%, n), unitmatch(%A, beats-null%, n)
D = [("22->23", 1, (39.5, 67.7, 31), (39.5, 69.0, 42)),
     ("23->24", 1, (65.1, 63.9, 61), (51.9, 74.5, 51)),
     ("24->25", 1, (42.1, 67.3, 52), (41.3, 71.4, 49)),
     ("23->25", 2, (47.2, 70.2, 47), (34.9, 78.4, 37)),
     ("22->25", 3, (40.7, 61.3, 31), (44.4, 73.3, 30))]

OURS, UM = "#c0392b", "#1f78b4"
fig = plt.figure(figsize=(14.8, 7.0))
fig.suptitle("Two matchers, consecutive days and skipped days",
             fontsize=14, y=0.975)
fig.text(0.045, 0.930,
         "One dot is one PAIR OF SESSIONS. Left: how many of the first "
         "session's responsive neurons got a responsive partner. Right: how "
         "many of those pairs beat their OWN null -- the"
         + chr(10) +
         "95th percentile of that unit against every other candidate, so a "
         "bland profile cannot pass by being generic. Neither matcher ever "
         "sees a response, so the right panel judges both."
         + chr(10) +
         "Jitter separates the three one-day pairs; they all sit at x=1.",
         fontsize=9.5, va="top", color="#111")

g = np.array([d[1] for d in D], float)
jit = np.array([-0.07, 0.0, 0.07, 0.0, 0.0])

for k, (idx, ylab, title, lo, hi) in enumerate([
        (0, "% of the first session's responsive neurons matched",
         "1.  how many neurons each finds", 0, 72),
        (1, "% of matched pairs that beat their own null",
         "2.  how many of them survive the response check", 0, 92)]):
    ax = fig.add_axes([0.055 + k * 0.510, 0.125, 0.40, 0.655])
    for jj, (who, col, name) in enumerate((
            (2, OURS, "our footprint matcher"), (3, UM, "UnitMatch"))):
        y = [d[who][idx] for d in D]
        ax.scatter(g + jit, y, s=140, color=col, zorder=3, label=name)
        b = np.polyfit(g, y, 1)
        xs = np.linspace(0.8, 3.2, 10)
        ax.plot(xs, np.polyval(b, xs), "--", color=col, lw=1.3, alpha=0.55,
                zorder=1)
        off = (hi - lo) * (0.035 if jj == 0 else -0.035)
        ax.text(3.22, np.polyval(b, 3.2) + off, "  %+.1f/day" % b[0],
                fontsize=9, color=col, va="center")
    for i, d in enumerate(D):
        ax.annotate(d[0], (g[i] + jit[i], max(d[2][idx], d[3][idx])),
                    textcoords="offset points", xytext=(0, 12),
                    ha="center", fontsize=9, color="#555")
    ax.set_xticks([1, 2, 3]); ax.set_xlim(0.7, 3.75)
    ax.set_xlabel("days between the two sessions")
    ax.set_ylabel(ylab); ax.set_ylim(lo, hi)
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=9, frameon=False, loc="lower left")

png = os.path.join(MDIR, "matchers_vs_gap.png")
fig.savefig(png, dpi=140); plt.close(fig)
print("wrote %s" % png)
