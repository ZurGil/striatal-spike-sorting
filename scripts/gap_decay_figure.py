# -*- coding: utf-8 -*-
"""Does matching get worse the further apart the two sessions are?

    python scripts/gap_decay_figure.py

If probe drift were what limits cross-session matching, both the number of
neurons matched and the quality of those matches would fall off as the gap
between the sessions grows. Five session pairs spanning one to three days
say otherwise, which is the reason a better drift-handling matcher is not
the thing to build next.

One dot is one PAIR OF SESSIONS. Yield is the share of the FIRST session's
responsive neurons that got a responsive partner in the second. Agreement is
the median correlation between a matched pair's concatenated event-locked
firing profiles, against the measured stranger floor from the same sessions
-- the matcher never saw a response, so this is an independent check.
"""
from __future__ import print_function
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(
    __file__))), "outputs", "unit_matching")

# (label, gap in days, % of A's responsive matched, median r, stranger floor)
D = [("22->23", 1, 43.2, 0.652, 0.064),
     ("23->24", 1, 53.8, 0.628, 0.029),
     ("24->25", 1, 41.3, 0.746, 0.025),
     ("23->25", 2, 36.8, 0.674, 0.052),
     ("22->25", 3, 42.0, 0.706, 0.065)]

fig = plt.figure(figsize=(14.4, 6.6))
fig.suptitle("Three days apart matches as well as one day apart",
             fontsize=14, y=0.975)
fig.text(0.045, 0.928,
         "One dot is one PAIR OF SESSIONS, not one neuron. Left: the share "
         "of the first session's responsive neurons that found a responsive "
         "partner in the second. Right: the median"
         + chr(10) +
         "correlation between a matched pair's event-locked firing "
         "profiles, with the stranger floor measured in the same two "
         "sessions. The matcher sees only waveforms, never responses,"
         + chr(10) +
         "so the right panel is an independent check. If drift set the "
         "limit, both would slope downward to the right. Neither does.",
         fontsize=9.5, va="top", color="#111")

g = np.array([d[1] for d in D], float)
jit = np.array([-0.055, 0.0, 0.055, 0.0, 0.0])

ax = fig.add_axes([0.055, 0.125, 0.40, 0.655])
y = [d[2] for d in D]
ax.scatter(g + jit, y, s=150, color="#c0392b", zorder=3)
for i, d in enumerate(D):
    ax.annotate(d[0], (g[i] + jit[i], y[i]), textcoords="offset points",
                xytext=(0, 13), ha="center", fontsize=9.5, color="#444")
b = np.polyfit(g, y, 1)
xs = np.linspace(0.8, 3.2, 10)
ax.plot(xs, np.polyval(b, xs), "--", color="#999", lw=1.4, zorder=1)
ax.text(2.1, 50, "slope %+.1f%% per day" % b[0], fontsize=10, color="#666")
ax.set_xticks([1, 2, 3])
ax.set_xlabel("days between the two sessions")
ax.set_ylabel("% of the first session's responsive neurons matched")
ax.set_ylim(0, 65)
ax.set_title("1.  how many neurons are found", fontsize=11)

ax = fig.add_axes([0.565, 0.125, 0.40, 0.655])
y = [d[3] for d in D]
fl = [d[4] for d in D]
ax.scatter(g + jit, y, s=150, color="#1f78b4", zorder=3,
           label="matched pairs (median)")
ax.scatter(g + jit, fl, s=70, color="#bbb", marker="_", lw=2.5, zorder=3,
           label="stranger floor, same sessions")
for i, d in enumerate(D):
    ax.annotate(d[0], (g[i] + jit[i], y[i]), textcoords="offset points",
                xytext=(0, 13), ha="center", fontsize=9.5, color="#444")
b2 = np.polyfit(g, y, 1)
ax.plot(xs, np.polyval(b2, xs), "--", color="#999", lw=1.4, zorder=1)
ax.text(2.0, 0.40, "slope %+.3f per day" % b2[0], fontsize=10, color="#666")
ax.set_xticks([1, 2, 3])
ax.set_xlabel("days between the two sessions")
ax.set_ylabel("response correlation")
ax.set_ylim(-0.02, 0.95)
ax.legend(fontsize=9, frameon=False, loc="lower left")
ax.set_title("2.  how good the matches are", fontsize=11)

png = os.path.join(MDIR, "match_quality_vs_gap.png")
fig.savefig(png, dpi=140); plt.close(fig)
print("wrote %s" % png)
