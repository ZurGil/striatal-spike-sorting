# -*- coding: utf-8 -*-
"""How much does the matcher get wrong, and does chaining make it worse?

    python scripts/chain_length_figure.py

Across days there is no ground truth, so reliability is measured by
consistency: match a neuron step by step through the intervening days, match
it directly across the same gap, and see whether the two routes land on the
same neuron. A disagreement means at least one of the matches involved is
wrong; it does not say which.

Doing this at two chain lengths separates the per-match error from the
accumulation. Agreement = (accuracy)^(number of matches involved): a two-step
chain plus the direct match is three matches, a three-step chain plus the
direct match is four.
"""
from __future__ import print_function
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MDIR = os.path.join(ROOT, "outputs", "unit_matching")

# measured above: (label, matches involved, testable, agree, direct yield,
#                  chain yield) -- yields are RESPONSIVE pairs
CASES = [
    ("23 -> 25\none day skipped", 3, 157, 140, 39, 29),
    ("22 -> 25\nthree days apart", 4, 118, 101, 34, 15),
]

fig = plt.figure(figsize=(14.6, 6.9))
fig.suptitle("How often is a cross-session match wrong, and what does "
             "chaining cost?", fontsize=14, y=0.975)
fig.text(0.045, 0.930,
         "A neuron is followed two ways: step by step through the days in "
         "between, and by matching the two end sessions directly. If both "
         "routes name the same neuron they AGREE; if they name"
         + chr(10) +
         "different neurons they CONTRADICT, and at least one match is "
         "wrong. Left panel counts all units; the accuracy figure divides "
         "the agreement by the number of matches involved."
         + chr(10) +
         "Right panel counts only RESPONSIVE neurons, and asks a different "
         "question: how many are left at the end of each route.",
         fontsize=9.5, va="top", color="#111")

ax = fig.add_axes([0.055, 0.125, 0.40, 0.675])
x = np.arange(len(CASES))
tot = [c[2] for c in CASES]
agr = [c[3] for c in CASES]
ax.bar(x, tot, color="#e2e2e2", width=0.5)
ax.bar(x, agr, color="#1f78b4", width=0.5)
for i, c in enumerate(CASES):
    bad = tot[i] - agr[i]
    acc = (float(agr[i]) / tot[i]) ** (1.0 / c[1])
    ax.text(i, tot[i] + 4, "%d contradict of %d" % (bad, tot[i]),
            ha="center", fontsize=10.5, color="#333")
    ax.text(i, tot[i] + 14, "%.1f%% agree" % (100.0 * agr[i] / tot[i]),
            ha="center", fontsize=13, weight="bold", color="#1f78b4")
    ax.text(i, agr[i] / 2.0, "%d matches chained\nimplies %.1f%%\naccuracy "
            "per match" % (c[1], 100 * acc), ha="center", fontsize=10,
            color="white", weight="bold")
ax.set_xticks(x); ax.set_xticklabels([c[0] for c in CASES], fontsize=10)
ax.set_ylim(0, max(tot) * 1.26)
ax.set_ylabel("neurons where both routes gave an answer")
ax.set_title("1.  the two routes against each other  (all units)",
             fontsize=11)

ax = fig.add_axes([0.565, 0.125, 0.40, 0.675])
w = 0.34
d = [c[4] for c in CASES]; ch = [c[5] for c in CASES]
ax.bar(x - w / 2, d, w, color="#c0392b", label="matched directly across "
       "the gap")
ax.bar(x + w / 2, ch, w, color="#f0b27a", label="followed step by step "
       "through the days")
for i in range(len(CASES)):
    ax.text(i - w / 2, d[i] + 0.7, "%d" % d[i], ha="center", fontsize=12,
            weight="bold")
    ax.text(i + w / 2, ch[i] + 0.7, "%d" % ch[i], ha="center", fontsize=12,
            weight="bold")
    ax.text(i, max(d[i], ch[i]) + 4.0, "chaining loses %d" % (d[i] - ch[i]),
            ha="center", fontsize=9.5, color="#777")
ax.set_xticks(x); ax.set_xticklabels([c[0] for c in CASES], fontsize=10)
ax.set_ylim(0, max(d) * 1.35)
ax.set_ylabel("responsive neurons still tracked at the end")
ax.legend(fontsize=9, frameon=False, loc="upper left")
ax.set_title("2.  what each route actually delivers  (responsive only)",
             fontsize=11)

png = os.path.join(MDIR, "chain_length_vs_error.png")
fig.savefig(png, dpi=140); plt.close(fig)
print("wrote %s" % png)
