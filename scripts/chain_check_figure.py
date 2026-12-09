# -*- coding: utf-8 -*-
"""Does following a neuron day by day agree with matching it directly?

    python scripts/chain_check_figure.py

The split-half control measures the matcher against pairs that are the same
neuron by construction, but only WITHIN one session. Across days there is no
ground truth at all, so the next best thing is a consistency check the
matcher cannot game: match 22->23, 23->24 and 24->25, follow the chain to
its end, and compare that against the 22->25 match computed independently,
which never saw the intermediate days.

Every disagreement is at least one error among the four matches involved.
Agreement does not prove identity -- a matcher that makes the SAME mistake
twice would agree with itself -- but a procedure with a high error rate
cannot produce a high agreement, so the number bounds the error from above.

The second panel is the attrition: of the responsive neurons on the first
day, how many are still being followed three days later. That is the number
that decides what a four-session analysis can actually be run on.
"""
from __future__ import print_function

import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
MDIR = os.path.join(OUT, "unit_matching")

from match_response_agreement import SYNCED, curated                # noqa: E402

S = ["20260922_144404", "20260923_105129", "20260924_121751",
     "20260925_103539"]
SHORT = ["22 Sep", "23 Sep", "24 Sep", "25 Sep"]


def main():
    cur = {s: curated(SYNCED % (s, s))[1] for s in S}

    def load(a, b, resp):
        p = os.path.join(MDIR, ("responsive_set_%s__%s.csv" % (a, b)) if resp
                         else ("unitmatch_%s__%s_matches.csv" % (a, b)))
        d = pd.read_csv(p)
        out = {}
        for _i, r in d.iterrows():
            x, y = int(r.unit_a), int(r.unit_b)
            if x in cur[a] and y in cur[b]:
                out[cur[a][x]] = cur[b][y]
        return out

    res = {}
    for resp in (False, True):
        s1, s2, s3 = (load(S[0], S[1], resp), load(S[1], S[2], resp),
                      load(S[2], S[3], resp))
        direct = load(S[0], S[3], resp)
        chain = {a: s3[s2[b]] for a, b in s1.items()
                 if b in s2 and s2[b] in s3}
        both = set(chain) & set(direct)
        agree = sum(1 for a in both if chain[a] == direct[a])
        res[resp] = dict(s1=s1, s2=s2, s3=s3, direct=direct, chain=chain,
                         both=both, agree=agree)

    nresp = {}
    for s in S:
        d = pd.read_csv(os.path.join(OUT, "modulation_%s.csv" % s))
        nresp[s] = len(set(int(u) for u in d[d.unit_modulated].unit_id))

    fig = plt.figure(figsize=(15.5, 7.4))
    fig.suptitle("Following a neuron across four days: does the chain agree "
                 "with matching it directly?", fontsize=14, y=0.975)
    fig.text(0.045, 0.935,
             "Left: match 22->23, 23->24 and 24->25, follow each neuron to "
             "the end, and compare against the 22->25 match computed on its "
             "own. A disagreement means at least one" + chr(10) +
             "of the four matches is wrong. Right: how many of the first "
             "day's RESPONSIVE neurons are still being followed on each "
             "later day. Nothing here saw a response.",
             fontsize=9.6, va="top", color="#111")

    ax = fig.add_axes([0.055, 0.12, 0.40, 0.70])
    labs, agr, tot = [], [], []
    for resp, name in ((False, "all units"),
                       (True, "responsive set")):
        r = res[resp]
        labs.append("%s\n%d testable chains" % (name, len(r["both"])))
        agr.append(r["agree"])
        tot.append(len(r["both"]))
    x = np.arange(2)
    ax.bar(x, tot, color="#dcdcdc", width=0.55, label="chains that could be "
           "tested")
    ax.bar(x, agr, color="#1f78b4", width=0.55, label="chain and direct "
           "match agree")
    for i in range(2):
        pct = 100.0 * agr[i] / max(tot[i], 1)
        ax.text(i, tot[i] + 2, "%.1f%%" % pct, ha="center", fontsize=13,
                weight="bold", color="#1f78b4")
        ax.text(i, agr[i] / 2.0, "%d" % agr[i], ha="center", fontsize=11,
                color="white", weight="bold")
        ax.text(i, tot[i] - (tot[i] - agr[i]) / 2.0, "%d disagree"
                % (tot[i] - agr[i]), ha="center", fontsize=9, color="#555")
    ax.set_xticks(x)
    ax.set_xticklabels(labs, fontsize=10)
    ax.set_ylabel("neurons")
    ax.set_ylim(0, max(tot) * 1.18)
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    ax.set_title("1.  chain against direct match", fontsize=11)

    ax = fig.add_axes([0.565, 0.12, 0.40, 0.70])
    r = res[True]
    kept = [nresp[S[0]]]
    alive = set(r["s1"])
    kept.append(len(alive))
    alive2 = set(b for a, b in r["s1"].items() if b in r["s2"])
    kept.append(len(alive2))
    kept.append(len(r["chain"]))
    ax.plot(range(4), kept, "o-", color="#c0392b", lw=2.2, ms=9)
    for i, v in enumerate(kept):
        ax.annotate("%d" % v, (i, v), textcoords="offset points",
                    xytext=(0, 11), ha="center", fontsize=12, weight="bold")
        if i:
            ax.annotate("%.0f%% of day 1" % (100.0 * v / kept[0]),
                        (i, v), textcoords="offset points", xytext=(0, -20),
                        ha="center", fontsize=8.5, color="#777")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["responsive\non %s" % SHORT[0]]
                       + ["still followed\non %s" % s for s in SHORT[1:]],
                       fontsize=9)
    ax.set_ylim(0, kept[0] * 1.2)
    ax.set_ylabel("neurons")
    ax.set_title("2.  how many responsive neurons survive the chain",
                 fontsize=11)

    png = os.path.join(MDIR, "chain_check_22_to_25.png")
    fig.savefig(png, dpi=140)
    plt.close(fig)
    print("wrote %s" % png)
    for resp, name in ((False, "all units"), (True, "responsive set")):
        r = res[resp]
        print("   %-15s chains %3d, testable %3d, agree %3d (%.1f%%)"
              % (name, len(r["chain"]), len(r["both"]), r["agree"],
                 100.0 * r["agree"] / max(len(r["both"]), 1)))


if __name__ == "__main__":
    main()
