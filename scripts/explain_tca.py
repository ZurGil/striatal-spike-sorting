# -*- coding: utf-8 -*-
"""The TCA result for people, not for reviewers: one page, plain words.

    python scripts/explain_tca.py 20260923_105129 --align warp

Reads the three tables `tca_trial_structure.py` writes (neuron weights, time
courses, trial weights) and draws ONE page that says, in ordinary language,
what the analysis did and what the three most interesting components are.
It computes nothing new except the correlations it prints, so it cannot
disagree with the full diagnostic figure -- it is the same fit, explained.

Which three components it shows is decided by the numbers, not by hand:
the one that follows the session clock most strongly, the one most related
to the waiting time once that clock is removed, and the largest of the rest.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrow
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")

from tca_trial_structure import partial_spearman                  # noqa: E402

COL = {"rewarded": "#6a3d9a", "catch-correct": "#1f78b4", "error": "#e31a1c"}
NICE = {"pre": "pre", "poke": "poke", "cue": "sound", "move": "run",
        "wait": "waiting at the port", "post": "after"}


def schematic(ax):
    ax.set_xlim(0, 10); ax.set_ylim(0, 3.4); ax.axis("off")

    def cube(x, y, w, h, d, fc, label):
        ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec="#333", lw=1.1))
        ax.plot([x, x + d, x + w + d, x + w], [y + h, y + h + d,
                y + h + d, y + h], color="#333", lw=1.1)
        ax.plot([x + w, x + w + d], [y, y + d], color="#333", lw=1.1)
        ax.plot([x + w + d, x + w + d], [y + d, y + h + d], color="#333",
                lw=1.1)
        ax.text(x + w / 2.0, y - 0.3, label, ha="center", fontsize=8.5)

    cube(0.2, 1.1, 1.5, 1.5, 0.45, "#dfe8f3", "the data\n(one cube)")
    ax.text(0.95, 2.95, "neurons x time x trials", ha="center", fontsize=7.5,
            color="#555")
    ax.text(2.35, 1.75, "=", fontsize=20, ha="center", va="center")

    for i, (x, fc, lab, sub) in enumerate([
            (3.0, "#f6d6d6", "WHICH cells", "one weight\nper neuron"),
            (5.0, "#d6ecd6", "WHAT shape", "one curve\nin time"),
            (7.0, "#e6dcf2", "HOW STRONG", "one number\nper trial")]):
        ax.add_patch(Rectangle((x, 1.1), 1.2, 1.5, fc=fc, ec="#333", lw=1.1))
        ax.text(x + 0.6, 2.75, lab, ha="center", fontsize=9, weight="bold")
        ax.text(x + 0.6, 1.85, sub, ha="center", va="center", fontsize=7.5)
        if i < 2:
            ax.text(x + 1.65, 1.75, "x", fontsize=15, ha="center",
                    va="center")
    ax.text(8.9, 1.75, "+ ...", fontsize=13, va="center")
    ax.text(5.0, 0.42, "a few of these pieces added together rebuild the cube."
            "  Each piece is one 'component'.",
            ha="center", fontsize=8.5, color="#333")


def verdict(pw, pp, dr, dp):
    if abs(dr) >= 0.55 and pp >= 0.05:
        return ("#b15928",
                "Follows the CLOCK, not the task. It slides steadily through "
                "the session; once that slide is\nsubtracted, nothing is "
                "left that tracks the waiting time (rho %+.2f, p = %.2g)."
                % (pw, pp))
    if pp < 0.05:
        d = "LONGER" if pw > 0 else "SHORTER"
        if dp < 0.05:
            extra = ("It also drifts over the session (rho %+.2f), but the "
                     "link survives removing that." % dr)
        else:
            extra = ("It barely drifts over the session, so this is not a "
                     "clock effect.")
        return ("#1a7a1a",
                "Stronger on trials where the rat went on to wait %s "
                "(rho %+.2f, p = %.2g, session drift removed).\n%s"
                % (d, pw, pp, extra.strip()))
    return ("#666666",
            "No clear link to how long the rat waited (rho %+.2f, p = %.2g "
            "after removing the session drift)." % (pw, pp))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session_id")
    ap.add_argument("--align", choices=["warp", "abs"], default="warp")
    args = ap.parse_args()
    sid, al = args.session_id, args.align

    nn = pd.read_csv(os.path.join(OUT, "tca_%s_%s_neurons.csv" % (sid, al)))
    tf = pd.read_csv(os.path.join(OUT, "tca_%s_%s_time.csv" % (sid, al)))
    tt = pd.read_csv(os.path.join(OUT, "tca_%s_%s_trials.csv" % (sid, al)))
    W = nn[[c for c in nn.columns if c.startswith("w")]].to_numpy()
    T = tf[[c for c in tf.columns if c.startswith("f")]].to_numpy()
    S = tt[[c for c in tt.columns if c.startswith("s")]].to_numpy()
    units = nn.unit_id.to_numpy()
    wait = tt.wait.to_numpy()
    tri = np.arange(len(wait))
    R = W.shape[1]

    stat = []
    for r in range(R):
        pw, pp = partial_spearman(wait, S[:, r], tri)
        dr, dp = spearmanr(tri, S[:, r])
        stat.append((pw, pp, float(dr), float(dp)))

    # Prefer a component the OTHER time base agrees about. Picking the
    # largest correlation on its own would headline a component that flips
    # sign when the trial is aligned differently, which is not a result -- and
    # the two pages would then point at different components and quietly
    # contradict the comparison figure.
    confirmed = None
    cmp_path = os.path.join(OUT, "tca_%s_alignment_comparison.csv" % sid)
    if os.path.exists(cmp_path):
        cm = pd.read_csv(cmp_path)
        ok = cm[cm.verdict == "agree"]
        if len(ok):
            col = "warp" if al == "warp" else "abs"
            rho = "warp_wait" if al == "warp" else "abs_wait"
            confirmed = int(ok.loc[ok[rho].abs().idxmax(), col]) - 1
    xcheck = {}
    if os.path.exists(cmp_path):
        col = "warp" if al == "warp" else "abs"
        xcheck = {int(r[col]) - 1: {
            "agree": "the other time base agrees",
            "FLIP": "BUT the other time base gives the OPPOSITE sign",
            "one-sided": "the other time base does not find it",
            "neither": "neither time base links it to waiting time",
            "unmatched": "no counterpart in the other time base"}[r.verdict]
            for _i, r in pd.read_csv(cmp_path).iterrows()}
    if confirmed is not None:
        waitc = confirmed
        head0 = "LINKED TO THE WAITING TIME  (confirmed in both time bases)"
    else:
        waitc = int(np.argmax([abs(s[0]) if s[1] < 0.05 else 0
                               for s in stat]))
        head0 = "LINKED TO THE WAITING TIME  (NOT confirmed in the other " \
                "time base -- treat as provisional)"
    # the clock component is one that drifts AND has nothing left afterwards;
    # a component that does both is a waiting-time component, not a clock
    pure = [r for r in range(R) if stat[r][1] >= 0.05 and r != waitc]
    clock = (max(pure, key=lambda r: abs(stat[r][2])) if pure else
             int(np.argmax([abs(s[2]) if i != waitc else 0
                            for i, s in enumerate(stat)])))
    rest = [r for r in range(R) if r not in (clock, waitc)]
    size = (np.linalg.norm(W, axis=0) * np.linalg.norm(T, axis=0)
            * np.linalg.norm(S, axis=0))
    big = rest[int(np.argmax(size[rest]))] if rest else 0
    pick = [waitc, clock, big]
    head = [head0, "THE SESSION DRIFTING", "THE BIGGEST REMAINING PATTERN"]

    fig = plt.figure(figsize=(16.2, 15.0))
    schematic(fig.add_axes([0.05, 0.800, 0.90, 0.140]))
    XS = [0.055 + j * 0.2455 for j in range(4)]
    PW, PH, BLK, TOP, GAP = 0.189, 0.125, 0.222, 0.775, 0.062
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=COL[c],
                               label=c) for c in
                        ("rewarded", "catch-correct", "error")],
               loc="upper right", bbox_to_anchor=(0.99, 0.995), ncol=3,
               frameon=False, fontsize=9.5)

    seg = tf.segment.to_numpy() if al == "warp" else None
    if seg is not None:
        edges, names = [], []
        for i in range(len(seg)):
            if i == 0 or seg[i] != seg[i - 1]:
                edges.append(i); names.append(seg[i])
        edges.append(len(seg))

    for row, r in enumerate(pick):
        pw, pp, dr, dp = stat[r]
        ytxt = TOP - row * BLK
        y0 = ytxt - GAP - PH

        ax = fig.add_axes([XS[0], y0, PW, PH])
        o = np.argsort(-W[:, r])
        ax.bar(np.arange(len(units)), W[o, r], width=1.0, color="#c0392b")
        ax.set_xlim(-0.5, len(units) - 0.5)
        ax.set_xlabel("the %d neurons, strongest first" % len(units),
                      fontsize=8)
        ax.set_ylabel("weight", fontsize=8)
        cum = np.cumsum(np.sort(W[:, r])[::-1])
        nhalf = int(np.searchsorted(cum, 0.5 * cum[-1]) + 1)
        ax.set_title("WHICH cells\n%d of the %d hold half of it"
                     % (nhalf, len(units)), fontsize=9)
        ax.text(0.97, 0.9, "top: " + ", ".join(str(units[j]) for j in o[:5]),
                transform=ax.transAxes, ha="right", fontsize=7, color="#555")

        ax = fig.add_axes([XS[1], y0, PW, PH])
        ax.fill_between(np.arange(len(T)), 0, T[:, r], color="#27ae60",
                        alpha=0.85)
        if seg is not None:
            for e in edges[1:-1]:
                ax.axvline(e - 0.5, color="#aaa", lw=0.8)
            ax.set_xticks([(edges[i] + edges[i + 1]) / 2.0 - 0.5
                           for i in range(len(names))])
            ax.set_xticklabels([NICE.get(n, n) for n in names], fontsize=6.5)
            ax.set_xlim(-0.5, len(T) - 0.5)
            ax.set_xlabel("one whole trial, left to right", fontsize=8)
        else:
            ax.set_xticks(np.linspace(0, len(T) - 1, 5))
            ax.set_xticklabels(["%.0f" % v for v in
                                np.linspace(tf.t_from_side_poke.iloc[0],
                                            tf.t_from_side_poke.iloc[-1], 5)],
                               fontsize=7)
            ax.set_xlabel("seconds from arriving at the port", fontsize=8)
        ax.set_ylabel("rate (shape only)", fontsize=8)
        ax.set_title("WHEN in the trial\nthe shape those cells share",
                     fontsize=9)

        ax = fig.add_axes([XS[2], y0, PW, PH])
        for c in ("rewarded", "catch-correct", "error"):
            m = (tt.outcome == c).to_numpy()
            if m.any():
                ax.plot(tri[m], S[m, r], ".", ms=4, color=COL[c], label=c)
        ax.set_xlabel("trial, first to last", fontsize=8)
        ax.set_ylabel("strength", fontsize=8)
        ax.set_title("HOW STRONG, trial by trial\nthrough the session",
                     fontsize=9)
        ax.text(0.03, 0.95, "slides with the session: rho %+.2f" % dr,
                transform=ax.transAxes, fontsize=8, va="top",
                color=("#b15928" if abs(dr) > 0.4 else "#555"))
        ax = fig.add_axes([XS[3], y0, PW, PH])
        for c in ("rewarded", "catch-correct", "error"):
            m = (tt.outcome == c).to_numpy()
            if m.any():
                ax.plot(wait[m], S[m, r], ".", ms=4, color=COL[c])
        ax.set_xlabel("how long the rat then waited (s)", fontsize=8)
        ax.set_ylabel("strength", fontsize=8)
        ax.set_title("...and against the behaviour\nthe question we care about",
                     fontsize=9)
        ax.text(0.03, 0.95, "rho %+.2f  (p %.2g)\nafter removing the drift"
                % (pw, pp), transform=ax.transAxes, fontsize=8, va="top",
                color=("#1a7a1a" if pp < 0.05 else "#666"))

        col, txt = verdict(pw, pp, dr, dp)
        if r in xcheck:
            txt = txt + "  [cross-check: %s]" % xcheck[r]
        fig.text(0.055, ytxt, "component %d  -  %s" % (r + 1, head[row]),
                 fontsize=11, color=col, va="top", weight="bold")
        fig.text(0.055, ytxt - 0.015, txt, fontsize=9.5, color=col, va="top")

    if al == "warp":
        axis_is = "the whole trial, with the task stages marked along the bottom"
        caution = ("Time here is STRETCHED - the wait always fills the same "
                   "width, whether it lasted 1 s or 12 s. Stretching can "
                   "invent a link to waiting" + chr(10) +
                   "time, so every claim is checked against a second fit in "
                   "real seconds.")
    else:
        axis_is = "seconds from the moment the rat reached the side port"
        caution = ("Time here is in REAL SECONDS from the port. Bins after "
                   "the rat left are left out of the fit rather than counted "
                   "as silence.")
    note = (
        "HOW TO READ THIS.  Each row is one component: the same three things "
        "in the cartoon at the top, measured from the real data." + chr(10) +
        "Left, every bar is one neuron - tall bars are the cells this "
        "component is about.  Second, the time course those cells share" + chr(10) +
        "(" + axis_is + ").  Third, how strong that pattern was on each "
        "trial, in the order the rat did them.  Right, the same strengths" + chr(10) +
        "against how long the rat waited on that trial - the only panel that "
        "touches the behaviour." + chr(10) + chr(10) +
        "TWO THINGS THAT ARE EASY TO GET WRONG." + chr(10) +
        "(1) The rat waits longer as the session goes on, so almost anything "
        "that changes slowly over two hours will look related to waiting "
        "time. Every rho here" + chr(10) +
        "has that session-long drift removed first. The raw numbers are "
        "about twice as large and mostly meaningless." + chr(10) +
        "(2) " + caution + chr(10) + chr(10) +
        "Nothing is averaged across trials, and nothing is centred: each "
        "neuron is only divided by its own overall level, so a fast cell and "
        "a slow cell count the same.")
    fig.text(0.055, 0.108, note, fontsize=8.6, va="top", color="#222")

    fig.suptitle("%s  -  what the population is doing, trial by trial  "
                 "(%d neurons, %d trials, %s alignment)"
                 % (sid, len(units), len(wait),
                    "stretched-time" if al == "warp" else "real-time"),
                 fontsize=12.5)
    png = os.path.join(OUT, "tca_%s_%s_explained.png" % (sid, al))
    fig.savefig(png, dpi=140)
    plt.close(fig)
    print("wrote %s" % png)


if __name__ == "__main__":
    main()
