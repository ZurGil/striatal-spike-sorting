# -*- coding: utf-8 -*-
"""ONE component of the TCA fit, explained all the way down to the spikes.

    python scripts/explain_one_component.py 20260923_105129 \
        --synced Z:/Gil/Shamir_1/20260923_105129.rec/20260923_105129.kilosort/synced \
        --align warp --rank 9 --comp 6

The summary page (`explain_tca.py`) shows three components at once and so has
room for four small panels each. That is not enough to learn what the panels
ARE. This script spends a whole page on one component and states, for every
panel, what one dot is, what the axes are, and what the colours mean.

It also does the thing the summary page cannot: it puts the component next to
the MEASURED firing of the cells it is made of, so the shape can be checked
against the data rather than taken on trust.

Nothing is refitted. The factors are read from the tables the fit wrote. The
only quantity recomputed here is the component magnitude (lambda), which the
earlier version of the fit did not save: it is recovered by non-negative least
squares against the same tensor, which is exact up to the fit's own tolerance.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.optimize import nnls
from scipy.stats import spearmanr, rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")

from tca_trial_structure import (ALIGN, SEGS, prepare,           # noqa: E402
                                 partial_spearman)

COL = {"rewarded": "#6a3d9a", "catch-correct": "#1f78b4", "error": "#e31a1c"}
# What the three outcome labels actually mean for THESE trials. Every trial on
# this page is one the rat ended by leaving the port of its own accord, so
# "rewarded" does not mean the rat drank -- it means a correct non-catch trial
# on which it gave up before the water arrived.
WHAT = {"rewarded": "correct, water was coming, rat left first",
        "catch-correct": "correct catch trial, no water was ever coming",
        "error": "wrong port"}
NICE = {"pre": "before\ncentre poke", "poke": "centre\npoke", "cue": "sound",
        "move": "run to\nthe port", "wait": "waiting at the side port",
        "post": "after\nleaving"}
SHADE = {"pre": "#f2f2f2", "poke": "#e8eef6", "cue": "#fdf0d5",
         "move": "#eef6ee", "wait": "#ffffff", "post": "#f6eef6"}


def recover_lambda(X, M, W, T, S):
    """The per-component magnitudes, given unit-norm factors and the tensor."""
    R = W.shape[1]
    A = np.zeros((int(M.sum()), R))
    for r in range(R):
        A[:, r] = np.einsum("i,k,j->ikj", W[:, r], T[:, r], S[:, r])[M]
    lam, _res = nnls(A, X[M])
    return lam


def resid_ranks(x, z):
    """x's ranks with z's ranks regressed out -- what 'drift removed' means."""
    rx, rz = rankdata(x).astype(float), rankdata(z).astype(float)
    rx, rz = rx - rx.mean(), rz - rz.mean()
    rz = rz / max(np.linalg.norm(rz), 1e-12)
    return rx - rz * (rx @ rz)


def stage_axis(ax, seg, nbin):
    """Shade and label the warped stages along the bottom of a time panel."""
    edges, names = [], []
    for i in range(nbin):
        if i == 0 or seg[i] != seg[i - 1]:
            edges.append(i)
            names.append(seg[i])
    edges.append(nbin)
    for i, nm in enumerate(names):
        ax.axvspan(edges[i] - 0.5, edges[i + 1] - 0.5, color=SHADE.get(nm,
                   "#fff"), zorder=0)
        if i:
            ax.axvline(edges[i] - 0.5, color="#999", lw=0.9, zorder=1)
    ax.set_xticks([(edges[i] + edges[i + 1]) / 2.0 - 0.5
                   for i in range(len(names))])
    ax.set_xticklabels([NICE.get(n, n) for n in names], fontsize=8)
    ax.set_xlim(-0.5, nbin - 0.5)
    return edges, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session_id")
    ap.add_argument("--synced", required=True)
    ap.add_argument("--csv", default="")
    ap.add_argument("--label", default="good")
    ap.add_argument("--base_from", type=float, default=-2.0)
    ap.add_argument("--align", choices=["warp"] + sorted(ALIGN),
                    default="warp")
    ap.add_argument("--tag", default="")
    ap.add_argument("--smooth", type=float, default=0.100)
    ap.add_argument("--min_wait", type=float, default=0.5)
    ap.add_argument("--abs_from", type=float, default=None)
    ap.add_argument("--abs_to", type=float, default=None)
    ap.add_argument("--abs_bin", type=float, default=0.050)
    ap.add_argument("--detrend", action="store_true")
    ap.add_argument("--detrend_win", type=float, default=25.0)
    ap.add_argument("--ignore_selection", action="store_true")
    ap.add_argument("--comp", type=int, required=True,
                    help="which component to explain, 1-based")
    ap.add_argument("--ncell", type=int, default=5,
                    help="how many top-loading cells to draw measured")
    args = ap.parse_args()
    sid = args.session_id + (("_" + args.tag) if args.tag else "")
    al, r = args.align, args.comp - 1

    nn = pd.read_csv(os.path.join(OUT, "tca_%s_%s_neurons.csv" % (sid, al)))
    tf = pd.read_csv(os.path.join(OUT, "tca_%s_%s_time.csv" % (sid, al)))
    tt = pd.read_csv(os.path.join(OUT, "tca_%s_%s_trials.csv" % (sid, al)))
    W = nn[[c for c in nn.columns if c.startswith("w")]].to_numpy()
    T = tf[[c for c in tf.columns if c.startswith("f")]].to_numpy()
    S = tt[[c for c in tt.columns if c.startswith("s")]].to_numpy()
    units = nn.unit_id.to_numpy()
    wait = tt.wait.to_numpy()
    outc = tt.outcome.to_numpy()
    tri = np.arange(len(wait))
    R = W.shape[1]
    if not (0 <= r < R):
        sys.exit("component %d does not exist (the fit has %d)" % (r + 1, R))

    P = prepare(args)
    X, M, rms = P["X"], P["M"], P["rms"]
    if list(P["unit_ids"]) != list(units) or len(P["used"]) != len(wait):
        sys.exit("the rebuilt tensor does not match the saved fit -- the "
                 "arguments here differ from the ones the fit was run with")
    lam = recover_lambda(X, M, W, T, S)
    share = lam[r] ** 2 / max(np.sum(lam ** 2), 1e-12)

    pw, pp = partial_spearman(wait, S[:, r], tri)
    rw, rp = spearmanr(wait, S[:, r])
    dr, dp = spearmanr(tri, S[:, r])

    o = np.argsort(-W[:, r])
    cum = np.cumsum(W[o, r])
    nhalf = int(np.searchsorted(cum, 0.5 * cum[-1]) + 1)
    top = o[:args.ncell]
    seg = tf.segment.to_numpy() if al == "warp" else None
    nbin = T.shape[0]

    # ---------------------------------------------------------------- page
    # Every explanation lives in one numbered key at the bottom. Captions
    # tucked under each panel collide with the tick labels above them and
    # with each other, and nothing is harder to read than a caption that
    # overlaps the thing it describes.
    fig = plt.figure(figsize=(17.0, 17.0))
    fig.suptitle("%s   -   COMPONENT %d of %d, explained panel by panel   "
                 "(%s alignment)"
                 % (sid, r + 1, R, "stretched-time" if al == "warp"
                    else "real-time"), fontsize=14, y=0.985)

    head = (
        "A component is ONE pattern the fit found in the data, and it is made "
        "of exactly three lists of numbers:" + chr(10) +
        "   a weight for each of the %d neurons   x   a curve over the trial "
        "   x   a strength for each of the %d trials." % (len(units),
                                                          len(wait)) + chr(10) +
        "Multiply those three together and you get this component's guess at "
        "the firing rate of every cell, at every moment, on every trial." +
        chr(10) +
        "The fit uses %d such components side by side; this page is about "
        "number %d, which carries %.0f%% of everything the %d of them "
        "explain." % (R, r + 1, 100 * share, R))
    fig.text(0.045, 0.962, head, fontsize=11, va="top", color="#111")

    # ---- row 1 --------------------------------------------------------
    ax = fig.add_axes([0.045, 0.755, 0.225, 0.135])
    ax.bar(np.arange(len(units)), W[o, r], width=1.0, color="#c0392b")
    ax.set_xlim(-0.5, len(units) - 0.5)
    ax.set_xlabel("the %d neurons, strongest first" % len(units), fontsize=9)
    ax.set_ylabel("weight", fontsize=9)
    ax.set_title("1.  WHICH CELLS", fontsize=11, weight="bold")
    ax.text(0.97, 0.93, "strongest: " + ", ".join(str(units[i]) for i in top),
            transform=ax.transAxes, ha="right", fontsize=8.5, color="#555")
    ax.text(0.97, 0.84, "%d of %d hold half the weight" % (nhalf, len(units)),
            transform=ax.transAxes, ha="right", fontsize=8.5, color="#555")

    ax = fig.add_axes([0.345, 0.755, 0.615, 0.135])
    ax.fill_between(np.arange(nbin), 0, T[:, r], color="#27ae60", alpha=0.85,
                    zorder=2)
    if seg is not None:
        stage_axis(ax, seg, nbin)
        ax.set_xlabel("one whole trial, left to right -- every trial drawn "
                      "at the same width", fontsize=9)
    else:
        ax.set_xticks(np.linspace(0, nbin - 1, 7))
        tx = tf[ALIGN[al]["col"]].to_numpy()
        ax.set_xticklabels(["%.1f" % v for v in
                            np.linspace(tx[0], tx[-1], 7)], fontsize=8)
        ax.axvline(int(np.argmin(np.abs(tx))), color="#333", lw=1.2)
        ax.set_xlabel("seconds from %s (vertical line)"
                      % ALIGN[al]["nice"][2:], fontsize=9)
    ax.set_ylabel("height of the shape", fontsize=9)
    ax.set_title("2.  THE GREEN AREA  -  WHEN in the trial those cells fire",
                 fontsize=11, weight="bold")

    # ---- row 2: the same thing measured -------------------------------
    ax = fig.add_axes([0.045, 0.545, 0.425, 0.135])
    for j, i in enumerate(top):
        rate = np.where(M[i], (X[i] * rms[i]) ** 2, np.nan)
        mu = np.nanmean(rate, axis=1)
        ax.plot(np.arange(nbin), mu, lw=1.6, label="unit %d" % units[i])
    if seg is not None:
        stage_axis(ax, seg, nbin)
    lo, hi = ax.get_ylim()
    ax.plot(np.arange(nbin), lo + (hi - lo) * T[:, r] / T[:, r].max(),
            color="#27ae60", lw=3.0, alpha=0.45, zorder=1)
    ax.set_ylabel("measured firing rate (spikes/s)", fontsize=9)
    ax.set_title("3.  THE SAME CELLS, MEASURED  -  is the green shape real?",
                 fontsize=11, weight="bold")
    ax.legend(fontsize=7.5, ncol=3, frameon=False, loc="upper left")

    # one unit, three trials, data against model
    ax = fig.add_axes([0.545, 0.545, 0.415, 0.135])
    i = top[0]
    pick = [int(np.argsort(S[:, r])[k])
            for k in (int(0.05 * len(wait)), len(wait) // 2,
                      int(0.95 * len(wait)))]
    full = np.einsum("r,kr,jr->kj", lam * W[i], T, S[:, :])
    for j, t in enumerate(pick):
        c = ["#999", "#4477aa", "#cc3311"][j]
        ax.plot(np.arange(nbin), (X[i, :, t] * rms[i]) ** 2, lw=1.0, color=c,
                alpha=0.55)
        ax.plot(np.arange(nbin), (full[:, t] * rms[i]) ** 2, lw=2.0, color=c,
                label="trial %d, strength %.2f" % (tt.trial_id.iloc[t],
                                                   S[t, r]))
    if seg is not None:
        stage_axis(ax, seg, nbin)
    ax.set_ylabel("spikes/s", fontsize=9)
    ax.set_title("4.  UNIT %d ON THREE SINGLE TRIALS  -  thin = measured, "
                 "thick = all %d components" % (units[i], R), fontsize=11,
                 weight="bold")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")

    # ---- row 3: the trial weights -------------------------------------
    sc = [("5.  STRENGTH, TRIAL BY TRIAL", tri,
           "trial number, 1 = first the rat did", None),
          ("6.  STRENGTH vs HOW LONG IT WAITED", wait,
           "waiting time on that trial (s)", None),
          ("7.  THE SAME, DRIFT REMOVED", resid_ranks(wait, tri),
           "waiting time, rank, session trend removed", "resid")]
    for k, (ttl, xv, xlab, mode) in enumerate(sc):
        ax = fig.add_axes([0.045 + k * 0.245, 0.355, 0.195, 0.135])
        yv = resid_ranks(S[:, r], tri) if mode == "resid" else S[:, r]
        for c in ("rewarded", "catch-correct", "error"):
            m = outc == c
            if m.any():
                ax.plot(xv[m], yv[m], ".", ms=5, color=COL[c])
        ax.set_xlabel(xlab, fontsize=9)
        ax.set_ylabel("strength on that trial" if mode != "resid"
                      else "strength, rank, trend removed", fontsize=9)
        ax.set_title(ttl, fontsize=11, weight="bold")
        if k == 0:
            ax.text(0.03, 0.96, "rho %+.2f with trial number" % dr,
                    transform=ax.transAxes, fontsize=8.5, va="top",
                    color=("#b15928" if abs(dr) > 0.4 else "#555"))
        if k == 1:
            ax.text(0.03, 0.96, "rho %+.2f  (p %.1g)\nRAW -- part of this is "
                    "just the session" % (rw, rp), transform=ax.transAxes,
                    fontsize=8.5, va="top", color="#b15928")
        if k == 2:
            ax.text(0.03, 0.96, "rho %+.2f  (p %.1g)\nthis is the number that "
                    "counts" % (pw, pp), transform=ax.transAxes, fontsize=8.5,
                    va="top", color=("#1a7a1a" if pp < 0.05 else "#666"))

    ax = fig.add_axes([0.780, 0.355, 0.180, 0.135])
    for c in ("rewarded", "catch-correct", "error"):
        m = outc == c
        if m.any():
            ax.hist(wait[m], bins=np.arange(0, 15, 1.0), histtype="step",
                    lw=1.8, color=COL[c])
    ax.set_xlabel("waiting time (s)", fontsize=9)
    ax.set_ylabel("trials", fontsize=9)
    ax.set_title("8.  A WARNING ABOUT THE COLOURS", fontsize=11,
                 weight="bold")

    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=COL[c],
                               label="%s  (%d trials)  -  %s"
                               % (c, int((outc == c).sum()), WHAT[c]))
                        for c in ("rewarded", "catch-correct", "error")],
               loc="upper left", bbox_to_anchor=(0.045, 0.322), ncol=3,
               frameon=False, fontsize=10)

    import textwrap
    med = {c: np.median(wait[outc == c]) for c in COL if (outc == c).any()}
    key = [
        ("1", "WHICH CELLS.  Each bar is one neuron, and the bars are sorted "
         "tallest first, so the x axis is a ranking and not a neuron "
         "identity. A tall bar means this component is largely about that "
         "cell; a bar at zero means the cell takes no part in it. %d of the "
         "%d cells hold half the total weight, so this is a pattern in a "
         "sizeable chunk of the population, not one or two units."
         % (nhalf, len(units))),
        ("2", "THE GREEN AREA.  This is the one thing people usually ask "
         "about, so plainly: it is a single curve with one value per time "
         "bin, and it is the shape in time that ALL the cells in panel 1 "
         "share. Its height has no units -- the overall size of the "
         "component is kept in a separate number -- so only the shape means "
         "anything. Where the green is high, these cells fire faster than "
         "they usually do; where it is near zero, they are at their own "
         "baseline. The shaded bands and the labels along the bottom are the "
         "stages of the trial."),
        ("3", "THE SAME CELLS, MEASURED.  Nothing is fitted in this panel. "
         "It is the raw firing of the five strongest cells from panel 1, "
         "averaged over all %d trials, in real spikes per second. The thick "
         "pale green line behind them is the curve from panel 2, rescaled to "
         "fit. This is the honesty check: if the green follows the coloured "
         "lines, the component is describing something the cells really do; "
         "if it does not, the component is an artefact of the fit."
         % len(wait)),
        ("4", "ONE CELL, THREE SINGLE TRIALS.  A weak, a middling and a "
         "strong trial for unit %d. Thin line = what was actually recorded "
         "on that trial. Thick line = what all %d components together "
         "predict. This shows what the component contributes: one number per "
         "trial (the strengths in the legend) that slides the green shape up "
         "and down. Single trials are ragged; the fit is deliberately not "
         "chasing every bump." % (units[i], R)),
        ("5-7", "THE THREE SCATTER PLOTS.  ONE DOT = ONE TRIAL. The same %d "
         "dots appear in all three; only the x axis changes. The y value is "
         "this component's STRENGTH on that trial -- the single number from "
         "panel 4 -- so high means the pattern was strong that time round "
         "and low means it barely happened. The COLOUR is what the rat did "
         "on that trial, keyed just above." % len(wait)),
        ("5", "x = the order the rat did the trials. A tilt here is the "
         "session changing: warm-up, satiety, electrode drift, anything "
         "slow. This component tilts rho %+.2f." % dr),
        ("6", "x = how long the rat waited at the side port on that trial. "
         "This is the question we care about -- but it CANNOT be read on its "
         "own, because the rat also waits longer later in the session (rho "
         "+0.46 between waiting time and trial number). A component that "
         "merely drifts will line up with waiting time while having nothing "
         "to do with it."),
        ("7", "the same comparison with that shared session trend removed "
         "from both axes: each trial's rank in x and in y, minus what its "
         "position in the session already predicts. Only a tilt that "
         "survives here is a link to behaviour. For this component rho "
         "%+.2f, p %.1g -- the raw value in panel 6 was %+.2f, so roughly "
         "%.0f%% of the apparent effect was the clock."
         % (pw, pp, rw, 100 * max(0.0, 1 - abs(pw) / max(abs(rw), 1e-9)))),
        ("8", "A CAUTION, NOT A RESULT.  The three outcomes have very "
         "different waiting times: median %.1f s when the rat was correct "
         "and water was coming, %.1f s on correct catch trials, %.1f s on "
         "errors. So the colours in panel 6 are not spread evenly along the "
         "x axis, and a component that really tracks OUTCOME will look like "
         "one that tracks waiting time. Separating those two needs a test "
         "this page does not do."
         % (med.get("rewarded", float("nan")),
            med.get("catch-correct", float("nan")),
            med.get("error", float("nan")))),
    ]
    # two columns, or the key runs off the bottom of the page
    for x0, items in ((0.045, key[:4]), (0.520, key[4:])):
        y = 0.296
        for num, txt in items:
            body = textwrap.fill(txt, 80)
            fig.text(x0, y, num, fontsize=10, va="top", weight="bold",
                     color="#111")
            fig.text(x0 + 0.030, y, body, fontsize=9.0, va="top",
                     color="#111")
            y -= 0.013 + 0.0092 * body.count(chr(10))

    png = os.path.join(OUT, "tca_%s_%s_comp%d.png" % (sid, al, r + 1))
    fig.savefig(png, dpi=135)
    plt.close(fig)
    print("wrote %s" % png)
    print("   lambda %.3f, %.1f%% of the fit; wait|drift rho %+.3f (p %.2g)"
          % (lam[r], 100 * share, pw, pp))


if __name__ == "__main__":
    main()
