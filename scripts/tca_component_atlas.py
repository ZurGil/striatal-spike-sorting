# -*- coding: utf-8 -*-
"""Where every component sits in the trial -- the whole fit on one page.

    python scripts/tca_component_atlas.py 20260923_105129 --align warp

The summary page shows three components and the per-component page shows one.
Neither answers the obvious question: the single-cell rasters clearly contain
a response before the centre poke, one at the sound, one through the wait and
one after the rat leaves -- so WHERE did those go in the decomposition?

This page answers it directly. Every component's time course, drawn at the
same scale, labelled with the stage of the trial it actually lives in. It
reads from the saved tables only; nothing is refitted and nothing is new.
"""
import argparse
import os
import sys
import textwrap

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")

from tca_trial_structure import ALIGN, partial_spearman          # noqa: E402

# what the reader has to be told about each real-time window, since every one
# of them is blind to part of the trial and a missing response in a window
# that never contained it is not a result
NOTE = {
    "abs": "THIS WINDOW: it begins 0.5 s before the side port, so the centre "
           "poke, the sound and the run happened earlier and are not in this "
           "fit at all.",
    "approach": "THIS WINDOW: it ends at the side poke, so nothing from the "
                "wait, and nothing from after the rat leaves, is in this fit "
                "at all.",
    "leave": "THIS WINDOW: aligned to LEAVING, with the bins before each "
             "trial's own side poke masked. A population counting down to "
             "the decision is sharp here and smeared when the same spikes "
             "are aligned to arrival instead; one clocked from arrival is "
             "the other way round.",
}

ORDER = ["pre", "poke", "cue", "move", "wait", "post"]
NICE = {"pre": "before\ncentre poke", "poke": "centre\npoke", "cue": "sound",
        "move": "run to\nport", "wait": "waiting at the side port",
        "post": "after\nleaving"}
SAYS = {"pre": "fires BEFORE the centre poke",
        "poke": "fires at the centre poke",
        "cue": "fires during the SOUND",
        "move": "fires while RUNNING to the port",
        "wait": "fires through the WAIT",
        "post": "fires AFTER the rat leaves"}
SHADE = {"pre": "#f2f2f2", "poke": "#e8eef6", "cue": "#fdf0d5",
         "move": "#eef6ee", "wait": "#ffffff", "post": "#f6eef6"}


def name_it(dens):
    """A plain-language label from where the curve's height actually is."""
    hi = max(dens.values())
    lo = min(dens.values())
    if lo > 0.60 * hi:
        return ("roughly FLAT across the whole trial", "flat")
    peak = max(dens, key=dens.get)
    other = sorted((v, k) for k, v in dens.items() if k != peak)[-1]
    lab = SAYS[peak]
    if other[0] > 0.75 * hi:
        lab += " (and %s)" % NICE[other[1]].replace(chr(10), " ")
    return lab, peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session_id")
    ap.add_argument("--align", choices=["warp"] + sorted(ALIGN),
                    default="warp")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    sid = args.session_id + (("_" + args.tag) if args.tag else "")
    al = args.align

    tf = pd.read_csv(os.path.join(OUT, "tca_%s_%s_time.csv" % (sid, al)))
    tt = pd.read_csv(os.path.join(OUT, "tca_%s_%s_trials.csv" % (sid, al)))
    nn = pd.read_csv(os.path.join(OUT, "tca_%s_%s_neurons.csv" % (sid, al)))
    T = tf[[c for c in tf.columns if c.startswith("f")]].to_numpy()
    S = tt[[c for c in tt.columns if c.startswith("s")]].to_numpy()
    W = nn[[c for c in nn.columns if c.startswith("w")]].to_numpy()
    wait = tt.wait.to_numpy()
    tri = np.arange(len(wait))
    R = T.shape[1]
    nbin = T.shape[0]
    seg = tf.segment.to_numpy() if al == "warp" else None

    edges, names = [], []
    if seg is not None:
        for i in range(nbin):
            if i == 0 or seg[i] != seg[i - 1]:
                edges.append(i)
                names.append(seg[i])
        edges.append(nbin)

    rows, ncol = int(np.ceil(R / 3.0)), 3
    fig = plt.figure(figsize=(16.5, 3.1 + 2.5 * rows))
    fig.suptitle("%s  -  ALL %d COMPONENTS: where each one lives in the trial"
                 "  (%s alignment)"
                 % (sid, R, "stretched-time" if al == "warp" else
                    "real time, aligned to the %s"
                    % ALIGN[al]["anchor"].replace("_", " ")),
                 fontsize=14, y=0.985)

    head = (
        "Every curve below is one component's shape in time, all drawn on the "
        "same axis. This is the page that answers 'did the decomposition "
        "find the responses" + chr(10) +
        "I can see in single cells?'. Read the titles: the event-locked "
        "responses are there and they are SEPARATE components -- the fit did "
        "not smear them together." + chr(10) +
        "The two numbers under each title are the only behavioural summary: "
        "how much that component slides with the session clock, and how much "
        "is left against" + chr(10) +
        "waiting time once the clock is removed. A component can be a "
        "perfectly real response and still have nothing to do with how long "
        "the rat waited.")
    if al != "warp":
        head += chr(10) + textwrap.fill(NOTE[al], 146)
    fig.text(0.04, 0.962, head, fontsize=10.5, va="top", color="#111")

    # the header is a fixed number of LINES, so its height in figure
    # fractions grows as the page gets shorter -- a 4-row page and a
    # 2-row page cannot share a hard-coded top edge
    top = (1.0 - (head.count(chr(10)) + 2.6) * (10.5 * 1.35 / 72.0)
           / fig.get_figheight())
    ph = (top - 0.05) / rows
    for r in range(R):
        i, j = divmod(r, ncol)
        ax = fig.add_axes([0.055 + j * 0.315, top - (i + 1) * ph + 0.055,
                           0.265, ph - 0.105])
        ax.fill_between(np.arange(nbin), 0, T[:, r], color="#27ae60",
                        alpha=0.85, zorder=2)
        if seg is not None:
            dens = {k: T[seg == k, r].mean() for k in ORDER}
            lab, _peak = name_it(dens)
            for q, nm in enumerate(names):
                ax.axvspan(edges[q] - 0.5, edges[q + 1] - 0.5,
                           color=SHADE.get(nm, "#fff"), zorder=0)
                if q:
                    ax.axvline(edges[q] - 0.5, color="#aaa", lw=0.8, zorder=1)
            ax.set_xticks([(edges[q] + edges[q + 1]) / 2.0 - 0.5
                           for q in range(len(names))])
            ax.set_xticklabels([NICE[n] for n in names], fontsize=6.5)
            ax.set_xlim(-0.5, nbin - 0.5)
        else:
            tx = tf[ALIGN[al]["col"]].to_numpy()
            lab = "peaks %.1f %s" % (tx[int(np.argmax(T[:, r]))],
                                     ALIGN[al]["nice"])
            ax.set_xticks(np.linspace(0, nbin - 1, 5))
            ax.set_xticklabels(["%.0f" % v for v in
                                np.linspace(tx[0], tx[-1], 5)], fontsize=7)
            ax.axvline(int(np.argmin(np.abs(tx))), color="#333", lw=1.0)
            ax.set_xlim(-0.5, nbin - 0.5)
            ax.set_xlabel("seconds %s (vertical line at 0)"
                          % ALIGN[al]["nice"][2:], fontsize=8)
        ax.set_ylim(0, T.max() * 1.05)
        ax.set_yticks([])
        pw, pp = partial_spearman(wait, S[:, r], tri)
        dr, _dp = spearmanr(tri, S[:, r])
        cum = np.cumsum(np.sort(W[:, r])[::-1])
        nhalf = int(np.searchsorted(cum, 0.5 * cum[-1]) + 1)
        ax.set_title("component %d  -  %s" % (r + 1, lab), fontsize=10,
                     weight="bold", pad=19)
        ax.text(0.5, 1.012, "clock rho %+.2f    waiting time rho %+.2f%s"
                "    %d cells hold half"
                % (dr, pw, " (p %.0e)" % pp if pp < 0.05 else " (n.s.)",
                   nhalf), transform=ax.transAxes, ha="center", fontsize=8.2,
                color=("#1a7a1a" if pp < 0.05 else "#777"))

    png = os.path.join(OUT, "tca_%s_%s_atlas.png" % (sid, al))
    fig.savefig(png, dpi=135)
    plt.close(fig)
    print("wrote %s" % png)


if __name__ == "__main__":
    main()
