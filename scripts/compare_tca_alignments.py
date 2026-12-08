# -*- coding: utf-8 -*-
"""Which TCA components survive a change of time base, and which do not.

    python scripts/compare_tca_alignments.py 20260923_105129

`tca_trial_structure.py` fits the same session twice: once with the wait
warped onto a fixed number of bins, once in absolute seconds with the bins
after leaving masked out. The two distort the waiting-time relationship in
OPPOSITE directions -- warping can invent one, masking can dilute one and can
also invent one for a component whose mass sits in late bins that short trials
never reach. Neither fit alone settles anything. This does the comparison.

HOW COMPONENTS ARE MATCHED

By their NEURON weights, and only by those. A component's identity is which
cells carry it; its time course is written on two different axes in the two
fits and cannot be compared bin by bin, and matching on the trial weights
would beg the question, since the trial weights are what is being tested.
Cosine similarity between every warp component and every abs component,
Hungarian assignment, and a match is only reported when the cosine clears
--min_cos -- an unmatched component is one the other alignment did not find.

WHAT COMES OUT

For each matched pair: the cosine between the neuron weights, the correlation
between the two trial-weight vectors (the same trials in both fits, so this is
a direct comparison), and both partial Spearman correlations with waiting time
after trial-number drift has been regressed out. The verdict column is the
point:

  agree     both partial correlations significant and the SAME sign
  flip      both significant and OPPOSITE signs -- the time base decides the
            answer, so there is no answer
  one-sided only one alignment finds it
  neither   no waiting-time relationship in either
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")

from tca_trial_structure import partial_spearman                  # noqa: E402


def load(sid, align):
    n = pd.read_csv(os.path.join(OUT, "tca_%s_%s_neurons.csv" % (sid, align)))
    t = pd.read_csv(os.path.join(OUT, "tca_%s_%s_trials.csv" % (sid, align)))
    W = n[[c for c in n.columns if c.startswith("w")]].to_numpy()
    S = t[[c for c in t.columns if c.startswith("s")]].to_numpy()
    return n.unit_id.to_numpy(), W, t, S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session_id")
    ap.add_argument("--min_cos", type=float, default=0.5)
    ap.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args()
    sid = args.session_id

    uw, Ww, tw, Sw = load(sid, "warp")
    ua, Wa, ta, Sa = load(sid, "abs")
    if not np.array_equal(uw, ua):
        sys.exit("the two fits used different units -- refit both")
    if not np.array_equal(tw.trial_id.to_numpy(), ta.trial_id.to_numpy()):
        sys.exit("the two fits used different trials -- refit both")
    wait = tw.wait.to_numpy()
    tri = np.arange(len(wait))
    print("%s: warp rank %d, abs rank %d, %d units, %d trials"
          % (sid, Ww.shape[1], Wa.shape[1], len(uw), len(wait)))

    nw = Ww / np.maximum(np.linalg.norm(Ww, axis=0), 1e-12)
    na = Wa / np.maximum(np.linalg.norm(Wa, axis=0), 1e-12)
    C = nw.T @ na
    ri, ci = linear_sum_assignment(-C)

    rows = []
    for i, j in zip(ri, ci):
        cos = float(C[i, j])
        pw, ppw = partial_spearman(wait, Sw[:, i], tri)
        pa, ppa = partial_spearman(wait, Sa[:, j], tri)
        sw = ppw < args.alpha
        sa = ppa < args.alpha
        if cos < args.min_cos:
            verdict = "unmatched"
        elif sw and sa:
            verdict = "agree" if pw * pa > 0 else "FLIP"
        elif sw or sa:
            verdict = "one-sided"
        else:
            verdict = "neither"
        rows.append(dict(warp=i + 1, abs=j + 1, cos_neurons=cos,
                         r_trial_weights=float(np.corrcoef(Sw[:, i],
                                                           Sa[:, j])[0, 1]),
                         warp_wait=pw, warp_p=ppw, abs_wait=pa, abs_p=ppa,
                         verdict=verdict))
    tab = pd.DataFrame(rows).sort_values("cos_neurons", ascending=False)
    pd.set_option("display.width", 200)
    print(tab.to_string(index=False,
                        float_format=lambda v: "%+.3f" % v))
    out = os.path.join(OUT, "tca_%s_alignment_comparison.csv" % sid)
    tab.to_csv(out, index=False)

    # ---- figure
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.4))
    im = ax[0].imshow(C, cmap="magma", vmin=0, vmax=1, aspect="auto")
    ax[0].plot(ci, ri, "o", mfc="none", mec="#39ff14", ms=11, mew=1.6)
    ax[0].set_xlabel("absolute-time component")
    ax[0].set_ylabel("warped component")
    ax[0].set_xticks(range(Wa.shape[1]))
    ax[0].set_xticklabels(range(1, Wa.shape[1] + 1), fontsize=7)
    ax[0].set_yticks(range(Ww.shape[1]))
    ax[0].set_yticklabels(range(1, Ww.shape[1] + 1), fontsize=7)
    ax[0].set_title("cosine between neuron weights\n"
                    "(circles = the matching the comparison uses)", fontsize=9)
    fig.colorbar(im, ax=ax[0], fraction=0.046)

    col = {"agree": "#33a02c", "FLIP": "#e31a1c", "one-sided": "#ff7f00",
           "neither": "#999999", "unmatched": "#dddddd"}
    lim = 0.55
    ax[1].axhline(0, color="#ccc", lw=0.8)
    ax[1].axvline(0, color="#ccc", lw=0.8)
    ax[1].plot([-lim, lim], [-lim, lim], color="#ddd", lw=0.8, zorder=0)
    seen = set()
    for _k, r in tab.iterrows():
        lab = r.verdict if r.verdict not in seen else None
        seen.add(r.verdict)
        ax[1].plot(r.warp_wait, r.abs_wait, "o", color=col[r.verdict],
                   ms=9, label=lab)
        ax[1].annotate("w%d/a%d" % (r["warp"], r["abs"]),
                       (r.warp_wait, r.abs_wait), fontsize=6.5,
                       xytext=(5, 4), textcoords="offset points")
    ax[1].set_xlim(-lim, lim); ax[1].set_ylim(-lim, lim)
    ax[1].set_xlabel("warped: partial rho with waiting time")
    ax[1].set_ylabel("absolute: partial rho with waiting time")
    ax[1].set_title("a claim needs a point off the axes and off the\n"
                    "anti-diagonal: same sign in both time bases", fontsize=9)
    ax[1].legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle("%s   does the waiting-time relationship survive a change "
                 "of time base?   (drift regressed out of every rho)"
                 % sid, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    png = os.path.join(OUT, "tca_%s_alignment_comparison.png" % sid)
    fig.savefig(png, dpi=150)
    plt.close(fig)
    print("wrote %s\nwrote %s" % (png, out))


if __name__ == "__main__":
    main()
