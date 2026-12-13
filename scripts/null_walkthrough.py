# -*- coding: utf-8 -*-
"""The null, built step by step for one real neuron.

    python scripts/null_walkthrough.py

The null is not a rejected match and has nothing to do with any threshold.
It is a set of pairings made ON PURPOSE that are known to be wrong, so that
the correlation of the real match has something to be compared against.

Take one neuron from the later session. The matcher -- working from
waveforms only -- claims it is a particular neuron in the earlier session.
Correlate their response profiles: one number. Now deliberately pair that
same neuron with every OTHER candidate in the earlier session, cells it
certainly is not, and correlate those too: 125 numbers. Those 125 are the
null. They answer "how alike do two response profiles look when the pairing
is definitely wrong?", and the real match has to beat them.
"""
from __future__ import print_function
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MDIR = os.path.join(ROOT, "outputs", "unit_matching")
from match_response_agreement import SYNCED, profiles, corr          # noqa

A_S, B_S = "20260924_121751", "20260925_103539"
U_B, U_A = 10010, 293          # the pass example from the earlier figure


def main():
    pool = sorted(set(int(x) for x in pd.read_csv(
        os.path.join(ROOT, "outputs", "modulation_%s.csv" % A_S))
        .query("unit_modulated").unit_id))
    PB, bounds, names = profiles(B_S, [U_B])
    PA, _b, _n = profiles(A_S, pool)

    r_true = corr(PB[U_B], PA[U_A])
    others = [v for v in pool if v != U_A]
    null = np.array([corr(PB[U_B], PA[v]) for v in others])
    ok = np.isfinite(null)
    null, others = null[ok], [o for o, k in zip(others, ok) if k]
    order = np.argsort(null)
    mids = [others[order[len(order) // 2]], others[order[len(order) // 4]]]
    r_mid = [corr(PB[U_B], PA[v]) for v in mids]
    p95 = np.percentile(null, 95)

    fig = plt.figure(figsize=(15.2, 8.6))
    fig.suptitle("The null, built step by step for one real neuron",
                 fontsize=15, y=0.978)
    fig.text(0.035, 0.937,
             "The null is NOT a rejected match and has nothing to do with "
             "any threshold. It is pairings made on purpose that are known "
             "to be WRONG, so the real match has something"
             + chr(10) +
             "to be judged against. Left: the firing profile of one %s "
             "neuron, then its claimed partner, then two neurons it "
             "certainly is not. Right: doing that with all %d"
             % (B_S[:8], len(null)) + chr(10) +
             "wrong partners gives the grey histogram -- what a WRONG "
             "pairing scores. The red line is the real match. It has to "
             "beat the 95th percentile of the wrong ones.",
             fontsize=9.6, va="top", color="#111")

    rows = [("%s  unit %d" % (B_S[:8], U_B), PB[U_B], None, "#000"),
            ("its claimed partner:  %s unit %d" % (A_S[:8], U_A),
             PA[U_A], r_true, "#c0392b"),
            ("a neuron it is NOT:  unit %d" % mids[0], PA[mids[0]],
             r_mid[0], "#888"),
            ("a neuron it is NOT:  unit %d" % mids[1], PA[mids[1]],
             r_mid[1], "#888")]
    for i, (lab, prof, r, col) in enumerate(rows):
        ax = fig.add_axes([0.045, 0.70 - i * 0.165, 0.455, 0.125])
        ax.plot(prof, color=col, lw=1.1)
        for bnd in bounds[1:-1]:
            ax.axvline(bnd, color="#ddd", lw=0.8)
        ax.set_xlim(0, len(prof))
        ax.set_yticks([])
        ax.set_xticks([])
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        txt = lab if r is None else "%s        correlation = %.2f" % (lab, r)
        ax.set_title(txt, fontsize=10, color=col, loc="left",
                     weight="bold" if r is None or col == "#c0392b"
                     else "normal")
        if i == 3:
            ax.set_xlabel("firing rate in 50 ms bins around six task "
                          "events, laid end to end", fontsize=9)

    ax = fig.add_axes([0.565, 0.115, 0.405, 0.705])
    ax.hist(null, bins=np.linspace(-0.6, 1.0, 45), color="#cfcfcf",
            edgecolor="#b0b0b0")
    ax.axvline(p95, color="#555", ls="--", lw=1.6)
    ax.axvline(r_true, color="#c0392b", lw=2.6)
    for r, lab in zip(r_mid, ("", "")):
        ax.axvline(r, color="#888", lw=1.4, ls=":")
    top = ax.get_ylim()[1]
    ax.text(p95, top * 0.98, " 95th pct of the\n wrong pairings = %.2f"
            % p95, fontsize=9.5, color="#555", va="top")
    ax.text(r_true, top * 0.55, "the real\nmatch = %.2f " % r_true,
            fontsize=11, color="#c0392b", ha="right", weight="bold",
            va="top")
    ax.text(r_mid[0], top * 0.30, " the two\n greys above", fontsize=8.5,
            color="#888", va="top")
    ax.set_xlabel("correlation with the %s neuron's profile" % B_S[:8])
    ax.set_ylabel("how many wrong partners scored that well")
    ax.set_title("every wrong pairing, counted  (%d of them)" % len(null),
                 fontsize=11)
    ax.set_xlim(-0.6, 1.0)

    png = os.path.join(MDIR, "null_walkthrough.png")
    fig.savefig(png, dpi=140)
    plt.close(fig)
    print("wrote %s" % png)
    print("   real match r = %.3f, 95th pct of wrong pairings = %.3f"
          % (r_true, p95))


if __name__ == "__main__":
    main()
