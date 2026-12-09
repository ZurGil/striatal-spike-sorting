# -*- coding: utf-8 -*-
"""What "beats its own null" means, drawn for two real neurons.

    python scripts/explain_the_null.py

A matcher says unit X of Monday is unit Y of Tuesday. To test that without
telling the matcher anything about responses, each unit gets a RESPONSE
PROFILE -- its firing rate in 50 ms bins around six task events, laid end to
end in one long vector -- and the pair's two profiles are correlated.

A raw correlation on its own is uninterpretable, because every neuron in a
task shares the task's structure: fire at the poke, go quiet in the wait.
Two unrelated cells can look alike for that reason alone. So each match is
scored against ITS OWN null: Y's profile is correlated against every other
candidate in Monday's session -- cells that are certainly not Y. That
distribution is what a stranger looks like FOR THIS PARTICULAR NEURON, and
the match has to beat the 95th percentile of it to count.

The null is per-unit on purpose. A neuron with a bland profile that just
follows the task correlates decently with everybody, so its null sits high
and its bar is high. A neuron with a distinctive profile has a low null and
an easy bar. A single shared threshold would pass the first kind for free.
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
from match_response_agreement import SYNCED, curated, profiles, corr   # noqa

A_S, B_S = "20260924_121751", "20260925_103539"


def main():
    mt = pd.read_csv(os.path.join(
        MDIR, "responsive_set_%s__%s.csv" % (A_S, B_S)))
    R = pd.read_csv(os.path.join(
        MDIR, "%s__%s_response_agreement_respset.csv" % (A_S, B_S)))
    _ua, _mpa, _ga = curated(SYNCED % (A_S, A_S))
    pool = sorted(set(int(x) for x in
                      pd.read_csv(os.path.join(ROOT, "outputs",
                                               "modulation_%s.csv" % A_S))
                      .query("unit_modulated").unit_id))
    # one clear pass and one clear fail
    win = R[R.beats_p95].sort_values("r", ascending=False).iloc[0]
    los = R[~R.beats_p95].sort_values("r").iloc[len(R[~R.beats_p95]) // 2]

    test = [int(win.unit_b), int(los.unit_b)]
    PB, _b, _n = profiles(B_S, test)
    PA, _b2, _n2 = profiles(A_S, pool)

    fig = plt.figure(figsize=(14.6, 6.8))
    fig.suptitle("What \"beats its own null\" means", fontsize=15, y=0.975)
    fig.text(0.045, 0.925,
             "Each grey bar counts STRANGERS: how often the %s neuron's "
             "response profile correlates that well with some OTHER "
             "candidate neuron in %s -- cells it certainly is not."
             % (B_S[:8], A_S[:8]) + chr(10) +
             "The red line is where its MATCHED partner falls. The dashed "
             "line is the 95th percentile of the strangers: the bar this "
             "particular neuron has to clear. A profile is the firing" +
             chr(10) +
             "rate in 50 ms bins around six task events, laid end to end. "
             "The matcher never saw any of this -- it works from waveforms "
             "alone -- so this is an independent check.",
             fontsize=9.6, va="top", color="#111")

    for k, (row, title) in enumerate([
            (win, "1.  a match that PASSES"),
            (los, "2.  a match that FAILS")]):
        u, pa = int(row.unit_b), int(row.unit_a)
        null = np.array([corr(PB[u], PA[v]) for v in pool if v != pa])
        null = null[np.isfinite(null)]
        r = corr(PB[u], PA[pa])
        p95 = np.percentile(null, 95)

        ax = fig.add_axes([0.055 + k * 0.510, 0.125, 0.40, 0.645])
        ax.hist(null, bins=np.linspace(-0.6, 1.0, 45), color="#cfcfcf",
                edgecolor="#b0b0b0")
        ax.axvline(p95, color="#555", ls="--", lw=1.6)
        ax.axvline(r, color="#c0392b", lw=2.6)
        top = ax.get_ylim()[1]
        ax.text(p95, top * 0.97, " 95th pct of\n strangers = %.2f" % p95,
                fontsize=9, color="#555", va="top")
        ax.text(r, top * 0.60, "match\n= %.2f " % r, fontsize=10.5,
                color="#c0392b", ha="right" if r > p95 else "left",
                weight="bold", va="top")
        ax.set_xlabel("correlation between the two response profiles")
        ax.set_ylabel("number of stranger neurons")
        ax.set_title("%s   (%s unit %d  ->  %s unit %d,  %d strangers)"
                     % (title, B_S[:8], u, A_S[:8], pa, len(null)),
                     fontsize=10.5)
        ax.set_xlim(-0.6, 1.0)

    png = os.path.join(MDIR, "what_the_null_is.png")
    fig.savefig(png, dpi=140)
    plt.close(fig)
    print("wrote %s" % png)
    print("   pass example: r %.3f vs p95 %.3f" % (win.r, win.null_p95))
    print("   fail example: r %.3f vs p95 %.3f" % (los.r, los.null_p95))


if __name__ == "__main__":
    main()
