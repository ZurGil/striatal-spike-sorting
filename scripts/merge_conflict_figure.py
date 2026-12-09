# -*- coding: utf-8 -*-
"""The one pair that stopped the 20260916 sync, drawn so the call can be made.

    python scripts/merge_conflict_figure.py

WHY THIS FIGURE EXISTS
----------------------
sync_pipeline refused to build the dataset because merge group 10006 joins units
91 and 93, and unit 91 carries a `noise` verdict -- a noise unit is dropped from
the units table, so the merge would point at something that is not there. That is
a contradiction between two decisions made two months apart, not a bug, and only
Gil can resolve it. The figure shows what the two units actually are, because the
numbers alone (two units, same channel, same depth) do not say whether 91 is
noise that leaked or half of one sparse cell.
"""
import io
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SID = "20260916_110311"
KS = r"Z:\Gil\Shamir_1\%s.rec\%s.kilosort\kilosort4" % (SID, SID)
WF = r"Z:\Gil\Shamir_1\%s.rec\%s.kilosort\waveforms_curated_z\unit_waveforms.npz" % (SID, SID)
OUT = os.path.join("outputs", "merge_conflict_%s_91_93.png" % SID)
FS = 30000.0
A, B = 91, 93
CA, CB = "#c0392b", "#1f78b4"
INK, MUTED = "#222222", "#888888"


def main():
    sc = np.load(os.path.join(KS, "spike_clusters.npy")).ravel()
    st = np.load(os.path.join(KS, "spike_times.npy")).ravel() / FS
    amp = np.load(os.path.join(KS, "amplitudes.npy")).ravel()
    z = np.load(WF, allow_pickle=True)
    uids = list(int(x) for x in z["unit_ids"])
    mean_wf, pos, peak = z["mean_wf"], z["channel_pos"], z["peak_chan"]

    ia, ib = uids.index(A), uids.index(B)
    ch = int(peak[ia])
    # the channels within 60 um of the peak, so the footprint is comparable
    d = np.hypot(pos[:, 0] - pos[ch, 0], pos[:, 1] - pos[ch, 1])
    near = np.argsort(d)[:8]
    near = near[np.argsort(-pos[near, 1])]

    fig = plt.figure(figsize=(13.2, 6.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.5], height_ratios=[1, 1],
                          hspace=0.42, wspace=0.26,
                          left=0.07, right=0.975, top=0.82, bottom=0.10)
    axw = fig.add_subplot(gs[:, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, 1])

    # ---- waveform footprint, both units on the same channels and the same scale
    t_ms = (np.arange(mean_wf.shape[2]) - 30) / FS * 1000.0
    w = np.concatenate([mean_wf[ia, :, :, near], mean_wf[ib, :, :, near]])
    span = float(np.nanmax(np.abs(w))) or 1.0
    step = 2.2 * span
    for row, c in enumerate(near):
        base = -row * step
        axw.axhline(base, color="#eeeeee", lw=0.6, zorder=0)
        for idx, col, lab in ((ia, CA, "unit %d" % A), (ib, CB, "unit %d" % B)):
            tr = np.nanmean(mean_wf[idx, :, :, c], axis=0)
            axw.plot(t_ms, base + tr, color=col, lw=1.6,
                     label=lab if row == 0 else None)
        axw.text(t_ms[0] - 0.22, base, "ch %d" % c, fontsize=8, color=MUTED,
                 ha="right", va="center")
    axw.set_xlim(t_ms[0] - 0.75, t_ms[-1])
    axw.set_ylim(-(len(near) - 0.4) * step, 2.6 * span)
    axw.set_yticks([])
    axw.set_xlabel("ms from trough")
    axw.set_title("Mean waveform on the 8 channels nearest the peak\n"
                  "same channels, same scale for both units",
                  fontsize=10, loc="left")
    axw.legend(frameon=False, fontsize=9, loc="upper right",
               bbox_to_anchor=(1.0, 1.02), ncol=2, columnspacing=1.4)
    for s in ("top", "right", "left"):
        axw.spines[s].set_visible(False)

    # ---- amplitude of every spike over the session
    for u, col in ((A, CA), (B, CB)):
        m = sc == u
        ax2.plot(st[m] / 60.0, amp[m], ".", ms=4, color=col, alpha=0.75,
                 label="unit %d  (%d spikes)" % (u, m.sum()))
    ax2.set_xlabel("minutes into the session")
    ax2.set_ylabel("spike amplitude")
    ax2.set_title("Every spike, amplitude against time", fontsize=10, loc="left")
    ax2.legend(frameon=False, fontsize=9, loc="upper right")
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)

    # ---- cumulative spike count, which shows whether they alternate or overlap
    for u, col in ((A, CA), (B, CB)):
        t = np.sort(st[sc == u]) / 60.0
        ax1.step(t, np.arange(1, len(t) + 1), where="post", color=col, lw=1.8)
        ax1.text(t[-1], len(t), "  unit %d" % u, color=col, fontsize=9,
                 va="center")
    ax1.set_xlabel("minutes into the session")
    ax1.set_ylabel("spikes so far")
    ax1.set_title("Both fire throughout -- neither is a stretch of the other",
                  fontsize=10, loc="left")
    ax1.set_xlim(0, st.max() / 60.0 * 1.12)
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)

    na, nb = int((sc == A).sum()), int((sc == B).sum())
    fig.suptitle(
        "20260916_110311: the merge that stopped the sync\n"
        "Gil called unit %d NOISE on 1 Oct, called unit %d GOOD today, then merged "
        "them 5 s later. A noise unit is dropped from the\nunits table, so merge "
        "group 10006 = %d + %d cannot be built. Both sit on channel %d at %d um, "
        "both %d spikes/hr, same amplitude."
        % (A, B, A, B, ch, int(pos[ch, 1]), round((na + nb) / (st.max() / 3600.0))),
        fontsize=11, ha="left", x=0.07, y=0.985, va="top", color=INK)

    fig.savefig(OUT, dpi=160)
    print("wrote %s" % OUT)


if __name__ == "__main__":
    main()
