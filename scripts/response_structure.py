# -*- coding: utf-8 -*-
"""What are the main response patterns in the responsive population?

    python scripts/response_structure.py 20260923_105129 \
        --synced Z:\\Gil\\Shamir_1\\20260923_105129.rec\\20260923_105129.kilosort\\synced

Takes the units `screen_task_modulation.py` called responsive, builds one
response profile per unit -- the trial-averaged rate around all six events,
concatenated -- and asks what structure is in it.

THE ORDER MATTERS, AND CLUSTERING COMES LAST

1. LOOK. A sorted heatmap of the profiles. Most of the structure a population
   has is visible here, and it says whether there are groups at all before
   anything imposes them.
2. PCA on the time courses, not on the 13 test windows. The windows are a
   coarse summary; when a response starts and how long it lasts is most of
   what distinguishes two neurons that both "respond at the side poke".
3. CLUSTER ONLY IF IT SURVIVES A TEST. k-means returns k groups from a
   perfect continuum and never complains, so the clustering here is scored by
   SPLIT-HALF STABILITY: cluster the odd trials, cluster the even trials, and
   measure how much the two agree (adjusted Rand). Real types reproduce;
   a continuum cut arbitrarily does not. The null is the same statistic on
   profiles whose structure has been destroyed by shuffling each unit's
   bins, which is what "no reproducible grouping" actually looks like.

NORMALISATION

Each profile is expressed in standard deviations of that unit's own baseline
(the stretch before the centre poke). That keeps the SIGN -- a suppression
stays a suppression -- and stops a 600 sp/s cell from being the first
principal component on its own. Units whose baseline is too quiet to give a
usable SD fall back to their own peak.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")

from screen_task_modulation import build, load_selection          # noqa: E402
from plot_wait_rasters import read_spikes                         # noqa: E402

EVENTS = [("centre_poke", "centre poke"), ("cue_start", "cue start"),
          ("cue_end", "cue end"), ("side_poke", "side poke"),
          ("reward", "reward"), ("leaving", "leaving")]
LO, HI = -0.5, 0.5
BIN = 0.010
SIGMA = 0.030
# the baseline stretch, relative to the centre poke
BASE_LO, BASE_HI = -0.5, -0.2


def profile(idx, st, tid, anchors, keep_rows, event, subset=None):
    """Trial-averaged rate around one event, in BIN-wide bins, smoothed."""
    anc = np.array([anchors[event].get(t, np.nan) for t in tid])
    have = np.isfinite(anc) & keep_rows
    if subset is not None:
        have = have & subset
    n = int(have.sum())
    if n == 0:
        return None, 0
    ok = have[idx]
    r = st[ok] - anc[idx[ok]]
    pad = 4.0 * SIGMA
    edges = np.arange(LO - pad, HI + pad + BIN, BIN)
    centres = edges[:-1] + BIN / 2.0
    h, _ = np.histogram(r, bins=edges)
    rate = h / float(n) / BIN
    rate = gaussian_filter1d(rate, sigma=SIGMA / BIN, mode="nearest")
    inside = (centres >= LO) & (centres < HI)
    return rate[inside], n


def cluster_two_halves(A, B, k, seed):
    """k-means on each half independently, scored by how much they agree."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    la = KMeans(k, n_init=10, random_state=seed).fit_predict(A)
    lb = KMeans(k, n_init=10, random_state=seed + 1).fit_predict(B)
    return adjusted_rand_score(la, lb)


def stability(A, B, k, rng, n_rep=15):
    """Split-half agreement, and what a CONTINUUM with the same shape gives.

    A and B are the same units measured on odd and on even trials, so the
    two differ only by noise. Clustering each and comparing the labels asks
    the only question worth asking: do the groups reproduce?

    Agreement on its own is not enough, because a perfect continuum also
    reproduces -- cut a cigar-shaped cloud down the middle twice and you get
    the same two halves both times. The null therefore keeps the covariance
    of the real data and the real noise, and removes only the clustering:
    surrogate units are drawn from one Gaussian matched to the data's own
    covariance, then split into two noisy halves exactly as the real data
    was. Real structure beats that null; a continuum does not.
    """
    real = [cluster_two_halves(A, B, k, int(rng.randint(1e6)))
            for _ in range(n_rep)]
    M = 0.5 * (A + B)
    D = 0.5 * (A - B)
    cov = np.cov(M - M.mean(axis=0), rowvar=False)
    cov = np.atleast_2d(cov)
    L = np.linalg.cholesky(cov + 1e-9 * np.eye(len(cov)))
    null = []
    for _ in range(n_rep):
        S = (rng.randn(len(M), len(cov)) @ L.T) + M.mean(axis=0)
        e1 = D[rng.permutation(len(D))] * rng.choice([-1.0, 1.0], (len(D), 1))
        e2 = D[rng.permutation(len(D))] * rng.choice([-1.0, 1.0], (len(D), 1))
        null.append(cluster_two_halves(S + e1, S + e2, k,
                                       int(rng.randint(1e6))))
    return (float(np.mean(real)), float(np.std(real)),
            float(np.mean(null)), float(np.std(null)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session_id")
    ap.add_argument("--synced", required=True)
    ap.add_argument("--csv", default="")
    ap.add_argument("--label", default="good")
    ap.add_argument("--base_from", type=float, default=-2.0)
    ap.add_argument("--kmax", type=int, default=8)
    ap.add_argument("--n_pc", type=int, default=4)
    ap.add_argument("--min_group", type=int, default=5)
    ap.add_argument("--ignore_selection", action="store_true")
    args = ap.parse_args()

    sid, sdir = args.session_id, args.synced
    csv = args.csv or os.path.join(OUT, "modulation_%s.csv" % sid)
    d = pd.read_csv(csv)
    resp = sorted(int(u) for u in d[d.unit_modulated].unit_id.unique())
    print("%s: %d responsive units from %s" % (sid, len(resp), os.path.basename(csv)))

    trials, units, tt, tid, anchors, base, cls, trial_epoch = build(sdir, args)
    good = units[units.quality_label.astype(str) == args.label]
    unit_ids = [int(u) for u in good.unit_id.values]
    keep, _restricted = load_selection(sdir, tid, unit_ids, args.ignore_selection)
    kcol = {u: keep[:, j] for j, u in enumerate(unit_ids)}

    sp, _tot = read_spikes(os.path.join(sdir, "spikes.parquet"), resp, tid)

    nb = int(round((HI - LO) / BIN))
    odd = np.zeros(len(tid), dtype=bool)
    odd[0::2] = True                       # alternate trials, in the rat's order
    P, PA, PB, kept = [], [], [], []
    for u in resp:
        idx, st = sp[u]
        rows = kcol.get(u, np.ones(len(tid), dtype=bool))
        got = []
        for sub in (None, odd, ~odd):
            prof = []
            for e, _lab in EVENTS:
                q, _n = profile(idx, st, tid, anchors, rows, e, subset=sub)
                prof.append(np.full(nb, np.nan) if q is None else q)
            got.append(np.concatenate(prof))
        if not all(np.isfinite(g).all() for g in got):
            print("   unit %d has an event with no trials -- skipped" % u)
            continue
        P.append(got[0]); PA.append(got[1]); PB.append(got[2])
        kept.append(u)
    P, PA, PB = np.vstack(P), np.vstack(PA), np.vstack(PB)
    print("   profile matrix: %d units x %d bins (%d events x %d)"
          % (P.shape[0], P.shape[1], len(EVENTS), nb))

    # ---- normalise against each unit's own pre-poke baseline
    bl = (np.arange(nb) * BIN + LO + BIN / 2.0)
    bmask = (bl >= BASE_LO) & (bl < BASE_HI)
    bseg = P[:, :nb][:, bmask]
    mu = bseg.mean(axis=1)
    # PEAK normalisation, not a z-score. The temporal SD of a curve averaged
    # over 650 trials and smoothed at 30 ms is not a noise estimate -- it is
    # tiny, and dividing by it produced deviations of 300 "SD" and let four
    # units own the whole PCA. Dividing by each unit's own largest deviation
    # puts every profile in [-1, 1], which is what "each neuron contributes
    # the same amount" means for a question about SHAPE.
    den = np.maximum(np.abs(P - mu[:, None]).max(axis=1), 1e-9)
    # the SAME mu and den for all three, so the halves stay comparable
    Z = (P - mu[:, None]) / den[:, None]
    ZA = (PA - mu[:, None]) / den[:, None]
    ZB = (PB - mu[:, None]) / den[:, None]

    # ---- 1. LOOK
    peak = np.argmax(np.abs(Z), axis=1)
    sgn = np.sign(Z[np.arange(len(Z)), peak])
    order = np.lexsort((peak, -sgn))

    # ---- 2. PCA
    C = Z - Z.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(C, full_matrices=False)
    var = S ** 2 / np.sum(S ** 2)
    scores = U * S
    print("   variance explained: " +
          ", ".join("PC%d %.1f%%" % (i + 1, 100 * var[i]) for i in range(6)))
    print("   first %d components together: %.1f%%"
          % (args.n_pc, 100 * var[:args.n_pc].sum()))

    # ---- 3. CLUSTER, AND TEST IT
    rng = np.random.RandomState(0)
    Zs = scores[:, :args.n_pc]
    # cluster in the space the PCA found, using odd and even trials as the
    # two independent measurements of the same units
    W = Vt[:args.n_pc].T
    SA = (ZA - Z.mean(axis=0)) @ W
    SB = (ZB - Z.mean(axis=0)) @ W
    rows, nullk = [], []
    for k in range(2, args.kmax + 1):
        m, s, nm, ns = stability(SA, SB, k, rng)
        rows.append((k, m, s))
        nullk.append((k, nm, ns))
        print("   k = %d: split-half agreement %.3f +- %.3f   "
              "same for a matched continuum %.3f +- %.3f" % (k, m, s, nm, ns))
    gap = [(k, m - nm) for (k, m, _s), (_k2, nm, _ns) in zip(rows, nullk)]
    print("   real minus continuum: " +
          ", ".join("k=%d %+.3f" % (k, g) for k, g in gap))

    # the largest margin over the continuum, among k whose groups are real
    # groups: a k that wins by inventing singletons has not found types
    from sklearn.cluster import KMeans
    cand = []
    for (k, m, _s), (_k, nm, _ns) in zip(rows, nullk):
        l = KMeans(k, n_init=50, random_state=0).fit_predict(Z)
        smallest = min(int((l == c).sum()) for c in range(k))
        if smallest >= args.min_group:
            cand.append((m - nm, k, l))
        print("   k = %d: smallest group %d units%s"
              % (k, smallest, "" if smallest >= args.min_group else "  (too small)"))
    if cand:
        gapbest, kbest, lab = max(cand, key=lambda r: r[0])
        print("   chosen k = %d, margin over the continuum %+.3f"
              % (kbest, gapbest))
    else:
        kbest = 2
        lab = KMeans(2, n_init=50, random_state=0).fit_predict(Z)
        print("   no k gives groups of at least %d units -- showing k = 2"
              % args.min_group)

    # ------------------------------------------------------------------ draw
    fig = plt.figure(figsize=(15.5, 12.5))
    gs = GridSpec(3, 4, figure=fig, height_ratios=[2.5, 1.15, 1.15],
                  hspace=0.55, wspace=0.32)

    # LEFT: sorted by its own peak. RIGHT: the honest version -- the order
    # comes from the ODD trials and the picture is the EVEN trials, so a
    # diagonal that is only the sort cannot survive it.
    pkA = np.argmax(np.abs(ZA), axis=1)
    sgA = np.sign(ZA[np.arange(len(ZA)), pkA])
    orderA = np.lexsort((pkA, -sgA))
    v = np.nanpercentile(np.abs(Z), 99)
    for col, (M, od, ttl) in enumerate((
            (Z, order, "sorted by its own peak"),
            (ZB, orderA, "sorted on ODD trials, showing EVEN trials"))):
        ax = fig.add_subplot(gs[0, 2 * col:2 * col + 2])
        im = ax.imshow(M[od], aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v,
                       interpolation="nearest",
                       extent=[0, M.shape[1], len(M), 0])
        for i in range(1, len(EVENTS)):
            ax.axvline(i * nb, color="k", lw=1.2)
        for i in range(len(EVENTS)):
            ax.axvline(i * nb + nb / 2.0, color="#777777", lw=0.7, ls=":")
            ax.text(i * nb + nb / 2.0, -1.0, EVENTS[i][1], ha="center",
                    fontsize=8.5, va="bottom", rotation=20)
        ax.set_xticks([])
        if col == 0:
            ax.set_ylabel("responsive unit")
        ax.set_xlabel("each panel spans %+.1f to %+.1f s around its event"
                      % (LO, HI), fontsize=9)
        ax.set_title(ttl, fontsize=10.5, pad=24)
        if col == 1:
            cb = fig.colorbar(im, ax=ax, pad=0.01)
            cb.set_label("fraction of that unit's own largest deviation",
                         fontsize=9)

    axv = fig.add_subplot(gs[1, 0])
    axv.bar(np.arange(1, 11), 100 * var[:10], color="#444444")
    axv.set_xlabel("component", fontsize=9)
    axv.set_ylabel("% of variance", fontsize=9)
    axv.set_title("%.0f%% in the first %d" % (100 * var[:args.n_pc].sum(),
                                              args.n_pc), fontsize=9.5)
    axv.tick_params(labelsize=8)

    axp = fig.add_subplot(gs[1, 1:3])
    cols = ["#1f5fb3", "#b3471f", "#2e8b57", "#7a4fb3", "#b39b1f",
            "#17a2b8", "#d4567a", "#555555"]
    tax = np.arange(Z.shape[1])
    for i in range(min(4, len(Vt))):
        axp.plot(tax, Vt[i], lw=1.5, color=cols[i % len(cols)],
                 label="PC%d (%.0f%%)" % (i + 1, 100 * var[i]))
    for i in range(1, len(EVENTS)):
        axp.axvline(i * nb, color="k", lw=1.0)
    for i in range(len(EVENTS)):
        axp.axvline(i * nb + nb / 2.0, color="#999999", lw=0.6, ls=":")
    axp.axhline(0, color="#999999", lw=0.8)
    axp.set_xticks([i * nb + nb / 2.0 for i in range(len(EVENTS))])
    axp.set_xticklabels([e[1] for e in EVENTS], fontsize=8)
    axp.legend(fontsize=7.5, ncol=2)
    axp.set_title("what the main components look like in time", fontsize=9.5)
    axp.tick_params(labelsize=8)

    axs = fig.add_subplot(gs[1, 3])
    ks = [r[0] for r in rows]
    axs.errorbar(ks, [r[1] for r in rows], yerr=[r[2] for r in rows],
                 fmt="o-", color="#1f5fb3", capsize=3, label="real")
    axs.errorbar([k for k, _m, _s in nullk], [m for _k, m, _s in nullk],
                 yerr=[s for _k, _m, s in nullk], fmt="s--", color="#999999",
                 capsize=3, label="matched continuum")
    axs.set_xlabel("number of clusters", fontsize=9)
    axs.set_ylabel("odd/even trial agreement", fontsize=9)
    axs.set_ylim(-0.05, 1.0)
    axs.legend(fontsize=7.5)
    axs.set_title("do groups beat a continuum?", fontsize=9.5)
    axs.tick_params(labelsize=8)

    axc = fig.add_subplot(gs[2, 0])
    for c in range(kbest):
        axc.scatter(scores[lab == c, 0], scores[lab == c, 1], s=22,
                    color=cols[c % len(cols)], alpha=0.8,
                    label="group %d (n=%d)" % (c + 1, int((lab == c).sum())))
    axc.set_xlabel("PC1", fontsize=9)
    axc.set_ylabel("PC2", fontsize=9)
    axc.legend(fontsize=7)
    axc.set_title("units in the first two components", fontsize=9.5)
    axc.tick_params(labelsize=8)

    axm = fig.add_subplot(gs[2, 1:])
    for c in range(kbest):
        axm.plot(tax, Z[lab == c].mean(axis=0), lw=1.7,
                 color=cols[c % len(cols)],
                 label="group %d (n=%d)" % (c + 1, int((lab == c).sum())))
    for i in range(1, len(EVENTS)):
        axm.axvline(i * nb, color="k", lw=1.0)
    for i in range(len(EVENTS)):
        axm.axvline(i * nb + nb / 2.0, color="#999999", lw=0.6, ls=":")
    axm.axhline(0, color="#999999", lw=0.8)
    axm.set_xticks([i * nb + nb / 2.0 for i in range(len(EVENTS))])
    axm.set_xticklabels([e[1] for e in EVENTS], fontsize=8)
    axm.legend(fontsize=7.5, ncol=min(kbest, 4), loc="upper left",
           framealpha=0.9)
    axm.set_ylabel("fraction of peak", fontsize=9)
    axm.set_title("average profile of each k-means group at k = %d "
                  "(see the panel to the left for whether they reproduce)"
                  % kbest, fontsize=9.5)
    axm.tick_params(labelsize=8)

    fig.suptitle("%s   main response patterns across %d responsive units"
                 % (sid, len(Z)), fontsize=13)
    png = os.path.join(OUT, "response_structure_%s.png" % sid)
    fig.savefig(png, dpi=130, bbox_inches="tight")
    print("wrote", png)

    out = pd.DataFrame({"unit_id": kept, "kmeans_group": lab + 1})
    for i in range(args.n_pc):
        out["pc%d" % (i + 1)] = scores[:, i]
    out["peak_bin"] = peak
    out["peak_event"] = [EVENTS[min(p // nb, len(EVENTS) - 1)][0] for p in peak]
    out["peak_sign"] = sgn
    cpath = os.path.join(OUT, "response_structure_%s.csv" % sid)
    out.to_csv(cpath, index=False)
    print("wrote", cpath)


if __name__ == "__main__":
    main()
