# -*- coding: utf-8 -*-
"""Can a neuron be found again? A ground-truthed test, read-only.

THE PROBLEM WITH ASKING THIS ACROSS SESSIONS is that there is no answer key: if a
matcher pairs unit 31 on Monday with unit 52 on Tuesday, nothing says whether that
is the same cell. So this measures the matcher where the answer IS known, by
splitting ONE session in half and treating each half as a separate "session":

    first half  -> features computed from its spikes alone
    second half -> features computed from its spikes alone
    the answer key is the cluster id, which is never shown to the matcher

Every feature is one that would also be available across real sessions, and each
half's features are computed from that half's spikes only -- nothing is shared
between the halves except the identity being predicted.

Two splits are run, because the honest question is how fast the answer decays:

    halves   first 50%% vs last 50%%     ~2 h apart, the optimistic case
    quarters first 25%% vs last 25%%     ~3.5 h apart, more drift, closer to a day

A real across-day comparison is still harder than either (the probe is removed
and reinserted, and the two sessions are sorted independently), so these numbers
are a CEILING on across-day accuracy, not an estimate of it.

NOTHING IS WRITTEN. No sorted unit, label, verdict or file is modified -- the
script opens the kilosort arrays read-only and writes one .png.
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402

Z = r"Z:\Gil\Popper"
OUTDIR = r"D:\Gil\spike_sorting_agent\outputs\cross_session_matching"


def ks_dir(sid, root):
    return os.path.join(root, sid + ".rec", sid + ".kilosort", "kilosort4")


def load_session(sid, root):
    d = ks_dir(sid, root)
    out = {}
    for n in ("spike_times", "spike_clusters", "amplitudes", "spike_positions",
              "spike_templates"):
        out[n] = np.load(os.path.join(d, n + ".npy"), mmap_mode="r")
    out["templates"] = np.load(os.path.join(d, "templates.npy"), mmap_mode="r")
    out["chanpos"] = np.load(os.path.join(d, "channel_positions.npy"))
    info = {}
    with open(os.path.join(d, "cluster_info.tsv")) as fh:
        head = fh.readline().rstrip("\n").split("\t")
        for line in fh:
            r = dict(zip(head, line.rstrip("\n").split("\t")))
            info[int(r["cluster_id"])] = r
    out["info"] = info
    out["sid"] = sid
    return out


def features(sess, lo, hi, min_spikes):
    """Per-unit features from the spikes whose time falls in [lo, hi).

    Position and amplitude are per-spike quantities, so each window's values are
    computed from that window alone. The template footprint is NOT used here: a
    unit's template is a property of the whole sort, shared by both windows, so
    scoring with it would be scoring the answer key.
    """
    st = np.asarray(sess["spike_times"]).ravel()
    sel = (st >= lo) & (st < hi)
    cl = np.asarray(sess["spike_clusters"])[sel]
    pos = np.asarray(sess["spike_positions"])[sel]
    amp = np.asarray(sess["amplitudes"])[sel]

    feats = {}
    for u in np.unique(cl):
        m = cl == u
        n = int(m.sum())
        if n < min_spikes:
            continue
        p = pos[m]
        feats[int(u)] = dict(
            n=n,
            x=float(np.median(p[:, 0])),
            y=float(np.median(p[:, 1])),
            # a spread term: how tightly the position estimates cluster, which
            # differs between a crisp single unit and a smeared one
            sx=float(np.percentile(p[:, 0], 75) - np.percentile(p[:, 0], 25)),
            sy=float(np.percentile(p[:, 1], 75) - np.percentile(p[:, 1], 25)),
            amp=float(np.median(amp[m])),
        )
    return feats


def score_matrix(A, B, sigma_um, tau_log):
    """Similarity of every A unit to every B unit.

    Position carries most of the signal -- a Neuropixels site pitch is 20 um, so a
    unit that moves 100 um is a different place on the probe. Amplitude is a weak
    second opinion, and is compared as a log ratio so a 2x change costs the same
    whichever way it goes.
    """
    ax = np.array([A[u]["x"] for u in A]);  ay = np.array([A[u]["y"] for u in A])
    bx = np.array([B[u]["x"] for u in B]);  by = np.array([B[u]["y"] for u in B])
    aa = np.array([A[u]["amp"] for u in A]); ba = np.array([B[u]["amp"] for u in B])

    d2 = (ax[:, None] - bx[None, :]) ** 2 + (ay[:, None] - by[None, :]) ** 2
    pos_term = np.exp(-d2 / (2.0 * sigma_um ** 2))
    lr = np.log(np.maximum(aa[:, None], 1e-9)) - np.log(np.maximum(ba[None, :], 1e-9))
    amp_term = np.exp(-(lr ** 2) / (2.0 * tau_log ** 2))
    return pos_term * amp_term, pos_term, amp_term


def evaluate(A, B, S, label):
    """Top-1 accuracy, mutual-best accuracy, and the margin behind each decision."""
    ua, ub = list(A), list(B)
    shared = [u for u in ua if u in B]          # units present in both windows
    idxa = {u: i for i, u in enumerate(ua)}
    idxb = {u: i for i, u in enumerate(ub)}

    top1 = 0
    mutual_ok = mutual_n = 0
    margins, self_scores, best_wrong = [], [], []
    for u in shared:
        i = idxa[u]
        row = S[i]
        j = int(np.argmax(row))
        if ub[j] == u:
            top1 += 1
        # the margin between the right answer and the best wrong one
        j_self = idxb[u]
        s_self = row[j_self]
        others = np.delete(row, j_self)
        s_other = float(others.max()) if others.size else 0.0
        self_scores.append(float(s_self))
        best_wrong.append(s_other)
        margins.append(float(s_self) - s_other)
        # mutual best: A's pick for u must pick u back
        if int(np.argmax(S[:, j])) == i:
            mutual_n += 1
            if ub[j] == u:
                mutual_ok += 1

    res = dict(label=label, n_shared=len(shared), n_a=len(ua), n_b=len(ub),
               top1=top1 / max(len(shared), 1),
               mutual_recall=mutual_ok / max(len(shared), 1),
               mutual_precision=mutual_ok / max(mutual_n, 1),
               n_mutual=mutual_n,
               margins=np.array(margins), self_scores=np.array(self_scores),
               best_wrong=np.array(best_wrong), shared=shared)
    return res


def by_tier(A, B, S, res, info):
    """The same numbers split by KS label and by spike count, never as one figure."""
    ua, ub = list(A), list(B)
    idxa = {u: i for i, u in enumerate(ua)}
    tiers = {}
    for u in res["shared"]:
        g = info.get(u, {}).get("group", "?")
        n = min(A[u]["n"], B[u]["n"])
        nt = "n>=2000" if n >= 2000 else ("500-2000" if n >= 500 else "<500")
        for key in ("group:" + g, "spikes:" + nt):
            tiers.setdefault(key, [0, 0])
            tiers[key][1] += 1
            if ub[int(np.argmax(S[idxa[u]]))] == u:
                tiers[key][0] += 1
    return tiers


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--root", default=Z)
    ap.add_argument("--min-spikes", type=int, default=300)
    ap.add_argument("--sigma-um", type=float, default=25.0)
    ap.add_argument("--tau-log", type=float, default=0.35)
    ap.add_argument("--fs", type=float, default=30000.0)
    a = ap.parse_args()

    sess = load_session(a.session, a.root)
    st = np.asarray(sess["spike_times"]).ravel()
    t0, t1 = int(st[0]), int(st[-1])
    dur = (t1 - t0) / a.fs
    print("%s: %s spikes, %.2f h, %d clusters in cluster_info"
          % (a.session, format(st.size, ","), dur / 3600.0, len(sess["info"])))
    print("NOTHING IS WRITTEN -- arrays opened read-only\n")

    splits = {
        "halves (0-50%% vs 50-100%%, ~%.1f h apart)" % (dur / 2 / 3600): (
            (t0, t0 + (t1 - t0) // 2), (t0 + (t1 - t0) // 2, t1 + 1)),
        "quarters (0-25%% vs 75-100%%, ~%.1f h apart)" % (dur * 0.75 / 3600): (
            (t0, t0 + (t1 - t0) // 4), (t0 + 3 * (t1 - t0) // 4, t1 + 1)),
    }

    results = []
    for label, ((al, ah), (bl, bh)) in splits.items():
        A = features(sess, al, ah, a.min_spikes)
        B = features(sess, bl, bh, a.min_spikes)
        S, Spos, Samp = score_matrix(A, B, a.sigma_um, a.tau_log)
        r = evaluate(A, B, S, label)
        r["tiers"] = by_tier(A, B, S, r, sess["info"])
        # what each feature is worth on its own
        r["top1_pos"] = evaluate(A, B, Spos, label)["top1"]
        r["top1_amp"] = evaluate(A, B, Samp, label)["top1"]
        results.append(r)

        print("%s" % label)
        print("  units with >=%d spikes: %d in window A, %d in window B, %d in both"
              % (a.min_spikes, r["n_a"], r["n_b"], r["n_shared"]))
        print("  top-1 correct            : %5.1f%%   (position alone %.1f%%, "
              "amplitude alone %.1f%%)"
              % (100 * r["top1"], 100 * r["top1_pos"], 100 * r["top1_amp"]))
        print("  mutual-best recall       : %5.1f%%" % (100 * r["mutual_recall"]))
        print("  mutual-best precision    : %5.1f%%  (%d pairs proposed)"
              % (100 * r["mutual_precision"], r["n_mutual"]))
        print("  margin (self - best wrong): median %+.3f, %.0f%% of units negative"
              % (np.median(r["margins"]), 100 * np.mean(r["margins"] < 0)))
        for k in sorted(r["tiers"]):
            ok, n = r["tiers"][k]
            print("    %-16s %3d/%3d  %5.1f%%" % (k, ok, n, 100.0 * ok / max(n, 1)))
        print("")

    draw(a.session, dur, results)
    return 0


def draw(sid, dur, results):
    INK, MUTED = "#20232a", "#6b7280"
    OK, BAD = "#2f6f8f", "#b3443b"
    fig = plt.figure(figsize=(12.6, 8.6), facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.52, wspace=0.26,
                          left=0.085, right=0.975, top=0.735, bottom=0.085)

    # A: accuracy per split, with the per-feature breakdown
    ax = fig.add_subplot(gs[0, 0])
    xs = np.arange(len(results))
    w = 0.26
    ax.bar(xs - w, [100 * r["top1_pos"] for r in results], w, color=MUTED,
           label="position only")
    ax.bar(xs, [100 * r["top1_amp"] for r in results], w, color="#c9a227",
           label="amplitude only")
    ax.bar(xs + w, [100 * r["top1"] for r in results], w, color=OK,
           label="position + amplitude")
    for i, r in enumerate(results):
        ax.text(i + w, 100 * r["top1"] + 2, "%.0f%%" % (100 * r["top1"]),
                ha="center", fontsize=10, color=OK)
    ax.set_xticks(xs)
    ax.set_xticklabels(["halves\n~%.1f h apart" % (dur / 2 / 3600),
                        "quarters\n~%.1f h apart" % (dur * .75 / 3600)], fontsize=10)
    ax.set_ylim(0, 108)
    ax.set_ylabel("top-1 correct (%)")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("A   The answer key is the cluster id, never shown to the matcher",
                 loc="left", fontsize=11.5, color=INK, pad=8)

    # B: the margin -- how far the right answer sits above the best wrong one
    ax = fig.add_subplot(gs[0, 1])
    for r, c in zip(results, (OK, BAD)):
        ax.hist(r["margins"], bins=np.linspace(-1, 1, 41), histtype="step", lw=2,
                color=c, label=r["label"].split(" (")[0])
    ax.axvline(0, color=INK, lw=1.4)
    ax.set_xlabel("score(correct unit) - score(best wrong unit)")
    ax.set_ylabel("units")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("B   Left of the line is a unit the matcher gets wrong",
                 loc="left", fontsize=11.5, color=INK, pad=8)

    # C: self vs best-wrong, the separability that any threshold has to work with
    ax = fig.add_subplot(gs[1, 0])
    r = results[-1]
    ax.scatter(r["self_scores"], r["best_wrong"], s=16, alpha=0.55, color=OK,
               edgecolor="none")
    lim = 1.02
    ax.plot([0, lim], [0, lim], color=INK, lw=1.2, ls="--")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("score against the SAME unit")
    ax.set_ylabel("score against the best OTHER unit")
    ax.set_title("C   %s: above the line = a wrong unit scored higher"
                 % r["label"].split(" (")[0], loc="left", fontsize=11.5, color=INK, pad=8)

    # D: accuracy by tier
    ax = fig.add_subplot(gs[1, 1])
    r = results[-1]
    keys = sorted(r["tiers"])
    ys = np.arange(len(keys))[::-1]
    for y, k in zip(ys, keys):
        ok, n = r["tiers"][k]
        pct = 100.0 * ok / max(n, 1)
        ax.barh(y, pct, color=OK if pct >= 70 else BAD, height=0.55)
        ax.text(pct + 1.5, y, "%d/%d" % (ok, n), va="center", fontsize=9.5, color=MUTED)
    ax.set_yticks(ys); ax.set_yticklabels(keys, fontsize=9.5)
    ax.set_xlim(0, 112); ax.set_xlabel("top-1 correct (%)")
    ax.set_title("D   Where it fails, on the harder split", loc="left",
                 fontsize=11.5, color=INK, pad=8)

    fig.suptitle("Can the same neuron be found again? A ground-truthed test",
                 x=0.085, ha="left", fontsize=15, color=INK, y=0.972)
    fig.text(0.085, 0.928, "%s  -  %.2f h  -  one session split in two, each side "
             "described only by its own spikes" % (sid, dur / 3600.0),
             fontsize=11, color=INK, ha="left")
    fig.text(0.085, 0.892,
             "Features: median spike position and median amplitude, computed "
             "independently in each window. The template is deliberately NOT used -- it\n"
             "belongs to the whole sort, so scoring with it would be scoring the answer "
             "key. A real across-day match is harder than this on every axis, so these\n"
             "are a ceiling, not a forecast. Read-only: no unit, label or verdict was "
             "touched.",
             fontsize=9.5, color=MUTED, ha="left", va="top", linespacing=1.55)

    os.makedirs(OUTDIR, exist_ok=True)
    out = os.path.join(OUTDIR, "%s_split_half_matching.png" % sid)
    fig.savefig(out, dpi=150, facecolor="white")
    print("wrote %s" % out)


if __name__ == "__main__":
    sys.exit(main())
