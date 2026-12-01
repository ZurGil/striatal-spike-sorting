# -*- coding: utf-8 -*-
"""Three fair-test questions, answered on the ground-truthed split.

Gil asked three things about the earlier result, and each is a way the test
could have been flattering itself.

1. IS THE FOOTPRINT JUST POSITION IN DISGUISE?
   The footprint is a 384-long vector indexed by CHANNEL, and a channel is a
   depth. Two units at different depths therefore have almost disjoint
   footprints and score ~0 against each other -- which means the footprint
   carries absolute location, not only the pattern of the unit's spread. The
   same is true of the shape matrix, which is also indexed by channel.
   So this runs every feature twice:
       absolute  the footprint and shape as they are, channel for channel
       centred   each unit's footprint and shape rolled so that ITS OWN peak
                 channel sits at a fixed index, which deletes absolute position
                 and leaves only the pattern
   The centred numbers are the honest measure of how much identity lives in the
   waveform rather than in the location, and they are immune to probe movement
   by construction rather than by realignment.

2. WAS THE SHIFT TEST CHEATING?
   The drift simulation moves positions and channel maps together, so nothing
   un-shifted is left for the matcher to peek at. Two real limitations, measured
   and reported rather than assumed:
       - the remap CLAMPS at the ends of the probe; it does not wrap. Channels
         pushed off one end pile onto the last channel, so a 40 um shift
         duplicates 4 channels out of 384.
       - a 20 um shift is not a clean permutation at all. The probe has four x
         columns and alternating rows, so half a row has no exact target: 97 of
         384 channels end up duplicated. That is the dip at 20 um in the earlier
         figure -- an artefact of moving evidence in whole channels, not a
         property of the method.

3. CAN A UNIT HAVE NO MATCH?
   In a split-half test nearly every unit exists on both sides, which is exactly
   what two real sessions will NOT give. So this removes a quarter of the
   window-B units at random and asks what the matcher does with the orphans it
   can no longer match. A matcher with no way to say "no" will pair each orphan
   with its nearest stranger and report it with confidence.

Read-only. Reads the cache from build_unit_fingerprints.py, writes one .png.
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402

OUTDIR = r"D:\Gil\spike_sorting_agent\outputs\cross_session_matching"
CENTRE = 192


def load(path, window):
    z = np.load(path, allow_pickle=False)
    m = z["window"] == window
    return dict(unit=z["unit"][m], n=z["n"][m], x=z["x"][m], y=z["y"][m],
                amp=z["amp"][m], acg=z["acg"][m], footprint=z["footprint"][m],
                shape=z["shape"][m]), z["chanpos"]


def unit_norm(M):
    return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)


def centre_on_peak(F, S):
    """Roll every unit's footprint and shape so its own peak channel is at CENTRE.

    After this the vectors say "the unit looks like THIS around its peak" and say
    nothing at all about where on the probe that peak is.
    """
    Fc = np.zeros_like(F)
    Sc = np.zeros_like(S)
    for i in range(F.shape[0]):
        pk = int(np.argmax(F[i]))
        Fc[i] = np.roll(F[i], CENTRE - pk)
        Sc[i] = np.roll(S[i], CENTRE - pk, axis=0)
    return Fc, Sc


def shift_channels(chanpos, delta_um):
    t = chanpos.copy()
    t[:, 1] = t[:, 1] + delta_um
    d2 = ((t[:, None, :] - chanpos[None, :, :]) ** 2).sum(axis=2)
    return np.argmin(d2, axis=1)


def sims(A, B, centred, sigma_um=25.0, tau_log=0.35):
    S = {}
    d2 = ((A["x"][:, None] - B["x"][None, :]) ** 2
          + (A["y"][:, None] - B["y"][None, :]) ** 2)
    S["position"] = np.exp(-d2 / (2 * sigma_um ** 2))
    lr = np.log(np.maximum(A["amp"][:, None], 1e-9)) - np.log(np.maximum(B["amp"][None, :], 1e-9))
    S["amplitude"] = np.exp(-(lr ** 2) / (2 * tau_log ** 2))
    fa, sa_ = A["footprint"], A["shape"]
    fb, sb_ = B["footprint"], B["shape"]
    if centred:
        fa, sa_ = centre_on_peak(fa, sa_)
        fb, sb_ = centre_on_peak(fb, sb_)
    S["footprint"] = np.clip(unit_norm(fa) @ unit_norm(fb).T, 0, 1)
    S["shape"] = np.clip(np.abs(unit_norm(sa_.reshape(sa_.shape[0], -1))
                                @ unit_norm(sb_.reshape(sb_.shape[0], -1)).T), 0, 1)
    ca = A["acg"] - A["acg"].mean(axis=1, keepdims=True)
    cb = B["acg"] - B["acg"].mean(axis=1, keepdims=True)
    S["acg"] = np.clip(unit_norm(ca) @ unit_norm(cb).T, 0, 1)
    return S


def evaluate(S, A, B, present):
    """Recall and precision when the matcher may also decline, plus orphan handling.

    `present` is the set of A units that genuinely have a partner in B. An A unit
    not in it is an ORPHAN: the right answer is no match at all.
    """
    ua, ub = list(A["unit"]), list(B["unit"])
    ib = {u: i for i, u in enumerate(ub)}
    bj, bi = S.argmax(axis=1), S.argmax(axis=0)
    out = []
    for thr in np.linspace(0, 1, 101):
        tp = fp = miss = orphan_ok = orphan_bad = 0
        for i, u in enumerate(ua):
            j = bj[i]
            proposed = (bi[j] == i) and (S[i, j] >= thr)     # mutual AND confident
            if u in present:
                if not proposed:
                    miss += 1
                elif ub[j] == u:
                    tp += 1
                else:
                    fp += 1
            else:
                if proposed:
                    orphan_bad += 1
                else:
                    orphan_ok += 1
        npres = max(len(present), 1)
        norph = max(len(ua) - len(present), 1)
        out.append(dict(thr=thr, recall=tp / npres,
                        precision=tp / max(tp + fp + orphan_bad, 1),
                        orphan_reject=orphan_ok / norph,
                        tp=tp, fp=fp, miss=miss,
                        orphan_bad=orphan_bad, orphan_ok=orphan_ok))
    return out


def best_operating_point(curve, min_orphan_reject=0.95):
    """The lowest threshold that still rejects most orphans."""
    for r in curve:
        if r["orphan_reject"] >= min_orphan_reject:
            return r
    return curve[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz")
    ap.add_argument("--holdout", type=float, default=0.25,
                    help="fraction of window-B units to delete, creating orphans")
    a = ap.parse_args()
    rng = np.random.default_rng(0)

    A, chanpos = load(a.npz, 0)
    B, _ = load(a.npz, 1)
    sid = os.path.basename(a.npz).split("_fingerprints")[0]
    print("%s: %d units in half A, %d in half B" % (sid, A["unit"].size, B["unit"].size))
    print("read-only; cache only\n")

    # ---- 1. identity vs location ------------------------------------------------
    print("1. IS THE FOOTPRINT JUST POSITION?  (same data, scored both ways)")
    print("   feature      absolute channel   centred on the unit's own peak")
    res_abs, res_cen = {}, {}
    for centred, store in ((False, res_abs), (True, res_cen)):
        S = sims(A, B, centred)
        ua, ub = list(A["unit"]), list(B["unit"])
        ib = {u: i for i, u in enumerate(ub)}
        shared = [u for u in ua if u in ib]
        for k in ("footprint", "shape", "position", "acg", "amplitude"):
            bj = S[k].argmax(axis=1)
            ok = sum(1 for i, u in enumerate(ua) if u in ib and ub[bj[i]] == u)
            store[k] = ok / max(len(shared), 1)
    for k in ("footprint", "shape", "position", "acg", "amplitude"):
        note = ""
        if k in ("footprint", "shape"):
            drop = 100 * (res_abs[k] - res_cen[k])
            note = "   <- loses %.1f points when location is removed" % drop
        print("   %-11s %6.1f%%            %6.1f%%%s"
              % (k, 100 * res_abs[k], 100 * res_cen[k], note))

    # ---- 2. what the shift remap really does ------------------------------------
    print("\n2. THE SHIFT REMAP, measured")
    for d in (20.0, 40.0, 80.0):
        idx = shift_channels(chanpos, d)
        dup = 384 - np.unique(idx).size
        print("   %+5.0f um: %3d of 384 channels duplicated (clamped at the probe "
              "ends, not wrapped)" % (d, dup))
    print("   a 20 um step is half a row on a 4-column staggered probe, so it has "
          "no exact target")
    print("   the centred features above need no remap at all -- they do not know "
          "where the probe is")

    # ---- 3. orphans ---------------------------------------------------------------
    print("\n3. CAN A UNIT HAVE NO MATCH?  (%.0f%% of half-B units deleted)"
          % (100 * a.holdout))
    keep = rng.random(B["unit"].size) >= a.holdout
    Bh = {k: (v[keep] if isinstance(v, np.ndarray) and v.shape[0] == keep.size else v)
          for k, v in B.items()}
    present = set(int(u) for u in A["unit"]) & set(int(u) for u in Bh["unit"])
    n_orphan = A["unit"].size - len(present)
    print("   half B cut from %d to %d units; %d of half A's %d units now have no "
          "partner" % (B["unit"].size, Bh["unit"].size, n_orphan, A["unit"].size))

    curves = {}
    for name, centred in (("absolute", False), ("centred", True)):
        S = sims(A, Bh, centred)
        combo = np.maximum(S["footprint"], 1e-6) * np.maximum(S["shape"], 1e-6)
        curves[name] = evaluate(combo, A, Bh, present)
        r0 = curves[name][0]
        rb = best_operating_point(curves[name])
        print("   %-8s  mutual-best only  : recall %5.1f%%  precision %5.1f%%  "
              "orphans wrongly matched %d of %d"
              % (name, 100 * r0["recall"], 100 * r0["precision"],
                 r0["orphan_bad"], n_orphan))
        print("   %-8s  + score >= %.2f    : recall %5.1f%%  precision %5.1f%%  "
              "orphans correctly refused %5.1f%%"
              % (name, rb["thr"], 100 * rb["recall"], 100 * rb["precision"],
                 100 * rb["orphan_reject"]))

    draw(sid, res_abs, res_cen, curves, n_orphan, A["unit"].size, a.holdout)
    return 0


def draw(sid, res_abs, res_cen, curves, n_orphan, n_a, holdout):
    INK, MUTED = "#20232a", "#6b7280"
    OK, BAD, ALT = "#2f6f8f", "#b3443b", "#4b7f52"
    fig = plt.figure(figsize=(12.8, 8.6), facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.3,
                          left=0.105, right=0.975, top=0.75, bottom=0.095)

    ax = fig.add_subplot(gs[0, 0])
    keys = ["footprint", "shape", "position", "acg", "amplitude"]
    xs = np.arange(len(keys))
    ax.bar(xs - 0.2, [100 * res_abs[k] for k in keys], 0.4, color=MUTED,
           label="as stored (absolute channel)")
    ax.bar(xs + 0.2, [100 * res_cen[k] for k in keys], 0.4, color=OK,
           label="centred on each unit's own peak")
    ax.set_xticks(xs); ax.set_xticklabels(keys, fontsize=9.5, rotation=20)
    ax.set_ylabel("top-1 correct (%)"); ax.set_ylim(0, 112)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("A   How much of the footprint was really position",
                 loc="left", fontsize=11.5, color=INK, pad=8)

    ax = fig.add_subplot(gs[0, 1])
    for name, c in (("absolute", MUTED), ("centred", OK)):
        cur = curves[name]
        ax.plot([100 * r["orphan_reject"] for r in cur],
                [100 * r["recall"] for r in cur], "-", color=c, lw=2.2, label=name)
    ax.set_xlabel("orphans correctly refused (%)")
    ax.set_ylabel("real pairs recovered (%)")
    # mutual-best alone already refuses ~95% of orphans, so the whole trade-off
    # lives in the last few percent -- a 0-100 axis shows nothing but a wall
    ax.set_xlim(84, 100.6); ax.set_ylim(0, 101)
    ax.legend(frameon=False, fontsize=9.5, loc="lower left")
    ax.set_title("B   The price of being allowed to say \"no match\"",
                 loc="left", fontsize=11.5, color=INK, pad=8)

    ax = fig.add_subplot(gs[1, 0])
    cur = curves["centred"]
    thr = [r["thr"] for r in cur]
    ax.plot(thr, [100 * r["recall"] for r in cur], color=OK, lw=2.2, label="recall")
    ax.plot(thr, [100 * r["precision"] for r in cur], color=ALT, lw=2.2,
            label="precision")
    ax.plot(thr, [100 * r["orphan_reject"] for r in cur], color=BAD, lw=2.2,
            label="orphans refused")
    ax.set_xlabel("score threshold"); ax.set_ylabel("%")
    ax.set_ylim(0, 104)
    ax.legend(frameon=False, fontsize=9.5, loc="center left")
    ax.set_title("C   Centred features: where to put the threshold",
                 loc="left", fontsize=11.5, color=INK, pad=8)

    ax = fig.add_subplot(gs[1, 1])
    ax.axis("off")
    fa, fc = 100 * res_abs["footprint"], 100 * res_cen["footprint"]
    sa_, sc = 100 * res_abs["shape"], 100 * res_cen["shape"]
    rb = best_operating_point(curves["centred"])
    r0 = curves["absolute"][0]
    lines = [
        "The footprint was carrying location: %.0f%% with absolute" % fa,
        "channels, %.0f%% once each unit is centred on its own peak." % fc,
        "Shape holds up far better (%.0f%% -> %.0f%%), so the waveform" % (sa_, sc),
        "pattern really does identify the unit.",
        "",
        "Centred features need no realignment and cannot be fooled by",
        "the probe moving -- they do not know where the probe is.",
        "",
        "With a quarter of half-B deleted, %d of half A's %d units have" % (n_orphan, n_a),
        "no partner at all. Mutual-best alone still wrongly pairs %d of" % r0["orphan_bad"],
        "them. Adding a score threshold of %.2f refuses %.0f%% of orphans" % (rb["thr"], 100 * rb["orphan_reject"]),
        "and still recovers %.0f%% of the real pairs at %.0f%% precision." % (100 * rb["recall"], 100 * rb["precision"]),
    ]
    ax.text(0.0, 0.99, "\n".join(lines), va="top", ha="left", fontsize=10.3,
            color=INK, linespacing=1.6)
    ax.set_title("D   Reading of the result", loc="left", fontsize=11.5, color=INK, pad=8)

    fig.suptitle("Is it identity, or is it location? And may a unit go unmatched?",
                 x=0.105, ha="left", fontsize=15, color=INK, y=0.972)
    fig.text(0.105, 0.928, "%s  -  same ground-truthed split, three fairness checks"
             % sid, fontsize=11, color=INK, ha="left")
    fig.text(0.105, 0.885,
             "Centring rolls each unit's footprint and shape so its own peak channel "
             "sits at a fixed index, which removes absolute position entirely.\n"
             "The orphan test deletes %.0f%% of the second half's units at random, so "
             "that many units genuinely have no partner -- the case two real\n"
             "sessions always present and a split-half test never does. Read-only "
             "throughout." % (100 * holdout),
             fontsize=9.5, color=MUTED, ha="left", va="top", linespacing=1.55)

    os.makedirs(OUTDIR, exist_ok=True)
    out = os.path.join(OUTDIR, "%s_identity_and_rejection.png" % sid)
    fig.savefig(out, dpi=150, facecolor="white")
    print("\nwrote %s" % out)


if __name__ == "__main__":
    sys.exit(main())
