# -*- coding: utf-8 -*-
"""What breaks the match across days: the probe moves. How much can it move?

experiment_cross_session_matching.py showed that inside one session a unit is
found again ~92%% of the time, and that essentially all of that comes from WHERE
the unit sits on the probe. That is the optimistic case: the probe never moved.

Across days it does move. The probe is withdrawn and reinserted, the brain
settles differently, and the whole population shifts along the shank. So this
asks the question that decides whether tracking is possible at all:

  1. how densely packed are the units along the probe? (if they sit 10 um apart,
     position cannot be the whole answer once anything shifts)
  2. apply a known shift + jitter to one window's positions, realign globally the
     way a real matcher would have to, and measure what survives
  3. does WAVEFORM SHAPE add anything position does not? The per-spike PC features
     give each window its own shape profile across channels, computed from that
     window's spikes alone -- so unlike the template, it is not the answer key.

Read-only. No sorted unit, label, verdict or file is modified.
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_cross_session_matching import load_session, features, ks_dir  # noqa: E402

OUTDIR = r"D:\Gil\spike_sorting_agent\outputs\cross_session_matching"
MAX_SPIKES_PC = 300        # per unit per window; bounds the random reads over SMB


def pc_footprint(sess, lo, hi, units, rng, max_spikes=MAX_SPIKES_PC):
    """A per-channel energy profile per unit, from that window's spikes only.

    pc_features holds each spike's projection onto its template's PCs on 10
    channels. Summing the squares across PCs gives "how much of this spike landed
    on this channel" -- a spatial footprint. It is a per-SPIKE quantity, so each
    window gets its own, which is what makes it usable as an answer here.
    """
    d = ks_dir(sess["sid"], sess["root"])
    pcf = np.load(os.path.join(d, "pc_features.npy"), mmap_mode="r")
    pci = np.load(os.path.join(d, "pc_feature_ind.npy"))
    st = np.asarray(sess["spike_times"]).ravel()
    cl = np.asarray(sess["spike_clusters"])
    tp = np.asarray(sess["spike_templates"])
    win = np.flatnonzero((st >= lo) & (st < hi))

    out = {}
    for u in units:
        idx = win[cl[win] == u]
        if idx.size == 0:
            continue
        if idx.size > max_spikes:
            idx = rng.choice(idx, max_spikes, replace=False)
        idx = np.sort(idx)                      # sorted reads are far kinder to SMB
        vals = np.asarray(pcf[idx])             # (n, nPC, nChanLocal)
        energy = np.sqrt((vals ** 2).sum(axis=1))   # (n, nChanLocal)
        prof = np.zeros(384, dtype=np.float64)
        cnt = np.zeros(384, dtype=np.float64)
        for k, s in enumerate(idx):
            ch = pci[tp[s]]
            prof[ch] += energy[k]
            cnt[ch] += 1.0
        good = cnt > 0
        prof[good] /= cnt[good]
        n = np.linalg.norm(prof)
        out[int(u)] = prof / n if n > 0 else prof
    return out


def pos_amp_scores(A, B, keys_a, keys_b, sigma_um, tau_log, shift=0.0):
    ax = np.array([A[u]["x"] for u in keys_a]); ay = np.array([A[u]["y"] for u in keys_a])
    bx = np.array([B[u]["x"] for u in keys_b]); by = np.array([B[u]["y"] for u in keys_b]) + shift
    aa = np.array([A[u]["amp"] for u in keys_a]); ba = np.array([B[u]["amp"] for u in keys_b])
    d2 = (ax[:, None] - bx[None, :]) ** 2 + (ay[:, None] - by[None, :]) ** 2
    lr = np.log(np.maximum(aa[:, None], 1e-9)) - np.log(np.maximum(ba[None, :], 1e-9))
    return np.exp(-d2 / (2 * sigma_um ** 2)) * np.exp(-(lr ** 2) / (2 * tau_log ** 2))


def top1(S, keys_a, keys_b, shared):
    ib = {u: i for i, u in enumerate(keys_b)}
    ia = {u: i for i, u in enumerate(keys_a)}
    ok = 0
    for u in shared:
        if keys_b[int(np.argmax(S[ia[u]]))] == u:
            ok += 1
    return ok / max(len(shared), 1), ib, ia


def estimate_shift(A, B, keys_a, keys_b, sigma_um, tau_log, grid):
    """What a real matcher must do first: find the global offset, blind.

    Picks the shift whose best-match scores sum highest -- no identities used, so
    this is something the matcher could actually run on two unknown sessions.
    """
    best, best_s = 0.0, -np.inf
    for s in grid:
        S = pos_amp_scores(A, B, keys_a, keys_b, sigma_um, tau_log, shift=s)
        tot = float(S.max(axis=1).sum())
        if tot > best_s:
            best, best_s = s, tot
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--root", default=r"Z:\Gil\Popper")
    ap.add_argument("--min-spikes", type=int, default=300)
    ap.add_argument("--sigma-um", type=float, default=25.0)
    ap.add_argument("--tau-log", type=float, default=0.35)
    ap.add_argument("--jitter-um", type=float, default=8.0,
                    help="per-unit random position error added on top of the global shift")
    ap.add_argument("--skip-pc", action="store_true")
    a = ap.parse_args()
    rng = np.random.default_rng(0)

    sess = load_session(a.session, a.root)
    sess["root"] = a.root
    st = np.asarray(sess["spike_times"]).ravel()
    t0, t1 = int(st[0]), int(st[-1])
    mid = t0 + (t1 - t0) // 2
    A = features(sess, t0, mid, a.min_spikes)
    B = features(sess, mid, t1 + 1, a.min_spikes)
    ka, kb = list(A), list(B)
    shared = [u for u in ka if u in B]
    print("%s: %d units in A, %d in B, %d in both  (read-only)"
          % (a.session, len(ka), len(kb), len(shared)))

    # ---- 1. how crowded is the probe? ------------------------------------------
    ys = np.sort(np.array([A[u]["y"] for u in ka]))
    nn = np.diff(ys)
    print("\nUNIT DENSITY ALONG THE PROBE")
    print("  span %.0f um, %d units" % (ys[-1] - ys[0], ys.size))
    print("  nearest other unit in depth: median %.1f um, 25th pct %.1f um"
          % (np.median(nn), np.percentile(nn, 25)))
    # how far a unit's own position moves between windows, for scale
    moved = np.array([abs(A[u]["y"] - B[u]["y"]) for u in shared])
    print("  the SAME unit moves between windows: median %.1f um, 90th pct %.1f um"
          % (np.median(moved), np.percentile(moved, 90)))

    # ---- 2. drift sweep ---------------------------------------------------------
    print("\nWHAT A PROBE SHIFT DOES  (jitter %.0f um on top of each shift)" % a.jitter_um)
    print("  shift   raw   after global realignment   (recovered shift)")
    sweep = []
    for shift in (0.0, 5.0, 10.0, 20.0, 40.0, 80.0):
        Bs = {}
        jit = rng.normal(0.0, a.jitter_um, size=len(kb))
        for i, u in enumerate(kb):
            Bs[u] = dict(B[u])
            Bs[u]["y"] = B[u]["y"] + shift + jit[i]
        S_raw = pos_amp_scores(A, Bs, ka, kb, a.sigma_um, a.tau_log)
        raw, _, _ = top1(S_raw, ka, kb, shared)
        est = estimate_shift(A, Bs, ka, kb, a.sigma_um, a.tau_log,
                             np.arange(-120, 121, 2.0))
        S_al = pos_amp_scores(A, Bs, ka, kb, a.sigma_um, a.tau_log, shift=-est)
        al, _, _ = top1(S_al, ka, kb, shared)
        sweep.append((shift, raw, al, est))
        print("  %5.0f um  %5.1f%%        %5.1f%%             %+6.1f um"
              % (shift, 100 * raw, 100 * al, est))

    # ---- 3. does shape add anything? -------------------------------------------
    shape = None
    if not a.skip_pc:
        print("\nWAVEFORM SHAPE, computed separately in each window")
        import time
        t_start = time.time()
        PA = pc_footprint(sess, t0, mid, ka, rng)
        PB = pc_footprint(sess, mid, t1 + 1, kb, rng)
        print("  read %d x %d footprints in %.0f s"
              % (len(PA), len(PB), time.time() - t_start))
        MA = np.array([PA[u] for u in ka if u in PA])
        MB = np.array([PB[u] for u in kb if u in PB])
        ka_p = [u for u in ka if u in PA]
        kb_p = [u for u in kb if u in PB]
        shared_p = [u for u in ka_p if u in PB]
        C = MA @ MB.T                           # cosine: profiles are unit-norm
        s_shape, _, _ = top1(C, ka_p, kb_p, shared_p)
        print("  shape alone                     : %5.1f%%" % (100 * s_shape))
        # shape + position, at a drift that position alone cannot survive
        res_combo = []
        for shift in (0.0, 20.0, 40.0, 80.0):
            Bs = {}
            jit = rng.normal(0.0, a.jitter_um, size=len(kb))
            for i, u in enumerate(kb):
                Bs[u] = dict(B[u]); Bs[u]["y"] = B[u]["y"] + shift + jit[i]
            est = estimate_shift(A, Bs, ka, kb, a.sigma_um, a.tau_log,
                                 np.arange(-120, 121, 2.0))
            Spos = pos_amp_scores(A, Bs, ka_p, kb_p, a.sigma_um, a.tau_log, shift=-est)
            p_only, _, _ = top1(Spos, ka_p, kb_p, shared_p)
            both, _, _ = top1(Spos * np.maximum(C, 0), ka_p, kb_p, shared_p)
            res_combo.append((shift, p_only, s_shape, both))
            print("  shift %3.0f um: position %5.1f%%   shape %5.1f%%   together %5.1f%%"
                  % (shift, 100 * p_only, 100 * s_shape, 100 * both))
        shape = dict(alone=s_shape, combo=res_combo)

    draw(a.session, ys, nn, moved, sweep, shape, a.jitter_um)
    return 0


def draw(sid, ys, nn, moved, sweep, shape, jitter):
    INK, MUTED = "#20232a", "#6b7280"
    OK, BAD, MID = "#2f6f8f", "#b3443b", "#c9a227"
    fig = plt.figure(figsize=(12.6, 8.8), facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.28,
                          left=0.085, right=0.975, top=0.79, bottom=0.085)

    # A: crowding vs how much a unit itself moves
    ax = fig.add_subplot(gs[0, 0])
    bins = np.linspace(0, 60, 41)
    ax.hist(nn, bins=bins, color=MUTED, alpha=0.85, label="gap to the NEXT unit")
    ax.hist(moved, bins=bins, color=OK, alpha=0.8,
            label="how far the SAME unit moves")
    ax.axvline(np.median(nn), color=MUTED, lw=1.6, ls="--")
    ax.axvline(np.median(moved), color=OK, lw=1.6, ls="--")
    ax.set_xlabel("micrometres along the probe")
    ax.set_ylabel("units")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("A   Why position works here: a unit moves %.0f um, its neighbour "
                 "is %.0f um away" % (np.median(moved), np.median(nn)),
                 loc="left", fontsize=11, color=INK, pad=8)

    # B: the drift sweep
    ax = fig.add_subplot(gs[0, 1])
    sh = [s[0] for s in sweep]
    ax.plot(sh, [100 * s[1] for s in sweep], "o-", color=BAD, lw=2, ms=7,
            label="no realignment")
    ax.plot(sh, [100 * s[2] for s in sweep], "o-", color=OK, lw=2, ms=7,
            label="after a global realignment")
    ax.set_xlabel("probe shift applied (um)")
    ax.set_ylabel("top-1 correct (%)")
    ax.set_ylim(0, 104)
    ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("B   A rigid shift is recoverable; what is left is the jitter",
                 loc="left", fontsize=11, color=INK, pad=8)

    # C: shape
    ax = fig.add_subplot(gs[1, 0])
    if shape:
        xs = np.arange(len(shape["combo"]))
        w = 0.27
        ax.bar(xs - w, [100 * c[1] for c in shape["combo"]], w, color=MUTED,
               label="position (realigned)")
        ax.bar(xs, [100 * c[2] for c in shape["combo"]], w, color=MID, label="shape")
        ax.bar(xs + w, [100 * c[3] for c in shape["combo"]], w, color=OK,
               label="both")
        ax.set_xticks(xs)
        ax.set_xticklabels(["%.0f um" % c[0] for c in shape["combo"]], fontsize=10)
        ax.set_xlabel("probe shift applied")
        ax.set_ylabel("top-1 correct (%)")
        ax.set_ylim(0, 104)
        ax.legend(frameon=False, fontsize=9)
    else:
        ax.text(0.5, 0.5, "shape not computed", ha="center", color=MUTED)
        ax.axis("off")
    ax.set_title("C   Shape is the part that does not care where the probe is",
                 loc="left", fontsize=11, color=INK, pad=8)

    # D: what the numbers mean, in words, on the figure
    ax = fig.add_subplot(gs[1, 1])
    ax.axis("off")
    best = sweep[0][2]
    worst = sweep[-1][1]
    lines = [
        "Within one session, a unit is found again %.0f%% of the time." % (100 * sweep[0][1]),
        "",
        "That depends on the probe not moving. An %.0f um shift with no" % sweep[-1][0],
        "realignment drops it to %.0f%% -- the matcher confidently returns" % (100 * worst),
        "the WRONG neighbouring cell, which is the dangerous failure.",
        "",
        "A rigid shift is recoverable blind: the sweep finds it to within",
        "a couple of micrometres and accuracy comes back to %.0f%%." % (100 * sweep[-1][2]),
        "What it cannot undo is the per-unit jitter (%.0f um here)." % jitter,
        "",
        "So position alone is not enough across days, and shape is the",
        "feature that has to carry the rest.",
    ]
    ax.text(0.0, 0.98, "\n".join(lines), va="top", ha="left", fontsize=10.5,
            color=INK, linespacing=1.6, family="DejaVu Sans")
    ax.set_title("D   Reading of the result", loc="left", fontsize=11, color=INK, pad=8)

    fig.suptitle("Tracking neurons across sessions: what the probe moving costs",
                 x=0.085, ha="left", fontsize=15, color=INK, y=0.975)
    fig.text(0.085, 0.925, "%s  -  one session split in half, then one half moved "
             "on purpose by a known amount" % sid, fontsize=11, color=INK, ha="left")
    fig.text(0.085, 0.875,
             "The shift is applied to the second window's unit positions, so the "
             "answer key is still exact. The realignment is blind -- it uses only the\n"
             "match scores, never the identities -- so it is something a real matcher "
             "could run on two unknown sessions. Read-only throughout.",
             fontsize=9.5, color=MUTED, ha="left", va="top", linespacing=1.55)

    os.makedirs(OUTDIR, exist_ok=True)
    out = os.path.join(OUTDIR, "%s_drift_and_shape.png" % sid)
    fig.savefig(out, dpi=150, facecolor="white")
    print("\nwrote %s" % out)


if __name__ == "__main__":
    sys.exit(main())
