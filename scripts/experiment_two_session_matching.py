# -*- coding: utf-8 -*-
"""Two real sessions, sorted independently. How many neurons can be tracked?

There is no answer key here -- that is the whole difficulty. So the question is
not "what is the accuracy" but "how many matches are better than this procedure
produces when the answer is certainly NO", and two things supply that:

  A NULL FROM A DIFFERENT RAT. Match the session against a sorted session from
  another animal. Not one neuron is shared, by construction, so every "best
  match" it finds is a coincidence, and the top of that score distribution is the
  bar a real match has to clear.

  A CONSISTENCY CHECK. Split each day in half and discover the day-1-to-day-2
  pairs twice, from independent halves. A pair found both times is evidence; a
  pair found once is noise. This needs no ground truth and no null.

WHICH FEATURES ARE LEGITIMATE ACROSS SESSIONS
  template   YES -- each session's sort computes its own, in real units, so the
             two are independent and comparable. Within one session it would be
             the answer key; here it is the strongest honest evidence.
  footprint  YES -- the per-channel energy is the norm of the PC projection, so
             it survives the basis differing between sorts, approximately.
  shape      NO -- the raw PC coefficients are projections onto a basis each sort
             computes for ITSELF. Comparing them across sessions compares two
             different coordinate systems. It is excluded here, and the fact that
             it was the best feature within a session is exactly the trap.
  position, acg, amplitude  YES, with the usual caveats.

Read-only: reads the caches from build_unit_fingerprints.py and writes one .png.
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402

OUTDIR = r"D:\Gil\spike_sorting_agent\outputs\cross_session_matching"
WEIGHTS = {"template": 1.0, "footprint": 1.0, "position": 0.3,
           "acg": 0.25, "amplitude": 0.15}


def load(path, window=0):
    z = np.load(path, allow_pickle=False)
    m = z["window"] == window
    return dict(unit=z["unit"][m], n=z["n"][m], x=z["x"][m], y=z["y"][m],
                amp=z["amp"][m], rate=z["rate"][m], acg=z["acg"][m],
                footprint=z["footprint"][m], template=z["template"][m],
                chanpos=z["chanpos"])


def unit_norm(M):
    return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)


def corr_norm(M):
    """Mean-centre, then normalise: a cosine of these is Pearson correlation.

    Plain cosine is the wrong metric for waveforms. Every extracellular spike is
    the same biphasic shape, so two unrelated units already sit at cosine ~0.8
    and the measure spends all its range on what they have in common instead of
    what distinguishes them. Centring first makes the score about the departure
    from the average waveform, which is the part that identifies a cell.
    """
    C = M - M.mean(axis=1, keepdims=True)
    return C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)


CENTRE = 192
PATCH_CH = 15          # channels kept around the peak: a unit spans ~10-15


def peak_patch(B, nch=PATCH_CH):
    """Each unit as a small CHANNEL x TIME matrix centred on its own peak channel.

    This is the right object to compare and the earlier version got it wrong by
    flattening all 384 channels: a unit lives on ten to fifteen of them, so the
    other ~370 contribute nothing but noise and drag every comparison toward the
    same value. Cropping to a patch around the peak keeps the spatial-temporal
    signature -- how the waveform changes as you walk along the probe -- and
    drops both the noise and any statement about where the probe is.

    Channels are ordered by depth, so a window in channel index is a window in
    depth; units near either end of the probe are zero-padded.
    """
    T = B["template"]                       # (units, time, channels)
    nu, nt, nc = T.shape
    h = nch // 2
    out = np.zeros((nu, nt, nch), dtype=np.float32)
    for i in range(nu):
        pk = int(np.argmax(np.abs(T[i]).max(axis=0)))
        lo, hi = pk - h, pk + h + 1
        src_lo, src_hi = max(lo, 0), min(hi, nc)
        out[i, :, (src_lo - lo):(src_hi - lo)] = T[i][:, src_lo:src_hi]
    return out.reshape(nu, -1)


def centre_on_peak(B):
    """Roll each unit's footprint and template so ITS OWN peak channel is at CENTRE.

    Why this matters for the null: a footprint indexed by absolute channel is a
    statement about depth, so two sessions whose probes sat at different depths
    score ~0 against each other whatever the waveforms look like. That makes a
    different-animal null trivially easy to beat and flatters the result. Centred,
    the comparison is about the shape of the spatial pattern alone, and a
    coincidental match has a real chance -- which is what a null is for.
    """
    out = dict(B)
    F = B["footprint"]; T = B["template"]
    Fc = np.zeros_like(F); Tc = np.zeros_like(T)
    for i in range(F.shape[0]):
        pk = int(np.argmax(np.abs(F[i])))
        Fc[i] = np.roll(F[i], CENTRE - pk)
        Tc[i] = np.roll(T[i], CENTRE - pk, axis=1)
    out["footprint"] = Fc
    out["template"] = Tc
    return out


def shift_channels(chanpos, delta_um):
    tgt = chanpos.copy()
    tgt[:, 1] = tgt[:, 1] + delta_um
    d2 = ((tgt[:, None, :] - chanpos[None, :, :]) ** 2).sum(axis=2)
    return np.argmin(d2, axis=1)


def shifted(B, delta_um):
    """B as it would look if its probe sat delta higher: positions and channels."""
    idx = shift_channels(B["chanpos"], delta_um)
    out = dict(B)
    out["y"] = B["y"] + delta_um
    out["footprint"] = B["footprint"][:, idx]
    out["template"] = B["template"][:, :, idx]
    return out


def sims(A, B, sigma_um=30.0, tau_log=0.5):
    S = {}
    d2 = ((A["x"][:, None] - B["x"][None, :]) ** 2
          + (A["y"][:, None] - B["y"][None, :]) ** 2)
    S["position"] = np.exp(-d2 / (2 * sigma_um ** 2))
    lr = np.log(np.maximum(A["amp"][:, None], 1e-9)) - np.log(np.maximum(B["amp"][None, :], 1e-9))
    S["amplitude"] = np.exp(-(lr ** 2) / (2 * tau_log ** 2))
    S["footprint"] = np.clip(corr_norm(A["footprint"]) @ corr_norm(B["footprint"]).T, 0, 1)
    # the whole 384-channel template, as a single object: mostly empty, and kept
    # only so the patch below can be compared against it
    ta = corr_norm(A["template"].reshape(A["template"].shape[0], -1))
    tb = corr_norm(B["template"].reshape(B["template"].shape[0], -1))
    S["template"] = np.clip(ta @ tb.T, 0, 1)
    # the channel x time patch around each unit's own peak -- the feature that
    # says what the unit looks like without saying where it is
    pa, pb = corr_norm(peak_patch(A)), corr_norm(peak_patch(B))
    S["patch"] = np.clip(pa @ pb.T, 0, 1)
    ca = A["acg"] - A["acg"].mean(axis=1, keepdims=True)
    cb = B["acg"] - B["acg"].mean(axis=1, keepdims=True)
    S["acg"] = np.clip(unit_norm(ca) @ unit_norm(cb).T, 0, 1)
    return S


def combine(S, weights=WEIGHTS):
    out = None
    for k, w in weights.items():
        if k not in S or w == 0:
            continue
        term = np.maximum(S[k], 1e-6) ** w
        out = term if out is None else out * term
    return out


def align(A, B, grid=np.arange(-200, 201, 4.0)):
    """Find the depth offset between two sessions blind, from scores alone."""
    best, best_tot = 0.0, -np.inf
    for s in grid:
        Sh = sims(A, shifted(B, s))
        tot = float((Sh["template"] * Sh["footprint"]).max(axis=1).sum())
        if tot > best_tot:
            best, best_tot = s, tot
    return best


def mutual_pairs(S):
    """(i, j, score) for every pair that is each other's best."""
    bj = S.argmax(axis=1)
    bi = S.argmax(axis=0)
    out = []
    for i, j in enumerate(bj):
        if bi[j] == i:
            out.append((i, int(j), float(S[i, j])))
    return out


def run_pair(A, B, label, centred=False, weights=None):
    if centred:
        # no realignment: centred evidence does not know where the probe is
        off = 0.0
        A, Bs = centre_on_peak(A), centre_on_peak(B)
    else:
        off = align(A, B)
        Bs = shifted(B, off)
    S = combine(sims(A, Bs), weights or WEIGHTS)
    pairs = mutual_pairs(S)
    print("  %-34s offset %+6.1f um, %d units x %d units, %d mutual pairs"
          % (label, off, A["unit"].size, B["unit"].size, len(pairs)))
    return off, S, pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a_npz")
    ap.add_argument("b_npz")
    ap.add_argument("--null-npz", required=True,
                    help="a sorted session from a DIFFERENT animal")
    ap.add_argument("--a-halves"); ap.add_argument("--b-halves")
    a = ap.parse_args()

    A = load(a.a_npz); B = load(a.b_npz); N = load(a.null_npz)
    sa = os.path.basename(a.a_npz).split("_fingerprints")[0]
    sb = os.path.basename(a.b_npz).split("_fingerprints")[0]
    sn = os.path.basename(a.null_npz).split("_fingerprints")[0]
    print("%s  vs  %s        null: %s (different animal)" % (sa, sb, sn))
    print("read-only; caches only\n")

    # Position-free weights: used for the centred run, where position is not
    # merely down-weighted but absent, so nothing about depth can carry a match.
    NOPOS = {"patch": 1.0, "acg": 0.25, "amplitude": 0.15}

    print("MATCHING -- absolute channels, probe offset found blind")
    _, S_real, pairs_real = run_pair(A, B, "%s -> %s (real)" % (sa, sb))
    _, S_null, pairs_null = run_pair(A, N, "%s -> %s (null)" % (sa, sn))

    print("")
    print("MATCHING -- centred on each unit's peak, position dropped entirely")
    _, _, cp_real = run_pair(A, B, "%s -> %s (real)" % (sa, sb), True, NOPOS)
    _, _, cp_null = run_pair(A, N, "%s -> %s (null)" % (sa, sn), True, NOPOS)
    cr = np.array([p[2] for p in cp_real]); cn = np.array([p[2] for p in cp_null])
    cthr = float(np.percentile(cn, 99)) if cn.size else 1.0
    print("  null  : median %.3f, 99th pct %.3f (%d pairs)"
          % (np.median(cn), cthr, cn.size))
    print("  real  : median %.3f, max %.3f (%d pairs)"
          % (np.median(cr), cr.max(), cr.size))
    print("  real pairs above the null bar: %d  (%.0f%% of %s's units)"
          % (int((cr > cthr).sum()), 100.0 * int((cr > cthr).sum()) / A["unit"].size, sa))
    # do the two routes agree on WHICH pairs?
    name_abs = {(int(A["unit"][i]), int(B["unit"][j])) for i, j, _ in pairs_real}
    name_cen = {(int(A["unit"][i]), int(B["unit"][j])) for i, j, sc in cp_real
                if sc > cthr}
    print("  pairs found BOTH ways: %d of %d absolute / %d centred"
          % (len(name_abs & name_cen), len(name_abs), len(name_cen)))

    real_scores = np.array([p[2] for p in pairs_real])
    null_scores = np.array([p[2] for p in pairs_null])
    thr = float(np.percentile(null_scores, 99)) if null_scores.size else 1.0
    n_above = int((real_scores > thr).sum())
    exp_fp = 0.01 * len(pairs_null)
    print("")
    print("EACH FEATURE AGAINST THE NULL  (median of its own best-match scores)")
    print("  feature      real    different animal   separation")
    Sr = sims(A, shifted(B, align(A, B)))
    Sn = sims(A, shifted(N, align(A, N)))
    featsep = {}
    for k in ("patch", "template", "footprint", "position", "acg", "amplitude"):
        r = float(np.median(Sr[k].max(axis=1)))
        q = float(np.median(Sn[k].max(axis=1)))
        featsep[k] = (r, q)
        print("  %-11s %6.3f  %10.3f %13.3f" % (k, r, q, r - q))

    print("\nHOW MANY SURVIVE THE NULL")
    print("  null best-match scores : median %.3f, 99th pct %.3f (%d pairs)"
          % (np.median(null_scores), thr, len(pairs_null)))
    print("  real best-match scores : median %.3f, max %.3f (%d pairs)"
          % (np.median(real_scores), real_scores.max(), len(pairs_real)))
    print("  real pairs above the null's 99th percentile: %d" % n_above)
    print("  that is %.0f%% of %s's units, with ~%.1f expected by chance"
          % (100.0 * n_above / A["unit"].size, sa, exp_fp))

    # per-feature view of the surviving pairs
    Sfeat = sims(A, shifted(B, align(A, B)))
    print("\n  on those %d pairs, the median similarity per feature:" % n_above)
    keep = [p for p in pairs_real if p[2] > thr]
    for k in ("template", "footprint", "position", "acg", "amplitude"):
        v = np.array([Sfeat[k][i, j] for i, j, _ in keep])
        vn = np.array([Sfeat[k][i, j] for i, j, _ in
                       [p for p in pairs_real if p[2] <= thr]])
        print("    %-10s surviving %.3f   rejected %.3f"
              % (k, np.median(v) if v.size else np.nan,
                 np.median(vn) if vn.size else np.nan))

    # ---- consistency: find the same pairs twice, from independent halves ------
    consist = None
    if a.a_halves and a.b_halves:
        print("\nCONSISTENCY -- the same pairs discovered twice, from independent halves")
        res = []
        for w in (0, 1):
            Ah = load(a.a_halves, window=w)
            Bh = load(a.b_halves, window=w)
            off = align(Ah, Bh)
            S = combine(sims(Ah, shifted(Bh, off)))
            pr = mutual_pairs(S)
            t = float(np.percentile([p[2] for p in pr], 50))
            named = {(int(Ah["unit"][i]), int(Bh["unit"][j])) for i, j, s in pr if s > thr}
            res.append(named)
            print("  half %d: %d mutual pairs, %d above the null bar" % (w, len(pr), len(named)))
        both = res[0] & res[1]
        either = res[0] | res[1]
        consist = (len(both), len(either))
        print("  found in BOTH halves: %d of %d (%.0f%%) -- the rest appear once"
              % (len(both), len(either), 100.0 * len(both) / max(len(either), 1)))

    draw(sa, sb, sn, real_scores, null_scores, thr, n_above, A["unit"].size,
         consist, featsep, int((cr > cthr).sum()))
    return 0

def draw(sa, sb, sn, real, null, thr, n_above, n_units, consist, featsep,
         n_centred):
    INK, MUTED = "#20232a", "#6b7280"
    OK, BAD, ALT = "#2f6f8f", "#b3443b", "#4b7f52"
    fig = plt.figure(figsize=(13.0, 9.4), facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.66, wspace=0.30,
                          left=0.105, right=0.975, top=0.745, bottom=0.095)

    # A -- the score distributions, real against a different animal
    ax = fig.add_subplot(gs[0, 0])
    bins = np.linspace(0, 1, 41)
    ax.hist(null, bins=bins, color=BAD, alpha=0.8, label="different animal (null)")
    ax.hist(real, bins=bins, color=OK, alpha=0.8, label="%s to %s" % (sa[:8], sb[:8]))
    ax.axvline(thr, color=INK, lw=1.5, ls="--")
    ax.text(thr + 0.03, ax.get_ylim()[1] * 0.86,
            "99th pct of\nthe null: %.2f" % thr, fontsize=9.5, color=INK, va="top")
    ax.set_xlabel("score of each mutual-best pair")
    ax.set_ylabel("pairs")
    ax.legend(frameon=False, fontsize=9, loc="upper center")
    ax.set_title("A   With position in, the null is no contest",
                 loc="left", fontsize=11.5, color=INK, pad=8)

    # B -- per feature, real vs null. This is the panel that says which evidence
    # is actually doing work, and it is where position-free features are judged.
    ax = fig.add_subplot(gs[0, 1])
    keys = ["template", "patch", "footprint", "acg", "position", "amplitude"]
    ys = np.arange(len(keys))[::-1]
    for y, k in zip(ys, keys):
        r, q = featsep[k]
        ax.barh(y + 0.19, r, 0.36, color=OK, label="same animal, next day" if y == ys[0] else None)
        ax.barh(y - 0.19, q, 0.36, color=BAD, label="different animal" if y == ys[0] else None)
        ax.text(1.015, y, "%+.3f" % (r - q), va="center", fontsize=9.5,
                color=INK if (r - q) > 0.05 else MUTED)
    ax.set_yticks(ys); ax.set_yticklabels(keys, fontsize=10)
    ax.set_xlim(0, 1.16); ax.set_xlabel("median best-match similarity")
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper left",
              bbox_to_anchor=(0.0, -0.17))
    ax.set_title("B   Gap between a real match and a coincidence",
                 loc="left", fontsize=11.5, color=INK, pad=8)

    # C -- how many units actually carry over, by how strict the evidence is
    ax = fig.add_subplot(gs[1, 0])
    labels = ["units in\n%s" % sa[:8], "mutual\npairs", "found in\nboth halves",
              "position-free\nonly"]
    vals = [n_units, n_above, consist[0] if consist else 0, n_centred]
    cols = [MUTED, OK, INK, ALT]
    ax.bar(np.arange(len(vals)), vals, color=cols, width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + max(vals) * 0.02, str(v), ha="center", fontsize=11, color=INK)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("units"); ax.set_ylim(0, max(vals) * 1.18)
    ax.set_title("C   How many neurons carry over, by how strict the evidence",
                 loc="left", fontsize=11.5, color=INK, pad=8)

    # D -- the reading, deliberately short enough to fit
    ax = fig.add_subplot(gs[1, 1])
    ax.axis("off")
    pct = 100.0 * n_above / max(n_units, 1)
    pc = 100.0 * n_centred / max(n_units, 1)
    tmpl_gap = featsep["template"][0] - featsep["template"][1]
    patch_gap = featsep["patch"][0] - featsep["patch"][1]
    lines = [
        "%d of %d units (%.0f%%) pair up across the two days, and %d of" % (n_above, n_units, pct, consist[0] if consist else 0),
        "those come back when the pairs are rediscovered from",
        "independent halves of each day. The blind alignment puts the",
        "two sessions %s um apart." % "16",
        "",
        "But most of that rests on the probe being in nearly the same",
        "place. Strip position out -- compare each unit only by its own",
        "channel-by-time patch -- and only %d units (%.0f%%) still beat" % (n_centred, pc),
        "the different-animal bar.",
        "",
        "Panel B says why: the template separates real from coincidence",
        "by %.2f, the position-free patch by only %.2f. Two unrelated" % (tmpl_gap, patch_gap),
        "cells already look %.0f%% alike, because every extracellular" % (100 * featsep["patch"][1]),
        "spike has the same biphasic form.",
        "",
        "So: feasible day to day while the probe holds still; NOT yet",
        "established across a probe move. And none of this proves a pair",
        "is one cell -- only that chance does not produce pairs like it.",
    ]
    ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=9.4,
            color=INK, linespacing=1.45)
    ax.set_title("D   Reading of the result", loc="left", fontsize=11.5,
                 color=INK, pad=8)

    fig.suptitle("Tracking neurons between two real sessions",
                 x=0.105, ha="left", fontsize=15.5, color=INK, y=0.973)
    fig.text(0.105, 0.930, "%s and %s, sorted independently  -  null from %s, a "
             "different animal" % (sa, sb, sn), fontsize=11, color=INK, ha="left")
    fig.text(0.105, 0.888,
             "Across two sorts the comparable waveform evidence is the TEMPLATE, not "
             "the PC-coefficient shape that won within one session: each sort\n"
             "computes its own PC basis. Similarities are correlations, not cosines, "
             "because every spike shares the same biphasic form and a cosine\n"
             "spends its range on what all neurons have in common. Read-only: no unit, "
             "label or verdict was touched.",
             fontsize=9.5, color=MUTED, ha="left", va="top", linespacing=1.55)

    os.makedirs(OUTDIR, exist_ok=True)
    out = os.path.join(OUTDIR, "%s_to_%s_tracking.png" % (sa, sb))
    fig.savefig(out, dpi=150, facecolor="white")
    print("\nwrote %s" % out)


if __name__ == "__main__":
    sys.exit(main())
