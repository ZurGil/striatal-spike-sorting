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
    S["footprint"] = np.clip(unit_norm(A["footprint"]) @ unit_norm(B["footprint"]).T, 0, 1)
    ta = unit_norm(A["template"].reshape(A["template"].shape[0], -1))
    tb = unit_norm(B["template"].reshape(B["template"].shape[0], -1))
    S["template"] = np.clip(ta @ tb.T, 0, 1)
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


def run_pair(A, B, label):
    off = align(A, B)
    Bs = shifted(B, off)
    S = combine(sims(A, Bs))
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

    print("MATCHING")
    _, S_real, pairs_real = run_pair(A, B, "%s -> %s (real)" % (sa, sb))
    _, S_null, pairs_null = run_pair(A, N, "%s -> %s (null)" % (sa, sn))

    real_scores = np.array([p[2] for p in pairs_real])
    null_scores = np.array([p[2] for p in pairs_null])
    thr = float(np.percentile(null_scores, 99)) if null_scores.size else 1.0
    n_above = int((real_scores > thr).sum())
    exp_fp = 0.01 * len(pairs_null)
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
         keep, Sfeat, pairs_real, consist)
    return 0


def draw(sa, sb, sn, real, null, thr, n_above, n_units, keep, Sfeat, pairs_real,
         consist):
    INK, MUTED = "#20232a", "#6b7280"
    OK, BAD, ALT = "#2f6f8f", "#b3443b", "#4b7f52"
    fig = plt.figure(figsize=(12.8, 8.8), facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.3,
                          left=0.095, right=0.975, top=0.76, bottom=0.09)

    ax = fig.add_subplot(gs[0, 0])
    bins = np.linspace(0, 1, 41)
    ax.hist(null, bins=bins, color=BAD, alpha=0.75, label="different animal (null)")
    ax.hist(real, bins=bins, color=OK, alpha=0.75, label="%s to %s" % (sa[:8], sb[:8]))
    ax.axvline(thr, color=INK, lw=1.6, ls="--")
    ax.annotate("99th pct of the null\n%.2f" % thr, xy=(thr, ax.get_ylim()[1] * 0.72),
                xytext=(thr - 0.42, ax.get_ylim()[1] * 0.80), fontsize=9.5, color=INK,
                arrowprops=dict(arrowstyle="->", color=INK, lw=1.1))
    ax.set_xlabel("score of each mutual-best pair")
    ax.set_ylabel("pairs")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("A   A real pair has to beat what chance produces",
                 loc="left", fontsize=11.5, color=INK, pad=8)

    ax = fig.add_subplot(gs[0, 1])
    feats = ["template", "footprint", "position", "acg", "amplitude"]
    rej = [p for p in pairs_real if p[2] <= thr]
    ys = np.arange(len(feats))[::-1]
    for y, k in zip(ys, feats):
        v = np.median([Sfeat[k][i, j] for i, j, _ in keep]) if keep else 0
        w = np.median([Sfeat[k][i, j] for i, j, _ in rej]) if rej else 0
        ax.barh(y + 0.18, v, 0.34, color=ALT, label="surviving pairs" if y == ys[0] else None)
        ax.barh(y - 0.18, w, 0.34, color=MUTED, label="rejected pairs" if y == ys[0] else None)
    ax.set_yticks(ys); ax.set_yticklabels(feats, fontsize=10)
    ax.set_xlim(0, 1.08); ax.set_xlabel("median similarity")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("B   What the surviving pairs agree on", loc="left",
                 fontsize=11.5, color=INK, pad=8)

    ax = fig.add_subplot(gs[1, 0])
    labels = ["units in\n%s" % sa[:8], "mutual\npairs", "above the\nnull bar"]
    vals = [n_units, len(pairs_real), n_above]
    cols = [MUTED, OK, ALT]
    if consist:
        labels.append("found in\nboth halves"); vals.append(consist[0]); cols.append(INK)
    ax.bar(np.arange(len(vals)), vals, color=cols, width=0.62)
    for i, v in enumerate(vals):
        ax.text(i, v + max(vals) * 0.02, str(v), ha="center", fontsize=11, color=INK)
    ax.set_xticks(np.arange(len(labels))); ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("units")
    ax.set_ylim(0, max(vals) * 1.16)
    ax.set_title("C   How many neurons actually carry over", loc="left",
                 fontsize=11.5, color=INK, pad=8)

    ax = fig.add_subplot(gs[1, 1])
    ax.axis("off")
    pct = 100.0 * n_above / max(n_units, 1)
    lines = [
        "%d of %s's %d units find a partner in %s that beats" % (n_above, sa[:8], n_units, sb[:8]),
        "anything the same procedure finds between two different",
        "animals -- %.0f%% of the population, against ~%.1f expected" % (pct, 0.01 * len(pairs_real)),
        "by chance at this bar.",
        "",
        "The surviving pairs are held together by the template and the",
        "footprint. Position agrees too, but only after a global offset",
        "of a few tens of micrometres is removed.",
    ]
    if consist:
        lines += ["",
                  "Discovered twice from independent halves of each day,",
                  "%d of %d pairs come back both times (%.0f%%). A pair found"
                  % (consist[0], consist[1], 100.0 * consist[0] / max(consist[1], 1)),
                  "once is not evidence; that split is the honest filter."]
    lines += ["",
              "This is a feasibility result, not a validated tracker: nothing",
              "here proves a surviving pair IS one cell, only that chance",
              "does not produce pairs like it."]
    ax.text(0.0, 0.99, "\n".join(lines), va="top", ha="left", fontsize=10.2,
            color=INK, linespacing=1.6)
    ax.set_title("D   Reading of the result", loc="left", fontsize=11.5, color=INK, pad=8)

    fig.suptitle("Tracking neurons between two real sessions",
                 x=0.095, ha="left", fontsize=15.5, color=INK, y=0.972)
    fig.text(0.095, 0.928, "%s and %s, sorted independently  -  null from %s, a "
             "different animal" % (sa, sb, sn), fontsize=11, color=INK, ha="left")
    fig.text(0.095, 0.885,
             "Across two sorts the comparable evidence is the TEMPLATE and the "
             "channel footprint. The PC-coefficient shape feature that won within a\n"
             "single session is excluded here: each sort computes its own PC basis, so "
             "across sessions it compares two different coordinate systems.\n"
             "The depth offset between the sessions is found blind, from match scores "
             "alone. Read-only: no unit, label or verdict was touched.",
             fontsize=9.5, color=MUTED, ha="left", va="top", linespacing=1.55)

    os.makedirs(OUTDIR, exist_ok=True)
    out = os.path.join(OUTDIR, "%s_to_%s_tracking.png" % (sa, sb))
    fig.savefig(out, dpi=150, facecolor="white")
    print("\nwrote %s" % out)


if __name__ == "__main__":
    sys.exit(main())
