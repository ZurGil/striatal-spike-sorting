# -*- coding: utf-8 -*-
"""P(same neuron | distance, waveform patch, footprint, ACG) -- trained, then applied.

Gil's framing, and it is the right one: do not throw position away because it can
be fooled, and do not trust it because it is strong. Ask what a given distance is
WORTH as evidence, learn that from data, and let the waveform carry the rest.
This is also, as he guessed, close to what UnitMatch does (van Beest et al.,
Nature Methods 2024): a naive Bayes classifier over spatiotemporal waveforms,
trained using the two halves of each recording, returning a probability per match.

WHERE THE TRAINING LABELS COME FROM
  Inside one session the answer key exists: the same cluster id in both halves is
  the same neuron. So every feature is measured on pairs that are known to match
  and on pairs that are known not to, and that gives, per feature, the two
  distributions a classifier needs:

      P(feature value | same neuron)   and   P(feature value | different neurons)

  The ratio of those is what a piece of evidence is worth. A depth difference of
  5 um is strong evidence; 60 um is evidence against; a patch correlation of 0.95
  is worth little on its own because unrelated cells reach it too.

  Trained on one session's halves, TESTED on a different session's halves, so the
  reported accuracy is never measured on the data the model learned from.

NAIVE BAYES, AND WHY IT IS A LIE THAT WORKS
  The features are not independent -- a unit that drifted in depth also changes
  its footprint. Multiplying their likelihood ratios therefore overstates
  confidence, and the probabilities come out sharper than they deserve. The
  decision ORDER survives this, the calibration does not, which is why the output
  is reported as a ranking with a threshold rather than as "87% sure".

Read-only. Reads caches from build_unit_fingerprints.py, writes one .png.
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_two_session_matching import (load, corr_norm, peak_patch,  # noqa: E402
                                             shift_channels)

OUTDIR = r"D:\Gil\spike_sorting_agent\outputs\cross_session_matching"

# Candidate window: pairs further apart than this are not scored at all. A probe
# shank is 3.8 mm and a unit does not move a millimetre overnight, so scoring
# every pair would swamp the non-match distribution with the trivially distant
# and make every feature look informative.
CANDIDATE_UM = 120.0

FEATURES = ("d_depth", "d_lateral", "r_patch", "r_footprint", "r_acg", "d_logamp")
EDGES = {
    "d_depth":    np.array([0, 2, 4, 6, 8, 11, 15, 20, 27, 36, 48, 65, 90, 1e9]),
    "d_lateral":  np.array([0, 2, 4, 7, 11, 16, 23, 33, 48, 1e9]),
    "r_patch":    np.array([-1, 0.5, 0.7, 0.8, 0.86, 0.9, 0.93, 0.95, 0.97, 0.98,
                            0.99, 0.995, 1.01]),
    "r_footprint": np.array([-1, 0.3, 0.5, 0.65, 0.75, 0.83, 0.89, 0.93, 0.96,
                             0.98, 1.01]),
    "r_acg":      np.array([-1, 0.3, 0.5, 0.65, 0.78, 0.86, 0.92, 0.96, 1.01]),
    "d_logamp":   np.array([0, 0.02, 0.05, 0.1, 0.17, 0.27, 0.42, 0.65, 1e9]),
}


def pair_features(A, B, yshift=0.0):
    """Raw feature values for every A x B pair, plus a candidate mask."""
    dy = np.abs(A["y"][:, None] - (B["y"] + yshift)[None, :])
    dx = np.abs(A["x"][:, None] - B["x"][None, :])
    pa, pb = corr_norm(peak_patch(A)), corr_norm(peak_patch(B))
    ca = A["acg"] - A["acg"].mean(axis=1, keepdims=True)
    cb = B["acg"] - B["acg"].mean(axis=1, keepdims=True)
    fa, fb = corr_norm(A["footprint"]), corr_norm(B["footprint"])
    F = {
        "d_depth": dy,
        "d_lateral": dx,
        "r_patch": pa @ pb.T,
        "r_footprint": fa @ fb.T,
        "r_acg": corr_norm(ca) @ corr_norm(cb).T,
        "d_logamp": np.abs(np.log(np.maximum(A["amp"][:, None], 1e-9))
                           - np.log(np.maximum(B["amp"][None, :], 1e-9))),
    }
    return F, dy <= CANDIDATE_UM


def train(sessions):
    """Per-feature likelihoods for same-neuron and different-neuron pairs."""
    pos = {k: [] for k in FEATURES}
    neg = {k: [] for k in FEATURES}
    n_pos = n_neg = 0
    for npz in sessions:
        A, _ = load(npz, 0), None
        A = load(npz, 0)
        B = load(npz, 1)
        F, cand = pair_features(A, B)
        same = A["unit"][:, None] == B["unit"][None, :]
        for k in FEATURES:
            pos[k].append(F[k][same])
            neg[k].append(F[k][cand & ~same])
        n_pos += int(same.sum())
        n_neg += int((cand & ~same).sum())
    model = {}
    for k in FEATURES:
        p = np.concatenate(pos[k])
        q = np.concatenate(neg[k])
        hp, _ = np.histogram(p, bins=EDGES[k])
        hq, _ = np.histogram(q, bins=EDGES[k])
        # +1 smoothing: a bin never seen in training must not veto a match
        hp = (hp + 1.0) / (hp.sum() + len(hp))
        hq = (hq + 1.0) / (hq.sum() + len(hq))
        model[k] = (hp, hq)
    return model, n_pos, n_neg


def log_odds(model, F, prior=0.3):
    """Sum of per-feature log likelihood ratios, plus the prior's log odds."""
    total = np.full(F[FEATURES[0]].shape, np.log(prior / (1 - prior)))
    for k in FEATURES:
        hp, hq = model[k]
        idx = np.clip(np.digitize(F[k], EDGES[k]) - 1, 0, len(hp) - 1)
        total = total + np.log(hp[idx]) - np.log(hq[idx])
    return total


def decide(P, cand, thr=0.5):
    """Mutual-best among candidates, and above the probability threshold."""
    S = np.where(cand, P, -1.0)
    bj, bi = S.argmax(axis=1), S.argmax(axis=0)
    out = []
    for i, j in enumerate(bj):
        if S[i, j] >= thr and bi[j] == i:
            out.append((i, int(j), float(S[i, j])))
    return out


def evaluate(A, B, pairs, present):
    ua, ub = list(A["unit"]), list(B["unit"])
    tp = fp = orphan_bad = 0
    for i, j, _ in pairs:
        if ua[i] not in present:
            orphan_bad += 1
        elif ub[j] == ua[i]:
            tp += 1
        else:
            fp += 1
    return dict(tp=tp, fp=fp, orphan_bad=orphan_bad,
                recall=tp / max(len(present), 1),
                precision=tp / max(tp + fp + orphan_bad, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", nargs="+", required=True, help="halves caches")
    ap.add_argument("--test", required=True, help="a halves cache NOT trained on")
    ap.add_argument("--apply-a", required=True); ap.add_argument("--apply-b", required=True)
    ap.add_argument("--null", required=True)
    ap.add_argument("--holdout", type=float, default=0.25)
    ap.add_argument("--prior", type=float, default=0.3)
    a = ap.parse_args()
    rng = np.random.default_rng(0)

    print("training on: %s" % ", ".join(os.path.basename(t)[:15] for t in a.train))
    model, npos, nneg = train(a.train)
    print("  %s same-neuron pairs, %s different-neuron pairs within %.0f um"
          % (format(npos, ","), format(nneg, ","), CANDIDATE_UM))
    print("\nWHAT EACH PIECE OF EVIDENCE IS WORTH  (likelihood ratio, >1 favours "
          "a match)")
    for k in FEATURES:
        hp, hq = model[k]
        lr = hp / hq
        lo, hi = EDGES[k][0], EDGES[k][-1]
        print("  %-12s best bin %sLR %6.1f  worst bin LR %6.3f"
              % (k, "", lr.max(), lr.min()))

    # ---- held-out validation, with orphans --------------------------------------
    print("\nHELD-OUT TEST on %s (not trained on), %.0f%% of half B deleted"
          % (os.path.basename(a.test)[:15], 100 * a.holdout))
    At = load(a.test, 0); Bt = load(a.test, 1)
    keep = rng.random(Bt["unit"].size) >= a.holdout
    Bt = {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim >= 1
              and v.shape[0] == keep.size else v) for k, v in Bt.items()}
    present = set(int(u) for u in At["unit"]) & set(int(u) for u in Bt["unit"])
    F, cand = pair_features(At, Bt)
    P = 1.0 / (1.0 + np.exp(-log_odds(model, F, a.prior)))
    n_orph = At["unit"].size - len(present)
    print("  %d units, %d with a partner, %d orphans"
          % (At["unit"].size, len(present), n_orph))
    rows = []
    for thr in (0.5, 0.9, 0.99):
        r = evaluate(At, Bt, decide(P, cand, thr), present)
        rows.append((thr, r))
        print("  p >= %.2f : recall %5.1f%%  precision %5.1f%%  "
              "(%d right, %d wrong, %d orphans wrongly matched)"
              % (thr, 100 * r["recall"], 100 * r["precision"], r["tp"], r["fp"],
                 r["orphan_bad"]))

    # ---- apply across days -------------------------------------------------------
    print("\nAPPLIED ACROSS DAYS")
    Aa = load(a.apply_a); Ba = load(a.apply_b)
    best, best_n = 0.0, -1
    for s in np.arange(-80, 81, 4.0):
        F2, c2 = pair_features(Aa, Ba, yshift=s)
        P2 = 1.0 / (1.0 + np.exp(-log_odds(model, F2, a.prior)))
        n = len(decide(P2, c2, 0.5))
        if n > best_n:
            best, best_n = s, n
    F2, c2 = pair_features(Aa, Ba, yshift=best)
    P2 = 1.0 / (1.0 + np.exp(-log_odds(model, F2, a.prior)))
    print("  depth offset chosen blind: %+.0f um" % best)
    counts = {}
    for thr in (0.5, 0.9, 0.99):
        counts[thr] = len(decide(P2, c2, thr))
        print("  p >= %.2f : %d matched units (%.0f%% of %d)"
              % (thr, counts[thr], 100.0 * counts[thr] / Aa["unit"].size,
                 Aa["unit"].size))

    An = load(a.null)
    bestn, bestn_n = 0.0, -1
    for s in np.arange(-200, 201, 8.0):
        F3, c3 = pair_features(Aa, An, yshift=s)
        P3 = 1.0 / (1.0 + np.exp(-log_odds(model, F3, a.prior)))
        n = len(decide(P3, c3, 0.5))
        if n > bestn_n:
            bestn, bestn_n = s, n
    F3, c3 = pair_features(Aa, An, yshift=bestn)
    P3 = 1.0 / (1.0 + np.exp(-log_odds(model, F3, a.prior)))
    null_counts = {t: len(decide(P3, c3, t)) for t in (0.5, 0.9, 0.99)}
    print("  different animal, best case for the null (%+.0f um): %d / %d / %d "
          "at the same thresholds"
          % (bestn, null_counts[0.5], null_counts[0.9], null_counts[0.99]))

    draw(a, model, rows, counts, null_counts, Aa["unit"].size, best, P2, c2)
    return 0


def draw(a, model, rows, counts, null_counts, n_units, offset, P2, c2):
    INK, MUTED = "#20232a", "#6b7280"
    OK, BAD, ALT = "#2f6f8f", "#b3443b", "#4b7f52"
    fig = plt.figure(figsize=(13.0, 9.0), facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.66, wspace=0.3,
                          left=0.105, right=0.975, top=0.755, bottom=0.095)

    # A: what a depth difference is worth
    ax = fig.add_subplot(gs[0, 0])
    for k, c, lab in (("d_depth", OK, "depth difference (um)"),
                      ("r_patch", ALT, "waveform patch correlation")):
        hp, hq = model[k]
        lr = hp / hq
        centres = np.arange(len(lr))
        ax.plot(centres, np.log10(lr), "o-", color=c, lw=2, ms=5, label=lab)
    ax.axhline(0, color=INK, lw=1.2)
    ax.set_xlabel("feature bin (low to high)")
    ax.set_ylabel("log10 likelihood ratio")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("A   What each piece of evidence is worth, learned",
                 loc="left", fontsize=11.5, color=INK, pad=8)

    # B: held-out precision/recall
    ax = fig.add_subplot(gs[0, 1])
    xs = np.arange(len(rows))
    ax.bar(xs - 0.2, [100 * r[1]["recall"] for r in rows], 0.4, color=OK,
           label="recall")
    ax.bar(xs + 0.2, [100 * r[1]["precision"] for r in rows], 0.4, color=ALT,
           label="precision")
    for i, (thr, r) in enumerate(rows):
        ax.text(i + 0.2, 100 * r["precision"] + 1.5, "%.0f%%" % (100 * r["precision"]),
                ha="center", fontsize=9.5, color=INK)
    ax.set_xticks(xs); ax.set_xticklabels(["p >= %.2f" % r[0] for r in rows], fontsize=10)
    ax.set_ylim(0, 112); ax.set_ylabel("%")
    # outside the axes: the bars reach the top, so any inside corner sits on one
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper left",
              bbox_to_anchor=(0.0, -0.13))
    ax.set_title("B   Held-out session, a quarter of its units deleted",
                 loc="left", fontsize=11.5, color=INK, pad=8)

    # C: across days vs the null
    ax = fig.add_subplot(gs[1, 0])
    ts = [0.5, 0.9, 0.99]
    xs = np.arange(len(ts))
    ax.bar(xs - 0.2, [counts[t] for t in ts], 0.4, color=OK, label="17 to 18 Nov")
    ax.bar(xs + 0.2, [null_counts[t] for t in ts], 0.4, color=BAD,
           label="different animal")
    for i, t in enumerate(ts):
        ax.text(i - 0.2, counts[t] + 4, str(counts[t]), ha="center", fontsize=10,
                color=INK)
        ax.text(i + 0.2, null_counts[t] + 4, str(null_counts[t]), ha="center",
                fontsize=10, color=BAD)
    ax.set_xticks(xs); ax.set_xticklabels(["p >= %.2f" % t for t in ts], fontsize=10)
    ax.set_ylabel("matched units")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("C   Across days, against a different animal",
                 loc="left", fontsize=11.5, color=INK, pad=8)

    ax = fig.add_subplot(gs[1, 1])
    ax.axis("off")
    r50 = rows[0][1]
    lines = [
        "Trained where the answer is known -- the two halves of one",
        "session -- and tested on a DIFFERENT session's halves, with a",
        "quarter of its units deleted so some have no partner at all.",
        "",
        "On that held-out test, p >= 0.5 gives %.0f%% recall at %.0f%%" % (100 * r50["recall"], 100 * r50["precision"]),
        "precision; %d of the orphans were wrongly matched." % r50["orphan_bad"],
        "",
        "Across 17 to 18 Nov the same model matches %d units at" % counts[0.5],
        "p >= 0.5 and %d at p >= 0.99, with the depth offset chosen" % counts[0.99],
        "blind (%+.0f um). The same model on a different animal returns" % offset,
        "%d and %d -- the bar is doing its job." % (null_counts[0.5], null_counts[0.99]),
        "",
        "Caveat worth keeping: naive Bayes assumes the features are",
        "independent and they are not, so the probabilities are sharper",
        "than they deserve. Use them to RANK and threshold, not as",
        "calibrated confidence.",
    ]
    ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=9.8,
            color=INK, linespacing=1.5)
    ax.set_title("D   Reading of the result", loc="left", fontsize=11.5, color=INK,
                 pad=8)

    fig.suptitle("P(same neuron | distance, waveform, footprint, ACG)",
                 x=0.105, ha="left", fontsize=15.5, color=INK, y=0.973)
    fig.text(0.105, 0.930, "a naive Bayes matcher trained on split halves and "
             "applied across days -- the approach UnitMatch uses", fontsize=11,
             color=INK, ha="left")
    fig.text(0.105, 0.888,
             "Position is neither trusted nor discarded: the classifier learns what a "
             "given depth difference is worth as evidence, from pairs whose\n"
             "answer is known, and the waveform carries the rest. Pairs more than "
             "%.0f um apart are never considered. Read-only: no unit, label or\n"
             "verdict was touched." % CANDIDATE_UM,
             fontsize=9.5, color=MUTED, ha="left", va="top", linespacing=1.55)

    os.makedirs(OUTDIR, exist_ok=True)
    out = os.path.join(OUTDIR, "probabilistic_matcher.png")
    fig.savefig(out, dpi=150, facecolor="white")
    print("\nwrote %s" % out)


if __name__ == "__main__":
    sys.exit(main())
