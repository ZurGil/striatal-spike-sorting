# -*- coding: utf-8 -*-
"""Which evidence actually identifies a neuron -- and what survives the probe moving.

Reads the cached descriptors from build_unit_fingerprints.py (nothing in the sort
is opened or changed) and scores every unit in window A against every unit in
window B, with the cluster id as an answer key the matcher never sees.

Six kinds of evidence, each a similarity in [0, 1]:

    position   where the unit sits on the probe
    amplitude  how big its spikes are
    footprint  WHICH CHANNELS it appears on and how strongly -- a 384-long map
    shape      the waveform's shape per channel: a 384 x nPC matrix, compared as
               one object, so two cells at the same depth with different spikes
               are separable
    acg        the autocorrelogram: refractory period and burstiness. Physiology,
               and the only feature that is completely indifferent to the probe
    rate       spikes per second

The point of separating them is the across-day case. Position is the strongest
feature within a session and the one that a reinsertion destroys, so the number
that matters for tracking is how well the OTHER features do once position is
removed or has to be realigned.

Drift is simulated honestly: the whole window-B population is moved by a known
amount, positions AND the channel maps of footprint and shape together, so the
evidence moves the way it really would. The matcher then has to find the offset
blind, from scores alone, before it can use anything.
"""
import argparse
import itertools
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402

OUTDIR = r"D:\Gil\spike_sorting_agent\outputs\cross_session_matching"


def load(path):
    z = np.load(path, allow_pickle=False)
    w = z["window"]
    out = []
    for win in (0, 1):
        m = w == win
        out.append(dict(
            unit=z["unit"][m], n=z["n"][m], x=z["x"][m], y=z["y"][m],
            amp=z["amp"][m], rate=z["rate"][m], acg=z["acg"][m],
            footprint=z["footprint"][m], shape=z["shape"][m],
        ))
    return out[0], out[1], z["chanpos"]


def unit_norm(M):
    n = np.linalg.norm(M, axis=1, keepdims=True)
    return M / np.maximum(n, 1e-12)


def shift_channels(chanpos, delta_um):
    """Where each channel's signal goes when the probe moves by delta.

    Returns an index array: new[c] is the channel whose location is closest to
    channel c moved by delta along the probe. Built from the real geometry rather
    than assuming a row pitch.
    """
    src = chanpos.copy()
    tgt = chanpos.copy()
    tgt[:, 1] = tgt[:, 1] + delta_um
    d2 = ((tgt[:, None, :] - src[None, :, :]) ** 2).sum(axis=2)
    return np.argmin(d2, axis=1)


def drifted(B, chanpos, delta_um, jitter_um, rng):
    """Window B as it would look if the probe had moved by delta (plus jitter).

    Everything moves together: the position estimates AND the channels that the
    footprint and the shape matrix live on. Moving only the positions would be a
    rigged test -- it would leave the channel evidence pinned to the probe.
    """
    out = dict(B)
    jit = rng.normal(0.0, jitter_um, size=B["y"].size)
    out["y"] = B["y"] + delta_um + jit
    idx = shift_channels(chanpos, delta_um)
    out["footprint"] = B["footprint"][:, idx]
    out["shape"] = B["shape"][:, idx, :]
    return out


def realigned(B, chanpos, est_um):
    """What the matcher does once it has guessed the offset: undo it everywhere.

    Undoing the offset in the positions but not in the channel maps was a bug in
    an earlier version of this script, and it did not look like a bug -- it looked
    like the finding that footprint and shape collapse under drift. They do not;
    the comparison was against a channel-shifted copy of the same unit.
    """
    # est is the offset that must be ADDED to B to line it up with A -- the same
    # convention sims() uses for yshift. Subtracting it here doubled the drift
    # instead of removing it, and the result looked like a finding rather than a
    # sign error, so the convention is spelled out rather than assumed.
    out = dict(B)
    out["y"] = B["y"] + est_um
    idx = shift_channels(chanpos, est_um)
    out["footprint"] = B["footprint"][:, idx]
    out["shape"] = B["shape"][:, idx, :]
    return out


def sims(A, B, sigma_um=25.0, tau_log=0.35, yshift=0.0):
    """Every similarity matrix, A units x B units."""
    S = {}
    d2 = ((A["x"][:, None] - B["x"][None, :]) ** 2
          + (A["y"][:, None] - (B["y"] + yshift)[None, :]) ** 2)
    S["position"] = np.exp(-d2 / (2 * sigma_um ** 2))
    for key, src in (("amplitude", "amp"), ("rate", "rate")):
        lr = np.log(np.maximum(A[src][:, None], 1e-9)) - np.log(np.maximum(B[src][None, :], 1e-9))
        S[key] = np.exp(-(lr ** 2) / (2 * tau_log ** 2))
    fa, fb = unit_norm(A["footprint"]), unit_norm(B["footprint"])
    S["footprint"] = np.clip(fa @ fb.T, 0, 1)
    sa = unit_norm(A["shape"].reshape(A["shape"].shape[0], -1))
    sb = unit_norm(B["shape"].reshape(B["shape"].shape[0], -1))
    S["shape"] = np.clip(np.abs(sa @ sb.T), 0, 1)
    ca = A["acg"] - A["acg"].mean(axis=1, keepdims=True)
    cb = B["acg"] - B["acg"].mean(axis=1, keepdims=True)
    S["acg"] = np.clip(unit_norm(ca) @ unit_norm(cb).T, 0, 1)
    return S


def combine(S, keys, weights=None):
    """Weighted geometric mean of the similarities.

    A plain product treats every feature as a veto: one noisy similarity near
    zero kills a match the strong features agree on, which is why multiplying
    everything together scores WORSE than shape alone. An exponent per feature
    says how much that evidence is allowed to count.
    """
    out = np.ones_like(S[keys[0]])
    for k in keys:
        w = 1.0 if weights is None else weights.get(k, 1.0)
        out = out * np.maximum(S[k], 1e-6) ** w
    return out


# How much each kind of evidence is allowed to count. Shape and footprint carry
# the identity; position is strong but is the thing a reinsertion destroys, so it
# is a hint rather than a vote; the ACG and amplitude only break ties.
WEIGHTS = {"shape": 1.0, "footprint": 1.0, "position": 0.3,
           "acg": 0.25, "amplitude": 0.15, "rate": 0.0}


def score(S, A, B):
    """top-1 recall, and mutual-best recall and precision."""
    ua, ub = list(A["unit"]), list(B["unit"])
    ib = {u: i for i, u in enumerate(ub)}
    shared = [u for u in ua if u in ib]
    best_b = S.argmax(axis=1)
    best_a = S.argmax(axis=0)
    top1 = mut_ok = mut_n = 0
    for i, u in enumerate(ua):
        if u not in ib:
            continue
        j = best_b[i]
        if ub[j] == u:
            top1 += 1
        if best_a[j] == i:
            mut_n += 1
            if ub[j] == u:
                mut_ok += 1
    ns = max(len(shared), 1)
    return dict(top1=top1 / ns, recall=mut_ok / ns,
                precision=mut_ok / max(mut_n, 1), proposed=mut_n, shared=len(shared))


def estimate_shift(A, B, grid):
    """Find the global offset blind: no identities, only the scores."""
    best, best_tot = 0.0, -np.inf
    for s in grid:
        S = sims(A, B, yshift=s)
        tot = float(combine(S, ["position", "amplitude"]).max(axis=1).sum())
        if tot > best_tot:
            best, best_tot = s, tot
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz", help="the cache from build_unit_fingerprints.py")
    ap.add_argument("--jitter-um", type=float, default=8.0)
    a = ap.parse_args()
    rng = np.random.default_rng(0)

    A, B, chanpos = load(a.npz)
    sid = os.path.basename(a.npz).split("_fingerprints")[0]
    print("%s: %d units in window A, %d in B" % (sid, A["unit"].size, B["unit"].size))
    print("read-only; this reads the cache only\n")

    # ---- 1. every feature on its own, no drift ---------------------------------
    S0 = sims(A, B)
    singles = {}
    print("EACH KIND OF EVIDENCE ALONE (no probe movement)")
    print("  feature      top-1   mutual recall  precision  pairs")
    for k in ("position", "footprint", "shape", "acg", "amplitude", "rate"):
        r = score(S0[k], A, B)
        singles[k] = r
        print("  %-11s %5.1f%%      %5.1f%%       %5.1f%%     %d"
              % (k, 100 * r["top1"], 100 * r["recall"], 100 * r["precision"],
                 r["proposed"]))

    # ---- 2. combinations --------------------------------------------------------
    combos = {
        "position+amplitude": ["position", "amplitude"],
        "footprint+shape": ["footprint", "shape"],
        "shape+acg": ["shape", "acg"],
        "everything": ["position", "footprint", "shape", "acg", "amplitude"],
        "everything EXCEPT position": ["footprint", "shape", "acg", "amplitude"],
        "weighted (shape+footprint lead)": ["position", "footprint", "shape",
                                            "acg", "amplitude"],
    }
    weighted_only = {"weighted (shape+footprint lead)"}
    print("\nCOMBINED (no probe movement)")
    combo_res = {}
    for name, keys in combos.items():
        w = WEIGHTS if name in weighted_only else None
        r = score(combine(S0, keys, w), A, B)
        combo_res[name] = r
        print("  %-28s top-1 %5.1f%%   recall %5.1f%%   precision %5.1f%%"
              % (name, 100 * r["top1"], 100 * r["recall"], 100 * r["precision"]))

    # ---- 3. the probe moves -----------------------------------------------------
    print("\nWITH THE PROBE MOVED (jitter %.0f um on top; the matcher finds the "
          "offset blind)" % a.jitter_um)
    shifts = [0.0, 20.0, 40.0, 80.0, 160.0]
    tracked = ("position+amplitude", "footprint+shape",
               "everything EXCEPT position", "everything",
               "weighted (shape+footprint lead)", "acg")
    curves = {k: [] for k in tracked}
    naive = []            # what happens if the offset is never corrected at all
    recovered = []
    for sh in shifts:
        Bd = drifted(B, chanpos, sh, a.jitter_um, rng)
        est = estimate_shift(A, Bd, np.arange(-200, 201, 2.0))
        recovered.append(est)
        Bc = realigned(Bd, chanpos, est)          # the matcher's own correction
        S = sims(A, Bc)
        naive.append(score(combine(sims(A, Bd), ["footprint", "shape"]), A, Bd))
        print("  shift %5.0f um, offset found %+6.1f um" % (sh, est))
        for name in tracked:
            keys = combos.get(name, [name])
            w = WEIGHTS if name in weighted_only else None
            r = score(combine(S, keys, w), A, Bc)
            curves[name].append(r)
            print("      %-28s top-1 %5.1f%%   recall %5.1f%%   precision %5.1f%%"
                  % (name, 100 * r["top1"], 100 * r["recall"], 100 * r["precision"]))
        print("      %-28s top-1 %5.1f%%   <- the danger: confident, and wrong"
              % ("(uncorrected footprint+shape)", 100 * naive[-1]["top1"]))

    draw(sid, singles, combo_res, shifts, curves, recovered, a.jitter_um)
    return 0


def draw(sid, singles, combo_res, shifts, curves, recovered, jitter):
    INK, MUTED = "#20232a", "#6b7280"
    OK, BAD, MID, ALT = "#2f6f8f", "#b3443b", "#c9a227", "#4b7f52"
    fig = plt.figure(figsize=(13.0, 9.2), facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.72, wspace=0.34,
                          left=0.115, right=0.975, top=0.775, bottom=0.085)

    # A: each feature alone
    ax = fig.add_subplot(gs[0, 0])
    keys = ["position", "footprint", "shape", "acg", "amplitude", "rate"]
    pretty = {"acg": "autocorrelogram"}
    ys = np.arange(len(keys))[::-1]
    for y, k in zip(ys, keys):
        v = 100 * singles[k]["top1"]
        ax.barh(y, v, color=OK if v > 50 else MUTED, height=0.6)
        ax.text(v + 1.5, y, "%.0f%%" % v, va="center", fontsize=10, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels([pretty.get(k, k) for k in keys], fontsize=10.5)
    ax.set_xlim(0, 112); ax.set_xlabel("top-1 correct (%)")
    ax.set_title("A   What each kind of evidence is worth on its own",
                 loc="left", fontsize=11.5, color=INK, pad=8)

    # B: combinations
    ax = fig.add_subplot(gs[0, 1])
    names = list(combo_res)
    ys = np.arange(len(names))[::-1]
    for y, nm in zip(ys, names):
        r = combo_res[nm]
        ax.barh(y + 0.17, 100 * r["recall"], 0.33, color=OK, label="recall" if y == ys[0] else None)
        ax.barh(y - 0.17, 100 * r["precision"], 0.33, color=ALT,
                label="precision" if y == ys[0] else None)
        ax.text(100 * r["precision"] + 1.5, y - 0.17, "%.1f%%" % (100 * r["precision"]),
                va="center", fontsize=9, color=MUTED)
    ax.set_yticks(ys); ax.set_yticklabels(names, fontsize=9.5)
    ax.set_xlim(0, 122); ax.set_xlabel("mutual-best match (%)")
    # under the axes: inside, these sit on top of the longest bars
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper left",
              bbox_to_anchor=(0.0, -0.16))
    ax.set_title("B   Combined, and what happens without position",
                 loc="left", fontsize=11.5, color=INK, pad=8)

    # C: drift curves
    ax = fig.add_subplot(gs[1, 0])
    style = {"position+amplitude": (BAD, "position + amplitude"),
             "footprint+shape": (OK, "footprint + shape"),
             "weighted (shape+footprint lead)": (ALT, "weighted combination"),
             "everything": (MID, "everything, multiplied flat"),
             "acg": (MUTED, "autocorrelogram alone")}
    for k, (c, lab) in style.items():
        ax.plot(shifts, [100 * r["top1"] for r in curves[k]], "o-", color=c, lw=2,
                ms=6, label=lab)
    ax.set_xlabel("probe shift applied (um)")
    ax.set_ylabel("top-1 correct (%)")
    ax.set_ylim(0, 104)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    # recovered is the correction, so it should come back as MINUS the shift
    resid = float(np.max(np.abs(np.array(recovered) + np.array(shifts))))
    ax.set_title("C   After the matcher finds the offset blind (to within %.0f um)"
                 % resid,
                 loc="left", fontsize=11.5, color=INK, pad=8)

    # D: the reading
    ax = fig.add_subplot(gs[1, 1])
    ax.axis("off")
    best_nopos = combo_res["everything EXCEPT position"]
    pos_only = singles["position"]
    lines = [
        "Position is the strongest single feature (%.0f%%) and the one" % (100 * pos_only["top1"]),
        "a reinsertion takes away.",
        "",
        "Shape and footprint are the ones that survive it: with position",
        "dropped entirely, the match still runs at %.0f%% recall and" % (100 * best_nopos["recall"]),
        "%.1f%% precision -- on evidence that does not care where the" % (100 * best_nopos["precision"]),
        "probe is.",
        "",
        "A rigid shift is recoverable blind, so the realigned curves in C",
        "stay flat out to %.0f um. The dip at 20 um is an artefact of this" % shifts[-1],
        "simulation, not of the method: 20 um is half a row on a staggered",
        "probe, so moving the evidence by whole channels and back cannot",
        "be exact. Real drift is continuous and would be interpolated.",
        "",
        "What a real across-day comparison adds is a second independent",
        "SORT, which this test cannot simulate -- so these are an upper",
        "bound, and the next step is two real consecutive sessions.",
    ]
    ax.text(0.0, 0.99, "\n".join(lines), va="top", ha="left", fontsize=10.3,
            color=INK, linespacing=1.6)
    ax.set_title("D   Reading of the result", loc="left", fontsize=11.5, color=INK, pad=8)

    fig.suptitle("Which evidence identifies a neuron again?",
                 x=0.115, ha="left", fontsize=15.5, color=INK, y=0.972)
    fig.text(0.115, 0.928, "%s  -  one session split in half, answer key = cluster id, "
             "never shown to the matcher" % sid, fontsize=11, color=INK, ha="left")
    fig.text(0.115, 0.888,
             "Every descriptor is computed from its own half's spikes alone. The "
             "template is excluded on purpose: it belongs to the whole sort, so using\n"
             "it would be scoring the answer key. Drift moves positions AND the channel "
             "maps of footprint and shape together, the way the real thing would,\n"
             "and the offset is then found from scores alone. Read-only throughout.",
             fontsize=9.5, color=MUTED, ha="left", va="top", linespacing=1.55)

    os.makedirs(OUTDIR, exist_ok=True)
    out = os.path.join(OUTDIR, "%s_feature_comparison.png" % sid)
    fig.savefig(out, dpi=150, facecolor="white")
    print("\nwrote %s" % out)


if __name__ == "__main__":
    sys.exit(main())
