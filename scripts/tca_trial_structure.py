# -*- coding: utf-8 -*-
"""Tensor component analysis of single trials: neurons x time x trials.

    python scripts/tca_trial_structure.py 20260923_105129 \
        --synced Z:\\Gil\\Shamir_1\\20260923_105129.rec\\20260923_105129.kilosort\\synced

WHY A TENSOR AND NOT PCA

PCA was run on trial-AVERAGED profiles, so it had one number per neuron per
time bin and nothing else. Averaging destroyed the only axis that carries the
behaviour: the trial. A tensor keeps it. CP decomposition writes

    rate[neuron, time, trial]  ~  sum_r  w[neuron,r] * f[time,r] * s[trial,r]

so each component r is a GROUP OF NEURONS (w) that share a TIME COURSE (f),
switched up and down from trial to trial by one number (s). That trial weight
is the thing to correlate with waiting time, with trial number, with outcome.
Nothing here imposes groups: a neuron can load on several components, and the
decomposition is a rank-R fit, not a partition.

THE UNEQUAL-LENGTH PROBLEM, AND THE TWO ANSWERS FITTED HERE

A tensor is rectangular: bin k has to mean the same thing in every trial. But
the wait at the side port runs from 0 to 14 s and that variation is the whole
point. The two alignments below fail in OPPOSITE directions, which is why both
are fitted and compared.

  --align warp   Piecewise linear warping between behavioural anchors. Each
                 interval between consecutive events is stretched onto a fixed
                 number of bins, so side poke -> leaving always occupies 40
                 bins whether it lasted 1 s or 12 s. Nothing is discarded and
                 no spike is counted twice. But absolute time is gone: a cell
                 that ramps at a fixed rate in seconds looks the same in short
                 and long trials (a real effect hidden), and a cell with a
                 fixed latency has its peak slide with waiting time (a fake
                 effect created). Warping can only INVENT a waiting-time
                 dependence.
  --align abs    Absolute time from the side poke, with everything after that
                 trial's own leaving marked MISSING and skipped by the fit.
                 Real seconds throughout, every trial kept. But the late bins
                 rest on fewer and fewer trials, and the missingness is itself
                 a function of waiting time, so the fit is pulled towards the
                 long trials. Masking can only DILUTE a real dependence.

  --align approach
                 Real seconds around the CENTRE POKE, ending at that trial's
                 own side poke. No warping is needed here at all: at the
                 median the three epochs before the port last 0.30 s, a
                 fixed 0.362 s and 0.39 s, so a rectangle in real time
                 already fits them. This is the half of the trial that
                 warping never had to touch, and squeezing it was a cost
                 paid for nothing.
  --align leave  Real seconds around LEAVING, with the bins before that
                 trial's own side poke masked. The necessary companion to
                 `abs`: a population counting down to the decision is sharp
                 here and smeared under `abs`, one clocked from arrival is
                 the reverse. That is a question about ALIGNMENT, and no
                 amount of warping can answer it.

A component whose trial weights track waiting time under both alignments is
believable. One that appears only under `warp` is the alignment talking.

DRIFT, AND WHY IT IS DIVIDED OUT RATHER THAN SUBTRACTED

Units fade and grow over a session, and the first fits of this session spent
a third of their components separating cells that fade from cells that grow
-- at rank 4, two of the four were the same wait plateau with drift -0.92 and
+0.88. Regressing the session clock out of the trial weights AFTERWARDS does
not help with that: by then the components have already been built around it.
`--detrend` removes it BEFORE the fit. It cannot be subtracted -- the tensor
and the fit are both non-negative -- so what is divided out is each unit's
slow change in LEVEL: its mean height per trial, smoothed over --detrend_win
trials, relative to its own median. The shape inside a trial is untouched.
The cost is real and is not hidden: waiting time itself drifts here, so the
slow part of any wait effect goes out with the electrode. The detrended fit
and the partial correlation are two views of one confound, not a fix.

PREPROCESSING, ALL OF IT

1. Smoothing happens in REAL time, before any warping: spikes go into a 5 ms
   grid, divided by the bin width to give sp/s, and smoothed with a Gaussian
   of sigma --smooth (default 100 ms). Only then is the smooth curve RESAMPLED
   at the warped bin centres. Smoothing after warping would apply a kernel of
   a different real width on every trial.
2. Square root of the rate. Single-trial counts are Poisson, so a 40 sp/s unit
   carries forty times the variance of a 1 sp/s unit and a least-squares fit
   would spend all its components on the fast cells. sqrt is the Poisson
   variance-stabilising transform and keeps the tensor non-negative.
3. Each neuron divided by its own RMS over the whole tensor -- ONE scalar per
   neuron. No mean is subtracted, from anything. Centring would remove the
   condition-independent background, which is a component the decomposition
   should be allowed to find and report for itself.
4. The fit is NON-NEGATIVE (HALS). The tensor is non-negative, so the factors
   can be too, and non-negative components add rather than cancel: a time
   course is a bump and a trial weight is "how much of it this trial got",
   instead of a pair of large components that nearly annihilate.

MISSING DATA IS REAL HERE, NOT A CONVENIENCE

Three things are missing rather than zero, and all three go in the mask:
trials the curator marked a unit absent for, the bins after leaving under
`--align abs`, and the held-out entries of the cross-validation. The fit
imputes them from the current model each iteration (EM) instead of fitting
them as silence.

CHOOSING THE RANK

Three curves, printed and plotted: fit to the observed entries, cross-
validated R^2 on 10% of entries held out at random, and SIMILARITY between
random restarts (components matched by the product of the three cosine
similarities, Hungarian assignment). Fit always rises with R and is not a
criterion. The rank to trust is where held-out R^2 peaks AND restarts still
agree -- a rank whose restarts disagree is not a decomposition, it is one of
many equally good ones.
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
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")

from screen_task_modulation import build, load_selection          # noqa: E402
from plot_wait_rasters import read_spikes                         # noqa: E402

FINE = 0.005                  # the grid the rate is smoothed on, seconds
COL = {"rewarded": "#6a3d9a", "catch-correct": "#1f78b4", "error": "#e31a1c"}

# The warped axis. Every segment runs between two behavioural anchors (or an
# anchor and a fixed offset from it), they tile the trial without overlapping,
# and the bin counts are chosen so a bin is roughly 40-50 ms of real time at
# the MEDIAN duration of its segment -- except the wait, where 40 bins over a
# median 4.4 s is 110 ms and the compression is the point.
SEGS = [
    dict(label="pre",   a=("centre_poke", -0.5), b=("centre_poke", 0.0), n=10),
    dict(label="poke",  a=("centre_poke", 0.0),  b=("cue_start", 0.0),   n=6),
    dict(label="cue",   a=("cue_start", 0.0),    b=("cue_end", 0.0),     n=8),
    dict(label="move",  a=("cue_end", 0.0),      b=("side_poke", 0.0),   n=10),
    dict(label="wait",  a=("side_poke", 0.0),    b=("leaving", 0.0),     n=40),
    dict(label="post",  a=("leaving", 0.0),      b=("leaving", 0.5),     n=10),
]
CHAIN = ["centre_poke", "cue_start", "cue_end", "side_poke", "leaving"]

# The real-time alignments. Each is a window in SECONDS around one event.
# `valid` is the part of that window the trial actually covers -- outside it
# the entries are MISSING, not zero, exactly as the post-leaving bins already
# were. Nothing here is stretched.
ALIGN = {
    "abs":      dict(anchor="side_poke", lo=-0.5, hi=8.0,
                     col="t_from_side_poke", nice="s from the side poke",
                     valid=(None, ("leaving", 0.0))),
    "approach": dict(anchor="centre_poke", lo=-0.5, hi=1.5,
                     col="t_from_centre_poke", nice="s from the centre poke",
                     valid=(None, ("side_poke", 0.0))),
    "leave":    dict(anchor="leaving", lo=-8.0, hi=0.5,
                     col="t_from_leaving", nice="s from leaving the port",
                     valid=(("side_poke", 0.0), None)),
}


# ----------------------------------------------------------------- the fit

def kr(P, Q):
    """Khatri-Rao: column r is the outer product of P[:,r] and Q[:,r]."""
    return (P[:, None, :] * Q[None, :, :]).reshape(-1, P.shape[1])


def rebuild(F):
    """The rank-R model as a full tensor."""
    A, B, C = F
    return np.einsum("ir,jr,kr->ijk", A, B, C)


def unfold(X, n):
    return np.moveaxis(X, n, 0).reshape(X.shape[n], -1)


def normalise(F):
    """Unit-norm every factor, return the component magnitudes, sort by them."""
    lam = np.ones(F[0].shape[1])
    G = []
    for A in F:
        nrm = np.linalg.norm(A, axis=0)
        nrm[nrm <= 0] = 1.0
        lam = lam * nrm
        G.append(A / nrm)
    o = np.argsort(-lam)
    return [A[:, o] for A in G], lam[o]


def cp_hals(X, M, R, rng, n_iter=300, tol=1e-7):
    """Non-negative CP by HALS, with EM imputation of the masked entries.

    X is the tensor, M the boolean mask of OBSERVED entries. Masked entries
    never enter the normal equations: each sweep replaces them with the
    current model's own prediction, which is the EM step for least squares
    with missing data, then one HALS pass updates every factor.
    """
    F = [np.abs(rng.rand(d, R)) + 1e-3 for d in X.shape]
    Xo = np.where(M, X, 0.0)
    nrm_obs = np.linalg.norm(Xo[M])
    prev = np.inf
    for it in range(n_iter):
        rec = rebuild(F)
        Y = np.where(M, X, rec)
        for n in range(3):
            o = [k for k in range(3) if k != n]
            Z = kr(F[o[0]], F[o[1]])
            Bn = unfold(Y, n) @ Z
            G = Z.T @ Z
            A = F[n]
            for r in range(R):
                g = G[r, r]
                if g <= 1e-12:
                    continue
                A[:, r] = np.maximum(A[:, r] + (Bn[:, r] - A @ G[:, r]) / g,
                                     1e-10)
        err = np.linalg.norm((X - rebuild(F))[M]) / max(nrm_obs, 1e-12)
        if prev - err < tol:
            break
        prev = err
    return F, err


def partial_spearman(x, y, z):
    """Spearman of x and y with z regressed out of both, on ranks.

    Needed because waiting time DRIFTS through a session, and so does almost
    any slowly-changing neural signal. A raw correlation between a trial
    weight and waiting time can be entirely explained by both of them sliding
    in the same direction over two hours, which is a statement about the clock
    and not about the behaviour.
    """
    from scipy.stats import rankdata, t as tdist
    R = np.column_stack([rankdata(x), rankdata(y), rankdata(z)]).astype(float)
    R = R - R.mean(axis=0)
    rz = R[:, 2] / max(np.linalg.norm(R[:, 2]), 1e-12)
    a = R[:, 0] - rz * (R[:, 0] @ rz)
    b = R[:, 1] - rz * (R[:, 1] @ rz)
    r = float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))
    n = len(x)
    if n <= 4 or abs(r) >= 1.0:
        return r, np.nan
    ts = r * np.sqrt((n - 3) / max(1.0 - r * r, 1e-12))
    return r, float(2.0 * tdist.sf(abs(ts), n - 3))


def similarity(F1, F2):
    """How much two fits agree: matched components, product of three cosines."""
    R = F1[0].shape[1]
    S = np.ones((R, R))
    for A, B in zip(F1, F2):
        a = A / np.maximum(np.linalg.norm(A, axis=0), 1e-12)
        b = B / np.maximum(np.linalg.norm(B, axis=0), 1e-12)
        S = S * np.clip(a.T @ b, 0.0, None)
    r, c = linear_sum_assignment(-S)
    return float(S[r, c].mean())


def fit_best(X, M, R, rng, n_restart, n_iter):
    """n_restart random inits; return the best fit and the mean agreement."""
    runs = []
    for _ in range(n_restart):
        F, e = cp_hals(X, M, R, rng, n_iter=n_iter)
        runs.append((e, F))
    runs.sort(key=lambda z: z[0])
    best = runs[0]
    sims = [similarity(best[1], F) for _e, F in runs[1:]]
    return best[1], best[0], (float(np.mean(sims)) if sims else np.nan)


def make_folds(shape, n_folds, seed):
    """Fixed hold-out sets, drawn ONCE and reused at every rank.

    Drawing a fresh random hold-out per rank makes the cross-validation curve
    noisy in a way that looks like structure: the first version of this
    gained +0.029 from rank 7 to 8 and +0.007 from 8 to 9 purely because
    those two ranks were scored on different entries, and the argmax of that
    curve picked the rank. The same entries must be hidden at every rank or
    the ranks are not comparable.
    """
    g = np.random.RandomState(seed).randint(0, 10, size=shape)
    return [g == f for f in range(n_folds)]


def cv_r2(X, M, R, folds, seed, n_iter):
    """Mean and spread of R^2 over the fixed hold-out folds."""
    out = []
    for i, hold in enumerate(folds):
        h = M & hold
        if not h.any():
            continue
        F, _e = cp_hals(X, M & ~h, R, np.random.RandomState(seed + 31 * i),
                        n_iter=n_iter)
        y, p = X[h], rebuild(F)[h]
        out.append(1.0 - np.sum((y - p) ** 2)
                   / max(np.sum((y - y.mean()) ** 2), 1e-12))
    if not out:
        return np.nan, np.nan
    return float(np.mean(out)), float(np.std(out))


# ------------------------------------------------------------- the tensor

def per_trial_spikes(sp, u, n_trials):
    """unit u's spikes bucketed by trial row, as a list of arrays."""
    idx, st = sp[u]
    o = np.argsort(idx, kind="stable")
    idx, st = idx[o], st[o]
    edge = np.searchsorted(idx, np.arange(n_trials + 1))
    return [st[edge[k]:edge[k + 1]] for k in range(n_trials)]


def warp_times(anchors, t):
    """The absolute times, inside trial t, that the warped bins sample."""
    out, bounds = [], [0]
    for s in SEGS:
        t0 = anchors[s["a"][0]][t] + s["a"][1]
        t1 = anchors[s["b"][0]][t] + s["b"][1]
        if not (t1 > t0):
            return None, None
        out.append(t0 + (np.arange(s["n"]) + 0.5) / s["n"] * (t1 - t0))
        bounds.append(bounds[-1] + s["n"])
    return np.concatenate(out), bounds


def window(args):
    """The real-time window for this alignment: (from, to) in seconds.

    The per-alignment defaults live in ALIGN; --abs_from / --abs_to override
    them when given, so an old invocation that spelled the wait window out
    still means exactly what it meant before.
    """
    cfg = ALIGN[args.align]
    lo = cfg["lo"] if args.abs_from is None else args.abs_from
    hi = cfg["hi"] if args.abs_to is None else args.abs_to
    return lo, hi


def detrend_gain(X, M, win):
    """Each unit's slow change in LEVEL across the session, as a gain to divide.

    Not a subtraction: the tensor is non-negative and so is the fit. For each
    unit, its mean height on each trial is smoothed across trials with a
    Gaussian of `win` trials (missing trials skipped, not treated as zero),
    and the result is expressed relative to that unit's own median level.
    Dividing by it leaves the shape within a trial untouched and takes out
    only how big the unit is that far into the session.
    """
    nU, _nB, nK = X.shape
    g = np.ones((nU, nK))
    for i in range(nU):
        lv = np.full(nK, np.nan)
        for k in range(nK):
            col = M[i][:, k]
            if col.any():
                lv[k] = X[i][col, k].mean()
        ok = np.isfinite(lv)
        if ok.sum() < 10:
            continue
        # normalised convolution: smooth the values and the mask together, so
        # a trial the unit was absent for neither contributes nor leaves a dip
        num = gaussian_filter1d(np.where(ok, lv, 0.0), win, mode="nearest")
        den = gaussian_filter1d(ok.astype(float), win, mode="nearest")
        sm = num / np.maximum(den, 1e-12)
        med = np.median(sm[ok])
        if med <= 0:
            continue
        g[i] = np.clip(sm / med, 0.2, 5.0)
    return g


def build_tensor(sp, unit_ids, tid, anchors, keep, used, args):
    """(neurons, time, trials) of sqrt rate, plus the observed-entry mask."""
    tpos = {int(t): i for i, t in enumerate(tid)}
    nU, nK = len(unit_ids), len(used)
    buckets = {u: per_trial_spikes(sp, u, len(tid)) for u in unit_ids}
    sig = args.smooth / FINE

    if args.align == "warp":
        nB = sum(s["n"] for s in SEGS)
        taxis = None
    else:
        cfg = ALIGN[args.align]
        w0, w1 = window(args)
        nB = int(round((w1 - w0) / args.abs_bin))
        taxis = w0 + (np.arange(nB) + 0.5) * args.abs_bin

    X = np.zeros((nU, nB, nK))
    M = np.ones((nU, nB, nK), dtype=bool)
    bounds = None
    for k, t in enumerate(used):
        row = tpos[int(t)]
        if args.align == "warp":
            samp, bounds = warp_times(anchors, t)
            lo, hi = samp[0], samp[-1]
        else:
            samp = anchors[cfg["anchor"]][t] + taxis
            lo, hi = samp[0], samp[-1]
            # outside this trial's own interval there is no trial to measure
            a0, a1 = cfg["valid"]
            if a0 is not None:
                M[:, samp < anchors[a0[0]][t] + a0[1], k] = False
            if a1 is not None:
                M[:, samp > anchors[a1[0]][t] + a1[1], k] = False
        pad = 5.0 * args.smooth
        edges = np.arange(lo - pad, hi + pad + FINE, FINE)
        ctr = edges[:-1] + FINE / 2.0
        for i, u in enumerate(unit_ids):
            s = buckets[u][row]
            h, _ = np.histogram(s, bins=edges)
            r = gaussian_filter1d(h / FINE, sigma=sig, mode="nearest")
            X[i, :, k] = np.interp(samp, ctr, r)
            if not keep[row, i]:
                M[i, :, k] = False        # the curator marked it absent here
    X = np.sqrt(np.maximum(X, 0.0))
    if args.detrend:
        g = detrend_gain(X, M, args.detrend_win)
        swing = np.array([g[i].max() / max(g[i].min(), 1e-12)
                          for i in range(nU)])
        print("   detrended: each unit divided by its own slow level "
              "(sigma %d trials).  the level swings by a factor of %.2f "
              "for the median unit, %.2f for the worst"
              % (args.detrend_win, np.median(swing), swing.max()))
        X = X / g[:, None, :]
    # one scalar per neuron: no centring, nothing per-bin
    rms = np.array([np.sqrt(np.mean(X[i][M[i]] ** 2)) if M[i].any() else 1.0
                    for i in range(nU)])
    rms[rms <= 0] = 1.0
    X = X / rms[:, None, None]
    return X, M, bounds, taxis, rms


# -------------------------------------------------------------- the figure

def draw(F, lam, diag, unit_ids, used, wait, cls, bounds, taxis, args, sid):
    R = F[0].shape[1]
    nshow = min(R, args.show)
    fig = plt.figure(figsize=(16.5, 2.5 + 2.1 * nshow))
    gs = GridSpec(nshow + 1, 4, figure=fig, height_ratios=[1.25] + [1] * nshow,
                  hspace=0.62, wspace=0.28, left=0.055, right=0.985,
                  top=0.9, bottom=0.06)

    # ---- rank selection
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(diag["R"], diag["fit"], "o-", color="#444", label="fit (observed)")
    ax.errorbar(diag["R"], diag["cv"], yerr=diag["cv_sd"], fmt="s-",
                color="#e31a1c", ms=4, lw=1.2, capsize=2,
                label="held-out $R^2$")
    ax.axvline(R, color="#1f78b4", lw=1, ls="--")
    ax.set_xlabel("rank R"); ax.set_ylabel("variance explained")
    ax.legend(fontsize=7, frameon=False); ax.set_title("how many components",
                                                       fontsize=9)
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(diag["R"], diag["sim"], "o-", color="#33a02c")
    ax.axvline(R, color="#1f78b4", lw=1, ls="--")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("rank R"); ax.set_ylabel("agreement between restarts")
    ax.set_title("do random restarts find the same thing", fontsize=9)
    ax = fig.add_subplot(gs[0, 2])
    ax.bar(np.arange(R) + 1, lam, color="#555")
    ax.set_xlabel("component"); ax.set_ylabel("magnitude")
    ax.set_title("component size", fontsize=9)
    ax = fig.add_subplot(gs[0, 3])
    for c in ("rewarded", "catch-correct", "error"):
        m = np.array([cls[t] == c for t in used])
        if m.any():
            ax.hist(wait[m], bins=np.linspace(0, wait.max(), 31),
                    color=COL[c], alpha=0.75, label=c)
    ax.legend(fontsize=7, frameon=False)
    ax.set_xlabel("waiting time (s)"); ax.set_ylabel("trials")
    ax.set_title("what the trial weights are tested against", fontsize=9)

    W, Tf, S = F
    tri = np.arange(len(used))
    for r in range(nshow):
        # neurons
        ax = fig.add_subplot(gs[r + 1, 0])
        o = np.argsort(-W[:, r])
        ax.bar(np.arange(len(unit_ids)), W[o, r], width=1.0, color="#333")
        ax.set_xlim(-0.5, len(unit_ids) - 0.5)
        ax.set_ylabel("comp %d" % (r + 1), fontsize=10)
        if r == 0:
            ax.set_title("neuron weights (sorted)", fontsize=9)
        if r == nshow - 1:
            ax.set_xlabel("units, ranked")
        top = ", ".join(str(unit_ids[j]) for j in o[:6])
        ax.text(0.98, 0.92, top, transform=ax.transAxes, ha="right",
                va="top", fontsize=6.5, color="#777")

        # time course
        ax = fig.add_subplot(gs[r + 1, 1])
        if args.align == "warp":
            ax.plot(np.arange(len(Tf)), Tf[:, r], color="#1f78b4")
            for b in bounds[1:-1]:
                ax.axvline(b - 0.5, color="#bbb", lw=0.8)
            ax.set_xticks([(bounds[i] + bounds[i + 1]) / 2.0 - 0.5
                           for i in range(len(SEGS))])
            ax.set_xticklabels([s["label"] for s in SEGS], fontsize=6.5)
            ax.set_xlim(-0.5, len(Tf) - 0.5)
        else:
            ax.plot(taxis, Tf[:, r], color="#1f78b4")
            ax.axvline(0, color="#bbb", lw=0.8)
            if r == nshow - 1:
                ax.set_xlabel(ALIGN[args.align]["nice"])
        ax.axhline(0, color="#ddd", lw=0.6)
        if r == 0:
            ax.set_title("time course", fontsize=9)

        # trial weights over the session
        ax = fig.add_subplot(gs[r + 1, 2])
        for c in ("rewarded", "catch-correct", "error"):
            m = np.array([cls[t] == c for t in used])
            if m.any():
                ax.plot(tri[m], S[m, r], ".", ms=3.5, color=COL[c], label=c)
        ax.set_xlim(-2, len(used) + 2)
        ax.set_ylim(-0.02 * S[:, r].max(), 1.30 * S[:, r].max())
        if r == 0:
            ax.set_title("trial weight through the session", fontsize=9)
        if r == nshow - 1:
            ax.set_xlabel("trial, in order")
        rho, p = spearmanr(tri, S[:, r])
        ax.text(0.02, 0.95, "drift rho %+.2f  p %.2g" % (rho, p),
                transform=ax.transAxes, fontsize=7.5, va="top",
                color=("#e31a1c" if p < 0.05 else "#555"))

        # trial weight against waiting time
        ax = fig.add_subplot(gs[r + 1, 3])
        for c in ("rewarded", "catch-correct", "error"):
            m = np.array([cls[t] == c for t in used])
            if m.any():
                ax.plot(wait[m], S[m, r], ".", ms=3.5, color=COL[c])
        rho, p = spearmanr(wait, S[:, r])
        pr, pp = partial_spearman(wait, S[:, r], tri)
        ax.set_ylim(-0.02 * S[:, r].max(), 1.38 * S[:, r].max())
        ax.text(0.02, 0.97, "raw rho %+.2f  p %.2g" % (rho, p),
                transform=ax.transAxes, fontsize=7.5, va="top",
                color=("#e31a1c" if p < 0.05 else "#555"))
        ax.text(0.02, 0.84, "drift removed %+.2f  p %.2g" % (pr, pp),
                transform=ax.transAxes, fontsize=7.5, va="top",
                color=("#e31a1c" if pp < 0.05 else "#555"))
        if r == 0:
            ax.set_title("trial weight vs waiting time", fontsize=9)
        if r == nshow - 1:
            ax.set_xlabel("waiting time (s)")

    fig.suptitle("%s   TCA, align=%s   %d units x %d bins x %d trials   "
                 "rank %d, fit %.3f   sqrt rate, per-neuron RMS, no centring%s"
                 % (sid, args.align, len(unit_ids), F[1].shape[0], len(used),
                    R, diag["chosen_fit"],
                    ", drift divided out before the fit" if args.detrend
                    else ""), fontsize=10)
    return fig


# ------------------------------------------------------------------- main

def prepare(args):
    """Everything up to the tensor: units, trials, spikes, X and its mask.

    Pulled out of main() so that a second script can rebuild the EXACT same
    tensor the fit saw. A figure that re-implements the selection rules is a
    figure that can quietly disagree with the result it claims to explain.
    """
    sid, sdir = args.session_id, args.synced
    csv = args.csv or os.path.join(OUT, "modulation_%s.csv" % sid)
    d = pd.read_csv(csv)
    resp = sorted(int(u) for u in d[d.unit_modulated].unit_id.unique())
    print("%s: %d responsive units" % (sid, len(resp)))

    trials, units, tt, tid, anchors, base, cls, trial_epoch = build(sdir, args)
    good = units[units.quality_label.astype(str) == args.label]
    all_ids = [int(u) for u in good.unit_id.values]
    keep_all, _restricted = load_selection(sdir, tid, all_ids,
                                           args.ignore_selection)
    kcol = {u: keep_all[:, j] for j, u in enumerate(all_ids)}
    unit_ids = [u for u in resp if u in kcol]
    keep = np.column_stack([kcol[u] for u in unit_ids])

    # trials: the rat must have left on its own, every anchor must exist, and
    # the wait must be long enough that 40 bins across it mean something
    have = {k: set(v) for k, v in anchors.items()}
    used, dropped_short = [], 0
    for t in tid:
        if not all(t in have[k] for k in CHAIN):
            continue
        w = anchors["leaving"][t] - anchors["side_poke"][t]
        if w < args.min_wait:
            dropped_short += 1
            continue
        if any(anchors[CHAIN[i + 1]][t] <= anchors[CHAIN[i]][t]
               for i in range(len(CHAIN) - 1)):
            continue
        used.append(int(t))
    wait = np.array([anchors["leaving"][t] - anchors["side_poke"][t]
                     for t in used])
    print("   trials: %d with the whole chain and a wait >= %.2f s "
          "(%d dropped as too short)" % (len(used), args.min_wait,
                                         dropped_short))
    print("   waiting time: median %.2f s, range %.2f-%.2f"
          % (np.median(wait), wait.min(), wait.max()))

    sp, _tot = read_spikes(os.path.join(sdir, "spikes.parquet"), unit_ids, tid)
    X, M, bounds, taxis, rms = build_tensor(sp, unit_ids, tid, anchors, keep,
                                            used, args)
    print("   tensor %d x %d x %d, %.1f%% of entries observed"
          % (X.shape[0], X.shape[1], X.shape[2], 100.0 * M.mean()))
    return dict(X=X, M=M, bounds=bounds, taxis=taxis, rms=rms, sp=sp,
                unit_ids=unit_ids, keep=keep, used=used, wait=wait, cls=cls,
                anchors=anchors, tid=tid, trials=trials, units=units)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session_id")
    ap.add_argument("--synced", required=True)
    ap.add_argument("--csv", default="")
    ap.add_argument("--label", default="good")
    ap.add_argument("--base_from", type=float, default=-2.0)
    ap.add_argument("--align", choices=["warp"] + sorted(ALIGN),
                    default="warp")
    ap.add_argument("--smooth", type=float, default=0.100)
    ap.add_argument("--min_wait", type=float, default=0.5,
                    help="a 40-bin warp of a 0.1 s wait is not a measurement")
    ap.add_argument("--abs_from", type=float, default=None,
                    help="override the window start; the default is the one "
                         "that belongs to --align")
    ap.add_argument("--abs_to", type=float, default=None,
                    help="override the window end")
    ap.add_argument("--detrend", action="store_true",
                    help="divide out each unit's slow change in level BEFORE "
                         "fitting, so components are not spent on drift")
    ap.add_argument("--detrend_win", type=float, default=25.0,
                    help="sigma of that smoothing, in trials")
    ap.add_argument("--abs_bin", type=float, default=0.050)
    ap.add_argument("--rmax", type=int, default=8)
    ap.add_argument("--rank", type=int, default=0, help="0 = choose by CV")
    ap.add_argument("--show", type=int, default=6)
    ap.add_argument("--restarts", type=int, default=6)
    ap.add_argument("--iters", type=int, default=250)
    ap.add_argument("--cv_folds", type=int, default=3)
    ap.add_argument("--cv_tol", type=float, default=0.010,
                    help="a rank must buy at least this much held-out R2")
    ap.add_argument("--min_sim", type=float, default=0.80,
                    help="and its restarts must agree at least this well")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ignore_selection", action="store_true")
    ap.add_argument("--tag", default="",
                    help="suffix for the output files, so a fit at a "
                         "different rank does not overwrite another")
    args = ap.parse_args()

    sid = args.session_id + (("_" + args.tag) if args.tag else "")
    rng = np.random.RandomState(args.seed)
    P = prepare(args)
    X, M, bounds, taxis = P["X"], P["M"], P["bounds"], P["taxis"]
    unit_ids, used, wait, cls = (P["unit_ids"], P["used"], P["wait"],
                                 P["cls"])

    # ---- rank
    folds = make_folds(X.shape, args.cv_folds, args.seed + 777)
    diag = {"R": [], "fit": [], "cv": [], "cv_sd": [], "sim": []}
    sweep = range(1, args.rmax + 1) if not args.rank else []
    for R in sweep:
        F, err, sim = fit_best(X, M, R, rng, args.restarts, args.iters)
        cv, sd = cv_r2(X, M, R, folds, args.seed, args.iters)
        diag["R"].append(R)
        diag["fit"].append(1.0 - err ** 2)
        diag["cv"].append(cv)
        diag["cv_sd"].append(sd)
        diag["sim"].append(sim)
        print("   R=%2d  fit %.3f  held-out R2 %.3f +- %.3f  "
              "restart agreement %.2f" % (R, 1.0 - err ** 2, cv, sd, sim))
    # The elbow, not the argmax. Held-out R2 on a tensor this size keeps
    # creeping up for as long as ranks are added, so its maximum is wherever
    # the sweep happened to stop. The rank to take is the last one that still
    # BOUGHT something -- and only while random restarts still agree, because
    # a rank whose restarts disagree is not one decomposition but many.
    if args.rank:
        R = args.rank
        print("   rank %d, given on the command line -- no sweep run" % R)
    else:
        cv = np.array(diag["cv"])
        gain = np.diff(np.concatenate([[0.0], cv]))
        ok = [i for i in range(len(cv))
              if gain[i] >= args.cv_tol and diag["sim"][i] >= args.min_sim]
        R = (1 + max(ok)) if ok else 1
        print("   rank chosen: %d  (last rank that gained >= %.3f held-out R2"
              " with restart agreement >= %.2f)"
              % (R, args.cv_tol, args.min_sim))

    F, err, sim = fit_best(X, M, R, rng, max(args.restarts, 10), args.iters * 2)
    F, lam = normalise(F)
    diag["chosen_fit"] = 1.0 - err ** 2
    print("   final fit %.3f, restart agreement %.2f" % (1.0 - err ** 2, sim))

    tri = np.arange(len(used))
    wd, wdp = spearmanr(tri, wait)
    print("   waiting time itself drifts: rho %+.3f (p %.2g) against trial "
          "number -- every wait correlation below is also reported with that "
          "drift regressed out" % (wd, wdp))
    for r in range(R):
        rho, p = spearmanr(wait, F[2][:, r])
        rho2, p2 = spearmanr(tri, F[2][:, r])
        pr, pp = partial_spearman(wait, F[2][:, r], tri)
        print("   comp %d: wait rho %+.3f (p %.2g)   drift rho %+.3f (p %.2g)"
              "   wait|drift %+.3f (p %.2g)"
              % (r + 1, rho, p, rho2, p2, pr, pp))

    fig = draw(F, lam, diag, unit_ids, used, wait, cls, bounds, taxis,
               args, sid)
    png = os.path.join(OUT, "tca_%s_%s.png" % (sid, args.align))
    fig.savefig(png, dpi=150)
    plt.close(fig)
    print("wrote %s" % png)

    # ---- what came out, as numbers
    pd.DataFrame(dict(unit_id=unit_ids,
                      **{"w%d" % (r + 1): F[0][:, r] for r in range(R)})
                 ).to_csv(os.path.join(OUT, "tca_%s_%s_neurons.csv"
                                       % (sid, args.align)), index=False)
    tf = pd.DataFrame({"f%d" % (r + 1): F[1][:, r] for r in range(R)})
    if args.align == "warp":
        tf.insert(0, "segment", sum(([s["label"]] * s["n"] for s in SEGS), []))
        tf.insert(1, "bin_in_segment",
                  sum((list(range(s["n"])) for s in SEGS), []))
    else:
        tf.insert(0, ALIGN[args.align]["col"], taxis)
    tf.to_csv(os.path.join(OUT, "tca_%s_%s_time.csv" % (sid, args.align)),
              index=False)
    pd.DataFrame(dict(trial_id=used, wait=wait,
                      outcome=[cls[t] for t in used],
                      **{"s%d" % (r + 1): F[2][:, r] for r in range(R)})
                 ).to_csv(os.path.join(OUT, "tca_%s_%s_trials.csv"
                                       % (sid, args.align)), index=False)
    # the factors are unit-norm, so without these the components cannot be
    # put back on the same scale as each other or as the data
    pd.DataFrame(dict(component=np.arange(1, R + 1), magnitude=lam)).to_csv(
        os.path.join(OUT, "tca_%s_%s_lambda.csv" % (sid, args.align)),
        index=False)
    rk = {k: v for k, v in diag.items() if k != "chosen_fit"}
    if not rk["R"]:
        # --rank short-circuits the sweep; an empty table used to be written,
        # which read as "the sweep found nothing" rather than "none was run"
        rk = {"R": [R], "fit": [diag["chosen_fit"]], "cv": [np.nan],
              "cv_sd": [np.nan], "sim": [sim]}
    pd.DataFrame(rk).to_csv(os.path.join(OUT, "tca_%s_%s_rank.csv"
                                         % (sid, args.align)), index=False)
    print("wrote the neuron, trial, magnitude and rank tables beside it")


if __name__ == "__main__":
    main()
