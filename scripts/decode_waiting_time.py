# -*- coding: utf-8 -*-
"""Can the population predict how long the rat is going to wait, and from when?

    python scripts/decode_waiting_time.py 20261117_084903 \
        --synced Z:\\Gil\\Popper\\20261117_084903.rec\\20261117_084903.kilosort\\synced

Ridge regression from the good units' spike counts in a sliding window onto
log10(waiting time), cross-validated, against a label-shuffled null.

TWO THINGS HAVE TO BE RIGHT OR THE ANSWER IS MEANINGLESS
========================================================

1. WHICH TRIALS HAVE A WAITING TIME AT ALL
------------------------------------------
`FeedbackTime` is how long the rat stayed in the side port. On a normal correct
trial the reward valve opens after `FeedbackDelay` (0.5-8 s) and the wait ENDS
BECAUSE THE REWARD ARRIVED -- that number is the task's, not the rat's. Those
trials are censored and must not be regressed on.

The uncensored trials are the ones where no reward could arrive, so the rat left
when it chose to:
  * incorrect choices -- this session runs GUI.CatchError = 1, which forces the
    wait to 20 s on an error;
  * correct choices on a catch trial (CatchTrial = 1), likewise forced to 20 s.

Getting this wrong inverts the result. On the raw give-up set, error trials have
a median wait of 6.54 s and correct trials 1.23 s, which looks like a large
correctness effect; it is an artefact of the correct trials being truncated by
the valve. Within the uncensored set the medians are 6.26 s (correct) and 6.54 s
(error) -- the apparent effect was censoring, not neurons.

2. WHEN YOU ARE ALLOWED TO LOOK
--------------------------------
At a time point after some rats have already left the port, a decoder can score
well by reading out "has this animal gone yet", which is not prediction -- the
departure IS the thing being predicted. So the analysis is restricted to trials
with a wait of at least `--min_wt` seconds, and the scan stops before the
earliest possible departure. Every trial is then in the identical behavioural
state at every analysed time point -- nose in the port, waiting -- and the only
thing that differs is how much longer it will stay.

The unrestricted curve is computed too and drawn dashed, because the gap between
the two is the size of the trap.

MODEL, AND WHY THE SCORE IS R-SQUARED RATHER THAN A CORRELATION
---------------------------------------------------------------
StandardScaler -> PCA (20 components) -> Ridge, alpha chosen per time point by
RidgeCV on the training folds only, 10-fold cross-validation. The PCA step is
not decoration: there are 112 units and about 89 training trials per fold, so
without it the regression is fitting more free parameters than it has data and
the alpha search runs to the ceiling.

The score is held-out R-squared, 1 - SSres/SStot, and NOT the correlation
between pooled predictions and truth. A first version of this used pooled
Pearson r and produced a confident-looking r = -0.45 before the cue, which is
an artefact worth recording. When ridge decides there is no signal it shrinks
to predicting the training mean, so each fold's prediction is just its own
training mean -- and a fold's training mean is pushed DOWN exactly when the
held-out trials it excluded were high. The held-out values and the predictions
are then anti-correlated by construction, with no neural content whatsoever.
R-squared has no such pathology: a shrink-to-mean model scores about 0.

The null re-runs the identical pipeline on shuffled waiting times (alpha held
at the real data's choice, for speed); the band drawn is its 5th-95th
percentile.

OUTPUT
    outputs/waiting_decode_<session>.png
    outputs/waiting_decode_<session>.csv
"""
from __future__ import print_function

import argparse
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats as sstats
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")

WIN_W = 0.40          # width of the counting window
STEP = 0.10           # how far it slides
ALPHAS = np.logspace(-1, 5, 25)
N_FOLDS = 10
N_SHUFFLE = 200
N_PC = 20
SEED = 0


def model(alpha, n_train):
    pcs = int(min(N_PC, n_train - 1))
    est = RidgeCV(alphas=ALPHAS) if alpha is None else Ridge(alpha=alpha)
    return make_pipeline(StandardScaler(), PCA(n_components=pcs,
                                               random_state=SEED), est)


def first_onsets(states, names):
    s = states[states.state_name.isin(names)]
    if not len(s):
        return {}
    s = (s.sort_values(["trial_id", "start_time_in_trial"])
          .drop_duplicates("trial_id", keep="first"))
    return dict(zip(s.trial_id.astype(int), s.start_time_in_trial.astype(float)))


def counts_in_windows(path, unit_ids, tids, onsets, win_centres):
    """X[t, trial, unit] = spikes in the window centred on win_centres[t]."""
    uidx = {u: i for i, u in enumerate(unit_ids)}
    tidx = {t: i for i, t in enumerate(tids)}
    X = np.zeros((len(win_centres), len(tids), len(unit_ids)))
    lo = np.array(win_centres) - WIN_W / 2.0
    hi = np.array(win_centres) + WIN_W / 2.0

    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=2000000,
                                 columns=["unit_id", "trial_id", "spike_time_in_trial"]):
        d = batch.to_pandas()
        d = d[d.unit_id.isin(uidx) & d.trial_id.isin(tidx)]
        if not len(d):
            continue
        u = d.unit_id.map(uidx).to_numpy()
        tr = d.trial_id.to_numpy().astype(int)
        ti = np.array([tidx[t] for t in tr])
        rel = d.spike_time_in_trial.to_numpy() - np.array([onsets[t] for t in tr])
        for k in range(len(win_centres)):
            m = (rel >= lo[k]) & (rel < hi[k])
            if m.any():
                np.add.at(X[k], (ti[m], u[m]), 1)
    return X


def cv_score(X, y, folds, alpha=None):
    """Held-out R-squared. Returns (r2, r, chosen_alpha, predictions)."""
    pred = np.zeros_like(y)
    chosen = []
    for tr, te in folds:
        mdl = model(alpha, len(tr))
        mdl.fit(X[tr], y[tr])
        if alpha is None:
            chosen.append(mdl[-1].alpha_)
        pred[te] = mdl.predict(X[te])
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    r = (float(np.corrcoef(pred, y)[0, 1]) if np.std(pred) > 1e-12 else 0.0)
    a = float(np.median(chosen)) if chosen else alpha
    return r2, r, a, pred


def scan(X, y, centres, label, rng):
    folds = list(KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(X[0]))
    r2s, rs, nulls, alphas, preds = [], [], [], [], []
    for k in range(len(centres)):
        r2, r, a, pred = cv_score(X[k], y, folds)
        r2s.append(r2)
        rs.append(r)
        alphas.append(a)
        preds.append(pred)
        nd = np.empty(N_SHUFFLE)
        for s in range(N_SHUFFLE):
            nd[s] = cv_score(X[k], rng.permutation(y), folds, alpha=a)[0]
        nulls.append(nd)
        p95 = np.percentile(nd, 95)
        print("   %-14s t=%+.2f s  R2=%+.3f (r=%+.3f)  null95=%+.3f  p=%.3f %s"
              % (label, centres[k], r2, r, p95, (nd >= r2).mean(),
                 "*" if r2 > p95 else ""))
    return (np.array(r2s), np.array(rs), np.array(nulls), np.array(alphas), preds)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session_id")
    ap.add_argument("--synced", required=True)
    ap.add_argument("--label", default="good")
    ap.add_argument("--min_wt", type=float, default=3.0,
                    help="keep only trials whose wait lasted at least this long, so "
                         "no trial has departed inside the analysed window")
    args = ap.parse_args()

    sid, sdir = args.session_id, args.synced
    trials = pd.read_parquet(os.path.join(sdir, "trials.parquet"))
    units = pd.read_parquet(os.path.join(sdir, "units.parquet"))
    states = pd.read_parquet(os.path.join(sdir, "state_events.parquet"))

    gave_up = set(states[states.state_name == "skipped_feedback"]
                  .trial_id.astype(int))
    cc = trials.ChoiceCorrect.astype(float)
    ct = trials.CatchTrial.astype(int)
    forced20 = (cc == 0) | ((cc == 1) & (ct == 1))
    sel = (trials.trial_id.astype(int).isin(gave_up) & forced20
           & trials.sync_valid.astype(bool))
    tt = trials[sel].copy()
    tt["wt"] = tt.FeedbackTime.astype(float)
    tt = tt[np.isfinite(tt.wt) & (tt.wt > 0)]
    print("%s: %d uncensored give-up trials (no reward could arrive)" % (sid, len(tt)))

    cue = first_onsets(states, ["stimulus_delivery_min"])
    wait = first_onsets(states, ["rewarded_Lin", "rewarded_Rin",
                                 "unrewarded_Lin", "unrewarded_Rin"])
    tt = tt[tt.trial_id.astype(int).isin(cue) & tt.trial_id.astype(int).isin(wait)]

    good = units[units.quality_label.astype(str) == args.label]
    unit_ids = [int(u) for u in good.unit_id.values]

    keep = tt[tt.wt >= args.min_wt]
    tid_k = keep.trial_id.astype(int).tolist()
    y_k = np.log10(keep.wt.values)
    tid_a = tt.trial_id.astype(int).tolist()
    y_a = np.log10(tt.wt.values)
    print("   restricted set  %d trials, wait >= %.1f s  (%.1f-%.1f s, median %.1f)"
          % (len(tid_k), args.min_wt, keep.wt.min(), keep.wt.max(), keep.wt.median()))
    print("   unrestricted    %d trials  (%.2f-%.1f s)" % (len(tid_a), tt.wt.min(),
                                                           tt.wt.max()))
    print("   %d %s units" % (len(unit_ids), args.label))

    # Latest safe time after the cue: cue -> wait start is 0.35 s of stimulus plus
    # the movement time, and from the wait start every kept trial stays min_wt more.
    mt = keep.MT.astype(float)
    cue_to_wait = np.array([wait[t] - cue[t] for t in tid_k])
    safe_cue = float(np.min(cue_to_wait) + args.min_wt) - WIN_W / 2.0
    print("   cue -> wait start: min %.2f s, median %.2f s"
          % (cue_to_wait.min(), np.median(cue_to_wait)))
    print("   scanning cue-aligned to %+.2f s and wait-aligned to %+.2f s "
          "(no trial has left the port before then)"
          % (min(safe_cue, 2.0), args.min_wt - WIN_W / 2.0))

    c_cue = np.round(np.arange(-1.0, min(safe_cue, 2.0) + 1e-9, STEP), 3)
    c_wait = np.round(np.arange(-1.0, args.min_wt - WIN_W / 2.0 + 1e-9, STEP), 3)

    sp = os.path.join(sdir, "spikes.parquet")
    rng = np.random.RandomState(SEED)
    print("\n-- aligned to CUE START, %d trials" % len(tid_k))
    Xc = counts_in_windows(sp, unit_ids, tid_k, cue, c_cue)
    r_cue, rr_cue, n_cue, a_cue, p_cue = scan(Xc, y_k, c_cue, "cue", rng)
    print("\n-- aligned to WAIT BEGINS, %d trials" % len(tid_k))
    Xw = counts_in_windows(sp, unit_ids, tid_k, wait, c_wait)
    r_wait, rr_wait, n_wait, a_wait, p_wait = scan(Xw, y_k, c_wait, "wait", rng)

    # The contaminated version: every uncensored trial, scanned past departures.
    c_bad = np.round(np.arange(-1.0, 6.0 + 1e-9, 0.25), 3)
    print("\n-- UNRESTRICTED (contaminated) wait-aligned, %d trials" % len(tid_a))
    Xb = counts_in_windows(sp, unit_ids, tid_a, wait, c_bad)
    folds_b = list(KFold(n_splits=N_FOLDS, shuffle=True,
                         random_state=SEED).split(Xb[0]))
    r_bad = np.array([cv_score(Xb[k], y_a, folds_b)[0] for k in range(len(c_bad))])

    rows = []
    for nm, cs, rs, rr, nl, al in (("cue start", c_cue, r_cue, rr_cue, n_cue, a_cue),
                                   ("wait begins", c_wait, r_wait, rr_wait, n_wait,
                                    a_wait)):
        for k, c in enumerate(cs):
            rows.append({"session": sid, "align": nm, "t_s": c, "n_trials": len(tid_k),
                         "cv_r2": round(float(rs[k]), 4),
                         "cv_r": round(float(rr[k]), 4),
                         "null_r2_p95": round(float(np.percentile(nl[k], 95)), 4),
                         "p_vs_shuffle": float((nl[k] >= rs[k]).mean()),
                         "alpha": float(al[k])})
    for k, c in enumerate(c_bad):
        rows.append({"session": sid, "align": "wait begins (unrestricted)", "t_s": c,
                     "n_trials": len(tid_a), "cv_r2": round(float(r_bad[k]), 4),
                     "cv_r": np.nan, "null_r2_p95": np.nan,
                     "p_vs_shuffle": np.nan, "alpha": np.nan})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "waiting_decode_%s.csv" % sid),
                              index=False)

    # ------------------------------------------------------------------ figure
    best_i = int(np.argmax(r_wait))
    best_r = r_wait[best_i]
    best_p = p_wait[best_i]
    peak_cue_i = int(np.argmax(r_cue))

    fig = plt.figure(figsize=(13.4, 9.3))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.0],
                          width_ratios=[1.45, 1.0],
                          left=0.072, right=0.978, top=0.878, bottom=0.088,
                          hspace=0.42, wspace=0.26)

    axA = fig.add_subplot(gs[0, :])
    off = c_cue[-1] + 1.2
    for cs, rs, nl, col, nm in ((c_cue, r_cue, n_cue, "#2d6a9f", "aligned to cue start"),
                                (c_wait + off, r_wait, n_wait, "#2e8b57",
                                 "aligned to the start of the wait")):
        axA.fill_between(cs, np.percentile(nl, 5, axis=1),
                         np.percentile(nl, 95, axis=1),
                         color="#bbbbbb", alpha=0.55, lw=0, zorder=2)
        axA.plot(cs, rs, color=col, lw=2.3, zorder=4, label=nm)
        sig = rs > np.percentile(nl, 95, axis=1)
        axA.plot(cs[sig], rs[sig], "o", color=col, ms=5.2, zorder=5)
    axA.axhline(0, color="black", lw=0.8)
    axA.axvline(0, color="#666666", lw=1.0, ls=":")
    axA.axvline(off, color="#666666", lw=1.0, ls=":")
    hi = max(r_cue.max(), r_wait.max())
    axA.set_ylim(-0.135, hi + 0.055)
    axA.text(0, hi + 0.048, " cue", fontsize=9, va="top", color="#444444")
    axA.text(off, hi + 0.048, " rat pokes the side port, the wait starts",
             fontsize=9, va="top", color="#444444")
    # Mark the stretch where the cue-aligned window is still entirely before the
    # earliest side poke -- the only part that is genuinely pre-wait.
    axA.axvspan(c_cue[0] - 0.05, cue_to_wait.min() - WIN_W / 2.0,
                color="#2d6a9f", alpha=0.055, zorder=1)
    axA.text(c_cue[0], -0.125, " before any rat reaches the port",
             fontsize=8.4, color="#2d6a9f", va="bottom")
    ticks = list(np.arange(-1, c_cue[-1] + 0.01, 1.0)) + \
            list(off + np.arange(-1, c_wait[-1] + 0.01, 1.0))
    axA.set_xticks(ticks)
    axA.set_xticklabels(["%g" % t for t in np.arange(-1, c_cue[-1] + 0.01, 1.0)] +
                        ["%g" % t for t in np.arange(-1, c_wait[-1] + 0.01, 1.0)],
                        fontsize=9)
    axA.set_xlabel("time from each anchor (s).  Grey band = 5th-95th percentile of "
                   "200 shuffles; filled dots beat the 95th.", fontsize=9.6)
    axA.set_ylabel("cross-validated R$^2$\n(held-out variance explained)", fontsize=9.8)
    axA.set_title("A.  Predicting how much longer the rat will wait, %d units, "
                  "%d trials, wait >= %.0f s" % (len(unit_ids), len(tid_k), args.min_wt),
                  fontsize=12, fontweight="bold", loc="left")
    axA.legend(loc="upper left", fontsize=9.3, frameon=False)
    for s in ("top", "right"):
        axA.spines[s].set_visible(False)
    axA.grid(axis="y", color="#eeeeee", zorder=0)

    axB = fig.add_subplot(gs[1, 0])
    axB.scatter(10 ** best_p, 10 ** y_k, s=28, color="#2e8b57", alpha=0.72,
                edgecolors="none", zorder=3)
    lim = [min(10 ** best_p.min(), 10 ** y_k.min()) * 0.85,
           max(10 ** best_p.max(), 10 ** y_k.max()) * 1.15]
    axB.plot(lim, lim, color="#999999", lw=1.0, ls="--", zorder=2)
    axB.set_xscale("log")
    axB.set_yscale("log")
    axB.set_xlim(lim)
    axB.set_ylim(lim)
    axB.set_xlabel("predicted wait (s), held out", fontsize=9.6)
    axB.set_ylabel("actual wait (s)", fontsize=9.6)
    axB.set_title("B.  Best time point: %+.2f s into the wait   R%s = %.3f  "
                  "(r = %.3f)" % (c_wait[best_i], u"\u00b2", best_r, rr_wait[best_i]),
                  fontsize=11.5, fontweight="bold", loc="left")
    for s in ("top", "right"):
        axB.spines[s].set_visible(False)
    axB.grid(color="#f0f0f0", zorder=0)

    axC = fig.add_subplot(gs[1, 1])
    axC.plot(c_bad, r_bad, color="#b5553d", lw=2.1, ls="--")
    axC.axvline(args.min_wt, color="#666666", lw=1.0, ls=":")
    axC.text(args.min_wt, axC.get_ylim()[1], " trials start\n leaving",
             fontsize=8.6, va="top", color="#8a4b2a", linespacing=1.3)
    axC.axhline(0, color="black", lw=0.8)
    axC.set_xlabel("time from the start of the wait (s)", fontsize=9.4)
    axC.set_ylabel("cross-validated R$^2$", fontsize=9.4)
    axC.set_title("C.  The trap: no trial filter", fontsize=11.5,
                  fontweight="bold", loc="left")
    for s in ("top", "right"):
        axC.spines[s].set_visible(False)
    axC.grid(color="#f5f5f5", zorder=0)

    sig_cue_m = r_cue > np.percentile(n_cue, 95, axis=1)
    sig_wait_m = r_wait > np.percentile(n_wait, 95, axis=1)
    sig_cue, sig_wait = int(sig_cue_m.sum()), int(sig_wait_m.sum())
    # A cue-aligned window only counts as "before the wait" if its whole width
    # finishes before the EARLIEST side poke of any trial. Later cue-aligned
    # points are already inside the wait on most trials and say nothing new.
    pre = (c_cue + WIN_W / 2.0) <= cue_to_wait.min()
    sig_pre = int((sig_cue_m & pre).sum())
    if sig_pre > 0:
        verdict = "YES -- and already before the rat reaches the port."
    elif sig_wait > 0:
        verdict = "Only once the wait is under way, and it builds with time."
    else:
        verdict = "NO -- nothing beats the shuffle at any time point."
    fig.suptitle("%s -- can the population predict how long the rat will wait?\n%s"
                 % (sid, verdict), fontsize=13.2, y=0.988, linespacing=1.45)
    fig.text(0.5, 0.008,
             "Only trials where no reward could arrive, so the rat left when it chose "
             "to, and only waits of %.0f s or more so that no trial has departed inside "
             "the analysed window.\nPanel C drops that filter: it climbs because the "
             "decoder starts reading 'has this rat gone', which is the answer, not a "
             "prediction." % args.min_wt,
             ha="center", fontsize=8.7, style="italic", color="#555555", va="bottom",
             linespacing=1.5)
    p = os.path.join(OUT, "waiting_decode_%s.png" % sid)
    fig.savefig(p, dpi=140, facecolor="white")
    print("\nwrote %s" % p)
    print("cue-aligned : %d of %d time points beat the shuffle, peak R2=%.3f "
          "(r=%.3f) at %+.2f s"
          % (sig_cue, len(c_cue), r_cue.max(), rr_cue[peak_cue_i], c_cue[peak_cue_i]))
    print("              of those, %d of %d fall entirely BEFORE the earliest side "
          "poke (%.2f s after the cue)"
          % (sig_pre, int(pre.sum()), cue_to_wait.min()))
    print("wait-aligned: %d of %d time points beat the shuffle, peak R2=%.3f "
          "(r=%.3f) at %+.2f s"
          % (sig_wait, len(c_wait), r_wait.max(), rr_wait[best_i], c_wait[best_i]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
