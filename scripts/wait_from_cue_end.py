# -*- coding: utf-8 -*-
"""Does the spike count just after the stimulus ends predict how long the rat waits?

    python scripts/wait_from_cue_end.py                 # every verdicted session
    python scripts/wait_from_cue_end.py --only 20260928_091523

One number per neuron per trial: spikes in a short window starting at the moment
the stimulus ends. Z-scored so every neuron contributes equally. Regressed onto
log10(waiting time) on half the trials and asked to predict the other half.

WHAT "CUE END" IS, AND WHY IT IS NOT A TIME THE TASK CHOSE
==========================================================
The odour is delivered while the rat holds the centre port. `stimulus_delivery_min`
is the enforced minimum sample; `stimulus_delivery` is the discretionary part that
runs until the rat pulls out. The stimulus therefore ENDS WHEN THE RAT WITHDRAWS,
so cue end is the last end_time_in_trial among the stimulus states, and the window
after it covers the movement to the side port -- the moment at which, in this task,
the animal already knows what it chose and how sure it is.

This is checked rather than assumed: cue_end - cue_start is compared against the
task's own ST (sample time) for every trial and the disagreement is printed.

WHICH TRIALS HAVE A WAITING TIME AT ALL  (from decode_waiting_time.py)
=====================================================================
`FeedbackTime` is how long the rat stayed in the side port. On an ordinary correct
trial the valve opens after FeedbackDelay and the wait ends BECAUSE THE REWARD
ARRIVED -- that number belongs to the task, not the animal, and regressing on it
measures FeedbackDelay. The uncensored trials are the ones where no reward could
arrive, so the rat left when it chose to:

  * error choices, on a session run with GUI.CatchError = 1;
  * correct choices on a catch trial.

Both are required to carry `skipped_feedback`, which is the state that fires when
the rat gives up. That conjunction is what makes this safe on Popper's earlier
sessions, which ran CatchError = 0: there an error is signalled at once, the rat
invests no time, and those trials simply never reach skipped_feedback. Nothing has
to be assumed about the setting -- the state either happened or it did not, and the
per-class counts are printed for every session so the difference is visible.

WHY THERE IS NO min_wt HERE
---------------------------
decode_waiting_time.py has to restrict itself to trials lasting at least min_wt,
because it scans windows INSIDE the wait, where a decoder can score by reading out
"this animal has already left". The window here sits before the wait has even
begun, so no trial can have departed inside it and every uncensored trial is
usable. That is the advantage of anchoring to cue end.

The one thing that can still go wrong is a window long enough to run past the
side-port entry and into the wait itself. The fraction of trials where that
happens is computed per window width and printed; a width that contaminates more
than --max_overlap of trials is dropped rather than reported.

WHICH NEURONS
-------------
Gil's criteria, in his words: good, at least a few spikes per trial on average,
and active for the entire session. Taken as three gates:

  * quality_label == good (his verdict, applied in the sort);
  * mean spikes per analysed trial >= --min_spikes_per_trial;
  * active throughout -- the session's trials are cut into --n_bins equal blocks
    and the unit must fire in every one, with its quietest block at least
    --min_bin_frac of its median block. This is the criterion the unit-12 raster
    argued for: bands of silence across tens of trials that the stability review
    did not flag.
  * any unit whose stability selection excludes an analysed trial is dropped
    outright, because there Gil has already said the unit is not continuous.

TWO MODELS, AND WHY THE SIMPLE ONE IS NOT A THROWAWAY
-----------------------------------------------------
population mean : the mean of the z-scored counts, one predictor, fitted by OLS.
                  Literally "each neuron contributes the same amount". One free
                  parameter, so it cannot overfit, and if the effect is a general
                  rise or fall across the population this is the most powerful
                  test of it.
ridge           : StandardScaler -> PCA -> RidgeCV on the training half only.
                  Finds a weighting, at the price of needing regularisation: with
                  ~100 units and ~60 training trials an unregularised fit would
                  have more parameters than data.

Both are fitted on one half of the trials and scored on the other, and the score
is held-out R-squared, 1 - SSres/SStot, with the training half's mean as the
baseline -- so a model that has learned nothing scores about 0, and a model that
has learned the wrong thing scores negative. The split is chronological by
default (first half fits, second half is predicted, and the reverse), which is
the harsh version: any slow drift in firing or in the animal's behaviour counts
against the model instead of for it. The interleaved split is computed too, and
the gap between them is the size of the drift.

The null re-runs the whole split-half procedure on permuted waiting times, 200
times, and the band reported is its 5th-95th percentile.

OUTPUT
    outputs/cue_end_wait_<session>.csv     every window, every model, every split
    outputs/cue_end_wait_summary.csv       one row per session per window
    outputs/cue_end_wait_summary.png       across sessions
    outputs/cue_end_wait_scatters.png      held-out predictions, one panel each
"""
from __future__ import print_function

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats as sstats
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")

STIM_STATES = ["stimulus_delivery", "stimulus_delivery_min",
               "stimulus_delivery_trigger"]
WAIT_STATES = ["rewarded_Lin", "rewarded_Rin", "unrewarded_Lin", "unrewarded_Rin"]
GAVE_UP = "skipped_feedback"

ALPHAS = np.logspace(-1, 5, 25)
N_PC = 20
N_SHUFFLE = 200
SEED = 0

# Popper's Bpod task changed on 2026-11-17 (CatchError 0 -> 1). Before that the
# rat invests no time on an error, so an error trial carries no decision about
# waiting; only catch-correct trials would survive, and the sessions are not
# comparable with the later ones anyway.
POPPER_TASK_CHANGE = "20261117"
RAT_ROOT = {"Shamir": "Shamir_1", "Popper": "Popper", "Begin": "Begin_1"}


# --------------------------------------------------------------------------- io
def sessions_to_run(args):
    """Every session with Gil's verdicts on Z and a synced directory to read."""
    status = json.load(open(os.path.join(OUT, "session_status.json")))["sessions"]
    out = []
    for r in status:
        rat, sid = r["rat"], r["session"]
        if rat not in ("Shamir", "Popper"):
            continue
        if not r.get("z_verdicts") or not r.get("bpod_synced"):
            continue
        if args.only and sid not in args.only:
            continue
        if (rat == "Popper" and sid[:8] < POPPER_TASK_CHANGE
                and not args.include_pre_change):
            print("   skipping %s: Popper before the %s task change (CatchError 0)"
                  % (sid, POPPER_TASK_CHANGE))
            continue
        # The sort of record for a joined day is the concat sort, restricted to
        # this half; its synced directory lives under the half's own folder.
        want = ("synced_from_concat" if str(r["ks_folder"]).endswith("_from_concat")
                else "synced")
        if want not in r["bpod_synced"]:
            want = r["bpod_synced"][0]
        sdir = os.path.join("Z:\\Gil", RAT_ROOT[rat], sid + ".rec",
                            sid + ".kilosort", want)
        if not os.path.isdir(sdir):
            print("   skipping %s: no such synced directory %s" % (sid, sdir))
            continue
        out.append({"session": sid, "rat": rat, "dir": sdir})
    return out


def state_edges(states, names):
    """(first start, last end) per trial over the named states."""
    s = states[states.state_name.isin(names)]
    if not len(s):
        return {}, {}
    g = s.groupby(s.trial_id.astype(int))
    return (g.start_time_in_trial.min().astype(float).to_dict(),
            g.end_time_in_trial.max().astype(float).to_dict())


def counts_after(path, unit_ids, tids, anchor, wins, whole_trial=False):
    """counts[w][trial, unit], and spikes per trial per unit over the whole trial.

    One pass over spikes.parquet. Every window is accumulated in the same pass,
    because the file is the expensive part: tens of millions of rows per session.
    """
    uidx = {u: i for i, u in enumerate(unit_ids)}
    tidx = {t: i for i, t in enumerate(tids)}
    X = [np.zeros((len(tids), len(unit_ids))) for _ in wins]
    tot = np.zeros((len(tids), len(unit_ids)))

    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=2000000,
                                 columns=["unit_id", "trial_id",
                                          "spike_time_in_trial"]):
        d = batch.to_pandas()
        d = d[d.unit_id.isin(uidx) & d.trial_id.isin(tidx)]
        if not len(d):
            continue
        u = d.unit_id.map(uidx).to_numpy()
        tr = d.trial_id.to_numpy().astype(int)
        ti = np.array([tidx[t] for t in tr])
        np.add.at(tot, (ti, u), 1)
        rel = (d.spike_time_in_trial.to_numpy()
               - np.array([anchor[t] for t in tr]))
        for k, (off, w) in enumerate(wins):
            m = (rel >= off) & (rel < off + w)
            if m.any():
                np.add.at(X[k], (ti[m], u[m]), 1)
    return X, tot


# ------------------------------------------------------------------- selection
def pick_units(units, sel_path, tids, tot, unit_ids, args, order):
    """Gil's three criteria. Returns the kept column indices and a tally."""
    tally = {"good": len(unit_ids)}
    keep = np.ones(len(unit_ids), dtype=bool)

    # (a) a unit Gil restricted to part of the session is, by his own judgement,
    #     not continuous -- drop it if any analysed trial falls outside.
    dropped_stability = 0
    if os.path.exists(sel_path):
        s = pd.read_parquet(sel_path)
        if len(s) and {"unit_id", "trial_id"}.issubset(s.columns):
            col = ("selected" if "selected" in s.columns else
                   ("keep" if "keep" in s.columns else None))
            if col is not None:
                bad = s[~s[col].astype(bool)]
                bad = bad[bad.trial_id.astype(int).isin(set(tids))]
                excl = set(bad.unit_id.astype(int))
                for i, u in enumerate(unit_ids):
                    if u in excl and keep[i]:
                        keep[i] = False
                        dropped_stability += 1
    tally["dropped_stability_excluded"] = dropped_stability

    # (b) a few spikes per trial on average
    per_trial = tot.mean(axis=0)
    thin = (per_trial < args.min_spikes_per_trial) & keep
    tally["dropped_too_few_spikes"] = int(thin.sum())
    keep &= ~thin

    # (c) active for the entire session: cut the analysed trials into blocks in
    #     the order the rat did them and require firing in every one.
    blocks = np.array_split(np.argsort(order), args.n_bins)
    bl = np.array([tot[b].sum(axis=0) / max(len(b), 1) for b in blocks])  # bin x unit
    med = np.median(bl, axis=0)
    silent = (bl.min(axis=0) <= 0)
    faded = med > 0
    faded &= (bl.min(axis=0) < args.min_bin_frac * med)
    gone = (silent | faded) & keep
    tally["dropped_not_whole_session"] = int(gone.sum())
    keep &= ~gone

    tally["kept"] = int(keep.sum())
    return keep, tally


# ----------------------------------------------------------------------- models
def ridge_pipe(alpha, n_train, n_pca=0):
    """One coefficient per neuron, which is the model Gil asked for.

    StandardScaler is the normalisation -- every neuron enters in units of its
    own standard deviation, so none contributes more because it fires faster.

    n_pca > 0 inserts a PCA before the regression, which is NOT one parameter
    per neuron: the coefficients then belong to components and a neuron's own
    weight is a projection. It is kept only as a comparison, because with ~70
    training trials and ~100 neurons it is the better-conditioned model and
    says how much the conditioning was worth.
    """
    est = RidgeCV(alphas=ALPHAS) if alpha is None else Ridge(alpha=alpha)
    steps = [StandardScaler()]
    if n_pca:
        steps.append(PCA(n_components=int(max(1, min(n_pca, n_train - 1))),
                         random_state=SEED))
    steps.append(est)
    return make_pipeline(*steps)


def held_out(X, y, folds, kind, alpha=None):
    """Fit on each half, predict the other. Returns (r2, r, pred, alpha)."""
    pred = np.full_like(y, np.nan)
    chosen = []
    for tr, te in folds:
        if kind in ("popmean", "signed"):
            # z-score per unit on the TRAINING half only, then combine units.
            mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0)
            sd = np.where(sd > 1e-12, sd, 1.0)
            Ztr, Zte = (X[tr] - mu) / sd, (X[te] - mu) / sd
            if kind == "popmean":
                # every neuron with weight 1: Gil's "each contributes the same"
                wgt = np.ones(X.shape[1]) / X.shape[1]
            else:
                # Each neuron weighted by its own correlation with the wait,
                # MEASURED ON THE TRAINING HALF ONLY. A flat average is the
                # wrong summary when a population codes with mixed signs: the
                # risers and the fallers cancel, and whatever sign survives in
                # one half is noise that reverses in the other -- which is
                # exactly what the control sessions show, a large |r| sitting
                # on top of a hugely negative R-squared. Weighting by the
                # training correlation keeps the same one-parameter calibration
                # while letting a mixed population add up instead of cancel.
                yt = y[tr] - y[tr].mean()
                ys = y[tr].std()
                wgt = (Ztr * yt[:, None]).mean(axis=0) / (ys if ys > 1e-12 else 1.0)
            ztr, zte = Ztr.dot(wgt), Zte.dot(wgt)
            b, a = (np.polyfit(ztr, y[tr], 1) if np.std(ztr) > 1e-12
                    else (0.0, y[tr].mean()))
            pred[te] = a + b * zte
        elif kind == "ols":
            # Exactly one free coefficient per neuron and no shrinkage at all.
            # When there are more neurons than training trials this is not an
            # estimable model; lstsq returns the minimum-norm solution rather
            # than failing, and the held-out score is then the honest verdict
            # on it. That is the point of running it.
            mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0)
            sd = np.where(sd > 1e-12, sd, 1.0)
            A = np.column_stack([np.ones(len(tr)), (X[tr] - mu) / sd])
            beta = np.linalg.lstsq(A, y[tr], rcond=None)[0]
            B = np.column_stack([np.ones(len(te)), (X[te] - mu) / sd])
            pred[te] = B.dot(beta)
        else:
            mdl = ridge_pipe(alpha, len(tr), n_pca=(N_PC if kind == "ridge_pca"
                                                    else 0))
            mdl.fit(X[tr], y[tr])
            if alpha is None:
                chosen.append(float(mdl[-1].alpha_))
            pred[te] = mdl.predict(X[te])
    # Held-out R-squared against the training mean is the honest baseline, but
    # with two complementary halves every trial is predicted exactly once and
    # the overall mean is the right denominator.
    ok = np.isfinite(pred)
    ss_res = float(np.sum((y[ok] - pred[ok]) ** 2))
    ss_tot = float(np.sum((y[ok] - y[ok].mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    r = (float(np.corrcoef(pred[ok], y[ok])[0, 1])
         if np.std(pred[ok]) > 1e-12 else 0.0)
    return r2, r, pred, (float(np.median(chosen)) if chosen else alpha)


def per_neuron(Xw, yw, ew, kept_ids, sid, rat, off, w, rng):
    """Every neuron on its own, which is how Gil asked the question.

    The population tests can only see an effect that survives averaging or that
    ridge can find a weighting for. A single neuron whose count predicts the
    wait is a smaller claim and an easier one to check, so it is checked: the
    correlation between its count in the window and log10(wait), for all
    uncensored trials and for each class separately.

    The honest comparison is not each neuron's own p-value -- with a thousand
    neurons, fifty will clear 0.05 by chance. It is the COUNT of neurons that
    clear it against the fifty expected, and the spread of the correlations
    against the spread a permutation produces.
    """
    rows = []
    n = len(yw)
    for j, u in enumerate(kept_ids):
        x = Xw[:, j]
        if np.std(x) < 1e-12:
            continue
        r, p = sstats.pearsonr(x, yw)
        re = (sstats.pearsonr(x[ew], yw[ew]) if ew.sum() > 4 else (np.nan, np.nan))
        rc = (sstats.pearsonr(x[~ew], yw[~ew]) if (~ew).sum() > 4
              else (np.nan, np.nan))
        rows.append({"session": sid, "rat": rat, "unit_id": int(u),
                     "offset_s": off, "window_s": w, "n_trials": n,
                     "mean_count": round(float(x.mean()), 3),
                     "r": round(float(r), 4), "p": float(p),
                     "r_error": round(float(re[0]), 4) if np.isfinite(re[0]) else np.nan,
                     "p_error": float(re[1]) if np.isfinite(re[1]) else np.nan,
                     "r_catch": round(float(rc[0]), 4) if np.isfinite(rc[0]) else np.nan,
                     "p_catch": float(rc[1]) if np.isfinite(rc[1]) else np.nan})
    # TWO NULLS, and the difference between them is the whole argument.
    #
    # A plain permutation destroys the order of the trials. But a rat gets
    # sated and slows down over a session, and a unit's rate drifts over the
    # same hours, so firing and waiting are both autocorrelated across trials.
    # Two series that drift together correlate without any trial-by-trial
    # relationship whatsoever, and a permutation null calls that signal.
    #
    # The circular shift rolls the waiting times by a random lag instead. It
    # keeps their serial structure exactly and only breaks the trial-by-trial
    # pairing, so it is the null for "this neuron tracks THIS trial's wait" as
    # opposed to "this neuron and the rat both drift".
    nrep = max(1, N_SHUFFLE // 20)
    cols = [j for j in range(Xw.shape[1]) if np.std(Xw[:, j]) > 1e-12]
    perm_r, circ_r = [], []
    lo = max(5, int(0.1 * n))
    for _ in range(nrep):
        ys = rng.permutation(yw)
        yc = np.roll(yw, rng.randint(lo, max(lo + 1, n - lo)))
        for j in cols:
            perm_r.append(float(np.corrcoef(Xw[:, j], ys)[0, 1]))
            circ_r.append(float(np.corrcoef(Xw[:, j], yc)[0, 1]))
    return rows, np.array(perm_r), np.array(circ_r)


def splits(n, order, kind):
    """Two complementary halves. Chronological is the harsh one."""
    idx = np.argsort(order)
    if kind == "chrono":
        a, b = idx[: n // 2], idx[n // 2:]
    else:
        a, b = idx[0::2], idx[1::2]
    return [(a, b), (b, a)]


# ------------------------------------------------------------------ one session
def run_session(s, args, rng):
    sid, sdir = s["session"], s["dir"]
    trials = pd.read_parquet(os.path.join(sdir, "trials.parquet"))
    units = pd.read_parquet(os.path.join(sdir, "units.parquet"))
    states = pd.read_parquet(os.path.join(sdir, "state_events.parquet"))

    cue_start, cue_end = state_edges(states, STIM_STATES)
    wait_start, _ = state_edges(states, WAIT_STATES)
    gave_up = set(states[states.state_name == GAVE_UP].trial_id.astype(int))
    if args.anchor == "cue_start" and not cue_start:
        return None

    cc = trials.ChoiceCorrect.astype(float)
    ct = trials.CatchTrial.fillna(0).astype(int)
    uncensored = (cc == 0) | ((cc == 1) & (ct == 1))
    tid = trials.trial_id.astype(int)
    sel = (tid.isin(gave_up) & uncensored & trials.sync_valid.astype(bool)
           & tid.isin(cue_end) & tid.isin(wait_start))
    if "overlaps_recording_gap" in trials.columns:
        sel &= ~trials.overlaps_recording_gap.fillna(False).astype(bool)
    tt = trials[sel].copy()
    tt["wt"] = tt.FeedbackTime.astype(float)
    tt = tt[np.isfinite(tt.wt) & (tt.wt > 0)]
    if len(tt) < args.min_trials:
        print("   %s: only %d uncensored give-up trials -- skipped" % (sid, len(tt)))
        return None

    tids = tt.trial_id.astype(int).tolist()
    y = np.log10(tt.wt.values)
    order = tt.trial_id.astype(int).values.astype(float)
    is_err = (tt.ChoiceCorrect.astype(float) == 0).values
    n_err, n_cat = int(is_err.sum()), int((~is_err).sum())

    # the cue-end anchor, checked against the task's own sample time
    dur = np.array([cue_end[t] - cue_start[t] for t in tids])
    st = tt.ST.astype(float).values
    ok = np.isfinite(st) & (st > 0)
    dST = (dur[ok] - st[ok]) if ok.any() else np.array([np.nan])

    # The anchor the windows hang off, and the next behavioural boundary after
    # it. A window that runs past that boundary is measuring the next thing the
    # animal did, not the one being studied, so every window is checked here.
    #   cue end    -> the side port is entered
    #   cue start  -> the stimulus ends
    #   wait start -> the rat leaves the port (that IS what is predicted)
    anchor = {"cue_end": {t: cue_end[t] for t in tids},
              "cue_start": {t: cue_start[t] for t in tids},
              "wait_start": {t: wait_start[t] for t in tids}}[args.anchor]
    if args.anchor == "cue_end":
        bnd = np.array([wait_start[t] - cue_end[t] for t in tids])
    elif args.anchor == "cue_start":
        bnd = np.array([cue_end[t] - cue_start[t] for t in tids])
    else:
        bnd = tt.wt.values.astype(float)

    print("   %s  %d uncensored (%d error, %d catch-correct), wait %.2f-%.1f s "
          "median %.2f" % (sid, len(tt), n_err, n_cat, tt.wt.min(), tt.wt.max(),
                           tt.wt.median()))
    print("      cue end vs task ST: median %+.4f s, |max| %.3f s   "
          "%s -> next boundary: median %.3f s, min %.3f s"
          % (np.median(dST), np.nanmax(np.abs(dST)), args.anchor,
             np.median(bnd), bnd.min()))

    wins = [(o, w) for o in args.offset for w in args.windows]
    good = units[units.quality_label.astype(str) == args.label]
    unit_ids = [int(u) for u in good.unit_id.values]
    if not unit_ids:
        print("      no %s units -- skipped" % args.label)
        return None

    X, tot = counts_after(os.path.join(sdir, "spikes.parquet"), unit_ids, tids,
                          anchor, wins)
    keep, tally = pick_units(units, os.path.join(sdir, "unit_trial_selection.parquet"),
                             tids, tot, unit_ids, args, order)
    print("      units: %d good -> %d kept (%d stability-excluded, %d under "
          "%.1f spikes/trial, %d not firing all session)"
          % (tally["good"], tally["kept"], tally["dropped_stability_excluded"],
             tally["dropped_too_few_spikes"], args.min_spikes_per_trial,
             tally["dropped_not_whole_session"]))
    if tally["kept"] < args.min_units:
        print("      fewer than %d usable units -- skipped" % args.min_units)
        return None
    kept_ids = [u for u, k in zip(unit_ids, keep) if k]

    rows, panel, neuron_rows = [], None, []
    null_r, circ_r = np.array([]), np.array([])
    for k, (off, w) in enumerate(wins):
        clean = bnd >= off + w
        frac_over = float(1.0 - clean.mean())
        if args.drop_contaminated_trials:
            rsel = np.where(clean)[0]
            if len(rsel) < args.min_trials:
                print("      %4d ms at %+.2f s: only %d trials stay inside the "
                      "window -- dropped" % (w * 1000, off, len(rsel)))
                continue
            if frac_over > 0:
                print("      %4d ms at %+.2f s: %d of %d trials dropped for "
                      "reaching the next state inside the window"
                      % (w * 1000, off, len(tids) - len(rsel), len(tids)))
        elif frac_over > args.max_overlap:
            print("      %4d ms at %+.2f s: %.0f%% of trials reach the next "
                  "state inside it -- dropped"
                  % (w * 1000, off, 100 * frac_over))
            continue
        else:
            rsel = np.arange(len(tids))

        Xw = X[k][np.ix_(rsel, np.where(keep)[0])]
        yw, ow, ew = y[rsel], order[rsel], is_err[rsel]
        mean_count = float(Xw.mean())

        if (abs(w - args.main_window) < 1e-9
                and abs(off - args.main_offset) < 1e-9):
            neuron_rows, null_r, circ_r = per_neuron(
                Xw, yw, ew, kept_ids, sid, s["rat"], off, w, rng)
            rr = np.array([d["r"] for d in neuron_rows])
            nsig = int(sum(d["p"] < 0.05 for d in neuron_rows))
            print("      per neuron: %d units, r sd %.3f  (permuted %.3f, "
                  "circularly shifted %.3f), %d at p<0.05 vs %.1f expected"
                  % (len(rr), rr.std(), null_r.std(), circ_r.std(), nsig,
                     0.05 * len(rr)))
        for sp in ("chrono", "interleaved"):
            folds = splits(len(rsel), ow, sp)
            for kind in MODELS:
                r2, r, pred, alpha = held_out(Xw, yw, folds, kind)
                # The null re-chooses alpha on each shuffled training half,
                # exactly as the real fit does. Holding alpha at the real
                # data's choice is faster and wrong: when there is no signal
                # RidgeCV runs to the ceiling, every shuffle then predicts its
                # own training mean, and the null collapses onto a spike at
                # about zero -- against which an R2 of +0.002 scores p < 0.001.
                nd = np.empty(N_SHUFFLE)
                for i in range(N_SHUFFLE):
                    nd[i] = held_out(Xw, rng.permutation(yw), folds, kind)[0]
                p95 = float(np.percentile(nd, 95))
                pval = float((nd >= r2).mean())
                re = (sstats.pearsonr(pred[ew], yw[ew])[0]
                      if ew.sum() > 4 else np.nan)
                rc = (sstats.pearsonr(pred[~ew], yw[~ew])[0]
                      if (~ew).sum() > 4 else np.nan)
                rows.append({
                    "session": sid, "rat": s["rat"], "anchor": args.anchor,
                    "offset_s": off, "window_s": w, "split": sp, "model": kind,
                    "n_trials": len(rsel), "n_error": int(ew.sum()),
                    "n_catch": int((~ew).sum()), "n_units": int(keep.sum()),
                    "mean_count_in_window": round(mean_count, 3),
                    "r2": round(float(r2), 4), "r": round(float(r), 4),
                    "null_r2_p95": round(p95, 4), "p_vs_shuffle": pval,
                    "r_error_trials": (round(float(re), 4)
                                       if np.isfinite(re) else np.nan),
                    "r_catch_correct": (round(float(rc), 4)
                                        if np.isfinite(rc) else np.nan),
                    "alpha": alpha,
                    "frac_window_past_boundary": round(frac_over, 4),
                })
                flag = "*" if r2 > p95 else " "
                print("      %4d ms @%+.2f %-11s %-8s R2=%+.3f (r=%+.3f) "
                      "null95=%+.3f p=%.3f %s"
                      % (w * 1000, off, sp, kind, r2, r, p95, pval, flag))
                if (abs(w - args.main_window) < 1e-9 and sp == "chrono"
                        and kind == args.main_model and panel is None):
                    panel = {"session": sid, "rat": s["rat"], "y": yw,
                             "pred": pred, "is_err": ew, "r2": r2, "r": r,
                             "p": pval, "n": len(rsel),
                             "n_units": int(keep.sum())}
    if rows:
        pd.DataFrame(rows).to_csv(
            os.path.join(OUT, "cue_end_wait_%s.csv" % sid), index=False)
    return {"rows": rows, "panel": panel, "tally": tally, "kept_ids": kept_ids,
            "neurons": neuron_rows, "null_r": null_r, "circ_r": circ_r}


# ----------------------------------------------------------------------- figure
C_ERR, C_CAT, C_FIT = "#b3471f", "#2d6a9f", "#1a1a1a"

# "ridge" and "ols" are the model Gil asked for: one coefficient per neuron.
# "signed" gives every neuron its own weight too, but fixes that weight from the
# training half instead of fitting it jointly. "popmean" forces every weight to
# be equal, and "ridge_pca" regresses on components rather than on neurons --
# both are there to say what the per-neuron fit bought.
MODELS = ("ols", "ridge", "signed", "popmean", "ridge_pca")
ANCHOR_LABEL = {"cue_end": "the stimulus ends",
                "cue_start": "the stimulus starts",
                "wait_start": "the rat reaches the side port"}
MODEL_STYLE = (
    (-0.26, "ridge", C_ERR, "ridge, one coefficient per neuron"),
    (-0.09, "signed", C_CAT, "correlation-weighted, fixed on the training half"),
    (+0.09, "popmean", "#8aa9c4", "flat population mean"),
    (+0.26, "ridge_pca", "#7b9e87", "ridge on 20 components (not per neuron)"),
)
# OLS is run and written to the csv, but it is kept OFF the panels. With more
# neurons than training trials it lands between -0.4 and -15.6, and plotted it
# simply flattens every other model against the axis. Its median goes in the
# panel title instead, which is all it is worth: it is the demonstration that
# the unshrunk fit is unusable here, not a result to compare.


def pick(df, args, split):
    """The one window the figures are about, out of the whole sweep."""
    return df[(df.window_s == args.main_window)
              & (df.offset_s == args.main_offset)
              & (df.split == split)]


def summary_figure(df, args, path, nd=None, null_r=None, pooled=None,
                   circ_r=None):
    main = pick(df, args, "chrono")
    sess = sorted(main.session.unique())
    fig = plt.figure(figsize=(13.6, 12.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.2, 0.95, 0.95],
                          width_ratios=[1.6, 1.0],
                          left=0.075, right=0.98, top=0.905, bottom=0.065,
                          hspace=0.46, wspace=0.24)

    # A. per session, both models, against the shuffle ceiling
    ax = fig.add_subplot(gs[0, :])
    xs = np.arange(len(sess))
    for dx, kind, col, nm in MODEL_STYLE:
        m = main[main.model == kind].set_index("session").reindex(sess)
        ax.bar(xs + dx, m.r2.values, width=0.15, color=col, label=nm, zorder=3)
        ax.plot(xs + dx, m.null_r2_p95.values, "_", ms=11, color="#555555",
                mew=1.6, zorder=5,
                label=("shuffle 95th percentile" if kind == "ridge" else None))
        for x, v, p in zip(xs + dx, m.r2.values, m.p_vs_shuffle.values):
            if np.isfinite(p) and p < 0.05:
                ax.text(x, v + 0.004 * np.sign(v if v else 1), "*", ha="center",
                        va="bottom" if v >= 0 else "top", fontsize=12,
                        color=col, zorder=6)
    ax.axhline(0, color="#999999", lw=1.0, zorder=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([s[:8] for s in sess], rotation=45, ha="right", fontsize=8.5)
    ax.set_ylabel("held-out $R^2$  (chronological split)")
    ols = main[main.model == "ols"].r2
    ax.set_title("%d ms after %s, does the population predict the waiting time "
                 "it has not seen?%s"
                 % (args.main_window * 1000, ANCHOR_LABEL[args.anchor],
                    ("   [OLS without shrinkage is off scale: median %+.1f, "
                     "worst %+.1f]" % (ols.median(), ols.min())
                     if len(ols) else "")),
                 fontsize=11.5, loc="left")
    ax.legend(fontsize=8.5, frameon=False, ncol=3, loc="upper left")
    ax.grid(axis="y", color="#e8e8e8", zorder=1)

    # B. window width
    ax = fig.add_subplot(gs[1, 0])
    for _, kind, col, _nm in MODEL_STYLE:
        d = df[(df.split == "chrono") & (df.model == kind)
               & (df.offset_s == args.main_offset)]
        g = d.groupby("window_s").r2
        w = np.array(sorted(d.window_s.unique()))
        ax.plot(w * 1000, g.median().reindex(w).values, "-o", color=col, ms=4.5,
                lw=1.8, zorder=4)
        ax.fill_between(w * 1000, g.quantile(0.25).reindex(w).values,
                        g.quantile(0.75).reindex(w).values, color=col,
                        alpha=0.16, lw=0, zorder=2)
    ax.axhline(0, color="#999999", lw=1.0)
    ax.set_xlabel("window width after %s (ms)" % ANCHOR_LABEL[args.anchor])
    ax.set_ylabel("median held-out $R^2$")
    ax.set_title("width of the counting window", fontsize=10, loc="left")
    ax.grid(color="#eeeeee")

    # C. chronological vs interleaved -- the size of the drift
    ax = fig.add_subplot(gs[1, 1])
    a = pick(df, args, "chrono")
    b = pick(df, args, "interleaved")
    for _, kind, col, _nm in MODEL_STYLE:
        ja = a[a.model == kind].set_index("session").r2
        jb = b[b.model == kind].set_index("session").r2
        common = ja.index.intersection(jb.index)
        ax.plot(jb[common].values, ja[common].values, "o", ms=5, color=col,
                alpha=0.85, zorder=4)
    # limits from the PLOTTED models only -- OLS is off scale by design and
    # including it here shrinks every real point into the top corner.
    shown = [k for _, k, _c, _n in MODEL_STYLE]
    v = np.r_[a[a.model.isin(shown)].r2.values, b[b.model.isin(shown)].r2.values]
    lim = [min(-0.02, float(np.nanmin(v)) - 0.01),
           max(0.05, float(np.nanmax(v)) + 0.01)]
    ax.plot(lim, lim, "-", color="#bbbbbb", lw=1.1, zorder=2)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("interleaved split $R^2$")
    ax.set_ylabel("chronological split $R^2$")
    ax.set_title("below the line = drift was helping", fontsize=10, loc="left")
    ax.grid(color="#eeeeee")

    # D. every neuron on its own, against a permutation of the same trials
    ax = fig.add_subplot(gs[2, 0])
    if nd is not None and len(nd):
        rr = nd.r.dropna().values
        bins = np.linspace(-0.6, 0.6, 61)
        if null_r is not None and len(null_r):
            ax.hist(null_r, bins=bins, density=True, color="#d8d8d8",
                    label="permuted waits (sd %.3f)" % null_r.std(), zorder=2)
        if circ_r is not None and len(circ_r):
            ax.hist(circ_r, bins=bins, density=True, histtype="step", lw=1.8,
                    ls="--", color="#777777", zorder=3,
                    label="circularly shifted, drift kept (sd %.3f)"
                          % circ_r.std())
        ax.hist(rr, bins=bins, density=True, histtype="step", lw=2.2,
                color=C_FIT, label="%d neurons (sd %.3f)" % (len(rr), rr.std()),
                zorder=4)
        nsig = int((nd.p < 0.05).sum())
        ax.axvline(0, color="#888888", lw=1.0, zorder=3)
        ax.set_xlabel("correlation of the neuron's count with $\\log_{10}$ wait")
        ax.set_ylabel("density")
        ax.set_title("each neuron alone: %d of %d at p<0.05, %.0f expected -- "
                     "but read the dashed null, not the grey one"
                     % (nsig, len(rr), 0.05 * len(rr)), fontsize=9.5, loc="left")
        ax.legend(fontsize=8.5, frameon=False)
        ax.grid(color="#f2f2f2", zorder=1)
    else:
        ax.axis("off")

    # E. everything pooled, z-scored within session
    ax = fig.add_subplot(gs[2, 1])
    if pooled:
        ax.plot(pooled["pred"], pooled["y"], "o", ms=2.8, color=C_CAT,
                alpha=0.45, mew=0, zorder=3)
        b, a = np.polyfit(pooled["pred"], pooled["y"], 1)
        xs = np.linspace(pooled["pred"].min(), pooled["pred"].max(), 10)
        ax.plot(xs, a + b * xs, "-", color=C_ERR, lw=2.0, zorder=5)
        ax.set_title("pooled, z-scored per session\nr = %+.3f, p = %.3g, "
                     "n = %d held-out trials"
                     % (pooled["r"], pooled["p"], pooled["n"]),
                     fontsize=9.5, loc="left")
        ax.set_xlabel("predicted (z)")
        ax.set_ylabel("actual $\\log_{10}$ wait (z)")
        ax.grid(color="#f2f2f2", zorder=1)
    else:
        ax.axis("off")

    fig.suptitle("Spike count after %s vs how long the rat then waits\n%d "
                 "verdicted sessions, %s units, fitted on half the trials and "
                 "scored on the other half"
                 % (ANCHOR_LABEL[args.anchor], len(sess), args.label),
                 fontsize=13, x=0.085, ha="left")
    fig.savefig(path, dpi=165)
    plt.close(fig)


def scatter_figure(panels, args, path):
    panels = [p for p in panels if p]
    if not panels:
        return
    ncol = int(min(4, max(1, len(panels))))
    nrow = int(np.ceil(len(panels) / float(ncol)))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.5 * ncol, 3.25 * nrow),
                             squeeze=False)
    for i, p in enumerate(panels):
        ax = axes[i // ncol][i % ncol]
        for m, col, nm in ((p["is_err"], C_ERR, "error"),
                           (~p["is_err"], C_CAT, "catch-correct")):
            ax.plot(p["pred"][m], p["y"][m], "o", ms=3.4, color=col, alpha=0.7,
                    mew=0, zorder=3, label=nm)
        lo = float(np.nanmin(np.r_[p["pred"], p["y"]]))
        hi = float(np.nanmax(np.r_[p["pred"], p["y"]]))
        ax.plot([lo, hi], [lo, hi], "-", color="#bbbbbb", lw=1.0, zorder=2)
        ax.set_title("%s\n$R^2$=%+.3f  r=%+.2f  p=%.3f  (%d trials, %d units)"
                     % (p["session"], p["r2"], p["r"], p["p"], p["n"],
                        p["n_units"]), fontsize=8.5, loc="left")
        ax.tick_params(labelsize=7.5)
        if i % ncol == 0:
            ax.set_ylabel("$\\log_{10}$ wait (s)", fontsize=8.5)
        if i // ncol == nrow - 1:
            ax.set_xlabel("predicted", fontsize=8.5)
        ax.grid(color="#f0f0f0", zorder=1)
        if i == 0:
            ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    for j in range(len(panels), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    fig.suptitle("Held-out predictions: %s, %d ms after %s, chronological "
                 "split\nthe second half of each session, predicted by a model "
                 "fitted on the first"
                 % (args.main_model, args.main_window * 1000,
                    ANCHOR_LABEL[args.anchor]), fontsize=12.5,
                 x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=165)
    plt.close(fig)


# ------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=None,
                    help="session ids; default is every verdicted Shamir/Popper session")
    ap.add_argument("--label", default="good")
    ap.add_argument("--windows", type=float, nargs="*",
                    default=[0.05, 0.1, 0.15, 0.2, 0.3],
                    help="the rat leaves the centre port at the minimum sample "
                         "time and is in the side port ~0.32 s later, so a window "
                         "much past 0.2 s runs into the next state and is dropped")
    ap.add_argument("--main_offset", type=float, default=0.0)
    ap.add_argument("--offset", type=float, nargs="*", default=[0.0],
                    help="start of each window relative to the anchor")
    ap.add_argument("--anchor", default="cue_end",
                    choices=("cue_end", "cue_start", "wait_start"),
                    help="wait_start is the positive control: decode_waiting_time.py "
                         "has already shown the population carries the wait there, "
                         "so if that comes out flat the machinery is at fault and "
                         "not the cue-end window")
    ap.add_argument("--drop_contaminated_trials", action="store_true",
                    help="instead of discarding a window that reaches the next "
                         "state, discard the trials in which it does")
    ap.add_argument("--main_window", type=float, default=0.2)
    ap.add_argument("--main_model", default="ridge",
                    choices=MODELS)
    ap.add_argument("--min_spikes_per_trial", type=float, default=2.0)
    ap.add_argument("--n_bins", type=int, default=10)
    ap.add_argument("--min_bin_frac", type=float, default=0.2)
    ap.add_argument("--max_overlap", type=float, default=0.05,
                    help="drop a window if more than this fraction of trials "
                         "reach the side port inside it")
    ap.add_argument("--min_trials", type=int, default=30)
    ap.add_argument("--min_units", type=int, default=5)
    ap.add_argument("--tag", default="")
    ap.add_argument("--replot", action="store_true",
                    help="redraw the figures from the csv files a previous run "
                         "wrote, without refitting anything")
    args = ap.parse_args()

    tag = ("_" + args.tag) if args.tag else ""
    if args.replot:
        df = pd.read_csv(os.path.join(OUT, "cue_end_wait_summary%s.csv" % tag))
        nd = pd.read_csv(os.path.join(OUT, "cue_end_wait_neurons%s.csv" % tag))
        pr = pd.read_csv(os.path.join(OUT, "cue_end_wait_predictions%s.csv" % tag))
        npath = os.path.join(OUT, "cue_end_wait_nulls%s.csv" % tag)
        nulls_df = pd.read_csv(npath) if os.path.exists(npath) else None
        null_r = (nulls_df.permuted.dropna().values if nulls_df is not None
                  else None)
        circ_r = (nulls_df.circular.dropna().values if nulls_df is not None
                  else None)
        if "anchor" in df.columns and len(df):
            args.anchor = str(df.anchor.iloc[0])
        pool_y, pool_p, panels = [], [], []
        for sid, g in pr.groupby("session", sort=True):
            yy, pp = g.y.values, g.pred.values
            ok = np.isfinite(yy) & np.isfinite(pp)
            if ok.sum() < 10 or np.std(pp[ok]) < 1e-12:
                continue
            pool_y.append((yy[ok] - yy[ok].mean()) / yy[ok].std())
            pool_p.append((pp[ok] - pp[ok].mean()) / pp[ok].std())
            row = df[(df.session == sid) & (df.model == args.main_model)
                     & (df.window_s == args.main_window)
                     & (df.offset_s == args.main_offset) & (df.split == "chrono")]
            panels.append({"session": sid, "rat": g.rat.iloc[0], "y": yy,
                           "pred": pp, "is_err": g.is_error.values.astype(bool),
                           "r2": float(row.r2.iloc[0]) if len(row) else np.nan,
                           "r": float(row.r.iloc[0]) if len(row) else np.nan,
                           "p": float(row.p_vs_shuffle.iloc[0]) if len(row) else np.nan,
                           "n": int(ok.sum()),
                           "n_units": int(row.n_units.iloc[0]) if len(row) else 0})
        pooled = None
        if pool_y:
            py, pp2 = np.concatenate(pool_y), np.concatenate(pool_p)
            r, pv = sstats.pearsonr(pp2, py)
            pooled = {"n": int(len(py)), "r": float(r), "p": float(pv),
                      "y": py, "pred": pp2}
        summary_figure(df, args, os.path.join(OUT, "cue_end_wait_summary%s.png"
                                              % tag), nd, null_r, pooled,
                       circ_r)
        scatter_figure(panels, args,
                       os.path.join(OUT, "cue_end_wait_scatters%s.png" % tag))
        print("redrew outputs/cue_end_wait_{summary,scatters}%s.png" % tag)
        return

    todo = sessions_to_run(args)
    if not todo:
        raise SystemExit("no sessions to run")
    print("%d session(s)\n" % len(todo))

    rng = np.random.RandomState(SEED)
    rows, panels, tallies, neurons, nulls, circs = [], [], [], [], [], []
    for s in todo:
        try:
            got = run_session(s, args, rng)
        except Exception as e:                       # noqa: BLE001
            print("   %s FAILED: %s: %s" % (s["session"], type(e).__name__, e))
            continue
        if not got:
            continue
        rows.extend(got["rows"])
        panels.append(got["panel"])
        neurons.extend(got["neurons"])
        nulls.append(got["null_r"])
        circs.append(got["circ_r"])
        tallies.append(dict(session=s["session"], rat=s["rat"], **got["tally"]))
        print("")

    if not rows:
        raise SystemExit("nothing came through")
    df = pd.DataFrame(rows)
    tag = ("_" + args.tag) if args.tag else ""
    df.to_csv(os.path.join(OUT, "cue_end_wait_summary%s.csv" % tag), index=False)
    pd.DataFrame(tallies).to_csv(
        os.path.join(OUT, "cue_end_wait_units%s.csv" % tag), index=False)

    # The held-out predictions themselves, so the figures can be redrawn
    # without refitting: the shuffles take the better part of an hour and a
    # plotting change should not cost that.
    pr = pd.concat([pd.DataFrame({"session": p["session"], "rat": p["rat"],
                                  "y": p["y"], "pred": p["pred"],
                                  "is_error": p["is_err"]})
                    for p in panels if p], ignore_index=True) if any(panels) \
        else pd.DataFrame()
    if len(pr):
        pr.to_csv(os.path.join(OUT, "cue_end_wait_predictions%s.csv"
                               % (("_" + args.tag) if args.tag else "")),
                  index=False)

    nd = pd.DataFrame(neurons)
    null_r = np.concatenate([n for n in nulls if len(n)]) if nulls else np.array([])
    circ_r = np.concatenate([c for c in circs if len(c)]) if circs else np.array([])
    if len(nd):
        nd.to_csv(os.path.join(OUT, "cue_end_wait_neurons%s.csv" % tag),
                  index=False)
    if len(null_r) or len(circ_r):
        n = max(len(null_r), len(circ_r))
        pd.DataFrame({"permuted": np.pad(null_r, (0, n - len(null_r)),
                                         constant_values=np.nan),
                      "circular": np.pad(circ_r, (0, n - len(circ_r)),
                                         constant_values=np.nan)}).to_csv(
            os.path.join(OUT, "cue_end_wait_nulls%s.csv" % tag), index=False)

    # Pooled across sessions. Each session's held-out predictions and true
    # waits are z-scored WITHIN that session before pooling, so a session with
    # a longer median wait or a louder population cannot create a correlation
    # between sessions that does not exist inside any of them. This is where
    # the power is: one session has ~140 usable trials, which cannot resolve a
    # correlation below about 0.17, and the pooled set has an order more.
    pool_y, pool_p = [], []
    for p in panels:
        if not p:
            continue
        yy, pp = np.asarray(p["y"]), np.asarray(p["pred"])
        ok = np.isfinite(yy) & np.isfinite(pp)
        if ok.sum() < 10 or np.std(pp[ok]) < 1e-12:
            continue
        pool_y.append((yy[ok] - yy[ok].mean()) / yy[ok].std())
        pool_p.append((pp[ok] - pp[ok].mean()) / pp[ok].std())
    pooled = None
    if pool_y:
        py, pp = np.concatenate(pool_y), np.concatenate(pool_p)
        r, pv = sstats.pearsonr(pp, py)
        pooled = {"n": int(len(py)), "r": float(r), "p": float(pv),
                  "y": py, "pred": pp}

    summary_figure(df, args, os.path.join(OUT, "cue_end_wait_summary%s.png" % tag),
                   nd, null_r, pooled, circ_r)
    scatter_figure(panels, args, os.path.join(OUT, "cue_end_wait_scatters%s.png" % tag))

    m = pick(df, args, "chrono")
    print("=" * 78)
    print("%d ms window, chronological split, %d sessions"
          % (args.main_window * 1000, m.session.nunique()))
    for kind in MODELS:
        k = m[m.model == kind]
        sig = int((k.p_vs_shuffle < 0.05).sum())
        print("  %-8s median R2 %+.4f  (range %+.3f to %+.3f)  "
              "%d/%d sessions beat the shuffle at p<0.05"
              % (kind, k.r2.median(), k.r2.min(), k.r2.max(), sig, len(k)))
    if pooled:
        print("  pooled across sessions (%s, z-scored within session): "
              "r = %+.4f, p = %.4g, n = %d held-out trials"
              % (args.main_model, pooled["r"], pooled["p"], pooled["n"]))
    if len(nd):
        print("  per neuron: %d neurons, r sd %.4f  (permuted %.4f, circularly "
              "shifted %.4f), %d at p<0.05 against %.0f expected"
              % (len(nd), nd.r.std(), (null_r.std() if len(null_r) else np.nan),
                 (circ_r.std() if len(circ_r) else np.nan),
                 int((nd.p < 0.05).sum()), 0.05 * len(nd)))
    print("wrote outputs/cue_end_wait_summary%s.{csv,png} and "
          "cue_end_wait_scatters%s.png" % (tag, tag))


if __name__ == "__main__":
    main()
