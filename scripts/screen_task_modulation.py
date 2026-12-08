# -*- coding: utf-8 -*-
"""Which neurons are task-modulated at all, and which should be dropped?

    python scripts/screen_task_modulation.py 20260923_105129 \
        --synced Z:\\Gil\\Shamir_1\\20260923_105129.rec\\20260923_105129.kilosort\\synced

A neuron is KEPT if its firing changes significantly from baseline around at
least one event of the task, and DROPPED if it changes around none of them.
Firing rate alone cannot make this call -- unit 436 is a perfectly healthy
well-isolated cell that simply does not care what the rat is doing -- so the
test is of modulation, not of rate.

WHAT COUNTS AS A RESPONSE
=========================
Two conditions, both on the same window:

  SIGNIFICANT   a sign-flip permutation test against an equal-width reference
                drawn just before the event, Holm-corrected across the 13
                windows, at --alpha.
  DEEP ENOUGH   the mean change is at least --min_depth spikes/s. Default
                0.7 sp/s, which over a 250 ms window is about 0.18 spikes per
                trial.

The depth term is what the earlier per-trial consistency bar was reaching for
and could not deliver. Consistency over a 250 ms window is capped at
1 - (fraction of trials with no spikes in EITHER window) / 2, so a sparse cell
cannot score above about 0.6 however real its response: units 225 and 479, at
24 and 29 sp/s, peak at 0.62 while being significant at the floor of the test
on five and seven windows. The bar therefore ranked neurons by how often they
are silent, not by whether they respond, and that is a firing-rate filter
under another name. Consistency is still computed under both tie rules and
written to the CSV, because it answers a different and useful question -- how
reliable is this response trial to trial -- just not this one.

THE SIX EVENTS
==============
centre poke   the rat pokes into the centre port: the end of wait_Cin, which
              is the state that sits waiting for exactly that.
cue start     the odour arrives: the start of stimulus_delivery_min.
cue end       the rat withdraws: the last end among the stimulus states.
side poke     entry to a side port.
reward        the valve opens: the start of water_L or water_R. This one only
              exists on rewarded trials, which is why the screen runs over
              EVERY sync-valid trial and not over the uncensored subset the
              waiting-time analysis uses -- a neuron that only speaks at
              reward would otherwise never get the chance.
leaving       side poke + FeedbackTime, on the trials where the rat gave up.

THE BASELINE, AND WHY IT IS WHERE IT IS
=======================================
`wait_Cin` is the state the task sits in while it waits for the animal to
start a trial, and it runs a median of 4.4 s. The baseline is a window inside
it, --base_from to --base_to seconds before the centre poke (default -2.0 to
-1.0), used only on trials where wait_Cin actually started early enough to
contain it. The rat is in the box and not engaged with any port, and no event
of the task is within a second.

The point of taking it there rather than from the ITI is that the ITI is a
fixed 1 s sitting immediately after drinking, so consummatory activity runs
straight into it.

What matters more than where it is: the baseline is measured on the SAME TRIAL
as the response and the test is paired. A neuron whose rate drifts over the
session, or an animal that slows down, moves baseline and response together
and cannot manufacture a result. That is the one confound this design removes
by construction.

THE TEST
========
Per neuron, per event, two windows: the quarter second before and the quarter
second after (reward also gets 0 to +0.5 s, since the lick and the consumption
follow). Wilcoxon signed-rank, two-sided, on the per-trial difference between
the window rate and that trial's baseline rate -- signed-rank rather than a
t-test because spike counts in a 250 ms window are small integers and nothing
about them is Gaussian.

That is twelve or thirteen tests per neuron, and testing until something is
significant is how everything becomes significant. The family is therefore
Holm-corrected WITHIN each neuron, so "modulated somewhere" is controlled at
--alpha across all the events tried, not per event.

A neuron is dropped only if it fails every one of them.

OUTPUT
    outputs/modulation_<session>.csv              every neuron x event x window
    outputs/modulation_<session>_summary.png      what was kept and dropped
    outputs/modulation_<session>_dropped.pdf      a page per dropped neuron
    outputs/modulation_<session>_kept.pdf         with --kept_pdf, for comparison
"""
from __future__ import print_function

import argparse
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats as sstats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_wait_rasters import rate, EVENT_COLOR, EVENT_SHORT, STIM_STATES, \
    WAIT_STATES, GAVE_UP, state_edges

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")

# (key, label, panel from, panel to)
EVENTS = [("centre_poke", "centre poke", -1.0, 1.0),
          ("cue_start", "stimulus starts", -0.5, 1.0),
          ("cue_end", "stimulus ends", -0.5, 1.0),
          ("side_poke", "side poke", -0.5, 1.5),
          ("reward", "reward valve", -0.5, 1.5),
          ("leaving", "leaves the port", -1.5, 1.0)]

# (event, from, to) -- the windows actually tested
TESTS = [("centre_poke", -0.25, 0.0), ("centre_poke", 0.0, 0.25),
         ("cue_start", -0.25, 0.0), ("cue_start", 0.0, 0.25),
         ("cue_end", -0.25, 0.0), ("cue_end", 0.0, 0.25),
         ("side_poke", -0.25, 0.0), ("side_poke", 0.0, 0.25),
         ("reward", -0.25, 0.0), ("reward", 0.0, 0.25), ("reward", 0.0, 0.5),
         ("leaving", -0.25, 0.0), ("leaving", 0.0, 0.25)]

C_REW, C_ERR, C_CAT = "#6b5bbd", "#b3471f", "#2d6a9f"
EV_COL = dict(EVENT_COLOR)
EV_COL.update({"centre_poke": "#9ec4a8", "side_poke": "#2f7d5c",
               "reward": "#17503a"})
EV_SHORT = dict(EVENT_SHORT)
EV_SHORT.update({"centre_poke": "centre poke", "side_poke": "side poke",
                 "reward": "reward"})


def holm(p):
    """Holm-Bonferroni adjusted p-values, order preserved."""
    p = np.asarray(p, dtype=float)
    ok = np.isfinite(p)
    out = np.full(len(p), np.nan)
    idx = np.where(ok)[0]
    if not len(idx):
        return out
    order = idx[np.argsort(p[idx])]
    m = len(order)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (m - i) * p[j])
        out[j] = min(run, 1.0)
    return out


def build(sdir, args):
    trials = pd.read_parquet(os.path.join(sdir, "trials.parquet"))
    units = pd.read_parquet(os.path.join(sdir, "units.parquet"))
    states = pd.read_parquet(os.path.join(sdir, "state_events.parquet"))

    tt = trials[trials.sync_valid.astype(bool)].copy()
    if "overlaps_recording_gap" in tt.columns:
        tt = tt[~tt.overlaps_recording_gap.fillna(False).astype(bool)]
    tt = tt.sort_values("trial_id")

    cue_s, cue_e = state_edges(states, STIM_STATES)
    side_s, _ = state_edges(states, WAIT_STATES)
    wc_s, wc_e = state_edges(states, ["wait_Cin"])
    rew_s, _ = state_edges(states, ["water_L", "water_R"])
    gave_up = set(states[states.state_name == GAVE_UP].trial_id.astype(int))

    tid = tt.trial_id.astype(int).values
    fb = tt.FeedbackTime.astype(float).values
    leaving = {t: side_s[t] + f for t, f in zip(tid, fb)
               if t in side_s and np.isfinite(f) and t in gave_up}

    iti_s, _ = state_edges(states, ["ITI"])
    anchors = {"centre_poke": {t: wc_e[t] for t in tid if t in wc_e},
               "cue_start": {t: cue_s[t] for t in tid if t in cue_s},
               "cue_end": {t: cue_e[t] for t in tid if t in cue_e},
               "side_poke": {t: side_s[t] for t in tid if t in side_s},
               "reward": {t: rew_s[t] for t in tid if t in rew_s},
               "leaving": leaving}

    # The baseline window must lie inside wait_Cin on that trial, or the
    # "baseline" is whatever the previous trial was still doing. The widest
    # window tested also has to fit, hence base_from rather than base_to.
    base = {}
    for t in tid:
        if t not in wc_e or t not in wc_s:
            continue
        if (wc_e[t] - wc_s[t]) >= (-args.base_from):
            base[t] = wc_e[t]            # window is relative to the centre poke
    # The trial epoch: from the centre poke to the start of the ITI. This is
    # the reference that separates a RESPONSE from a STATE CHANGE. A unit that
    # is simply quieter throughout a trial has no window that stands out from
    # the rest of that trial; a unit that reacts to an event does. Comparing
    # instead to a window just before the event cannot tell them apart,
    # because a step down at trial onset makes every pair of windows across
    # the onset differ -- which is how 436 and 10010 were called responsive.
    trial_epoch = {}
    for t in tid:
        if t in wc_e and t in iti_s and iti_s[t] > wc_e[t]:
            trial_epoch[t] = (wc_e[t], float(iti_s[t] - wc_e[t]))
    cls = np.where(tt.ChoiceCorrect.astype(float).values == 0, "error",
                   np.where(tt.CatchTrial.fillna(0).astype(int).values == 1,
                            "catch-correct", "rewarded"))
    return (trials, units, tt, tid, anchors, base,
            dict(zip(tid, cls)), trial_epoch)


def load_selection(sdir, tid, unit_ids, ignore=False):
    """Which trials each unit was actually present for -- from the verdicts.

    unit_trial_selection.parquet carries one true/false per (unit, trial),
    materialised from the stability windows marked in the review tool. Every
    unit has a row for every trial and a unit nobody restricted is True
    throughout, so there is no absent-means-everything rule to remember.

    This screen ignored the file until now, which meant testing neurons on
    trials the curator had already recorded them as absent for. Unit 30 of
    20260923_105129 falls off the probe at trial 530 and is marked to keep
    0-521; the screen was reading all 651. Six other responsive units were
    marked and read in full the same way.
    """
    nT, nU = len(tid), len(unit_ids)
    keep = np.ones((nT, nU), dtype=bool)
    path = os.path.join(sdir, "unit_trial_selection.parquet")
    if ignore:
        print("   --ignore_selection: curator trial selections NOT applied")
        return keep, []
    if not os.path.exists(path):
        print("   NOTE: no unit_trial_selection.parquet here -- every trial "
              "used. Re-run the pipeline for this session to add it.")
        return keep, []
    sel = pd.read_parquet(path)
    tpos = {int(x): i for i, x in enumerate(tid)}
    upos = {int(u): j for j, u in enumerate(unit_ids)}
    sel = sel[sel.unit_id.isin(upos) & sel.trial_id.isin(tpos)]
    off = sel[~sel.selected.astype(bool)]
    if len(off):
        keep[off.trial_id.map(tpos).to_numpy(),
             off.unit_id.map(upos).to_numpy()] = False
    n = keep.sum(axis=0)
    restricted = [(int(unit_ids[j]), int(n[j])) for j in range(nU)
                  if n[j] < nT]
    if restricted:
        print("   %d of %d units carry a trial selection:" % (len(restricted), nU))
        for u, k in sorted(restricted, key=lambda r: r[1]):
            print("      unit %-6d keeps %d of %d trials" % (u, k, nT))
    else:
        print("   no unit is restricted by a trial selection")
    return keep, restricted


def restrict_spikes(spu, tid, tid_u):
    """Re-index a (trial_index, spike_time) pair onto a subset of trials."""
    idx, st = spu
    tpos = {int(x): i for i, x in enumerate(tid)}
    remap = np.full(len(tid), -1, dtype=int)
    for k, x in enumerate(tid_u):
        remap[tpos[int(x)]] = k
    new = remap[np.asarray(idx, dtype=int)]
    m = new >= 0
    return new[m], np.asarray(st)[m]


def counts(path, unit_ids, tid, anchors, base, args, trial_epoch=None,
           keep=None):
    """Per trial: baseline count, and the count in every tested window."""
    uidx = {u: i for i, u in enumerate(unit_ids)}
    tidx = {t: i for i, t in enumerate(tid)}
    nT, nU = len(tid), len(unit_ids)
    widths = sorted(set(round(b - a, 6) for _e, a, b in TESTS))
    B = {w: np.full((nT, nU), np.nan) for w in widths}
    W = {k: np.full((nT, nU), np.nan) for k in
         set((e, a, b) for e, a, b in TESTS)}
    # which trials have each anchor / the baseline
    has_b = np.array([t in base for t in tid])
    # `base` maps a trial to the time the baseline window is measured FROM,
    # which is the centre poke in the real screen and a random moment in the
    # null check.
    anc = {e: np.array([anchors[e].get(t, np.nan) for t in tid])
           for e in anchors}
    bt = np.array([base.get(t, np.nan) for t in tid])
    te = trial_epoch or {}
    t0 = np.array([te[t][0] if t in te else np.nan for t in tid])
    tdur = np.array([te[t][1] if t in te else np.nan for t in tid])
    T = np.full((nT, nU), np.nan)
    T[np.isfinite(t0)] = 0.0

    # A LOCAL reference just before each event, same width as the window it
    # is compared to. This is what separates an event response from a
    # sustained state difference. Units 10010 and 10012 fire ~1.2 sp/s while
    # the rat waits and ~0.03 once a trial is under way, so EVERY window
    # inside the trial is suppressed relative to a pre-poke baseline and the
    # neuron is credited with six separate "responses" to six events it is
    # not reacting to. Against a reference 350 ms before the same event, a
    # flat offset cancels and only a transient survives.
    L = {(e, w): np.full((nT, nU), np.nan) for e in anchors for w in widths}
    for k in W:
        e, a, b = k
        W[k][np.isfinite(anc[e])] = 0.0
    for (e, w) in L:
        L[(e, w)][np.isfinite(anc[e])] = 0.0
    for w in widths:
        B[w][has_b] = 0.0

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
        s = d.spike_time_in_trial.to_numpy()
        rb = s - bt[ti]
        # THE BASELINE WINDOW IS THE SAME WIDTH AS THE WINDOW IT IS COMPARED
        # TO, and ends at --base_to. A 1 s baseline against a 0.25 s response
        # is not exchangeable for a sparse neuron: at 0.35 sp/s you see a
        # spike in 29% of 1 s windows and 8% of 250 ms windows, so the paired
        # test reads "suppressed" for any quiet cell whatever the task did.
        # Unit 436 was called modulated by exactly that, baseline 0.353 sp/s
        # against a response of 0.000. Equal widths make the two counts
        # directly comparable and the test exact under the null.
        for w in widths:
            m = (rb >= args.base_to - w) & (rb < args.base_to)
            if m.any():
                np.add.at(B[w], (ti[m], u[m]), 1)
        for k in W:
            e, a, b = k
            r = s - anc[e][ti]
            m = (r >= a) & (r < b)
            if m.any():
                np.add.at(W[k], (ti[m], u[m]), 1)
        for (e, w) in L:
            r = s - anc[e][ti]
            m = (r >= args.local_to - w) & (r < args.local_to)
            if m.any():
                np.add.at(L[(e, w)], (ti[m], u[m]), 1)
        rt = s - t0[ti]
        m = (rt >= 0) & (rt < tdur[ti])
        if m.any():
            np.add.at(T, (ti[m], u[m]), 1)
    if keep is not None:
        # A trial the curator excluded for this unit is not a trial with zero
        # spikes -- it is a trial with no measurement. NaN, not 0, so the
        # paired test drops it rather than scoring it as silence.
        bad = ~keep
        for w in B:
            B[w][bad] = np.nan
        for k in W:
            W[k][bad] = np.nan
        for k in L:
            L[k][bad] = np.nan
        T[bad] = np.nan
    return B, W, L, (T, tdur)


def screen(units, unit_ids, B, W, L, TR, args, rng=None):
    """Sign-flip permutation per neuron per window against its own baseline.

    WHY NOT WILCOXON, WHICH THIS USED FIRST
    ---------------------------------------
    These are sparse neurons. In a 250 ms window a cell at 0.3 sp/s fires
    nothing on 93% of trials, so most paired differences are exactly zero and
    the rest take a handful of discrete values. Wilcoxon drops the zeros and
    then leans on a normal approximation over heavily tied ranks, which is not
    valid there. Measured rather than argued: with the anchors moved to a
    random moment inside wait_Cin, where nothing task-related happens, the
    Wilcoxon version called 37% of neurons modulated at a nominal alpha of
    0.05. A screen that keeps a third of the neurons it should drop is worse
    than no screen, because it looks principled.

    The sign flip is exact instead of approximate. Under the null the response
    window and the baseline window are two draws from the same process, so the
    paired difference is symmetric about zero and flipping its sign changes
    nothing. The permutation distribution of the mean difference is therefore
    the exact null, ties and all, with no distributional assumption to break.

    Vectorised across neurons: one matrix product gives every neuron's null at
    once, so the exact test costs less than the approximate one did.
    """
    if rng is None:
        rng = np.random.RandomState(args.seed)
    nU = len(unit_ids)
    P = args.n_perm
    pmat = np.ones((len(TESTS), nU))
    obs = np.full((len(TESTS), nU), np.nan)
    rsp = np.full((len(TESTS), nU), np.nan)
    bas = np.full((len(TESTS), nU), np.nan)
    nn = np.zeros((len(TESTS), nU), dtype=int)

    pmat_l = np.ones((len(TESTS), nU))
    pmat_t = np.ones((len(TESTS), nU))
    obs_t = np.full((len(TESTS), nU), np.nan)
    trr = np.full((len(TESTS), nU), np.nan)
    cons_l = np.full((len(TESTS), nU), np.nan)
    cons_b = np.full((len(TESTS), nU), np.nan)
    cons_fail = np.full((len(TESTS), nU), np.nan)
    cons_half = np.full((len(TESTS), nU), np.nan)
    obs_l = np.full((len(TESTS), nU), np.nan)
    loc = np.full((len(TESTS), nU), np.nan)

    Tc, Tdur = TR
    Trate = np.where(np.isfinite(Tc), Tc / Tdur[:, None], np.nan)

    def perm_p(X, Y, wx, wy, rng):
        """wy may be a scalar width or None, meaning Y is already a rate."""
        valid = np.isfinite(X) & np.isfinite(Y)
        yr = Y if wy is None else Y / wy
        D = np.where(valid, X / wx - yr, 0.0)
        cnt = valid.sum(axis=0)
        ok = cnt >= args.min_trials
        mean = np.where(ok, D.sum(axis=0) / np.maximum(cnt, 1), np.nan)
        ref = np.where(ok, np.where(valid, yr, 0.0).sum(axis=0)
                       / np.maximum(cnt, 1), np.nan)
        res = np.where(ok, np.where(valid, X / wx, 0.0).sum(axis=0)
                       / np.maximum(cnt, 1), np.nan)
        S = rng.choice([-1.0, 1.0], size=(args.n_perm, D.shape[0]))
        null = S.dot(D) / np.maximum(cnt, 1)
        p = np.where(ok, ((np.abs(null) >= np.abs(mean)).sum(axis=0) + 1.0)
                     / (args.n_perm + 1.0), np.nan)
        # CONSISTENCY: on what fraction of trials does the difference actually
        # point the way the mean says? A permutation test says the average
        # moved; it does not say the neuron did this on most trials, and a
        # sparse cell can clear it on a handful. Ties -- both windows empty,
        # which is most trials for a quiet neuron -- count as NOT showing it,
        # because a trial with no spikes either side does not show higher or
        # lower activity.
        sgn = np.sign(D) * np.sign(mean)[None, :]
        same = np.where(valid & (sgn > 0), 1.0, 0.0).sum(axis=0)
        ties = np.where(valid & (D == 0), 1.0, 0.0).sum(axis=0)
        cons = np.where(ok, same / np.maximum(cnt, 1), np.nan)
        # Ties counted as half. A trial with no spikes in either window is
        # evidence for neither direction, and scoring it as a failure makes
        # the bar depend on firing rate rather than on reliability. This is
        # the quantity ROC calls AUC, and it is the natural probabilistic
        # reading of "on what fraction of trials does the neuron do this".
        cons_h = np.where(ok, (same + 0.5 * ties) / np.maximum(cnt, 1), np.nan)
        return p, mean, ref, res, cnt, ok, (cons if args.tie_rule == "fail"
                                            else cons_h), cons, cons_h

    for i, (e, a, b) in enumerate(TESTS):
        w = round(b - a, 6)
        X, Y = W[(e, a, b)], B[w]
        # The primary test: this window against a reference just before the
        # SAME event.
        #
        # The rest of the trial was tried as the reference and is worse: it is
        # dominated by the several seconds the rat spends waiting at the side
        # port, so almost every window differs from it (137 of 138 neurons
        # "responsive", and 38% false positives in the null check). The local
        # reference validates at 1.0% against a nominal 5%.
        pl, ml, rl, _rs, _c, _o, cl, clf, clh = perm_p(
            X, L[(e, w)], b - a, w, rng)
        cons_fail[i], cons_half[i] = clf, clh
        pmat_l[i], obs_l[i], loc[i], cons_l[i] = pl, ml, rl, cl
        # kept as a reported column, not as the criterion
        pt, mt, rt_, _a2, _b2, _c2, ct, _cf, _ch = perm_p(
            X, Trate, b - a, None, rng)
        pmat_t[i], obs_t[i], trr[i] = pt, mt, rt_
        valid = np.isfinite(X) & np.isfinite(Y)
        D = np.where(valid, X / (b - a) - Y / w, 0.0)
        cnt = valid.sum(axis=0)
        nn[i] = cnt
        ok = cnt >= args.min_trials
        if not ok.any():
            continue
        pb, mb, rb, sb, cb, okb, consb, _bf, _bh = perm_p(
            X, Y, b - a, w, rng)
        pmat[i], obs[i], bas[i], rsp[i] = pb, mb, rb, sb
        nn[i] = cb
        cons_b[i] = consb

    rows = []
    for j, u in enumerate(unit_ids):
        adj = holm(pmat[:, j])
        adl = holm(pmat_l[:, j])
        # A window counts when the effect is SIGNIFICANT and DEEP ENOUGH TO
        # MATTER: at least --min_depth spikes/s away from its reference.
        # Per-trial consistency is still computed and printed on every page,
        # but it no longer gates. In a 250 ms window it is capped at
        # 1 - (fraction of trials with no spikes in either window) / 2, so it
        # scores a neuron by how often it is silent rather than by how it
        # responds -- which is a firing-rate filter wearing a different name.
        sig = np.isfinite(adj) & (adj < args.alpha)
        sig = sig & (np.abs(np.nan_to_num(obs[:, j])) >= args.min_depth)
        sig = sig & (np.nan_to_num(cons_b[:, j]) >= args.min_consistency)
        sil = np.isfinite(adl) & (adl < args.alpha)
        sil = sil & (np.abs(np.nan_to_num(obs_l[:, j])) >= args.min_depth)
        sil = sil & (np.nan_to_num(cons_l[:, j]) >= args.min_consistency)
        if args.criterion == "local":
            keep = bool(sil.any())
        elif args.criterion == "baseline":
            keep = bool(sig.any())
        else:
            keep = bool(sil.any() or sig.any())
        for i, (e, a, b) in enumerate(TESTS):
            rows.append(dict(unit_id=u, event=e, win_from=a, win_to=b,
                             n_trials=int(nn[i, j]),
                             base_sp_s=float(bas[i, j]),
                             local_sp_s=float(loc[i, j]),
                             trial_sp_s=float(trr[i, j]),
                             resp_sp_s=float(rsp[i, j]),
                             change_vs_base=float(obs[i, j]),
                             change_vs_local=float(obs_l[i, j]),
                             change_vs_trial=float(obs_t[i, j]),
                             p_base=float(pmat[i, j]),
                             p_holm_base=float(adj[i]) if np.isfinite(adj[i])
                             else np.nan,
                             consistency_base=float(cons_b[i, j]),
                             sig_base=bool(sig[i]),
                             p_local=float(pmat_l[i, j]),
                             p_trial=float(pmat_t[i, j]),
                             p_holm=float(adl[i]) if np.isfinite(adl[i])
                             else np.nan,
                             consistency=float(cons_l[i, j]),
                             cons_ties_fail=float(cons_fail[i, j]),
                             cons_ties_half=float(cons_half[i, j]),
                             significant=bool(sil[i]),
                             unit_modulated=keep))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- figures
def draw(unit, sp, tid, anchors, cls, sid, df_u, bin_s, sigma_s, verdict,
         mean_rate, n_all=None):
    idx, st = sp
    order = np.argsort([{"rewarded": 0, "catch-correct": 1,
                         "error": 2}[cls[t]] for t in tid], kind="stable")
    row_of = np.empty(len(tid), dtype=int)
    row_of[order] = np.arange(len(tid))
    klass = np.array([cls[t] for t in tid])
    n = len(tid)

    fig = plt.figure(figsize=(19.5, 7.3))
    gs = fig.add_gridspec(3, len(EVENTS), height_ratios=[0.72, 3.3, 1.0],
                          left=0.05, right=0.993, top=0.845, bottom=0.082,
                          hspace=0.17, wspace=0.13)
    rmax, rate_axes = 0.0, []
    for c, (key, title, lo, hi) in enumerate(EVENTS):
        a = np.array([anchors[key].get(t, np.nan) for t in tid])
        rel = (st - a[idx]) if len(idx) else np.array([])

        axs = fig.add_subplot(gs[0, c])
        rows = []
        for k2, _t2, _l, _h in EVENTS:
            if k2 == key:
                continue
            e = np.array([anchors[k2].get(t, np.nan) for t in tid]) - a
            e = e[np.isfinite(e)]
            if len(e):
                rows.append((float(np.median(e)), k2, e))
        rows.sort()
        for yi, (med, k2, e) in enumerate(rows):
            p5, p95 = float(np.percentile(e, 5)), float(np.percentile(e, 95))
            col = EV_COL.get(k2, "#5f9e7b")
            axs.plot([max(p5, lo), min(p95, hi)], [yi, yi], "-", lw=2.6,
                     color=col, solid_capstyle="butt", alpha=0.85)
            if p5 < lo:
                axs.plot([lo], [yi], "<", ms=3.5, color=col)
            if p95 > hi:
                axs.plot([hi], [yi], ">", ms=3.5, color=col)
            if lo <= med < hi:
                axs.plot([med], [yi], "o", ms=4.0, color="white", mec=col,
                         mew=1.3, zorder=4)
            axs.annotate("%s %+.2f" % (EV_SHORT.get(k2, k2), med), (lo, yi),
                         xytext=(3, 0), textcoords="offset points",
                         fontsize=5.9, color=col, ha="left", va="center",
                         bbox=dict(facecolor="white", alpha=0.8, lw=0, pad=0.7),
                         zorder=6)
        axs.set_ylim(max(len(rows) - 0.4, 0.6), -0.6)
        axs.set_xlim(lo, hi)
        axs.axvline(0, color="#000000", lw=1.0)
        axs.set_yticks([])
        axs.tick_params(labelbottom=False, length=0)
        for s_ in ("top", "right", "left"):
            axs.spines[s_].set_visible(False)
        axs.set_title(title, fontsize=9.5, pad=6)
        if c == 0:
            axs.set_ylabel("other\nevents", fontsize=6.8, rotation=0,
                           ha="right", va="center", labelpad=5)

        ax = fig.add_subplot(gs[1, c])
        m = np.isfinite(rel) & (rel >= lo) & (rel < hi)
        if m.any():
            cols = np.where(klass[idx[m]] == "error", C_ERR,
                            np.where(klass[idx[m]] == "catch-correct", C_CAT,
                                     C_REW))
            ax.scatter(rel[m], row_of[idx[m]] + 0.5, s=0.75, c=cols,
                       marker="|", linewidths=0.55, zorder=3,
                       rasterized=True)
        ax.axvline(0, color="#000000", lw=1.0, zorder=5)
        cum = 0
        for nm in ("rewarded", "catch-correct"):
            cum += int((klass == nm).sum())
            ax.axhline(cum, color="#777777", lw=0.9, ls="--", zorder=5)
        ax.set_xlim(lo, hi)
        ax.set_ylim(n, 0)
        ax.tick_params(labelbottom=False, labelsize=8)
        if c == 0:
            ax.set_ylabel("trial (rewarded / catch-correct / error)",
                          fontsize=8.5)
        else:
            ax.tick_params(labelleft=False)

        axr = fig.add_subplot(gs[2, c])
        for nm, col in (("rewarded", C_REW), ("catch-correct", C_CAT),
                        ("error", C_ERR)):
            mask = (klass == nm) & np.isfinite(a)
            if not mask.any():
                continue
            sel = mask[idx] if len(idx) else np.array([], dtype=bool)
            x, r = rate(rel[sel & np.isfinite(rel)] if len(idx)
                        else np.array([]), int(mask.sum()), lo, hi,
                        bin_s, sigma_s)
            axr.plot(x, r, color=col, lw=1.4)
            rmax = max(rmax, float(r.max()) if len(r) else 0.0)
        axr.axvline(0, color="#000000", lw=1.0)
        axr.set_xlim(lo, hi)
        axr.set_xlabel("time from %s (s)" % title, fontsize=8)
        axr.tick_params(labelsize=7.5)
        if c == 0:
            axr.set_ylabel("sp/s", fontsize=9)
        else:
            axr.tick_params(labelleft=False)
        axr.grid(color="#f0f0f0")
        rate_axes.append(axr)

        # what the test said about this event
        d = df_u[df_u.event == key]
        if len(d):
            best = d.loc[d.p_holm.idxmin()] if d.p_holm.notna().any() else None
            if best is not None and np.isfinite(best.p_holm):
                axr.set_title(u"p(Holm) %.3g   Δ %+.2f sp/s%s" %
                              (best.p_holm, best.change_vs_local,
                               "  *" if best.significant else ""),
                              fontsize=7.5, loc="right",
                              color=("#b3471f" if best.significant else "#777777"))
    for axr in rate_axes:
        axr.set_ylim(0, max(rmax * 1.1, 1.0))

    nr = int((klass == "rewarded").sum())
    nc = int((klass == "catch-correct").sum())
    ne = int((klass == "error").sum())
    fig.suptitle("%s   unit %d   %.2f sp/s   %s%s\n"
                 "%d rewarded (purple), %d catch-correct (blue), %d error "
                 "(red)    baseline = the window before the centre poke, same "
                 "trial    rate = %g ms bins, Gaussian sigma %g ms"
                 % (sid, unit, mean_rate, verdict,
                    "" if n_all is None or n_all == n else
                    "   [%d of %d trials -- the rest marked absent]"
                    % (n, n_all), nr, nc, ne,
                    bin_s * 1000, sigma_s * 1000),
                 fontsize=10, x=0.010, ha="left")
    return fig


def summary_figure(df, units, path, sid, args, groups):
    per = df.groupby("unit_id").agg(modulated=("unit_modulated", "first")).reset_index()
    nresp, nstate, ndrop = groups

    fig = plt.figure(figsize=(12.6, 5.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1.0], left=0.075,
                          right=0.98, top=0.8, bottom=0.14, wspace=0.26)

    ax = fig.add_subplot(gs[0, 0])
    ev = [e for e, _l, _a, _b in EVENTS]
    frac = [100.0 * df[(df.event == e) & df.significant].unit_id.nunique()
            / max(len(per), 1) for e in ev]
    ax.bar(np.arange(len(ev)), frac, color=[EV_COL.get(e, "#5f9e7b") for e in ev],
           zorder=3)
    ax.set_xticks(np.arange(len(ev)))
    ax.set_xticklabels([dict((e, l) for e, l, _a, _b in EVENTS)[e] for e in ev],
                       rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("% of neurons significant there")
    ax.set_title("where the modulation is (Holm-corrected within neuron)",
                 fontsize=10, loc="left")
    ax.grid(axis="y", color="#eeeeee", zorder=1)

    ax = fig.add_subplot(gs[0, 1])
    vals = [nresp, nstate, ndrop]
    ax.bar([0, 1, 2], vals, color=["#2f7d5c", "#8c6d3f", "#b3471f"], zorder=3)
    for x, v in enumerate(vals):
        ax.text(x, v, " %d" % v, ha="center", va="bottom", fontsize=11)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["responsive" + chr(10) + "(transient at an event)",
                        "state only" + chr(10) + "(trial vs between)",
                        "neither" + chr(10) + "(dropped)"], fontsize=8.2)
    ax.set_ylabel("neurons")
    ax.set_title("%d responsive, %d state only, %d dropped, of %d"
                 % (nresp, nstate, ndrop, len(per)), fontsize=9.5, loc="left")
    ax.grid(axis="y", color="#eeeeee", zorder=1)

    fig.suptitle("%s: task modulation screen, %d %s units, alpha %.3g\n"
                 "%d windows per neuron across 6 events, sign-flip permutation "
                 "against a reference just before the same event (equal "
                 "widths), Holm-corrected within neuron%s"
                 % (sid, len(per), args.label, args.alpha, len(TESTS),
                    ("    null check: %.1f%% false positives"
                     % (100 * args.null_rate)) if args.null_rate is not None
                    else ""),
                 fontsize=11, x=0.012, ha="left")
    fig.savefig(path, dpi=165)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session_id")
    ap.add_argument("--synced", required=True)
    ap.add_argument("--label", default="good")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--base_from", type=float, default=-2.0,
                    help="how much of wait_Cin a trial must have for its "
                         "baseline to be usable")
    ap.add_argument("--base_to", type=float, default=-1.0,
                    help="the baseline window ENDS here, relative to the "
                         "centre poke, and is as wide as whatever it is "
                         "being compared to")
    ap.add_argument("--null_check", type=int, default=0,
                    help="run N rounds with every anchor moved to a random "
                         "time inside the pre-poke epoch, to measure the "
                         "false-positive rate of the whole procedure")
    ap.add_argument("--min_trials", type=int, default=15)
    ap.add_argument("--n_perm", type=int, default=5000,
                    help="sign flips per window; the test is exact in the "
                         "limit and this sets its resolution")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--criterion", default="local",
                    choices=("local", "baseline", "either"),
                    help="local: the window must differ from the REST OF THE "
                         "TRIAL, which is what makes it a response rather "
                         "than a sustained state difference. "
                         "baseline: the old pre-poke comparison. either: both.")
    ap.add_argument("--local_to", type=float, default=-0.35,
                    help="the local reference window ends here, relative to "
                         "the event")
    ap.add_argument("--null_gap", type=float, default=0.8,
                    help="minimum separation between the two random windows "
                         "in the null check, so they cannot share spikes")
    ap.add_argument("--bin_ms", type=float, default=1.0)
    ap.add_argument("--sigma_ms", type=float, default=30.0)
    ap.add_argument("--tie_rule", default="half",
                    choices=("half", "fail"),
                    help="how a trial with no spikes in either window "
                         "counts toward consistency")
    ap.add_argument("--min_depth", type=float, default=0.7,
                    help="smallest change from the reference, in spikes per "
                         "second, that counts as a response. 0.7 sp/s over a "
                         "250 ms window is ~0.18 spikes per trial; below that "
                         "a neuron can be significant and still contribute "
                         "nothing to any population measure.")
    ap.add_argument("--min_consistency", type=float, default=0.0,
                    help="fraction of individual trials on which the "
                         "difference must point the same way as the mean. "
                         "Ties count as failures: a trial with no spikes "
                         "in either window does not show the effect.")
    ap.add_argument("--ignore_selection", action="store_true",
                    help="test every trial even where the curator marked the "
                         "unit as absent. For reproducing older runs only.")
    ap.add_argument("--pdf_dpi", type=int, default=85)
    ap.add_argument("--png_units", default="",
                    help="comma-separated unit ids to also save as png")
    ap.add_argument("--no_kept_pdf", action="store_true",
                    help="skip the PDF of the neurons that passed. Both are "
                         "written by default: a screen is only checkable if "
                         "you can see what it kept as well as what it threw "
                         "away.")
    args = ap.parse_args()
    args.null_rate = None

    sid, sdir = args.session_id, args.synced
    (trials, units, tt, tid, anchors, base, cls,
     trial_epoch) = build(sdir, args)
    print("%s: %d sync-valid trials, baseline available on %d"
          % (sid, len(tid), len(base)))
    for e in anchors:
        print("   %-12s on %d trials" % (e, len(anchors[e])))

    good = units[units.quality_label.astype(str) == args.label]
    unit_ids = [int(u) for u in good.unit_id.values]
    print("   %d %s units" % (len(unit_ids), args.label))
    keep, restricted = load_selection(sdir, tid, unit_ids,
                                      args.ignore_selection)
    kept_tid = {int(u): [tid[i] for i in range(len(tid)) if keep[i, j]]
                for j, u in enumerate(unit_ids)}

    spath = os.path.join(sdir, "spikes.parquet")

    if args.null_check:
        # Move every event to a random moment EARLIER in the same wait_Cin,
        # where by construction nothing task-related happens, keeping the
        # baseline where it is. Whatever fraction of neurons the procedure
        # then calls modulated is its false-positive rate -- not the nominal
        # alpha, the real one, including Holm, including the unequal trial
        # counts, including the sparseness of these units.
        wc_s, wc_e = state_edges(pd.read_parquet(
            os.path.join(sdir, "state_events.parquet")), ["wait_Cin"])
        # BOTH windows are drawn the same way. The first version of this check
        # moved only the events and left the baseline where it is, just before
        # the poke -- and reported 36% because that is not a null: firing
        # genuinely differs between a random moment in the waiting period and
        # the moment just before the rat commits, and the test was right to
        # say so. A null needs the two windows to be exchangeable, so here
        # both are placed at independent random offsets inside the same
        # wait_Cin, separated by at least --null_gap so they cannot share
        # spikes. Whatever this reports IS the procedure's false-positive rate.
        rng = np.random.RandomState(0)
        fr = []
        for rep in range(args.null_check):
            usable = []
            for t in tid:
                if t in base and t in wc_s and (wc_e[t] - wc_s[t]) >= 4.0:
                    usable.append(t)
            fake, fbase = {}, {}
            for t in usable:
                L = wc_e[t] - wc_s[t]
                for _try in range(20):
                    u1 = rng.uniform(1.0, L - 0.3)
                    u2 = rng.uniform(1.0, L - 0.3)
                    if abs(u1 - u2) >= args.null_gap:
                        break
                else:
                    continue
                fake[t] = wc_e[t] - u1
                # counts() places the baseline at [bt + base_to - w, bt +
                # base_to), so putting it at absolute A needs bt = A - base_to
                fbase[t] = (wc_e[t] - u2) - args.base_to
            fakes = {e: dict(fake) for e in anchors}
            print("      null round %d: %d trials carry both windows"
                  % (rep + 1, len(fake)))
            Bn, Wn, Ln, Tn = counts(spath, unit_ids, tid, fakes, fbase,
                                    args, trial_epoch, keep=keep)
            dn = screen(units, unit_ids, Bn, Wn, Ln, Tn, args,
                        np.random.RandomState(1000 + rep))
            f = float(dn.groupby("unit_id").unit_modulated.first().mean())
            fr.append(f)
            print("   null round %d: %.1f%% of neurons called modulated"
                  % (rep + 1, 100 * f))
        args.null_rate = float(np.mean(fr))
        print("   NULL CHECK: %.1f%% called modulated (alpha = %.3g); "
              "n = %d rounds" % (100 * np.mean(fr), args.alpha, len(fr)))

    B, W, L, TR = counts(spath, unit_ids, tid, anchors, base, args,
                         trial_epoch, keep=keep)
    df = screen(units, unit_ids, B, W, L, TR, args)
    df.insert(0, "session", sid)
    df.to_csv(os.path.join(OUT, "modulation_%s.csv" % sid), index=False)

    # THREE GROUPS, not two.
    #
    # responsive  something transient happens around at least one event: the
    #             window differs from a reference 350 ms before that SAME
    #             event. That is a response.
    # state       nothing transient anywhere, but firing inside the trial
    #             differs from the pre-poke baseline. Units 10010 and 10012
    #             are the shape: about 1.2 sp/s while the rat waits and 0.03
    #             once a trial is under way, the same at every event. It is
    #             not a response to anything, but it is a real difference
    #             between being in a trial and being between them, so it gets
    #             its own list instead of being thrown away.
    # dropped     neither.
    g = df.groupby("unit_id").unit_modulated.first()
    anyb = set(df[df.sig_base].unit_id.unique())
    resp, state, dropped = [], [], []
    for u, v in g.items():
        if bool(v):
            resp.append(int(u))
        elif u in anyb:
            state.append(int(u))
        else:
            dropped.append(int(u))
    keptu = resp
    summary_figure(df, units, os.path.join(
        OUT, "modulation_%s_summary.png" % sid), sid, args,
        (len(resp), len(state), len(dropped)))
    print("   responsive %d, state-only %d, dropped %d"
          % (len(resp), len(state), len(dropped)))
    print("   state-only: %s" % (", ".join(str(u) for u in state) or "none"))
    print("   dropped:    %s" % (", ".join(str(u) for u in dropped) or "none"))

    from plot_wait_rasters import read_spikes
    todo = dropped + state + ([] if args.no_kept_pdf else resp)
    sp, tot_all = read_spikes(os.path.join(sdir, "spikes.parquet"), todo, tid)
    dur = float(np.nansum((tt.trial_last_state_end_bpod.astype(float)
                           - tt.trial_start_bpod.astype(float)).values)) \
        if "trial_last_state_end_bpod" in tt.columns else float(len(tid))

    want_png = set(x.strip() for x in args.png_units.split(",") if x.strip())
    for name, ids in (("responsive", [] if args.no_kept_pdf else resp),
                      ("state_only", state),
                      ("dropped", dropped)):
        if not ids:
            continue
        path = os.path.join(OUT, "modulation_%s_%s.pdf" % (sid, name))
        with PdfPages(path) as pdf:
            for i, u in enumerate(ids):
                # the page shows the trials the test used, not every trial
                tu = kept_tid[int(u)]
                spu = (sp[u] if len(tu) == len(tid)
                       else restrict_spikes(sp[u], tid, tu))
                du = (dur if len(tu) == len(tid)
                      else dur * float(len(tu)) / max(len(tid), 1))
                mr = len(spu[1]) / du if du > 0 else 0.0
                fig = draw(u, spu, tu, anchors, cls, sid,
                           df[df.unit_id == u], args.bin_ms / 1000.0,
                           args.sigma_ms / 1000.0,
                           {"responsive":
                            "RESPONSIVE -- transient around an event",
                            "state_only":
                            "STATE ONLY -- differs from the pre-poke baseline "
                            "but nothing transient at any event",
                            "dropped":
                            "DROPPED -- no transient, and no difference from "
                            "the pre-poke baseline"}[name], mr,
                                   n_all=len(tid))
                pdf.savefig(fig, dpi=args.pdf_dpi)
                if str(u) in want_png:
                    fig.savefig(os.path.join(
                        OUT, "modulation_%s_u%d.png" % (sid, u)), dpi=130)
                plt.close(fig)
                if (i + 1) % 20 == 0:
                    print("   %s %d/%d" % (name, i + 1, len(ids)))
        print("wrote %s (%d pages)" % (path, len(ids)))


if __name__ == "__main__":
    main()
