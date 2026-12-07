# -*- coding: utf-8 -*-
"""Every usable neuron of one session, aligned to the four moments of a wait.

    python scripts/plot_wait_rasters.py 20260923_105129 \
        --synced Z:\\Gil\\Shamir_1\\20260923_105129.rec\\20260923_105129.kilosort\\synced

One page per neuron, four panels across: the stimulus starting, the stimulus
ending, the rat poking into the side port, and the rat leaving it. Only the
trials where no reward could arrive and the rat therefore left when it chose
to -- errors and correct choices on catch trials -- drawn in two colours.

THE FOUR ANCHORS
================
cue start     first start_time among the stimulus states.
cue end       last end_time among them. The stimulus ends when the rat pulls
              out of the centre port, so this is the withdrawal. In practice
              the rat leaves at the minimum sample time on nearly every trial,
              which is why this sits a near-constant 0.35 s after cue start.
choice poke   entry to the side port: first start_time among the four
              rewarded/unrewarded Lin/Rin states.
leaving       choice poke + FeedbackTime.

That last one is worth stating because the obvious candidate is wrong. The
`skipped_feedback` state is NOT when the rat left: on this session it fires
exactly 0.300 s later on every single trial, because the task requires the
animal to stay out for a grace period before it counts as giving up.
FeedbackTime already excludes that grace, so choice poke + FeedbackTime is
the moment the nose came out and skipped_feedback is the moment the task
noticed. Drawing the latter would put a fixed 300 ms of invented latency into
every leaving-aligned raster.

HOW TO READ A PAGE
==================
Row order is the same in all four panels, so one row is one trial all the way
across. Trials are grouped by outcome and sorted by how long the rat waited,
shortest at the top, which makes the fourth panel's left edge a smooth curve
rather than a jumble. The other three events are overdrawn on each panel as
small dots in the trial's own colour, so the structure of each trial is
visible from whichever anchor you are looking at.

Below each raster is the firing rate for the two outcomes separately, on a
shared axis across the four panels of a page, so heights can be compared
between alignments without rescaling.

WHICH NEURONS
=============
The same three gates as wait_from_cue_end.py, for the same reason -- a unit
that Gil restricted to part of the session, or that stops firing for a block
of trials, produces an empty stretch of raster that looks like a silent
neuron and is not one:
  * quality_label == good;
  * at least --min_spikes_per_trial spikes per trial on average;
  * firing in all --n_bins blocks of the session, with the quietest block at
    least --min_bin_frac of the median block;
  * no stability exclusion covering a drawn trial.

OUTPUT
    outputs/wait_rasters_<session>.pdf        one page per neuron
    outputs/wait_rasters_<session>_u<id>.png  the units named by --png
"""
from __future__ import print_function

import argparse
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wait_from_cue_end import (STIM_STATES, WAIT_STATES, GAVE_UP, state_edges)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")

C_ERR, C_CAT = "#b3471f", "#2d6a9f"
BIN_S = 0.025
SMOOTH = 3                      # bins, boxcar

# (key, title, from, to)
ALIGN = [("cue_start", "stimulus starts", -0.5, 1.0),
         ("cue_end", "stimulus ends (rat withdraws)", -0.5, 1.0),
         ("poke_in", "pokes into the side port", -0.5, 2.0),
         ("leaving", "leaves the port", -2.0, 1.0)]


def load(sdir, args):
    trials = pd.read_parquet(os.path.join(sdir, "trials.parquet"))
    units = pd.read_parquet(os.path.join(sdir, "units.parquet"))
    states = pd.read_parquet(os.path.join(sdir, "state_events.parquet"))

    cue_s, cue_e = state_edges(states, STIM_STATES)
    wait_s, _ = state_edges(states, WAIT_STATES)
    gave_up = set(states[states.state_name == GAVE_UP].trial_id.astype(int))

    cc = trials.ChoiceCorrect.astype(float)
    ct = trials.CatchTrial.fillna(0).astype(int)
    tid = trials.trial_id.astype(int)
    sel = (tid.isin(gave_up) & ((cc == 0) | ((cc == 1) & (ct == 1)))
           & trials.sync_valid.astype(bool) & tid.isin(cue_e) & tid.isin(wait_s))
    if "overlaps_recording_gap" in trials.columns:
        sel &= ~trials.overlaps_recording_gap.fillna(False).astype(bool)
    tt = trials[sel].copy()
    tt["wt"] = tt.FeedbackTime.astype(float)
    tt = tt[np.isfinite(tt.wt) & (tt.wt > 0)]

    if {"trial_start_bpod", "trial_last_state_end_bpod"}.issubset(tt.columns):
        tt["dur"] = (tt.trial_last_state_end_bpod.astype(float)
                     - tt.trial_start_bpod.astype(float))
    else:
        tt["dur"] = np.nan
    tt["is_err"] = (tt.ChoiceCorrect.astype(float) == 0)
    # grouped by outcome, then by how long the rat waited
    tt = tt.sort_values(["is_err", "wt"], ascending=[True, True])
    tids = tt.trial_id.astype(int).tolist()

    anchors = {"cue_start": {t: cue_s[t] for t in tids},
               "cue_end": {t: cue_e[t] for t in tids},
               "poke_in": {t: wait_s[t] for t in tids}}
    anchors["leaving"] = {t: wait_s[t] + float(w)
                          for t, w in zip(tids, tt.wt.values)}
    return trials, units, tt, tids, anchors


def read_spikes(path, unit_ids, tids):
    """{unit: (trial_row_index, spike_time_in_trial)} for the drawn trials."""
    uset, tidx = set(unit_ids), {t: i for i, t in enumerate(tids)}
    rows = {u: ([], []) for u in unit_ids}
    tot = {u: np.zeros(len(tids)) for u in unit_ids}
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=2000000,
                                 columns=["unit_id", "trial_id",
                                          "spike_time_in_trial"]):
        d = batch.to_pandas()
        d = d[d.unit_id.isin(uset) & d.trial_id.isin(tidx)]
        if not len(d):
            continue
        for u, g in d.groupby("unit_id"):
            i = np.array([tidx[t] for t in g.trial_id.to_numpy().astype(int)])
            rows[u][0].append(i)
            rows[u][1].append(g.spike_time_in_trial.to_numpy())
            np.add.at(tot[u], i, 1)
    out = {}
    for u in unit_ids:
        if rows[u][0]:
            out[u] = (np.concatenate(rows[u][0]), np.concatenate(rows[u][1]))
        else:
            out[u] = (np.array([], dtype=int), np.array([]))
    return out, tot


def usable(units, sel_path, tids, tot, args):
    """The same three gates wait_from_cue_end.py applies."""
    good = [int(u) for u in
            units[units.quality_label.astype(str) == args.label].unit_id.values]
    excl = set()
    if os.path.exists(sel_path):
        s = pd.read_parquet(sel_path)
        if len(s) and "selected" in s.columns:
            bad = s[~s.selected.astype(bool)]
            bad = bad[bad.trial_id.astype(int).isin(set(tids))]
            excl = set(bad.unit_id.astype(int))
    keep, why = [], {"stability": 0, "thin": 0, "not_whole": 0}
    blocks = np.array_split(np.arange(len(tids)), args.n_bins)
    for u in good:
        if u in excl:
            why["stability"] += 1
            continue
        t = tot[u]
        if t.mean() < args.min_spikes_per_trial:
            why["thin"] += 1
            continue
        bl = np.array([t[b].mean() if len(b) else 0.0 for b in blocks])
        med = float(np.median(bl))
        if bl.min() <= 0 or (med > 0 and bl.min() < args.min_bin_frac * med):
            why["not_whole"] += 1
            continue
        keep.append(u)
    return keep, why


def rate(times, n_trials, lo, hi):
    edges = np.arange(lo, hi + BIN_S, BIN_S)
    if n_trials == 0:
        return edges[:-1] + BIN_S / 2.0, np.zeros(len(edges) - 1)
    h, _ = np.histogram(times, bins=edges)
    r = h / float(n_trials) / BIN_S
    if SMOOTH > 1:
        k = np.ones(SMOOTH) / float(SMOOTH)
        r = np.convolve(r, k, mode="same")
    return edges[:-1] + BIN_S / 2.0, r


def draw(unit, sp, tt, tids, anchors, sid, dur_total):
    idx, st = sp
    # Mean rate over the drawn trials. Printed because the raster alone does
    # not tell you whether a sparse page is a quiet neuron or a short window.
    mean_rate = (len(st) / dur_total) if dur_total > 0 else 0.0
    is_err = tt.is_err.values
    n = len(tids)
    rel_all = {}
    for key, _t, lo, hi in ALIGN:
        a = np.array([anchors[key][t] for t in tids])
        rel_all[key] = st - a[idx] if len(idx) else np.array([])

    # the other three events, per trial, in each alignment's own frame
    ev = {}
    for key, _t, lo, hi in ALIGN:
        a = np.array([anchors[key][t] for t in tids])
        ev[key] = {k2: np.array([anchors[k2][t] for t in tids]) - a
                   for k2, _t2, _l, _h in ALIGN if k2 != key}

    fig = plt.figure(figsize=(17.0, 6.4))
    gs = fig.add_gridspec(2, 4, height_ratios=[3.3, 1.0],
                          left=0.045, right=0.995, top=0.855, bottom=0.095,
                          hspace=0.12, wspace=0.14)
    rmax = 0.0
    rate_axes = []
    for c, (key, title, lo, hi) in enumerate(ALIGN):
        ax = fig.add_subplot(gs[0, c])
        rel = rel_all[key]
        m = (rel >= lo) & (rel < hi)
        if m.any():
            cols = np.where(is_err[idx[m]], C_ERR, C_CAT)
            ax.scatter(rel[m], idx[m] + 0.5, s=0.75, c=cols, marker="|",
                       linewidths=0.55, zorder=3)
        for k2, e in ev[key].items():
            vis = (e >= lo) & (e < hi)
            if vis.any():
                # Behind the spikes and much paler than them. On a unit firing
                # under 1 sp/s these markers otherwise outnumber the spikes and
                # the page reads as a dense raster when it is nearly empty.
                ax.plot(e[vis], np.arange(n)[vis] + 0.5, ".", ms=1.0,
                        color="#b4b4b4", alpha=0.8, zorder=2)
        ax.axvline(0, color="#000000", lw=1.0, zorder=5)
        nb = int((~is_err).sum())
        ax.axhline(nb, color="#777777", lw=0.9, ls="--", zorder=5)
        ax.set_xlim(lo, hi)
        ax.set_ylim(n, 0)
        ax.set_title(title, fontsize=10)
        ax.tick_params(labelbottom=False, labelsize=8)
        if c == 0:
            ax.set_ylabel("trial (grouped, then by wait)", fontsize=9)
        else:
            ax.tick_params(labelleft=False)

        axr = fig.add_subplot(gs[1, c])
        for mask, col in ((~is_err, C_CAT), (is_err, C_ERR)):
            keep = mask[idx[m]] if m.any() else np.array([], dtype=bool)
            x, r = rate(rel[m][keep] if m.any() else np.array([]),
                        int(mask.sum()), lo, hi)
            axr.plot(x, r, color=col, lw=1.5)
            rmax = max(rmax, float(r.max()) if len(r) else 0.0)
        axr.axvline(0, color="#000000", lw=1.0)
        axr.set_xlim(lo, hi)
        axr.set_xlabel("time from %s (s)" % title.split(" (")[0], fontsize=8.5)
        axr.tick_params(labelsize=8)
        if c == 0:
            axr.set_ylabel("sp/s", fontsize=9)
        else:
            axr.tick_params(labelleft=False)
        axr.grid(color="#f0f0f0")
        rate_axes.append(axr)
    for axr in rate_axes:
        axr.set_ylim(0, max(rmax * 1.1, 1.0))

    nerr, ncat = int(is_err.sum()), int((~is_err).sum())
    fig.suptitle("%s   unit %d   %.2f sp/s over these trials        %d "
                 "catch-correct (blue) and %d error (red), all uncensored"
                 "        pale grey = the other three events of that trial"
                 % (sid, unit, mean_rate, ncat, nerr), fontsize=11, x=0.045,
                 ha="left")
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session_id")
    ap.add_argument("--synced", required=True)
    ap.add_argument("--label", default="good")
    ap.add_argument("--min_spikes_per_trial", type=float, default=2.0)
    ap.add_argument("--n_bins", type=int, default=10)
    ap.add_argument("--min_bin_frac", type=float, default=0.2)
    ap.add_argument("--png", default="", help="comma-separated unit ids to also "
                                              "write as png; 'first:N' for the "
                                              "first N drawn")
    ap.add_argument("--limit", type=int, default=0, help="draw only this many units")
    args = ap.parse_args()

    sid, sdir = args.session_id, args.synced
    trials, units, tt, tids, anchors = load(sdir, args)
    nerr, ncat = int(tt.is_err.sum()), int((~tt.is_err).sum())
    print("%s: %d uncensored trials (%d error, %d catch-correct), wait "
          "%.2f-%.1f s" % (sid, len(tids), nerr, ncat, tt.wt.min(), tt.wt.max()))

    dur_total = float(np.nansum(tt["dur"].values))
    if not np.isfinite(dur_total) or dur_total <= 0:
        dur_total = float(np.nansum(tt.wt.values)) + 10.0 * len(tids)
    good = [int(u) for u in
            units[units.quality_label.astype(str) == args.label].unit_id.values]
    sp, tot = read_spikes(os.path.join(sdir, "spikes.parquet"), good, tids)
    keep, why = usable(units, os.path.join(sdir, "unit_trial_selection.parquet"),
                       tids, tot, args)
    print("   %d %s units -> %d drawn (%d stability-excluded, %d under %.1f "
          "spikes/trial, %d not firing all session)"
          % (len(good), args.label, len(keep), why["stability"], why["thin"],
             args.min_spikes_per_trial, why["not_whole"]))
    if args.limit:
        keep = keep[: args.limit]

    want = set()
    if args.png.startswith("first:"):
        want = set(keep[: int(args.png.split(":")[1])])
    elif args.png:
        want = set(int(x) for x in args.png.split(","))

    pdf_path = os.path.join(OUT, "wait_rasters_%s.pdf" % sid)
    with PdfPages(pdf_path) as pdf:
        for i, u in enumerate(keep):
            fig = draw(u, sp[u], tt, tids, anchors, sid, dur_total)
            pdf.savefig(fig, dpi=110)
            if u in want:
                fig.savefig(os.path.join(OUT, "wait_rasters_%s_u%d.png"
                                         % (sid, u)), dpi=130)
            plt.close(fig)
            if (i + 1) % 20 == 0:
                print("   %d/%d" % (i + 1, len(keep)))
    print("wrote %s (%d pages)" % (pdf_path, len(keep)))


if __name__ == "__main__":
    main()
