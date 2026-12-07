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
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wait_from_cue_end import (STIM_STATES, WAIT_STATES, GAVE_UP, state_edges)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")

C_ERR, C_CAT = "#b3471f", "#2d6a9f"
# A green family for the event marks: nowhere near the red and blue the spikes
# use.
#
# WHY THE DEFAULT IS A MEDIAN LINE AND NOT THE PER-TRIAL CURVE
# -----------------------------------------------------------
# The per-trial version has now been misread twice, both times on a quiet unit.
# Unit 295 fires 0.33 sp/s: across 180 trials its page holds a few dozen spikes
# and 540 event marks, and because the rows are sorted the marks form dense
# structured bands that look exactly like time-locked firing. Unit 207 has 13
# real spikes in the half second before the side poke and 139 cue-end marks in
# the same stretch. No amount of making them paler fixes that -- at ten to one
# the annotation IS the picture. A single dashed line per event per group
# cannot be read as a spike train no matter how quiet the unit, and --events
# lines brings the detailed version back for units busy enough to carry it.
EVENT_COLOR = {"cue_start": "#9ec4a8", "cue_end": "#5f9e7b",
               "poke_in": "#2f7d5c", "leaving": "#17503a"}
EVENT_SHORT = {"cue_start": "stimulus starts", "cue_end": "stimulus ends",
               "poke_in": "side poke", "leaving": "leaves"}
BIN_S = 0.001                   # 1 ms bins
SMOOTH = 3                      # unused; kept so an old call site fails loudly
SIGMA_S = 0.030                 # Gaussian sigma for the rate curves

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


def rate(times, n_trials, lo, hi, bin_s=BIN_S, sigma_s=SIGMA_S):
    """Spikes per second: 1 ms bins averaged over trials, then a Gaussian.

    Two details that change the answer:

    `times` must be EVERY spike of those trials, not only the ones inside
    [lo, hi). The kernel at a point near the edge reaches beyond it, and if the
    histogram stops at the edge that tail is treated as silence -- which pulls
    the curve down exactly where a response sitting at the window boundary
    would be. The histogram is therefore built over [lo - 4 sigma, hi + 4
    sigma] and cropped after smoothing.

    And the kernel is a Gaussian rather than the boxcar this first used. A
    boxcar of the same width rings: a sharp burst comes out as a flat-topped
    block of the kernel's own width, which misstates when the response began.
    """
    pad = 4.0 * sigma_s
    edges = np.arange(lo - pad, hi + pad + bin_s, bin_s)
    centres = edges[:-1] + bin_s / 2.0
    inside = (centres >= lo) & (centres < hi)
    if n_trials == 0 or not len(times):
        return centres[inside], np.zeros(int(inside.sum()))
    h, _ = np.histogram(np.asarray(times), bins=edges)
    r = h / float(n_trials) / bin_s
    r = gaussian_filter1d(r, sigma=sigma_s / bin_s, mode="nearest")
    return centres[inside], r[inside]


def draw(unit, sp, tt, tids, anchors, sid, dur_total, args_events="lines",
         bin_s=BIN_S, sigma_s=SIGMA_S, per_panel=False, label_note=""):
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

    fig = plt.figure(figsize=(17.0, 6.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[3.3, 1.0],
                          left=0.045, right=0.995, top=0.835, bottom=0.093,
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
        # The other events are drawn as CONTINUOUS LINES, never as dots.
        #
        # Dots were the first attempt and they are actively misleading. On a
        # quiet unit they outnumber the spikes by ten to one -- unit 207 fires
        # 13 spikes in the half second before the side poke and has 139 cue-end
        # markers in the same stretch -- and because the rows are sorted the
        # markers form a tight arc that reads exactly like a time-locked
        # response. Two readers took it for one. A line cannot be mistaken for
        # a spike train, however many trials there are and however few spikes.
        if args_events != "none":
            nb0 = int((~is_err).sum())
            for k2, e in ev[key].items():
                for r0, r1 in ((0, nb0), (nb0, n)):
                    if r1 <= r0:
                        continue
                    ee = np.asarray(e[r0:r1], dtype=float)
                    rr = np.arange(r0, r1) + 0.5
                    lab = (EVENT_SHORT[k2] if (r0 == 0 and c == 0) else None)
                    if args_events == "median":
                        # A bare median line says every trial shares that
                        # moment, which is false for most pairs and true for
                        # one: stimulus start sits 0.362 s before stimulus end
                        # on all 180 trials to within a millisecond, because
                        # the rat withdraws at the minimum sample time, while
                        # the side poke spans 0.31-0.68 s over the same trials.
                        # The band is the 5th to 95th percentile, so a line
                        # that really is vertical is SEEN to be vertical and
                        # one that is not cannot pretend.
                        f = ee[np.isfinite(ee)]
                        if not len(f):
                            continue
                        med = float(np.median(f))
                        p5, p95 = (float(np.percentile(f, 5)),
                                   float(np.percentile(f, 95)))
                        if p95 >= lo and p5 < hi:
                            ax.fill_betweenx([r0, r1], max(p5, lo),
                                             min(p95, hi),
                                             color=EVENT_COLOR[k2], alpha=0.16,
                                             lw=0, zorder=1)
                        if lo <= med < hi:
                            ax.plot([med, med], [r0, r1], "--", lw=1.2,
                                    color=EVENT_COLOR[k2], alpha=0.95,
                                    zorder=2, label=lab)
                    else:
                        ee = np.where((ee >= lo) & (ee < hi), ee, np.nan)
                        if np.isfinite(ee).any():
                            ax.plot(ee, rr, "-", lw=0.7, color=EVENT_COLOR[k2],
                                    alpha=0.6, zorder=2, label=lab)
        ax.axvline(0, color="#000000", lw=1.0, zorder=5)
        nb = int((~is_err).sum())
        ax.axhline(nb, color="#777777", lw=0.9, ls="--", zorder=5)
        if c == 0 and args_events != "none":
            ax.legend(fontsize=7, frameon=True, framealpha=0.85, loc="lower left",
                      handlelength=1.4, borderpad=0.35, title="event lines",
                      title_fontsize=7)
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
            # EVERY spike of those trials, not just the ones inside the
            # window: see rate() for why the window must not be applied here.
            sel = mask[idx] if len(idx) else np.array([], dtype=bool)
            x, r = rate(rel[sel] if len(idx) else np.array([]),
                        int(mask.sum()), lo, hi, bin_s, sigma_s)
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
    if per_panel:
        for axr in rate_axes:
            axr.relim()
            axr.autoscale_view(scalex=False)
            axr.set_ylim(0, max(axr.get_ylim()[1], 1e-6))

    nerr, ncat = int(is_err.sum()), int((~is_err).sum())
    fig.suptitle("%s   unit %d%s   %.2f sp/s over these trials       %d "
                 "catch-correct (blue), %d error (red), all uncensored\n"
                 "%s       "
                 "rate = %g ms bins averaged over trials, then a Gaussian of "
                 "sigma %g ms       %s rate axis"
                 % (sid, unit, label_note, mean_rate, ncat, nerr,
                    {"median": "green dashed = MEDIAN time of the other"
                               " events, shaded = 5th-95th percentile over"
                               " trials (per outcome group)",
                     "lines": "green = the other events, trial by trial -- on a"
                              " quiet unit these can outnumber the spikes",
                     "none": "other events not drawn"}[args_events],
                    bin_s * 1000, sigma_s * 1000,
                    "per-panel" if per_panel else "shared"), fontsize=11, x=0.045,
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
    ap.add_argument("--extra_units", default="",
                    help="comma-separated unit ids to draw whatever their "
                         "label or activity -- for looking at a unit the gates "
                         "excluded, e.g. one Gil called mua")
    ap.add_argument("--bin_ms", type=float, default=1.0)
    ap.add_argument("--sigma_ms", type=float, default=30.0,
                    help="Gaussian sigma for the rate curves")
    ap.add_argument("--per_panel_scale", action="store_true",
                    help="give each alignment its own rate axis instead of one "
                         "shared across the page")
    ap.add_argument("--events", default="median",
                    choices=("median", "lines", "none"),
                    help="median: one dashed line per event per outcome group, "
                         "which is unmistakably annotation. lines: the per-trial "
                         "curve, which carries more but has twice been read as "
                         "spiking on a quiet unit. none: nothing.")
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

    # Units asked for by name are drawn whatever the gates said, and the page
    # says why they would otherwise have been left out -- a unit Gil called mua
    # is not a good unit, and a page that did not say so would imply it was.
    note = {}
    lab = dict(zip(units.unit_id.astype(int),
                   units.quality_label.astype(str)))
    if args.extra_units:
        for x in args.extra_units.split(","):
            u = int(x)
            if u in keep:
                continue
            why_txt = ("labelled %s" % lab.get(u, "?")) if lab.get(u) != args.label \
                else "excluded by the activity gates"
            note[u] = "  [%s -- shown on request]" % why_txt
            keep.append(u)
        extra = [u for u in note if u not in sp]
        if extra:
            more, tot2 = read_spikes(os.path.join(sdir, "spikes.parquet"),
                                     extra, tids)
            sp.update(more)
            tot.update(tot2)
        print("   plus %d unit(s) forced in: %s"
              % (len(note), ", ".join("%d%s" % (u, note[u]) for u in note)))

    want = set()
    if args.png.startswith("first:"):
        want = set(keep[: int(args.png.split(":")[1])])
    elif args.png:
        want = set(int(x) for x in args.png.split(","))

    pdf_path = os.path.join(OUT, "wait_rasters_%s.pdf" % sid)
    with PdfPages(pdf_path) as pdf:
        for i, u in enumerate(keep):
            fig = draw(u, sp[u], tt, tids, anchors, sid, dur_total,
                       args.events, args.bin_ms / 1000.0,
                       args.sigma_ms / 1000.0, args.per_panel_scale,
                       note.get(u, ""))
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
