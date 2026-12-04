# -*- coding: utf-8 -*-
"""The stage responses again, with every spike drawn instead of averaged.

    python scripts/plot_stage_rasters.py 20260928_091523 \
        --synced Z:\\Gil\\Shamir_1\\20260928_091523.rec\\20260928_091523.kilosort\\synced

WHY THIS IS A SEPARATE SCRIPT AND NOT A FLAG
--------------------------------------------
`plot_task_stage_responses.py` screens every good unit at every stage and draws
means. A mean can look like a response when a handful of trials carry it, and a
raster is the only figure that shows which it is. So this draws the same stages,
the same window, the same bins -- and the same NUMBERS, because it reads the
statistics straight out of `outputs/stages_<session>.csv` that the screening
wrote. Nothing here recomputes a p-value, so a raster can never disagree with
the summary figure it sits next to.

WHAT IS DRAWN, PER UNIT, PER STAGE
----------------------------------
  * a raster, one row per trial, trials in the order the rat did them. Reading
    down the rows is reading the session forwards, so a response that only
    exists in the first half is visible as such rather than hidden in a mean.
  * every trial the stability review EXCLUDED for this unit is drawn as a grey
    band. Those rows have no spikes in `spikes.parquet` by construction, and an
    empty row is indistinguishable by eye from a silent neuron. Marking them is
    the whole reason this script reads unit_trial_selection.parquet.
  * an open marker on each row where the Bpod state ENDED, so the state's own
    duration is on the figure. A response that tracks the marker is locked to
    the state's end, not its onset, and that is worth seeing before anyone
    quotes a latency.
  * underneath, the firing rate from exactly those trials -- 50 ms bins,
    Gaussian smoothing sigma = 2 bins, the baseline window as a dashed line and
    the response window shaded.

WHICH UNITS
-----------
By default the four units with the strongest modulation anywhere in the trial,
which is how the summary figure chose what to name. `--units 12,318,52` draws
exactly those instead. One figure per unit, all ten stages on it, one shared
rate axis across the stages so the panels are comparable by eye -- the mistake
`plot_track_raster_and_rate_session.py` documents at length.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.ndimage import gaussian_filter1d

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_task_stage_responses import (STAGES, first_onsets, BIN_S, SMOOTH_BINS,
                                       WIN, BASELINE, RESPONSE, ALPHA)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")

C_SPIKE = "#1a1a1a"
C_RATE = "#2d6a9f"
C_EXCL = "#f0dede"
C_RESP = "#dbe7f1"
C_END = "#b5553d"


def stage_frames(states, names):
    """First occurrence per trial: onset and end, both in trial time."""
    s = states[states.state_name.isin(names)]
    if not len(s):
        return {}, {}
    s = (s.sort_values(["trial_id", "start_time_in_trial"])
          .drop_duplicates("trial_id", keep="first"))
    tid = s.trial_id.astype(int)
    return (dict(zip(tid, s.start_time_in_trial.astype(float))),
            dict(zip(tid, s.end_time_in_trial.astype(float))))


def read_spikes(path, unit_ids):
    """Every spike of a handful of units, as (unit, trial, time in trial)."""
    want = set(int(u) for u in unit_ids)
    out = []
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=2000000,
                                 columns=["unit_id", "trial_id",
                                          "spike_time_in_trial"]):
        d = batch.to_pandas()
        d = d[d.unit_id.isin(want)]
        if len(d):
            out.append(d)
    if not out:
        return pd.DataFrame(columns=["unit_id", "trial_id", "spike_time_in_trial"])
    return pd.concat(out, ignore_index=True)


def pick_units(stats, n):
    """The n units with the largest |t| anywhere in the trial."""
    best = (stats.assign(absr=stats["t"].abs())
            .sort_values("absr", ascending=False)
            .drop_duplicates("unit_id", keep="first"))
    return [int(u) for u in best.unit_id.values[:n]]


def draw_unit(uid, labels, descs, onsets, ends, trial_sets, excluded, sp,
              stats, bins, centres, base_m, resp_m, sid, outdir):
    ncol = 5
    nblock = int(np.ceil(len(labels) / float(ncol)))
    fig = plt.figure(figsize=(4.2 * ncol, 7.8 * nblock))
    gs = fig.add_gridspec(2 * nblock, ncol, height_ratios=[3.6, 1.0] * nblock,
                          left=0.05, right=0.985, top=0.925, bottom=0.045,
                          hspace=0.46, wspace=0.22)

    d_u = sp[sp.unit_id == uid]
    by_trial = {t: g.spike_time_in_trial.to_numpy()
                for t, g in d_u.groupby("trial_id")}
    rate_axes, rates = [], {}

    for k, lab in enumerate(labels):
        blk, col = k // ncol, k % ncol
        ax = fig.add_subplot(gs[2 * blk, col])
        ax2 = fig.add_subplot(gs[2 * blk + 1, col])
        tids = trial_sets[lab]
        row_of = {t: i for i, t in enumerate(tids)}

        ax.axvspan(RESPONSE[0], RESPONSE[1], color=C_RESP, lw=0, zorder=0)
        ex = [row_of[t] for t in tids if t in excluded]
        for r in ex:
            ax.axhspan(r, r + 1, color=C_EXCL, lw=0, zorder=1)

        xs, ys, hist = [], [], np.zeros(len(bins) - 1)
        n_kept = 0
        for t in tids:
            if t in excluded:
                continue
            n_kept += 1
            v = by_trial.get(t)
            if v is None or not len(v):
                continue
            rel = v - onsets[lab][t]
            rel = rel[(rel >= WIN[0]) & (rel < WIN[1])]
            if not len(rel):
                continue
            xs.append(rel)
            ys.append(np.full(rel.size, row_of[t] + 0.5))
            hist += np.histogram(rel, bins=bins)[0]
        if xs:
            ax.plot(np.concatenate(xs), np.concatenate(ys), ".", ms=0.7,
                    color=C_SPIKE, alpha=0.32, zorder=3, rasterized=True)

        e = np.array([ends[lab].get(t, np.nan) - onsets[lab][t] for t in tids])
        rows = np.arange(len(tids)) + 0.5
        vis = np.isfinite(e) & (e >= WIN[0]) & (e <= WIN[1])
        if vis.any():
            ax.plot(e[vis], rows[vis], ".", ms=1.6, color=C_END, alpha=0.5,
                    zorder=4)

        ax.axvline(0, color="#444444", lw=1.0, zorder=5)
        ax.set_xlim(WIN)
        ax.set_ylim(len(tids), 0)
        ax.set_ylabel("trial (in order)" if col == 0 else "", fontsize=8.5)
        ax.tick_params(labelsize=7.5, labelbottom=False)
        s = stats[(stats.unit_id == uid) & (stats.stage == lab)]
        if len(s):
            s = s.iloc[0]
            sig = "p=%.1g" % s["p"] if s["p"] >= 1e-99 else "p<1e-99"
            mark = "" if s["p"] < ALPHA else "  (not modulated)"
            ax.set_title("%s\nn=%d   %+.1f Hz   %s%s"
                         % (lab, n_kept, s["change_sp_s"], sig, mark),
                         fontsize=9.0, fontweight="bold", loc="left", pad=5)
        else:
            ax.set_title("%s\nn=%d" % (lab, n_kept), fontsize=9.0,
                         fontweight="bold", loc="left", pad=5)

        r = hist / (max(1, n_kept) * BIN_S)
        rs = gaussian_filter1d(r, sigma=SMOOTH_BINS, mode="nearest")
        rates[lab] = rs
        ax2.axvspan(RESPONSE[0], RESPONSE[1], color=C_RESP, lw=0, zorder=0)
        ax2.plot(centres, rs, "-", color=C_RATE, lw=1.6, zorder=3)
        ax2.axhline(float(rs[base_m].mean()), ls="--", lw=0.9,
                    color="#888888", zorder=2)
        ax2.axvline(0, color="#444444", lw=1.0, zorder=4)
        ax2.set_xlim(WIN)
        ax2.set_xlabel("s from onset", fontsize=8.5)
        ax2.set_ylabel("sp/s" if col == 0 else "", fontsize=8.5)
        ax2.tick_params(labelsize=7.5)
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(False)
            ax2.spines[sp_].set_visible(False)
        rate_axes.append(ax2)

    if rates:
        top = max(float(np.max(v)) for v in rates.values())
        for ax2 in rate_axes:
            ax2.set_ylim(0, top * 1.08 + 1e-9)

    n_ex = len([t for t in excluded])
    extra = ("   %d trial(s) excluded by the stability review, drawn as grey rows"
             % n_ex) if n_ex else "   no trials excluded for this unit"
    fig.suptitle("%s  unit %d  --  every spike, every stage of the trial\n"
                 "%d ms bins, smoothing sigma %g bins, shaded = the %g-%g s "
                 "response window the test used;%s"
                 % (sid, uid, int(BIN_S * 1000), SMOOTH_BINS,
                    RESPONSE[0], RESPONSE[1], extra),
                 fontsize=11.5, fontweight="bold", x=0.05, ha="left", y=0.975)
    p = os.path.join(outdir, "rasters_%s_unit%d.png" % (sid, uid))
    fig.savefig(p, dpi=130, facecolor="white")
    plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session_id")
    ap.add_argument("--synced", required=True)
    ap.add_argument("--stats", default=None,
                    help="the per-unit per-stage statistics written by "
                         "plot_task_stage_responses.py (default: "
                         "outputs/stages_<session>.csv)")
    ap.add_argument("--units", default=None,
                    help="comma-separated unit ids; default is the 4 most "
                         "strongly modulated anywhere in the trial")
    ap.add_argument("--n_units", type=int, default=4)
    ap.add_argument("--label", default="good")
    ap.add_argument("--min_trials", type=int, default=20)
    args = ap.parse_args()

    sid, sdir = args.session_id, args.synced
    stats_path = args.stats or os.path.join(OUT, "stages_%s.csv" % sid)
    if not os.path.exists(stats_path):
        raise SystemExit(
            "no statistics at %s. The rasters deliberately do not compute their "
            "own -- they must agree with the summary figure. Run this first:\n"
            "    python scripts/plot_task_stage_responses.py %s --synced %s"
            % (stats_path, sid, sdir))
    stats = pd.read_csv(stats_path)

    trials = pd.read_parquet(os.path.join(sdir, "trials.parquet"))
    units = pd.read_parquet(os.path.join(sdir, "units.parquet"))
    states = pd.read_parquet(os.path.join(sdir, "state_events.parquet"))

    ok = np.ones(len(trials), bool)
    if "sync_valid" in trials.columns:
        ok &= trials["sync_valid"].astype(bool).values
    valid = set(trials.loc[ok, "trial_id"].astype(int).tolist())

    onsets, ends, trial_sets, labels, descs = {}, {}, {}, [], {}
    for lab, names, desc in STAGES:
        o, e = stage_frames(states, names)
        tids = sorted(t for t in o if t in valid)
        if len(tids) < args.min_trials:
            continue
        onsets[lab], ends[lab], trial_sets[lab] = o, e, tids
        descs[lab] = desc
        labels.append(lab)

    good = set(int(u) for u in
               units[units.quality_label.astype(str) == args.label].unit_id.values)
    if args.units:
        uids = [int(x) for x in args.units.replace(" ", "").split(",") if x]
        bad = [u for u in uids if u not in good]
        if bad:
            print("   NOTE: unit(s) %s are not labelled %s; drawing them anyway"
                  % (", ".join(str(b) for b in bad), args.label))
    else:
        uids = pick_units(stats[stats.unit_id.isin(good)], args.n_units)
    print("%s: %d stages, drawing unit(s) %s"
          % (sid, len(labels), ", ".join(str(u) for u in uids)))

    sel_path = os.path.join(sdir, "unit_trial_selection.parquet")
    excl = {}
    if os.path.exists(sel_path):
        sel = pd.read_parquet(sel_path)
        sel = sel[sel.unit_id.isin(uids) & (~sel.selected.astype(bool))]
        for u, g in sel.groupby("unit_id"):
            excl[int(u)] = set(int(t) for t in g.trial_id.values)
        print("   stability review: %s"
              % (", ".join("unit %d excludes %d trial(s)" % (u, len(v))
                           for u, v in sorted(excl.items())) or "nothing excluded"))
    else:
        print("   NOTE: no unit_trial_selection.parquet -- excluded trials cannot "
              "be marked, so an empty raster row may be an exclusion, not silence")

    sp = read_spikes(os.path.join(sdir, "spikes.parquet"), uids)
    print("   %d spike(s) read for those unit(s)" % len(sp))

    bins = np.arange(WIN[0], WIN[1] + BIN_S / 2, BIN_S)
    centres = bins[:-1] + BIN_S / 2.0
    base_m = (centres >= BASELINE[0]) & (centres < BASELINE[1])
    resp_m = (centres >= RESPONSE[0]) & (centres < RESPONSE[1])

    for uid in uids:
        p = draw_unit(uid, labels, descs, onsets, ends, trial_sets,
                      excl.get(uid, set()), sp, stats, bins, centres,
                      base_m, resp_m, sid, OUT)
        print("   wrote %s" % p)


if __name__ == "__main__":
    main()
