# -*- coding: utf-8 -*-
"""Every good unit, aligned to every stage of the trial, start to finish.

    python scripts/plot_task_stage_responses.py 20261117_084903 \
        --synced Z:\\Gil\\Popper\\20261117_084903.rec\\20261117_084903.kilosort\\synced

WHAT THIS ADDS OVER plot_event_responses.py
-------------------------------------------
That script takes three events -- cue start, cue end, reward -- and only trials
the rat completed. It answers "is the ephys aligned to the behaviour", and for
that a few clean events are the right choice.

This one walks the whole trial instead, stage by stage in the order the rat
experiences them, and it deliberately does NOT restrict to completed trials.
Two of the most interesting stages only exist on trials the other script throws
away: `early_withdrawal` is by definition not a completed trial, and
`skipped_feedback` -- the rat giving up on the wait -- is the dominant outcome of
a catch trial. In a task built around waiting time, discarding the give-ups
discards the behaviour under study.

So each stage takes its own trial set: every sync-valid trial on which that state
actually occurred. The n differs per stage and is printed and drawn, because a
stage with 172 trials and one with 753 do not deserve equal confidence.

THE STAGES, from sync_pipeline/TASK_TIMELINE.md, not guessed
------------------------------------------------------------
Each is aligned to the ONSET of its Bpod state, first occurrence in the trial.
First occurrence matters: the feedback-wait states re-enter through the grace
loop every time the rat pulls out and comes back, so `rewarded_Rin` has 639
occurrences across at most 368 trials. Aligning to all of them would stack the
same trial on itself several times over.

A CAVEAT THAT BELONGS ON THE FIGURE, NOT IN A FOOTNOTE
------------------------------------------------------
Adjacent stages are not independent. Fixation lasts 0.2-0.4 s, so "cue start"
falls inside the 0.5 s response window of "centre poke in", and a cell driven by
one will show up at the other. The stage grid is a map of where in the trial the
population is active -- it is not a set of independent tests, and the per-stage
counts must not be added up.

OUTPUT
    outputs/stages_<session>_population.png  every good unit, one panel per stage
    outputs/stages_<session>_summary.png     how many units each stage moves
    outputs/stages_<session>_examples.png    the most responsive unit of each stage
    outputs/stages_<session>.csv             every unit, every stage
"""
from __future__ import print_function

import argparse
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats as sstats
from scipy.ndimage import gaussian_filter1d

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")

BIN_S = 0.05
SMOOTH_BINS = 2.0
WIN = (-1.0, 2.0)
BASELINE = (-1.0, -0.5)
RESPONSE = (0.0, 0.5)
ALPHA = 0.05

# (label, [bpod state names, first match per trial wins], one-line plain description)
STAGES = [
    ("centre poke in", ["stay_Cin"],
     "rat enters the centre port, fixation hold begins"),
    ("cue start", ["stimulus_delivery_min"],
     "the auditory stimulus is confirmed playing"),
    ("early withdrawal", ["early_withdrawal"],
     "rat pulls out before the 0.35 s sampling minimum"),
    ("side ports lit", ["wait_Sin"],
     "both side LEDs on, the rat is free to choose"),
    ("choice poke", ["start_Lin", "start_Rin"],
     "the choice is registered"),
    ("wait begins", ["rewarded_Lin", "rewarded_Rin",
                     "unrewarded_Lin", "unrewarded_Rin"],
     "the feedback delay starts -- the waiting period itself"),
    ("gave up waiting", ["skipped_feedback"],
     "rat abandons the wait before any outcome"),
    ("reward valve", ["water_L", "water_R"],
     "the valve opens"),
    ("drinking", ["DrinkingL", "DrinkingR"],
     "rat is consuming the reward"),
    ("ITI", ["ITI"],
     "the trial is over"),
]


def first_onsets(states, names):
    """Onset of the first occurrence of any of `names`, per trial."""
    s = states[states.state_name.isin(names)]
    if not len(s):
        return {}
    s = (s.sort_values(["trial_id", "start_time_in_trial"])
          .drop_duplicates("trial_id", keep="first"))
    return dict(zip(s.trial_id.astype(int), s.start_time_in_trial.astype(float)))


def accumulate(path, unit_ids, onsets, trial_sets, bins, base_m, resp_m, labels):
    """One pass over spikes.parquet, building every unit's PSTH for every stage.

    Per unit and stage it keeps the summed histogram (for the mean rate) and the
    per-trial baseline and response counts (for the paired test). Full
    trials x bins matrices for every unit and stage would not fit; these do, and
    they are all the figures need.
    """
    n_b = len(bins) - 1
    step = bins[1] - bins[0]
    uidx = {u: i for i, u in enumerate(unit_ids)}
    acc = {}
    for lab in labels:
        tids = trial_sets[lab]
        acc[lab] = {"tidx": {t: i for i, t in enumerate(tids)},
                    "hist": np.zeros((len(unit_ids), n_b)),
                    "base": np.zeros((len(unit_ids), max(1, len(tids)))),
                    "resp": np.zeros((len(unit_ids), max(1, len(tids))))}

    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=2000000,
                                 columns=["unit_id", "trial_id", "spike_time_in_trial"]):
        d = batch.to_pandas()
        d = d[d.unit_id.isin(uidx)]
        if not len(d):
            continue
        u = d.unit_id.map(uidx).to_numpy()
        tr = d.trial_id.to_numpy().astype(int)
        st = d.spike_time_in_trial.to_numpy()
        for lab in labels:
            a = acc[lab]
            et = np.array([onsets[lab].get(t, np.nan) for t in tr])
            ti = np.array([a["tidx"].get(t, -1) for t in tr])
            keep = np.isfinite(et) & (ti >= 0)
            if not keep.any():
                continue
            b = np.floor((st[keep] - et[keep] - bins[0]) / step).astype(int)
            uu, tt = u[keep], ti[keep]
            inwin = (b >= 0) & (b < n_b)
            bb = b[inwin]
            np.add.at(a["hist"], (uu[inwin], bb), 1)
            inb, inr = base_m[bb], resp_m[bb]
            np.add.at(a["base"], (uu[inwin][inb], tt[inwin][inb]), 1)
            np.add.at(a["resp"], (uu[inwin][inr], tt[inwin][inr]), 1)
    return acc


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session_id")
    ap.add_argument("--synced", required=True)
    ap.add_argument("--label", default="good")
    ap.add_argument("--min_trials", type=int, default=20,
                    help="drop a stage with fewer trials than this rather than "
                         "draw a panel nobody should read")
    args = ap.parse_args()

    sid, sdir = args.session_id, args.synced
    trials = pd.read_parquet(os.path.join(sdir, "trials.parquet"))
    units = pd.read_parquet(os.path.join(sdir, "units.parquet"))
    states = pd.read_parquet(os.path.join(sdir, "state_events.parquet"))

    ok = np.ones(len(trials), bool)
    if "sync_valid" in trials.columns:
        ok &= trials["sync_valid"].astype(bool).values
    valid = set(trials.loc[ok, "trial_id"].astype(int).tolist())
    print("%s: %d trials, %d sync-valid" % (sid, len(trials), len(valid)))

    onsets, trial_sets, labels, descs = {}, {}, [], {}
    for lab, names, desc in STAGES:
        o = first_onsets(states, names)
        tids = sorted(t for t in o if t in valid)
        if len(tids) < args.min_trials:
            print("   %-18s %4d trials -- SKIPPED (under --min_trials %d)"
                  % (lab, len(tids), args.min_trials))
            continue
        onsets[lab], trial_sets[lab] = o, tids
        descs[lab] = desc
        labels.append(lab)
        print("   %-18s %4d trials   %s" % (lab, len(tids), "+".join(names)))

    good = units[units.quality_label.astype(str) == args.label]
    unit_ids = [int(u) for u in good.unit_id.values]
    print("   screening all %d %s units across %d stages"
          % (len(unit_ids), args.label, len(labels)))

    bins = np.arange(WIN[0], WIN[1] + BIN_S / 2, BIN_S)
    centres = bins[:-1] + BIN_S / 2.0
    base_m = (centres >= BASELINE[0]) & (centres < BASELINE[1])
    resp_m = (centres >= RESPONSE[0]) & (centres < RESPONSE[1])
    acc = accumulate(os.path.join(sdir, "spikes.parquet"), unit_ids, onsets,
                     trial_sets, bins, base_m, resp_m, labels)

    rows, zmaps, stat = [], {}, {}
    for lab in labels:
        a = acc[lab]
        n_tr = max(1, len(trial_sets[lab]))
        rate_raw = a["hist"] / (n_tr * BIN_S)
        rate_s = gaussian_filter1d(rate_raw, sigma=SMOOTH_BINS, axis=1, mode="nearest")
        # The z-score uses the UNSMOOTHED baseline spread. Smoothing removes most of
        # the bin-to-bin variance, and a sigma taken from the smoothed trace is so
        # small that every unit saturates the colour scale.
        bmu = rate_raw[:, base_m].mean(axis=1)
        bsd = rate_raw[:, base_m].std(axis=1)
        bsd[bsd < 1e-9] = np.nan
        zmaps[lab] = (rate_s - bmu[:, None]) / bsd[:, None]

        b = a["base"] / (base_m.sum() * BIN_S)
        r = a["resp"] / (resp_m.sum() * BIN_S)
        t, p = sstats.ttest_rel(r, b, axis=1)
        t = np.nan_to_num(t)
        p = np.nan_to_num(p, nan=1.0)
        stat[lab] = {"t": t, "p": p, "rate": rate_s, "n": n_tr,
                     "delta": r.mean(axis=1) - b.mean(axis=1),
                     "base": b.mean(axis=1)}
        for i, uid in enumerate(unit_ids):
            rows.append({"session": sid, "unit_id": uid, "stage": lab,
                         "n_trials": n_tr,
                         "baseline_sp_s": round(float(b[i].mean()), 3),
                         "response_sp_s": round(float(r[i].mean()), 3),
                         "change_sp_s": round(float(r[i].mean() - b[i].mean()), 3),
                         "t": round(float(t[i]), 2), "p": float(p[i]),
                         "modulated": bool(p[i] < ALPHA)})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "stages_%s.csv" % sid), index=False)

    n_mod = {lab: int((stat[lab]["p"] < ALPHA).sum()) for lab in labels}
    for lab in labels:
        s = stat[lab]
        k = int(np.argmax(np.abs(s["t"])))
        print("   %-18s %3d of %d modulated | strongest %+.1f Hz (unit %d), n=%d trials"
              % (lab, n_mod[lab], len(unit_ids), s["delta"][k], unit_ids[k], s["n"]))

    extent = [WIN[0], WIN[1], 0, len(unit_ids)]
    ncol = 5
    nrow = int(np.ceil(len(labels) / float(ncol)))

    # ---------------- population grid ----------------
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 4.3 * nrow),
                             squeeze=False)
    for j, lab in enumerate(labels):
        ax = axes[j // ncol][j % ncol]
        z = zmaps[lab]
        peak = np.nanargmax(np.abs(np.nan_to_num(z)), axis=1)
        order = np.argsort(peak)
        im = ax.imshow(np.nan_to_num(z)[order], aspect="auto", origin="lower",
                       extent=extent, cmap="RdBu_r", vmin=-4, vmax=4,
                       interpolation="nearest")
        ax.axvline(0, color="black", lw=1.0)
        ax.set_title("%d. %s\n%d of %d modulated  (n=%d trials)"
                     % (j + 1, lab, n_mod[lab], len(unit_ids), stat[lab]["n"]),
                     fontsize=10.5)
        ax.set_xlabel("time from %s (s)" % lab, fontsize=9)
        if j % ncol == 0:
            ax.set_ylabel("good units, sorted by time of peak", fontsize=9)
        ax.tick_params(labelsize=8.5)
        plt.colorbar(im, ax=ax, label="z vs own baseline", fraction=0.046, pad=0.03)
    for j in range(len(labels), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    fig.suptitle("%s -- all %d good units through every stage of the trial, "
                 "z-scored against each unit's own pre-stage baseline"
                 % (sid, len(unit_ids)), fontsize=14, y=0.995)
    fig.text(0.5, 0.004,
             "Panels are in trial order. Adjacent stages overlap in time -- fixation "
             "is only 0.2-0.4 s, so a cell driven at the cue also appears at the "
             "centre poke. These are not independent tests and the counts do not add up.",
             ha="center", fontsize=9.3, style="italic", color="#555555")
    fig.tight_layout(rect=[0, 0.022, 1, 0.975])
    p1 = os.path.join(OUT, "stages_%s_population.png" % sid)
    fig.savefig(p1, dpi=135, facecolor="white")
    plt.close(fig)
    print("   wrote %s" % p1)

    # ---------------- summary ----------------
    fig, (axa, axb) = plt.subplots(2, 1, figsize=(12.5, 8.4),
                                   gridspec_kw={"height_ratios": [1.25, 1.0]})
    xs = np.arange(len(labels))
    frac = [100.0 * n_mod[l] / len(unit_ids) for l in labels]
    bars = axa.bar(xs, frac, color="#2d6a9f", width=0.62, zorder=3)
    for x, f, l in zip(xs, frac, labels):
        axa.text(x, f + 1.1, "%d" % n_mod[l], ha="center", fontsize=9.6,
                 fontweight="bold", color="#1a3d5c")
    axa.set_xticks(xs)
    axa.set_xticklabels(["%d. %s\n(n=%d)" % (i + 1, l, stat[l]["n"])
                         for i, l in enumerate(labels)], fontsize=8.8)
    axa.set_ylabel("%% of the %d good units modulated\n(paired t, p<%.2f)"
                   % (len(unit_ids), ALPHA), fontsize=9.8)
    axa.set_ylim(0, max(frac) * 1.22)
    axa.set_title("Which stages move the population", fontsize=12.5,
                  fontweight="bold", loc="left")
    axa.grid(axis="y", color="#dddddd", zorder=0)
    for s in ("top", "right"):
        axa.spines[s].set_visible(False)

    for i, lab in enumerate(labels):
        s = stat[lab]
        sig = s["p"] < ALPHA
        axb.scatter(np.full(int(sig.sum()), i) + np.random.RandomState(0).uniform(
            -0.17, 0.17, int(sig.sum())), s["delta"][sig], s=15,
            color="#b5553d", alpha=0.75, zorder=3, edgecolors="none")
        axb.scatter(np.full(int((~sig).sum()), i) + np.random.RandomState(1).uniform(
            -0.17, 0.17, int((~sig).sum())), s["delta"][~sig], s=11,
            color="#bbbbbb", alpha=0.6, zorder=2, edgecolors="none")
    axb.axhline(0, color="black", lw=0.9)
    axb.set_xticks(xs)
    axb.set_xticklabels(["%d" % (i + 1) for i in range(len(labels))], fontsize=9.5)
    axb.set_xlabel("stage (numbered as above)", fontsize=9.8)
    axb.set_ylabel("change in rate, response minus baseline (sp/s)", fontsize=9.8)
    axb.set_title("How big the change is, unit by unit  "
                  "(red = modulated at p<%.2f, grey = not)" % ALPHA,
                  fontsize=12.5, fontweight="bold", loc="left")
    axb.grid(axis="y", color="#eeeeee", zorder=0)
    for s_ in ("top", "right"):
        axb.spines[s_].set_visible(False)
    fig.suptitle("%s -- %d good units, stage by stage" % (sid, len(unit_ids)),
                 fontsize=13.5)
    fig.tight_layout(rect=[0, 0, 1, 0.962])
    p2 = os.path.join(OUT, "stages_%s_summary.png" % sid)
    fig.savefig(p2, dpi=140, facecolor="white")
    plt.close(fig)
    print("   wrote %s" % p2)

    # ---------------- one example unit per stage ----------------
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.9 * ncol, 3.2 * nrow),
                             squeeze=False)
    for j, lab in enumerate(labels):
        ax = axes[j // ncol][j % ncol]
        s = stat[lab]
        k = int(np.argmax(np.abs(s["t"])))
        ax.plot(centres, s["rate"][k], color="#b5553d", lw=1.9)
        ax.axvline(0, color="black", lw=1.0)
        ax.axhline(s["base"][k], color="#888888", lw=0.9, ls="--")
        ax.axvspan(BASELINE[0], BASELINE[1], color="#dddddd", alpha=0.45, zorder=0)
        ax.axvspan(RESPONSE[0], RESPONSE[1], color="#f0d9a8", alpha=0.45, zorder=0)
        ax.set_title("%d. %s\nunit %d   %+.1f Hz   n=%d"
                     % (j + 1, lab, unit_ids[k], s["delta"][k], s["n"]), fontsize=10)
        ax.set_xlabel("time from %s (s)" % lab, fontsize=8.8)
        if j % ncol == 0:
            ax.set_ylabel("firing rate (sp/s)", fontsize=9)
        ax.tick_params(labelsize=8.3)
        ax.set_xlim(WIN)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    for j in range(len(labels), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    fig.suptitle("%s -- the most strongly modulated good unit at each stage "
                 "(grey band = baseline, amber band = response window)" % sid,
                 fontsize=13.5, y=0.997)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    p3 = os.path.join(OUT, "stages_%s_examples.png" % sid)
    fig.savefig(p3, dpi=140, facecolor="white")
    plt.close(fig)
    print("   wrote %s" % p3)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
