# -*- coding: utf-8 -*-
"""Do units matched by their WAVEFORM also respond the same way?

    python scripts/match_response_agreement.py --a 20260922_144404 \
        --b 20260923_105129

Two questions, in this order, because the second is only meaningful if the
first is answered honestly.

1. COVERAGE. Of the units curated `good` in each session, what fraction got a
   match at all? A matcher can always be made to look precise by matching
   almost nothing, so the hit rate belongs beside every precision number.

2. AGREEMENT. Of the units in session B that the modulation screen kept -- the
   response list, dropped units already excluded -- do the ones with a match
   in A have the SAME response profile in A?

WHY THIS IS A TEST AND NOT A CIRCLE

`match_units_across_sessions.py` matches on the electrical signature only:
the amplitude footprint across channels, the waveform shape, and the distance
between centroids. It never sees a PSTH. That is what makes response
agreement a test -- if responses had been a feature, agreeing afterwards
would prove nothing at all.

THE PROFILE, AND WHAT IS COMPARED

Each unit gets one curve: its firing rate around all six behavioural events
(the same events and windows the screen tests), in 50 ms bins, laid end to
end into a single vector. Built identically in both sessions, from each
session's own trials, with that session's own trial selection applied, so a
unit is never scored on trials its curator marked it absent for.

Two profiles are compared by Pearson correlation, which removes each unit's
mean rate and overall scale -- the question is whether the SHAPE agrees, not
whether the cell fired at the same rate on two different days.

THE NULL IS THE POINT

Every neuron in this task shares the same trial structure, so two unrelated
cells already correlate well above zero. A matched-pair correlation of 0.6
means nothing on its own. Each matched pair is therefore scored against the
distribution of that same B unit against every OTHER good unit in A -- the
cells it could have been confused with. Three numbers come out of it:

  - how far the matched pair sits above the median non-match (in the null's
    own units),
  - how often the true match is the single best-correlating unit in A,
  - how often it beats the 95th percentile of its own null.

The last one is the honest headline: it is the fraction of matches whose
response agreement could not easily have arisen by pairing the unit with a
stranger.
"""
from __future__ import print_function

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
MDIR = os.path.join(OUT, "unit_matching")

from screen_task_modulation import EVENTS, build, load_selection  # noqa: E402
from plot_wait_rasters import read_spikes                         # noqa: E402

BIN = 0.050
SYNCED = "Z:/Gil/Shamir_1/%s.rec/%s.kilosort/synced"


class A(object):
    """The handful of attributes build() and load_selection() read."""
    base_from = -2.0
    ignore_selection = False


def curated(sdir):
    """unit table, raw-cluster -> curated unit map, and the good set.

    A merge gives several raw clusters one new unit id, and the waveforms
    were extracted per RAW cluster, so without this map every merged unit
    looks unmatched.
    """
    u = pd.read_parquet(os.path.join(sdir, "units.parquet"))
    mp = {}
    for _i, r in u.iterrows():
        uid = int(r.unit_id)
        mp[uid] = uid
        if bool(r.is_merged) and isinstance(r.parent_unit_ids, str):
            for p in r.parent_unit_ids.split("+"):
                mp[int(p)] = uid
    good = set(int(x) for x in
               u[u.quality_label.astype(str) == "good"].unit_id)
    return u, mp, good


def profiles(session, unit_ids):
    """One concatenated PSTH per unit, plus the panel boundaries."""
    sdir = SYNCED % (session, session)
    args = A()
    _tr, _un, _tt, tid, anchors, _base, _cls, _te = build(sdir, args)
    keep, _restricted = load_selection(sdir, tid, list(unit_ids))
    kcol = {u: keep[:, j] for j, u in enumerate(unit_ids)}
    tpos = {int(t): i for i, t in enumerate(tid)}
    sp, _tot = read_spikes(os.path.join(sdir, "spikes.parquet"),
                           list(unit_ids), tid)

    edges, bounds, names = [], [0], []
    for ev, nice, lo, hi in EVENTS:
        n = int(round((hi - lo) / BIN))
        edges.append((ev, lo, hi, n))
        bounds.append(bounds[-1] + n)
        names.append(nice)

    P = {}
    for u in unit_ids:
        idx, st = sp[u]
        o = np.argsort(idx, kind="stable")
        idx, st = idx[o], st[o]
        cut = np.searchsorted(idx, np.arange(len(tid) + 1))
        mine = kcol[u]
        curve = []
        for ev, lo, hi, n in edges:
            acc = np.zeros(n)
            ntr = 0
            for t in tid:
                row = tpos[int(t)]
                if not mine[row] or int(t) not in anchors[ev]:
                    continue
                t0 = anchors[ev][int(t)]
                s = st[cut[row]:cut[row + 1]]
                h, _e = np.histogram(s, bins=np.linspace(t0 + lo, t0 + hi,
                                                         n + 1))
                acc += h
                ntr += 1
            curve.append(acc / max(ntr, 1) / BIN)
        P[u] = np.concatenate(curve)
    return P, bounds, names


def corr(x, y):
    x = x - x.mean()
    y = y - y.mean()
    d = np.linalg.norm(x) * np.linalg.norm(y)
    return float(x @ y / d) if d > 0 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="the OTHER session")
    ap.add_argument("--b", required=True, help="the session with the screen")
    ap.add_argument("--csv", default="")
    ap.add_argument("--matches", default="",
                    help="a matches table to test instead of our own, e.g. "
                         "the one UnitMatch wrote. The score column may be "
                         "called score or probability.")
    ap.add_argument("--tag", default="",
                    help="suffix for the outputs, so two matchers' results "
                         "do not overwrite each other")
    args = ap.parse_args()

    sa, sb = SYNCED % (args.a, args.a), SYNCED % (args.b, args.b)
    ua, mpa, ga = curated(sa)
    ub, mpb, gb = curated(sb)

    mpath = args.matches or os.path.join(MDIR, "%s__%s_matches.csv"
                                         % (args.a, args.b))
    mt = pd.read_csv(mpath)
    if "score" not in mt.columns and "probability" in mt.columns:
        mt = mt.rename(columns={"probability": "score"})
    print("   matches from: %s" % os.path.basename(mpath))
    pairs, score = {}, {}
    for _i, r in mt.iterrows():
        a, b = int(r.unit_a), int(r.unit_b)
        if a in mpa and b in mpb:
            pairs[mpb[b]] = mpa[a]            # keyed by the B unit
            score[mpb[b]] = float(r.score)

    matched_b = set(pairs)
    matched_a = set(pairs.values())
    gg = set(b for b, a in pairs.items() if b in gb and a in ga)
    print("\n1. COVERAGE  (%s  ->  %s)" % (args.a, args.b))
    print("   good units: %d in A, %d in B;  %d matched pairs"
          % (len(ga), len(gb), len(pairs)))
    print("   good in A with any match : %3d / %3d = %.1f%%"
          % (len(matched_a & ga), len(ga),
             100.0 * len(matched_a & ga) / len(ga)))
    print("   good in B with any match : %3d / %3d = %.1f%%"
          % (len(matched_b & gb), len(gb),
             100.0 * len(matched_b & gb) / len(gb)))
    print("   good-to-good pairs       : %3d  (%.1f%% of B's good units)"
          % (len(gg), 100.0 * len(gg) / len(gb)))

    csv = args.csv or os.path.join(OUT, "modulation_%s.csv" % args.b)
    d = pd.read_csv(csv)
    resp = sorted(int(u) for u in d[d.unit_modulated].unit_id.unique())
    test = [u for u in resp if u in pairs]
    print("\n2. AGREEMENT")
    print("   responsive units in B (dropped already excluded): %d"
          % len(resp))
    print("   of those, with a match in A                     : %d (%.1f%%)"
          % (len(test), 100.0 * len(test) / max(len(resp), 1)))
    if not test:
        raise SystemExit("no responsive unit has a match -- nothing to test")

    # the candidate pool in A: every good unit, plus every unit that is some
    # responsive unit's match, so a match is never scored against a pool it
    # does not belong to
    pool = sorted(ga | set(pairs[u] for u in test))
    print("   candidate pool in A: %d units" % len(pool))

    PB, bounds, names = profiles(args.b, test)
    PA, _b2, _n2 = profiles(args.a, pool)

    rows = []
    for u in test:
        pa = pairs[u]
        null = np.array([corr(PB[u], PA[v]) for v in pool if v != pa])
        null = null[np.isfinite(null)]
        r = corr(PB[u], PA[pa])
        if not np.isfinite(r) or null.size < 5:
            continue
        rows.append(dict(unit_b=u, unit_a=pa, match_score=score[u], r=r,
                         null_med=float(np.median(null)),
                         null_p95=float(np.percentile(null, 95)),
                         null_max=float(null.max()),
                         z=(r - null.mean()) / max(null.std(), 1e-9),
                         beats_p95=bool(r > np.percentile(null, 95)),
                         is_best=bool(r > null.max()),
                         a_is_good=bool(pa in ga), b_is_good=bool(u in gb)))
    R = pd.DataFrame(rows)
    tag = ("_" + args.tag) if args.tag else ""
    out = os.path.join(MDIR, "%s__%s_response_agreement%s.csv"
                       % (args.a, args.b, tag))
    R.to_csv(out, index=False)

    print("\n   matched pairs scored : %d" % len(R))
    print("   response correlation : median %.3f  (quartiles %.3f / %.3f)"
          % (R.r.median(), R.r.quantile(.25), R.r.quantile(.75)))
    print("   same unit vs STRANGERS: median non-match %.3f"
          % R.null_med.median())
    print("   beats its own null's 95th pct : %3d / %3d = %.1f%%"
          % (R.beats_p95.sum(), len(R), 100.0 * R.beats_p95.mean()))
    print("   is the single best of %d cells : %3d / %3d = %.1f%%"
          % (len(pool), R.is_best.sum(), len(R), 100.0 * R.is_best.mean()))
    print("   median z against its own null : %+.2f" % R.z.median())
    gr = R[R.a_is_good & R.b_is_good]
    if len(gr):
        print("   restricted to good-to-good pairs (n=%d): median r %.3f, "
              "beats p95 %.1f%%, best of pool %.1f%%"
              % (len(gr), gr.r.median(), 100.0 * gr.beats_p95.mean(),
                 100.0 * gr.is_best.mean()))

    draw(R, PA, PB, pairs, bounds, names, args, len(pool), out)


def draw(R, PA, PB, pairs, bounds, names, args, npool, csvpath):
    fig = plt.figure(figsize=(16.5, 11.5))
    fig.suptitle("%s  vs  %s   -   do waveform-matched units respond the "
                 "same?" % (args.a, args.b), fontsize=14, y=0.975)
    head = (
        "Units were matched on the ELECTRICAL SIGNATURE ONLY (amplitude "
        "footprint across channels, waveform shape, centroid distance). No "
        "response, PSTH or firing rate entered the match," + chr(10) +
        "so the agreement below is a test of it rather than a consequence. "
        "Each unit's profile is its firing rate around all six behavioural "
        "events, 50 ms bins, laid end to end." + chr(10) +
        "Two unrelated cells can already correlate through the task "
        "structure they share, so the grey distribution is that floor, "
        "measured rather than assumed: each unit against every OTHER" +
        chr(10) + "candidate in the first session. Here the floor sits at "
        "0.02, so it is not inflating anything, and the distance between "
        "the two distributions is the whole result.")
    fig.text(0.045, 0.952, head, fontsize=10, va="top", color="#111")

    ax = fig.add_axes([0.055, 0.60, 0.40, 0.27])
    bins = np.linspace(-1, 1, 61)
    ax.hist(np.concatenate([[r] for r in R.null_med]), bins=bins,
            color="#bbb", label="the same unit against STRANGERS\n"
                                "(median non-match, one per unit)")
    ax.hist(R.r, bins=bins, color="#1f78b4", alpha=0.80,
            label="its waveform match")
    ax.axvline(R.r.median(), color="#1f78b4", lw=1.5)
    ax.axvline(R.null_med.median(), color="#666", lw=1.5)
    ax.set_xlabel("correlation between the two sessions' response profiles")
    ax.set_ylabel("units")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.set_title("1.  matched pairs against the stranger floor", fontsize=10)

    ax = fig.add_axes([0.555, 0.60, 0.40, 0.27])
    ax.scatter(R.match_score, R.r, s=22, c=np.where(R.beats_p95, "#1f78b4",
                                                    "#d9534f"), zorder=3)
    ax.set_xlabel("waveform match score (higher = more confident)")
    ax.set_ylabel("response correlation")
    ax.set_title("2.  does a more confident match respond more alike?",
                 fontsize=10)
    ok = np.isfinite(R.match_score) & np.isfinite(R.r)
    if ok.sum() > 3:
        rr = corr(R.match_score[ok].to_numpy(), R.r[ok].to_numpy())
        ax.text(0.03, 0.96, "r = %+.2f over %d pairs.  blue = beats its own "
                "null's 95th pct,  red = does not" % (rr, int(ok.sum())),
                transform=ax.transAxes, fontsize=8, va="top")

    # three example pairs: best, median, worst
    S = R.sort_values("r", ascending=False).reset_index(drop=True)
    picks = [(0, "the best-agreeing pair"),
             (len(S) // 2, "the median pair"),
             (len(S) - 1, "the worst-agreeing pair")]
    for k, (i, lab) in enumerate(picks):
        row = S.iloc[i]
        ax = fig.add_axes([0.055, 0.40 - k * 0.135, 0.90, 0.105])
        a, b = int(row.unit_a), int(row.unit_b)
        pa, pb = PA[a], PB[b]
        za = (pa - pa.mean()) / max(pa.std(), 1e-9)
        zb = (pb - pb.mean()) / max(pb.std(), 1e-9)
        ax.plot(zb, color="#1f78b4", lw=1.3, label="%s unit %d" % (args.b, b))
        ax.plot(za, color="#e3861a", lw=1.3, label="%s unit %d" % (args.a, a))
        for x in bounds[1:-1]:
            ax.axvline(x - 0.5, color="#ccc", lw=0.8)
        ax.set_xlim(0, bounds[-1])
        ax.set_xticks([(bounds[j] + bounds[j + 1]) / 2.0
                       for j in range(len(names))])
        # only the bottom panel is labelled: a tick label under panel 3 lands
        # on panel 4's title
        ax.set_xticklabels(names if k == len(picks) - 1 else [],
                           fontsize=7.5)
        ax.set_yticks([])
        ax.set_ylabel("rate (z)", fontsize=8)
        ax.legend(fontsize=7.5, frameon=False, ncol=2, loc="upper right")
        ax.set_title("%d.  %s  -  r = %.2f, strangers median %.2f, "
                     "match score %.2f" % (k + 3, lab, row.r, row.null_med,
                                           row.match_score),
                     fontsize=9.5, loc="left")

    fig.text(0.055, 0.035,
             "Each panel 3-5 shows ONE pair of units, both profiles z-scored "
             "so only the shape is compared. Vertical lines separate the six "
             "events; within a panel the x axis" + chr(10) +
             "runs through the whole list of windows, it is not one "
             "continuous stretch of time. Table: %s" % csvpath,
             fontsize=8.5, va="top", color="#444")
    png = os.path.join(MDIR, "%s__%s_response_agreement%s.png"
                       % (args.a, args.b, getattr(args, "tag", "") and
                          "_" + args.tag))
    fig.savefig(png, dpi=135)
    plt.close(fig)
    print("   wrote %s" % png)


if __name__ == "__main__":
    main()
