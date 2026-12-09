# -*- coding: utf-8 -*-
"""Run UnitMatch on our saved waveforms, and compare it with our own matcher.

    python scripts/run_unitmatch.py --a 20260922_144404 --b 20260923_105129

WHY BOTH

`match_units_across_sessions.py` scores three features -- amplitude footprint
across channels, waveform shape, centroid distance -- combined by a Fisher
discriminant calibrated on a split-half control of this probe and this rat.
It matched 60-65% of the good units between these two days, and the units it
did NOT match were no smaller and no worse sampled than the ones it did, so
the gap is not an obvious signal-to-noise limit.

UnitMatch (van Beest et al.) uses more evidence than we do: the spatial decay
of the amplitude away from the peak site, and the trajectory of the waveform
centroid over the course of the spike, as well as the shape. It also fits its
own drift correction and returns a posterior probability rather than a score.
If the missing 35-40% are findable, this is the thing most likely to find
them.

NO RE-EXTRACTION IS NEEDED

`extract_unit_waveforms.py` already saved exactly what UnitMatch wants: each
unit's mean waveform computed TWICE, from the first and second half of its
spikes, over all 384 channels, in uV, with the channel positions. UnitMatch
wants (unit, time, channel, half); ours is (unit, half, time, channel). It is
a transpose.

WHAT IS AND IS NOT COMPARED

Both matchers see the same units, the same waveforms and the same channel
geometry, so a difference in what they return is a difference between the
methods. Neither sees a response: the response agreement measured elsewhere
stays an independent test of both.

What this script does NOT produce is a recall/precision for UnitMatch from
our split-half control. UnitMatch consumes the two halves internally -- they
are how it cross-validates -- so the halves cannot also be held out as a
positive control without taking apart its own method. The honest comparison
here is coverage and agreement between the two matchers, plus the chain
check across three sessions, which is method-agnostic.
"""
from __future__ import print_function

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
MDIR = os.path.join(OUT, "unit_matching")

from match_units_across_sessions import waveform_dir              # noqa: E402
from match_response_agreement import SYNCED                       # noqa: E402

import UnitMatchPy.default_params as dp                           # noqa: E402
import UnitMatchPy.overlord as om                                 # noqa: E402
import UnitMatchPy.bayes_functions as bf                          # noqa: E402
import UnitMatchPy.utils as umu                                   # noqa: E402

MIN_SPIKES = 20


def responsive_clusters(session):
    """The RAW clusters whose curated unit passed the modulation screen.

    The screen works on curated units and the waveforms are per raw cluster,
    so a merged unit has to be expanded back into its parents or it drops
    out of the subset entirely.
    """
    import pandas as pd
    sdir = SYNCED % (session, session)
    u = pd.read_parquet(os.path.join(sdir, "units.parquet"))
    d = pd.read_csv(os.path.join(OUT, "modulation_%s.csv" % session))
    resp = set(int(x) for x in d[d.unit_modulated].unit_id.unique())
    out = set()
    for _i, r in u.iterrows():
        uid = int(r.unit_id)
        if uid not in resp:
            continue
        out.add(uid)
        if bool(r.is_merged) and isinstance(r.parent_unit_ids, str):
            for q in r.parent_unit_ids.split("+"):
                out.add(int(q))
    return out


def load(session, subset=None):
    z = np.load(os.path.join(waveform_dir(session), "unit_waveforms.npz"))
    wf = z["mean_wf"]                       # (units, 2 halves, time, chan)
    ns = z["n_spikes"]
    ok = ns.min(axis=1) >= MIN_SPIKES
    if subset is not None:
        ok = ok & np.array([int(u) in subset for u in z["unit_ids"]])
    # UnitMatch wants (unit, time, channel, half)
    w = np.transpose(wf[ok], (0, 2, 3, 1)).astype(np.float64)
    # UnitMatch works in three dimensions: (x, y, z). A Neuropixels 1.0
    # channel map is flat, so the third column is zero -- it contributes
    # nothing to any distance but the shapes have to agree.
    pos = z["channel_pos"].astype(np.float64)
    pos3 = np.column_stack([pos, np.zeros(len(pos))])
    return dict(uid=z["unit_ids"][ok].astype(int), wave=w, pos=pos3,
                pos2=pos, n=int(ok.sum()), dropped=int((~ok).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--peak_loc", type=int, default=31,
                    help="sample of the trough; ours is 31, the UnitMatch "
                         "default assumes 41")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--responsive", action="store_true",
                    help="put ONLY the units that passed the modulation "
                         "screen into the pool, instead of matching "
                         "everything and filtering afterwards")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    os.makedirs(MDIR, exist_ok=True)
    tag = ("_" + args.tag) if args.tag else ""

    sub_a = responsive_clusters(args.a) if args.responsive else None
    sub_b = responsive_clusters(args.b) if args.responsive else None
    A, B = load(args.a, sub_a), load(args.b, sub_b)
    if args.responsive:
        print("pool restricted to the responsive units of each session")
    print("%s: %d units (%d dropped under %d spikes in a half)"
          % (args.a, A["n"], A["dropped"], MIN_SPIKES))
    print("%s: %d units (%d dropped)" % (args.b, B["n"], B["dropped"]))

    wave = np.concatenate([A["wave"], B["wave"]], axis=0)
    n_per = np.array([A["n"], B["n"]])
    n_units, session_id, session_switch, n_sessions = umu.get_session_data(
        n_per)
    chan = [A["pos"], B["pos"]]

    param = dp.get_default_param()
    param["n_channels"] = A["pos"].shape[0]
    param["n_units"] = int(n_units)
    param["n_sessions"] = int(n_sessions)
    param["spike_width"] = wave.shape[1]
    # the default waveidx is the trough +/- a window around sample 41; ours
    # troughs at 31, so the same window has to move with it
    off = param["waveidx"] - param["peak_loc"]
    param["peak_loc"] = args.peak_loc
    param["waveidx"] = args.peak_loc + off
    # let UnitMatch read the shank layout off the channel map itself
    param = umu.get_probe_geometry(A["pos2"], param)
    clus_info = {"session_id": session_id,
                 "original_ids": np.concatenate([A["uid"], B["uid"]])[:, None],
                 "good_units": [A["uid"][:, None], B["uid"][:, None]],
                 "session_switch": session_switch,
                 "n_sessions": n_sessions}
    within = umu.get_within_session(session_id, param)

    print("extracting waveform properties for %d units ..." % n_units)
    ext = om.extract_parameters(wave, chan, clus_info, param)
    print("scoring every pair (drift correction on) ...")
    total, cand, scores, pred = om.extract_metric_scores(
        ext, session_switch, within, param, niter=2)

    prior = 1 - (param["n_expected_matches"] / float(n_units ** 2))
    priors = np.array((prior, 1 - prior))
    labels = cand.astype(int)
    cond = np.unique(labels)
    kern = bf.get_parameter_kernels(scores, labels, cond, param, add_one=1)
    prob = bf.apply_naive_bayes(kern, priors, pred, param, cond)
    P = prob[:, 1].reshape(n_units, n_units)
    np.save(os.path.join(MDIR, "unitmatch%s_%s__%s_prob.npy"
                         % (tag, args.a, args.b)), P.astype(np.float32))

    # cross-session block, A rows against B columns, mutual best over the
    # threshold -- the same rule our own matcher uses, so the two are
    # compared on how they SCORE and not on how they pick
    na = A["n"]
    X = P[:na, na:].copy()
    X = 0.5 * (X + P[na:, :na].T)          # symmetrise the two directions
    pairs = []
    for i in range(X.shape[0]):
        j = int(np.argmax(X[i]))
        if X[i, j] >= args.threshold and int(np.argmax(X[:, j])) == i:
            pairs.append((int(A["uid"][i]), int(B["uid"][j]), float(X[i, j])))
    um = pd.DataFrame(pairs, columns=["unit_a", "unit_b", "probability"])
    path = os.path.join(MDIR, "unitmatch%s_%s__%s_matches.csv"
                        % (tag, args.a, args.b))
    um.sort_values("probability", ascending=False).to_csv(path, index=False)
    print("\nUnitMatch: %d mutual-best pairs at p >= %.2f"
          % (len(um), args.threshold))
    print("  wrote", path)

    opath = os.path.join(MDIR, "%s__%s_matches.csv" % (args.a, args.b))
    if not os.path.exists(opath):
        # our own matcher has not been run on this pair; the UnitMatch
        # result above still stands on its own
        print("\n(no table from our matcher for this pair, so no "
              "comparison)")
        return
    ours = pd.read_csv(opath)
    so = set(zip(ours.unit_a.astype(int), ours.unit_b.astype(int)))
    su = set(zip(um.unit_a.astype(int), um.unit_b.astype(int)))
    oa, ua = set(a for a, _b in so), set(a for a, _b in su)
    print("\nAGREEMENT BETWEEN THE TWO MATCHERS")
    print("  ours      : %d pairs" % len(so))
    print("  UnitMatch : %d pairs" % len(su))
    print("  identical pairs (same A unit to same B unit): %d" % len(so & su))
    print("  A units matched by both, to DIFFERENT B units: %d"
          % len({a for a in oa & ua} - {a for a, _b in so & su}))
    print("  found only by ours      : %d A units" % len(oa - ua))
    print("  found only by UnitMatch : %d A units" % len(ua - oa))
    pd.DataFrame(sorted(so & su), columns=["unit_a", "unit_b"]).to_csv(
        os.path.join(MDIR, "both_agree_%s__%s.csv" % (args.a, args.b)),
        index=False)


if __name__ == "__main__":
    main()
