# -*- coding: utf-8 -*-
"""The defensible set of matches between two sessions' RESPONSIVE neurons.

    python scripts/responsive_match_set.py --a 20260922_144404 \
        --b 20260923_105129

THE PROBLEM THIS SOLVES

Only the units that passed the modulation screen are of any use, so the
question is how many of those have a counterpart in the other session. There
are two ways to ask it and they disagree:

  MATCH EVERYTHING, THEN FILTER. The matcher sees every unit, mua included,
  and afterwards we keep the pairs where both sides are responsive. Honest,
  but it UNDERCOUNTS: matching is mutual-best, and a split fragment of a good
  neuron can capture the match that belonged to the real unit. The responsive
  unit then has no partner, and the fragment's pair is discarded by the
  filter, so the match is lost twice over. (Gil's objection, 2026-12-09.)

  FILTER FIRST, THEN MATCH. Only responsive units are in the pool, so no
  fragment can steal anything. But it OVERCOUNTS: a responsive unit whose
  true partner did not pass the screen on the other day is now handed to the
  next best candidate instead, and a false pair is born.

Measured on 20260922_144404 -> 20260923_105129, both effects are real. The
restricted pool found 36 responsive-to-responsive pairs against 30, and
splitting the difference by response agreement separates them cleanly:

  pairs that are NEW in the restricted run -- a unit that had no responsive
  partner before -- agree well (all beat their own null, 2 of 3 were the
  single best of 104 candidates). These are real matches, recovered.

  pairs that CHANGED -- the unit had a partner, and the restricted run gives
  a different one -- collapse to a median correlation of 0.13 against a
  stranger floor of 0.06. These are the manufactured ones.

THE RULE

Take the full-pool result, and add from the restricted run only the pairs
whose session-A unit had no responsive partner at all. Never take a
reassignment. That keeps what the restriction recovers and refuses what it
invents.

Writes a matches table in the usual format, so match_response_agreement.py
and pair_response_pdf.py read it without changes.
"""
from __future__ import print_function

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
MDIR = os.path.join(OUT, "unit_matching")

from match_response_agreement import SYNCED, curated                # noqa: E402


def responsive(session):
    d = pd.read_csv(os.path.join(OUT, "modulation_%s.csv" % session))
    return set(int(u) for u in d[d.unit_modulated].unit_id.unique())


def read(path, mpa, mpb):
    """The table as curated (A unit -> B unit), keeping the best score."""
    d = pd.read_csv(path)
    col = "score" if "score" in d.columns else "probability"
    out = {}
    for _i, r in d.iterrows():
        a, b = int(r.unit_a), int(r.unit_b)
        if a not in mpa or b not in mpb:
            continue
        ca, cb = mpa[a], mpb[b]
        if ca not in out or float(r[col]) > out[ca][1]:
            out[ca] = (cb, float(r[col]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--full", default="",
                    help="the whole-pool matches; default is UnitMatch's")
    ap.add_argument("--restricted", default="",
                    help="the responsive-pool matches")
    args = ap.parse_args()

    _ua, mpa, _ga = curated(SYNCED % (args.a, args.a))
    _ub, mpb, _gb = curated(SYNCED % (args.b, args.b))
    RA, RB = responsive(args.a), responsive(args.b)

    full = read(args.full or os.path.join(
        MDIR, "unitmatch_%s__%s_matches.csv" % (args.a, args.b)), mpa, mpb)
    sub = read(args.restricted or os.path.join(
        MDIR, "unitmatch_resp_%s__%s_matches.csv" % (args.a, args.b)),
        mpa, mpb)

    # responsive-to-responsive, from the pool that saw everything
    base = {a: v for a, v in full.items() if a in RA and v[0] in RB}
    # and only what the restricted pool RECOVERED -- never a reassignment
    recovered, reassigned = {}, 0
    for a, v in sub.items():
        if a not in RA or v[0] not in RB:
            continue
        if a in base:
            if base[a][0] != v[0]:
                reassigned += 1
            continue
        if a in full:
            # it had a partner, just not a responsive one: taking the
            # restricted answer here is a reassignment in disguise
            reassigned += 1
            continue
        recovered[a] = v

    print("%s -> %s" % (args.a, args.b))
    print("   responsive units: %d in A, %d in B" % (len(RA), len(RB)))
    print("   from the whole pool      : %d responsive-to-responsive pairs"
          % len(base))
    print("   recovered by restricting : %d" % len(recovered))
    print("   reassignments refused    : %d" % reassigned)
    keep = dict(base)
    keep.update(recovered)
    print("   KEPT: %d pairs  (%.1f%% of A's responsive units, %.1f%% of B's)"
          % (len(keep), 100.0 * len(keep) / max(len(RA), 1),
             100.0 * len(set(v[0] for v in keep.values())) / max(len(RB), 1)))

    rows = [dict(unit_a=a, unit_b=v[0], score=v[1],
                 source=("recovered" if a in recovered else "full_pool"))
            for a, v in sorted(keep.items())]
    path = os.path.join(MDIR, "responsive_set_%s__%s.csv"
                        % (args.a, args.b))
    pd.DataFrame(rows).to_csv(path, index=False)
    print("   wrote %s" % path)


if __name__ == "__main__":
    main()
