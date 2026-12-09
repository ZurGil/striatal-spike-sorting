# -*- coding: utf-8 -*-
"""One page per matched pair: the same neuron's response on two days.

    python scripts/pair_response_pdf.py --a 20260922_144404 \
        --b 20260923_105129

Gil asked for the per-unit page he already reads, but for a unit AND the unit
it was matched to in the other session. So each page here is literally two of
those pages, stacked: session B on top, the unit that `match_units_across_
sessions.py` says is the same neuron below it.

The pages are rendered by screen_task_modulation.draw() -- the same function
that makes modulation_<session>_responsive.pdf -- and then pasted onto one
sheet. Re-implementing the layout would let the two drift apart, and a page
that quietly differs from the one it claims to match is worse than no page.

ORDERED BY HOW WELL THEY AGREE

Best agreement first, worst last, so the failures are all at the end rather
than scattered. The header of every page carries three numbers:

  match score     the waveform evidence: amplitude footprint across channels,
                  waveform shape, centroid distance. NO response went into it
  response r      correlation of the two sessions' concatenated PSTHs. This
                  is the thing being checked, never a reason for the match
  vs strangers    the median correlation of this same B unit against every
                  other candidate unit in A -- the floor that r has to beat

A pair can be a correct match and still disagree: these are learning
sessions and a cell is allowed to change what it does. The page is there so
that judgement is yours and not a threshold's.
"""
from __future__ import print_function

import argparse
import io
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
MDIR = os.path.join(OUT, "unit_matching")

import screen_task_modulation as S                               # noqa: E402
from match_response_agreement import (SYNCED, A as ARGS, corr,   # noqa: E402
                                      curated, profiles)
from plot_wait_rasters import read_spikes                        # noqa: E402


class Args(ARGS):
    bin_ms = 1.0
    sigma_ms = 30.0
    label = "good"
    min_trials = 15


def session_pages(session, want):
    """A rendered page per requested unit, as an RGBA image, plus its stats."""
    sdir = SYNCED % (session, session)
    args = Args()
    (_tr, _un, tt, tid, anchors, _base, cls, _te) = S.build(sdir, args)
    keep, _restricted = S.load_selection(sdir, tid, list(want))
    kept_tid = {u: tid[keep[:, j]] for j, u in enumerate(want)}
    sp, _tot = read_spikes(os.path.join(sdir, "spikes.parquet"), list(want),
                           tid)
    dur = (float(np.nansum((tt.trial_last_state_end_bpod.astype(float)
                            - tt.trial_start_bpod.astype(float)).values))
           if "trial_last_state_end_bpod" in tt.columns else float(len(tid)))
    mod = os.path.join(OUT, "modulation_%s.csv" % session)
    df = pd.read_csv(mod) if os.path.exists(mod) else pd.DataFrame(
        columns=["unit_id"])

    verdict = {}
    if "unit_modulated" in df.columns:
        for u in want:
            d = df[df.unit_id == u]
            verdict[u] = ("RESPONSIVE -- transient around an event"
                          if len(d) and bool(d.unit_modulated.any())
                          else "not called responsive by the screen")

    out = {}
    for u in want:
        tu = kept_tid[int(u)]
        if len(tu) < 2:
            continue
        spu = (sp[u] if len(tu) == len(tid)
               else S.restrict_spikes(sp[u], tid, tu))
        du = dur if len(tu) == len(tid) else dur * len(tu) / max(len(tid), 1)
        mr = len(spu[1]) / du if du > 0 else 0.0
        fig = S.draw(u, spu, tu, anchors, cls, session, df[df.unit_id == u],
                     args.bin_ms / 1000.0, args.sigma_ms / 1000.0,
                     verdict.get(u, "match partner"), mr, n_all=len(tid))
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=96)
        plt.close(fig)
        buf.seek(0)
        out[u] = dict(img=mpimg.imread(buf), n=len(tu), rate=mr)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--responsive_only", action="store_true",
                    help="only the B units the screen kept")
    ap.add_argument("--as_given", action="store_true",
                    help="draw every pair in the table, without keeping "
                         "only the good-to-good ones -- for a table that "
                         "has already been filtered, such as the "
                         "responsive set")
    ap.add_argument("--matches", default="",
                    help="which matcher's pairs to draw; the default is "
                         "ours. Point it at the UnitMatch table to draw "
                         "that one instead.")
    ap.add_argument("--out_tag", default="",
                    help="suffix for the pdf name, so one matcher's pages "
                         "do not overwrite the other's")
    ap.add_argument("--dpi", type=int, default=92)
    ap.add_argument("--split", type=int, default=0,
                    help="pages per file; the pdf is written in parts, "
                         "because a 55-page one is too big to send")
    ap.add_argument("--limit", type=int, default=0,
                    help="only the first N pairs -- for checking a page")
    ap.add_argument("--png", action="store_true",
                    help="also save each page as a PNG beside the pdf")
    ap.add_argument("--also", default="",
                    help="a second matcher's table; each page then says "
                         "whether that matcher made the same pair")
    ap.add_argument("--also_name", default="the other matcher",
                    help="what to call the matcher given by --also")
    ap.add_argument("--score_name", default="",
                    help="what the primary matcher's score is called; "
                         "the default follows the column name")
    args = ap.parse_args()

    sa, sb = SYNCED % (args.a, args.a), SYNCED % (args.b, args.b)
    _ua, mpa, ga = curated(sa)
    _ub, mpb, gb = curated(sb)

    mpath = args.matches or os.path.join(MDIR, "%s__%s_matches.csv"
                                         % (args.a, args.b))
    print("pairs from: %s" % os.path.basename(mpath))
    mt = pd.read_csv(mpath)
    if "score" not in mt.columns and "probability" in mt.columns:
        mt = mt.rename(columns={"probability": "score"})
        args.score_name = args.score_name or "match probability"
    args.score_name = args.score_name or "score"
    pair, score = {}, {}
    for _i, r in mt.iterrows():
        a, b = int(r.unit_a), int(r.unit_b)
        if a in mpa and b in mpb and (args.as_given or
                                      (mpa[a] in ga and mpb[b] in gb)):
            pair[mpb[b]] = mpa[a]
            score[mpb[b]] = float(r.score)

    second = {}
    if args.also and os.path.exists(args.also):
        o = pd.read_csv(args.also)
        for _i, r in o.iterrows():
            a, b = int(r.unit_a), int(r.unit_b)
            if a in mpa and b in mpb:
                second[mpb[b]] = mpa[a]

    bs = sorted(pair)
    if args.responsive_only:
        d = pd.read_csv(os.path.join(OUT, "modulation_%s.csv" % args.b))
        resp = set(int(u) for u in d[d.unit_modulated].unit_id.unique())
        bs = [u for u in bs if u in resp]
    print("good-to-good matched pairs: %d" % len(bs))
    if not bs:
        raise SystemExit("nothing to draw")

    # order by agreement, using the same profiles the test used
    pool = sorted(ga | set(pair[u] for u in bs))
    PB, _bo, _nm = profiles(args.b, bs)
    PA, _b2, _n2 = profiles(args.a, pool)
    stat = {}
    for u in bs:
        null = np.array([corr(PB[u], PA[v]) for v in pool if v != pair[u]])
        null = null[np.isfinite(null)]
        stat[u] = (corr(PB[u], PA[pair[u]]),
                   float(np.median(null)) if null.size else np.nan)
    bs.sort(key=lambda u: -(stat[u][0] if np.isfinite(stat[u][0]) else -9))

    if args.limit:
        bs = bs[:args.limit]
    imgs_b = session_pages(args.b, bs)
    imgs_a = session_pages(args.a, sorted(set(pair[u] for u in bs)))

    per = args.split if args.split else len(bs)
    chunks = [bs[i:i + per] for i in range(0, len(bs), per)]
    for ci, chunk in enumerate(chunks):
        suffix = "" if len(chunks) == 1 else "_part%d" % (ci + 1)
        tag = ("_" + args.out_tag) if args.out_tag else ""
        path = os.path.join(MDIR, "%s__%s_matched_pairs%s%s.pdf"
                            % (args.a, args.b, tag, suffix))
        write_part(path, chunk, bs, pair, score, stat, second, imgs_a,
                   imgs_b, args)


def write_part(path, chunk, bs, pair, score, stat, second, imgs_a, imgs_b,
               args):
    with PdfPages(path) as pdf:
        for k, u in enumerate(chunk):
            v = pair[u]
            if u not in imgs_b or v not in imgs_a:
                continue
            r, nullmed = stat[u]
            fig = plt.figure(figsize=(19.5, 15.4))
            fig.text(0.5, 0.988,
                     "pair %d of %d    %s unit %d   <->   %s unit %d"
                     % (bs.index(u) + 1, len(bs), args.b, u, args.a, v),
                     ha="center", fontsize=16, weight="bold")
            if second:
                if u not in second:
                    agree = ("%s did not match this unit at all"
                             % args.also_name, "#b36b00")
                elif second[u] == v:
                    agree = ("%s made the SAME pair" % args.also_name,
                             "#1a7a1a")
                else:
                    agree = ("%s paired it with unit %d instead"
                             % (args.also_name, second[u]), "#c0392b")
                fig.text(0.5, 0.947, agree[0], ha="center", fontsize=11,
                         color=agree[1], weight="bold")
            fig.text(0.5, 0.967,
                     "matched on the WAVEFORM ONLY (%s %.2f).   response "
                     "correlation between the two days r = %+.2f   -   the "
                     "same unit against strangers in %s: %+.2f"
                     % (args.score_name, score[u], r, args.a, nullmed),
                     ha="center", fontsize=11.5,
                     color=("#1a7a1a" if r > 0.5 else
                            "#b36b00" if r > 0.2 else "#c0392b"))
            for row, (sess, uu, im) in enumerate(
                    ((args.b, u, imgs_b[u]), (args.a, v, imgs_a[v]))):
                # three header lines sit above 0.94, so the rows start
                # below that -- the label of row 0 used to land on the
                # subtitle
                lab_y = 0.930 - row * 0.4675
                ax = fig.add_axes([0.004, lab_y - 0.452, 0.992, 0.43])
                ax.imshow(im["img"])
                ax.set_xticks([]), ax.set_yticks([])
                for sp_ in ax.spines.values():
                    sp_.set_visible(False)
                fig.text(0.008, lab_y,
                         "%s   unit %d   %d trials   %.2f sp/s"
                         % (sess, uu, im["n"], im["rate"]),
                         fontsize=11, weight="bold", color="#1f4e79")
            pdf.savefig(fig, dpi=args.dpi)
            if args.png:
                fig.savefig(os.path.join(
                    MDIR, "pair_%s_%d__%s_%d.png"
                    % (args.b, u, args.a, v)), dpi=args.dpi)
            plt.close(fig)
    print("wrote %s (%d pages)" % (path, len(chunk)))


if __name__ == "__main__":
    main()
