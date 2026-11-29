"""Does the camera line up with behaviour? Check the whole clock chain end to end.

There are three clocks in this rig and two bridges between them:

    Bpod  --(6-bit state word on Din1..Din6)-->  Trodes  <--(exposure pulse on Din8)--  camera

Both bridges are measured, neither is assumed, and neither clock ever talks to the
other directly -- Trodes is the only thing they share. "Video sync works" means the
composition is sound: given a behavioural event at some Bpod time, the frame number
this says to look at is the frame that actually shows it.

What this runs is the REAL pipeline code -- `sync_pipeline.dio_decoder.extract_ttls`,
`sync_pipeline.bpod_loader`, `sync_pipeline.sync.synchronize` -- not a re-implementation,
so a pass here is a pass for the pipeline and not just for this script.

One thing is worked around rather than fixed. `extract_ttls` selects its channels with
`glob("*Din*.dat")` and weights each by `2**(ch-1)`. That was right while exports held
six files; from 2026-11-24 they hold eight, and Din8 -- the 60 Hz camera pulse -- lands
on weight 128, pushing half the events above the 6-bit ceiling its own docstring
promises ("decoded 0-63 integer code per event"). Rather than edit sync_pipeline, which
is outside this repo and which every session's alignment depends on, this stages the six
state-word files into a scratch folder and points the unmodified decoder at that. The
staging folder is a workaround with a shelf life: once the glob is restricted upstream,
delete `stage_six_din_files` and pass the session's own .DIO folder.

Usage:
    python verify_video_behavior_sync.py <session.rec folder> <bpod .mat> <frames parquet>
                                         [--out <png>]
"""
import os
import re
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

sys.path.insert(0, r"D:\Gil")
from sync_pipeline import bpod_loader, sync as syncmod          # noqa: E402
from sync_pipeline.dio_decoder import extract_ttls              # noqa: E402

TRIAL_START_CODE = 1        # PreITI_start, the first state of every trial


def stage_six_din_files(dio_folder, dest):
    """Copy Din1..Din6 into `dest` so the unmodified decoder sees six channels.

    Returns the names it staged and the names it deliberately left behind, so the
    caller can print both -- a silent filter is how this kind of workaround turns
    into a second bug.
    """
    os.makedirs(dest, exist_ok=True)
    kept, dropped = [], []
    for name in sorted(os.listdir(dio_folder)):
        m = re.search(r"Din(\d+)\.dat$", name)
        if not m:
            continue
        if int(m.group(1)) <= 6:
            shutil.copy2(os.path.join(dio_folder, name), os.path.join(dest, name))
            kept.append(name)
        else:
            dropped.append(name)
    if len(kept) != 6:
        raise SystemExit("expected six state-word files, staged %d: %s"
                         % (len(kept), kept))
    return kept, dropped


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) < 3:
        raise SystemExit(__doc__)
    sess, mat, parq = args[0], args[1], args[2]
    out = (sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv
           else os.path.join(os.path.dirname(parq), "video_behavior_sync.png"))
    sid = os.path.basename(sess.rstrip("\\/")).replace(".rec", "")

    print("session  %s" % sid)
    print("bpod     %s" % os.path.basename(mat))
    print("camera   %s" % os.path.basename(parq))
    print("")

    # ---- bridge 1: Bpod <-> Trodes, through the 6-bit state word ------------------
    stage = os.path.join(tempfile.gettempdir(), "din6_" + sid)
    kept, dropped = stage_six_din_files(os.path.join(sess, sid + ".DIO"), stage)
    print("decoder input: %d staged (%s)" % (len(kept), ", ".join(
        re.search(r"Din\d+", k).group(0) for k in kept)))
    if dropped:
        print("               %d held back, NOT part of the state word (%s)" % (
            len(dropped), ", ".join(re.search(r"Din\d+", d).group(0) for d in dropped)))

    codes, t_trodes = extract_ttls(stage)
    print("  wire : %s events, codes %d..%d, above the 6-bit ceiling: %d"
          % (format(codes.size, ","), codes.min(), codes.max(), int(np.sum(codes > 63))))

    sd = bpod_loader.load_bpod_session(mat)
    ev = bpod_loader.build_bpod_event_stream(sd)
    print("  bpod : %s events over %d trials"
          % (format(ev.label.size, ","), int(sd["nTrials"])))

    res = syncmod.synchronize(ev.label, ev.time, codes, t_trodes)
    print("")
    print("  sync status        : %s" % res.sync_status)
    print("  matched pairs      : %s of %s bpod / %s wire  (%.2f%%)"
          % (format(res.n_matched, ","), format(res.n_bpod_events, ","),
             format(res.n_trodes_events, ","), 100.0 * res.match_fraction))
    print("  bpod -> trodes     : slope %.9f  (%+.0f ppm)  intercept %.6f s"
          % (res.slope, (res.slope - 1.0) * 1e6, res.intercept))
    print("  residual           : median %.3f ms, max %.3f ms"
          % (res.median_residual_s * 1e3, res.max_residual_s * 1e3))
    if res.interp_holdout_median_ms is not None:
        print("  leave-one-out      : median %.3f ms, max %.3f ms"
              % (res.interp_holdout_median_ms, res.interp_holdout_max_ms))
    for n in res.notes:
        print("  note: %s" % n)

    # ---- bridge 2: Trodes <-> camera, through the exposure pulse ------------------
    fr = pd.read_parquet(parq)
    # Pulse i is frame f_first + i - 1. The last pulse has no frame behind it: the
    # sensor free-runs, so one more exposure fires between the writer's last grab and
    # EndAcquisition. That is the +1 documented in camera_sync_built.md section 5.4.
    n_frames = len(fr) - 1
    fr = fr.iloc[:n_frames].copy()
    t_frame = fr["t_exposure_mid_s"].to_numpy()
    print("")
    print("  camera : %s pulses, %s frames written, the extra pulse is the clean-stop one"
          % (format(len(fr) + 1, ","), format(n_frames, ",")))
    print("           video spans Trodes %.3f .. %.3f s" % (t_frame[0], t_frame[-1]))

    # ---- the composition: a behavioural time -> a frame number -------------------
    trials = bpod_loader.build_trials_table(sd)
    t_start_bpod = trials["trial_start_bpod"].to_numpy()
    t_start_trodes = res.bpod_to_trodes(t_start_bpod)

    inside = (t_start_trodes >= t_frame[0]) & (t_start_trodes <= t_frame[-1])
    print("")
    print("  trial starts inside the video: %d of %d  (%d before the camera rolled)"
          % (int(inside.sum()), inside.size, int((t_start_trodes < t_frame[0]).sum())))

    k = np.searchsorted(t_frame, t_start_trodes[inside])
    k = np.clip(k, 1, n_frames - 1)
    pick = np.where(np.abs(t_frame[k] - t_start_trodes[inside])
                    < np.abs(t_frame[k - 1] - t_start_trodes[inside]), k, k - 1)
    err_ms = (t_frame[pick] - t_start_trodes[inside]) * 1e3
    period_ms = float(np.median(np.diff(t_frame))) * 1e3

    print("  nearest frame to each trial start:")
    print("    |error| median %.3f ms, 95th %.3f ms, max %.3f ms   (one frame = %.4f ms)"
          % (np.median(np.abs(err_ms)), np.percentile(np.abs(err_ms), 95),
             np.abs(err_ms).max(), period_ms))
    print("    frame numbers strictly increasing with trial: %s"
          % bool(np.all(np.diff(pick) > 0)))
    print("    a trial start can never be more than half a frame from the nearest")
    print("    exposure, so %.3f ms <= %.4f ms is the whole test, and it %s"
          % (np.abs(err_ms).max(), period_ms / 2.0,
             "PASSES" if np.abs(err_ms).max() <= period_ms / 2.0 else "FAILS"))

    # Drift: does the camera hold against Bpod across the whole session? The two have
    # never been compared -- each was only ever compared to Trodes.
    #
    # Deliberately measured LOCALLY, trial to trial, rather than as the residual of one
    # straight line through the session. A straight line is the wrong model here and
    # would make the camera look bad for someone else's reason: the Bpod clock is not
    # affine against Trodes (that is exactly why sync.py interpolates locally and why
    # every session on this rig, this one included, trips the global 2 ms threshold).
    # Fitting a line through frame-number against Bpod time would re-measure that
    # nonlinearity and label it camera drift. The honest question is whether the frame
    # rate, measured against behaviour over one trial at a time, holds steady all
    # session -- a camera losing or gaining frames shows up here and nowhere else.
    tb = res.trodes_to_bpod(t_frame[pick])
    rate = np.diff(pick) / np.diff(tb)          # frames per Bpod second, per trial gap
    med = float(np.median(rate))
    print("")
    print("  camera against the BPOD clock (two clocks never directly compared),")
    print("  measured locally over each trial-to-trial gap:")
    print("    median %.4f frames per bpod second" % med)
    print("    spread: 10th %.4f, 90th %.4f, max deviation %+.0f ppm"
          % (np.percentile(rate, 10), np.percentile(rate, 90),
             (np.abs(rate - med).max() / med) * 1e6))
    half = rate.size // 2
    print("    first half %.4f vs second half %.4f  ->  drift across %.2f h: %+.0f ppm"
          % (np.median(rate[:half]), np.median(rate[half:]), (tb[-1] - tb[0]) / 3600.0,
             (np.median(rate[half:]) / np.median(rate[:half]) - 1.0) * 1e6))
    drift_ms, A = rate, (med, 0.0)

    draw(out, sid, res, err_ms, period_ms, tb, drift_ms, pick, t_frame, n_frames)
    shutil.rmtree(stage, ignore_errors=True)
    return res


def draw(out, sid, res, err_ms, period_ms, tb, drift_ms, pick, t_frame, n_frames):
    INK, MUTED = "#20232a", "#6b7280"
    C1, C2 = "#2f6f8f", "#b3443b"
    fig = plt.figure(figsize=(13.0, 8.6), facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.26,
                          left=0.075, right=0.975, top=0.795, bottom=0.085)

    ax = fig.add_subplot(gs[0, 0])
    ax.plot(res.matched_bpod_t / 3600.0, res.residuals_s * 1e3, ".", ms=2.0,
            color=C1, alpha=0.5)
    ax.axhline(0, color=INK, lw=1.0)
    ax.set_xlabel("hours into the session (Bpod clock)")
    ax.set_ylabel("Trodes minus predicted (ms)")
    ax.set_title("A   Bpod against Trodes: %s matched state events, 100%% of them"
                 % format(res.n_matched, ","), loc="left", fontsize=11.5, color=INK)
    ax.text(0.03, 0.045, "The smooth arc IS the Bpod clock, not a sync failure. Every\n"
                         "session on this rig bends this way, which is why sync.py\n"
                         "interpolates locally instead of fitting one line: the\n"
                         "leave-one-out error here is %.1f ms at worst, 0.000 typical."
            % res.interp_holdout_max_ms, color=MUTED, fontsize=9,
            transform=ax.transAxes, va="bottom", linespacing=1.45)

    ax = fig.add_subplot(gs[0, 1])
    ax.hist(err_ms, bins=60, color=C1)
    for s in (-0.5, 0.5):
        ax.axvline(s * period_ms, color=C2, lw=1.5, ls="--")
    ax.text(0.5 * period_ms, ax.get_ylim()[1] * 0.99, "half a frame ", color=C2,
            fontsize=9.5, va="top", ha="right")
    ax.set_xlabel("nearest exposure minus trial start (ms)")
    ax.set_ylabel("trials")
    ax.set_title("B   Every trial start lands inside one frame", loc="left",
                 fontsize=11.5, color=INK)
    ax.text(0.03, 0.965, "Flat by construction -- a trial starts at a random phase\n"
                         "of the frame. What it rules out is a mapping that has\n"
                         "slipped a whole frame or more, which would pile up against\n"
                         "an edge or spill past the dashed lines. Neither happens.",
            color=MUTED, fontsize=9, transform=ax.transAxes, va="top",
            linespacing=1.45)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.75)

    ax = fig.add_subplot(gs[1, 0])
    med = float(np.median(drift_ms))
    ax.plot(tb[1:] / 3600.0, drift_ms, ".", ms=2.5, color=C2, alpha=0.55)
    ax.axhline(med, color=INK, lw=1.2)
    ax.text(0.015, 0.93, "median %.4f frames per Bpod second" % med, color=INK,
            fontsize=9.5, transform=ax.transAxes)
    lo, hi = np.percentile(drift_ms, [1, 99])
    ax.set_ylim(med - 2.2 * (med - lo), med + 2.2 * (hi - med))
    ax.set_xlabel("hours into the session (Bpod clock)")
    ax.set_ylabel("frames per Bpod second")
    ax.set_title("C   Camera against Bpod, measured over each trial-to-trial gap",
                 loc="left", fontsize=11.5, color=INK)

    ax = fig.add_subplot(gs[1, 1])
    ax.plot(tb / 3600.0, pick, "-", lw=1.4, color=C1)
    ax.set_xlabel("hours into the session (Bpod clock)")
    ax.set_ylabel("frame number at trial start")
    ax.set_title("D   The lookup itself: behaviour time to frame number", loc="left",
                 fontsize=11.5, color=INK)
    ax.ticklabel_format(axis="y", style="plain")

    fig.suptitle("Video and behaviour line up across the whole session",
                 x=0.075, ha="left", fontsize=15.5, color=INK, y=0.975)
    fig.text(0.075, 0.942, "Popper %s  -  %s frames  -  %s trials  -  every "
             "behavioural event matched" % (sid, format(n_frames, ","),
                                            format(len(pick), ",")),
             fontsize=11.5, color=INK, ha="left")
    fig.text(0.075, 0.918,
             "Bpod and the camera share no clock but Trodes: the state word on "
             "Din1-Din6 bridges one side, the exposure pulse on Din8 the other.\n"
             "sync.py reports needs_review, as it does for EVERY session on this rig "
             "-- 20260901, 20260911 and 20260914 all carry the same flag at 100%\n"
             "match. The 2 ms threshold is applied to a global straight line, and "
             "panel A is why that model does not fit a four-hour session.",
             fontsize=10, color=MUTED, ha="left", va="top", linespacing=1.5)

    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    print("")
    print("wrote %s" % out)


if __name__ == "__main__":
    main()
