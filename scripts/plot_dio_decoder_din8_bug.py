"""The eight-file export breaks the Bpod state word -- drawn, for 20261125_092028.

Three panels:
  A  what each decode produces: the code histogram, all eight Din files vs Din1..Din6
  B  one minute of the word, both ways, so the camera's 60 Hz contribution is visible
  C  the wire's fixed-duration states against the protocol's declared durations

Reads only the exported DIO .dat files. Touches nothing under sync_pipeline.
"""
import collections
import glob
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trials_on_the_wire import read_dat   # noqa: E402

FS = 30000.0
SESS = r"F:\Gil\Popper\20261125_092028.rec"
OUT = (r"D:\Gil\spike_sorting_agent\outputs\dio_decoder_din8_bug"
       r"\20261125_092028_state_word_decode.png")

# The protocol's fixed-duration states, from Bpod's own record of what it ran. Taken from
# the Nov 17 session file because Nov 25's has not been copied off the Bpod computer yet;
# these three are set by the protocol, not by the rat, so they are the same every session.
DECLARED = {1: ("PreITI_start", 50.0), 2: ("preITI", 500.0), 40: ("ITI", 1000.0)}


def decode(sess, max_ch):
    sid = os.path.basename(sess.rstrip("\\/")).replace(".rec", "")
    files = glob.glob(os.path.join(sess, sid + ".DIO", "*dio_Controller_Din*.dat"))
    edges = {}
    for f in files:
        ch = int(re.search(r"Din(\d+)", f).group(1))
        if ch <= max_ch:
            edges[ch] = read_dat(f)
    allt = np.unique(np.concatenate([t for t, _ in edges.values()]))
    word = np.zeros(allt.size, dtype=np.int64)
    for ch, (t, s) in edges.items():
        held = s[np.searchsorted(t, allt, side="right") - 1]
        held[allt < t[0]] = 0
        word += held * (1 << (ch - 1))
    chg = np.insert(np.flatnonzero(np.diff(word) != 0) + 1, 0, 0)
    return word[chg], allt[chg], allt, word


c8, t8, at8, w8 = decode(SESS, 8)
c6, t6, at6, w6 = decode(SESS, 6)
print("all eight : %d events, codes %d..%d, >63: %d, code-0: %d"
      % (c8.size, c8.min(), c8.max(), int(np.sum(c8 > 63)), int(np.sum(c8 == 0))))
print("Din1..Din6: %d events, codes %d..%d, >63: %d, code-0: %d"
      % (c6.size, c6.min(), c6.max(), int(np.sum(c6 > 63)), int(np.sum(c6 == 0))))

INK, MUTED = "#20232a", "#6b7280"
BAD, GOOD = "#b3443b", "#2f6f8f"
fig = plt.figure(figsize=(13.0, 10.4), facecolor="white")
gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.0, 0.72], hspace=0.60,
                      left=0.135, right=0.975, top=0.845, bottom=0.07)

# ---- A: where the codes land -------------------------------------------------------
ax = fig.add_subplot(gs[0])
bins = np.arange(0, 180)
ax.hist(c8, bins=bins, color=BAD, alpha=0.85,
        label="all eight Din files, what the decoder does today:\n"
              "%s events, codes 0-%d" % (format(c8.size, ","), c8.max()))
ax.hist(c6, bins=bins, color=GOOD, alpha=0.9,
        label="Din1-Din6 only, the fix:\n%s events, codes 0-%d"
              % (format(c6.size, ","), c6.max()))
ax.axvline(63.5, color=INK, lw=1.4, ls="--")
ax.set_yscale("log")
ax.set_ylim(0.7, 3e6)
ax.set_xlim(-2, 178)
ax.annotate("63 - the ceiling of a 6-bit word.\n%s of %s events (%.1f%%) sit above it"
            % (format(int(np.sum(c8 > 63)), ","), format(c8.size, ","),
               100.0 * np.sum(c8 > 63) / c8.size),
            xy=(64, 3e3), xytext=(88, 1.2e5), color=BAD, fontsize=10.5, va="center",
            arrowprops=dict(arrowstyle="->", color=BAD, lw=1.2))
ax.set_xlabel("decoded state code")
ax.set_ylabel("events (log)")
ax.set_title("A   Din8 carries the camera, so folding it in adds 128 to every code "
             "while the shutter is open", loc="left", fontsize=12, color=INK, pad=8)
ax.legend(frameon=False, fontsize=9.5, loc="upper left", bbox_to_anchor=(0.012, 0.99))

# ---- B: a third of a second of the word, where the 60 Hz is actually resolvable ----
ax = fig.add_subplot(gs[1])
anchor = t6[np.flatnonzero((c6[:-1] == 0) & (c6[1:] == 1))[40] + 1]
t0, t1 = anchor - int(0.05 * FS), anchor + int(0.30 * FS)
for at, w, col, lab, lw in ((at8, w8, BAD, "all eight Din files", 1.3),
                            (at6, w6, GOOD, "Din1-Din6 only", 2.2)):
    k = (at >= t0) & (at <= t1)
    ax.step((at[k] - t0) / FS * 1000.0, w[k], where="post", color=col, lw=lw, label=lab)
ax.axhline(63, color=INK, lw=1.0, ls="--")
ax.text(4, 68, "63", color=INK, fontsize=9.5, ha="left")
ax.set_xlim(0, 350)
ax.set_ylim(-8, 180)
ax.set_xlabel("milliseconds into the window (a trial starts at 50 ms)")
ax.set_ylabel("decoded code")
ax.set_title("B   350 ms of the same recording: the camera turns each state into a "
             "60 Hz square wave between code and code+128",
             loc="left", fontsize=12, color=INK, pad=8)
ax.legend(frameon=False, fontsize=10, loc="upper right", ncol=1)

# ---- C: how far the wire sits from the protocol's declared duration ----------------
ax = fig.add_subplot(gs[2])
dwell6 = np.diff(np.append(t6, at6[-1]))
by = collections.defaultdict(list)
for c, d in zip(c6, dwell6):
    by[int(c)].append(d / FS * 1000.0)
rows = []
for code, (name, ms) in sorted(DECLARED.items()):
    d = np.array(by[code])
    rows.append((code, name, ms, float(np.median(d)), d.min(), d.max(), d.size))
y = np.arange(len(rows))[::-1]
for yi, r in zip(y, rows):
    ax.plot([r[4] - r[2], r[5] - r[2]], [yi, yi], color=GOOD, lw=6,
            solid_capstyle="round", zorder=2, alpha=0.55)
    ax.plot(r[3] - r[2], yi, "o", ms=9, color=GOOD, zorder=3)
    ax.text(0.545, yi, "wire %.4f ms   (n = %s)" % (r[3], format(r[6], ",")),
            fontsize=10, color=GOOD, va="center", ha="right")
ax.axvline(0, color=INK, lw=1.6, zorder=1)
ax.axvspan(-1.0 / 30.0, 1.0 / 30.0, color=INK, alpha=0.07, zorder=0)
ax.set_yticks(y)
ax.set_yticklabels(["code %d  %s\ndeclared %g ms" % (r[0], r[1], r[2]) for r in rows],
                   fontsize=10)
ax.set_ylim(-0.6, len(rows) - 0.4)
ax.set_xlim(-0.30, 0.56)
ax.set_xlabel("wire duration minus the duration the protocol declares (ms); "
              "the grey band is one 33.3 us sample")
ax.set_title("C   The six-line decode is also the CORRECT one: every fixed-duration "
             "state lands within a sample or two of its declared value",
             loc="left", fontsize=12, color=INK, pad=8)

fig.suptitle("The eight-file DIO export corrupts the Bpod state word",
             x=0.085, ha="left", fontsize=15.5, color=INK, y=0.985)
fig.text(0.085, 0.956, "Popper 20261125_092028  -  3 h 55 m  -  872 trials on the wire",
         fontsize=11.5, color=INK, ha="left")
fig.text(0.085, 0.930,
         "dio_decoder.extract_ttls globs *Din*.dat and weights each file 2**(ch-1). The "
         "export gained Din7 and Din8 on 2026-11-24, so the camera's exposure pulse now\n"
         "adds 128. Restricting the glob to Din1-Din6 restores codes 0-43, 873 code-0 "
         "events and 872 trial starts. No synced/ dataset exists for this session yet.",
         fontsize=10, color=MUTED, ha="left", va="top", linespacing=1.5)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=150, facecolor="white")
print("wrote %s" % OUT)
for r in rows:
    print("  code %2d %-14s declared %8.3f ms   wire median %8.4f  (%+.4f ms, "
          "%.1f samples)" % (r[0], r[1], r[2], r[3], r[3] - r[2],
                             (r[3] - r[2]) / (1000.0 / FS)))
