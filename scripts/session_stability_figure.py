# -*- coding: utf-8 -*-
"""What the session looks like across its whole length, per unit.

Draws the firing of every `good` unit over the session, so drift, dropouts and
acquisition gaps are visible at a glance. This is NOT a task-aligned response:
it needs no Bpod file, and it is what can be checked when sync_pipeline has not
run.

    python scripts/session_stability_figure.py <session_id> --rat Popper
"""
import argparse, base64, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

INK  = "#1c1a17"
MUTE = "#6e6a62"
ACC  = "#b2452c"
GRID = "#d9d4ca"


def load(sid, rat):
    tl = ("Z:/Gil/%s/%s.rec/%s.kilosort/cluster_outputs/session_timeline_%s.json"
          % (rat, sid, sid, sid))
    d = json.load(open(tl))
    counts = {}
    for uid, b64 in d["counts"].items():
        counts[int(uid)] = np.frombuffer(base64.b64decode(b64),
                                         dtype=np.dtype(d["counts_dtype"]))
    return d, counts


def good_units(sid, rat):
    import csv
    p = "Z:/Gil/%s/%s.rec/%s.kilosort/kilosort4/cluster_info.tsv" % (rat, sid, sid)
    out = []
    with open(p, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if (row.get("group") or "").strip() == "good":
                out.append(int(row["cluster_id"]))
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session_id")
    ap.add_argument("--rat", default="Popper")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    sid = a.session_id

    d, counts = load(sid, a.rat)
    bin_s = float(d["bin_s"])
    gaps = d.get("recording_gaps", [])
    tm = np.array(d["trial_markers"]["t_s"], float)
    t0 = float(d["ephys_t0_s"])
    units = [u for u in good_units(sid, a.rat) if u in counts]

    n_bins = len(next(iter(counts.values())))
    t = t0 + bin_s * (np.arange(n_bins) + 0.5)

    R = np.vstack([counts[u].astype(float) / bin_s for u in units])
    # each unit on its own scale, so a 0.5 Hz unit reads like a 40 Hz one
    peak = np.maximum(R.max(axis=1, keepdims=True), 1e-9)
    Rn = R / peak
    order = np.argsort([np.argmax(np.convolve(r, np.ones(5) / 5, "same")) for r in Rn])
    Rn, units_o = Rn[order], [units[i] for i in order]

    fig = plt.figure(figsize=(13.2, 8.6))
    fig.patch.set_facecolor("#fbf9f5")
    gs = fig.add_gridspec(3, 1, height_ratios=[3.1, 1.0, 1.0], hspace=0.33,
                          left=0.085, right=0.975, top=0.90, bottom=0.075)

    cmap = LinearSegmentedColormap.from_list(
        "ember", ["#fbf9f5", "#e8d9c4", "#d59a63", "#b2452c", "#5c1d12"])

    ax = fig.add_subplot(gs[0])
    ax.imshow(Rn, aspect="auto", origin="lower", cmap=cmap, vmin=0, vmax=1,
              extent=[t[0] / 60, t[-1] / 60, 0, len(units_o)], interpolation="nearest")
    ax.set_ylabel("good units, ordered by when they peak", color=INK, fontsize=10)
    ax.set_title("%s  -  every good unit across the whole session" % sid,
                 color=INK, fontsize=13, loc="left", pad=12)
    for g in gaps:
        ax.axvspan(g["t0"] / 60, g["t1"] / 60, color="#2f6f8f", alpha=.55, lw=0)
    ax.tick_params(colors=MUTE, labelsize=9)
    for s in ax.spines.values():
        s.set_color(GRID)

    ax2 = fig.add_subplot(gs[1], sharex=ax)
    med = np.median(R, axis=0)
    ax2.fill_between(t / 60, 0, med, color=ACC, alpha=.22, lw=0)
    ax2.plot(t / 60, med, color=ACC, lw=1.6)
    ax2.set_ylabel("median rate\nacross good units (Hz)", color=INK, fontsize=9)
    for g in gaps:
        ax2.axvspan(g["t0"] / 60, g["t1"] / 60, color="#2f6f8f", alpha=.55, lw=0)
    ax2.tick_params(colors=MUTE, labelsize=9)
    ax2.grid(axis="y", color=GRID, lw=.6)
    ax2.set_axisbelow(True)
    for s in ax2.spines.values():
        s.set_color(GRID)

    ax3 = fig.add_subplot(gs[2], sharex=ax)
    edges = np.arange(t[0], t[-1] + 60, 60.0)
    hist, _ = np.histogram(tm, bins=edges)
    ax3.step(edges[:-1] / 60, hist, where="post", color="#2f6f8f", lw=1.4)
    ax3.set_ylabel("trials started\nper minute", color=INK, fontsize=9)
    ax3.set_xlabel("minutes into the session", color=INK, fontsize=10)
    for g in gaps:
        ax3.axvspan(g["t0"] / 60, g["t1"] / 60, color="#2f6f8f", alpha=.55, lw=0)
    ax3.tick_params(colors=MUTE, labelsize=9)
    ax3.grid(axis="y", color=GRID, lw=.6)
    ax3.set_axisbelow(True)
    for s in ax3.spines.values():
        s.set_color(GRID)

    lost = d.get("recording_gaps_lost_s", 0.0)
    fig.text(0.085, 0.945,
             "%d good units  |  %d trials  |  %.2f h recorded  |  "
             "blue bands = %d acquisition gap(s), %.1f s never recorded"
             % (len(units_o), len(tm), (t[-1] - t[0]) / 3600.0, len(gaps), lost),
             color=MUTE, fontsize=9.5)
    fig.text(0.085, 0.022,
             "One row is one good unit, each scaled to its own peak, so a quiet unit reads like a loud one. "
             "This is firing over wall-clock time, not a task-aligned response.",
             color=MUTE, fontsize=8.5)

    out = a.out or "outputs/session_stability_%s.png" % sid
    fig.savefig(out, dpi=150, facecolor=fig.get_facecolor())
    print("wrote", os.path.abspath(out))
    print("  good units %d, bins %d of %.0f s, gaps %d (%.1f s lost)"
          % (len(units_o), n_bins, bin_s, len(gaps), lost))


if __name__ == "__main__":
    main()
