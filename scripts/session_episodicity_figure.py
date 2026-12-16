# -*- coding: utf-8 -*-
"""How much of the session each good unit is actually present for, session by session.

For every good unit: what share of the session holds half of its spikes? A unit
firing steadily gives ~50%; a unit that only appears in one stretch gives a few
per cent. Each session is compared with its OWN Poisson null -- the same spike
counts scattered flat in time -- so a quiet unit is not mistaken for an episodic
one.

    python scripts/session_episodicity_figure.py --highlight 20261203_095409
"""
import argparse, base64, csv, glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTE, ACC, COOL, GRID = "#1c1a17", "#6e6a62", "#b2452c", "#2f6f8f", "#d9d4ca"


def conc(c):
    t = c.sum()
    if t == 0:
        return np.nan
    s = np.sort(c)[::-1]
    return (np.searchsorted(np.cumsum(s), 0.5 * t) + 1) / len(c)


def measure(rat, sid, rng, n_null=8):
    tl_p = ("Z:/Gil/%s/%s.rec/%s.kilosort/cluster_outputs/session_timeline_%s.json"
            % (rat, sid, sid, sid))
    ci_p = "Z:/Gil/%s/%s.rec/%s.kilosort/kilosort4/cluster_info.tsv" % (rat, sid, sid)
    if not (os.path.exists(tl_p) and os.path.exists(ci_p)):
        return None
    tl = json.load(open(tl_p))
    counts = {int(u): np.frombuffer(base64.b64decode(b),
                                    dtype=np.dtype(tl["counts_dtype"])).astype(float)
              for u, b in tl["counts"].items()}
    good = []
    with open(ci_p, newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if (r.get("group") or "").strip() == "good":
                good.append(int(r["cluster_id"]))
    good = [u for u in good if u in counts and counts[u].sum() > 0]
    if len(good) < 10:
        return None
    nb = len(next(iter(counts.values())))
    real, null = [], []
    for u in good:
        c = counts[u]
        N = int(c.sum())
        real.append(conc(c))
        null.append(np.median([conc(rng.multinomial(N, np.full(nb, 1.0 / nb)).astype(float))
                               for _ in range(n_null)]))
    return dict(sid=sid, rat=rat, n=len(good),
                real=np.array(real), null=np.array(null),
                lost_s=tl.get("recording_gaps_lost_s", 0.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--highlight", default="20261203_095409")
    ap.add_argument("--rats", nargs="*", default=["Popper", "Shamir_1"])
    ap.add_argument("--out", default="outputs/session_episodicity.png")
    a = ap.parse_args()
    rng = np.random.default_rng(0)

    res = []
    for rat in a.rats:
        for p in sorted(glob.glob("Z:/Gil/%s/*.rec/*.kilosort/cluster_outputs/session_timeline_*.json" % rat)):
            sid = os.path.basename(p)[len("session_timeline_"):-5]
            m = measure(rat, sid, rng)
            if m:
                res.append(m)
                print("  measured %s (%d good units)" % (sid, m["n"]), flush=True)
    res.sort(key=lambda d: d["sid"])

    fig = plt.figure(figsize=(12.6, 7.4))
    fig.patch.set_facecolor("#fbf9f5")
    gs = fig.add_gridspec(1, 2, width_ratios=[2.25, 1.0], wspace=0.26,
                          left=0.075, right=0.975, top=0.86, bottom=0.17)

    ax = fig.add_subplot(gs[0])
    x = np.arange(len(res))
    for i, d in enumerate(res):
        hot = d["sid"] == a.highlight
        col = ACC if hot else MUTE
        q = np.percentile(d["real"], [25, 50, 75]) * 100
        ax.plot([i, i], [q[0], q[2]], color=col, lw=4 if hot else 2.4,
                alpha=.95 if hot else .40, solid_capstyle="round")
        ax.plot(i, q[1], "o", color=col, ms=9 if hot else 6,
                mec="#fbf9f5", mew=1.4, zorder=3)
        ax.plot(i, np.median(d["null"]) * 100, "_", color=COOL, ms=13, mew=2.1, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([d["sid"][:8] for d in res], rotation=55, ha="right",
                       fontsize=8.5, color=MUTE)
    ax.set_ylabel("share of the session holding\nHALF of a good unit's spikes (%)",
                  color=INK, fontsize=10)
    ax.set_title("A unit that fires steadily sits near 50%. One that only appears "
                 "in a stretch sits near zero.", color=MUTE, fontsize=9.5, loc="left", pad=8)
    ax.grid(axis="y", color=GRID, lw=.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTE, labelsize=9)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.plot([], [], "_", color=COOL, ms=13, mew=2.1,
            label="what each session's own spike counts predict if firing were flat in time")
    ax.plot([], [], "o", color=MUTE, ms=6, label="observed median, bar = quartiles")
    ax.legend(loc="upper left", fontsize=8.5, frameon=False, labelcolor=MUTE)

    ax2 = fig.add_subplot(gs[1])
    hi = [d for d in res if d["sid"] == a.highlight]
    others = [d for d in res if d["sid"] != a.highlight]
    ratio_o = np.array([np.median(d["real"] / d["null"]) for d in others])
    ax2.hist(ratio_o, bins=np.linspace(0, 1.0, 18), color=MUTE, alpha=.35, lw=0)
    for d in hi:
        r = np.median(d["real"] / d["null"])
        ax2.axvline(r, color=ACC, lw=2.6)
        ax2.text(r + .02, ax2.get_ylim()[1] * .82, "%s\n%.2f" % (d["sid"][:8], r),
                 color=ACC, fontsize=9.5, va="top")
    ax2.set_xlabel("observed / null\n(1.00 = rate alone explains it)", color=INK, fontsize=9.5)
    ax2.set_ylabel("sessions", color=INK, fontsize=9.5)
    ax2.grid(axis="y", color=GRID, lw=.6)
    ax2.set_axisbelow(True)
    ax2.tick_params(colors=MUTE, labelsize=9)
    for s in ax2.spines.values():
        s.set_color(GRID)

    fig.suptitle("How episodic are the good units, session by session?",
                 color=INK, fontsize=14, x=0.075, ha="left", y=0.955)
    fig.text(0.075, 0.035,
             "Every session is measured against its own Poisson null, so sessions with "
             "quieter units are not penalised. One dot is one session's median over its good units.",
             color=MUTE, fontsize=8.5)
    fig.savefig(a.out, dpi=150, facecolor=fig.get_facecolor())
    print("wrote", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
