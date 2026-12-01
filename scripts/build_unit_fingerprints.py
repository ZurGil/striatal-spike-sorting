# -*- coding: utf-8 -*-
"""One descriptor per unit per time window, cached, so matching can be iterated.

A unit leaves more evidence than where it sat. This builds, for each unit and each
time window of a session, everything that can be computed from THAT WINDOW'S
SPIKES ALONE -- which is the condition that makes a split-half test honest and is
also exactly what is available when comparing two real sessions:

    position     median x and depth of the spike position estimates
    amplitude    median and spread
    footprint    384-channel map of how much energy the unit puts on each site
    shape        384 x nPC matrix of mean PC coefficients: the waveform's SHAPE
                 on each channel, not just how big it is there
    acg          autocorrelogram, 1 ms bins -- physiology, and the one feature
                 that does not care where the probe is at all
    rate         spikes per second in the window
    template     the spike-weighted mean template, time x channel

WHY THE TEMPLATE IS HERE AS WELL AS EXCLUDED: within ONE session it is shared by
every window, so a split-half test must not score with it -- that is the answer
key. Between two sessions sorted independently it is the opposite: it is the only
waveform evidence that IS comparable, because the PC coefficients are projections
onto a basis each sort computes for itself. It is stored; which experiment may
use it is the experiment's business.

WHY NOT THE TEMPLATE: templates.npy is a property of the whole sort, shared by
every window, so scoring a split-half test with it would be scoring the answer
key. Across two real sessions the template IS independent and is worth using; it
is deliberately left out here so the accuracy numbers mean something.

The PC features are read in ONE sequential pass. Reading the selected spikes by
random access over SMB is a thousand times slower -- that was measured, not
guessed.

Read-only: opens the kilosort arrays, writes one .npz into outputs/.
"""
import argparse
import os
import sys
import time

import numpy as np

OUTDIR = r"D:\Gil\spike_sorting_agent\outputs\cross_session_matching"
CHUNK = 200_000           # spikes per read; 200k x nPC x nCh x 4B is ~50 MB


def ks_dir(sid, root):
    return os.path.join(root, sid + ".rec", sid + ".kilosort", "kilosort4")


def acg(times_s, nbins=60, binsize=0.001, max_shift=60):
    """Autocorrelogram out to nbins*binsize, normalised to sum 1.

    Vectorised by lag rather than by spike: for each k, every pair that is k
    spikes apart is one subtraction of two slices. Once no pair at lag k still
    falls inside the window, no larger k can either, so the loop stops there --
    for a 10 Hz unit that is a handful of passes over the array.
    """
    h = np.zeros(nbins, dtype=np.float64)
    t = np.asarray(times_s, dtype=np.float64)
    span = nbins * binsize
    for k in range(1, max_shift + 1):
        if t.size <= k:
            break
        d = t[k:] - t[:-k]
        d = d[d < span]
        if d.size == 0:
            break
        h += np.bincount((d / binsize).astype(np.int64), minlength=nbins)[:nbins]
    s = h.sum()
    return h / s if s > 0 else h


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--root", default=r"Z:\Gil\Popper")
    ap.add_argument("--windows", default="halves",
                    choices=("halves", "quarters", "whole"),
                    help="halves/quarters give two windows of ONE session, for the "
                         "ground-truthed test; whole gives a single window, for "
                         "comparing two real sessions to each other")
    ap.add_argument("--max-spikes", type=int, default=600,
                    help="PC rows read per unit per window")
    ap.add_argument("--min-spikes", type=int, default=300)
    ap.add_argument("--fs", type=float, default=30000.0)
    a = ap.parse_args()

    d = ks_dir(a.session, a.root)
    st = np.load(os.path.join(d, "spike_times.npy")).ravel().astype(np.int64)
    cl = np.load(os.path.join(d, "spike_clusters.npy")).ravel().astype(np.int64)
    am = np.load(os.path.join(d, "amplitudes.npy")).ravel().astype(np.float32)
    po = np.load(os.path.join(d, "spike_positions.npy"))
    tp = np.load(os.path.join(d, "spike_templates.npy")).ravel().astype(np.int64)
    pci = np.load(os.path.join(d, "pc_feature_ind.npy")).astype(np.int64)
    pcf = np.load(os.path.join(d, "pc_features.npy"), mmap_mode="r")
    tmpl = np.load(os.path.join(d, "templates.npy"))
    nspk, npc, nloc = pcf.shape
    nchan = int(np.load(os.path.join(d, "channel_positions.npy")).shape[0])
    print("%s: %s spikes, pc_features %s, %d channels"
          % (a.session, format(nspk, ","), str(pcf.shape), nchan))
    print("read-only; nothing in the sort is modified\n")

    t0, t1 = int(st[0]), int(st[-1])
    if a.windows == "whole":
        wins = [(t0, t1 + 1)]
    elif a.windows == "halves":
        mid = t0 + (t1 - t0) // 2
        wins = [(t0, mid), (mid, t1 + 1)]
    else:
        q = (t1 - t0) // 4
        wins = [(t0, t0 + q), (t0 + 3 * q, t1 + 1)]

    # Group the spikes by cluster ONCE. Scanning all 25 M spikes per unit per
    # window would be ~900 passes over the array; this is one sort.
    order = np.argsort(cl, kind="stable")
    cl_sorted = cl[order]
    units = np.unique(cl_sorted)
    bounds = np.searchsorted(cl_sorted, units)
    groups = np.split(order, bounds[1:])     # spike indices per unit, still ascending

    sel_mask = np.zeros(nspk, dtype=bool)
    members = {}
    rng = np.random.default_rng(0)
    for u, g in zip(units, groups):
        tg = st[g]                            # ascending, because g is ascending
        for w, (lo, hi) in enumerate(wins):
            i0, i1 = np.searchsorted(tg, (lo, hi))
            idx = g[i0:i1]
            if idx.size < a.min_spikes:
                continue
            members[(int(u), w)] = idx
            pick = idx if idx.size <= a.max_spikes else rng.choice(idx, a.max_spikes,
                                                                   replace=False)
            sel_mask[pick] = True
    print("%d (unit, window) pairs; %s PC rows to read"
          % (len(members), format(int(sel_mask.sum()), ",")))

    # Accumulate the shape matrix and footprint in ONE sequential pass.
    keys = sorted(members)
    kidx = {k: i for i, k in enumerate(keys)}
    shape = np.zeros((len(keys), nchan, npc), dtype=np.float64)
    count = np.zeros((len(keys), nchan), dtype=np.float64)
    energy = np.zeros((len(keys), nchan), dtype=np.float64)

    spike_key = np.full(nspk, -1, dtype=np.int64)
    for k, idx in members.items():
        spike_key[idx] = kidx[k]

    t_start = time.time()
    done = 0
    for s0 in range(0, nspk, CHUNK):
        s1 = min(s0 + CHUNK, nspk)
        m = sel_mask[s0:s1]
        if not m.any():
            continue
        rows = np.asarray(pcf[s0:s1])[m]                  # (n, npc, nloc)
        gidx = np.flatnonzero(m) + s0
        ks = spike_key[gidx]
        ch = pci[tp[gidx]]                                # (n, nloc) global channels
        e = np.sqrt((rows ** 2).sum(axis=1))              # (n, nloc)
        kk = np.repeat(ks, nloc)
        cc = ch.ravel()
        np.add.at(energy, (kk, cc), e.ravel())
        np.add.at(count, (kk, cc), 1.0)
        for p in range(npc):
            np.add.at(shape, (kk, cc, p), rows[:, p, :].ravel())
        done += int(m.sum())
        if (s0 // CHUNK) % 20 == 0:
            el = time.time() - t_start
            print("   %s/%s rows   %.0f s" % (format(done, ","),
                                              format(int(sel_mask.sum()), ","), el))
            sys.stdout.flush()
    print("   PC pass done in %.0f s" % (time.time() - t_start))

    nz = count > 0
    energy[nz] /= count[nz]
    shape[nz] /= count[nz][:, None]

    # The per-spike scalars, the ACG and the mean template: no PC data needed.
    recs = []
    mean_templates = np.zeros((len(keys), tmpl.shape[1], tmpl.shape[2]),
                              dtype=np.float32)
    for k in keys:
        u, w = k
        idx = members[k]
        p = po[idx]
        ts = st[idx] / a.fs
        # the unit's template is the average of its spikes' templates, weighted
        # by how many spikes used each -- a unit split across templates gets the
        # mixture it actually fired, not whichever one Kilosort listed first
        tid, cnt = np.unique(tp[idx], return_counts=True)
        tw = cnt / cnt.sum()          # NOT w: w is the window index, unpacked above
        mean_templates[len(recs)] = np.tensordot(tw, tmpl[tid], axes=(0, 0))
        recs.append(dict(
            unit=u, window=w, n=idx.size,
            x=float(np.median(p[:, 0])), y=float(np.median(p[:, 1])),
            sx=float(np.subtract(*np.percentile(p[:, 0], [75, 25]))),
            sy=float(np.subtract(*np.percentile(p[:, 1], [75, 25]))),
            amp=float(np.median(am[idx])),
            amp_iqr=float(np.subtract(*np.percentile(am[idx], [75, 25]))),
            rate=float(idx.size / max(ts[-1] - ts[0], 1e-9)),
            acg=acg(ts),
        ))
    print("built %d descriptors" % len(recs))

    os.makedirs(OUTDIR, exist_ok=True)
    out = os.path.join(OUTDIR, "%s_fingerprints_%s.npz" % (a.session, a.windows))
    np.savez_compressed(
        out,
        unit=np.array([r["unit"] for r in recs]),
        window=np.array([r["window"] for r in recs]),
        n=np.array([r["n"] for r in recs]),
        x=np.array([r["x"] for r in recs]), y=np.array([r["y"] for r in recs]),
        sx=np.array([r["sx"] for r in recs]), sy=np.array([r["sy"] for r in recs]),
        amp=np.array([r["amp"] for r in recs]),
        amp_iqr=np.array([r["amp_iqr"] for r in recs]),
        rate=np.array([r["rate"] for r in recs]),
        acg=np.array([r["acg"] for r in recs]),
        footprint=energy.astype(np.float32),
        shape=shape.astype(np.float32),
        template=mean_templates,
        chanpos=np.load(os.path.join(d, "channel_positions.npy")),
    )
    print("wrote %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
