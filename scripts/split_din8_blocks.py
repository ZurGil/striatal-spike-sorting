# -*- coding: utf-8 -*-
"""Split the Din8 pulse train at its one long silence and count each block."""
import sys
import numpy as np

path = sys.argv[1]
raw = open(path, "rb").read()
h = raw.find(b"<End settings>")
off = h + len(b"<End settings>")
while raw[off:off + 1] in (b"\n", b"\r"):
    off += 1
rec = np.frombuffer(raw[off:], dtype=np.dtype([("t", "<u4"), ("s", "u1")]))
t = rec["t"].astype(np.int64)
s = rec["s"].astype(np.int64)

rise = t[s == 1]
fall = t[s == 0]
# pair each rise with the first fall after it
print("records %d  rises %d  falls %d" % (rec.size, rise.size, fall.size))

# the silence between blocks: a gap between consecutive RISES far above one frame
dr = np.diff(rise)
med = int(np.median(dr))
big = np.flatnonzero(dr > 10 * med)
print("modal frame interval %d samples (%.4f ms)" % (med, med / 30.0))
print("inter-rise gaps > 10x modal: %d" % big.size)
for k in big:
    print("  after rise #%d at %.3f s -> next rise at %.3f s : silence %.3f s"
          % (k, (rise[k] - t[0]) / 30000.0, (rise[k + 1] - t[0]) / 30000.0,
             dr[k] / 30000.0))

bounds = [0] + [int(k) + 1 for k in big] + [rise.size]
for i in range(len(bounds) - 1):
    a, b = bounds[i], bounds[i + 1]
    seg = rise[a:b]
    print("")
    print("block %d : %d pulses" % (i + 1, seg.size))
    print("   first rise  sample %d   wall %.3f s" % (seg[0], (seg[0] - t[0]) / 30000.0))
    print("   last  rise  sample %d   wall %.3f s" % (seg[-1], (seg[-1] - t[0]) / 30000.0))
    d = np.diff(seg)
    print("   intervals   median %.4f ms  mean %.4f ms  max %.3f ms"
          % (np.median(d) / 30.0, d.mean() / 30.0, d.max() / 30.0))
    odd = np.flatnonzero(d > 1.5 * np.median(d))
    print("   intervals > 1.5x median inside the block: %d" % odd.size)
    for k in odd:
        print("      at %.3f s : %.3f ms" % ((seg[k] - t[0]) / 30000.0, d[k] / 30.0))
    print("   implied rate %.4f Hz" % ((seg.size - 1) * 30000.0 / (seg[-1] - seg[0])))
