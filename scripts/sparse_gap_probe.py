"""Sparse timestamp probe: find every acquisition gap in a raw Trodes .rec.

probe1.dat rows stay contiguous when acquisition drops out, but the absolute
sample counter in each packet JUMPS. The jump IS the dropout, recorded by the
hardware. So reading 4 bytes every N packets detects any gap for ~0.1 GB of IO
instead of a 250 GB full pass.
"""
import os
import sys

import numpy as np

PATH = sys.argv[1]
N_PROBES = int(sys.argv[2]) if len(sys.argv) > 2 else 30000

HEADER = 254905
PACKET = 856
TS_OFF = 84

size = os.path.getsize(PATH)
body = size - HEADER
npk = body // PACKET
print("file    %s" % PATH)
print("size    %d bytes" % size)
print("packets %d  (%d trailing bytes past the last whole packet)"
      % (npk, body % PACKET))
print("        %.1f s of samples at 30 kHz" % (npk / 30000.0))
print("")

idx = np.unique(np.linspace(0, npk - 1, N_PROBES).astype(np.int64))
ts = np.empty(idx.size, dtype=np.int64)
fh = open(PATH, "rb", buffering=0)
for k, p in enumerate(idx):
    fh.seek(HEADER + p * PACKET + TS_OFF)
    ts[k] = int(np.frombuffer(fh.read(4), dtype="<u4")[0])

print("probes  %d, every %d packets (%.3f s)"
      % (idx.size, idx[1] - idx[0], (idx[1] - idx[0]) / 30000.0))
print("ts      first %d  last %d" % (ts[0], ts[-1]))
print("")

# d is a step function of packet index: it rises by the size of each gap.
d = (ts - ts[0]) - (idx - idx[0])
if np.any(np.diff(d) < 0):
    print("WARNING: counter went BACKWARDS somewhere -- not a plain dropout")

steps = np.flatnonzero(np.diff(d) != 0)
print("total missing samples across the file: %d (%.3f s)"
      % (d[-1], d[-1] / 30000.0))
print("intervals containing a gap: %d" % steps.size)
print("")
for s in steps:
    lo, hi = idx[s], idx[s + 1]
    miss = d[s + 1] - d[s]
    print("  gap of %d samples (%.3f s) somewhere in packets %d..%d  (%.3f..%.3f s)"
          % (miss, miss / 30000.0, lo, hi, lo / 30000.0, hi / 30000.0))

# Report the clean stretch after the last gap -- that is what block 2 lives in.
if steps.size:
    after = idx[steps[-1] + 1]
    print("")
    print("clean from packet %d (%.3f s) to the end of the file: %.3f s with no gap"
          % (after, after / 30000.0, (npk - after) / 30000.0))
