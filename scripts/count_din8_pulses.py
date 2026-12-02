"""Count camera pulses in an exported Trodes DIO .dat (Fields: <time uint32><state uint8>)."""
import sys

import numpy as np

path = sys.argv[1]
# Frames the camera reported for this block, for the reconciliation at the end.
# Omit it to just report the pulse count.
EXPECT = int(sys.argv[2]) if len(sys.argv) > 2 else None
raw = open(path, "rb").read()
marker = b"<End settings>"
i = raw.find(marker)
if i < 0:
    raise SystemExit("no <End settings> marker")
off = i + len(marker)
while off < len(raw) and raw[off] in (13, 10):
    off += 1

body = raw[off:]
rec = 5
n = len(body) // rec
if len(body) % rec:
    print("WARNING: %d trailing byte(s) after %d whole records" % (len(body) % rec, n))

a = np.frombuffer(body[:n * rec], dtype=np.uint8).reshape(n, rec)
t = np.ascontiguousarray(a[:, 0:4]).view(np.uint32).ravel().astype(np.int64)
s = a[:, 4].astype(np.int8)

print("file   %s" % path)
print("header %d bytes, %d state-change records" % (off, n))
print("time   first %d  last %d  span %.3f s at 30 kHz"
      % (t[0], t[-1], (t[-1] - t[0]) / 30000.0))
print("states present: %s" % np.unique(s))
print("monotonic timestamps: %s" % bool(np.all(np.diff(t) > 0)))
print("alternating states  : %s" % bool(np.all(np.diff(s) != 0)))

rise = np.flatnonzero((s[1:] == 1) & (s[:-1] == 0)) + 1
fall = np.flatnonzero((s[1:] == 0) & (s[:-1] == 1)) + 1
print("")
print("first record state %d at t=%d  (the level the line was already at)" % (s[0], t[0]))
print("rising edges : %d" % rise.size)
print("falling edges: %d" % fall.size)

# Exposure = the HIGH phase on this rig (as-built doc section 2): pair each rise with the
# next fall and drop a half pulse at either boundary.
j = np.searchsorted(fall, rise)
keep = j < fall.size
r, f = rise[keep], fall[j[keep]]
print("complete high pulses (rise paired with next fall): %d" % r.size)

iv = np.diff(t[r]) / 30000.0 * 1000.0
w = (t[f] - t[r]) / 30000.0 * 1000.0
med = float(np.median(iv))
print("")
print("frame interval  mean %.4f ms (%.4f Hz)  median %.4f  std %.4f"
      % (iv.mean(), 1000.0 / iv.mean(), med, iv.std()))
print("                min %.4f  max %.4f  intervals > 1.5x median: %d"
      % (iv.min(), iv.max(), int(np.sum(iv > 1.5 * med))))
print("exposure (high) mean %.4f ms  std %.4f  min %.4f  max %.4f"
      % (w.mean(), w.std(), w.min(), w.max()))
ppm = (1000.0 / iv.mean() / (1000.0 / med) - 1.0) * 1e6
print("camera clock vs Trodes: %.4f Hz, %+.0f ppm against the modal interval"
      % (1000.0 / iv.mean(), ppm))

if EXPECT is not None:
    print("")
    print("camera reported        : %d frames" % EXPECT)
    print("complete pulses on Din8: %d" % r.size)
    print("difference             : %+d" % (r.size - EXPECT))
