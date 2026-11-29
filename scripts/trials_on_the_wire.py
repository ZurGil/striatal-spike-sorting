"""How many trials does the Bpod state word show, reading Din1..Din6 ONLY?

A standalone read of the exported DIO files, restricted to the six lines that carry the
state word. Nothing here imports or touches sync_pipeline -- it is the same zero-order
hold decode done independently, so the trial count can be checked without waiting on the
extract_ttls fix and without a behavioural .mat.

Code 0 is every line low, which is what sits between trials, so the number of 0 -> 1
transitions (0 -> PreITI_start) is the number of trials that started.
"""
import collections
import glob
import os
import re
import sys

import numpy as np

FS = 30000.0


def read_dat(path):
    """(timestamps, states) from one exported Trodes DIO .dat."""
    raw = open(path, "rb").read()
    m = raw.find(b"<End settings>")
    if m < 0:
        raise SystemExit("%s: no <End settings> marker" % path)
    off = m + len(b"<End settings>")
    while off < len(raw) and raw[off] in (13, 10):
        off += 1
    body = raw[off:]
    n = len(body) // 5
    a = np.frombuffer(body[:n * 5], dtype=np.uint8).reshape(n, 5)
    t = np.ascontiguousarray(a[:, 0:4]).view(np.uint32).ravel().astype(np.int64)
    s = a[:, 4].astype(np.int64)
    if not np.all(np.diff(t) > 0):
        raise SystemExit("%s: timestamps are not strictly increasing" % path)
    if not np.all((s == 0) | (s == 1)):
        raise SystemExit("%s: a state is neither 0 nor 1" % path)
    return t, s


def main():
    sess_dir = sys.argv[1]
    sid = os.path.basename(sess_dir.rstrip("\\/")).replace(".rec", "")
    dio = os.path.join(sess_dir, sid + ".DIO")
    files = sorted(glob.glob(os.path.join(dio, "*dio_Controller_Din*.dat")),
                   key=lambda p: int(re.search(r"Din(\d+)", p).group(1)))
    print("%s" % sid)
    print("  %d Din file(s) exported: %s" % (
        len(files), ", ".join(re.search(r"Din\d+", f).group(0) for f in files)))

    use = [(int(re.search(r"Din(\d+)", f).group(1)), f) for f in files]
    use = [(ch, f) for ch, f in use if ch <= 6]
    print("  decoding Din1..Din6 only -- the state word is 6 bits, bit j-1 = Din j")

    # One sorted union of every edge time, then a zero-order hold of each line onto it.
    edges = {}
    for ch, f in use:
        edges[ch] = read_dat(f)
        print("    Din%d: %7d record(s)" % (ch, edges[ch][0].size))
    allt = np.unique(np.concatenate([t for t, _ in edges.values()]))
    word = np.zeros(allt.size, dtype=np.int64)
    for ch, (t, s) in edges.items():
        held = s[np.searchsorted(t, allt, side="right") - 1]
        held[allt < t[0]] = 0
        word += held * (1 << (ch - 1))

    chg = np.flatnonzero(np.diff(word) != 0) + 1
    chg = np.insert(chg, 0, 0)
    codes, times = word[chg], allt[chg]
    print("")
    print("  %d code change(s), codes %d..%d, codes > 63: %d"
          % (codes.size, codes.min(), codes.max(), int(np.sum(codes > 63))))
    print("  code 0 (all lines low, between trials): %d" % int(np.sum(codes == 0)))

    # A trial starts when the word leaves 0 for state 1.
    starts = np.flatnonzero((codes[:-1] == 0) & (codes[1:] == 1)) + 1
    print("  0 -> 1 transitions (trial starts): %d" % starts.size)
    if starts.size > 1:
        iti = np.diff(times[starts]) / FS
        print("  trial-to-trial interval: median %.2f s, min %.2f, max %.2f"
              % (np.median(iti), iti.min(), iti.max()))
        print("  first trial at %.1f s, last at %.1f s into the recording"
              % ((times[starts[0]] - allt[0]) / FS, (times[starts[-1]] - allt[0]) / FS))

    hist = collections.Counter(codes.tolist())
    print("")
    print("  the ten most frequent codes: %s"
          % ", ".join("%d x%d" % (k, v) for k, v in hist.most_common(10)))


if __name__ == "__main__":
    main()
