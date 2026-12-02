# -*- coding: utf-8 -*-
"""Verify a session copied from the acquisition disk to Z before freeing the source.

    python scripts/verify_session_copy.py <session_id> <src_root> <dst_root> [--full]

Matching sizes is what robocopy already told us; it does not catch a torn block
or a half-written sector, and the .rec is the one file in the pipeline that
cannot be regenerated from anything else. So nothing is deleted on a size check.

Two modes:

  sampled (default)  Everything up to 2 GiB is hashed whole. The two huge files
                     are hashed at evenly spaced 32 MiB windows, first and last
                     chunk always included, so a truncation, a shifted write or
                     a torn block shows up. ~7 GiB of reads, about a minute.

  --full             sha256 of every byte on both sides. The two sides live on
                     different devices, so each gets its own thread and the
                     reads overlap: wall time is set by the slower device, not
                     by their sum. Hours for a full session. This is the one to
                     pass before deleting anything.

Exit status is 0 only if every file matched.
"""
import argparse
import hashlib
import os
import sys
import threading
import time

WHOLE_MAX = 2 * 1024 ** 3        # hash anything up to this in full, in both modes
CHUNK = 32 * 1024 * 1024         # sampled-mode window
N_WIN_DEFAULT = 16
N_WIN_REC = 32                   # the .rec is irreplaceable, so sample it harder
BUF = 16 * 1024 * 1024


def hash_whole(path, out=None, key=None):
    h = hashlib.sha256()
    n = 0
    with open(path, "rb", buffering=0) as f:
        while True:
            b = f.read(BUF)
            if not b:
                break
            h.update(b)
            n += len(b)
    if out is not None:
        out[key] = (h.hexdigest(), n)
    return h.hexdigest(), n


def hash_windows(path, nwin):
    """Hash nwin evenly spaced windows. The offset goes into the digest too, so
    a block copied to the wrong place does not hash the same."""
    size = os.path.getsize(path)
    h = hashlib.sha256()
    read = 0
    offs = [max(0, int(round(k * (size - CHUNK) / float(nwin - 1))))
            for k in range(nwin)]
    with open(path, "rb", buffering=0) as f:
        for o in offs:
            f.seek(o)
            h.update(o.to_bytes(8, "little"))
            left = min(CHUNK, size - o)
            while left:
                b = f.read(min(BUF, left))
                if not b:
                    break
                h.update(b)
                left -= len(b)
                read += len(b)
    return h.hexdigest(), read, offs[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session_id")
    ap.add_argument("src_root", help="e.g. F:/Gil/Popper")
    ap.add_argument("dst_root", help="e.g. Z:/Gil/Popper")
    ap.add_argument("--full", action="store_true",
                    help="hash every byte on both sides (slow; required before deleting)")
    args = ap.parse_args()

    src = args.src_root.rstrip("/\\") + "/" + args.session_id + ".rec"
    dst = args.dst_root.rstrip("/\\") + "/" + args.session_id + ".rec"
    for d in (src, dst):
        if not os.path.isdir(d):
            print("not a directory: %s" % d)
            return 2

    rel = []
    for root, _, files in os.walk(src):
        for fn in files:
            rel.append(os.path.relpath(os.path.join(root, fn), src).replace("\\", "/"))
    rel.sort(key=lambda r: os.path.getsize(src + "/" + r))

    print("%s verification of %s" % ("FULL" if args.full else "sampled", args.session_id))
    print("  src %s" % src)
    print("  dst %s" % dst)
    print("")

    bad = 0
    total_read = 0
    t_all = time.time()
    for r in rel:
        a, b = src + "/" + r, dst + "/" + r
        if not os.path.exists(b):
            print("MISSING  %s" % r)
            bad += 1
            continue
        sa, sb = os.path.getsize(a), os.path.getsize(b)
        if sa != sb:
            print("SIZE     %s  src=%d dst=%d" % (r, sa, sb))
            bad += 1
            continue

        t0 = time.time()
        if args.full or sa <= WHOLE_MAX:
            # Two devices, two threads: the reads overlap instead of queueing.
            out = {}
            ta = threading.Thread(target=hash_whole, args=(a, out, "s"))
            tb = threading.Thread(target=hash_whole, args=(b, out, "d"))
            ta.start()
            tb.start()
            ta.join()
            tb.join()
            ha, na = out["s"]
            hb, nb = out["d"]
            ok = (ha == hb) and (na == nb == sa)
            mode = "full"
            total_read += 2 * sa
            tail = ""
        else:
            nwin = N_WIN_REC if r.lower().endswith(".rec") else N_WIN_DEFAULT
            ha, ra, o1 = hash_windows(a, nwin)
            hb, rb, _ = hash_windows(b, nwin)
            ok = ha == hb
            mode = "%d x 32 MiB" % nwin
            total_read += ra + rb
            tail = "  last window at %d" % o1

        if not ok:
            bad += 1
        dt = time.time() - t0
        print("%s %-60s %13d  %-11s %5.1f min  %s%s"
              % ("OK      " if ok else "MISMATCH", r, sa, mode, dt / 60.0, ha[:16], tail))
        if not ok:
            print("         src %s" % ha)
            print("         dst %s" % hb)
        sys.stdout.flush()

    print("")
    print("%d file(s), %.2f GiB read, %.1f min"
          % (len(rel), total_read / 1024.0 ** 3, (time.time() - t_all) / 60.0))
    if bad:
        print("VERDICT %s: %d PROBLEM(S) -- DO NOT DELETE THE SOURCE" % (args.session_id, bad))
    elif args.full:
        print("VERDICT %s: byte-for-byte identical -- safe to free the source" % args.session_id)
    else:
        print("VERDICT %s: sampled check passed. Re-run with --full before deleting."
              % args.session_id)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
