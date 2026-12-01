# -*- coding: utf-8 -*-
"""Prove the archive copy is complete before anything is deleted from the work disk.

Every file on the source must exist on Z at the same size AND the same content.

By default content means a FULL hash of both sides, because the thing this gate
protects is the only remaining copy of a recording that cannot be made again. A
full read of ~700 GiB over SMB takes hours; that is the correct price for an
irreversible delete, and both sides are read in parallel so the wall time is the
slower side rather than the sum.

--sampled is the old, faster behaviour: 1 MiB at 64 positions spread through the
file plus the first and last block. It will not catch a single flipped bit in the
middle of a 300 GiB file and does not claim to -- it catches truncation, a partial
copy, a wrong file and a stale version, which are the failures that actually
happen. Use it when the source is NOT about to be deleted.

Nothing is deleted here. This only prints a verdict and exits non-zero if the
archive is not provably complete.

Usage:
    python scripts/verify_archive_before_delete.py 20261130_084223 \
        --source F:\\Gil\\Popper --dest Z:\\Gil\\Popper
    python scripts/verify_archive_before_delete.py 20260916_110311 \
        --source F:\\Gil\\Shamir --dest Z:\\Gil\\Shamir_1 --sampled
"""
import argparse
import concurrent.futures
import hashlib
import os
import sys
import time

FULL_LIMIT = 200 * 1024 * 1024     # below this, --sampled still hashes in full
BLOCK = 1024 * 1024
NSAMPLE = 64


def full_hash(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sampled_hash(p, size):
    h = hashlib.sha256()
    positions = ([0]
                 + [int(i * (size - BLOCK) / (NSAMPLE - 1)) for i in range(1, NSAMPLE - 1)]
                 + [max(0, size - BLOCK)])
    with open(p, "rb") as f:
        for off in positions:
            f.seek(off)
            h.update(f.read(BLOCK))
    return h.hexdigest()


def compare(fp, zp, size, sampled):
    """Hash both sides at once: the network side dominates, so overlap them."""
    fn = (lambda p: sampled_hash(p, size)) if sampled else full_hash
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        a = ex.submit(fn, fp)
        b = ex.submit(fn, zp)
        return a.result(), b.result()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", help="session id, e.g. 20261130_084223")
    ap.add_argument("--source", required=True, help=r"work disk folder, e.g. F:\Gil\Popper")
    ap.add_argument("--dest", required=True, help=r"archive folder, e.g. Z:\Gil\Popper")
    ap.add_argument("--sampled", action="store_true",
                    help="sample large files instead of hashing them in full "
                         "(do NOT use when the source is about to be deleted)")
    a = ap.parse_args()

    src = os.path.join(a.source, a.session + ".rec")
    dst = os.path.join(a.dest, a.session + ".rec")
    if not os.path.isdir(src):
        raise SystemExit("no such folder: %s" % src)
    if not os.path.isdir(dst):
        raise SystemExit("NOT ARCHIVED -- no such folder on the archive side: %s" % dst)

    rel_files = []
    for root, _, files in os.walk(src):
        for fn in files:
            rel_files.append(os.path.relpath(os.path.join(root, fn), src))
    rel_files.sort()

    mode = "sampled for files over %d MiB" % (FULL_LIMIT // (1024 * 1024)) if a.sampled \
        else "FULL hash of every byte, both sides"
    print("%s" % a.session)
    print("  source : %s" % src)
    print("  archive: %s" % dst)
    print("  %d file(s) on the source; %s" % (len(rel_files), mode))
    print("")

    bad, checked_full, checked_sampled, total = [], 0, 0, 0
    t0 = time.time()
    for rel in rel_files:
        fp, zp = os.path.join(src, rel), os.path.join(dst, rel)
        if not os.path.isfile(zp):
            bad.append((rel, "MISSING ON Z"))
            continue
        fs, zs = os.path.getsize(fp), os.path.getsize(zp)
        if fs != zs:
            bad.append((rel, "SIZE %d vs %d" % (fs, zs)))
            continue
        sampled = a.sampled and fs > FULL_LIMIT
        big = fs > FULL_LIMIT
        if big:
            print("  %-52s %8.1f GiB  %s ..."
                  % (rel, fs / 1073741824.0, "sampled" if sampled else "full"))
            sys.stdout.flush()
        t1 = time.time()
        try:
            h1, h2 = compare(fp, zp, fs, sampled)
        except Exception as e:                      # noqa: BLE001 -- report, don't crash
            bad.append((rel, "READ ERROR %s" % e))
            continue
        if sampled:
            checked_sampled += 1
        else:
            checked_full += 1
        total += fs
        if h1 != h2:
            bad.append((rel, "CONTENT DIFFERS"))
            print("      *** CONTENT DIFFERS ***")
        elif big:
            dt = max(time.time() - t1, 1e-9)
            print("      match  %s  (%.0f MB/s)" % (h1[:16].upper(), fs / dt / 1e6))
        sys.stdout.flush()

    mins = (time.time() - t0) / 60.0
    print("")
    print("  hashed in full : %d file(s)" % checked_full)
    print("  sampled        : %d file(s)" % checked_sampled)
    print("  bytes compared : %.1f GiB in %.0f min" % (total / 1073741824.0, mins))
    print("")
    if bad:
        print("*** %d PROBLEM(S) -- DO NOT DELETE ***" % len(bad))
        for rel, why in bad[:40]:
            print("   %-60s %s" % (rel, why))
        return 1
    print("VERIFIED: every file on the source is on Z at the same size and the same "
          "content%s." % ("" if not a.sampled else " (large files sampled)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
