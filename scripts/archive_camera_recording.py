"""Put one camera session on Z as a single video, and leave nothing behind.

The recorder writes to a FAT32 drive, so anything over 4 GB lands as
`<name>.mp4.part1`, `.part2`, ... . Z's copy is meant to be the one whole file:
one session, one video, no parts kept anywhere.

What this does, in order:

  1. finds the session's parts (or its already-whole video) on the camera drive
  2. streams them straight onto Z in order, hashing as it writes -- there is no
     local staging copy, because a second 4 GB file is exactly what we don't want
  3. reads the file back off Z and checks that hash
  4. copies the sidecars (_frames.csv, _launch.log, ...) and hashes those too
  5. ONLY if every hash matched, deletes the parts from the camera drive

Nothing is ever deleted from Z, and nothing outside this session's own files is
touched. If any check fails the script stops before step 5, so the parts survive
whatever went wrong.

Usage:
    python scripts/archive_camera_recording.py 20261125_092028
    python scripts/archive_camera_recording.py 20261125_092028 --keep-parts
    python scripts/archive_camera_recording.py 20261125_092028 --dry-run
"""
import argparse
import hashlib
import os
import re
import sys

CAMERA_ROOT = "I:\\"   # the trailing separator matters: "I:" alone is drive-RELATIVE
Z_ROOT = r"Z:\Gil"
CHUNK = 8 * 1024 * 1024

# The sidecars the recorder writes next to the video. A session may not have all
# of them -- the launch log only exists for sessions started with --session.
SIDECAR_SUFFIXES = ("_frames.csv", "_launch.log", "_frames.csv.gz")


def human(n):
    return "%s bytes" % format(n, ",")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest().upper()


def find_session_files(root, sid):
    """Every file belonging to `sid`, whether it sits in its own folder or flat.

    The recorder has used both layouts: 20261124 wrote flat into I:\\Popper\\ with
    the session id as a filename prefix, 20261125 wrote into I:\\Popper\\<sid>\\.
    Returns (directory, [names]) for whichever one holds the files.
    """
    candidates = [os.path.join(root, sid), root]
    for d in candidates:
        if not os.path.isdir(d):
            continue
        names = [n for n in sorted(os.listdir(d))
                 if n.startswith(sid) and os.path.isfile(os.path.join(d, n))]
        if names:
            return d, names
    raise SystemExit("no files for %s under %s" % (sid, root))


def split_video_and_sidecars(names, sid):
    """(ordered parts, whole video or None, sidecars) out of one session's files.

    A part's number orders it -- NOT its name, because part10 sorts before part2
    as a string and that would silently produce a corrupt video.
    """
    parts, whole, sidecars = [], None, []
    for n in names:
        m = re.search(r"\.mp4\.part(\d+)$", n, re.I)
        if m:
            parts.append((int(m.group(1)), n))
        elif n.lower().endswith(".mp4"):
            if whole is not None:
                raise SystemExit("two whole videos for %s: %s and %s" % (sid, whole, n))
            whole = n
        elif any(n.lower().endswith(s) for s in SIDECAR_SUFFIXES):
            sidecars.append(n)
    parts.sort()
    expected = list(range(1, len(parts) + 1))
    if [p[0] for p in parts] != expected:
        raise SystemExit("parts for %s are not 1..%d: found %s"
                         % (sid, len(parts), [p[0] for p in parts]))
    return [p[1] for p in parts], whole, sidecars


def hash_sources(sources):
    """The hash the concatenation WOULD have, without writing it anywhere.

    Used when Z already holds a file of the right size, so a re-run after a crash
    costs one read of each side instead of rewriting gigabytes.
    """
    h = hashlib.sha256()
    for src in sources:
        with open(src, "rb") as fh:
            while True:
                chunk = fh.read(CHUNK)
                if not chunk:
                    break
                h.update(chunk)
    return h.hexdigest().upper()


def join_onto(sources, dest):
    """Write `sources` end to end into `dest`, returning (hash, bytes written)."""
    h = hashlib.sha256()
    total = 0
    with open(dest, "wb") as out:
        for src in sources:
            with open(src, "rb") as fh:
                while True:
                    b = fh.read(CHUNK)
                    if not b:
                        break
                    out.write(b)
                    h.update(b)
                    total += len(b)
        out.flush()
        os.fsync(out.fileno())
    return h.hexdigest().upper(), total


def video_name(parts, whole, sid):
    """What the joined file is called on Z.

    Both `<sid>.mp4` and `<sid>.rec.mp4` are correct -- which one the recorder
    produced depends on how it was launched -- so keep whichever name the parts
    already carry rather than renaming the session's video.
    """
    if whole:
        return whole
    return re.sub(r"\.part\d+$", "", parts[0], flags=re.I)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", help="session id, e.g. 20261125_092028")
    ap.add_argument("--rat", help="rat name; defaults to the camera folder holding it")
    ap.add_argument("--camera-root", default=CAMERA_ROOT)
    ap.add_argument("--z-root", default=Z_ROOT)
    ap.add_argument("--keep-parts", action="store_true",
                    help="archive and verify, but leave the parts on the camera drive")
    ap.add_argument("--dry-run", action="store_true", help="say what would happen")
    a = ap.parse_args()
    sid = a.session

    # Which rat: the one whose camera folder actually holds this session.
    rats = [a.rat] if a.rat else [d for d in sorted(os.listdir(a.camera_root))
                                  if os.path.isdir(os.path.join(a.camera_root, d))]
    src_dir = names = rat = None
    for r in rats:
        try:
            src_dir, names = find_session_files(os.path.join(a.camera_root, r), sid)
            rat = r
            break
        except SystemExit:
            continue
    if rat is None:
        raise SystemExit("no camera files for %s under %s" % (sid, a.camera_root))

    parts, whole, sidecars = split_video_and_sidecars(names, sid)
    dest_dir = os.path.join(a.z_root, rat, "camera_recording", sid)

    print("%s  (%s)" % (sid, rat))
    print("  camera drive : %s" % src_dir)
    print("  archive      : %s" % dest_dir)
    if parts:
        for p in parts:
            print("    part  %16s  %s" % (human(os.path.getsize(os.path.join(src_dir, p))), p))
    elif whole:
        print("    whole %16s  %s" % (human(os.path.getsize(os.path.join(src_dir, whole))), whole))
    for s in sidecars:
        print("    side  %16s  %s" % (human(os.path.getsize(os.path.join(src_dir, s))), s))

    # Already archived and already cleaned up: the camera drive keeps the sidecars
    # but no video. That is the finished state, not an error.
    if not parts and whole is None:
        onz = [n for n in sorted(os.listdir(dest_dir))
               if n.lower().endswith(".mp4")] if os.path.isdir(dest_dir) else []
        if onz:
            print("  no video left on the camera drive, and Z holds %s (%s)"
                  % (onz[0], human(os.path.getsize(os.path.join(dest_dir, onz[0])))))
            print("  already archived -- nothing to do")
            return
        raise SystemExit("no video for %s on the camera drive AND none on Z" % sid)

    vname = video_name(parts, whole, sid)
    dest_video = os.path.join(dest_dir, vname)
    sources = [os.path.join(src_dir, p) for p in parts] or [os.path.join(src_dir, whole)]
    src_total = sum(os.path.getsize(s) for s in sources)

    if a.dry_run:
        print("  dry run: would write %s to %s" % (human(src_total), dest_video))
        return

    os.makedirs(dest_dir, exist_ok=True)

    # The video. If Z already holds it at the right size and hash, don't rewrite it
    # -- a re-run after a crash should be cheap, and Z is never overwritten blindly.
    if os.path.isfile(dest_video) and os.path.getsize(dest_video) == src_total:
        print("  video already on Z at the right size; hashing both to confirm")
        want = hash_sources(sources)
        got = sha256_file(dest_video)
    else:
        if os.path.exists(dest_video):
            raise SystemExit("%s exists at a DIFFERENT size -- refusing to overwrite; "
                             "look at it first" % dest_video)
        print("  joining %d source(s) straight onto Z ..." % len(sources))
        want, written = join_onto(sources, dest_video)
        if written != src_total:
            raise SystemExit("wrote %s, sources are %s" % (human(written), human(src_total)))
        print("  reading it back off Z to verify ...")
        got = sha256_file(dest_video)

    print("  source hash  : %s" % want)
    print("  on Z         : %s" % got)
    if want != got:
        raise SystemExit("HASH MISMATCH -- the copy on Z is not the source; nothing deleted")
    print("  video verified: %s  %s" % (human(src_total), vname))

    # The sidecars, each hashed the same way.
    for s in sidecars:
        src, dst = os.path.join(src_dir, s), os.path.join(dest_dir, s)
        if not (os.path.isfile(dst) and os.path.getsize(dst) == os.path.getsize(src)):
            with open(src, "rb") as fh, open(dst, "wb") as out:
                while True:
                    b = fh.read(CHUNK)
                    if not b:
                        break
                    out.write(b)
                out.flush()
                os.fsync(out.fileno())
        if sha256_file(src) != sha256_file(dst):
            raise SystemExit("HASH MISMATCH on %s -- nothing deleted" % s)
        print("  sidecar verified: %s" % s)

    # Only now, with every byte accounted for on Z, do the parts go.
    if not parts:
        print("  nothing to clean up -- the camera drive held one whole file")
        return
    if a.keep_parts:
        print("  --keep-parts: leaving %d part(s) on the camera drive" % len(parts))
        return
    freed = 0
    for p in parts:
        path = os.path.join(src_dir, p)
        freed += os.path.getsize(path)
        os.remove(path)
        print("  deleted part: %s" % p)
    print("  freed %s on the camera drive; one session, one video" % human(freed))


if __name__ == "__main__":
    main()
