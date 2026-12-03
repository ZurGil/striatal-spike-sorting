"""Turn the camera's frame pulses into a Trodes timestamp for every video frame.

Why this exists: the FLIR's Line1 opto output drives one MCU digital input, holding it
high for the duration of each exposure. Trodes stamps every one of those edges on the
same 30 kHz clock that stamps the spikes, so the alignment between video and neural data
needs no clock model at all -- frame i of the video is pulse i of the train. That is
strictly better than the Bpod sync, which has to fit and interpolate because the Bpod
free-runs on its own clock and only reports at state transitions.

Two things it will not do silently:

  * It refuses to emit a table unless the pulse train is clean. A dropped pulse, or a
    train that starts before the recording does, would shift every later frame against
    the video and nothing downstream could detect it.
  * With --frames it checks the pulse count against the number of frames the camera
    actually wrote. That comparison is the only thing that catches a frame the writer
    dropped, because such a frame leaves no trace whatsoever on the neural side.

Like check_bpod_dio_in_rec.py this reads the raw packets, so it works on a recording that
is still open and needs no trodesexport pass. The packet layout is measured from the
recording's own XML header, and the 0x55 sentinel plus a timestamp incrementing by
exactly 1 are both verified before any DIO byte is believed -- a wrong offset would
otherwise produce a confident, wrong answer.

The emitted time is the Trodes timestamp carried in the packet, not the packet index, so
it is directly comparable with spike times.

Usage:
    python camera_frame_times.py <session-id or .rec path>
                                 [--line 8]            which Din carries the pulses
                                 [--frames N]          frames the camera wrote
                                 [--frames-csv <path>] record.py's per-grab CSV, or the
                                                       directory holding them (then the
                                                       right one is found by fingerprint)
                                 [--polarity low|high] which phase is the exposure
                                 [--out <dir>]         default: the session's own folder
                                 [--raw]               ignore the exported DIO .dat and
                                                       read the raw packets
                                 [--block N]           which camera run to map, 1-based
                                 [--probes N]          sparse gap probe points, default
                                                       30000
                                 [--no-figure]

The exported <session>.DIO/<session>.dio_Controller_Din<n>.dat is used when it exists,
because it is the same line already extracted by Trodes and reading it takes seconds
instead of a full pass over the recording. The raw-packet reader is the fallback, and
--raw forces it; both produce the same bit plane and therefore the same answer.

GAPS. A recording can stop acquiring and resume -- a hardware dropout, or the operator
stopping and restarting the recording -- and when it does, the packets stay contiguous
while the absolute sample counter jumps. Packet index is then no longer time, and a
pulse dated by its packet index comes out early by the whole gap, silently, for the
rest of the session. Everything here therefore works in absolute samples, and the gaps
are found first: exactly, on the way past, when reading raw packets; by a sparse probe
of the counter plus a binary search, when reading the export.

That also makes the pulse count disagree with the frame count, and correctly so: a
camera running through a recording gap fires pulses that nothing writes down. Those
frames are not lost. The gap is bracketed by real pulses on both sides of one unbroken
counter, so they are placed by dividing the bracket evenly, marked anchored=False, and
checked against ChunkFrameID -- which counts exposures the camera made and so is an
independent witness to how many belong in there.

The opposite case, a CAMERA that stops while the recording runs on, is a different
thing entirely and is detected separately: it leaves recorded time with no pulse in it,
and it starts a new video file. The discriminator between the two is how much RECORDED
time passed with no pulse arriving, never the length of the silence.
"""
import os
import re
import sys

import numpy as np

SENTINEL = 0x55
FS_FALLBACK = 30000.0

# Every rat, local scratch first then the archive, so the caller never has to know which
# rat a recording belongs to. Kept in step with check_bpod_dio_in_rec.py.
RAT_ROOTS = (r"F:\Gil\Shamir", r"F:\Gil\Popper", r"F:\Gil\Begin",
             r"Z:\Gil\Shamir_1", r"Z:\Gil\Popper", r"Z:\Gil\Begin_1")


def rec_path(arg):
    if arg.lower().endswith(".rec") and os.path.isfile(arg):
        return arg
    sid = os.path.basename(arg.rstrip("\\/")).replace(".rec", "")
    for root in RAT_ROOTS:
        p = os.path.join(root, sid + ".rec", sid + ".rec")
        if os.path.isfile(p):
            return p
    raise SystemExit("no .rec found for %r under any rat root" % arg)


def layout(path):
    """Header length and packet geometry, measured from the embedded XML.

    A Trodes packet is: 0x55 sentinel, then each configured device's bytes in
    packetOrderPreference order, then a uint32 timestamp, then nch int16 samples.
    """
    with open(path, "rb") as f:
        blob = f.read(400000)
    m = re.search(b"</Configuration>", blob)
    if not m:
        raise SystemExit("no </Configuration> in the first 400 kB -- not a Trodes .rec?")
    xml = blob[:m.end()].decode("latin-1")
    nch = int(re.search(r'numChannels="(\d+)"', xml).group(1))
    fs = float(re.search(r'samplingRate="(\d+)"', xml).group(1)) or FS_FALLBACK

    devs = []
    for d in re.finditer(r"<Device\b([^>]*)>", xml):
        a = d.group(1)
        order = re.search(r'packetOrderPreference="(-?\d+)"', a)
        name = re.search(r'name="([^"]*)"', a)
        nb = re.search(r'numBytes="(\d+)"', a)
        devs.append((int(order.group(1)) if order else 0,
                     name.group(1) if name else "?",
                     int(nb.group(1)) if nb else 0))
    devs.sort()
    off, dio = 1, None
    for _, name, nb in devs:
        if "DIO" in name:
            dio = off
        off += nb
    if dio is None:
        raise SystemExit("no DIO device in the packet -- nothing to read")
    ts_off = off
    packet = ts_off + 4 + 2 * nch

    # The header can be padded; slide forward until the sentinel grid locks in and the
    # timestamps increment by one. Both must hold or the offset is wrong.
    size = os.path.getsize(path)
    for pad in range(64):
        h = m.end() + pad
        n = min(2000, (size - h) // packet)
        if n < 100:
            continue
        with open(path, "rb") as f:
            f.seek(h)
            g = np.frombuffer(f.read(n * packet), dtype=np.uint8).reshape(n, packet)
        if not np.all(g[:, 0] == SENTINEL):
            continue
        ts = g[:, ts_off:ts_off + 4].copy().view(np.uint32).ravel()
        if np.all(np.diff(ts.astype(np.int64)) == 1):
            return dict(hdr=h, packet=packet, nch=nch, fs=fs, dio=dio, ts_off=ts_off)
    raise SystemExit("could not lock the packet grid: sentinel or timestamp check failed")


def rec_bounds(path, L):
    """First and last packet timestamp, and the packet count. Two seeks, no scan."""
    packet = L["packet"]
    npk = int((os.path.getsize(path) - L["hdr"]) // packet)
    if npk < 2:
        raise SystemExit("%s holds %d whole packets -- nothing to read" % (path, npk))
    with open(path, "rb", buffering=0) as f:
        f.seek(L["hdr"])
        a = np.frombuffer(f.read(packet), dtype=np.uint8)
        f.seek(L["hdr"] + (npk - 1) * packet)
        b = np.frombuffer(f.read(packet), dtype=np.uint8)
    if a[0] != SENTINEL or b[0] != SENTINEL:
        raise SystemExit("first or last packet fails the 0x55 sentinel -- refusing to read")
    o = L["ts_off"]
    t_first = int(np.ascontiguousarray(a[o:o + 4]).view(np.uint32)[0])
    t_last = int(np.ascontiguousarray(b[o:o + 4]).view(np.uint32)[0])
    return t_first, t_last, npk


def _ts_at(f, L, p):
    o = L["ts_off"]
    f.seek(L["hdr"] + p * L["packet"] + o)
    return int(np.frombuffer(f.read(4), dtype="<u4")[0])


def find_gaps_sparse(path, L, npk, n_probes=30000):
    """Every acquisition gap in the recording, for ~0.1 GB of IO instead of a full pass.

    probe1.dat rows stay contiguous when acquisition stops, but the absolute sample
    counter in each packet keeps running, so d = (ts - ts0) - (idx - idx0) is a step
    function of packet index: flat everywhere, rising by exactly the size of each gap.
    Reading 4 bytes at n_probes points cannot MISS a gap -- it can only mislocate one
    to within a probe interval, and a binary search inside that interval then pins the
    jump to the exact packet, which is what the silence classifier needs.

    A stop/start of the RECORDING looks identical to a hardware dropout here, and that
    is correct: from the camera's point of view they are the same event -- a stretch of
    real time during which pulses were fired and nothing wrote them down.
    """
    idx = np.unique(np.linspace(0, npk - 1, int(n_probes)).astype(np.int64))
    ts = np.empty(idx.size, dtype=np.int64)
    with open(path, "rb", buffering=0) as f:
        for k, p in enumerate(idx):
            ts[k] = _ts_at(f, L, int(p))
        d = (ts - ts[0]) - (idx - idx[0])
        steps = np.flatnonzero(np.diff(d) != 0)
        gaps = []
        for k in steps:
            lo, hi = int(idx[k]), int(idx[k + 1])
            d_lo = _ts_at(f, L, lo) - lo
            # smallest packet in (lo, hi] whose offset exceeds the one at lo
            a, b = lo, hi
            while b - a > 1:
                mid = (a + b) // 2
                if _ts_at(f, L, mid) - mid > d_lo:
                    b = mid
                else:
                    a = mid
            t_before, t_after = _ts_at(f, L, a), _ts_at(f, L, b)
            size = t_after - t_before - 1
            gaps.append(dict(before=int(t_before), after=int(t_after),
                             samples=int(size), packet=int(a),
                             exact=bool(b - a == 1)))
            found = int(d[k + 1] - d[k])
            if size != found:
                # More than one jump sat inside this probe interval. Say so rather
                # than report a single clean gap that is not the whole truth.
                gaps[-1]["residual"] = int(found - size)
    return gaps


def read_line(path, L, bit, chunk_packets=1 << 17):
    """The bit plane for one Din line, plus the Trodes timestamp of the first packet.

    Read in bounded sequential chunks rather than striding a memmap over the file.
    The memmap version pulled one byte out of every 856 across the whole recording,
    which faults in every page of it; Windows keeps mapped file pages in the process
    working set, so on Popper 20261125_092028 (363 GB) it reached a 46.6 GB working
    set with 3.0 GB of 64 GB left, was still almost entirely page-faulting after 25
    minutes (33 s of CPU), and could only have finished by holding all 363 GB
    resident. Reading forward in chunks keeps resident memory at the chunk size and
    the pages are free to be dropped behind us, so the cost is the disk read and
    nothing else. Sessions were ~100 GB when this was written and the strided read
    was never the plan for a four-hour recording.

    The sentinel is now checked on *every* packet on the way past, which is both
    stronger than the 200k-sample check it replaces and free, since each byte is
    already in cache when we touch the DIO byte beside it. A failure names the
    packet it happened at instead of saying "somewhere in the file".
    """
    packet = L["packet"]
    npk = int((os.path.getsize(path) - L["hdr"]) // packet)
    out = np.empty(npk, dtype=np.int8)
    o = L["ts_off"]
    t0, done, gaps, prev_ts = None, 0, [], None
    with open(path, "rb", buffering=0) as f:
        f.seek(L["hdr"])
        while done < npk:
            n = min(chunk_packets, npk - done)
            buf = f.read(n * packet)
            n = len(buf) // packet
            if n == 0:
                # The file was shorter than its size implied -- a recording still being
                # written can do this. Stop at what was actually read; the caller's
                # lead-in/tail checks then run against the real end of the data.
                break
            g = np.frombuffer(buf, dtype=np.uint8, count=n * packet).reshape(n, packet)
            bad = np.flatnonzero(g[:, 0] != SENTINEL)
            if bad.size:
                raise SystemExit("the 0x55 sentinel fails at packet %d -- refusing to read"
                                 % (done + int(bad[0])))
            ts = np.ascontiguousarray(g[:, o:o + 4]).view(np.uint32).ravel().astype(np.int64)
            if t0 is None:
                t0 = int(ts[0])
            # Every acquisition gap, exactly, while the bytes are already in cache. A
            # dropout and a stop/start of the recording both show here as the counter
            # advancing by more than one between consecutive packets.
            if prev_ts is not None and ts[0] - prev_ts != 1:
                gaps.append(dict(packet=done - 1, before=prev_ts, after=int(ts[0]),
                                 samples=int(ts[0] - prev_ts) - 1, exact=True))
            d = np.diff(ts)
            for k in np.flatnonzero(d != 1):
                gaps.append(dict(packet=done + int(k), before=int(ts[k]),
                                 after=int(ts[k + 1]), samples=int(d[k]) - 1, exact=True))
            prev_ts = int(ts[-1])
            out[done:done + n] = (g[:, L["dio"]] >> bit) & 1
            done += n
    if not done:
        raise SystemExit("no whole packets could be read from %s" % path)
    return out[:done], t0, done, gaps


def samples_from_packets(p, t0, gaps):
    """Absolute Trodes sample for packet indices. The identity everything rests on.

    Packet index is NOT time once the recording has a gap in it: the counter keeps
    running while nothing is written, so packet p sits at t0 + p + (everything the
    counter advanced through gaps before p). Dating a pulse by its packet index puts
    every pulse after a gap early by the whole gap, silently, which is the one failure
    this module exists to make impossible.
    """
    p = np.asarray(p, dtype=np.int64)
    if not gaps:
        return t0 + p
    gp = np.array([g["packet"] for g in gaps], dtype=np.int64)
    add = np.cumsum([g["samples"] for g in gaps]).astype(np.int64)
    k = np.searchsorted(gp, p, side="left")
    return t0 + p + np.where(k > 0, add[np.clip(k - 1, 0, None)], 0)


def packets_from_samples(t, t0, gaps):
    """The inverse: which packet carried a given absolute sample."""
    t = np.asarray(t, dtype=np.int64)
    if not gaps:
        return t - t0
    gb = np.array([g["before"] for g in gaps], dtype=np.int64)
    add = np.cumsum([g["samples"] for g in gaps]).astype(np.int64)
    k = np.searchsorted(gb, t, side="right")
    return (t - t0) - np.where(k > 0, add[np.clip(k - 1, 0, None)], 0)


def exported_dio_dat(rec, line):
    """The exported .dat for one Din line, if trodesexport wrote one. Else None."""
    sess = os.path.dirname(rec)
    sid = os.path.basename(rec)[:-4]
    p = os.path.join(sess, sid + ".DIO", "%s.dio_Controller_Din%d.dat" % (sid, line))
    return p if os.path.isfile(p) else None


def read_line_from_export(rec, dat, L, bit, gaps):
    """The same bit plane, rebuilt from the exported DIO .dat instead of the raw packets.

    `trodesexport --dio` writes one file per Din line that is in the display
    configuration, holding the initial level and then every state change as
    <time uint32><state uint8>. That is a complete description of the line, produced by
    Trodes from the very packets read_line would re-read, so it is not a weaker source --
    it is the same information already extracted, at four thousandths of the bytes. On
    Popper 20261125_092028 the Din8 .dat is 8.4 MB against a 363 GB recording, and the
    count takes seconds rather than an hour of sequential disk.

    This is only possible when the workspace had the line added to the DIO display and
    was saved. Across the first forty archived sessions exactly one exported eight Din
    files; from 20261124 on, Popper exports all eight, so the camera line is normally
    here now. The raw-packet path stays the authority for a recording that is still open
    or a session where the workspace was never saved, which is why both exist.

    Rebuilding the full per-packet bit plane rather than returning edges is deliberate:
    every downstream check -- the partial-pulse trimming, the restart handling in
    last_run, the lead-in and tail measurement, the figure -- then runs on exactly the
    shape it was written and tested against, so the two sources cannot drift apart in
    what they conclude.
    """
    size = os.path.getsize(rec)
    npk = int((size - L["hdr"]) // L["packet"])
    with open(rec, "rb") as f:
        f.seek(L["hdr"])
        g = np.frombuffer(f.read(L["packet"]), dtype=np.uint8)
    if g[0] != SENTINEL:
        raise SystemExit("the first packet fails the 0x55 sentinel -- refusing to read")
    t0 = int(g[L["ts_off"]:L["ts_off"] + 4].copy().view(np.uint32)[0])

    raw = open(dat, "rb").read()
    i = raw.find(b"<End settings>")
    if i < 0:
        raise SystemExit("%s has no <End settings> marker" % dat)
    off = i + len(b"<End settings>")
    while off < len(raw) and raw[off] in (13, 10):
        off += 1
    body = raw[off:]
    n = len(body) // 5
    if n < 3:
        raise SystemExit("%s holds %d state change(s) -- nothing to count" % (dat, n))
    if len(body) % 5:
        raise SystemExit("%s has %d byte(s) left over after %d whole 5-byte records -- "
                         "refusing to read a truncated export"
                         % (dat, len(body) % 5, n))
    a = np.frombuffer(body[:n * 5], dtype=np.uint8).reshape(n, 5)
    t = np.ascontiguousarray(a[:, 0:4]).view(np.uint32).ravel().astype(np.int64)
    s = a[:, 4]

    # The export is a state *change* list, so these two must hold or the file is not what
    # it claims and the reconstruction below would be silently wrong.
    if not np.all(np.diff(t) > 0):
        raise SystemExit("%s has non-monotonic timestamps -- refusing to read" % dat)
    if not np.all(np.isin(s, (0, 1))):
        raise SystemExit("%s holds a state that is neither 0 nor 1" % dat)
    if not np.all(np.diff(s.astype(np.int16)) != 0):
        raise SystemExit("%s has two consecutive records at the same state, so it is not "
                         "a state-change list -- refusing to read" % dat)

    # The .dat's timestamps are absolute SAMPLES. Turning them into packet indices is
    # the step that has to know about the recording's gaps: without that correction a
    # state change after a gap lands (gap) samples too late in the plane, and the old
    # clip-to-npk form quietly crushed every change past the gap onto the final packet.
    idx = packets_from_samples(t, t0, gaps)
    if np.any(np.diff(idx) <= 0):
        raise SystemExit("state changes are not strictly increasing once mapped onto "
                         "packets -- the gap list and the export disagree, refusing to "
                         "guess")
    idx = np.clip(idx, 0, npk)
    if idx[0] > 0:
        # The first record is the level the line was already at, so before it the line
        # held that same level.
        idx = np.insert(idx, 0, 0)
        s = np.insert(s, 0, s[0])
    counts = np.diff(np.append(idx, npk))
    if np.any(counts < 0):
        raise SystemExit("a state change maps past the end of the recording -- refusing "
                         "to rebuild")
    b = np.repeat(s, counts).astype(np.int8)
    if b.size != npk:
        raise SystemExit("rebuilt %d samples for a %d packet recording" % (b.size, npk))
    return b, t0, npk


def resolve_csv(arg, npulse):
    """Find record.py's CSV for this recording, by fingerprint rather than by name.

    The session name is typed by hand on the camera PC's command line (record.py's
    --session), so the video and the recording can end up named inconsistently. That is
    a bookkeeping problem, not a data problem: the ChunkFrameID span is a fingerprint.
    An hour at 60 Hz is ~216,000 exposures, and two different sessions agree on that
    count only if they were started and stopped on the very same frame, so a span equal
    to the pulse count identifies the CSV belonging to this recording whatever it is
    called. Prefer passing the directory and letting this pick the file: a name can be
    mistyped, a count of a quarter of a million cannot be mistyped into agreement.
    """
    import glob as _glob
    if os.path.isfile(arg):
        return arg
    cands = sorted(_glob.glob(os.path.join(arg, "*_frames.csv")) if os.path.isdir(arg)
                   else _glob.glob(arg))
    if not cands:
        raise SystemExit("no *_frames.csv found at %s" % arg)
    if len(cands) == 1:
        return cands[0]

    import pandas as pd
    hits, table = [], []
    for c in cands:
        try:
            fid = pd.to_numeric(pd.read_csv(c, usecols=["frame_id"])["frame_id"],
                                errors="coerce")
            span = (int(fid.max()) - int(fid.min()) + 1) if fid.notna().any() else 0
        except Exception as e:
            table.append((c, "unreadable (%s)" % e))
            continue
        table.append((c, "span %d" % span))
        # npulse - 1 is as good a match as npulse: the exposure under way when the
        # camera is stopped makes a pulse that never becomes a frame (see last_run)
        if span in (npulse, npulse - 1):
            hits.append(c)

    print("\nidentifying the camera CSV by fingerprint: %d candidates, %d pulses on the wire"
          % (len(cands), npulse))
    for c, s in table:
        print("  %-46s %s%s" % (os.path.basename(c), s,
                                "   <== MATCH" if c in hits else ""))
    if len(hits) == 1:
        print("  exactly one span equals the pulse count, so this CSV is this "
              "recording's regardless of what it is named")
        return hits[0]
    if not hits:
        raise SystemExit(
            "no CSV has a ChunkFrameID span equal to the %d pulses in this recording. "
            "Either the video for this session is not in %s, or frames were exposed "
            "outside the recording window -- check the start/stop order before "
            "trusting any pairing." % (npulse, arg))
    raise SystemExit("%d CSVs match the pulse count, so the fingerprint cannot single "
                     "one out -- pass the file path explicitly" % len(hits))


def csv_span(arg, estimate):
    """How many exposures the camera says it made, read before the event list is built.

    The count is needed EARLY, because with a recording gap the number of frames to
    place inside it is exactly what ChunkFrameID knows and division only guesses. Only
    the span is taken here; the full join still happens later and still re-checks it.
    """
    import pandas as pd
    path = resolve_csv(arg, estimate)
    cam = pd.read_csv(path)
    if "frame_id" not in cam.columns:
        return None
    fid = pd.to_numeric(cam["frame_id"], errors="coerce")
    if fid.notna().sum() == 0:
        return None
    return int(fid.max()) - int(fid.min()) + 1


def join_frames(pulses, csv_path, npulse):
    """Attach a Trodes timestamp to every row of record.py's per-grab CSV.

    The CSV has one row per grab ATTEMPT: grab_index, status, frame_id, timestamp_ticks.
    ChunkFrameID is assigned by the camera at exposure, so it indexes the same events the
    pulses do; grab_index only indexes what the host was handed, and a frame lost in
    transport consumes no grab_index while still producing a pulse. So the key is
    frame_id, and grab_index is kept only to break the one tie frame_id cannot.

    The whole verification is one comparison:

        npulse == f_last - f_first + 1

    If it holds, no exposure happened outside the observed span, so pulse i is the frame
    with ChunkFrameID f_first + i - 1 and the mapping is exact however many frames were
    dropped and wherever they fell.
    """
    import pandas as pd
    cam = pd.read_csv(csv_path)
    need = {"grab_index", "status", "frame_id"}
    missing = need - set(cam.columns)
    if missing:
        return pulses, ["%s lacks column(s) %s" % (csv_path, ", ".join(sorted(missing)))]

    fid = pd.to_numeric(cam["frame_id"], errors="coerce")
    if fid.notna().sum() == 0:
        return pulses, ["%s has no usable frame_id values" % csv_path]
    f_first, f_last = int(fid.min()), int(fid.max())
    span = f_last - f_first + 1
    written = int((cam["status"] == "written").sum())
    incomplete = int((cam["status"] != "written").sum())
    print("\ncamera CSV %s" % os.path.basename(csv_path))
    print("  %d grabs logged: %d written, %d incomplete" % (len(cam), written, incomplete))
    print("  ChunkFrameID %d .. %d  -> span %d exposures" % (f_first, f_last, span))
    print("  exposure events accounted on the neural side: %d" % npulse)

    trailing = npulse - span
    if trailing == 1:
        print("  one pulse more than exposures logged -- the stop cut off the exposure "
              "already under way, so the last pulse has no frame. Mapping is unaffected.")
    if trailing not in (0, 1):
        d = npulse - span
        hint = ""
        if incomplete and fid.isna().any():
            lost = cam.loc[fid.isna(), "grab_index"].tolist()
            hint = (" grab_index %s logged no frame_id, so %s"
                    % (lost[:5],
                       "they account for the difference and precede f_first"
                       if len(lost) == abs(d) else
                       "they only partly account for it"))
        return pulses, [
            "%d exposure events but ChunkFrameID spans %d (difference %+d; 0 or +1 is "
            "correct) -- the camera exposed frames the neural side cannot account for, "
            "so the offset between event 1 and the first logged frame is not "
            "determined.%s" % (npulse, span, d, hint)]

    # Exact: event i is ChunkFrameID f_first + i - 1. This is the check that makes an
    # interpolated gap frame trustworthy -- ChunkFrameID counts exposures the camera
    # made, so if the span matches the event count, the number this module invented for
    # the gap is the number the camera independently says was there.
    pulses = pulses.copy()
    pulses["frame_id"] = f_first + pulses["event_index"].to_numpy() - 1
    out = cam.merge(pulses, on="frame_id", how="left")
    unmatched = int(out["trodes_sample_exposure_start"].isna().sum())
    if unmatched:
        return pulses, ["%d logged grabs got no pulse -- frame_id outside the train"
                        % unmatched]
    print("  every logged grab matched a pulse; mapping is exact")
    return out, []


def classify_silences(rise, gaps, t0, fs):
    """Every long quiet stretch in the pulse train, and WHY the train went quiet.

    There are two reasons a camera line stops pulsing, and they call for opposite
    handling, so guessing is not an option:

      recording gap  The camera kept exposing; Trodes was not writing. The pulses were
                     fired and nothing recorded them. The frames exist, they are
                     bracketed by real pulses on both sides of one unbroken sample
                     counter, and they can be dated by interpolation and checked
                     against ChunkFrameID.

      camera gap     The camera really stopped. There is recorded time with no pulse in
                     it, so a separate video file begins after the silence and pulse i
                     of the whole line is not frame i of either video.

    The discriminator is not the silence's length and not whether a counter jump lies
    inside it -- on 2026-12-02 a 244 s dropout sat inside a 2,087 s camera stop, and on
    2026-12-03 a 52.47 s restart filled its silence entirely. What separates them is how
    much RECORDED time passed with no pulse arriving:

        uncovered = silence - (acquisition gaps inside the silence)

    Below a couple of frame periods the camera never missed a beat and the silence is
    the recording's fault. Above it, the line was genuinely idle while Trodes was
    listening, which only the camera can cause.
    """
    out = []
    if rise.size < 3:
        return out
    s = samples_from_packets(rise, t0, gaps)
    per = np.diff(s)
    med = float(np.median(per))
    gp = np.array([g["packet"] for g in gaps], dtype=np.int64) if gaps else np.empty(0, np.int64)
    gs = np.array([g["samples"] for g in gaps], dtype=np.int64) if gaps else np.empty(0, np.int64)
    for i in np.flatnonzero(per > 5 * med):
        a_pk, b_pk = int(rise[i]), int(rise[i + 1])
        inside = int(gs[(gp >= a_pk) & (gp < b_pk)].sum()) if gaps else 0
        span = int(per[i])
        uncovered = span - inside
        exact = span / med
        nframes = int(round(exact)) - 1
        out.append(dict(
            index=int(i), pk_a=a_pk, pk_b=b_pk,
            s_a=int(s[i]), s_b=int(s[i + 1]), span=span, dropout=inside,
            uncovered=uncovered, kind="recording" if uncovered < 2 * med else "camera",
            frames=nframes, residual=float(exact - round(exact)),
            t_a=float((s[i] - t0) / fs), t_b=float((s[i + 1] - t0) / fs)))
    return out


def last_run(rise, fall, fs, silences, gaps, t0, block=None):
    """Keep one camera run out of the line, and say what the others were.

    A camera run that is started, stopped and started again leaves TWO trains in one
    recording, separated by however long the operator took to restart. That happened on
    20261124_125219: a 117-pulse block at 47.3 s (a ~2 s start killed by a launcher bug),
    15.33 s of silence, then the real 1,000,052-pulse run from 64.5 s. Counting the whole
    line gives 1,000,169, which is wrong by exactly the length of the aborted run, and the
    gap between the two reads as catastrophic pulse loss -- so without this the session is
    refused outright even though its real train is perfect.

    Only the LAST block can be the session's video, because the writer that produced the
    surviving .mp4 was the last one started.

    A silence caused by the RECORDING is explicitly not a split: the camera ran
    straight through it, so the pulses either side belong to one video and cutting
    there would throw away everything before the gap. Only a camera gap starts a new
    run. That distinction is what `classify_silences` is for.

    Returns (rise, fall, prev_edge, dropped, pick), where prev_edge is the last edge
    before the kept run (0 if none) so the caller measures the quiet lead-in against the
    silence that actually precedes the train, not against the start of the recording.
    """
    if rise.size < 3:
        return rise, fall, 0, [], 0
    cuts = [s["index"] for s in silences if s["kind"] == "camera"]
    if not cuts:
        return rise, fall, 0, [], 0

    bounds = np.concatenate(([0], np.array(cuts, dtype=np.int64) + 1, [rise.size]))
    nblocks = bounds.size - 1
    pick = nblocks - 1 if block is None else int(block) - 1
    if not 0 <= pick < nblocks:
        raise SystemExit("--block %s but this line holds %d camera run(s)"
                         % (block, nblocks))

    print("\n%d separate camera runs on this line -- the camera was started more than "
          "once." % nblocks)
    runs = []
    for k in range(nblocks):
        a, b = int(bounds[k]), int(bounds[k + 1])
        blk = rise[a:b]
        s_a = float(samples_from_packets(blk[0], t0, gaps) - t0) / fs
        s_b = float(samples_from_packets(blk[-1], t0, gaps) - t0) / fs
        runs.append((b - a, s_a, s_b))
        print("  run %d: %d pulses, %.3f..%.3f s into the recording%s"
              % (k + 1, b - a, s_a, s_b, "   <-- keeping" if k == pick else ""))
    if pick == nblocks - 1:
        print("  the LAST run is kept by default: the writer that produced the surviving "
              ".mp4 was the last one started. Use --block N for an earlier one, which is "
              "what a session with more than one saved video needs.")

    lo, hi = int(bounds[pick]), int(bounds[pick + 1])
    first, last = rise[lo], rise[hi - 1]
    prev_edge = int(max(rise[lo - 1] if lo else 0,
                        fall[fall < first].max() if np.any(fall < first) else 0))
    keep_r = (rise >= first) & (rise <= last)
    keep_f = (fall >= first) & (fall <= last + (last - rise[hi - 2] if hi - 2 >= lo else 0))
    dropped = [r for k, r in enumerate(runs) if k != pick]
    return rise[keep_r], fall[keep_f], prev_edge, dropped, pick


def main():
    args = sys.argv[1:]
    if not args:
        raise SystemExit(__doc__)

    def opt(flag, default=None, cast=str):
        return cast(args[args.index(flag) + 1]) if flag in args else default

    path = rec_path(args[0])
    line = opt("--line", 8, int)
    nframes = opt("--frames", None, int)
    frames_csv = opt("--frames-csv", None, str)
    polarity = opt("--polarity", "high", str)
    block = opt("--block", None, int)
    probes = opt("--probes", 30000, int)
    outdir = opt("--out", os.path.dirname(path), str)
    figure = "--no-figure" not in args
    bit = line - 1

    L = layout(path)
    fs = L["fs"]
    print(path)
    print("  packet %d B, DIO byte %d, timestamp byte %d, %d channels at %g Hz"
          % (L["packet"], L["dio"], L["ts_off"], L["nch"], fs))

    # Prefer the exported .dat for this line when Trodes wrote one: it is the same
    # information, already extracted, and it turns an hour of sequential disk into
    # seconds. --raw forces the packet reader, which is what to use if the export is
    # ever in doubt.
    dat = None if "--raw" in args else exported_dio_dat(path, line)
    if dat:
        t_first, t_last, npk_hdr = rec_bounds(path, L)
        gaps = find_gaps_sparse(path, L, npk_hdr, probes)
        b, t0, npk = read_line_from_export(path, dat, L, bit, gaps)
        print("  %d whole packets = %.1f s, first Trodes timestamp %d" % (npk, npk / fs, t0))
        print("  Din%d read from the export, %s (%.1f MB), bit plane rebuilt from its "
              "state changes" % (line, os.path.basename(dat),
                                 os.path.getsize(dat) / 1e6))
        print("  acquisition gaps found by a %d-point sparse probe of the .rec, each "
              "refined to the exact packet" % probes)
    else:
        b, t0, npk, gaps = read_line(path, L, bit)
        t_first, t_last = t0, t0 + npk - 1 + sum(g["samples"] for g in gaps)
        print("  %d whole packets = %.1f s, first Trodes timestamp %d" % (npk, npk / fs, t0))
        print("  Din%d read from the raw packets; sentinel 0x55 verified on every one"
              % line)

    # The recording's own two clocks. They differ by exactly what was not written.
    missing = sum(g["samples"] for g in gaps)
    print("\nrecording  %.3f s of samples kept, %.3f s of wall time on the counter"
          % (npk / fs, (t_last - t_first + 1) / fs))
    if gaps:
        print("%d acquisition gap(s), %.3f s in total -- the counter ran on through "
              "every one of them:" % (len(gaps), missing / fs))
        for g in gaps:
            print("  at wall %10.3f s   %12.4f s   packet %d%s"
                  % ((g["before"] - t_first) / fs, g["samples"] / fs, g["packet"],
                     "" if g.get("exact", True) else "  (bracketed, not exact)"))
            if g.get("residual"):
                print("     WARNING: %d sample(s) of this interval are unaccounted -- "
                      "more than one jump sat inside a single probe step; re-run with a "
                      "larger --probes" % g["residual"])
    else:
        print("no acquisition gaps: packet index and sample offset agree everywhere")

    d = np.diff(b)
    rise = np.flatnonzero(d == 1) + 1
    fall = np.flatnonzero(d == -1) + 1
    print("\nDin%d: %d rising, %d falling, high %.4f of the time"
          % (line, rise.size, fall.size, b.mean()))
    if rise.size < 3:
        raise SystemExit("Din%d is not carrying a pulse train -- nothing to do" % line)

    silences = classify_silences(rise, gaps, t0, fs)
    if silences:
        print("\n%d long silence(s) on the line:" % len(silences))
        for s in silences:
            print("  %9.3f .. %9.3f s   quiet %8.3f s = %8.3f s not recorded + "
                  "%8.3f s recorded with no pulse"
                  % (s["t_a"], s["t_b"], s["span"] / fs, s["dropout"] / fs,
                     s["uncovered"] / fs))
            if s["kind"] == "recording":
                print("      -> RECORDING gap. The camera never stopped: %d frame(s) "
                      "were exposed in here and no pulse recorded them. Residual %+.2f "
                      "frames off a whole number." % (s["frames"], s["residual"]))
            else:
                print("      -> CAMERA gap. %.1f s passed with Trodes listening and "
                      "nothing arriving, so the camera itself was stopped. A new video "
                      "begins after it." % (s["uncovered"] / fs))

    rise, fall, prev_edge, dropped_runs, pick = last_run(rise, fall, fs, silences,
                                                         gaps, t0, block)
    rec_gaps = [s for s in silences if s["kind"] == "recording"
                and rise[0] <= s["pk_a"] and s["pk_b"] <= rise[-1]]

    # Exposure start is the edge that begins the active phase. Measured on this rig the
    # HIGH phase is the exposure: the camera reported ExposureTime = 10002 us while the
    # high phase ran 9.9585 ms and the low phase 6.7095 ms, so high matches to 43 us and
    # low is out by 3.3 ms. The 43 us is about what an optocoupler's turn-on/turn-off
    # asymmetry costs. So rising edge opens the exposure, falling edge closes it.
    # Do not infer this from the opto being open-collector -- that reasoning gives the
    # wrong answer here, which is why the exposure time is the thing to check it against.
    if polarity == "low":
        start, end = fall, rise
    elif polarity == "high":
        start, end = rise, fall
    else:
        raise SystemExit("--polarity must be low or high")

    # Pair each start with the next end, and drop a half pulse at either boundary.
    j = np.searchsorted(end, start)
    keep = j < end.size
    start, end = start[keep], end[j[keep]]
    print("  %d complete pulses after trimming partial ones at the edges" % start.size)

    # Absolute Trodes samples from here on. Packet indices were only ever a way of
    # finding the edges; using them as time is the bug this module guards against.
    ts_start = samples_from_packets(start, t0, gaps)
    ts_end = samples_from_packets(end, t0, gaps)

    # An exposure straddling a gap edge is only half observed, in one of two ways, and
    # neither is a fault in the camera:
    #
    #   fall swallowed    the exposure began before acquisition stopped and ended during
    #                     the gap, so the fall it gets paired with belongs to a LATER
    #                     exposure and the width comes out enormous. 2026-12-02 showed
    #                     this as a 244 s "exposure".
    #   resumed mid-frame acquisition came back while the sensor was already exposing,
    #                     so the first rise after the gap is the RESUME instant, not an
    #                     exposure start, and the width comes out short. 2026-12-03
    #                     showed this as a 4.97 ms exposure against a 9.96 ms norm.
    #
    # Both are repaired from the exposure width, which is the most stable quantity on
    # the line (std 16 us), and both are then flagged -- the time is an estimate and
    # nothing downstream should be told otherwise.
    w_all = (ts_end - ts_start).astype(np.int64)
    w_med = int(round(float(np.median(w_all))))
    est_start = np.zeros(ts_start.size, dtype=bool)
    est_end = np.zeros(ts_start.size, dtype=bool)
    for g in gaps:
        est_end |= (ts_start <= g["before"]) & (ts_end >= g["after"])
        est_start |= ts_start == g["after"]
    if est_end.any():
        ts_end = np.where(est_end, ts_start + w_med, ts_end)
    if est_start.any():
        ts_start = np.where(est_start, ts_end - w_med, ts_start)
    if est_start.any() or est_end.any():
        print("\n%d exposure(s) straddle a gap edge: %d lost their falling edge to the "
              "gap, %d began before acquisition resumed. Repaired from the median width "
              "(%.4f ms) and flagged as estimated."
              % (int(est_start.sum() + est_end.sum()), int(est_end.sum()),
                 int(est_start.sum()), w_med / fs * 1000.0))

    iv = np.diff(ts_start) / fs * 1000.0
    med = float(np.median(iv))
    med_samp = med / 1000.0 * fs
    width = (ts_end - ts_start) / fs * 1000.0

    # A long interval is only a fault if RECORDED time passed with no pulse in it.
    gp = np.array([g["packet"] for g in gaps], dtype=np.int64) if gaps else None
    gs = np.array([g["samples"] for g in gaps], dtype=np.int64) if gaps else None
    clean = np.ones(iv.size, dtype=bool)
    long_gaps = 0
    for k in np.flatnonzero(iv > 1.5 * med):
        inside = int(gs[(gp >= start[k]) & (gp < start[k + 1])].sum()) if gaps else 0
        clean[k] = False
        if (ts_start[k + 1] - ts_start[k]) - inside >= 2 * med_samp:
            long_gaps += 1
    if not clean.any():
        raise SystemExit("every interval on this line spans a gap -- nothing to measure")

    # The frame period, measured properly. The MEDIAN interval is quantised by the
    # 30 kHz clock -- here it is exactly 500 samples -- while the camera's real period
    # is 500.04. That 0.04 is invisible frame to frame and worth a quarter of a frame
    # over a 3,000-frame gap, which is the difference between counting the frames in a
    # gap correctly and refusing a session for a residual that is our own rounding. So
    # take it from the ends of the longest gap-free stretch, where the error divides by
    # the number of intervals in it.
    edges = np.flatnonzero(~clean)
    bounds = np.concatenate(([0], edges + 1, [ts_start.size]))
    spans = np.diff(bounds)
    j = int(np.argmax(spans))
    lo, hi = int(bounds[j]), int(bounds[j + 1]) - 1
    if hi - lo < 10:
        period_samp = med_samp
        print("\nno gap-free stretch longer than 10 frames -- falling back to the "
              "median interval for the frame period")
    else:
        period_samp = float(ts_start[hi] - ts_start[lo]) / (hi - lo)
    print("\nframe period     %.4f samples (%.6f ms, %.4f Hz) measured over the longest "
          "gap-free stretch, %d intervals" % (period_samp, period_samp / fs * 1000.0,
                                              fs / period_samp, hi - lo))
    # Statistics over the gap-free intervals only. Including an interval that spans a
    # 52 s gap puts the mean rate out by thousands of ppm and makes the jitter
    # meaningless -- the gap is a fact about the recording, not about the camera.
    ivc = iv[clean]
    print("frame interval   mean %.4f ms (%.4f Hz)   median %.4f   std %.4f (jitter)"
          % (ivc.mean(), 1000.0 / ivc.mean(), med, ivc.std()))
    print("                 min %.4f   max %.4f   over %d gap-free interval(s) of %d"
          % (ivc.min(), ivc.max(), ivc.size, iv.size))
    print("                 unexplained intervals > 1.5x median: %d" % long_gaps)
    print("exposure (%s phase)   mean %.4f ms   std %.4f   min %.4f   max %.4f"
          % (polarity, width.mean(), width.std(), width.min(), width.max()))
    ppm = (period_samp / med_samp - 1.0) * 1e6
    print("camera clock vs Trodes: %.4f Hz measured; %+.0f ppm against the modal interval"
          % (fs / period_samp, ppm))

    problems = []
    if long_gaps:
        problems.append("%d interval(s) longer than 1.5x the median that no acquisition "
                        "gap explains -- pulses are genuinely missing" % long_gaps)
    if rec_gaps:
        print("\n%d recording gap(s) inside the kept run -- placing the frames exposed "
              "in them:" % len(rec_gaps))

    # Was the camera already running when the recording opened? Do not try to answer that
    # from the line's level: the pull-up holds the input high when the opto is idle, and
    # high is also the exposure-active level, so an idle camera and an exposing one read
    # the same instantaneously. Only the absence of transitions distinguishes them, so
    # the test is whether there is a quiet lead-in before the train starts.
    all_edges = np.sort(np.concatenate([rise, fall]))
    # measured from the end of the previous run where there was one, so a restart is
    # judged on the silence that actually precedes the kept train. In samples, so a
    # gap between the recording's start and the first edge is not counted as quiet.
    s_edges = samples_from_packets(all_edges, t0, gaps)
    s_prev = int(samples_from_packets(np.array([prev_edge]), t0, gaps)[0]) if prev_edge else t_first
    lead_in = float(int(s_edges[0]) - s_prev) / fs
    tail = float(t_last - int(s_edges[-1])) / fs
    period = med / 1000.0
    print("\nquiet lead-in before the first edge : %.3f s (%.1f frame periods)"
          % (lead_in, lead_in / period))
    print("quiet tail after the last edge      : %.3f s (%.1f frame periods)"
          % (tail, tail / period))
    if lead_in < 2 * period:
        problems.append("the pulse train is already running at the first packet (lead-in "
                        "%.3f s) -- the camera was acquiring before the recording started, "
                        "so pulse 1 is not frame 1 and the count cannot be trusted without "
                        "ChunkFrameID" % lead_in)
    if tail < 2 * period:
        problems.append("the train runs to the last packet (tail %.3f s) -- the recording "
                        "stopped before the camera did, so the final frames may have no "
                        "pulse recorded" % tail)
    # One pulse more than frames is CORRECT, not a fault. record.py tests its stop flag
    # at the top of the grab loop, so when it exits the sensor -- which free-runs on its
    # own clock -- finishes the exposure already under way and that exposure is never
    # drained to the host. It makes a pulse and no frame, always at the END of the train.
    # Confirmed from record.py's own start/stop ordering, 2026-11-24: acquisition begins
    # only after the writer is armed, so no pulse can precede frame 1 either.
    # Build the event list: every recorded pulse, with the frames of each recording gap
    # placed into the bracket between the pulse before it and the pulse after. The
    # bracket is divided evenly rather than stepped at a nominal rate, so the placement
    # depends on nothing but the two real pulses either side -- and the bracket uses the
    # CORRECTED starts, so a resume that landed mid-exposure does not shift them.
    at = {}
    for s in rec_gaps:
        k = int(np.searchsorted(ts_start, s["s_a"]))
        if not (k < ts_start.size and int(ts_start[k]) == s["s_a"]):
            problems.append("a recording gap at %.3f s does not begin on a pulse -- "
                            "refusing to place its frames" % s["t_a"])
            continue
        if k + 1 >= ts_start.size:
            problems.append("a recording gap at %.3f s has no pulse after it in the "
                            "kept run" % s["t_a"])
            continue
        at[k] = s

    ks = sorted(at)
    div = [((int(ts_start[k + 1]) - int(ts_start[k])) / period_samp) - 1.0 for k in ks]
    for k, e in zip(ks, div):
        print("  gap at %.3f s: bracket %.4f s = %.3f frame periods -> %.3f frame(s) "
              "inside by division"
              % (at[k]["t_a"], (int(ts_start[k + 1]) - int(ts_start[k])) / fs,
                 e + 1.0, e))

    # How many frames really sat in each gap. Division by the measured period is an
    # estimate and it is not always decisive: on 20261203 the bracket came out 3148.48
    # periods, half a frame from either answer, because the sensor's phase did not
    # survive the 52 s window intact. ChunkFrameID settles it outright -- the camera
    # counts every exposure it makes, so the span it reports MINUS the pulses that were
    # recorded IS the number that fell in the gaps. Division is then only the check
    # that picks between the two readings the trailing cut-off exposure allows.
    span = csv_span(frames_csv, int(round(sum(div))) + start.size) if frames_csv else None
    if span is not None:
        tot = float(sum(div))
        cands = [span - start.size, span + 1 - start.size]
        best = min(cands, key=lambda c: abs(c - tot))
        print("  ChunkFrameID spans %d exposures against %d recorded pulses -> %d "
              "frame(s) in gaps (division said %.2f)" % (span, start.size, best, tot))
        if abs(best - tot) > 0.75 * max(1, len(ks)):
            problems.append("ChunkFrameID puts %d frame(s) in the gaps but division puts "
                            "%.2f -- the two disagree by more than rounding, so neither "
                            "is trustworthy" % (best, tot))
            best = None
    else:
        best = None
        for k, e in zip(ks, div):
            if abs(e - round(e)) > 0.25:
                problems.append("the bracket across the gap at %.3f s is %+.3f frames "
                                "off a whole number, so division cannot count the frames "
                                "inside it -- pass --frames-csv and let ChunkFrameID "
                                "settle it" % (at[k]["t_a"], e - round(e)))

    if best is None:
        counts = {k: max(0, int(round(e))) for k, e in zip(ks, div)}
    elif len(ks) == 1:
        counts = {ks[0]: int(best)}
    else:
        # Largest remainder, so the per-gap split stays as close to the division
        # estimate as integers allow while the total matches ChunkFrameID exactly.
        base = [int(np.floor(e)) for e in div]
        rem = sorted(range(len(ks)), key=lambda i: div[i] - base[i], reverse=True)
        short = int(best) - sum(base)
        for i in rem[:max(0, short)]:
            base[i] += 1
        counts = {k: max(0, base[i]) for i, k in enumerate(ks)}

    es, ee, ea, esrc = [], [], [], []
    prev = 0
    gap_frames = 0
    for k in ks:
        s = at[k]
        a_s, b_s = int(ts_start[k]), int(ts_start[k + 1])
        n = int(counts[k])
        es.append(ts_start[prev:k + 1]); ee.append(ts_end[prev:k + 1])
        ea.append(np.ones(k + 1 - prev, dtype=bool))
        esrc.append(np.where(est_start[prev:k + 1] | est_end[prev:k + 1],
                             "pulse_estimated_at_gap_edge", "pulse"))
        if n > 0:
            step = (b_s - a_s) / float(n + 1)
            f = a_s + np.round(step * np.arange(1, n + 1)).astype(np.int64)
            es.append(f); ee.append(f + w_med)
            ea.append(np.zeros(n, dtype=bool))
            esrc.append(np.full(n, "interpolated_recording_gap"))
            gap_frames += n
        prev = k + 1
    es.append(ts_start[prev:]); ee.append(ts_end[prev:])
    ea.append(np.ones(ts_start.size - prev, dtype=bool))
    esrc.append(np.where(est_start[prev:] | est_end[prev:],
                         "pulse_estimated_at_gap_edge", "pulse"))
    ev_s = np.concatenate(es); ev_e = np.concatenate(ee)
    ev_a = np.concatenate(ea); ev_src = np.concatenate(esrc)
    if np.any(np.diff(ev_s) <= 0):
        problems.append("the event list is not strictly increasing in time")

    # An EXPOSURE EVENT is anything the sensor exposed, whether or not a pulse survived
    # to say so. That is what ChunkFrameID counts, so it is what the camera must be
    # reconciled against -- not the pulse count, which a recording gap makes smaller
    # than the truth by construction.
    n_events = int(ev_s.size)
    if gap_frames:
        print("\n  %d pulses recorded + %d exposed inside recording gaps = %d exposure "
              "events" % (start.size, gap_frames, n_events))
    if nframes is not None:
        extra = n_events - nframes
        if extra == 1:
            print("\n  %d exposure events for %d frames written -- the final exposure was "
                  "cut off by the stop and never reached the host. Expected."
                  % (n_events, nframes))
        elif extra != 0:
            problems.append("camera wrote %d frames but the line accounts for %d exposure "
                            "events (difference %+d; 0 or +1 is correct) -- give "
                            "--frames-csv so ChunkFrameID can locate them"
                            % (nframes, n_events, extra))

    import pandas as pd
    df = pd.DataFrame({
        "event_index": np.arange(1, n_events + 1, dtype=np.int64),
        "trodes_sample_exposure_start": ev_s,
        "trodes_sample_exposure_end": ev_e,
        "t_exposure_start_s": (ev_s - t_first) / fs,
        "t_exposure_end_s": (ev_e - t_first) / fs,
        "t_exposure_mid_s": ((ev_s + ev_e) / 2.0 - t_first) / fs,
        "anchored": ev_a,
        "source": ev_src,
    })

    if frames_csv:
        df, extra = join_frames(df, resolve_csv(frames_csv, ev_s.size), ev_s.size)
        problems.extend(extra)
    else:
        print("\nNOTE: no --frames-csv, so nothing here can catch a frame the camera "
              "exposed but never wrote. Such a frame still makes a pulse and leaves no "
              "trace on the neural side; only the camera's ChunkFrameID reveals it. The "
              "table below is pulses, not video frames.")

    sid = os.path.basename(path)[:-4]
    os.makedirs(outdir, exist_ok=True)
    if problems:
        print("\nREFUSING to write frame_times -- the train is not clean:")
        for p in problems:
            print("  * %s" % p)
    else:
        # A session with more than one camera run produces one table per run, so the
        # name has to carry the run or mapping block 1 silently overwrites block 2.
        tag = "" if not dropped_runs else "_block%d" % (pick + 1)
        out = os.path.join(outdir, sid + tag + "_frame_times.parquet")
        df.to_parquet(out, index=False)
        print("\nall checks passed; %d rows -> %s" % (len(df), out))

    if figure:
        draw(b, iv[clean], width, start, fs, line, sid, npk, outdir, med)


def draw(b, iv, width, start, fs, line, sid, npk, outdir, med):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.1),
                           gridspec_kw=dict(width_ratios=[1.5, 1, 1]))
    t0 = int(start[max(1, start.size // 2)]) - int(0.010 * fs)
    seg = b[t0:t0 + int(0.150 * fs)]
    ax[0].step(np.arange(seg.size) / fs * 1000.0, seg, where="post",
               color="#1f6feb", lw=1.6)
    ax[0].set_ylim(-0.15, 1.3)
    ax[0].set_yticks([0, 1]); ax[0].set_yticklabels(["low", "high"])
    ax[0].set_xlabel("ms"); ax[0].set_title("Din%d, 150 ms of the recording" % line)

    ax[1].hist(iv, bins=80, color="#1f6feb", edgecolor="none")
    ax[1].axvline(med, color="#d1242f", lw=1.4,
                  label="median %.3f ms\n%.3f Hz" % (med, 1000.0 / med))
    ax[1].set_xlabel("frame interval (ms)"); ax[1].set_ylabel("frames")
    ax[1].set_title("interval, jitter %.1f us" % (iv.std() * 1000.0))
    ax[1].legend(frameon=False, fontsize=9)

    ax[2].hist(width, bins=80, color="#8250df", edgecolor="none")
    ax[2].axvline(np.median(width), color="#d1242f", lw=1.4,
                  label="median %.3f ms" % np.median(width))
    ax[2].set_xlabel("exposure (ms)"); ax[2].set_ylabel("frames")
    ax[2].set_title("exposure width"); ax[2].legend(frameon=False, fontsize=9)

    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(labelsize=9)
    fig.suptitle("Camera frame pulses on Din%d  --  %s  --  %d frames in %.1f s"
                 % (line, sid, start.size, npk / fs), fontsize=11)
    fig.tight_layout()
    out = os.path.join(outdir, sid + "_frame_pulses.png")
    fig.savefig(out, dpi=135)
    print("figure -> %s" % out)


if __name__ == "__main__":
    main()
