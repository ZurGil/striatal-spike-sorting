# -*- coding: utf-8 -*-
r"""Build the review tool for one session. One command, no arguments to remember.

    python scripts/build_review_for_session.py <session_id>

WHY THIS EXISTS
---------------
Every session's review tool was being built by hand, and every build needed a
correction afterwards that the previous build had already taught us:

  * `--max_pairs` defaulted to 150, so 94 % of the co-located pairs were never
    compared and a unit missing from the merge panel read as "checked, nothing
    found" (RESEARCH_LOG 5bd.49, fixed again in 5bd.62);
  * `--uv_per_bit` defaulted to a SpikeGLX constant 10.6x too large for our Trodes
    exports, so the uV axis disagreed with the rest of the pipeline;
  * the sync command printed on the page hardcoded `F:\Gil\Shamir`, which does not
    exist for a session sorted on RIS and archived straight to Z:;
  * the four expensive inputs the cluster had already produced sat on Z and had to be
    copied in by hand, under four different names;
  * the finished page lived only in `outputs/`, so "where is the review tool for
    this session" had no answer that did not involve asking.

Each of those was fixed in the script that caused it, in its default, so this is not
a wrapper that patches over them. What this adds is the one thing a wrapper can add:
the chain in the right order with this session's own values, the checks that would
have caught each of the above, and the finished page saved where it can be found.

WHAT IT DOES
------------
 1. finds the session. Z: first, then F:, across all three rats -- whichever copy has
    the sort is the one used, and the roots that go into the page come from there.
 2. brings the cluster's four outputs into `outputs/`, comparing sha1 against Z and
    saying so when a local copy differs (Z wins; it is the archive).
 3. reads the session's own gain out of its `.rec` header.
 4. runs the chain: review data -> burst/ISI -> merge -> timeline -> merge
    candidates -> the patched page.
 5. checks what the previous builds got wrong: no null `trodes_channel`, every
    co-located pair analysed, the real gain in the metadata, the page under the
    artifact size limit, and the page's own sync command naming a folder that exists.
 6. copies the page and its merge data to Z, into
        <rec>\<sid>.kilosort\review\tool\build_<YYYYMMDD_HHMM>\
    with a MANIFEST naming the sha256 of each file, the clustering they were built
    against, and the exact publish parameters. Dated folders only: nothing on Z is
    overwritten or removed, so every build stays and the newest sorts last.
 7. prints the publish call.

Publishing is the one step that cannot be scripted -- it goes through the Artifact
tooling, which only Claude can reach. Everything up to it is here, so publishing is
a single call with no decisions left in it.
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
OUT = os.path.join(ROOT, "outputs")

# Where recordings live, in the order they are searched. Z: is the archive and the
# only home; F: is a working copy that may or may not exist for any given session.
RAT_ROOTS = [
    ("Popper", r"Z:\Gil\Popper"),
    ("Shamir", r"Z:\Gil\Shamir_1"),
    ("Begin", r"Z:\Gil\Begin_1"),
    ("Shamir", r"F:\Gil\Shamir"),
    ("Popper", r"F:\Gil\Popper"),
    ("Begin", r"F:\Gil\Begin_1"),
]

# The cluster's post-KS outputs, which live beside the sort on Z and are the inputs
# the display half of the pipeline cannot compute without the raw .dat.
CLUSTER_INPUTS = [
    "corrected_classification_%s_with_waveforms.json",
    "raw_cluster_points_full_%s.json",
    "raw_separation_full_%s.npy",
    "unit_trodes_channel_lookup_%s.csv",
]

# From 2026-11-17 the cluster also computes the rest of the raw-bound work: the review
# data with everything merged in, the timeline, the merge candidates and the raw spike
# traces (ris_run_postks.sh steps 7-11). When they are on Z this script copies them in
# and skips recomputing them -- which is the difference between a session being ready
# to publish and twenty minutes of reading 300 GB back off Z. Sessions sorted before
# that date have none of them, which is not an error: the steps below just run.
CLUSTER_EXTRAS = [
    "pipeline_review_data_%s.json",
    "burst_isi_metrics_%s.json",
    "session_timeline_%s.json",
    "merge_candidates_%s.json",
    "raw_trace_snippets_%s.json",
    # From 2026-12-02 the cluster also runs build_cluster_windows.py (step 6c). Without
    # these two the page falls back to the single pooled chunk from step 6a, whose
    # points carry no unit label and no window -- the scatter then shows no checkboxes,
    # no counts, and a legend reading "unit null" for every neighbour. The basis file
    # is copied too: the page does not need it, but applying a hand-drawn region to
    # every spike afterwards does, and it has to be the SAME basis the points were
    # drawn in.
    "cluster_windows_%s.json",
    "cluster_basis_%s.json",
]


def say(msg):
    print(msg, flush=True)


def sha256_of(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha1_of(path, chunk=1 << 20):
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


# The two fields step 9 writes onto EVERY unit, whether or not the underlying
# measurement came out: cluster_points is assigned unconditionally and
# sep_vs_noise is assigned in both branches. burst_curve is a weaker test (it
# can be absent on a unit with no bursts), so it is not part of the check.
MERGE_FIELDS = ("cluster_points", "sep_vs_noise")


def review_data_is_merged(path):
    """Has this pipeline_review_data been through step 9?

    Step 9 (merge_review_data_session.py) rewrites the file IN PLACE, adding the
    raw-bound fields to every unit. Before and after, the file is a valid review
    file with the same units and the same waveforms -- these fields are the only
    difference, so a page built from the pre-merge version looks complete right
    up until it is open, when every unit's channel reads null and every scatter
    panel reads "not yet computed".

    It matters here because Z can hold either version. Where the post-KS job ran
    to the end on the cluster, Z's copy IS the merged one and Z is rightly the
    archive. On 20260928/29/30 the cluster could not run steps 5, 6b and 9 (no
    standalone .trodesconf was staged with the data), so Z holds the pre-merge
    file, step 9 was re-run on this machine, and taking Z's copy -- correct for
    every other input -- threw that merge away without a word. For this one
    file, then, the question is which copy is merged, not which copy is on Z.
    """
    try:
        with open(path) as fh:
            records = json.load(fh)
    except Exception:
        return False
    if not isinstance(records, list) or not records:
        return False
    first = records[0]
    return isinstance(first, dict) and all(f in first for f in MERGE_FIELDS)


def find_session(sid):
    """(rat, rat_root, rec_dir, ks_dir) for the copy that actually holds the sort."""
    partial = []
    for rat, rat_root in RAT_ROOTS:
        rec = os.path.join(rat_root, sid + ".rec")
        ks = os.path.join(rec, sid + ".kilosort", "kilosort4")
        if not os.path.isdir(rec):
            continue
        if os.path.exists(os.path.join(ks, "spike_clusters.npy")):
            return rat, rat_root, rec, ks
        partial.append(rec)
    if partial:
        raise SystemExit(
            "found %s but no sort in it (no kilosort4\\spike_clusters.npy):\n  %s\n"
            "Sort it first, or name a session that has been sorted."
            % (sid, "\n  ".join(partial)))
    raise SystemExit("no folder named %s.rec under any of:\n  %s"
                     % (sid, "\n  ".join(r for _, r in RAT_ROOTS)))


def bring_in_cluster_inputs(sid, rec):
    """Make the four raw-bound inputs current in outputs/, with Z as the authority.

    The question this answers is "do I have the four inputs", NOT "did a cluster job
    put them on Z". Those came apart twice:

      * sessions sorted before the RIS era (20260911_100049) had every one of these
        computed on this PC, so they sit in `outputs/` and there is no
        `cluster_outputs` on Z at all. Refusing on the absent folder refused a
        session whose inputs were complete and present;
      * 20260928/29/30 have a `cluster_outputs` that is missing two of the four,
        because step 5 needs a standalone `.trodesconf` that was never shipped with
        the data, and step 6b reads step 5's lookup. There the refusal is right --
        but it has to name what is actually absent, not the folder.

    So: Z wins wherever Z has the file, a local copy stands where Z does not, and the
    build stops only on an input that exists in neither place. Nothing here can
    substitute for a genuinely absent one -- they are computed from the raw .dat.
    """
    src_dir = os.path.join(rec, sid + ".kilosort", "cluster_outputs")
    on_z = os.path.isdir(src_dir)
    if not on_z:
        say("    no cluster_outputs on Z -- this session's inputs were computed here")
    missing, brought, already, local_only = [], [], [], []
    for pattern in CLUSTER_INPUTS:
        name = pattern % sid
        src, dst = os.path.join(src_dir, name), os.path.join(OUT, name)
        if not (on_z and os.path.exists(src)):
            # Not on Z. A local copy is the input then; only neither is fatal.
            if os.path.exists(dst):
                local_only.append(name)
            else:
                missing.append(name)
            continue
        if os.path.exists(dst):
            if sha1_of(src) == sha1_of(dst):
                already.append(name)
                continue
            say("    local copy of %s DIFFERS from Z -- taking Z's, it is the archive"
                % name)
        shutil.copy2(src, dst)
        brought.append(name)
    if missing:
        raise SystemExit(
            "the post-KS job's output is incomplete for %s -- these are on neither Z "
            "nor this machine:\n  %s\n"
            "Each is computed from the raw .dat, so re-run the missing step on the "
            "cluster while the data is staged; see scripts/ris_run_postks.sh for the "
            "exact commands. Note that step 6b reads step 5's lookup, so a missing "
            "unit_trodes_channel_lookup takes raw_separation_full down with it, and "
            "step 5 needs a standalone <sid>.trodesconf staged alongside the data."
            % (sid, "\n  ".join(missing)))
    say("    %d already current, %d copied from Z%s"
        % (len(already), len(brought),
           ", %d taken from the local copy (not on Z)" % len(local_only)
           if local_only else ""))

    extras, absent = [], []
    for pattern in CLUSTER_EXTRAS:
        name = pattern % sid
        src, dst = os.path.join(src_dir, name), os.path.join(OUT, name)
        if not (on_z and os.path.exists(src)):
            if os.path.exists(dst):
                extras.append(name)
            else:
                absent.append(name)
            continue
        if os.path.exists(dst) and sha1_of(src) == sha1_of(dst):
            extras.append(name)
            continue
        if (name.startswith("pipeline_review_data") and os.path.exists(dst)
                and review_data_is_merged(dst)
                and not review_data_is_merged(src)):
            say("    keeping the local %s -- it has been through step 9 and "
                "Z's copy has not" % name)
            extras.append(name)
            continue
        shutil.copy2(src, dst)
        extras.append(name)
    if extras:
        say("    the cluster also built %d of the %d display inputs, taken from Z: %s"
            % (len(extras), len(CLUSTER_EXTRAS),
               ", ".join(n.replace("_%s" % sid, "") for n in extras)))
    if absent:
        say("    not built on the cluster (will be computed here): %s"
            % ", ".join(n.replace("_%s" % sid, "") for n in absent))


def read_gain(rec, sid):
    rec_file = os.path.join(rec, sid + ".rec")
    if not os.path.exists(rec_file):
        siblings = [f for f in sorted(os.listdir(rec)) if f.endswith(".rec")]
        if not siblings:
            raise SystemExit("no .rec file in %s, so no gain to read" % rec)
        rec_file = os.path.join(rec, siblings[0])
        say("    no .rec of its own (joined session); reading %s"
            % os.path.basename(rec_file))
    with open(rec_file, "rb") as fh:
        head = fh.read(4 * 1024 * 1024).decode("latin-1")
    found = sorted(set(re.findall(r'spikeScalingToUv="([^"]+)"', head)))
    if len(found) != 1:
        raise SystemExit("expected one spikeScalingToUv in %s, found %d (%s)"
                         % (rec_file, len(found), ", ".join(found) or "none"))
    return found[0]


RAW_SHARD_SIZE = 25          # must match RAW_SHARD_SIZE in build_review_html.py


def shard_raw_traces(sid):
    r"""Split the per-unit raw spike traces into the files the page fetches.

    These are the "raw spikes" panel, and they are the one part of the tool that is
    NOT baked into the HTML -- 97 kB per unit, 44 MB for a session, far past the
    16 MiB artifact limit. They used to be written into the artifact's `raw_traces`
    database one document per unit, which is ~50 separate write calls per session,
    so in practice a session got published without them and every unit read
    "no raw trace data ... doc does not exist". Shards of 25 units are ONE publish
    beside the page, and the page falls back to the database so the sessions already
    published that way keep working.
    """
    src = os.path.join(OUT, "raw_trace_snippets_%s.json" % sid)
    with open(src, encoding="utf-8") as fh:
        per_unit = json.load(fh)
    dest = os.path.join(OUT, "artifact_files_%s" % sid, "data", "raw_traces")
    if os.path.isdir(dest):
        shutil.rmtree(dest)
    os.makedirs(dest)
    shards, with_traces = {}, 0
    for uid, doc in per_unit.items():
        if doc and doc.get("traces"):
            with_traces += 1
        shards.setdefault(int(uid) // RAW_SHARD_SIZE, {})[str(uid)] = doc
    files, biggest = {}, 0
    for n, payload in sorted(shards.items()):
        name = "shard_%d.json" % n
        path = os.path.join(dest, name)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        biggest = max(biggest, os.path.getsize(path))
        files["data/raw_traces/" + name] = os.path.relpath(path, ROOT).replace("\\", "/")
    return files, with_traces, len(per_unit), len(shards), biggest


CP_SHARD_SIZE = 25           # must match CP_SHARD_SIZE in build_review_html.py


def shard_cluster_points(sid):
    r"""Split the per-unit cluster points into the files the page fetches.

    Same mechanism as the raw traces, for the same reason and with a sharper edge:
    cluster points were 79 % of the embedded per-unit payload (12.06 of 15.20 MiB on
    20260917_100043), which put that session's page at 16.66 MiB against the artifact's
    16 MiB limit and would have made the 543-unit sessions impossible. Only the
    selected unit's points are ever drawn, so they belong beside the page.

    build_review_html.py writes them out when it strips them from the page; a page
    built before 2026-11-17 still has them embedded and this file will not exist.
    """
    src = os.path.join(OUT, "cluster_points_%s.json" % sid)
    if not os.path.exists(src):
        return {}, 0, 0, 0
    with open(src, encoding="utf-8") as fh:
        per_unit = json.load(fh)
    dest = os.path.join(OUT, "artifact_files_%s" % sid, "data", "cluster_points")
    if os.path.isdir(dest):
        shutil.rmtree(dest)
    os.makedirs(dest)
    shards = {}
    for uid, doc in per_unit.items():
        shards.setdefault(int(uid) // CP_SHARD_SIZE, {})[str(uid)] = doc
    files, biggest = {}, 0
    for n, payload in sorted(shards.items()):
        name = "shard_%d.json" % n
        path = os.path.join(dest, name)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        biggest = max(biggest, os.path.getsize(path))
        files["data/cluster_points/" + name] = \
            os.path.relpath(path, ROOT).replace("\\", "/")
    return files, len(per_unit), len(shards), biggest


def run(args, label):
    say("\n=== %s" % label)
    say("    " + " ".join(str(a) for a in args))
    r = subprocess.run([str(a) for a in args], cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit("FAILED: %s (exit %d)" % (label, r.returncode))


def check(sid, page, gain, with_traces, n_trace_docs, biggest_shard,
          cp_units, cp_biggest):
    """The checks that would have caught every correction a past build needed."""
    problems = []

    review = json.load(open(os.path.join(OUT, "pipeline_review_data_%s.json" % sid),
                            encoding="utf-8"))

    # The raw spikes panel. Gil hit this on 20260914: the page said "no raw trace
    # data for unit 15 (doc does not exist)" for every unit, because this step was
    # never part of the build at all.
    want = sum(1 for r in review if r.get("n_spikes"))
    if with_traces < want:
        problems.append("raw spike traces exist for %d units but %d units have "
                        "spikes -- the raw spikes panel would read 'no raw trace "
                        "data' for the rest" % (with_traces, want))
    if n_trace_docs != len(review):
        problems.append("raw trace file covers %d units, the review data has %d"
                        % (n_trace_docs, len(review)))
    if biggest_shard > 12 * 1024 * 1024:
        problems.append("a raw-trace shard is %.1f MiB; shards this large make the "
                        "panel slow to open -- lower RAW_SHARD_SIZE (in both this "
                        "script and build_review_html.py)" % (biggest_shard / 1048576.0))
    # The scatter panel, which moved out of the page on 2026-11-17 for size. Same
    # failure mode as the raw traces if the shards go missing: the panel reads
    # "cluster data not yet computed for this unit" and nothing else says why.
    if cp_units != len(review):
        problems.append("the cluster-point shards cover %d units, the review data has "
                        "%d -- the scatter panel would read 'not yet computed' for the "
                        "rest" % (cp_units, len(review)))
    if cp_biggest > 12 * 1024 * 1024:
        problems.append("a cluster-point shard is %.1f MiB -- lower CP_SHARD_SIZE (in "
                        "both this script and build_review_html.py)"
                        % (cp_biggest / 1048576.0))

    nulls = [r["unit_id"] for r in review if r.get("trodes_channel") is None]
    if nulls:
        problems.append("%d units have trodes_channel = null (the 2026-09-16 bug: the "
                        "lookup was built but never merged in); e.g. %s"
                        % (len(nulls), nulls[:5]))
    for field in ("cluster_points", "sep_vs_noise", "burst_curve"):
        absent = sum(1 for r in review if field not in r)
        if absent:
            problems.append("%d units are missing %s" % (absent, field))

    cand_path = os.path.join(OUT, "merge_candidates_%s.json" % sid)
    cands = json.load(open(cand_path, encoding="utf-8"))
    meta = cands.get("meta", cands)
    in_range = meta.get("n_pairs_in_range")
    analysed = meta.get("n_pairs_analysed")
    if in_range is not None and analysed is not None and analysed < in_range:
        problems.append("only %s of %s co-located pairs were analysed -- a unit absent "
                        "from the merge panel would read as cleared when it was never "
                        "compared (RESEARCH_LOG 5bd.49)" % (analysed, in_range))
    if "uv_per_bit" in meta and abs(float(meta["uv_per_bit"]) - float(gain)) > 1e-12:
        problems.append("merge candidates were built with uv_per_bit=%s but this "
                        "session's .rec header says %s"
                        % (meta["uv_per_bit"], gain))

    size = os.path.getsize(page)
    limit = 16 * 1024 * 1024
    if size > limit:
        problems.append("the page is %.2f MiB, over the %d MiB artifact limit"
                        % (size / 1048576.0, limit // 1048576))

    html = open(page, encoding="utf-8").read()

    # The scatter's hand-drawn region tool, feature by feature. Every one of these was
    # a defect Gil reported and we fixed on 2026-11-19, and nothing else in this build
    # would notice if an edit to build_review_html.py dropped one: the page would
    # assemble, publish and look right, and the fault would only show up the next time
    # he tried to mark a region. So they are asserted here, in the build, rather than
    # trusted to stay.
    for token, what in (
            ("getScreenCTM", "the cursor fix -- without it the lasso draws where the "
                             "cursor is not (5bd.76)"),
            ("getBoundingClientRect().width",
             "the measured viewBox. The first cursor fix used "
             "preserveAspectRatio=\"none\", which cured the offset by stretching every "
             "dot into an ellipse; measuring the element instead is what keeps the "
             "scatter sharp (5bd.77). Checking for the stretch itself is no good -- "
             "the page carries that string in a comment explaining this"),
            ("markDots", "the confirmation recolour of selected events (5bd.76)"),
            ("OWN_FILL", "events pulled into this unit taking this unit's red rather "
                         "than the next palette slot (5bd.79)"),
            ("source_units", "the three-way move: push, pull, or off every unit "
                             "(5bd.78)"),
            ("resetBtn", "the reset button that restores a scatter's original "
                         "assignment (5bd.76)")):
        if token not in html:
            problems.append("the page is missing %s" % what)

    # The command the page tells Gil to run. It used to hardcode F:\Gil\Shamir, which
    # does not exist for a session sorted on RIS and archived straight to Z:.
    m = re.search(r"--rec \"(.*?)\\\\' \+", html)
    if not m:
        problems.append("cannot find the --rec path in the page's sync command")
    else:
        named = m.group(1).replace("\\\\", "\\")
        if not os.path.isdir(named):
            problems.append("the sync command on the page names %s, which is not a "
                            "folder on this machine" % named)
        else:
            say("    page's sync command points at %s" % named)
    return problems, size, len(review), in_range, analysed


def save_to_z(sid, rec, page, gain, extra, publish_parts):
    """Dated build folder on Z. Strictly additive: nothing is overwritten or removed."""
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    dest = os.path.join(rec, sid + ".kilosort", "review", "tool", "build_" + stamp)
    if os.path.exists(dest):
        raise SystemExit("%s already exists -- refusing to write into an existing "
                         "build folder" % dest)
    os.makedirs(dest)
    files = {}
    for src, name in ((page, os.path.basename(page)),
                      (os.path.join(OUT, "merge_candidates_%s.json" % sid),
                       "merge_candidates.json")):
        shutil.copy2(src, os.path.join(dest, name))
        files[name] = {"bytes": os.path.getsize(src), "sha256": sha256_of(src)}
    # and the shard sets, so this folder is everything a republish needs
    for kind in ("raw_traces", "cluster_points"):
        shard_src = os.path.join(OUT, "artifact_files_%s" % sid, "data", kind)
        if not os.path.isdir(shard_src):
            continue
        shutil.copytree(shard_src, os.path.join(dest, "data", kind))
        files["data/%s/" % kind] = {
            "n_files": len(os.listdir(shard_src)),
            "bytes": sum(os.path.getsize(os.path.join(shard_src, f))
                         for f in os.listdir(shard_src))}
    manifest = {
        "session_id": sid,
        "built": datetime.datetime.now().isoformat(timespec="seconds"),
        "built_by": "scripts/build_review_for_session.py",
        "files": files,
        "uv_per_bit": gain,
        # The page FETCHES data/cluster_points/shard_<n>.json and
        # data/raw_traces/shard_<n>.json at runtime, so every shard has to be published
        # beside it. This stanza used to name merge_candidates.json and nothing else --
        # a hardcoded literal that ignored the very file lists this script writes -- and
        # following it produced a tool whose scatter and raw-trace panels were silently
        # empty. It now points at those lists instead, so it cannot drift from them
        # again. They are already split to respect the 64 MB / 255 file publish limit:
        # publish each part in turn to the SAME url, because files left out of a publish
        # are kept.
        "publish": {
            "file_path": "outputs/%s" % os.path.basename(page),
            "files_parts": ["outputs/%s" % os.path.basename(p)
                            for p in publish_parts],
            "n_files": sum(len(json.load(open(p, encoding="utf-8")))
                           for p in publish_parts),
            "capabilities": {"db": {}, "downloads": True},
            "note": "publish every part to the same url, in order. Pass the EXISTING "
                    "artifact url to keep its verdicts; publishing without one makes a "
                    "new artifact with an empty database",
        },
    }
    manifest.update(extra)
    with open(os.path.join(dest, "MANIFEST.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return dest


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session_id")
    ap.add_argument("--force", action="store_true",
                    help="recompute every step even if its output is already there")
    ap.add_argument("--no_z_copy", action="store_true",
                    help="build, check and stop -- do not write the result to Z")
    ap.add_argument("--max_pairs", type=int, default=0,
                    help="cap on the co-located pairs given the full merge "
                         "analysis. 0, the default, is no cap -- anything else "
                         "leaves pairs uncompared while the page looks complete.")
    args = ap.parse_args()
    sid = args.session_id
    py = sys.executable

    say("=" * 72)
    say("review tool for %s" % sid)
    say("=" * 72)

    rat, rat_root, rec, ks = find_session(sid)
    say("\n=== where it lives")
    say("    rat        %s" % rat)
    say("    recording  %s" % rec)
    say("    sort       %s" % ks)
    clustering = sha1_of(os.path.join(ks, "spike_clusters.npy"))
    say("    clustering spike_clusters.npy sha1 %s" % clustering)

    say("\n=== the cluster's post-KS outputs")
    bring_in_cluster_inputs(sid, rec)

    gain = read_gain(rec, sid)
    say("\n=== gain")
    say("    spikeScalingToUv = %s uV/bit, from the session's own .rec header" % gain)

    # cluster_info.tsv is the file sync_pipeline refuses to run without, and a
    # session sorted on the cluster has never had Phy opened on it, so nothing
    # creates it. 20260914_122553 got all the way to a finished review and then the
    # sync stopped dead on exactly this, after the verdicts had already been read
    # out of the artifact. It is built here from the classification brought in
    # above, and only when it is absent: if a real Phy curation pass ever writes
    # this file, that pass owns it and this must not overwrite it.
    say("\n=== cluster_info.tsv (sync_pipeline will not run without it)")
    cluster_info = os.path.join(ks, "cluster_info.tsv")
    if os.path.exists(cluster_info):
        say("    already there, left alone: %s" % cluster_info)
    else:
        run([py, os.path.join(SCRIPTS,
                              "build_cluster_info_from_classification_session.py"),
             sid, rec], "cluster_info.tsv from the corrected classification")
        if not os.path.exists(cluster_info):
            raise SystemExit(
                "cluster_info.tsv still is not at %s. The sync would refuse later; "
                "stopping here instead." % cluster_info)

    def have(name):
        p = os.path.join(OUT, name % sid)
        return (not args.force) and os.path.exists(p)

    if have("pipeline_review_data_%s.json") and have("burst_isi_metrics_%s.json"):
        say("\n=== review data: already built (use --force to rebuild)")
    else:
        run([py, os.path.join(SCRIPTS, "build_pipeline_review_data.py"), sid, rec],
            "review data")
        run([py, os.path.join(SCRIPTS, "build_burst_isi_metrics_session.py"), sid, rec],
            "burst and ISI metrics")
        run([py, os.path.join(SCRIPTS, "merge_review_data_session.py"), sid],
            "merge cluster points, separation, burst curves and trodes channels in")

    if have("session_timeline_%s.json"):
        say("\n=== session timeline: already built")
    else:
        run([py, os.path.join(SCRIPTS, "build_session_timeline_data.py"), sid, rec],
            "session timeline from the DIO")

    if have("merge_candidates_%s.json"):
        say("\n=== merge candidates: already built")
    else:
        run([py, os.path.join(SCRIPTS, "build_merge_candidates.py"), sid,
             "--rec_root", rat_root, "--max_pairs", args.max_pairs,
             "--uv_per_bit", gain], "merge candidates")

    if have("raw_trace_snippets_%s.json"):
        say("\n=== raw spike traces: already computed")
    else:
        run([py, os.path.join(SCRIPTS, "compute_raw_trace_snippets_session.py"),
             sid, rec, gain], "raw spike traces")

    run([py, os.path.join(SCRIPTS, "build_review_tool.py"), sid,
         "--rec_root", rat_root, "--rat_root", rat_root], "the page")

    page = os.path.join(OUT, "unit_review_tool_%s.html" % sid)

    say("\n=== raw spike traces -> the files published beside the page")
    pub_files, with_traces, n_trace_docs, n_shards, biggest = shard_raw_traces(sid)
    say("    %d units with traces, in %d shards of %d, largest %.1f MiB"
        % (with_traces, n_shards, RAW_SHARD_SIZE, biggest / 1048576.0))
    say("\n=== cluster points -> the files published beside the page")
    cp_files, cp_units, cp_shards, cp_biggest = shard_cluster_points(sid)
    say("    %d units, in %d shards of %d, largest %.1f MiB"
        % (cp_units, cp_shards, CP_SHARD_SIZE, cp_biggest / 1048576.0))
    pub_files.update(cp_files)

    # Which cloud went into those shards. Said out loud because the difference is
    # invisible in the file list and very visible in the page: without the windowed
    # clouds the scatter has no window buttons, no spike counts, and a legend entry
    # reading "unit null" for every neighbour, since the pooled cloud from step 6a
    # records no per-point unit. 20261117_084903 was built and published that way
    # before anyone noticed.
    windowed = os.path.exists(os.path.join(OUT, "cluster_windows_%s.json" % sid))
    if windowed:
        say("    windowed clouds   yes (per-window, per-neighbour, shared PCA basis)")
    else:
        say("    windowed clouds   NO -- falling back to step 6a's single pooled chunk.")
        say("                      The scatter will show no windows, no counts, and")
        say("                      'unit null' for every neighbour. Run")
        say("                      scripts/build_cluster_windows.py %s --rec-root <root>"
            % sid)
        say("                      (RIS step 6c does this for sessions sorted from")
        say("                      2026-12-02 onward) and build this again.")

    pub_files["data/merge_candidates.json"] = \
        "outputs/merge_candidates_%s.json" % sid
    # One publish carries at most 255 files and 64 MB. A 543-unit session's shards
    # plus its merge data come to about 64 MB, so the set is split into parts under
    # a safe 45 MB and published one after another to the same url -- files left out
    # of a publish are kept, so the parts accumulate.
    parts, cur, cur_bytes = [], {}, 0
    for pub_name in sorted(pub_files):
        local = pub_files[pub_name]
        n_bytes = os.path.getsize(os.path.join(ROOT, local))
        if cur and (cur_bytes + n_bytes > 45 * 1024 * 1024 or len(cur) >= 200):
            parts.append(cur)
            cur, cur_bytes = {}, 0
        cur[pub_name] = local
        cur_bytes += n_bytes
    if cur:
        parts.append(cur)
    files_paths = []
    for i, part in enumerate(parts):
        suffix = "" if len(parts) == 1 else "_part%d" % (i + 1)
        p = os.path.join(OUT, "publish_files_%s%s.json" % (sid, suffix))
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(part, fh, indent=2, sort_keys=True)
        files_paths.append(p)
    files_path = files_paths[0]

    problems, size, n_units, in_range, analysed = check(
        sid, page, gain, with_traces, n_trace_docs, biggest, cp_units, cp_biggest)

    say("\n=== checks")
    say("    units             %d" % n_units)
    say("    co-located pairs  %s analysed of %s in range" % (analysed, in_range))
    say("    raw spike traces  %d of %d units" % (with_traces, n_trace_docs))
    say("    cluster points    %d of %d units" % (cp_units, n_units))
    say("    page              %d bytes (%.2f MiB of the 16 MiB limit)"
        % (size, size / 1048576.0))
    if problems:
        say("")
        for p in problems:
            say("    FAIL  %s" % p)
        raise SystemExit("\n%d check(s) failed -- not saving this build." % len(problems))
    say("    all checks passed")

    if args.no_z_copy:
        say("\n--no_z_copy: built and checked, nothing written to Z")
    else:
        dest = save_to_z(sid, rec, page, gain,
                         {"clustering_spike_clusters_sha1": clustering,
                          "n_units": n_units,
                          "n_pairs_in_range": in_range,
                          "n_pairs_analysed": analysed,
                          "n_units_with_raw_traces": with_traces,
                          "n_raw_trace_shards": n_shards,
                          "cluster_points_format":
                              "cluster_windows/2" if windowed
                              else "raw_cluster_points/pooled-single-chunk"},
                         files_paths)
        say("\n=== saved on Z")
        say("    %s" % dest)
        say("    the page, merge_candidates.json and a MANIFEST.json naming both "
            "sha256s")

    say("\n=== publish it")
    say("    file_path    = outputs/unit_review_tool_%s.html" % sid)
    if len(files_paths) == 1:
        say("    files        = the %d entries in %s"
            % (len(pub_files), os.path.relpath(files_path, ROOT)))
    else:
        say("    files        = %d entries, split into %d publishes to the SAME url "
            "(a publish keeps the files it leaves out):" % (len(pub_files),
                                                            len(files_paths)))
        for p in files_paths:
            say("                   %s" % os.path.relpath(p, ROOT))
    say('    capabilities = {"db": {}, "downloads": true}')
    say("    pass the EXISTING artifact url to keep its verdicts.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
